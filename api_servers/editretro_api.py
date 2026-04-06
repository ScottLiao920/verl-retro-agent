from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, validator
import torch
import logging
import math
import os
import sys
from typing import Optional, List
from collections import namedtuple

from fairseq import bleu, checkpoint_utils, options, tasks, utils
from fairseq.data import encoders
from fairseq.logging.meters import StopwatchMeter

# Import SMILES processing utilities
from rdkit import Chem
import codecs
from SmilesPE.tokenizer import *
import re

# Configure logging
logging.basicConfig(
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    stream=sys.stdout,
)
logger = logging.getLogger('editretro_api')

app = FastAPI(title="EditRetro API", description="API for retrosynthesis prediction using EditRetro model")

# Add custom exception handler for validation errors
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.error(f"Validation error: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Validation error",
            "errors": exc.errors(),
            "body": exc.body
        }
    )

# Global variables to store model components
models = None
task = None
generator = None
src_dict = None
tgt_dict = None
args = None
use_cuda = False
align_dict = None
max_positions = None
encode_fn = None
decode_fn = None

# SMILES tokenizer setup
spe_vob = None
spe_tokenizer = None

Batch = namedtuple('Batch', 'ids src_tokens src_lengths tgt_tokens decoder_input')

class PredictionRequest(BaseModel):
    smiles: str
    top_n: Optional[int] = 10
    
    @validator('smiles')
    def validate_smiles(cls, v):
        if not v or not v.strip():
            raise ValueError('smiles cannot be empty')
        # Basic SMILES validation
        try:
            mol = Chem.MolFromSmiles(v.strip())
            if mol is None:
                logger.warning(f"Invalid SMILES: {v}")
                # Don't raise error, let it proceed - sometimes RDKit is too strict
        except Exception as e:
            logger.warning(f"SMILES validation warning: {e}")
        return v.strip()
    
    @validator('top_n')
    def validate_top_n(cls, v):
        if v is not None and v <= 0:
            raise ValueError('top_n must be positive')
        return v

def smi_tokenizer(smi, spe=True):
    """Tokenize SMILES string"""
    if spe and spe_tokenizer:
        return spe_tokenizer.tokenize(smi)
    pattern = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
    regex = re.compile(pattern)
    tokens = [token for token in regex.findall(smi)]
    assert smi == ''.join(tokens)
    return ' '.join(tokens)

def get_aug_input(smiles, aug=10):
    """Generate augmented SMILES inputs"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [smi_tokenizer(smiles)]
    
    a = [smi_tokenizer(smiles)]
    while len(a) < aug:
        try:
            t = Chem.MolToSmiles(mol, doRandom=True)
            a.append(smi_tokenizer(t))
        except:
            break
    return a

def make_batch_from_smiles(smiles_list, task, max_positions, encode_fn, args):
    """Create batch from SMILES list following fairseq-interactive logic"""
    try:
        lines = smiles_list
        logger.info(f"Processing {len(lines)} SMILES: {lines}")
        
        if hasattr(args, 'inference_with_augmentation') and args.inference_with_augmentation:
            aug_line = []
            for i in lines:
                try:
                    aug_inputs = get_aug_input(i, args.aug)
                    aug_line += aug_inputs
                    logger.info(f"Generated {len(aug_inputs)} augmented inputs for {i}")
                except Exception as e:
                    logger.warning(f"Failed to augment {i}: {e}, using original")
                    aug_line.append(smi_tokenizer(i))
            lines = aug_line
        else:
            # If no augmentation, just tokenize the input
            lines = [smi_tokenizer(smiles) for smiles in lines]
        
        logger.info(f"Tokenized lines: {lines[:3]}...")  # Show first 3
        
        tokens = [
            task.source_dictionary.encode_line(encode_fn(src_str), add_if_not_exist=False).long()
            for src_str in lines
        ]
        lengths = [t.numel() for t in tokens]
        
        logger.info(f"Encoded {len(tokens)} sequences with lengths: {lengths[:5]}")
        
        # Build dataset for inference
        dataset = task.build_dataset_for_inference(tokens, lengths, None, None, 1)
        
        # Get batch iterator
        itr = task.get_batch_iterator(
            dataset=dataset,
            max_tokens=getattr(args, 'max_tokens', None),
            max_sentences=getattr(args, 'max_sentences', 1),
            max_positions=max_positions,
            ignore_invalid_inputs=getattr(args, 'skip_invalid_size_inputs_valid_test', False)
        ).next_epoch_itr(shuffle=False)
        
        # Return first batch
        for batch in itr:
            logger.info(f"Created batch with {batch['net_input']['src_tokens'].size()} source tokens")
            return Batch(
                ids=batch['id'],
                src_tokens=batch['net_input']['src_tokens'],
                src_lengths=batch['net_input']['src_lengths'],
                tgt_tokens=batch.get('target'),
                decoder_input=batch.get('decoder_input')
            )
        
        logger.error("No batch created from iterator")
        return None
        
    except Exception as e:
        logger.error(f"Error in make_batch_from_smiles: {e}", exc_info=True)
        return None

def load_model():
    """Load model following fairseq-interactive implementation"""
    global models, task, generator, src_dict, tgt_dict, args, use_cuda
    global align_dict, max_positions, encode_fn, decode_fn, spe_vob, spe_tokenizer
    
    try:
        # Setup SPE tokenizer
        try:
            spe_vob = codecs.open('./preprocess/SPE_ChEMBL.txt')
            spe_tokenizer = SPE_Tokenizer(spe_vob)
            logger.info("SPE tokenizer loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load SPE tokenizer: {e}")
            spe_tokenizer = None
        
        # Model configuration - update these paths
        checkpoint_path = "./checkpoint_full.pt"  # Update this path
        data_path = "interactive/databin"  # Update this path
        
        # Parse arguments similar to fairseq-interactive
        parser = options.get_generation_parser(interactive=True)
        args = options.parse_args_and_arch(parser, [
            data_path,
            '--user-dir', 'editretro',
            '--task', 'translation_retro',
            '--path', checkpoint_path,
            '--source-lang', 'src',
            '--target-lang', 'tgt',
            '--beam', '1',
            '--remove-bpe',
            '--init-src',
            '--buffer-size', '3000',
            '--batch-size', '200',
            '--iter-decode-max-iter', '10',
            '--iter-decode-eos-penalty', '0',
            '--print-step',
            '--retain-iter-history',
            '--inference-with-augmentation',
            '--aug', '10',
            '--TOPK', '10',
            '--repos-beam', '2',
            '--token-beam', '5',
            '--mask-beam', '1',
            '--fp16',
            '--nbest', '10'  # Add nbest parameter to get multiple results
        ])
        
        # Import user modules
        utils.import_user_module(args)
        
        # Set defaults
        if args.buffer_size < 1:
            args.buffer_size = 1
        if args.max_tokens is None and args.max_sentences is None:
            args.max_sentences = 1
        
        # Check CUDA availability
        use_cuda = torch.cuda.is_available() and not args.cpu
        logger.info(f"CUDA available: {use_cuda}")
        
        # Setup task
        task = tasks.setup_task(args)
        logger.info(f"Task setup complete: {task.__class__.__name__}")
        
        # Load model ensemble
        logger.info(f'Loading model(s) from {args.path}')
        models, _model_args = checkpoint_utils.load_model_ensemble(
            args.path.split(os.pathsep),
            arg_overrides=eval(args.model_overrides),
            task=task,
        )
        
        # Set dictionaries
        src_dict = task.source_dictionary
        tgt_dict = task.target_dictionary
        logger.info(f"Dictionaries loaded - src: {len(src_dict)}, tgt: {len(tgt_dict)}")
        
        # Optimize ensemble for generation
        for model in models:
            model.make_generation_fast_(
                beamable_mm_beam_size=None if args.no_beamable_mm else args.beam,
                need_attn=args.print_alignment,
            )
            if args.fp16:
                model.half()
            if use_cuda:
                model.cuda()
        
        logger.info(f"Models optimized and moved to {'CUDA' if use_cuda else 'CPU'}")
        
        # Initialize generator
        generator = task.build_generator(args)
        
        # Handle tokenization and BPE
        tokenizer = encoders.build_tokenizer(args)
        bpe = encoders.build_bpe(args)
        
        def _encode_fn(x):
            if tokenizer is not None:
                x = tokenizer.encode(x)
            if bpe is not None:
                x = bpe.encode(x)
            return x
        
        def _decode_fn(x):
            if bpe is not None:
                x = bpe.decode(x)
            if tokenizer is not None:
                x = tokenizer.decode(x)
            return x
        
        encode_fn = _encode_fn
        decode_fn = _decode_fn
        
        # Load alignment dictionary
        align_dict = utils.load_align_dict(args.replace_unk)
        
        # Get max positions
        max_positions = utils.resolve_max_positions(
            task.max_positions(), 
            *[model.max_positions() for model in models]
        )
        
        logger.info("Model loaded successfully and ready for inference")
        
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise e

@app.on_event("startup")
async def startup_event():
    try:
        load_model()
    except Exception as e:
        logger.error(f"Failed to load model during startup: {e}")
        # Don't crash the server, but log the error

@app.post("/predict", response_model=list[dict])
async def predict_retrosynthesis(request: PredictionRequest):
    global models, task, generator, src_dict, tgt_dict, args, use_cuda
    global align_dict, max_positions, encode_fn, decode_fn
    
    logger.info(f"Received prediction request: {request.smiles}")
    
    if models is None or task is None or generator is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Create a copy of args to avoid modifying the global args
        import copy
        request_args = copy.deepcopy(args)
        
        # Always generate 50 results internally for better quality, but return only top_n
        # The assertion requires: repos_beam * mask_beam * token_beam == TOPK
        request_args.aug = min(request.top_n, 50)  # Limit augmentation to reasonable number
        request_args.TOPK = 50  # Always generate 50 results internally
        request_args.nbest = 50  # Set nbest to get 50 results
        
        # Set beam parameters to satisfy the assertion: repos_beam * mask_beam * token_beam == 50
        request_args.mask_beam = 1
        request_args.repos_beam = 5
        request_args.token_beam = 10  # 5 * 1 * 10 = 50
        
        # Ensure the assertion holds
        calculated_topk = request_args.repos_beam * request_args.mask_beam * request_args.token_beam
        assert calculated_topk == 50, f"Beam calculation error: {calculated_topk} != 50"
        
        logger.info(f"Using parameters: aug={request_args.aug}, TOPK={request_args.TOPK}, nbest={request_args.nbest}")
        logger.info(f"Beam parameters: repos_beam={request_args.repos_beam}, mask_beam={request_args.mask_beam}, token_beam={request_args.token_beam}")
        logger.info(f"Will generate 50 results internally and return top {request.top_n}")
        
        # Create batch from input SMILES
        batch = make_batch_from_smiles(
            [request.smiles], 
            task, 
            max_positions, 
            encode_fn, 
            request_args
        )
        
        if batch is None:
            logger.error("Failed to create batch from input SMILES")
            raise HTTPException(status_code=400, detail="Failed to create batch from input")
        
        logger.info(f"Batch created successfully with {batch.src_tokens.size()} tokens")
        
        # Move to CUDA if available
        src_tokens = batch.src_tokens
        src_lengths = batch.src_lengths
        tgt_tokens = batch.tgt_tokens
        decoder_input = batch.decoder_input
        
        if use_cuda:
            if isinstance(src_tokens, list):
                src_tokens = [tokens.cuda() for tokens in src_tokens]
                src_lengths = [lengths.cuda() for lengths in src_lengths]
            else:
                src_tokens = src_tokens.cuda()
                src_lengths = src_lengths.cuda()
                if decoder_input is not None:
                    decoder_input = decoder_input.cuda()
            
            if tgt_tokens is not None:
                tgt_tokens = tgt_tokens.cuda()
        
        # Create sample following the original interactive.py logic
        sample = {
            'net_input': {
                'src_tokens': src_tokens,
                'src_lengths': src_lengths,
            },
            'decoder_input': decoder_input,
        }
        
        if tgt_tokens is not None:
            sample['target'] = tgt_tokens
        
        logger.info("Starting inference...")
        
        # Generate predictions using the global generator
        with torch.no_grad():
            translations = task.inference_step(generator, models, sample)
        
        logger.info(f"Inference completed, got {len(translations)} translation batches")
        
        # Process results following the original interactive.py logic
        predictions = []
        if translations and len(translations) > 0:
            logger.info(f"Processing {len(translations)} results, will return top {request.top_n}")
            
            # Process each result (one for each augmented input in the batch)
            for i, (id_val, hypos) in enumerate(zip(batch.ids.tolist(), translations)):
                try:
                    src_tokens_i = utils.strip_pad(src_tokens[i], tgt_dict.pad())
                    src_str = src_dict.string(src_tokens_i, args.remove_bpe)
                    
                    # Process each hypothesis in this result
                    for j, hypo in enumerate(hypos[:min(len(hypos), 50)]):
                        # Post-process prediction following fairseq-interactive
                        hypo_tokens, hypo_str, alignment = utils.post_process_prediction(
                            hypo_tokens=hypo['tokens'].int().cpu(),
                            src_str=src_str,
                            alignment=hypo['alignment'] if 'alignment' in hypo else None,
                            align_dict=align_dict,
                            tgt_dict=tgt_dict,
                            remove_bpe=args.remove_bpe,
                        )
                        
                        # Decode the result
                        hypo_str = decode_fn(hypo_str)
                        
                        # Remove spaces to get proper SMILES (detokenize)
                        reactants_smiles = hypo_str.replace(' ', '')
                        
                        score = hypo['score'] # / math.log(2)  # convert to base 2
                        
                        predictions.append({
                            'precursors': reactants_smiles.split('.'),
                            'confidence': float(math.exp(score))
                        })
                        
                except Exception as e:
                    logger.error(f"Error processing result {i}: {e}")
                    continue
        
        # Sort predictions by confidence (higher is better)
        predictions.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Deduplicate predictions while preserving order
        unique_predictions = []
        seen_precursors = set()
        
        for p in predictions:
            # Normalize SMILES for deduplication
            try:
                precursors = ".".join(sorted(p['precursors']))
                mol = Chem.MolFromSmiles(precursors)
                if mol is not None:
                    canon_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
                else:
                    canon_smiles = precursors
            except:
                canon_smiles = ".".join(sorted(p['precursors']))
                
            if canon_smiles not in seen_precursors:
                seen_precursors.add(canon_smiles)
                unique_predictions.append(p)
                if len(unique_predictions) >= request.top_n:
                    break
        
        predictions = unique_predictions
        
        logger.info(f"Generated 50 results internally, returning top {len(predictions)} predictions")
        
        return predictions
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": models is not None,
        "gpu_available": torch.cuda.is_available(),
        "using_cuda": use_cuda,
        "num_models": len(models) if models else 0,
        "src_dict_size": len(src_dict) if src_dict else 0,
        "tgt_dict_size": len(tgt_dict) if tgt_dict else 0
    }

@app.get("/model_info")
async def model_info():
    if models is None or task is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    model_device = "unknown"
    if models and len(models) > 0:
        try:
            model_device = next(models[0].parameters()).device
        except:
            model_device = "unknown"
    
    return {
        "task": task.__class__.__name__,
        "source_dictionary_size": len(src_dict) if src_dict else 0,
        "target_dictionary_size": len(tgt_dict) if tgt_dict else 0,
        "num_models": len(models) if models else 0,
        "model_device": str(model_device),
        "cuda_available": torch.cuda.is_available(),
        "using_cuda": use_cuda,
        "fp16_enabled": args.fp16 if args else False,
        "spe_tokenizer_loaded": spe_tokenizer is not None
    }

# Add a simple test endpoint
@app.post("/test")
async def test_endpoint(data: dict):
    logger.info(f"Test endpoint received: {data}")
    return {"received": data, "status": "ok"} 



if __name__ == "__main__":
    try:
        import uvicorn
        import argparse
        
        parser = argparse.ArgumentParser(description="EditRetro API Server", add_help=False)
        parser.add_argument("--port", type=int, default=8005, help="Port to run the API server on")
        cli_args, _ = parser.parse_known_args()
        
        print(f"Starting EditRetro API server on port {cli_args.port}...")
        uvicorn.run(
            "editretro_api:app",
            host="0.0.0.0",
            port=cli_args.port,
            reload=False,
            log_level="info"
        )
    except ImportError as e:
        print(f"Error importing uvicorn: {e}")
        print("Please install uvicorn: pip install uvicorn[standard]")
    except Exception as e:
        print(f"Error starting server: {e}") 