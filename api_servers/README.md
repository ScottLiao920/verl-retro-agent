# API Servers for Single-Step Retrosynthesis Models

This directory hosts REST API wrappers around single-step retrosynthesis (SSR) models. During RL training the LLM agent calls these endpoints to obtain reaction predictions for a given molecule.

## Available Models

| Model | Default Port | Notes |
|-------|:------------:|-------|
| `chemformer` | 8002 | Transformer seq2seq |
| `graph2edits` | 8003 | Graph-based edit prediction |
| `localretro` | 8004 | Local atom-mapping templates |
| `editretro` | 8005 | Runs in a **separate** conda env (see below) |
| `megan` | 8006 | Molecular graph edit network |
| `retroknn` | 8007 | k-NN retrieval over reaction DB |
| `root_aligned` | 8008 | Root-aligned SMILES translation |
| `inventory` | 8011 | Purchasability lookup (not a retro model) |

## Prerequisites

1. Create the `syntheseus-full` conda environment following [microsoft/syntheseus](https://github.com/microsoft/syntheseus).
2. Install the API dependencies inside that environment:
   ```bash
   pip install fastapi uvicorn pydantic
   ```

## Quick Start

### All models except EditRetro

```bash
# Inside the syntheseus-full environment
python start_model_servers.py
```

This launches one FastAPI process per model listed in `MODEL_SERVERS` (see `start_model_servers.py`). The manager monitors `/health` endpoints and automatically restarts any unresponsive server.

### EditRetro (separate environment)

EditRetro requires its own dependencies ([yuqianghan/editretro](https://github.com/yuqianghan/editretro)):

```bash
# Inside the editretro environment
pip install fastapi uvicorn pydantic
python editretro_api.py          # default port 8005
```

## API Endpoints

Every model server exposes the same interface:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Return top-k retrosynthesis predictions for a SMILES input |
| `/health` | GET | Liveness check (returns 200 when ready) |

### Example Request

```bash
curl -X POST http://localhost:8004/predict \
  -H "Content-Type: application/json" \
  -d '{"smiles": "CC(=O)Oc1ccccc1C(=O)O", "topk": 5}'
```

### Example Response

```json
{
  "predictions": [
    {"precursors": ["CC(=O)Cl", "Oc1ccccc1C(=O)O"], "confidence": 0.92},
    {"precursors": ["CC(=O)OC(=O)C", "Oc1ccccc1C(=O)O"], "confidence": 0.71}
  ]
}
```

## File Reference

| File | Purpose |
|------|---------|
| `start_model_servers.py` | Orchestrator -- launches all model processes, monitors health, auto-restarts |
| `predict_standalone.py` | Unified FastAPI server for ChemFormer, Graph2Edits, LocalRetro, MEGAN, RetroKNN, RootAligned |
| `editretro_api.py` | Standalone FastAPI server for EditRetro (separate dependency tree) |

## Environment Variables

Model server URLs can be overridden at training time via environment variables:

```bash
export MODEL_SERVER_CHEMFORMER=http://host:8002
export MODEL_SERVER_GRAPH2EDITS=http://host:8003
export MODEL_SERVER_LOCALRETRO=http://host:8004
export MODEL_SERVER_EDITRETRO=http://host:8005
export MODEL_SERVER_MEGAN=http://host:8006
export MODEL_SERVER_RETROKNN=http://host:8007
export MODEL_SERVER_ROOT_ALIGNED=http://host:8008
```

The retrosynthesis environment reads these in `EnvironmentConfig.__post_init__`.
