# API Servers for Single-Step Retrosynthesis Models

This directory hosts REST API wrappers around single-step retrosynthesis (SSR) models. During RL training the LLM agent calls these endpoints to obtain reaction predictions for a given molecule.

## Available Models

| Proxy Name | Model | Default Port | Notes |
|:----------:|-------|:------------:|-------|
| A | ChemFormer | 8002 | Transformer seq2seq |
| B | Graph2Edits | 8003 | Graph-based edit prediction |
| C | LocalRetro | 8004 | Local atom-mapping templates |
| D | EditRetro | 8005 | Runs in a **separate** conda env (see below) |
| E | MEGAN | 8006 | Molecular graph edit network |
| F | RetroKNN | 8007 | k-NN retrieval over reaction DB |
| G | RootAligned | 8008 | Root-aligned SMILES translation |
| -- | Inventory | 8011 | Purchasability lookup (not a retro model) |

The agent refers to models by their **proxy name** (A--G) so that the policy is not biased by model identity.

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
export MODEL_SERVER_A=http://host:8002   # ChemFormer
export MODEL_SERVER_B=http://host:8003   # Graph2Edits
# ... and so on for C through G
```

The retrosynthesis environment reads these in `EnvironmentConfig.__post_init__`.
