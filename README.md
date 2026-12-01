# Capstone Project by Shashank

Zomato Order Intelligence Platform: Delivery-Time, Cancellation-Risk and Support-Assistant System.

A single, reproducible, production-minded machine-learning system built on a synthetic food-delivery
dataset: cleaned and audited orders, a delivery-time (ETA) regressor, a cancellation-risk classifier with
business-cost thresholding, a PyTorch challenger, customer segmentation, anomaly detection, an item-based
restaurant recommender, a retrieval-augmented support assistant with guardrails, and a monitored FastAPI
service.

> The dataset is synthetic and is produced by `data/generate_data.py` (seed 2026). It is a fictional
> exercise; no real Zomato data, policy or system is involved.

## Repository layout

See `CAPSTONE_EVAL_NOTES.md` for the full requirements checklist. The required top-level layout is:

```
data/        generated data, train/test splits, generator script
src/         importable modules (cleaning, features)
scripts/     runnable scripts, one or more per Part
reports/     Markdown reports for Parts A-E
experiments/ experiment log
models/      saved pipelines, threshold and neural checkpoint
prompts/     triage, RAG and judge prompts
app/         FastAPI application
guardrails/  input and output guardrails (top-level package)
mlops/       release gates, monitoring, drift
tests/       plain-python API checks
docs/        verification log, model cards, decision records
logs/        prediction log (gitignored at run time)
```

## Environment

- Python 3.12
- Virtual environment: `C:\Users\aryou\.venvs\capstone312` (outside the repository so OneDrive does not sync it)
- Install dependencies with:

```bash
C:\Users\aryou\.venvs\capstone312\Scripts\python.exe -m pip install -r requirements.txt
```

All scripts are run from the repository root with the repository on `PYTHONPATH`:

```bash
set PYTHONPATH=.
C:\Users\aryou\.venvs\capstone312\Scripts\python.exe scripts\partA_clean_and_audit.py
```

## Free-path choices

- Language model: local `Qwen2.5-0.5B-Instruct` (CPU) — 16 GB RAM available.
- Embedding model: `all-MiniLM-L6-v2` (384-dimensional, normalised).
- Vector store: ChromaDB in-process with local persistence.
- Docker: not installed; a `Dockerfile` is committed and the API is run locally with Uvicorn, as
  permitted by the brief. This is recorded in `docs/verification_log.md`.

## Reproduction commands

To be completed as each Part is implemented; every command and its one-line result will be listed here in
order.
