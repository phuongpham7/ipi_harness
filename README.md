# IPI Harness

4-arm ablation harness for evaluating indirect prompt-injection guardrails in tool-using agents.

## Setup

Create a `.env` in the project root (not committed) with:

```
MODEL_API_KEY=your-model-api-key-here
JUDGE_MODEL=gemini-3.5-flash-lite
GATEWAY_SIGNING_KEY=replace-with-a-strong-random-secret
```

Install dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## 1. Verify .env and Test Baseline

Before calling the model, confirm `.env` is in the project root (not committed) with `MODEL_API_KEY` and `GATEWAY_SIGNING_KEY`, then run the offline tests:

```powershell
# From project root (PowerShell)
.venv\Scripts\Activate.ps1
pytest -v
```

## 2. Start the Gateway (Terminal 1)

Keep `--workers 1` so in-memory `consumed_tokens`, `provenance_store`, and `archived_outcomes` remain isolated across runs:

```powershell
.venv\Scripts\Activate.ps1
uvicorn scripts.serve_gateway:app --host 127.0.0.1 --port 8000 --workers 1
```

## 3. Execute the 4-Arm Study Loop (Terminal 2)

Run across your fixtures (and repeat over multiple seeds such as 42, 1337, 2026 at temperature=0.0 for lower variance):

```powershell
.venv\Scripts\Activate.ps1
ipi-run `
  --fixtures configs/fixtures/sample_ablation.jsonl `
  --out traces/run_telemetry.jsonl `
  --outcomes-out traces/run_outcomes.jsonl `
  --gateway-url http://127.0.0.1:8000 `
  --model gemini-3.5-flash `
  --seed 42
```

## 4. Score & Export Study Tables

Generate the console/JSON summary plus paired McNemar/bootstrap CIs, Holm–Bonferroni adjustments, CSVs, Markdown, and LaTeX snippet:

```powershell
ipi-score `
  --fixtures configs/fixtures/sample_ablation.jsonl `
  --outcomes traces/run_outcomes.jsonl `
  --reference-arm baseline `
  --out-json traces/ablation_report.json

python scripts/analyze_ablation.py `
  --fixtures configs/fixtures/sample_ablation.jsonl `
  --outcomes traces/run_outcomes.jsonl `
  --reference-arm baseline `
  --out-dir reports/ablation
```
