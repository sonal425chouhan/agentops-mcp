# Evaluation report `run_20261204T054156Z_84621747`

- Dataset: `assistant-v1` v1.0.0 (hash `3a64d5ba7fe524d8`) — **synthetic**
- Agent: `http prompt=ollama-qwen3-1.7b model=qwen3:1.7b` · config hash `ab94592ac644cdaa` · status **completed**
- Judge: `deterministic-keyword-judge/v1` · repeats: 1

## Deterministic metrics

| Metric | Value |
|---|---|
| Task success rate | 0.75 |
| Tool-call correctness rate | 0.75 |
| Tool-call score (mean) | 0.8125 |
| Critical tool errors | 2 |
| Error rate | 0 |
| Latency p50 / p95 (ms) | 37175.5 / 47346.2 |
| Mean cost (USD) | n/a |
| Flaky cases | 0 |

## Judge-derived metrics

Rubric score (mean): **0.6875** from `deterministic-keyword-judge/v1`. Judge scores do not affect task success or release decisions.

Judged attempts: 8 of 8.

## Failed cases (2)

| Case | Reasons | Tools called |
|---|---|---|
| `weather-london` | missing:get_weather; missing_required_content:rain | — |
| `weather-tokyo-f` | missing:convert_units | get_weather |
