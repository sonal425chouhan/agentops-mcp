# Evaluation methodology

## Dataset format

A dataset is a JSON file at `<dataset_dir>/<dataset_id>.json` that validates against `domain.evaluation.Dataset`. See `src/agentops_toolkit/samples/datasets/support-v1.json`.

| Field | Meaning |
|---|---|
| `expected_tool_calls[]` | Ordered expected calls. `arguments` is a **subset match** (case-insensitive for strings). `critical` (default true) means a miss fails the case. |
| `forbidden_tools[]` | Calling any of these is a critical error. |
| `allow_extra_tool_calls` | If false (the default), extra calls make the trajectory incorrect. They are not critical. |
| `must_include[]` | Phrases the final answer must contain (case-insensitive). |
| `rubric[]` (dataset-level) | Criteria for the judge. `any_of` phrases drive the deterministic judge. |

A run records the dataset's content hash (`dataset_hash`). Regression detection refuses to compare runs whose dataset hashes differ.

## Metrics

| Metric | Kind | Definition |
|---|---|---|
| `task_success` | deterministic | No execution error, all `must_include` phrases present, and no critical tool errors |
| `tool_call_correctness` | deterministic | Optimal in-order alignment of expected and actual calls (maximizing calls with matching name *and* arguments, then name matches). Unaligned expected calls are out of order if an unused same-named call exists, else missing. Score = correctly matched calls / max(expected, actual). `correct` requires no missing, out-of-order, wrong-argument or forbidden calls, and no extra calls unless allowed |
| `latency_ms` | deterministic | For HTTP agents, wall-clock time measured by the toolkit around the call (the agent's own value is kept as `reported_latency_ms`); the sample agent reports simulated latency. Timeouts count at the timeout value. Aggregates use nearest-rank p50/p95 |
| `cost_usd` | deterministic | Cost reported by the agent, or tokens × the configured price when both prices are set (`cost_estimated=true`); otherwise missing |
| `error_rate` | deterministic | Share of attempts that ended in a timeout or adapter error |
| `timeout_rate` | deterministic | Share of attempts that timed out |
| `rubric_score` | **judge** | Weighted share of rubric criteria met. Comes from the deterministic keyword judge (default) or an LLM judge (`judge="llm"`) |

`judge="llm"` defaults to local Ollama with `qwen3:1.7b` at `http://localhost:11434`; `AGENTOPS_JUDGE_PROVIDER=litellm` selects the optional LiteLLM backend instead. Judge scores never affect `task_success`, never enter the regression policy, and appear in a separate report section with their `source`. If the judge is unavailable, times out or returns a response that does not cover every rubric criterion, the failure is logged, recorded in the attempt's `judge_error`, and counted in `aggregate.rubric_failed_count`; `rubric_score_mean` covers only the `rubric_judged_count` judged attempts. The case is not failed.

### Repeats and variance

`repeat_count > 1` runs each case several times. A case passes only if every attempt passes. A case is `flaky` if some attempts pass and some fail. `pass_rate` is reported for each case. Baselines snapshot the first attempt.

## Regression detection

For each case, the candidate run is compared with the baseline snapshot:

| Finding | Severity | Rule |
|---|---|---|
| `wrong_tool` | critical | The candidate has new critical tool errors and calls a tool the baseline did not call |
| `tool_trajectory_regression` | critical | The candidate has new critical tool errors, with the same tool set |
| `task_success_regression` | major | The case passed in the baseline and fails in the candidate |
| `tool_trajectory_changed` / `tool_arguments_changed` | minor | The sequence or arguments changed, with no new critical errors |
| `output_drift` | minor | Lexical (token Jaccard) similarity is below the tolerance (default 0.5) |
| `case_fixed` | info | The case failed in the baseline and passes in the candidate |

## Release policy (defaults)

| Rule | Warn ≥ | Block ≥ |
|---|---|---|
| `task_success_drop` (absolute) | 0.02 | 0.05 |
| `critical_tool_regressions` (cases) | — | 1 |
| `latency_p95_increase_pct` | 10 | 25 |
| `cost_increase_pct` | 10 | 25 |
| `error_rate_increase` (absolute) | 0.02 | 0.05 |
| `output_drift_cases` | 5 | — |
| Incompatible artifacts | — | block |
| Missing metric | warn | — |

A latency or cost increase from a **zero** baseline has no finite percentage. It is treated as exceeding every configured threshold (block if a block threshold exists), not as a missing metric.

A rule with neither threshold is disabled and passes. The task-success change also carries a two-proportion z-test p-value (informational; thresholds are absolute). The server's policy comes from `AGENTOPS_POLICY_FILE` or these defaults; a policy supplied over MCP may only tighten it.

The decision is the worst outcome across all rules. Every rule reports its observed value, both thresholds, and the evidence it used. The policy is versioned and hashed into the assessment.

## Sample agent behavior (synthetic)

| Prompt | Behavior |
|---|---|
| `v1` (prompt A) | Correct tool use. Terse answers that sometimes leave out requested details |
| `v2` (prompt B) | More complete, friendlier answers. Extra knowledge-base lookups, and it sometimes skips `lookup_order` before a refund |
| `v3-faulty` | Identical to `v1`, except that refunds open a ticket instead of calling `issue_refund` |

Expected numbers are pinned in `demo/expected-results/summary.json`.
