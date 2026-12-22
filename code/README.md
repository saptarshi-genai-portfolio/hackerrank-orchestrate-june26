# Damage-Claim Evidence Review — Code

Deterministic orchestration around one structured multimodal Gemini call per claim.

## Pipeline (`code/`)

1. `intent.py` — regex extraction of the claimed issue type and object part from the chat transcript (no LLM).
2. `requirements_filter.py` — maps `evidence_requirements.csv` rows to object families and builds the evidence checklist.
3. `record_processor.py` — joins claim, history, requirements, and images; defines the 14 output columns.
4. `prompt_builder.py` — assembles the system prompt (`SYSTEM_PROMPT`), user prompt, requirement checklist, history context, and image blocks.
5. `schemas.py` — single source of truth for enums, rubrics (`ISSUE_TYPE_RUBRIC`, `SEVERITY_RUBRIC`), and the strict Pydantic/JSON schema used for constrained decoding.
6. `vlm_client.py` / `providers/google.py` (and `providers/ollama.py`) — provider adapters; `temperature=0`, `response_json_schema`, `GEMINI_MAX_IMAGE_DIM=1024`, and JSONL call logging to `logs/vlm_calls.jsonl`.
7. `guardrails.py` — validates, normalizes, and repairs the VLM output into the final 14 columns; derives history risk flags.
8. `issue_type_rules.py` — deterministic, observation-grounded `issue_type` refinements that touch no other column.
9. `orchestrator.py` — composes steps 1–8 for a single row, with per-row cache lookup.
10. `main.py` — CLI entry point, exponential-backoff retries on transient 503/rate-limit errors, `--resume` / `--cached` cache handling, and CSV writing.
11. `evaluation/main.py` — evaluation runner and report generator (`evaluation/evaluation_report.md`, `evaluation/results/<provider>.csv`).
12. `evaluation/offline_check.py` — replay/regression checks using cached VLM responses with zero API calls.

## Prompt design

`SYSTEM_PROMPT` is a prioritized, non-contradictory decision cascade:

1. Security / untrusted text — notes, captions, and hand-drawn circles are annotations, never damage evidence; `text_instruction_present` does not change `valid_image` and is not `possible_manipulation`.
2. `valid_image` — usability only; `non_original_image` forces `valid_image=false` while the visible pixels can still be assessed.
3. Multi-image identity vs complementary views — identity conflict requires distinct make/model/plate/label/dimensions, not different damage condition, close-up color cast, or extra trim.
4. `evidence_standard_met` — sufficiency to decide, including clear contradictions.
5. `issue_type` / `object_part` — pixel-grounded taxonomy boundaries (dent vs scratch, crack vs glass_shatter, stain vs water_damage, torn_packaging vs opened box).
6. `claim_status` — check contradiction before supported (category, part, and severity must all match).
7. `severity` — visible extent only, never claim adjectives.
8. Consistency and strict JSON output.

## Guardrails (`code/guardrails.py`)

- Canonical enum/boolean/image-ID validation and canonical `risk_flags` ordering; never emit `none` alongside other flags.
- Insufficient evidence never blanks visible findings or decision-citing `supporting_image_ids`.
- Multi-image identity conflict → `valid_image=true`, `evidence_standard_met=false`, `not_enough_information`, `severity=unknown`, cite all conflicting images.
- Single-image `wrong_object` contradiction → `issue_type=unknown`, `object_part=unknown`, severity from the shown object; no `wrong_object_part` or `damage_not_visible`.
- Obstructed interior for a `missing_part` claim → `valid_image=false`, `damage_not_visible`, `cropped_or_obstructed`, `manual_review_required`.
- `non_original_image` → `valid_image=false`; `issue_type=none` → `severity=none` + `damage_not_visible`.
- Taxonomy-aware soft checks (`_COMPATIBLE_ISSUES`) avoid false `claim_mismatch` for granularity variants; `wrong_object_part` requires an actually different claimed part; note/sticker text is not `possible_manipulation` without concrete tampering evidence.
- Complementary views misread as a "consistency conflict" are restored from the requirement checks and observation candidates.
- `user_history_risk` is always derived from `user_history.csv`, never from the model.

### `issue_type` refinements (`code/issue_type_rules.py`)

Called from `apply_guardrails` after the identity-conflict and wrong-object repairs, using the model's `per_image_observations`. Only `issue_type` is ever changed; `severity`, `claim_status`, `valid_image`, `evidence_standard_met`, `object_part`, `supporting_image_ids`, and `risk_flags` are untouched.

1. **Identity conflict**: when `issue_type=unknown` on a multi-image identity conflict, report the highest-severity `(candidate: ...)` visible in any usable image (fixed category rank; ties keep first occurrence), while `severity` stays `unknown`.
2. **Spiderweb glass**: `glass_shatter` → `crack` when observations describe a spiderweb/fracture pattern but lack explicit hole, puncture, detached/separated fragments, loose fragments, or missing pane language.
3. **Low-severity circular surface mark**: `dent` → `scratch` only when `severity=low`, the observation calls it a "circular" indentation/depression/mark/spot, and no deformation/crease/crushing/deep/displacement language appears. This narrow gate disambiguates a small surface mark without affecting genuine dents.

`code/evaluation/offline_check.py` replays cached responses through the pipeline to verify exact reproduction of `evaluation/results/google.csv` and `output.csv`, scores all 8 evaluated columns against `dataset/sample_claims.csv` with zero regressions in the 7 non-`issue_type` fields, and checks archived generations:

```bash
python code/evaluation/offline_check.py --all
```

## Environment variables

Secrets are read from environment variables only (loaded from `.env` by `code/vlm_client.py`; never hardcode or commit keys):

| Variable | Purpose |
|---|---|
| `DEFAULT_PROVIDER` | `google` (default) or `ollama` |
| `GEMINI_API_KEY` | Required for the `google` provider |
| `GEMINI_MODEL` | Gemini model name (e.g. `gemini-3.5-flash-lite`) |
| `GEMINI_MAX_IMAGE_DIM` | Max image dimension in px (default `1024`; `0` disables resizing) |
| `GEMINI_THINKING_BUDGET` | Optional thinking budget for thinking-capable Gemini models |
| `LLM_REQUEST_INTERVAL` | Seconds between requests (default `6`, ≈10 RPM) |
| `LLM_MAX_OUTPUT_TOKENS` | Optional output-token cap |
| `OLLAMA_*` | Ollama provider settings (untouched, optional) |

## Run

```bash
# Full test predictions -> output.csv
python code/main.py

# Evaluate on labeled sample + write evaluation/evaluation_report.md
python code/evaluation/main.py --providers google

# Offline re-evaluation of an existing prediction CSV (no API calls)
python code/evaluation/main.py --pred google=evaluation/results/google.csv

# Offline replay/regression checks on cached VLM responses (no API calls)
python code/evaluation/offline_check.py --all
```

## Caching and invalidation

VLM responses are appended to `debug/<output-stem>_vlm_responses.jsonl`, e.g. `debug/google_vlm_responses.jsonl` for evaluation and `debug/output_vlm_responses.jsonl` for `output.csv`. Each row stores `user_id`, `vlm_response`, and a `cache_key` built from `user_id` + a hash of (claim object, image paths, transcript) + a hash of `SYSTEM_PROMPT`. This:

- keeps multiple claims from the same `user_id` distinct (`review_claim` looks up the full `record` key, not just `user_id`, so `--cached` / `--resume` cannot mix two claims from the same user),
- reuses responses with `--resume` / `--cached` to avoid unnecessary API calls,
- automatically invalidates responses when the prompt changes (guardrail-only changes such as `code/issue_type_rules.py` reuse cached responses safely).

Archive old caches under `debug/archive/` before major prompt or schema changes. Every API attempt (including transient retries) is logged in `logs/vlm_calls.jsonl` for the operational analysis in `evaluation/evaluation_report.md`.
