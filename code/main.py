"""Claim review pipeline entry point (orchestrates implemented steps).

This is a thin loop: it joins inputs, calls review_claim() once per row, and
writes output.csv plus a debug sidecar for VLM responses.
"""

from pathlib import Path
import argparse
import csv
import json
import sys
import time
root = str(Path(__file__).resolve().parent.parent)
if root not in sys.path:
    sys.path.insert(0, root)

# Remove Python's cached stdlib `code` module (loaded by debugpy)
# so Python resolves `code` to this project's `code/` package instead.
if "code" in sys.modules and not hasattr(sys.modules["code"], "__path__"):
    del sys.modules["code"]

# Support both `python -m code.main` and `python code/main.py` from repo root.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from code.orchestrator import _lookup_cached_vlm, review_claim, row_cache_key
from code.paths import CLAIMS_CSV, EVIDENCE_REQUIREMENTS_CSV, USER_HISTORY_CSV
from code.providers import VLMEmptyResponse
from code.record_processor import OUTPUT_COLUMNS
from code.schemas import USER_HISTORY_FIELDS


DEBUG_DIR = Path("debug")
_sleep = time.sleep
_MAX_RETRY_ATTEMPTS = 4
_RETRY_BASE_DELAY_S = 5.0
_RETRY_MAX_DELAY_S = 60.0
_TRANSIENT_HTTP_CODES = frozenset({429, 500, 503, 504})
_TRANSIENT_ERROR_MARKERS = (
    "503 unavailable",
    "429 resource_exhausted",
    "500 internal",
    "504 deadline_exceeded",
    "temporarily unavailable",
)


def _is_transient_error(exc: Exception) -> bool:
    """Return True for retryable provider spikes, timeouts, and runner aborts."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, VLMEmptyResponse) and "done=False" in str(exc):
        return True
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in _TRANSIENT_HTTP_CODES:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_ERROR_MARKERS)


def _review_with_retry(
    record: dict,
    evidence_requirements,
    *,
    max_attempts: int = _MAX_RETRY_ATTEMPTS,
    base_delay: float = _RETRY_BASE_DELAY_S,
    max_delay: float = _RETRY_MAX_DELAY_S,
) -> dict:
    """Call ``review_claim`` with exponential backoff on transient errors."""
    user_id = record.get("user_id")
    for attempt in range(1, max_attempts + 1):
        try:
            return review_claim(record, evidence_requirements, vlm_cache=None)
        except Exception as exc:
            if not _is_transient_error(exc) or attempt >= max_attempts:
                raise
            delay = min(max_delay, base_delay * (3 ** (attempt - 1)))
            print(
                f"[retry] ({attempt}/{max_attempts}) user_id={user_id!r} "
                f"transient error ({type(exc).__name__}); sleeping {delay:.1f}s..."
            )
            _sleep(delay)
    raise AssertionError("unreachable")


def _cache_path_for(out_path: Path) -> Path:
    return DEBUG_DIR / f"{out_path.stem}_vlm_responses.jsonl"


def _append_vlm_cache_row(cache_path: Path, record, vlm_response) -> None:
    """Append one VLM response row to the JSONL cache and flush immediately."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    debug_row = {
        "user_id": record.get("user_id"),
        "cache_key": row_cache_key(record),
        "vlm_response": vlm_response,
    }
    with cache_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(debug_row, ensure_ascii=False) + "\n")
        handle.flush()


def _write_csv_from_cache(
    records: list[dict],
    evidence_requirements,
    cache_path: Path,
    out_path: Path,
) -> None:
    """Load the persisted JSONL cache and generate the output CSV from it."""
    cache = _load_vlm_cache(cache_path) if cache_path.exists() else {}
    print(f"[csv] Loaded {len(cache)} cached VLM response(s) from {cache_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[csv] Writing {len(records)} row(s) to {out_path}")
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=OUTPUT_COLUMNS,
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()
        print(f"[csv] Wrote header ({len(OUTPUT_COLUMNS)} columns)")
        for idx, record in enumerate(records, start=1):
            result = review_claim(record, evidence_requirements, vlm_cache=cache)
            row_out = {column: result.get(column, "") for column in OUTPUT_COLUMNS}
            writer.writerow(row_out)
            print(
                f"[csv] ({idx}/{len(records)}) Wrote row for user_id={result.get('user_id')!r}"
            )
    print(f"[csv] Finished writing CSV: {out_path}")


def _load_vlm_cache(cache_path: Path) -> dict:
    """Load cached VLM responses from a JSONL file keyed by user_id.

    Expected row shape: {"user_id": ..., "vlm_response": ...}
    """
    if not cache_path.exists():
        raise FileNotFoundError(f"Cached VLM responses not found: {cache_path}")

    cache = {}
    with cache_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "user_id" not in row:
                raise ValueError(
                    f"Cache row missing 'user_id' at {cache_path}:{line_no}"
                )
            cache[row["user_id"]] = row.get("vlm_response")
            key = row.get("cache_key")
            if isinstance(key, str) and key:
                cache[key] = row.get("vlm_response")
    return cache


def main():
    parser = argparse.ArgumentParser(description="Run the claim review pipeline.")
    parser.add_argument(
        "--claims",
        default=str(CLAIMS_CSV),
        help="Input claims CSV path (default: dataset/claims.csv).",
    )
    parser.add_argument(
        "--out",
        default="output.csv",
        help="Output CSV path to write (default: output.csv).",
    )
    parser.add_argument(
        "--cached",
        action="store_true",
        help=(
            "Bypass VLM calls and load responses from "
            "debug/{out_filename}__vlm_responses.jsonl instead."
        ),
    )

    parser.add_argument(
        "--live",
        dest="cached",
        action="store_false",
        help="Force live VLM calls (explicit opposite of --cached).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from existing debug/{out_stem}_vlm_responses.jsonl if present, "
            "skipping already-cached user_id values and appending new responses."
        ),
    )
    parser.add_argument(
        "--users",
        default=None,
        help="Optional comma-separated list of user_id values to run (e.g. user_003,user_001).",
    )
    
    args = parser.parse_args()
    if args.cached and args.resume:
        raise ValueError("Cannot combine --cached and --resume.")

    print(f"[init] Claims CSV: {args.claims}")
    print(f"[init] Output CSV: {args.out}")
    print(f"[init] Cached mode: {args.cached}")
    print(f"[init] Resume mode: {args.resume}")

    claims_data = pd.read_csv(args.claims)
    user_history_data = pd.read_csv(USER_HISTORY_CSV)
    evidence_requirements = pd.read_csv(EVIDENCE_REQUIREMENTS_CSV)
    print(
        f"[init] Loaded inputs: claims={len(claims_data)} "
        f"user_history={len(user_history_data)} "
        f"evidence_requirements={len(evidence_requirements)}"
    )

    claims_joined = pd.merge(
        claims_data,
        user_history_data,
        on="user_id",
        how="left",
        validate="many_to_one",
    )
    records = claims_joined.to_dict(orient="records")
    print(f"[init] Joined records: {len(records)}")

    keep = {"user_id", "image_paths", "user_claim", "claim_object", *USER_HISTORY_FIELDS}
    records = [{k: v for k, v in item.items() if k in keep} for item in records]

    if args.users is not None:
        requested = [u.strip() for u in args.users.split(",") if u.strip()]
        if not requested:
            raise ValueError("--users must include at least one non-empty user_id.")
        requested_set = set(requested)
        records = [
            item for item in records if str(item.get("user_id", "")).strip() in requested_set
        ]
        found_set = {str(item.get("user_id", "")).strip() for item in records}
        missing = [u for u in requested if u not in found_set]
        if missing:
            print(f"[warn] Requested user_id(s) not found in claims CSV: {missing}")
        if not records:
            raise ValueError(
                f"No matching records found for --users={requested!r} in {args.claims}."
            )
        print(f"[init] Filtered records by --users: {len(records)}")

    out_path = Path(args.out)
    cache_path = _cache_path_for(out_path)
    vlm_cache: dict = {}

    if args.cached:
        print(f"[cache] Loading cached VLM responses from {cache_path}")
        vlm_cache = _load_vlm_cache(cache_path)
        print(f"[cache] Loaded {len(vlm_cache)} cached VLM response(s)")
    elif args.resume:
        if cache_path.exists():
            print(f"[resume] Loading existing cache from {cache_path}")
            vlm_cache = _load_vlm_cache(cache_path)
            print(f"[resume] Found {len(vlm_cache)} cached VLM response(s)")
        else:
            print(f"[resume] No existing cache at {cache_path}; starting fresh")
    else:
        if cache_path.exists():
            cache_path.unlink()

    if not args.cached:
        total = len(records)
        print(
            f"[process] Starting claim review for {total} record(s) "
            f"(resume={args.resume})"
        )
        for idx, record in enumerate(records, start=1):
            user_id = record.get("user_id")
            claim_object = record.get("claim_object")
            if args.resume and _lookup_cached_vlm(vlm_cache, record) is not None:
                print(
                    f"[resume] ({idx}/{total}) Skipping cached user_id={user_id!r}"
                )
                continue

            print(
                f"[process] ({idx}/{total}) Reviewing user_id={user_id!r} "
                f"claim_object={claim_object!r}"
            )
            result = _review_with_retry(record, evidence_requirements)
            vlm_response = result.get("vlm_response")
            if vlm_response is not None:
                _append_vlm_cache_row(cache_path, record, vlm_response)
                vlm_cache[row_cache_key(record)] = vlm_response
                print(
                    f"[jsonl] ({idx}/{total}) Appended VLM response for "
                    f"user_id={result.get('user_id')!r} to {cache_path}"
                )
            print(
                f"[process] ({idx}/{total}) Done user_id={result.get('user_id')!r} "
                f"valid_images={len(result.get('valid_images', []) or [])} "
                f"evidence_standard_met={result.get('evidence_standard_met')!r}"
            )
    else:
        print("[jsonl] Skipping live VLM calls and cache writes because --cached was passed")

    # Always generate the CSV from the persisted JSONL cache once the loop succeeds.
    _write_csv_from_cache(records, evidence_requirements, cache_path, out_path)


if __name__ == "__main__":
    main()
