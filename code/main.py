"""Claim review pipeline entry point (orchestrates implemented steps).

This is a thin loop: it joins inputs, calls review_claim() once per row, and
writes output.csv plus a debug sidecar for VLM responses.
"""

from pathlib import Path
import argparse
import csv
import json
import sys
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

from code.orchestrator import review_claim
from code.paths import CLAIMS_CSV, EVIDENCE_REQUIREMENTS_CSV, USER_HISTORY_CSV
from code.record_processor import OUTPUT_COLUMNS


DEBUG_DIR = Path("debug")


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
        "--users",
        default=None,
        help="Optional comma-separated list of user_id values to run (e.g. user_003,user_001).",
    )
    
    args = parser.parse_args()

    print(f"[init] Claims CSV: {args.claims}")
    print(f"[init] Output CSV: {args.out}")
    print(f"[init] Cached mode: {args.cached}")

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

    keep = {"user_id", "image_paths", "user_claim", "claim_object"}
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
    vlm_cache = None
    if args.cached:
        cache_path = DEBUG_DIR / f"{out_path.stem}_vlm_responses.jsonl"
        print(f"[cache] Loading cached VLM responses from {cache_path}")
        vlm_cache = _load_vlm_cache(cache_path)
        print(f"[cache] Loaded {len(vlm_cache)} cached VLM response(s)")

    results = []
    total = len(records)
    print(f"[process] Starting claim review for {total} record(s) (cached={args.cached})")

    for idx, record in enumerate(records, start=1):
        user_id = record.get("user_id")
        claim_object = record.get("claim_object")
        print(
            f"[process] ({idx}/{total}) Reviewing user_id={user_id!r} "
            f"claim_object={claim_object!r}"
        )
        result = review_claim(record, evidence_requirements, vlm_cache=vlm_cache)
        results.append(result)
        print(
            f"[process] ({idx}/{total}) Done user_id={result.get('user_id')!r} "
            f"valid_images={len(result.get('valid_images', []) or [])} "
            f"evidence_standard_met={result.get('evidence_standard_met')!r}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[csv] Writing {len(results)} row(s) to {out_path}")
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=OUTPUT_COLUMNS,
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()
        print(f"[csv] Wrote header ({len(OUTPUT_COLUMNS)} columns)")
        for idx, result in enumerate(results, start=1):
            row_out = {column: result.get(column, "") for column in OUTPUT_COLUMNS}
            writer.writerow(row_out)
            print(
                f"[csv] ({idx}/{len(results)}) Wrote row for user_id={result.get('user_id')!r}"
            )
    print(f"[csv] Finished writing CSV: {out_path}")

    if not args.cached:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        sidecar_path = DEBUG_DIR / f"{out_path.stem}_vlm_responses.jsonl"
        print(f"[jsonl] Writing {len(results)} VLM response row(s) to {sidecar_path}")
        with sidecar_path.open("w", encoding="utf-8") as handle:
            for idx, result in enumerate(results, start=1):
                debug_row = {
                    "user_id": result.get("user_id"),
                    "vlm_response": result.get("vlm_response"),
                }
                handle.write(json.dumps(debug_row, ensure_ascii=False) + "\n")
                print(
                    f"[jsonl] ({idx}/{len(results)}) Wrote VLM response for "
                    f"user_id={result.get('user_id')!r}"
                )
        print(f"[jsonl] Finished writing JSONL: {sidecar_path}")
    else:
        print("[jsonl] Skipping JSONL sidecar write because --cached was passed")


if __name__ == "__main__":
    main()
