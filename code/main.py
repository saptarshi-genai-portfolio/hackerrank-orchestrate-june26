"""Claim review pipeline entry point (orchestrates implemented steps).

This is a thin loop: it joins inputs, calls review_claim() once per row, and
writes output.csv plus a debug sidecar for VLM responses.
"""

from pathlib import Path
import csv
import json
import sys

# Support both `python -m code.main` and `python code/main.py` from repo root.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from code.orchestrator import review_claim
from code.paths import CLAIMS_CSV, EVIDENCE_REQUIREMENTS_CSV, USER_HISTORY_CSV
from code.record_processor import OUTPUT_COLUMNS


DATASET_ROOT = Path("dataset")
OUTPUT_CSV = Path("output.csv")
DEBUG_DIR = Path("debug")
DEBUG_VLM_RESPONSES = DEBUG_DIR / "vlm_responses.jsonl"


def main():
    claims_data = pd.read_csv(CLAIMS_CSV)
    user_history_data = pd.read_csv(USER_HISTORY_CSV)
    evidence_requirements = pd.read_csv(EVIDENCE_REQUIREMENTS_CSV)

    claims_joined = pd.merge(
        claims_data,
        user_history_data,
        on="user_id",
        how="left",
        validate="many_to_one",
    )
    records = claims_joined.to_dict(orient="records")

    results = []
    for record in records:
        results.append(review_claim(record, evidence_requirements))

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        # TODO step 5b: VLM output is in record['vlm_response']; decision columns
        # are not final yet.
        for result in results:
            writer.writerow({column: result.get(column, "") for column in OUTPUT_COLUMNS})

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    with DEBUG_VLM_RESPONSES.open("w", encoding="utf-8") as handle:
        for result in results:
            debug_row = {
                "user_id": result.get("user_id"),
                "vlm_response": result.get("vlm_response"),
            }
            handle.write(json.dumps(debug_row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
