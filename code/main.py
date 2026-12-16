"""Claim review pipeline entry point (orchestrates implemented steps).

Step 1 extracts what the *user says* is wrong. Step 2 selects the minimum
image-evidence requirements that apply to that claim. Step 3 loads and
validates the submitted images. No image-content inspection or LLM call yet.
"""

from pathlib import Path
import sys

# Support both `python -m code.main` and `python code/main.py` from repo root.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from code.paths import CLAIMS_CSV, EVIDENCE_REQUIREMENTS_CSV, USER_HISTORY_CSV
from code.record_processor import (
    DATASET_ROOT,
    OUTPUT_COLUMNS,
    fallback_output,
    process_record,
)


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

    for record in records:
        result = process_record(record, evidence_requirements, DATASET_ROOT)
        requirement_ids = "; ".join(
            item["requirement_id"] for item in result.get("applicable_requirements", [])
        )
        if "valid_images" in result:
            image_ids = "; ".join(image["image_id"] for image in result["valid_images"])
            invalid_count = len(result.get("invalid_image_paths", []))
            print(
                f"{result['user_id']}: "
                f"{result.get('claimed_issue_type')}/{result.get('claimed_object_part')} "
                f"valid=[{image_ids}] invalid={invalid_count} reqs=[{requirement_ids}]"
            )
        else:
            print(
                f"{result['user_id']}: fallback "
                f"status={result['claim_status']} valid_image={result['valid_image']}"
            )


if __name__ == "__main__":
    main()
