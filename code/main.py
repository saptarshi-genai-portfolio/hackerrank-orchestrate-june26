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

from code.image_checks import load_and_validate_images
from code.intent import extract_intent
from code.paths import CLAIMS_CSV, EVIDENCE_REQUIREMENTS_CSV, USER_HISTORY_CSV
from code.requirements_filter import filter_requirements


DATASET_ROOT = Path("dataset")

OUTPUT_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]


def fallback_output(row, reason="No valid/readable images were provided."):
    """Safe output when no submitted image can be used for review."""
    return {
        "user_id": row.get("user_id"),
        "image_paths": row.get("image_paths"),
        "user_claim": row.get("user_claim"),
        "claim_object": row.get("claim_object"),
        "evidence_standard_met": False,
        "evidence_standard_met_reason": reason,
        "risk_flags": "none",
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "No valid image evidence could be loaded for review.",
        "supporting_image_ids": "none",
        "valid_image": False,
        "severity": "unknown",
    }


def process_record(row, evidence_requirements, dataset_root=DATASET_ROOT):
    """Run steps 1-3 for one claim row.

    Returns a fallback output dict when no valid image exists. Otherwise returns
    the in-progress record containing extracted intent and validated images.
    """
    record = dict(row)

    # Step 1: extract intent from user_claim (regex, no LLM).
    intent = extract_intent(record["user_claim"], record["claim_object"])
    record.update(intent)

    # Step 2: filter evidence_requirements by claim_object + issue family.
    record["applicable_requirements"] = filter_requirements(
        evidence_requirements,
        record["claim_object"],
        record["claimed_issue_type"],
        record["claimed_object_part"],
        record["image_paths"],
    )

    # Step 3: load and validate images.
    valid_images, invalid_paths = load_and_validate_images(
        record.get("image_paths"), dataset_root
    )
    record["valid_images"] = valid_images
    record["invalid_image_paths"] = invalid_paths

    if not valid_images:
        return fallback_output(record)

    return record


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
