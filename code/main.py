"""Claim review pipeline entry point (orchestrates implemented steps).

Step 1 extracts what the *user says* is wrong. Step 2 selects the minimum
image-evidence requirements that apply to that claim. Neither step inspects
images or calls an LLM; those come later.
"""

import pandas as pd

from intent import extract_intent
from paths import CLAIMS_CSV, EVIDENCE_REQUIREMENTS_CSV, USER_HISTORY_CSV
from requirements_filter import filter_requirements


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
        # Step 1: extract intent from user_claim (regex, no LLM).
        intent = extract_intent(record["user_claim"], record["claim_object"])
        record.update(intent)

        # Step 2: filter evidence_requirements by claim_object + issue family.
        applicable = filter_requirements(
            evidence_requirements,
            record["claim_object"],
            record["claimed_issue_type"],
            record["claimed_object_part"],
            record["image_paths"],
        )
        record["applicable_requirements"] = applicable
        requirement_ids = "; ".join(item["requirement_id"] for item in applicable)
        print(
            f"{record['user_id']}: "
            f"{intent['claimed_issue_type']} / {intent['claimed_object_part']} "
            f"-> {requirement_ids}"
        )


if __name__ == "__main__":
    main()
