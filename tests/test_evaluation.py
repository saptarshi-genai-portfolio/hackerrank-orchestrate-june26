import pandas as pd

from code.evaluation.main import _jaccard, evaluate


def test_jaccard_handles_empty_and_partial_sets():
    assert _jaccard(set(), set()) == 1.0
    assert _jaccard({"a", "b"}, {"b", "c"}) == 1 / 3


def test_evaluate_produces_expected_markdown_sections():
    expected = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "claim_object": "car",
                "valid_image": True,
                "evidence_standard_met": True,
                "claim_status": "supported",
                "issue_type": "dent",
                "object_part": "door",
                "severity": "medium",
                "supporting_image_ids": "img_1",
                "risk_flags": "none",
            },
            {
                "user_id": "u2",
                "claim_object": "package",
                "valid_image": True,
                "evidence_standard_met": True,
                "claim_status": "contradicted",
                "issue_type": "none",
                "object_part": "box",
                "severity": "none",
                "supporting_image_ids": "img_1",
                "risk_flags": "damage_not_visible",
            },
        ]
    )
    pred = expected.copy()
    pred.loc[1, "claim_status"] = "not_enough_information"

    report = evaluate(expected, pred)
    assert "Exact-Match Accuracy" in report
    assert "Macro-F1" in report
    assert "Per-Object Breakdown" in report
    assert "**u1** (`car`): EXACT" in report
    assert "**u2** (`package`): `claim_status`: `contradicted` -> `not_enough_information`" in report
