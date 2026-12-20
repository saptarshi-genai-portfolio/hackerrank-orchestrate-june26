import pandas as pd
import pytest

from code.requirements_filter import filter_requirements


@pytest.fixture(scope="module")
def requirements_df():
    return pd.read_csv("dataset/evidence_requirements.csv")


def ids(rows):
    return [row["requirement_id"] for row in rows]


class TestFilterRequirements:
    def test_object_filter_includes_target_and_all_excludes_others(self, requirements_df):
        rows = filter_requirements(requirements_df, "car", "dent", "door", "img1.jpg")
        got = ids(rows)
        assert "REQ_CAR_BODY_PANEL" in got
        assert "REQ_GENERAL_OBJECT_PART" in got
        assert "REQ_REVIEW_TRUST" in got
        assert not any(req_id.startswith("REQ_LAPTOP") for req_id in got)
        assert not any(req_id.startswith("REQ_PACKAGE") for req_id in got)

    def test_known_issue_narrows_to_matching_family_plus_all(self, requirements_df):
        rows = filter_requirements(requirements_df, "laptop", "crack", "screen", "img1.jpg")
        got = ids(rows)
        assert "REQ_LAPTOP_SCREEN_KEYBOARD_TRACKPAD" in got
        assert "REQ_LAPTOP_BODY_HINGE_PORT" not in got
        assert "REQ_GENERAL_OBJECT_PART" in got
        assert "REQ_REVIEW_TRUST" in got

    def test_unknown_issue_keeps_object_requirements(self, requirements_df):
        rows = filter_requirements(requirements_df, "car", "unknown", "unknown", "img1.jpg")
        got = ids(rows)
        # With unknown part/issue the car mapping still falls back safely; at minimum
        # all-scoped rows remain and result stays valid.
        assert "REQ_GENERAL_OBJECT_PART" in got
        assert "REQ_REVIEW_TRUST" in got
        assert all(r["claim_object"] in {"all", "car"} for r in rows)

    def test_unknown_part_still_returns_valid_dicts(self, requirements_df):
        rows = filter_requirements(requirements_df, "package", "crushed_packaging", "unknown", "img1.jpg")
        assert rows
        assert all(isinstance(row, dict) for row in rows)
        assert "REQ_PACKAGE_EXTERIOR" in ids(rows)

    def test_all_rows_never_dropped(self, requirements_df):
        for obj in ("car", "laptop", "package"):
            rows = filter_requirements(requirements_df, obj, "unknown", "unknown", "a.jpg;b.jpg")
            got = ids(rows)
            assert "REQ_GENERAL_OBJECT_PART" in got
            assert "REQ_GENERAL_MULTI_IMAGE" in got
            assert "REQ_REVIEW_TRUST" in got

    @pytest.mark.parametrize("image_paths", [None, "", "img1.jpg", "a.jpg;b.jpg", "does/not/exist.jpg"])
    def test_image_paths_argument_never_raises(self, requirements_df, image_paths):
        rows = filter_requirements(requirements_df, "car", "dent", "door", image_paths)
        assert isinstance(rows, list)
        assert rows

    def test_unseen_object_returns_only_all_rows(self, requirements_df):
        rows = filter_requirements(requirements_df, "toaster", "dent", "body", "img1.jpg")
        got = ids(rows)
        assert all(r["claim_object"] == "all" for r in rows)
        assert "REQ_GENERAL_OBJECT_PART" in got

    def test_multi_image_car_includes_identity_requirement(self, requirements_df):
        single = ids(filter_requirements(requirements_df, "car", "scratch", "front_bumper", "a.jpg"))
        multi = ids(filter_requirements(requirements_df, "car", "scratch", "front_bumper", "a.jpg;b.jpg"))
        assert "REQ_CAR_IDENTITY_OR_SIDE" not in single
        assert "REQ_CAR_IDENTITY_OR_SIDE" in multi
