import csv
import importlib
import json
import sys

import pandas as pd

from code.record_processor import OUTPUT_COLUMNS


def _write_inputs(tmp_path, *, claims_name="claims.csv"):
    claims = tmp_path / claims_name
    history = tmp_path / "user_history.csv"
    requirements = tmp_path / "evidence_requirements.csv"

    pd.DataFrame(
        [
            {
                "user_id": "u1",
                "image_paths": "img_1.jpg",
                "user_claim": "Customer: my door is dented",
                "claim_object": "car",
            }
        ]
    ).to_csv(claims, index=False)

    pd.DataFrame(
        [
            {
                "user_id": "u1",
                "past_claim_count": 0,
                "rejected_claim": 0,
                "last_90_days_claim_count": 0,
                "history_flags": "none",
            }
        ]
    ).to_csv(history, index=False)

    pd.DataFrame(
        [
            {
                "requirement_id": "REQ_GENERAL_OBJECT_PART",
                "claim_object": "all",
                "issue_type": "any",
                "object_part": "any",
                "requires_clear_object": True,
                "requires_clear_damage": True,
                "requires_closeup_damage": False,
                "requires_context_view": False,
                "requires_multi_angle": False,
                "requires_scale_reference": False,
                "requires_non_screenshot": True,
                "severity_min": "low",
                "notes": "test",
            }
        ]
    ).to_csv(requirements, index=False)

    return claims, history, requirements


def _stub_result(row):
    result = {column: "" for column in OUTPUT_COLUMNS}
    result.update(
        {
            "user_id": row["user_id"],
            "image_paths": row["image_paths"],
            "user_claim": row["user_claim"],
            "claim_object": row["claim_object"],
            "claim_status": "supported",
            "evidence_standard_met": True,
            "evidence_standard_met_reason": "ok",
            "risk_flags": "none",
            "issue_type": "dent",
            "object_part": "door",
            "claim_status_justification": "ok",
            "supporting_image_ids": "img_1",
            "valid_image": True,
            "severity": "low",
            "vlm_response": {"ok": True},
        }
    )
    return result


class TestMainCli:
    def test_import_does_not_run_argparse(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["main.py", "--unknown-flag"])
        module = importlib.import_module("code.main")
        reloaded = importlib.reload(module)
        assert reloaded.main is module.main or callable(reloaded.main)

    def test_main_uses_cli_paths(self, monkeypatch, tmp_path):
        import code.main as main_module

        claims, history, requirements = _write_inputs(tmp_path)
        out_path = tmp_path / "sample_output.csv"
        calls = []

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            calls.append((record["user_id"], len(evidence_requirements), vlm_cache is not None))
            return _stub_result(record)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path)]
        )

        main_module.main()

        # 1 live call (writes cache) + 1 cache-backed CSV render pass.
        assert calls == [("u1", 1, False), ("u1", 1, True)]
        assert out_path.exists()

        with out_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        assert list(rows[0].keys()) == list(OUTPUT_COLUMNS)
        assert len(rows) == 1
        assert "vlm_response" not in rows[0]
        assert rows[0]["claim_status"] == "supported"

        sidecar = tmp_path / "debug" / "sample_output_vlm_responses.jsonl"
        assert sidecar.exists()
        lines = sidecar.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        payload = json.loads(lines[0])
        assert payload["user_id"] == "u1"
        assert payload["vlm_response"] == {"ok": True}

    def test_main_defaults(self, monkeypatch, tmp_path):
        import code.main as main_module

        claims, history, requirements = _write_inputs(tmp_path)

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            return _stub_result(record)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "CLAIMS_CSV", claims)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(sys, "argv", ["main.py"])

        main_module.main()

        out_path = tmp_path / "output.csv"
        assert out_path.exists()
        with out_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        assert list(rows[0].keys()) == list(OUTPUT_COLUMNS)

        sidecar = tmp_path / "debug" / "output_vlm_responses.jsonl"
        assert sidecar.exists()
        payload = json.loads(sidecar.read_text(encoding="utf-8").strip())
        assert payload["user_id"] == "u1"

    def test_nested_out_path_creates_parent(self, monkeypatch, tmp_path):
        import code.main as main_module

        claims, history, requirements = _write_inputs(tmp_path)
        out_path = tmp_path / "nested" / "dir" / "out.csv"

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            return _stub_result(record)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path)]
        )

        main_module.main()

        assert out_path.exists()
        with out_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        assert list(rows[0].keys()) == list(OUTPUT_COLUMNS)

        sidecar = tmp_path / "debug" / "out_vlm_responses.jsonl"
        assert sidecar.exists()

    def test_users_filter_runs_only_selected_users(self, monkeypatch, tmp_path):
        import pytest
        import code.main as main_module

        claims = tmp_path / "claims.csv"
        history = tmp_path / "user_history.csv"
        requirements = tmp_path / "evidence_requirements.csv"
        out_path = tmp_path / "filtered.csv"

        pd.DataFrame(
            [
                {"user_id": "user_001", "image_paths": "a.jpg", "user_claim": "c1", "claim_object": "car"},
                {"user_id": "user_002", "image_paths": "b.jpg", "user_claim": "c2", "claim_object": "car"},
                {"user_id": "user_003", "image_paths": "c.jpg", "user_claim": "c3", "claim_object": "car"},
            ]
        ).to_csv(claims, index=False)
        pd.DataFrame(
            [
                {"user_id": "user_001", "past_claim_count": 0, "rejected_claim": 0, "last_90_days_claim_count": 0, "history_flags": "none"},
                {"user_id": "user_002", "past_claim_count": 0, "rejected_claim": 0, "last_90_days_claim_count": 0, "history_flags": "none"},
                {"user_id": "user_003", "past_claim_count": 0, "rejected_claim": 0, "last_90_days_claim_count": 0, "history_flags": "none"},
            ]
        ).to_csv(history, index=False)
        pd.DataFrame(
            [
                {
                    "requirement_id": "REQ_GENERAL_OBJECT_PART",
                    "claim_object": "all",
                    "issue_type": "any",
                    "object_part": "any",
                    "requires_clear_object": True,
                    "requires_clear_damage": True,
                    "requires_closeup_damage": False,
                    "requires_context_view": False,
                    "requires_multi_angle": False,
                    "requires_scale_reference": False,
                    "requires_non_screenshot": True,
                    "severity_min": "low",
                    "notes": "test",
                }
            ]
        ).to_csv(requirements, index=False)

        calls = []

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            calls.append((record["user_id"], vlm_cache is not None))
            return _stub_result(record)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(
            sys,
            "argv",
            ["main.py", "--claims", str(claims), "--out", str(out_path), "--users=user_003, user_001"],
        )

        main_module.main()

        assert calls == [
            ("user_001", False),
            ("user_003", False),
            ("user_001", True),
            ("user_003", True),
        ]
        with out_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert [r["user_id"] for r in rows] == ["user_001", "user_003"]

        # Unmatched user raises clearly
        monkeypatch.setattr(
            sys,
            "argv",
            ["main.py", "--claims", str(claims), "--out", str(out_path), "--users=user_999"],
        )
        with pytest.raises(ValueError, match="No matching records"):
            main_module.main()

        # Blank --users raises clearly
        monkeypatch.setattr(
            sys,
            "argv",
            ["main.py", "--claims", str(claims), "--out", str(out_path), "--users= , "],
        )
        with pytest.raises(ValueError, match="non-empty user_id"):
            main_module.main()


def _write_multi_inputs(tmp_path, user_ids):
    claims = tmp_path / "claims.csv"
    history = tmp_path / "user_history.csv"
    requirements = tmp_path / "evidence_requirements.csv"

    pd.DataFrame(
        [
            {
                "user_id": uid,
                "image_paths": f"{uid}.jpg",
                "user_claim": f"claim {uid}",
                "claim_object": "car",
            }
            for uid in user_ids
        ]
    ).to_csv(claims, index=False)
    pd.DataFrame(
        [
            {
                "user_id": uid,
                "past_claim_count": 0,
                "rejected_claim": 0,
                "last_90_days_claim_count": 0,
                "history_flags": "none",
            }
            for uid in user_ids
        ]
    ).to_csv(history, index=False)
    pd.DataFrame(
        [
            {
                "requirement_id": "REQ_GENERAL_OBJECT_PART",
                "claim_object": "all",
                "issue_type": "any",
                "object_part": "any",
                "requires_clear_object": True,
                "requires_clear_damage": True,
                "requires_closeup_damage": False,
                "requires_context_view": False,
                "requires_multi_angle": False,
                "requires_scale_reference": False,
                "requires_non_screenshot": True,
                "severity_min": "low",
                "notes": "test",
            }
        ]
    ).to_csv(requirements, index=False)
    return claims, history, requirements


class TestIncrementalCacheAndResume:
    def test_cache_appended_incrementally_and_no_csv_on_failure(self, monkeypatch, tmp_path):
        import pytest
        import code.main as main_module

        claims, history, requirements = _write_multi_inputs(tmp_path, ["u1", "u2"])
        out_path = tmp_path / "run.csv"

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            if record["user_id"] == "u2":
                raise RuntimeError("boom on u2")
            result = _stub_result(record)
            result["vlm_response"] = {"step": "u1"}
            return result

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path)]
        )

        with pytest.raises(RuntimeError, match="boom on u2"):
            main_module.main()

        # Cache persisted row 1 immediately; CSV is NOT written on failure.
        sidecar = tmp_path / "debug" / "run_vlm_responses.jsonl"
        assert sidecar.exists()
        rows = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert rows == [{"user_id": "u1", "vlm_response": {"step": "u1"}}]
        assert not out_path.exists()

    def test_resume_skips_cached_users_and_builds_csv_from_cache(self, monkeypatch, tmp_path):
        import code.main as main_module

        claims, history, requirements = _write_multi_inputs(tmp_path, ["u1", "u2"])
        out_path = tmp_path / "run.csv"
        sidecar = tmp_path / "debug" / "run_vlm_responses.jsonl"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(
            json.dumps({"user_id": "u1", "vlm_response": {"from": "cache"}}) + "\n",
            encoding="utf-8",
        )

        live_calls = []
        cached_calls = []

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            if vlm_cache is None:
                live_calls.append(record["user_id"])
                res = _stub_result(record)
                res["vlm_response"] = {"from": "live"}
                return res
            cached_calls.append((record["user_id"], vlm_cache.get(record["user_id"])))
            res = _stub_result(record)
            res["claim_status_justification"] = str(vlm_cache.get(record["user_id"]))
            return res

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path), "--resume"]
        )

        main_module.main()

        assert live_calls == ["u2"]
        assert cached_calls == [
            ("u1", {"from": "cache"}),
            ("u2", {"from": "live"}),
        ]
        cache_rows = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert cache_rows == [
            {"user_id": "u1", "vlm_response": {"from": "cache"}},
            {"user_id": "u2", "vlm_response": {"from": "live"}},
        ]
        with out_path.open(newline="", encoding="utf-8") as handle:
            csv_rows = list(csv.DictReader(handle))
        assert [r["user_id"] for r in csv_rows] == ["u1", "u2"]
        assert csv_rows[0]["claim_status_justification"] == "{'from': 'cache'}"
        assert csv_rows[1]["claim_status_justification"] == "{'from': 'live'}"

    def test_resume_without_existing_cache_starts_fresh(self, monkeypatch, tmp_path):
        import code.main as main_module

        claims, history, requirements = _write_multi_inputs(tmp_path, ["u1"])
        out_path = tmp_path / "fresh.csv"

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            return _stub_result(record)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path), "--resume"]
        )

        main_module.main()
        assert (tmp_path / "debug" / "fresh_vlm_responses.jsonl").exists()
        assert out_path.exists()

    def test_fallback_row_not_written_as_null_in_cache(self, monkeypatch, tmp_path):
        import code.main as main_module

        claims, history, requirements = _write_multi_inputs(tmp_path, ["u1"])
        out_path = tmp_path / "fb.csv"

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            res = _stub_result(record)
            res.pop("vlm_response", None)
            return res

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path)]
        )

        main_module.main()
        assert not (tmp_path / "debug" / "fb_vlm_responses.jsonl").exists()
        assert out_path.exists()

    def test_cached_and_resume_conflict_raises(self, monkeypatch):
        import pytest
        import code.main as main_module

        monkeypatch.setattr(sys, "argv", ["main.py", "--cached", "--resume"])
        with pytest.raises(ValueError, match="Cannot combine --cached and --resume"):
            main_module.main()

    def test_cached_mode_raises_when_cache_missing(self, monkeypatch, tmp_path):
        import pytest
        import code.main as main_module

        claims, history, requirements = _write_multi_inputs(tmp_path, ["u1"])
        out_path = tmp_path / "missing.csv"
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path), "--cached"]
        )
        with pytest.raises(FileNotFoundError):
            main_module.main()

    def test_main_preserves_user_history_fields(self, monkeypatch, tmp_path):
        import code.main as main_module
        from code.schemas import USER_HISTORY_FIELDS

        claims = tmp_path / "claims.csv"
        history = tmp_path / "user_history.csv"
        requirements = tmp_path / "evidence_requirements.csv"
        out_path = tmp_path / "hist.csv"

        pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "image_paths": "u1.jpg",
                    "user_claim": "claim u1",
                    "claim_object": "car",
                }
            ]
        ).to_csv(claims, index=False)
        pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "past_claim_count": 5,
                    "accept_claim": 2,
                    "manual_review_claim": 1,
                    "rejected_claim": 2,
                    "last_90_days_claim_count": 3,
                    "history_flags": "prior_dispute",
                    "history_summary": "Frequent prior claims with disputes.",
                }
            ]
        ).to_csv(history, index=False)
        pd.DataFrame(
            [
                {
                    "requirement_id": "REQ_GENERAL_OBJECT_PART",
                    "claim_object": "all",
                    "issue_type": "any",
                    "object_part": "any",
                    "requires_clear_object": True,
                    "requires_clear_damage": True,
                    "requires_closeup_damage": False,
                    "requires_context_view": False,
                    "requires_multi_angle": False,
                    "requires_scale_reference": False,
                    "requires_non_screenshot": True,
                    "severity_min": "low",
                    "notes": "test",
                }
            ]
        ).to_csv(requirements, index=False)

        seen_records = []

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            if vlm_cache is None:
                seen_records.append(dict(record))
            return _stub_result(record)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path)]
        )

        main_module.main()

        assert len(seen_records) == 1
        rec = seen_records[0]
        for field in USER_HISTORY_FIELDS:
            assert field in rec
        assert rec["past_claim_count"] == 5
        assert rec["rejected_claim"] == 2
        assert rec["last_90_days_claim_count"] == 3
        assert rec["history_flags"] == "prior_dispute"
        assert rec["history_summary"] == "Frequent prior claims with disputes."


class TestMainRetries:
    def test_transient_503_retries_and_succeeds(self, monkeypatch, tmp_path):
        import code.main as main_module

        claims, history, requirements = _write_multi_inputs(tmp_path, ["u1"])
        out_path = tmp_path / "retry.csv"
        sleeps = []
        attempts = {"live": 0}

        class FakeServerError(Exception):
            code = 503

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            if vlm_cache is None:
                attempts["live"] += 1
                if attempts["live"] < 3:
                    raise FakeServerError("503 UNAVAILABLE")
            return _stub_result(record)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(main_module, "_sleep", lambda s: sleeps.append(s))
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path)]
        )

        main_module.main()
        assert attempts["live"] == 3
        assert sleeps == [5.0, 15.0]
        sidecar = tmp_path / "debug" / "retry_vlm_responses.jsonl"
        rows = [json.loads(l) for l in sidecar.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(rows) == 1
        assert out_path.exists()

    def test_non_transient_error_does_not_retry(self, monkeypatch, tmp_path):
        import pytest
        import code.main as main_module

        claims, history, requirements = _write_multi_inputs(tmp_path, ["u1"])
        out_path = tmp_path / "bad.csv"
        sleeps = []
        attempts = {"live": 0}

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            attempts["live"] += 1
            raise ValueError("bad request")

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(main_module, "_sleep", lambda s: sleeps.append(s))
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path)]
        )

        with pytest.raises(ValueError, match="bad request"):
            main_module.main()
        assert attempts["live"] == 1
        assert sleeps == []
        assert not out_path.exists()

    def test_exhausted_retries_preserves_prior_cache_and_skips_csv(self, monkeypatch, tmp_path):
        import pytest
        import code.main as main_module

        claims, history, requirements = _write_multi_inputs(tmp_path, ["u1", "u2"])
        out_path = tmp_path / "exhaust.csv"
        sleeps = []

        def fake_review_claim(record, evidence_requirements, *, vlm_cache=None):
            if record["user_id"] == "u2":
                raise TimeoutError("timed out")
            return _stub_result(record)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main_module, "USER_HISTORY_CSV", history)
        monkeypatch.setattr(main_module, "EVIDENCE_REQUIREMENTS_CSV", requirements)
        monkeypatch.setattr(main_module, "review_claim", fake_review_claim)
        monkeypatch.setattr(main_module, "_sleep", lambda s: sleeps.append(s))
        monkeypatch.setattr(
            sys, "argv", ["main.py", "--claims", str(claims), "--out", str(out_path)]
        )

        with pytest.raises(TimeoutError, match="timed out"):
            main_module.main()
        assert sleeps == [5.0, 15.0, 45.0]
        sidecar = tmp_path / "debug" / "exhaust_vlm_responses.jsonl"
        rows = [json.loads(l) for l in sidecar.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert [r["user_id"] for r in rows] == ["u1"]
        assert not out_path.exists()
