import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from code.evaluation import main as eval_main
from code.evaluation.main import (
    _jaccard,
    _parse_pred_spec,
    _provider_env,
    _resolve_model_name,
    _resolve_providers,
    evaluate,
    evaluate_comparison,
)
from code.vlm_client import SUPPORTED_PROVIDERS


def test_jaccard_handles_empty_and_partial_sets():
    assert _jaccard(set(), set()) == 1.0
    assert _jaccard({"a", "b"}, {"b", "c"}) == 1 / 3


def test_parse_pred_spec():
    label, path = _parse_pred_spec("gemma3:4b=debug/out.csv")
    assert label == "gemma3:4b"
    assert str(path) == "debug/out.csv"
    label2, path2 = _parse_pred_spec("debug/out-gemini-35.csv")
    assert label2 == "out-gemini-35"
    assert str(path2) == "debug/out-gemini-35.csv"


def test_evaluate_comparison_table():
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
            }
        ]
    )
    wrong = expected.copy()
    wrong.loc[0, "claim_status"] = "contradicted"

    table = evaluate_comparison(expected, [("run_a", wrong), ("run_b", expected)])
    assert "| Metric | `run_a` | `run_b` |" in table
    assert "| Model | `unknown` | `unknown` |" in table
    assert "| `claim_status` | 0/1 (0.0%) | 1/1 (100.0%) |" in table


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


def _synthetic_sample_df():
    return pd.DataFrame(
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
            }
        ]
    )


def test_provider_env_sets_expected_defaults():
    base = {"EXISTING_VAR": "keep"}
    google_env = _provider_env("google", base_env=base)
    assert google_env["DEFAULT_PROVIDER"] == "google"
    assert google_env["LLM_REQUEST_INTERVAL"] == "6"
    assert google_env["EXISTING_VAR"] == "keep"

    ollama_env = _provider_env("ollama", base_env=base)
    assert ollama_env["DEFAULT_PROVIDER"] == "ollama"
    assert ollama_env["LLM_REQUEST_INTERVAL"] == "0"

    future_env = _provider_env("anthropic", base_env=base)
    assert future_env["DEFAULT_PROVIDER"] == "anthropic"
    assert future_env["LLM_REQUEST_INTERVAL"] == "6"


def test_resolve_model_name_prefers_logs_then_env_then_default():
    # Logged model always wins.
    assert (
        _resolve_model_name(
            "ollama",
            log_summary={"models": {"gemma3:4b": 5}},
            env={"OLLAMA_MODEL": "other"},
        )
        == "gemma3:4b"
    )
    # Env key fallback without reading .env.
    assert _resolve_model_name("ollama", env={"OLLAMA_MODEL": "qwen2.5vl:7b"}) == "qwen2.5vl:7b"
    assert _resolve_model_name("google", env={"GEMINI_MODEL": "gemini-3.5-flash-lite"}) == "gemini-3.5-flash-lite"
    # Future provider follows <PROVIDER>_MODEL convention.
    assert _resolve_model_name("anthropic", env={"ANTHROPIC_MODEL": "claude-sonnet"}) == "claude-sonnet"
    # Unset env yields "unknown" (no hardcoded model names in evaluation/main.py).
    assert _resolve_model_name("google", env={}) == "unknown"
    assert _resolve_model_name("ollama", env={}) == "unknown"


def test_invalid_provider_filter_raises():
    with pytest.raises(ValueError, match="Unsupported provider"):
        _resolve_providers("nonexistent_provider")
    with pytest.raises(ValueError, match="at least one"):
        _resolve_providers(" , ")


def test_zero_arg_runs_all_supported_providers_and_writes_report(monkeypatch, tmp_path):
    expected_path = tmp_path / "sample.csv"
    results_dir = tmp_path / "results"
    log_path = tmp_path / "vlm_calls.jsonl"
    report_path = tmp_path / "evaluation_report.md"
    expected_df = _synthetic_sample_df()
    expected_df.to_csv(expected_path, index=False)

    # Pre-existing stale log entry that must NOT be mixed into provider stats.
    log_path.write_text(
        json.dumps({"provider": "stale", "model": "old", "status": "ok", "duration_ms": 99999})
        + "\n",
        encoding="utf-8",
    )

    seen_calls = []

    def fake_run(cmd, env=None, cwd=None, check=False):
        provider = env["DEFAULT_PROVIDER"]
        seen_calls.append((provider, env["LLM_REQUEST_INTERVAL"], cmd))
        out_csv = Path(cmd[cmd.index("--out") + 1])
        pred_df = expected_df.copy()
        if provider == "ollama":
            pred_df.loc[0, "severity"] = "high"
        pred_df.to_csv(out_csv, index=False)

        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "provider": provider,
                        "model": f"{provider}-model",
                        "status": "ok",
                        "duration_ms": 1000.0 if provider == "google" else 5000.0,
                        "request": {"messages": [{"images": [{"__redacted_image__": True}]}]},
                        "response": {
                            "done_reason": "stop",
                            "prompt_eval_count": 100,
                            "eval_count": 20,
                        },
                    }
                )
                + "\n"
            )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_main.subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--expected",
            str(expected_path),
            "--results-dir",
            str(results_dir),
            "--log",
            str(log_path),
            "--report",
            str(report_path),
        ],
    )

    eval_main.main()

    assert [c[0] for c in seen_calls] == list(SUPPORTED_PROVIDERS)
    intervals = {c[0]: c[1] for c in seen_calls}
    assert intervals["google"] == "6"
    assert intervals["ollama"] == "0"

    report = report_path.read_text(encoding="utf-8")
    assert "## Model Comparison" in report
    assert "`google` (`google-model`)" in report
    assert "`ollama` (`ollama-model`)" in report
    assert "| Model | `google-model` | `ollama-model` |" in report
    assert "old" not in report  # stale log line excluded by offset slicing
    assert "## Provider: `google` (model: `google-model`)" in report
    assert "## Provider: `ollama` (model: `ollama-model`)" in report
    assert "$0.00 (local Ollama)" in report


def test_one_provider_failure_continues_and_reports_failure(monkeypatch, tmp_path):
    expected_path = tmp_path / "sample.csv"
    results_dir = tmp_path / "results"
    log_path = tmp_path / "vlm_calls.jsonl"
    report_path = tmp_path / "evaluation_report.md"
    expected_df = _synthetic_sample_df()
    expected_df.to_csv(expected_path, index=False)

    def fake_run(cmd, env=None, cwd=None, check=False):
        provider = env["DEFAULT_PROVIDER"]
        if provider == "google":
            return SimpleNamespace(returncode=2)
        out_csv = Path(cmd[cmd.index("--out") + 1])
        expected_df.to_csv(out_csv, index=False)
        return SimpleNamespace(returncode=0)

    monkeypatch.setenv("GEMINI_MODEL", "env-gemini-model")
    monkeypatch.setenv("OLLAMA_MODEL", "env-ollama-model")
    monkeypatch.setattr(eval_main.subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--expected",
            str(expected_path),
            "--results-dir",
            str(results_dir),
            "--log",
            str(log_path),
            "--report",
            str(report_path),
        ],
    )

    eval_main.main()
    report = report_path.read_text(encoding="utf-8")
    assert "## Failed Providers" in report
    assert "**`google`** (model: `env-gemini-model`): exited with status `2`" in report
    assert "## Provider: `ollama` (model: `env-ollama-model`)" in report
