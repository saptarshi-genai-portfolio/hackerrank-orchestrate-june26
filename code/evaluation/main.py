"""Evaluation runner & reporter comparing predictions against sample_claims.csv.

Usage:
    # Run code/main.py for every supported provider and write evaluation_report.md:
    python code/evaluation/main.py

    # Run a subset (with optional --resume forwarding):
    python code/evaluation/main.py --providers ollama,google --resume

    # Offline evaluation / comparison of existing CSVs (no VLM calls):
    python code/evaluation/main.py --pred ollama=evaluation/results/ollama.csv --pred google=evaluation/results/google.csv
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code.vlm_client import SUPPORTED_PROVIDERS, _load_env

MAIN_SCRIPT = REPO_ROOT / "code" / "main.py"
DEFAULT_CLAIMS_PATH = REPO_ROOT / "dataset" / "sample_claims.csv"
DEFAULT_LOG_PATH = REPO_ROOT / "logs" / "vlm_calls.jsonl"
DEFAULT_RESULTS_DIR = REPO_ROOT / "evaluation" / "results"
DEFAULT_REPORT_PATH = REPO_ROOT / "evaluation" / "evaluation_report.md"

# Per-provider evaluation settings. Any future provider added to
# code.vlm_client._PROVIDERS automatically inherits interval="6" and
# model_env="<PROVIDER>_MODEL" unless overridden here.
PROVIDER_EVAL_CONFIG: dict[str, dict[str, str]] = {
    "google": {
        "interval": "6",
        "model_env": "GEMINI_MODEL",
    },
    "ollama": {
        "interval": "0",
        "model_env": "OLLAMA_MODEL",
    },
}
DEFAULT_PROVIDER_EVAL_INTERVAL = "6"

EVAL_COLUMNS = (
    "valid_image",
    "evidence_standard_met",
    "claim_status",
    "issue_type",
    "object_part",
    "severity",
    "supporting_image_ids",
    "risk_flags",
)
CLAIM_STATUSES = ("supported", "contradicted", "not_enough_information")


def _provider_config(provider: str) -> dict[str, str]:
    return PROVIDER_EVAL_CONFIG.get(
        provider,
        {
            "interval": DEFAULT_PROVIDER_EVAL_INTERVAL,
            "model_env": f"{provider.upper()}_MODEL",
        },
    )


def _provider_env(provider: str, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess env overrides without ever reading or printing .env."""
    env = dict(os.environ if base_env is None else base_env)
    cfg = _provider_config(provider)
    env["DEFAULT_PROVIDER"] = provider
    env["LLM_REQUEST_INTERVAL"] = cfg["interval"] or DEFAULT_PROVIDER_EVAL_INTERVAL
    return env


def _resolve_model_name(
    provider: str,
    log_summary: dict | None = None,
    env: dict[str, str] | None = None,
) -> str:
    """Resolve display model name dynamically from call logs or process env."""
    if log_summary:
        logged_models = [str(k) for k in (log_summary.get("models") or {}).keys() if k]
        if logged_models:
            return ", ".join(logged_models)
    cfg = _provider_config(provider)
    model_env = cfg.get("model_env")
    if model_env:
        source_env = os.environ if env is None else env
        val = (source_env.get(model_env) or "").strip()
        if val:
            return val
    return "unknown"


def _resolve_providers(raw: str | None) -> list[str]:
    if raw is None:
        return list(SUPPORTED_PROVIDERS)
    requested = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not requested:
        raise ValueError("--providers must include at least one provider name.")
    invalid = [p for p in requested if p not in SUPPORTED_PROVIDERS]
    if invalid:
        allowed = ", ".join(SUPPORTED_PROVIDERS)
        raise ValueError(
            f"Unsupported provider(s) {invalid!r}. Allowed values: {allowed}."
        )
    return list(dict.fromkeys(requested))


def _norm_bool_or_str(value) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    text = str(value).strip()
    low = text.lower()
    if low in ("true", "false"):
        return "True" if low == "true" else "False"
    return text


def _split_set(value) -> set[str]:
    text = _norm_bool_or_str(value)
    if not text or text.lower() == "none":
        return set()
    return {
        item.strip()
        for item in text.split(";")
        if item.strip() and item.strip().lower() != "none"
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def _classification_metrics(
    pairs: list[tuple[str, str]], labels: tuple[str, ...]
) -> tuple[dict, float]:
    per_class = {}
    f1s = []
    for label in labels:
        tp = sum(1 for e, a in pairs if e == label and a == label)
        fp = sum(1 for e, a in pairs if e != label and a == label)
        fn = sum(1 for e, a in pairs if e == label and a != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        support = tp + fn
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        if support > 0:
            f1s.append(f1)
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return per_class, macro_f1


def _count_log_lines(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    with log_path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _load_log_summary(
    log_path: Path, *, start_line: int | None = None, n_rows: int = 0
) -> dict | None:
    if not log_path.exists():
        return None
    entries = []
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    if not entries:
        return None

    if start_line is not None:
        selected = entries[start_line:]
    elif n_rows > 0:
        selected = entries[-n_rows:]
    else:
        selected = entries

    if not selected:
        return None

    models = Counter(e.get("model") for e in selected)
    providers = Counter(e.get("provider") for e in selected)
    statuses = Counter(e.get("status") for e in selected)
    reasons = Counter((e.get("response") or {}).get("done_reason") for e in selected)
    prompt_tokens = sum(
        (
            (e.get("response") or {}).get("prompt_eval_count")
            or ((e.get("response") or {}).get("usage") or {}).get("prompt_token_count")
            or 0
        )
        for e in selected
    )
    output_tokens = sum(
        (
            (e.get("response") or {}).get("eval_count")
            or ((e.get("response") or {}).get("usage") or {}).get("candidates_token_count")
            or 0
        )
        for e in selected
    )
    total_s = sum((e.get("duration_ms") or 0.0) for e in selected) / 1000.0
    image_count = 0
    for e in selected:
        req = e.get("request") or {}
        for m in req.get("messages") or []:
            image_count += len(m.get("images") or [])
        for c in req.get("contents") or []:
            if isinstance(c, dict) and c.get("type") == "image":
                image_count += 1
    return {
        "calls": len(selected),
        "providers": dict(providers),
        "models": dict(models),
        "statuses": dict(statuses),
        "done_reasons": dict(reasons),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "images_processed": image_count,
        "total_runtime_s": total_s,
        "avg_latency_s": total_s / len(selected) if selected else 0.0,
    }


def _cost_note(log_summary: dict | None) -> str:
    if not log_summary:
        return "n/a"
    providers = log_summary.get("providers") or {}
    if "ollama" in providers and len(providers) == 1:
        return "$0.00 (local Ollama)"
    return "Set provider pricing"


def _compute_metrics(expected_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict:
    exp = expected_df.set_index("user_id")
    act = pred_df.set_index("user_id")
    user_ids = [uid for uid in act.index if uid in exp.index]
    if not user_ids:
        raise ValueError("No overlapping user_id rows between expected and prediction CSVs.")

    n = len(user_ids)
    col_hits = {
        col: sum(
            _norm_bool_or_str(exp.loc[u, col]) == _norm_bool_or_str(act.loc[u, col])
            for u in user_ids
        )
        for col in EVAL_COLUMNS
    }
    risk_jacc = (
        sum(
            _jaccard(
                _split_set(exp.loc[u, "risk_flags"]),
                _split_set(act.loc[u, "risk_flags"]),
            )
            for u in user_ids
        )
        / n
    )
    supp_jacc = (
        sum(
            _jaccard(
                _split_set(exp.loc[u, "supporting_image_ids"]),
                _split_set(act.loc[u, "supporting_image_ids"]),
            )
            for u in user_ids
        )
        / n
    )
    pairs = [
        (
            _norm_bool_or_str(exp.loc[u, "claim_status"]),
            _norm_bool_or_str(act.loc[u, "claim_status"]),
        )
        for u in user_ids
    ]
    per_class, macro_f1 = _classification_metrics(pairs, CLAIM_STATUSES)
    return {
        "exp": exp,
        "act": act,
        "user_ids": user_ids,
        "n": n,
        "col_hits": col_hits,
        "risk_jacc": risk_jacc,
        "supp_jacc": supp_jacc,
        "pairs": pairs,
        "per_class": per_class,
        "macro_f1": macro_f1,
    }


def evaluate_comparison(
    expected_df: pd.DataFrame,
    runs: list[tuple[str, pd.DataFrame]],
    *,
    log_summaries: dict[str, dict | None] | None = None,
) -> str:
    """Build a Markdown side-by-side comparison table across 2+ labeled runs."""
    run_metrics = [(label, _compute_metrics(expected_df, df)) for label, df in runs]
    model_names = {
        label: _resolve_model_name(label, (log_summaries or {}).get(label))
        for label, _ in run_metrics
    }
    header = (
        "| Metric | "
        + " | ".join(
            f"`{label}` (`{model_names[label]}`)" if model_names[label] != "unknown" else f"`{label}`"
            for label, _ in run_metrics
        )
        + " |"
    )
    sep = "|---|" + "|".join("---:" for _ in run_metrics) + "|"
    lines = ["## Model Comparison", "", header, sep]

    lines.append(
        "| Model | "
        + " | ".join(f"`{model_names[label]}`" for label, _ in run_metrics)
        + " |"
    )

    for col in EVAL_COLUMNS:
        cells = [
            f"{m['col_hits'][col]}/{m['n']} ({m['col_hits'][col] / m['n'] * 100:.1f}%)"
            for _, m in run_metrics
        ]
        lines.append(f"| `{col}` | " + " | ".join(cells) + " |")

    lines.append(
        "| `claim_status` Macro-F1 | "
        + " | ".join(f"{m['macro_f1']:.3f}" for _, m in run_metrics)
        + " |"
    )
    lines.append(
        "| `risk_flags` mean Jaccard | "
        + " | ".join(f"{m['risk_jacc']:.3f}" for _, m in run_metrics)
        + " |"
    )
    lines.append(
        "| `supporting_image_ids` mean Jaccard | "
        + " | ".join(f"{m['supp_jacc']:.3f}" for _, m in run_metrics)
        + " |"
    )

    if log_summaries:
        lines.append(
            "| Calls | "
            + " | ".join(
                str((log_summaries.get(label) or {}).get("calls", "n/a"))
                for label, _ in run_metrics
            )
            + " |"
        )
        lines.append(
            "| Tokens (in / out / total) | "
            + " | ".join(
                (
                    f"{ls['prompt_tokens']} / {ls['output_tokens']} / {ls['total_tokens']}"
                    if (ls := log_summaries.get(label))
                    else "n/a"
                )
                for label, _ in run_metrics
            )
            + " |"
        )
        lines.append(
            "| Runtime (total / avg) | "
            + " | ".join(
                (
                    f"{ls['total_runtime_s']:.1f}s / {ls['avg_latency_s']:.1f}s"
                    if (ls := log_summaries.get(label))
                    else "n/a"
                )
                for label, _ in run_metrics
            )
            + " |"
        )
        lines.append(
            "| Approx API cost | "
            + " | ".join(_cost_note(log_summaries.get(label)) for label, _ in run_metrics)
            + " |"
        )

    return "\n".join(lines) + "\n"


def _render_detail_section(
    expected_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    heading: str | None = None,
    model_name: str | None = None,
    log_summary: dict | None = None,
) -> list[str]:
    metrics = _compute_metrics(expected_df, pred_df)
    exp = metrics["exp"]
    act = metrics["act"]
    user_ids = metrics["user_ids"]
    n = metrics["n"]

    lines: list[str] = []
    if heading:
        lines.extend([f"## {heading}", ""])

    if model_name:
        lines.append(f"- **Model:** `{model_name}`")
    lines.extend(
        [
            f"- **Rows evaluated:** {n}",
            "",
            "### Exact-Match Accuracy",
            "",
            "| Column | Exact Match | Accuracy |",
            "|---|---:|---:|",
        ]
    )
    for col in EVAL_COLUMNS:
        hits = metrics["col_hits"][col]
        lines.append(f"| `{col}` | {hits}/{n} | {hits / n * 100:.1f}% |")

    lines.extend(
        [
            "",
            f"- **`risk_flags` mean Jaccard:** {metrics['risk_jacc']:.3f}",
            f"- **`supporting_image_ids` mean Jaccard:** {metrics['supp_jacc']:.3f}",
            "",
            f"### `claim_status` Metrics (Macro-F1: {metrics['macro_f1']:.3f})",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label in CLAIM_STATUSES:
        m = metrics["per_class"][label]
        lines.append(
            f"| `{label}` | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |"
        )

    confusion = Counter(metrics["pairs"])
    lines.extend(["", "#### Confusion Matrix (`expected -> predicted`)", ""])
    for (e_val, a_val), count in sorted(confusion.items()):
        lines.append(f"- `{e_val}` -> `{a_val}`: **{count}**")

    lines.extend(
        [
            "",
            "### Per-Object Breakdown",
            "",
            "| Object | n | `valid_image` | `evidence_met` | `claim_status` | `issue_type` | `object_part` | `severity` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for obj in ("car", "laptop", "package"):
        uids = [u for u in user_ids if _norm_bool_or_str(exp.loc[u, "claim_object"]) == obj]
        if not uids:
            continue
        cells = []
        for col in EVAL_COLUMNS[:6]:
            hits = sum(
                _norm_bool_or_str(exp.loc[u, col]) == _norm_bool_or_str(act.loc[u, col])
                for u in uids
            )
            cells.append(f"{hits}/{len(uids)}")
        lines.append(f"| `{obj}` | {len(uids)} | " + " | ".join(cells) + " |")

    if log_summary:
        lines.extend(
            [
                "",
                "### Operational Summary (from `logs/vlm_calls.jsonl`)",
                "",
                f"- **Calls analyzed:** {log_summary['calls']}",
                f"- **Providers:** `{log_summary['providers']}`",
                f"- **Models:** `{log_summary['models']}`",
                f"- **Statuses:** `{log_summary['statuses']}` · **Stop reasons:** `{log_summary['done_reasons']}`",
                f"- **Images processed:** {log_summary['images_processed']}",
                f"- **Tokens:** prompt={log_summary['prompt_tokens']}, output={log_summary['output_tokens']}, total={log_summary['total_tokens']}",
                f"- **Runtime:** {log_summary['total_runtime_s']:.1f}s total ({log_summary['avg_latency_s']:.1f}s avg/call)",
                f"- **Approx API cost:** {_cost_note(log_summary)}",
            ]
        )

    lines.extend(["", "### Per-Row Diffs", ""])
    for u in user_ids:
        diffs = []
        for col in EVAL_COLUMNS:
            ev = _norm_bool_or_str(exp.loc[u, col])
            av = _norm_bool_or_str(act.loc[u, col])
            if ev != av:
                diffs.append(f"`{col}`: `{ev}` -> `{av}`")
        obj = _norm_bool_or_str(exp.loc[u, "claim_object"])
        if diffs:
            lines.append(f"- **{u}** (`{obj}`): " + "; ".join(diffs))
        else:
            lines.append(f"- **{u}** (`{obj}`): EXACT")

    return lines


def evaluate(
    expected_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    log_summary: dict | None = None,
    comparison_runs: list[tuple[str, pd.DataFrame]] | None = None,
    log_summaries: dict[str, dict | None] | None = None,
    failures: list[tuple[str, int]] | None = None,
    include_all_sections: bool = False,
) -> str:
    lines = ["# Evaluation Report", ""]
    if comparison_runs and len(comparison_runs) >= 2:
        lines.append(
            evaluate_comparison(
                expected_df, comparison_runs, log_summaries=log_summaries
            ).rstrip()
        )
        lines.append("")

    if failures:
        lines.extend(["## Failed Providers", ""])
        for provider, code in failures:
            model_name = _resolve_model_name(
                provider, (log_summaries or {}).get(provider)
            )
            lines.append(
                f"- **`{provider}`** (model: `{model_name}`): exited with status `{code}`"
            )
        lines.append("")

    if include_all_sections and comparison_runs:
        for label, df in comparison_runs:
            ls = log_summaries.get(label) if log_summaries else None
            model_name = _resolve_model_name(label, ls)
            lines.extend(
                _render_detail_section(
                    expected_df,
                    df,
                    heading=f"Provider: `{label}` (model: `{model_name}`)",
                    model_name=model_name,
                    log_summary=ls,
                )
            )
            lines.append("")
    else:
        single_models = [str(k) for k in ((log_summary or {}).get("models") or {}).keys() if k]
        lines.extend(
            _render_detail_section(
                expected_df,
                pred_df,
                model_name=", ".join(single_models) if single_models else None,
                log_summary=log_summary,
            )
        )

    return "\n".join(lines).rstrip() + "\n"


def _parse_pred_spec(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, path_str = spec.split("=", 1)
        label = label.strip()
        path = Path(path_str.strip())
        if not label or not path_str.strip():
            raise ValueError(f"Invalid --pred spec {spec!r}; expected label=path or path.")
        return label, path
    path = Path(spec.strip())
    return path.stem, path


def _run_provider(
    provider: str,
    claims_path: Path,
    out_path: Path,
    log_path: Path,
    *,
    resume: bool = False,
) -> tuple[int, dict | None]:
    """Run ``code/main.py`` for one provider using env overrides only."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(MAIN_SCRIPT),
        "--claims",
        str(claims_path),
        "--out",
        str(out_path),
    ]
    if resume:
        cmd.append("--resume")

    env = _provider_env(provider)
    print(
        f"[eval] Running provider={provider!r} "
        f"(LLM_REQUEST_INTERVAL={env['LLM_REQUEST_INTERVAL']}) -> {out_path}"
    )
    start_line = _count_log_lines(log_path)
    completed = subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=False)
    log_summary = _load_log_summary(log_path, start_line=start_line)
    return completed.returncode, log_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run code/main.py across all supported providers on sample_claims.csv "
            "and generate a comparison report, or pass --pred for offline evaluation."
        )
    )
    parser.add_argument(
        "--expected",
        default=str(DEFAULT_CLAIMS_PATH),
        help="Path to labeled expected CSV (default: dataset/sample_claims.csv).",
    )
    parser.add_argument(
        "--pred",
        action="append",
        default=None,
        help=(
            "Offline mode: prediction CSV path or label=path. Pass multiple times "
            "for a Model Comparison table without running code/main.py."
        ),
    )
    parser.add_argument(
        "--providers",
        default=None,
        help=(
            "Comma-separated subset of providers to run when --pred is omitted "
            f"(default: all supported: {', '.join(SUPPORTED_PROVIDERS)})."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Forward --resume to code/main.py for each provider run.",
    )
    parser.add_argument(
        "--results-dir",
        default=str(DEFAULT_RESULTS_DIR),
        help="Directory for per-provider evaluation CSVs (default: evaluation/results).",
    )
    parser.add_argument(
        "--log",
        default=str(DEFAULT_LOG_PATH),
        help="JSONL call log path for operational metrics (default: logs/vlm_calls.jsonl).",
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT_PATH),
        help="Markdown output path for the report (default: evaluation/evaluation_report.md).",
    )
    args = parser.parse_args()
    # Load .env dynamically via the shared loader (override=False; no-op in tests).
    _load_env()

    expected_path = Path(args.expected)
    expected_df = pd.read_csv(expected_path)
    log_path = Path(args.log)

    if args.pred:
        runs = [
            (label, pd.read_csv(path))
            for label, path in (_parse_pred_spec(s) for s in args.pred)
        ]
        _, primary_df = runs[-1]
        log_summary = _load_log_summary(log_path, n_rows=len(primary_df))
        report = evaluate(
            expected_df,
            primary_df,
            log_summary=log_summary,
            comparison_runs=runs if len(runs) >= 2 else None,
        )
    else:
        providers = _resolve_providers(args.providers)
        results_dir = Path(args.results_dir)
        runs = []
        log_summaries: dict[str, dict | None] = {}
        failures: list[tuple[str, int]] = []

        for provider in providers:
            out_csv = results_dir / f"{provider}.csv"
            returncode, summary = _run_provider(
                provider, expected_path, out_csv, log_path, resume=args.resume
            )
            if returncode != 0 or not out_csv.exists():
                print(
                    f"[eval] Provider {provider!r} failed (exit code {returncode}); continuing."
                )
                failures.append((provider, returncode))
                continue
            runs.append((provider, pd.read_csv(out_csv)))
            log_summaries[provider] = summary

        if not runs:
            lines = ["# Evaluation Report", "", "## Failed Providers", ""]
            for provider, code in failures:
                model_name = _resolve_model_name(
                    provider, log_summaries.get(provider)
                )
                lines.append(
                    f"- **`{provider}`** (model: `{model_name}`): exited with status `{code}`"
                )
            report = "\n".join(lines) + "\n"
            if args.report:
                out_path = Path(args.report)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(report, encoding="utf-8")
            raise SystemExit(1)

        _, primary_df = runs[-1]
        report = evaluate(
            expected_df,
            primary_df,
            log_summary=log_summaries.get(runs[-1][0]),
            comparison_runs=runs,
            log_summaries=log_summaries,
            failures=failures or None,
            include_all_sections=True,
        )

    if args.report:
        out_path = Path(args.report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Wrote evaluation report to {out_path}")
    print(report)


if __name__ == "__main__":
    main()
