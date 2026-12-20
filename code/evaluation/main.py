"""Evaluation script comparing prediction CSV against labeled sample_claims.csv.

Usage:
    python code/evaluation/main.py --pred debug/out.csv
    python code/evaluation/main.py --pred debug/out.csv --report evaluation/evaluation_report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
    return {item.strip() for item in text.split(";") if item.strip() and item.strip().lower() != "none"}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def _classification_metrics(pairs: list[tuple[str, str]], labels: tuple[str, ...]) -> tuple[dict, float]:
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


def _load_log_summary(log_path: Path, n_rows: int) -> dict | None:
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
    recent = entries[-n_rows:] if n_rows > 0 else entries
    models = Counter(e.get("model") for e in recent)
    providers = Counter(e.get("provider") for e in recent)
    statuses = Counter(e.get("status") for e in recent)
    reasons = Counter((e.get("response") or {}).get("done_reason") for e in recent)
    prompt_tokens = sum(((e.get("response") or {}).get("prompt_eval_count") or (e.get("response") or {}).get("usage", {}).get("prompt_token_count") or 0) for e in recent)
    output_tokens = sum(((e.get("response") or {}).get("eval_count") or (e.get("response") or {}).get("usage", {}).get("candidates_token_count") or 0) for e in recent)
    total_s = sum((e.get("duration_ms") or 0.0) for e in recent) / 1000.0
    image_count = 0
    for e in recent:
        req = e.get("request") or {}
        for m in req.get("messages") or []:
            image_count += len(m.get("images") or [])
        for c in req.get("contents") or []:
            if isinstance(c, dict) and c.get("type") == "image":
                image_count += 1
    return {
        "calls": len(recent),
        "providers": dict(providers),
        "models": dict(models),
        "statuses": dict(statuses),
        "done_reasons": dict(reasons),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "images_processed": image_count,
        "total_runtime_s": total_s,
        "avg_latency_s": total_s / len(recent) if recent else 0.0,
    }


def evaluate(expected_df: pd.DataFrame, pred_df: pd.DataFrame, *, log_summary: dict | None = None) -> str:
    exp = expected_df.set_index("user_id")
    act = pred_df.set_index("user_id")
    user_ids = [uid for uid in act.index if uid in exp.index]
    if not user_ids:
        raise ValueError("No overlapping user_id rows between expected and prediction CSVs.")

    n = len(user_ids)
    lines = [
        "# Evaluation Report",
        "",
        f"- **Rows evaluated:** {n}",
        "",
        "## Exact-Match Accuracy",
        "",
        "| Column | Exact Match | Accuracy |",
        "|---|---:|---:|",
    ]
    for col in EVAL_COLUMNS:
        hits = sum(
            _norm_bool_or_str(exp.loc[u, col]) == _norm_bool_or_str(act.loc[u, col])
            for u in user_ids
        )
        lines.append(f"| `{col}` | {hits}/{n} | {hits / n * 100:.1f}% |")

    risk_jacc = sum(_jaccard(_split_set(exp.loc[u, "risk_flags"]), _split_set(act.loc[u, "risk_flags"])) for u in user_ids) / n
    supp_jacc = sum(_jaccard(_split_set(exp.loc[u, "supporting_image_ids"]), _split_set(act.loc[u, "supporting_image_ids"])) for u in user_ids) / n
    lines.extend(
        [
            "",
            f"- **`risk_flags` mean Jaccard:** {risk_jacc:.3f}",
            f"- **`supporting_image_ids` mean Jaccard:** {supp_jacc:.3f}",
        ]
    )

    pairs = [
        (_norm_bool_or_str(exp.loc[u, "claim_status"]), _norm_bool_or_str(act.loc[u, "claim_status"]))
        for u in user_ids
    ]
    per_class, macro_f1 = _classification_metrics(pairs, CLAIM_STATUSES)
    lines.extend(
        [
            "",
            f"## `claim_status` Metrics (Macro-F1: {macro_f1:.3f})",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label in CLAIM_STATUSES:
        m = per_class[label]
        lines.append(
            f"| `{label}` | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |"
        )

    confusion = Counter(pairs)
    lines.extend(["", "### Confusion Matrix (`expected -> predicted`)", ""])
    for (e_val, a_val), count in sorted(confusion.items()):
        lines.append(f"- `{e_val}` -> `{a_val}`: **{count}**")

    lines.extend(["", "## Per-Object Breakdown", "", "| Object | n | `valid_image` | `evidence_met` | `claim_status` | `issue_type` | `object_part` | `severity` |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for obj in ("car", "laptop", "package"):
        uids = [u for u in user_ids if _norm_bool_or_str(exp.loc[u, "claim_object"]) == obj]
        if not uids:
            continue
        cells = []
        for col in EVAL_COLUMNS[:6]:
            hits = sum(_norm_bool_or_str(exp.loc[u, col]) == _norm_bool_or_str(act.loc[u, col]) for u in uids)
            cells.append(f"{hits}/{len(uids)}")
        lines.append(f"| `{obj}` | {len(uids)} | " + " | ".join(cells) + " |")

    if log_summary:
        is_ollama = "ollama" in log_summary["providers"] and "google" not in log_summary["providers"]
        cost_note = "$0.00 (local Ollama API cost)" if is_ollama else "Set provider per-token pricing"
        lines.extend(
            [
                "",
                "## Operational Summary (from `logs/vlm_calls.jsonl`)",
                "",
                f"- **Calls analyzed:** {log_summary['calls']}",
                f"- **Providers:** `{log_summary['providers']}`",
                f"- **Models:** `{log_summary['models']}`",
                f"- **Statuses:** `{log_summary['statuses']}` · **Stop reasons:** `{log_summary['done_reasons']}`",
                f"- **Images processed:** {log_summary['images_processed']}",
                f"- **Tokens:** prompt={log_summary['prompt_tokens']}, output={log_summary['output_tokens']}, total={log_summary['total_tokens']}",
                f"- **Runtime:** {log_summary['total_runtime_s']:.1f}s total ({log_summary['avg_latency_s']:.1f}s avg/call)",
                f"- **Approx API cost:** {cost_note}",
            ]
        )

    lines.extend(["", "## Per-Row Diffs", ""])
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

    return "\n".join(lines) + "\n"


DEFAULT_REPORT_PATH = REPO_ROOT / "evaluation" / "evaluation_report.md"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predictions against labeled sample claims.")
    parser.add_argument(
        "--expected",
        default=str(REPO_ROOT / "dataset" / "sample_claims.csv"),
        help="Path to labeled expected CSV (default: dataset/sample_claims.csv).",
    )
    parser.add_argument(
        "--pred",
        required=True,
        help="Path to predicted output CSV (e.g. debug/out.csv).",
    )
    parser.add_argument(
        "--log",
        default=str(REPO_ROOT / "logs" / "vlm_calls.jsonl"),
        help="Optional JSONL call log path for operational metrics.",
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT_PATH),
        help="Markdown output path for the report (default: evaluation/evaluation_report.md).",
    )
    args = parser.parse_args()

    expected_df = pd.read_csv(args.expected)
    pred_df = pd.read_csv(args.pred)
    log_summary = _load_log_summary(Path(args.log), len(pred_df))
    report = evaluate(expected_df, pred_df, log_summary=log_summary)

    if args.report:
        out_path = Path(args.report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Wrote evaluation report to {out_path}")
    print(report)


if __name__ == "__main__":
    main()
