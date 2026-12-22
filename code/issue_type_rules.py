"""Deterministic issue_type refinements grounded in cached VLM observations.

These rules adjust only ``issue_type``; they never change severity, claim_status,
valid_image, evidence_standard_met, risk_flags, object_part, or supporting IDs.
Keeping them pure and local lets the evaluation replay cached responses offline
with zero API calls and exact non-regression checks on the other fields.
"""

from __future__ import annotations

import re

_CANDIDATE_RE = re.compile(r"candidate:\s*([a-z_]+)")

# Mildest -> most severe visible category, used only to pick the most severe
# visible damage on a multi-image identity conflict.
_SEVERITY_RANK: dict[str, int] = {
    "none": 0,
    "scratch": 1,
    "stain": 1,
    "dent": 2,
    "crushed_packaging": 2,
    "crack": 3,
    "torn_packaging": 3,
    "water_damage": 3,
    "glass_shatter": 4,
    "broken_part": 4,
    "missing_part": 4,
}

# Phrases that establish actual glass loss rather than an intact spiderweb.
_HARD_GLASS_LOSS = (
    "hole",
    "puncture",
    "detached",
    "separated",
    "loose fragments",
    "missing pane",
    "missing section",
    "shattered into",
)

# Phrases that establish real sheet-metal/casing deformation, not a surface mark.
_DEFORMATION_WORDS = (
    "deform",
    "crease",
    "crush",
    "deep",
    "buckl",
    "pushed in",
    "displac",
    "crumpl",
    "structural",
)

_CIRCULAR_MARK_WORDS = ("indentation", "depression", "mark", "spot")


def _observation_text(observations: list[str]) -> str:
    return " ".join(str(text or "").lower() for text in observations)


def _most_severe_candidate(observations: list[str]) -> str | None:
    """Return the highest-severity ``(candidate: ...)`` tag across images.

    Ties keep the first occurrence in image order, matching the prompt's
    "most severe damage VISIBLE in ANY usable image" rule.
    """
    ranked: list[str] = []
    for text in observations:
        match = _CANDIDATE_RE.search(str(text or ""))
        if match:
            token = match.group(1)
            if token in _SEVERITY_RANK and token not in ("unknown",):
                ranked.append(token)
    if not ranked:
        return None
    return max(ranked, key=lambda token: (_SEVERITY_RANK[token], -ranked.index(token)))


def refine_issue_type(
    issue_type: str,
    *,
    observations: list[str],
    n_images: int,
    evidence_met: bool,
    claim_status: str,
    risk_flags: list[str],
    severity: str,
) -> str:
    """Apply narrow, pixel-grounded refinements to ``issue_type`` only."""
    obs_text = _observation_text(observations)
    flags = set(risk_flags)

    # Identity conflict: the set cannot establish which object is claimed, so
    # severity stays unknown, but issue_type still reports the most severe
    # damage visible in any usable image.
    identity_conflict = (
        n_images > 1
        and "wrong_object" in flags
        and (claim_status == "not_enough_information" or not evidence_met)
    )
    if identity_conflict and issue_type == "unknown":
        candidate = _most_severe_candidate(observations)
        if candidate is not None:
            issue_type = candidate

    # Intact spiderweb glass is crack, not glass_shatter. Only unmistakable
    # holes, punctures, or detached/separated fragments permit glass_shatter.
    if issue_type == "glass_shatter":
        spiderweb = "spiderweb" in obs_text or "fracture pattern" in obs_text
        hard_glass_loss = any(word in obs_text for word in _HARD_GLASS_LOSS)
        if spiderweb and not hard_glass_loss:
            issue_type = "crack"

    # A small isolated circular surface mark with no contour deformation is a
    # scratch/abrasion rather than a dent.
    if issue_type == "dent" and severity == "low":
        circular_mark = (
            "circular" in obs_text
            and any(word in obs_text for word in _CIRCULAR_MARK_WORDS)
        )
        deformation = any(word in obs_text for word in _DEFORMATION_WORDS)
        if circular_mark and not deformation:
            issue_type = "scratch"

    return issue_type
