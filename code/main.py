"""First two steps of the claim review pipeline, using regex/rules only.

Step 1 extracts what the *user says* is wrong. Step 2 selects the minimum
image-evidence requirements that apply to that claim. Neither step inspects
images or calls an LLM; those come later.
"""

import re

import pandas as pd

# Speaker labels used in the transcripts. Anything without a label is treated
# as a continuation of the previous speaker.
_SPEAKER_RE = re.compile(r"^(customer|cliente|user|support|agent|soporte)\s*:\s*", re.I)
_CLAIMANT_SPEAKERS = {"customer", "cliente", "user"}

# Small, explicit synonym map for the wording that actually appears in the data.
# Keeping it in one place makes the regexes below easy to read.
_SYNONYMS = (
    (r"\bfront glass\b", "windshield"),
    (r"\bback bumper\b", "rear bumper"),
    (r"\bparachoques trasero\b", "rear bumper"),
    (r"\bbumper de atras\b", "rear bumper"),
    (r"\bback light\b", "taillight"),
    (r"\brear light\b", "taillight"),
    (r"\bfront light\b", "headlight"),
    (r"\bdisplay\b", "screen"),
    (r"\bpantalla\b", "screen"),
    (r"\bteclas\b", "keyboard"),
    (r"\bkeycaps?\b", "keyboard"),
    (r"\btop panel\b", "hood"),
    (r"\bdab gaya\b", "crushed"),
)

# Ordered most-specific-first: a match higher in the list wins inside a turn.
_PART_PATTERNS = {
    "car": (
        (r"\brear bumper\b", "rear_bumper"),
        (r"\bfront bumper\b", "front_bumper"),
        (r"\bside mirror\b|\bmirror\b", "side_mirror"),
        (r"\bwindshield\b", "windshield"),
        (r"\bhead\s*light\b", "headlight"),
        (r"\btaillight\b|\btail light\b", "taillight"),
        (r"\bdoor(?:\s+panel)?\b", "door"),
        (r"\bhood\b", "hood"),
        (r"\bfender\b", "fender"),
        (r"\bquarter panel\b", "quarter_panel"),
        (r"\bbody(?:\s+panel)?\b|\bpanel\b", "body"),
    ),
    "laptop": (
        (r"\btrack\s*pad\b", "trackpad"),
        (r"\bkeyboard\b|\bkeys?\b", "keyboard"),
        (r"\bhinge\b", "hinge"),
        (r"\blid\b", "lid"),
        (r"\bcorner\b", "corner"),
        (r"\bscreen\b", "screen"),
        (r"\bport\b", "port"),
        (r"\bbase\b|\bpalm rest\b", "base"),
        (r"\bbody\b", "body"),
    ),
    "package": (
        (r"\bseal\b", "seal"),
        (r"\blabel\b", "label"),
        (r"\bcorner\b", "package_corner"),
        (r"\bside\b", "package_side"),
        (r"\bcontents?\b|\bitem\b|\bproduct\b", "contents"),
        (r"\bbox\b|\bparcel\b|\bpackage\b|\bcardboard\b|\bmailer\b", "box"),
    ),
}

# Same ordering idea: shatter is more specific than crack, missing is more
# specific than broken, and so on.
_ISSUE_PATTERNS = (
    (r"\bshatter(?:ed|ing|s)?\b", "glass_shatter"),
    (r"\bcrack(?:ed|ing|s)?\b", "crack"),
    (
        r"\bscratch(?:ed|es|ing)?\b|\bscrape\b|"
        r"\bmark (?:on|across|aa gaya)\b",
        "scratch",
    ),
    (r"\bdent(?:ed|s|ing)?\b", "dent"),
    (
        r"\bmiss(?:ing)?\b|\bfaltan\b|\bnot inside\b|"
        r"\bcould not find\b|\bcame off\b",
        "missing_part",
    ),
    (
        r"\bbreak(?:age|s|ing)?\b|\bbroke\b|\bbroken\b|\btoot\b|"
        r"\bdañado\b|\bdanado\b",
        "broken_part",
    ),
    (r"\btorn\b|\bphati\b", "torn_packaging"),
    (r"\bcrush(?:ed|es|ing)?\b|\bcreased\b", "crushed_packaging"),
    (r"\bwater\b|\bwet\b|\bliquid\b|\bpani\b|\bspill(?:ed)?\b", "water_damage"),
    (r"\bstain(?:ed|s)?\b|\boily\b|\bdark mark\b", "stain"),
)

_NEGATIVE_BEFORE = re.compile(
    r"(?:\bnot\b|\bno\b|\bn't\b|\bnahi\b|\bnahin\b|\bnever\b|\bwithout\b|"
    r"\binstead of\b|\brather than\b|\bfirst checked\b)"
    r"[\s,]*(?:\w+[\s,]+){0,4}$"
)
_POSITIVE_NEAR = re.compile(r"\b(?:only|sirf|haan|actually|the actual|main claim)\b")
_NEGATIVE_AFTER = re.compile(
    r"\bnot (?:my|what|part|the claim|a claim|right now)\b|"
    r"\bnahi\b|\bnahin\b|\bno claim\b"
)
_NO_DAMAGE = re.compile(
    r"\b(?:no|without) (?:visible )?(?:damage|issue|crack|dent)\b|"
    r"\bnothing (?:is )?(?:damaged|broken)\b"
)

# Compile once so the extraction functions stay small and fast.
_PART_PATTERNS = {
    obj: tuple((re.compile(pattern), value) for pattern, value in patterns)
    for obj, patterns in _PART_PATTERNS.items()
}
_ISSUE_PATTERNS = tuple((re.compile(pattern), value) for pattern, value in _ISSUE_PATTERNS)

# Step 2: classify each requirement by family instead of parsing its prose
# `applies_to` column. Car identity/orientation is intentionally deferred.
_REQUIREMENT_FAMILIES = {
    "REQ_GENERAL_OBJECT_PART": "general",
    "REQ_GENERAL_MULTI_IMAGE": "multi_image",
    "REQ_CAR_BODY_PANEL": "car_body_panel",
    "REQ_CAR_GLASS_LIGHT_MIRROR": "car_component",
    "REQ_CAR_IDENTITY_OR_SIDE": "car_identity",
    "REQ_LAPTOP_SCREEN_KEYBOARD_TRACKPAD": "laptop_input",
    "REQ_LAPTOP_BODY_HINGE_PORT": "laptop_body",
    "REQ_PACKAGE_EXTERIOR": "package_exterior",
    "REQ_PACKAGE_LABEL_OR_STAIN": "package_label_stain",
    "REQ_PACKAGE_CONTENTS": "package_contents",
    "REQ_REVIEW_TRUST": "review_trust",
}

_CAR_BODY_PARTS = {"front_bumper", "rear_bumper", "door", "hood", "fender", "quarter_panel", "body"}
_CAR_COMPONENT_PARTS = {"windshield", "headlight", "taillight", "side_mirror"}
_LAPTOP_INPUT_PARTS = {"screen", "keyboard", "trackpad"}
_LAPTOP_BODY_PARTS = {"hinge", "lid", "corner", "body", "base", "port"}
_PACKAGE_EXTERIOR_PARTS = {"box", "package_corner", "package_side", "seal"}


def normalize_text(text):
    """Lowercase, apply the synonym map, and collapse whitespace."""
    text = str(text).lower()
    for pattern, replacement in _SYNONYMS:
        text = re.sub(pattern, replacement, text)
    return re.sub(r"\s+", " ", text).strip()


def split_turns(user_claim):
    """Return ``(speaker, text)`` pairs for every pipe-separated transcript turn."""
    turns = []
    speaker = "customer"
    for piece in str(user_claim).split("|"):
        piece = piece.strip()
        if not piece:
            continue
        match = _SPEAKER_RE.match(piece)
        if match:
            speaker = match.group(1).lower()
            piece = piece[match.end():]
        turns.append((speaker, normalize_text(piece)))
    return turns


def claimant_turns(user_claim):
    """Only the customer's words define the claim; support questions do not."""
    return [text for speaker, text in split_turns(user_claim) if speaker in _CLAIMANT_SPEAKERS]


def is_negated(text, start, end):
    """True when a nearby phrase rejects the part/issue at ``text[start:end]``."""
    before = text[max(0, start - 70):start]
    after = text[end:end + 80]
    # "No, only the screen" / "Nahi, sirf package" affirm rather than reject.
    if _POSITIVE_NEAR.search(before[-25:]) or _POSITIVE_NEAR.search(after[:30]):
        return False
    return bool(_NEGATIVE_BEFORE.search(before) or _NEGATIVE_AFTER.search(after))


def find_candidates(text, patterns):
    """Return non-negated ``(priority, start, end, value)`` matches."""
    candidates = []
    for priority, (pattern, value) in enumerate(patterns):
        for match in pattern.finditer(text):
            if not is_negated(text, match.start(), match.end()):
                candidates.append((priority, match.start(), match.end(), value))
    return sorted(candidates, key=lambda item: (item[0], -item[1]))


def last_claimed_issue(turns):
    """Use the latest customer turn that actually names a visible issue."""
    for text in reversed(turns):
        issues = find_candidates(text, _ISSUE_PATTERNS)
        if issues:
            return issues[0][3]
    return "unknown"


def extract_intent(user_claim, claim_object):
    """Extract ``claimed_issue_type`` and ``claimed_object_part`` from a chat."""
    turns = claimant_turns(user_claim)
    part_patterns = _PART_PATTERNS.get(claim_object, ())

    # Most specific part wins. A part named next to a damage word is preferred
    # over a bare mention, and earlier turns break remaining ties.
    part_matches = []
    for turn_index, text in enumerate(turns):
        issues = find_candidates(text, _ISSUE_PATTERNS)
        for priority, start, end, value in find_candidates(text, part_patterns):
            near_issue = any(0 <= issue[1] - start <= 40 for issue in issues)
            part_matches.append(
                (priority, 0 if near_issue else 1, turn_index, start, value)
            )

    if part_matches:
        _, _, turn_index, part_start, claimed_part = min(part_matches)
        issues = find_candidates(turns[turn_index], _ISSUE_PATTERNS)
        if issues:
            # A turn may name two issues. Prefer the one just after the chosen
            # part ("door dented"), then the one just before it ("dent on door").
            claimed_issue = min(
                issues,
                key=lambda item: (0 if item[1] >= part_start else 1, abs(item[1] - part_start)),
            )[3]
        else:
            claimed_issue = last_claimed_issue(turns)
    else:
        claimed_part = "unknown"
        claimed_issue = last_claimed_issue(turns)

    if _NO_DAMAGE.search(" ".join(turns)):
        claimed_issue = "none"

    return {
        "claimed_issue_type": claimed_issue,
        "claimed_object_part": claimed_part,
    }


def map_issue_family(claim_object, claimed_issue_type, claimed_object_part, image_paths=None):
    """Return the requirement families relevant to one claimed issue.

    Two families apply to every row (`general`, `review_trust`). `multi_image`
    is added only when more than one image was submitted. Car identity/orientation
    is deliberately not detected here yet.
    """
    families = {"general", "review_trust"}

    if image_paths and len([path for path in str(image_paths).split(";") if path.strip()]) > 1:
        families.add("multi_image")

    if claim_object == "car":
        # A body-panel crack stays a body-panel case; glass/lights/mirrors get
        # the component rule. An unknown part falls back to the issue wording.
        if claimed_issue_type in {"dent", "scratch"} or claimed_object_part in _CAR_BODY_PARTS:
            families.add("car_body_panel")
        if (
            claimed_object_part in _CAR_COMPONENT_PARTS
            or claimed_issue_type == "glass_shatter"
            or (
                claimed_object_part == "unknown"
                and claimed_issue_type in {"crack", "broken_part", "missing_part"}
            )
        ):
            families.add("car_component")

    elif claim_object == "laptop":
        if claimed_object_part in _LAPTOP_INPUT_PARTS:
            families.add("laptop_input")
        elif claimed_object_part in _LAPTOP_BODY_PARTS:
            families.add("laptop_body")

    elif claim_object == "package":
        if claimed_issue_type in {"water_damage", "stain"} or claimed_object_part == "label":
            families.add("package_label_stain")
        if (
            claimed_issue_type == "missing_part"
            or claimed_object_part == "contents"
        ):
            families.add("package_contents")
        if (
            claimed_issue_type in {"crushed_packaging", "torn_packaging"}
            or claimed_object_part in _PACKAGE_EXTERIOR_PARTS
        ):
            families.add("package_exterior")

    return families


def filter_requirements(evidence_requirements, claim_object, claimed_issue_type,
                        claimed_object_part, image_paths=None):
    """Select applicable requirement rows, keeping their original CSV order.

    A requirement matches when it is scoped to `all` or to this claim's object
    and when its family is active for the claimed issue.
    """
    families = map_issue_family(
        claim_object, claimed_issue_type, claimed_object_part, image_paths
    )

    applicable = []
    for requirement in evidence_requirements.to_dict(orient="records"):
        scope = requirement["claim_object"]
        family = _REQUIREMENT_FAMILIES.get(requirement["requirement_id"])
        if scope in {"all", claim_object} and family in families:
            applicable.append(requirement)
    return applicable


def main():
    claims_data = pd.read_csv("dataset/claims.csv")
    user_history_data = pd.read_csv("dataset/user_history.csv")
    evidence_requirements = pd.read_csv("dataset/evidence_requirements.csv")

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
