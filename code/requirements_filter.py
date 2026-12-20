"""Step 2: filter evidence requirements by claim object + issue family."""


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
        if "multi_image" in families:
            families.add("car_identity")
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
