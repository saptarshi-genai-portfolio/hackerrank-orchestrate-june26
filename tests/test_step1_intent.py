import re

import pandas as pd
import pytest

from code.intent import (
    _ISSUE_PATTERNS,
    claimant_turns,
    extract_intent,
    find_candidates,
    is_negated,
    last_claimed_issue,
    normalize_text,
    split_turns,
)


class TestNormalizeText:
    def test_lowercases_and_collapses_whitespace(self):
        assert normalize_text("  Rear   BUMPER  dented ") == "rear bumper dented"

    def test_applies_synonym_map(self):
        assert normalize_text("back bumper") == "rear bumper"
        assert normalize_text("Display cracked") == "screen cracked"
        assert normalize_text("dab gaya corner") == "crushed corner"


class TestSplitTurns:
    def test_splits_pipe_and_strips_speaker_label(self):
        turns = split_turns("Customer: hello there | Agent: which part?")
        assert turns == [("customer", "hello there"), ("agent", "which part?")]

    def test_turn_without_label_inherits_previous_speaker(self):
        turns = split_turns("Customer: first line | still customer | Agent: ok")
        assert turns[0][0] == "customer"
        assert turns[1] == ("customer", "still customer")
        assert turns[2][0] == "agent"

    def test_default_speaker_is_customer(self):
        turns = split_turns("hood is dented")
        assert turns == [("customer", "hood is dented")]


class TestClaimantTurns:
    def test_returns_only_claimant_speakers(self):
        text = (
            "Customer: my door is dented | "
            "Agent: which part? | "
            "Support: can you confirm? | "
            "Cliente: yes the door | "
            "Soporte: gracias"
        )
        assert claimant_turns(text) == ["my door is dented", "yes the door"]


class TestIsNegated:
    def test_negated_before(self):
        text = "not the door"
        start = text.index("door")
        assert is_negated(text, start, start + len("door")) is True

    def test_positive_near_override(self):
        text = "no, only the screen"
        start = text.index("screen")
        assert is_negated(text, start, start + len("screen")) is False

    def test_plain_mention_not_negated(self):
        text = "door dented"
        start = text.index("door")
        assert is_negated(text, start, start + len("door")) is False

    def test_negative_after(self):
        text = "this is not my claim right now"
        start = text.index("claim")
        assert is_negated(text, start, start + len("claim")) is True


class TestFindCandidates:
    def test_returns_expected_tuple_shape_sorted(self):
        text = "dent and crack"
        candidates = find_candidates(text, _ISSUE_PATTERNS)
        assert candidates
        assert all(len(item) == 4 for item in candidates)
        priorities = [item[0] for item in candidates]
        assert priorities == sorted(priorities)
        # crack has higher priority than dent in the pattern list
        assert candidates[0][3] == "crack"

    def test_negated_matches_excluded(self):
        text = "no crack, it's a scratch"
        candidates = find_candidates(text, _ISSUE_PATTERNS)
        values = [item[3] for item in candidates]
        assert "crack" not in values
        assert "scratch" in values

    def test_later_position_wins_within_same_priority(self):
        text = "scratch and then another scratch"
        candidates = find_candidates(text, _ISSUE_PATTERNS)
        scratches = [item for item in candidates if item[3] == "scratch"]
        # sorted by (priority, -start): within same priority, later mention comes first.
        assert scratches[0][1] > scratches[1][1]
        assert candidates[0][1] == max(item[1] for item in scratches)


class TestLastClaimedIssue:
    def test_walks_turns_in_reverse(self):
        turns = ["the screen cracked", "actually the keyboard has a stain"]
        assert last_claimed_issue(turns) == "stain"

    def test_returns_unknown_when_nothing_matches(self):
        assert last_claimed_issue(["hello there", "just checking"]) == "unknown"


class TestExtractIntent:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("windshield shattered", "glass_shatter"),
            ("screen cracked", "crack"),
            ("scratch on the hood", "scratch"),
            ("there is a scrape", "scratch"),
            ("door dented", "dent"),
            ("item missing", "missing_part"),
            ("key came off", "missing_part"),
            ("mirror broke off", "broken_part"),
            ("hinge is broken", "broken_part"),
            ("package torn open", "torn_packaging"),
            ("box was crushed", "crushed_packaging"),
            ("keyboard got wet from water spill", "water_damage"),
            ("there is a stain", "stain"),
        ],
    )
    def test_issue_family_maps_to_enum(self, text, expected):
        result = extract_intent(f"Customer: {text}", "car")
        assert result["claimed_issue_type"] == expected

    def test_case_insensitive(self):
        result = extract_intent("Customer: The SCREEN is CRACKED", "laptop")
        assert result["claimed_issue_type"] == "crack"
        assert result["claimed_object_part"] == "screen"

    @pytest.mark.parametrize(
        ("claim_object", "text", "expected_part"),
        [
            ("car", "rear bumper dented", "rear_bumper"),
            ("car", "front bumper scratched", "front_bumper"),
            ("car", "side mirror broken", "side_mirror"),
            ("car", "windshield cracked", "windshield"),
            ("car", "headlight broken", "headlight"),
            ("car", "taillight cracked", "taillight"),
            ("car", "door dented", "door"),
            ("car", "hood scratched", "hood"),
            ("laptop", "screen cracked", "screen"),
            ("laptop", "keyboard stain", "keyboard"),
            ("laptop", "trackpad cracked", "trackpad"),
            ("laptop", "hinge broken", "hinge"),
            ("laptop", "lid cracked", "lid"),
            ("laptop", "corner dented", "corner"),
            ("package", "box crushed", "box"),
            ("package", "corner crushed", "package_corner"),
            ("package", "seal torn", "seal"),
            ("package", "label stained", "label"),
            ("package", "contents missing", "contents"),
        ],
    )
    def test_part_family_maps_per_object(self, claim_object, text, expected_part):
        result = extract_intent(f"Customer: {text}", claim_object)
        assert result["claimed_object_part"] == expected_part

    def test_cross_object_isolation(self):
        result = extract_intent("Customer: bumper is broken", "laptop")
        assert result["claimed_object_part"] == "unknown"

    def test_priority_shattered_over_crack(self):
        result = extract_intent("Customer: shattered windshield", "car")
        assert result["claimed_issue_type"] == "glass_shatter"

    def test_priority_rear_bumper_over_bumper(self):
        result = extract_intent("Customer: rear bumper dent", "car")
        assert result["claimed_object_part"] == "rear_bumper"

    def test_priority_trackpad_over_pad_noise(self):
        result = extract_intent("Customer: trackpad cracked", "laptop")
        assert result["claimed_object_part"] == "trackpad"

    def test_part_adjacent_issue_preference(self):
        text = "Customer: the door and the hood, the door is dented"
        result = extract_intent(text, "car")
        assert result["claimed_object_part"] == "door"
        assert result["claimed_issue_type"] == "dent"

    def test_multi_turn_keeps_issue_for_named_part(self):
        text = (
            "Customer: scratch on the hood | "
            "Agent: which part? | "
            "Customer: hood"
        )
        result = extract_intent(text, "car")
        assert result["claimed_object_part"] == "hood"
        assert result["claimed_issue_type"] == "scratch"

    def test_negation_selects_other_part(self):
        result = extract_intent("Customer: not the bumper, the door is dented", "car")
        assert result["claimed_object_part"] == "door"
        assert result["claimed_issue_type"] == "dent"

    def test_negation_selects_other_issue(self):
        result = extract_intent("Customer: no crack, it's a scratch on the screen", "laptop")
        assert result["claimed_issue_type"] == "scratch"

    def test_no_signal_returns_unknowns(self):
        result = extract_intent("Customer: it arrived like this", "package")
        assert result == {"claimed_issue_type": "unknown", "claimed_object_part": "unknown"}

    def test_empty_string_returns_unknowns(self):
        result = extract_intent("", "car")
        assert result == {"claimed_issue_type": "unknown", "claimed_object_part": "unknown"}

    def test_return_keys_exact(self):
        result = extract_intent("Customer: door dented", "car")
        assert set(result.keys()) == {"claimed_issue_type", "claimed_object_part"}

    def test_mixed_damage_and_no_damage_clause_preserves_issue(self):
        # Known bug case: global no-damage override used to flip this to "none".
        text = "Customer: there's a scratch on the door, no damage to the rest"
        result = extract_intent(text, "car")
        assert result["claimed_issue_type"] == "scratch"
        assert result["claimed_object_part"] == "door"

    def test_pure_no_damage_signal_returns_none(self):
        result = extract_intent("Customer: there is no damage at all", "car")
        assert result["claimed_issue_type"] == "none"
