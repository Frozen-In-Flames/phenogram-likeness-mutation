"""Phoneme array dictionary and fallback tests. No corpus required."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from phoneme_array import g2p, FALLBACK


def test_dictionary_word():
    assert g2p("frozen") == ["F", "R", "OW", "Z", "AH", "N"]


def test_rule_fallback_unknown_word():
    assert g2p("zqx")  # non-empty array from rules


def test_hh_gap_is_labeled_fallback():
    # HH has no recorded unit; it must route through the labeled fallback
    # map rather than being faked or dropped silently.
    assert "HH" in FALLBACK


if __name__ == "__main__":
    test_dictionary_word()
    test_rule_fallback_unknown_word()
    test_hh_gap_is_labeled_fallback()
    print("3 passed")
