"""Sentence boundaries as surface data (CORE-2), pinned.

A format-2 surface may declare ``sentence_boundaries``:
the split happens immediately after a declared terminator,
the terminator stays at the end of the sentence it closes,
and no whitespace is required after it. A surface that
declares nothing gets the standing split rule unchanged —
the same text, the same sentences.
"""
from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent

VOCABULARY = {
    "source": "fixture",
    "version": "0",
    "features": {"VerbForm": ["Fin"]},
}

DETECTION_EMPTY = {"scripts": [], "hint_words": [],
                   "profiles": []}


def _artefact(boundaries_marker):
    data = {
        "format": 2,
        "lang": "zh",
        "token_strategy": "substring",
        "feature_vocabulary": VOCABULARY,
        "paradigms": [],
        "routing": {"capitalized_tokens": "excluded"},
        "detection": DETECTION_EMPTY,
    }
    if boundaries_marker is not None:
        data["sentence_boundaries"] = boundaries_marker
    return data


class LoadingTest(unittest.TestCase):

    def test_declared_boundaries_are_stored(self):
        surface = f2.format2_surface_from_artefact(
            _artefact("。\uFF01\uFF1F.!?"),
            pack_id="zh-fixture", pack_version="0.0.0",
            artefact_sha256="0" * 64)
        self.assertEqual(surface.sentence_boundaries,
                         "。\uFF01\uFF1F.!?")

    def test_undeclared_surface_gets_the_empty_declaration(
            self):
        surface = f2.format2_surface_from_artefact(
            _artefact(None),
            pack_id="zh-fixture", pack_version="0.0.0",
            artefact_sha256="0" * 64)
        self.assertEqual(surface.sentence_boundaries, "")

    def test_empty_or_whitespace_boundaries_refuse(self):
        for bad in ("", ". ", 5):
            defects = f2.validate_format2_surface(
                _artefact(bad))
            self.assertTrue(
                any("sentence_boundaries" in d
                    for d in defects),
                f"{bad!r} accepted: {defects}")


class DeclaredSemanticsTest(unittest.TestCase):
    B = "。\uFF01\uFF1F.!?"

    def test_split_needs_no_whitespace(self):
        self.assertEqual(
            tc._sentences("我学习中文。他去了学校", self.B),
            ["我学习中文。", "他去了学校"])

    def test_terminator_stays_with_its_sentence(self):
        self.assertEqual(
            tc._sentences("Really?Yes", self.B),
            ["Really?", "Yes"])

    def test_whitespace_after_a_terminator_still_splits(
            self):
        self.assertEqual(
            tc._sentences("Hello. World", self.B),
            ["Hello.", "World"])

    def test_declared_semantics_are_the_whole_rule(self):
        # The semicolon split belongs to the standing rule;
        # a declaring surface's rule is the stated semantics
        # and nothing else.
        self.assertEqual(
            tc._sentences("a;b", self.B), ["a;b"])

    def test_consecutive_terminators_split_one_by_one(self):
        self.assertEqual(
            tc._sentences("Wait。。Go", self.B),
            ["Wait。", "。", "Go"])

    def test_terminator_at_the_start_and_terminator_only(
            self):
        self.assertEqual(
            tc._sentences("。中文", "。"), ["。", "中文"])
        self.assertEqual(tc._sentences("。", "。"), ["。"])

    def test_declaration_characters_are_plain_characters(
            self):
        # Regex-special characters in the declaration are
        # characters, not pattern syntax; a duplicated
        # character declares the same set.
        self.assertEqual(
            tc._sentences("a*b+c", "*+"), ["a*", "b+", "c"])
        self.assertEqual(
            tc._sentences("a.b", ".."), ["a.", "b"])


class StandingRuleTest(unittest.TestCase):

    def test_no_declaration_keeps_the_standing_rule(self):
        self.assertEqual(tc._sentences("Hello.World"),
                         ["Hello.World"])
        self.assertEqual(tc._sentences("Hello. World"),
                         ["Hello.", "World"])
        self.assertEqual(tc._sentences("a;b"), ["a", "b"])
        self.assertEqual(
            tc._sentences("我学习中文。他去了学校"),
            ["我学习中文。他去了学校"])


class VerdictIntegrationTest(unittest.TestCase):
    """The declared split reaches template_verdict through
    the surface: a quote spanning the join of two spaceless
    sentences is inside one sentence under the standing
    rule and inside none under the declared one."""

    @classmethod
    def setUpClass(cls):
        cls.ko = pc.pack_language_surface_format2(
            ROOT / "packs" / "lang" / "lang-ko")
        cls.declared = replace(
            cls.ko, sentence_boundaries=".!?")
        cls.excerpt = ("푸른소재는 양극재를 공급한다."
                       "푸른소재는 양극재를 제조한다.")
        cls.candidate = tc.candidate_for_relation(
            cls.ko, "푸른소재", "공급한다", "양극재")

    def test_spanning_quote_is_found_under_standing_rule(
            self):
        v = tc.template_verdict(
            self.ko, self.candidate,
            "공급한다.푸른소재는", self.excerpt)
        self.assertNotIn("quote:not_in_excerpt", v.effects)

    def test_spanning_quote_is_in_no_sentence_when_declared(
            self):
        v = tc.template_verdict(
            self.declared, self.candidate,
            "공급한다.푸른소재는", self.excerpt)
        self.assertIn("quote:not_in_excerpt", v.effects)

    def test_first_sentence_attests_when_declared(self):
        v = tc.template_verdict(
            self.declared, self.candidate,
            "푸른소재는 양극재를 공급한다.", self.excerpt)
        self.assertEqual(v.status, tc.ATTESTED)


if __name__ == "__main__":
    unittest.main()
