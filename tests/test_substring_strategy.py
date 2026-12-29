"""The substring token strategy (CORE-1), pinned.

A surface declaring ``token_strategy: "substring"`` loads
under format 2 (the format-1 loader keeps its refusal),
its closed expansions fold in a single longest-match pass
at both application points — so an identity entry protects
the span it covers — and its sentences segment by the
declared-form contract: maximal coverage, then fewest
tokens, then the lexicographically largest token-length
sequence. Uncovered word characters stay as maximal
unknown runs; undeclared punctuation leaves the stream
and the mass alike.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import language_surface as ls
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent

VOCABULARY = {
    "source": "fixture",
    "version": "0",
    "features": {
        "VerbForm": ["Fin"],
        "Case": ["Nom"],
    },
}

DETECTION_EMPTY = {"scripts": [], "hint_words": [],
                   "profiles": []}


def _par(lemma, category, forms):
    return {"lemma": lemma, "category": category,
            "forms": [{"form": form, "features": feats}
                      for form, feats in forms]}


def _artefact(paradigms, expansions=(), token_material=()):
    return {
        "format": 2,
        "lang": "zh",
        "token_strategy": "substring",
        "feature_vocabulary": VOCABULARY,
        "paradigms": paradigms,
        "routing": {"capitalized_tokens": "excluded"},
        "detection": DETECTION_EMPTY,
        "closed_expansions": [
            {"source": source, "expansion": expansion}
            for source, expansion in expansions],
        "token_material": list(token_material),
    }


def _surface(paradigms, expansions=(), token_material=()):
    return f2.format2_surface_from_artefact(
        _artefact(paradigms, expansions, token_material),
        pack_id="zh-fixture", pack_version="0.0.0",
        artefact_sha256="0" * 64)


_MAIN_FORMS = [
    _par("我", "PRON", [("我", {})]),
    _par("学习", "VERB", [("学习", {"VerbForm": "Fin"})]),
    _par("学", "VERB", [("学", {"VerbForm": "Fin"})]),
    _par("习", "VERB", [("习", {"VerbForm": "Fin"})]),
    _par("中文", "NOUN", [("中文", {"Case": "Nom"})]),
    _par("乾隆", "PROPN", [("乾隆", {"Case": "Nom"})]),
]

_MAIN_EXPANSIONS = [
    ("學習", "学习"),
    ("學", "学"),
    ("習", "习"),
    ("乾隆", "乾隆"),
    ("乾", "干"),
]


class SubstringLoadingTest(unittest.TestCase):

    def test_format2_accepts_substring(self):
        surface = _surface(_MAIN_FORMS)
        self.assertEqual(surface.token_strategy, "substring")

    def test_format1_still_refuses_substring(self):
        data = json.loads((
            ROOT / "packs" / "lang" / "lang-ko"
            / "language_surface.json").read_text(
                encoding="utf-8"))
        data["token_strategy"] = "substring"
        defects = ls.validate_surface(data)
        self.assertTrue(
            any("substring" in d and "not shippable" in d
                for d in defects),
            f"format-1 refusal missing: {defects}")


class SubstringSegmentationTest(unittest.TestCase):

    def setUp(self):
        self.surface = _surface(_MAIN_FORMS, _MAIN_EXPANSIONS)

    def test_declared_forms_segment_the_sentence(self):
        self.assertEqual(
            tc._sentence_tokens(self.surface, "我学习中文"),
            ["我", "学习", "中文"])

    def test_inclusion_ambiguity_is_a_consequence(self):
        # 学习 as one form beats 学+习: equal coverage,
        # fewer tokens — the principle, not a case rule.
        self.assertEqual(
            tc._sentence_tokens(self.surface, "学习"),
            ["学习"])

    def test_uncovered_run_stays_as_one_unknown_token(self):
        self.assertEqual(
            tc._sentence_tokens(self.surface, "我XYZ学习"),
            ["我", "XYZ", "学习"])

    def test_undeclared_punctuation_leaves_stream_and_mass(
            self):
        self.assertEqual(
            tc._sentence_tokens(self.surface, "我\uFF0C学习"),
            ["我", "学习"])
        self.assertEqual(
            tc._sentence_tokens(self.surface, "我、学习\uFF1A中文"),
            ["我", "学习", "中文"])

    def test_traditional_input_folds_before_segmentation(
            self):
        self.assertEqual(
            tc._sentence_tokens(self.surface, "我學習中文"),
            ["我", "学习", "中文"])

    def test_identity_entry_protects_its_span_in_stream(self):
        self.assertEqual(
            tc._sentence_tokens(self.surface, "乾隆"),
            ["乾隆"])


class CrossingAmbiguityTest(unittest.TestCase):

    def setUp(self):
        self.surface = _surface([
            _par("学习", "VERB",
                 [("学习", {"VerbForm": "Fin"})]),
            _par("习中", "NOUN", [("习中", {"Case": "Nom"})]),
        ])

    def test_left_long_token_wins_and_the_tie_is_recorded(
            self):
        tokens, ties = tc._sentence_tokens_detailed(
            self.surface, "学习中")
        self.assertEqual(tokens, ["学习", "中"])
        self.assertEqual(ties, [0])


class SinglePassFoldingTest(unittest.TestCase):

    def setUp(self):
        self.surface = _surface(_MAIN_FORMS, _MAIN_EXPANSIONS)

    def test_identity_entry_protects_its_span_at_lookup(self):
        readings = f2.readings_for_token(self.surface, "乾隆")
        self.assertTrue(
            any(r.lemma == "乾隆" for r in readings),
            f"identity protection failed at lookup: {readings}")

    def test_unprotected_character_folds_at_lookup(self):
        self.assertEqual(
            f2.readings_for_token(self.surface, "乾"),
            frozenset())

    def test_word_run_surface_keeps_sequential_replace(self):
        # The single-pass guarantee is the substring
        # strategy's branch only; a word-run surface with
        # the same table still folds sequentially.
        data = _artefact(_MAIN_FORMS, _MAIN_EXPANSIONS)
        data["token_strategy"] = "unicode_word_runs"
        surface = f2.format2_surface_from_artefact(
            data, pack_id="xx-fixture", pack_version="0.0.0",
            artefact_sha256="1" * 64)
        self.assertEqual(
            f2.readings_for_token(surface, "乾隆"),
            frozenset())


class TokenMaterialTest(unittest.TestCase):

    def test_declared_material_is_a_token(self):
        surface = _surface(_MAIN_FORMS, _MAIN_EXPANSIONS,
                           token_material=["\uFF1F"])
        self.assertEqual(
            tc._sentence_tokens(surface, "中文\uFF1F"),
            ["中文", "\uFF1F"])

    def test_multi_character_punctuation_material_survives(
            self):
        # A declared form made only of punctuation could
        # never beat dropping its characters one by one
        # (equal coverage, fewer tokens); the drop step
        # steps aside where such a form matches, so the
        # declaration is realisable in the stream.
        surface = _surface(_MAIN_FORMS, _MAIN_EXPANSIONS,
                           token_material=["……"])
        self.assertEqual(
            tc._sentence_tokens(surface, "中文……"),
            ["中文", "……"])

    def test_multi_character_punctuation_form_survives(self):
        surface = _surface([
            _par("——", "PART", [("——", {})]),
            _par("中文", "NOUN", [("中文", {"Case": "Nom"})]),
        ])
        self.assertEqual(
            tc._sentence_tokens(surface, "中文——中文"),
            ["中文", "——", "中文"])
        self.assertTrue(
            f2.readings_for_token(surface, "——"))


if __name__ == "__main__":
    unittest.main()
