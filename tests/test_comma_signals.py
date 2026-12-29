"""Comma signals as surface data (CORE-3), pinned.

The clause machinery reads certain characters as boundary
signals — the comma's role. Which characters those are is
surface data: the artefact's ``comma_signals`` declaration
is the whole set, and an undeclaring surface gets the
standing comma alone. Every signal site in the core reads
the surface's set (threaded where a helper takes no
surface); the reading machines themselves are unchanged.
The verdict-level exercise of a widened set arrives with
the first pack that declares one — the Chinese pack's
conformance corpus — so what is pinned here is the data
path: loading, validation, the token stream, and the
segmentation index.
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
    "features": {"Case": ["Nom"], "VerbForm": ["Fin"]},
}

DETECTION_EMPTY = {"scripts": [], "hint_words": [],
                   "profiles": []}

FULLWIDTH_COMMA = "\uFF0C"


def _artefact(strategy, signals_marker):
    data = {
        "format": 2,
        "lang": "zh",
        "token_strategy": strategy,
        "feature_vocabulary": VOCABULARY,
        "paradigms": [
            {"lemma": "中文", "category": "NOUN",
             "forms": [{"form": "中文",
                        "features": {"Case": "Nom"}}]},
        ],
        "routing": {"capitalized_tokens": "excluded"},
        "detection": DETECTION_EMPTY,
    }
    if signals_marker is not None:
        data["comma_signals"] = signals_marker
    return data


def _surface(strategy, signals_marker):
    return f2.format2_surface_from_artefact(
        _artefact(strategy, signals_marker),
        pack_id="zh-fixture", pack_version="0.0.0",
        artefact_sha256="0" * 64)


class LoadingTest(unittest.TestCase):

    def test_declared_set_is_stored_whole(self):
        surface = _surface("substring", ",\uFF0C")
        self.assertEqual(surface.comma_signals,
                         frozenset({",", FULLWIDTH_COMMA}))

    def test_undeclared_surface_gets_the_comma_alone(self):
        surface = _surface("substring", None)
        self.assertEqual(surface.comma_signals,
                         frozenset({","}))

    def test_empty_or_whitespace_signals_refuse(self):
        for bad in ("", ", ", 5):
            defects = f2.validate_format2_surface(
                _artefact("substring", bad))
            self.assertTrue(
                any("comma_signals" in d for d in defects),
                f"{bad!r} accepted: {defects}")


class TokenStreamTest(unittest.TestCase):

    def test_fullwidth_comma_drops_by_default(self):
        surface = _surface("unicode_word_runs", None)
        self.assertEqual(
            tc._sentence_tokens(
                surface, "사과\uFF0C배"),
            ["사과", "배"])

    def test_fullwidth_comma_is_a_token_when_declared(self):
        surface = replace(
            _surface("unicode_word_runs", None),
            comma_signals=frozenset({",", FULLWIDTH_COMMA}))
        self.assertEqual(
            tc._sentence_tokens(
                surface, "사과\uFF0C배"),
            ["사과", FULLWIDTH_COMMA, "배"])

    def test_substring_index_carries_the_declared_signal(
            self):
        surface = _surface("substring", ",\uFF0C")
        self.assertEqual(
            tc._sentence_tokens(
                surface, "中文\uFF0C中文"),
            ["中文", FULLWIDTH_COMMA, "中文"])

    def test_substring_index_without_the_declaration_drops(
            self):
        surface = _surface("substring", None)
        self.assertEqual(
            tc._sentence_tokens(
                surface, "中文\uFF0C中文"),
            ["中文", "中文"])


class InstalledPacksTest(unittest.TestCase):

    def test_installed_packs_carry_the_standing_set(self):
        resolved = pc.resolved_language_surfaces_format2(ROOT)
        for lang, surface in resolved.items():
            if lang == "zh":
                # The one pack that declares a wider set:
                # the ASCII comma and the fullwidth comma
                # its design names.
                self.assertEqual(
                    surface.comma_signals,
                    frozenset({",", FULLWIDTH_COMMA}))
                continue
            self.assertEqual(
                surface.comma_signals, frozenset({","}),
                f"{lang} widened without a declaration")


if __name__ == "__main__":
    unittest.main()
