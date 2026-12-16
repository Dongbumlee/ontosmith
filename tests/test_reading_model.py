"""The format-2 reading model and surface schema.

Format 2 replaces the legacy mechanism's single-class token
consumption with reading sets: a token carries every declared
(lemma, category, feature-bundle) reading of its form, rules
consume the sets through the three test forms (REQUIRED /
EXCLUDED / EXHAUSTED), and readings are removed only by
licensed narrowing under the two admitted constraint shapes.

What is pinned here is the core machinery, ahead of any pack
migration: the schema and its validator (including the
required ``routing`` declaration), reading-set construction
from paradigm triples and affix chains, the narrowing closure
(including its order-independence and the executed minimal
pair of the fixture's polarity-relevant constraint), the
format-2 router's consumption of the declared routing
evidence, and its abstention in place of a fallback. The
format-1 path is pinned unchanged alongside: it validates and
routes exactly as shipped.
"""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import language_surface as ls
from pipeline import profile_config
from pipeline.reading_model import (
    Reading,
    excluded,
    exhausted,
    forced,
    narrow_reading_zones,
    required,
)

ROOT = Path(__file__).resolve().parent.parent

VOCABULARY = {
    "source": "UD",
    "version": "2.14",
    "features": {
        "Case": ["Nom", "Acc"],
        "Gender": ["Masc", "Fem", "Neut"],
        "Number": ["Sing", "Pl"],
        "Person": ["1", "2", "3"],
        "VerbForm": ["Fin", "Inf"],
        "Tense": ["Pres"],
        "Polarity": ["Neg", "Pos"],
    },
}

DETECTION_EMPTY = {"scripts": [], "hint_words": [], "profiles": []}

LATIN = [
    {"range": ["0041", "005A"], "weight": 1.0},
    {"range": ["0061", "007A"], "weight": 1.0},
    {"range": ["00C0", "00FF"], "weight": 1.0},
    {"range": ["0100", "017F"], "weight": 1.0},
]


def _de_artefact() -> dict:
    """A German-shaped fixture surface: the F1 token's
    paradigm (the noun *Schraube* and the verb *schrauben*
    sharing the form *schrauben*), the plural determiner
    *keine*, and two narrowing constraints — one of them
    polarity-relevant, carrying its audit trace and the
    minimal pair the gate executes below."""
    return {
        "format": 2,
        "lang": "de",
        "token_strategy": "unicode_word_runs",
        "feature_vocabulary": copy.deepcopy(VOCABULARY),
        "paradigms": [
            {"lemma": "schraube", "category": "NOUN", "forms": [
                {"form": "schraube", "features": {"Number": "Sing"}},
                {"form": "schrauben", "features": {"Number": "Pl"}},
            ]},
            {"lemma": "schrauben", "category": "VERB", "forms": [
                {"form": "schrauben",
                 "features": {"VerbForm": "Inf"}},
                {"form": "schrauben",
                 "features": {"Person": "3", "Number": "Pl",
                              "VerbForm": "Fin", "Tense": "Pres"}},
            ]},
            {"lemma": "kein", "category": "DET", "forms": [
                {"form": "keine",
                 "features": {"Number": "Pl", "Polarity": "Neg"}},
                {"form": "keinen",
                 "features": {"Case": "Acc", "Gender": "Masc",
                              "Number": "Sing", "Polarity": "Neg"}},
            ]},
            {"lemma": "liefern", "category": "VERB", "forms": [
                {"form": "liefert",
                 "features": {"Person": "3", "Number": "Sing",
                              "VerbForm": "Fin", "Tense": "Pres"}},
            ]},
        ],
        "constraints": [
            {"id": "np-membership", "shape": "zone_membership",
             "zone": "np", "categories": ["DET", "NOUN", "ADJ"]},
            {"id": "np-agreement", "shape": "bundle_incompatibility",
             "zone": "np", "mate_zone": "np",
             "features": ["Number"],
             "polarity_relevant": True,
             "audit_ref": "AUDIT-SHEET-de item 4 (determiner "
                          "agreement is bundle compatibility)",
             "minimal_pair": "mp-np-agreement"},
        ],
        "routing": {"capitalized_tokens": "evidence"},
        "detection": copy.deepcopy(DETECTION_EMPTY),
    }


def _surface(data: dict, pack_id: str = "lang-de") -> f2.Format2Surface:
    return f2.format2_surface_from_artefact(
        data, pack_id=pack_id, pack_version="0.0.0",
        artefact_sha256="0" * 64)


def _routing_surface(lang: str, train: str, hints: tuple[str, ...],
                     capitalized: str) -> f2.Format2Surface:
    """A routing fixture surface whose detection data is built
    from a training paragraph, in the detection corpus's
    manner. Two surfaces built from the same data and
    differing only in the routing declaration are the routing
    fixture pair."""
    return _surface({
        "format": 2,
        "lang": lang,
        "token_strategy": "unicode_word_runs",
        "feature_vocabulary": copy.deepcopy(VOCABULARY),
        "paradigms": [],
        "routing": {"capitalized_tokens": capitalized},
        "detection": {
            "scripts": [{"range": [lo, hi], "weight": w}
                        for lo, hi, w in (
                            ("0041", "005A", 1.0),
                            ("0061", "007A", 1.0),
                            ("00C0", "00FF", 1.0),
                            ("0100", "017F", 1.0))],
            "hint_words": list(hints),
            "profiles": list(ls.trigram_profile(train, 300)),
        },
    }, pack_id=f"lang-{lang}")


DE_TRAIN = (
    "Der vorliegende Vertrag regelt die Bedingungen, unter "
    "denen das Unternehmen die beschriebenen Leistungen "
    "erbringt. Die Parteien vereinbaren, dass jede Änderung "
    "der Schriftform bedarf und von beiden Seiten zu "
    "unterzeichnen ist.")
DE_HINTS = ("der", "die", "das", "und", "ist", "von", "mit",
            "sich", "eine", "einen", "wird", "bei", "nach",
            "dass", "jede", "beiden", "zur")
EN_TRAIN = (
    "This agreement sets out the terms under which the "
    "company will provide the services described in the "
    "schedule. The parties agree that any amendment must be "
    "made in writing and signed by both of them.")
EN_HINTS = ("the", "of", "and", "a", "an", "in", "to", "is",
            "shall", "any", "under", "this", "that", "with",
            "for", "from", "will", "may", "party", "agreement")
ES_TRAIN = (
    "El presente contrato establece las condiciones bajo las "
    "cuales la empresa prestará los servicios descritos en el "
    "anexo. Las partes acuerdan que cualquier modificación "
    "deberá constar por escrito y ser firmada por ambas.")
ES_HINTS = ("el", "la", "los", "las", "de", "del", "que", "en",
            "una", "con", "por", "para", "este", "esta", "será",
            "podrá", "durante", "entre")


class TestReadingSets(unittest.TestCase):
    def test_the_f1_token_carries_all_of_its_readings(self):
        surface = _surface(_de_artefact())
        readings = f2.readings_for_token(surface, "Schrauben")
        self.assertEqual(readings, frozenset({
            Reading("schraube", "NOUN", (("Number", "Pl"),)),
            Reading("schrauben", "VERB", (("VerbForm", "Inf"),)),
            Reading("schrauben", "VERB", (
                ("Number", "Pl"), ("Person", "3"),
                ("Tense", "Pres"), ("VerbForm", "Fin"))),
        }))

    def test_an_undeclared_form_is_unknown_not_a_wildcard(self):
        surface = _surface(_de_artefact())
        self.assertEqual(
            f2.readings_for_token(surface, "unbekannt"),
            frozenset())

    def test_the_three_test_forms(self):
        readings = frozenset({
            Reading("x", "NOUN", (("Number", "Pl"),)),
            Reading("x", "VERB", (("Number", "Pl"),
                                  ("VerbForm", "Inf"))),
        })
        self.assertTrue(required(readings, {"VerbForm": "Inf"}))
        self.assertFalse(required(readings, {"VerbForm": "Fin"}))
        self.assertTrue(excluded(readings, {"Polarity": "Neg"}))
        self.assertFalse(excluded(readings, {"Number": "Pl"}))
        # EXHAUSTED is the forcing form: it holds only when
        # every surviving reading satisfies the constraint,
        # and never on the empty set.
        self.assertTrue(exhausted(readings, {"Number": "Pl"}))
        self.assertFalse(exhausted(readings, {"VerbForm": "Inf"}))
        self.assertFalse(exhausted(frozenset(), {"Number": "Pl"}))
        self.assertTrue(forced(readings, {"Number": "Pl"}))
        self.assertFalse(forced(readings, {"VerbForm": "Fin"}))

    def test_affix_chain_expansion_at_load(self):
        data = _de_artefact()
        data["affix_chains"] = [{
            "lemma": "gonggeupha", "category": "VERB",
            "stem": "gonggeup",
            "slots": [{
                "id": "ending",
                "members": [
                    {"form": "ha",
                     "features": {"VerbForm": "Fin"}},
                    {"form": "ji",
                     "features": {"VerbForm": "Inf"}},
                ],
            }],
        }]
        surface = _surface(data)
        self.assertEqual(
            f2.readings_for_token(surface, "gonggeupha"),
            frozenset({Reading("gonggeupha", "VERB",
                               (("VerbForm", "Fin"),))}))
        self.assertEqual(
            f2.readings_for_token(surface, "gonggeupji"),
            frozenset({Reading("gonggeupha", "VERB",
                               (("VerbForm", "Inf"),))}))


class TestNarrowing(unittest.TestCase):
    def _zones(self, surface):
        return {"np": [
            f2.readings_for_token(surface, "keine"),
            f2.readings_for_token(surface, "schrauben"),
        ]}

    def test_the_en_token_narrows_to_its_noun_reading_in_np(self):
        # The F1 shape, in the reading model: *Schrauben* keeps
        # all three readings until the NP zone's declared
        # constraints narrow it — agreement with *keine* (a
        # Number=Pl mate) removes nothing the noun reading
        # needs, and zone membership removes the verb readings,
        # which cannot continue a noun-phrase zone.
        surface = _surface(_de_artefact())
        result = narrow_reading_zones(
            self._zones(surface), surface.constraints)
        self.assertEqual(
            result.zones["np"][1],
            frozenset({Reading("schraube", "NOUN",
                               (("Number", "Pl"),))}))
        self.assertTrue(result.steps)
        self.assertTrue(all(
            step.constraint_id in ("np-membership", "np-agreement")
            for step in result.steps))

    def test_bundle_incompatibility_removes_the_unsupported(self):
        surface = _surface(_de_artefact())
        zones = {"np": [
            f2.readings_for_token(surface, "keinen"),
            f2.readings_for_token(surface, "schrauben"),
        ]}
        agreement = next(
            c for c in surface.constraints
            if c.id == "np-agreement")
        result = narrow_reading_zones(zones, (agreement,))
        # *keinen* is Number=Sing; the noun reading of
        # *schrauben* is Number=Pl and no zone-mate supports
        # it, so it is removed — while the infinitive reading,
        # which asserts no Number, is compatible and survives
        # this constraint (membership is another constraint's
        # work, and is not smuggled into this one).
        self.assertNotIn(
            Reading("schraube", "NOUN", (("Number", "Pl"),)),
            result.zones["np"][1])
        self.assertIn(
            Reading("schrauben", "VERB", (("VerbForm", "Inf"),)),
            result.zones["np"][1])

    def test_the_closure_does_not_depend_on_order(self):
        surface = _surface(_de_artefact())
        forward = narrow_reading_zones(
            self._zones(surface), surface.constraints)
        backward = narrow_reading_zones(
            self._zones(surface),
            tuple(reversed(surface.constraints)))
        self.assertEqual(forward.zones, backward.zones)

    def test_every_polarity_relevant_constraints_pair_runs(self):
        # The check on a polarity-relevant constraint is its
        # minimal pair, executed: for each such constraint on
        # the fixture surface, the registered pair must run —
        # a constraint whose pair does not run does not ship.
        surface = _surface(_de_artefact())
        executors = {"mp-np-agreement": self._pair_np_agreement}
        relevant = [c for c in surface.constraints
                    if c.polarity_relevant]
        self.assertTrue(relevant)
        for constraint in relevant:
            with self.subTest(constraint=constraint.id):
                self.assertIn(constraint.minimal_pair, executors)
                executors[constraint.minimal_pair](surface,
                                                   constraint)

    def _pair_np_agreement(self, surface, constraint):
        # The pair: with a plural determiner the plural noun
        # reading survives agreement narrowing; with a singular
        # determiner it does not. Both halves are the
        # constraint's own doing (agreement alone is applied).
        plural = narrow_reading_zones(
            {"np": [f2.readings_for_token(surface, "keine"),
                    f2.readings_for_token(surface, "schrauben")]},
            (constraint,))
        self.assertIn(
            Reading("schraube", "NOUN", (("Number", "Pl"),)),
            plural.zones["np"][1])
        singular = narrow_reading_zones(
            {"np": [f2.readings_for_token(surface, "keinen"),
                    f2.readings_for_token(surface, "schrauben")]},
            (constraint,))
        self.assertNotIn(
            Reading("schraube", "NOUN", (("Number", "Pl"),)),
            singular.zones["np"][1])


class TestValidator(unittest.TestCase):
    def test_a_valid_artefact_resolves(self):
        self.assertEqual(
            f2.validate_format2_surface(_de_artefact()), [])

    def test_missing_routing_declaration_is_refused(self):
        data = _de_artefact()
        del data["routing"]
        defects = f2.validate_format2_surface(data)
        self.assertTrue(
            any("routing" in d for d in defects), defects)
        with self.assertRaises(ValueError):
            _surface(data)

    def test_an_out_of_set_constraint_shape_is_refused(self):
        data = _de_artefact()
        data["constraints"] = [{
            "id": "gov-1", "shape": "government",
            "zone": "np", "governs": "Case",
        }]
        defects = f2.validate_format2_surface(data)
        self.assertTrue(
            any("government" in d and "shape" in d
                for d in defects), defects)

    def test_a_disjunctive_bundle_value_is_refused(self):
        data = _de_artefact()
        data["paradigms"][0]["forms"][1]["features"] = {
            "Number": ["Pl", "Sing"]}
        defects = f2.validate_format2_surface(data)
        self.assertTrue(
            any("single" in d for d in defects), defects)

    def test_an_undeclared_feature_is_refused(self):
        data = _de_artefact()
        data["paradigms"][0]["forms"][1]["features"] = {
            "Mood": "Ind"}
        defects = f2.validate_format2_surface(data)
        self.assertTrue(
            any("Mood" in d for d in defects), defects)

    def test_a_polarity_relevant_constraint_needs_its_pair(self):
        data = _de_artefact()
        for entry in data["constraints"]:
            entry.pop("minimal_pair", None)
        defects = f2.validate_format2_surface(data)
        self.assertTrue(
            any("minimal_pair" in d for d in defects), defects)


class TestFormat2Router(unittest.TestCase):
    # A German-shaped quote whose discriminator evidence sits
    # entirely in capitalized common nouns: the lead token is
    # a shared lowercase word that singles out nobody, no hint
    # word and no disjoint script carries the decision — the
    # nouns' characters are the only signal, and the legacy
    # core rule discarded exactly those tokens as
    # proper-noun-shaped.
    QUOTE = "firma Schrauben Mütter Bolzen"

    def _surfaces(self, de_capitalized: str):
        return {
            "en": _routing_surface("en", EN_TRAIN, EN_HINTS,
                                   "excluded"),
            "es": _routing_surface("es", ES_TRAIN, ES_HINTS,
                                   "excluded"),
            "de": _routing_surface("de", DE_TRAIN, DE_HINTS,
                                   de_capitalized),
        }

    def test_declared_evidence_routes_the_german_quote(self):
        outcome = f2.route_pair_format2(
            self.QUOTE, "en", self._surfaces("evidence"))
        self.assertEqual(outcome.status, "routed")
        self.assertIsNotNone(outcome.surface)
        self.assertEqual(outcome.surface.lang, "de")

    def test_the_same_quote_abstains_when_excluded(self):
        # The fixture pair: the two de surfaces differ only in
        # the routing declaration. With the nouns excluded, the
        # quote's evidence is empty — and the format-2 router
        # abstains instead of falling back to the document's
        # English surface.
        outcome = f2.route_pair_format2(
            self.QUOTE, "en", self._surfaces("excluded"))
        self.assertEqual(outcome.status, "abstained")
        self.assertIsNone(outcome.surface)
        self.assertEqual(outcome.reason, "empty_evidence")

    def test_an_empty_evidence_quote_abstains(self):
        outcome = f2.route_pair_format2(
            "Acme GmbH, 12,000 units, 2024.", "de",
            self._surfaces("evidence"))
        self.assertEqual(outcome.status, "abstained")
        self.assertIsNone(outcome.surface)
        self.assertEqual(outcome.reason, "empty_evidence")

    def test_a_below_floor_pair_abstains(self):
        # Evidence exists (the quote singles out two languages
        # at once) but nothing clears the floors: the legacy
        # router would fall back to the document language; the
        # format-2 router abstains.
        outcome = f2.route_pair_format2(
            "der die la empresa", "es",
            self._surfaces("evidence"))
        self.assertEqual(outcome.status, "abstained")
        self.assertIsNone(outcome.surface)
        self.assertEqual(outcome.reason, "below_floor")


class TestFormat1Unchanged(unittest.TestCase):
    def test_the_shipped_surfaces_still_validate(self):
        for lang in ("en", "ko", "es", "de"):
            with self.subTest(lang=lang):
                raw = (ROOT / "packs" / "lang" / f"lang-{lang}"
                       / "language_surface.json").read_bytes()
                self.assertEqual(
                    ls.validate_surface(
                        json.loads(raw.decode("utf-8"))), [])

    def test_a_neutral_format1_quote_still_follows_the_document(self):
        # The legacy router's shipped behaviour, pinned beside
        # the format-2 abstention: a format-1 pair with no
        # evidence of its own is judged under the document's
        # language — format 2's abstention does not leak into
        # the legacy path.
        surfaces = {
            "en": ls.ENGLISH,
            "de": profile_config.pack_language_surface(
                ROOT / "packs" / "lang" / "lang-de"),
        }
        surf = ls.surface_for_pair(
            "Acme GmbH, 12,000 units, 2024.", "de", surfaces)
        self.assertEqual(surf.lang, "de")


if __name__ == "__main__":
    unittest.main()
