"""The format-2 template core.

Format 2's clause templates are declared pack data — named
zone structures — and the template core is the one generic
engine that consumes them: instantiation against a
template's zones, zone-based scope and binding, concord
collapse over zones, nested instances for embedding, and the
instance-level re-check. The engine never branches on a
template's family; the families are exercised here as
fixture surfaces (the three shipped shapes and the three
fixture-only ones), each authored from its typological
audit, ahead of any pack migration.

What is pinned here: the F1/F2/F3 probe shapes against a
German fixture surface built from the de audit sheet; one
fixture per operation family the legacy mechanism carried as
an operation (constituent rescue, the paired construction
including its lone member, predicate inheritance); the
Polarity=Neg combination rules (a negative auxiliary in the
anchor zone, affixal negation on the predicate's own
reading); endpoint naming's single rule; and the
zone-membership semantics the R2 critic required pinned —
membership is assertion, compatibility is not.
"""
from __future__ import annotations

import copy
import unittest

from pipeline import format2_surface as f2
from pipeline import template_core as tc
from pipeline.reading_model import (
    BundleIncompatibilityConstraint,
    Reading,
    ZoneMembershipConstraint,
    narrow_reading_zones,
)

VOCABULARY = {
    "source": "UD",
    "version": "2.14",
    "features": {
        "Case": ["Nom", "Acc"],
        "Gender": ["Masc", "Fem", "Neut"],
        "Number": ["Sing", "Pl"],
        "Person": ["1", "2", "3"],
        "VerbForm": ["Fin", "Inf", "Part"],
        "Tense": ["Pres", "Past"],
        "Polarity": ["Neg", "Pos"],
        "Role": ["Topic"],
    },
}

DETECTION_EMPTY = {"scripts": [], "hint_words": [], "profiles": []}


def _surface(data: dict, pack_id: str) -> f2.Format2Surface:
    return f2.format2_surface_from_artefact(
        data, pack_id=pack_id, pack_version="0.0.0",
        artefact_sha256="0" * 64)


def _base(lang: str) -> dict:
    return {
        "format": 2,
        "lang": lang,
        "token_strategy": "unicode_word_runs",
        "feature_vocabulary": copy.deepcopy(VOCABULARY),
        "paradigms": [],
        "routing": {"capitalized_tokens": "evidence"},
        "detection": copy.deepcopy(DETECTION_EMPTY),
    }


def _par(lemma: str, category: str, forms: list) -> dict:
    return {"lemma": lemma, "category": category,
            "forms": [{"form": form, "features": feats}
                      for form, feats in forms]}


# ------------------------------------------------------------------
# The German fixture surface (from the R1 audit sheet for de)
# ------------------------------------------------------------------


def _de_artefact() -> dict:
    data = _base("de")
    data["routing"] = {"capitalized_tokens": "evidence"}
    data["paradigms"] = [
        _par("firma", "NOUN", [("firma", {"Number": "Sing"}),
                               ("firmen", {"Number": "Pl"})]),
        _par("händler", "NOUN",
             [("händler", {"Number": "Sing"})]),
        _par("schraube", "NOUN",
             [("schraube", {"Number": "Sing"}),
              ("schrauben", {"Number": "Pl"})]),
        _par("mutter", "NOUN", [("mutter", {"Number": "Sing"}),
                                ("muttern", {"Number": "Pl"})]),
        _par("stärke", "NOUN", [("stärke", {"Number": "Sing"})]),
        _par("mehl", "NOUN", [("mehl", {"Number": "Sing"})]),
        _par("werkstatt", "NOUN",
             [("werkstatt", {"Number": "Sing"})]),
        _par("direktor", "NOUN",
             [("direktor", {"Number": "Sing"})]),
        _par("unternehmen", "NOUN",
             [("unternehmen", {"Number": "Sing"}),
              ("unternehmen", {"Number": "Pl"})]),
        _par("vertrag", "NOUN",
             [("vertrag", {"Number": "Sing"})]),
        _par("liefern", "VERB", [
            ("liefert", {"Person": "3", "Number": "Sing",
                         "VerbForm": "Fin", "Tense": "Pres"}),
            ("liefern", {"VerbForm": "Inf"}),
            ("liefern", {"Person": "3", "Number": "Pl",
                         "VerbForm": "Fin", "Tense": "Pres"})]),
        _par("schrauben", "VERB", [
            ("schrauben", {"VerbForm": "Inf"}),
            ("schrauben", {"Person": "3", "Number": "Pl",
                           "VerbForm": "Fin",
                           "Tense": "Pres"})]),
        _par("erklären", "VERB", [
            ("erklärte", {"Person": "3", "Number": "Sing",
                          "VerbForm": "Fin", "Tense": "Past"})]),
        _par("gelten", "VERB", [
            ("gilt", {"Person": "3", "Number": "Sing",
                      "VerbForm": "Fin", "Tense": "Pres"})]),
        # *die* is syncretic: feminine singular and plural —
        # two readings of one form, never a disjunctive value.
        _par("die", "DET", [
            ("die", {"Gender": "Fem", "Number": "Sing"}),
            ("die", {"Number": "Pl"})]),
        _par("der", "DET",
             [("der", {"Gender": "Masc", "Number": "Sing"})]),
        _par("das", "DET",
             [("das", {"Gender": "Neut", "Number": "Sing"})]),
        _par("kein", "DET", [
            ("keine", {"Number": "Pl", "Polarity": "Neg"}),
            ("keine", {"Gender": "Fem", "Number": "Sing",
                       "Polarity": "Neg"}),
            ("keinen", {"Case": "Acc", "Gender": "Masc",
                        "Number": "Sing", "Polarity": "Neg"})]),
        _par("es", "PRON",
             [("es", {"Person": "3", "Number": "Sing"})]),
        _par("nicht", "ADV", [("nicht", {"Polarity": "Neg"})]),
        _par("sondern", "CCONJ", [("sondern", {})]),
        _par("aber", "CCONJ", [("aber", {})]),
        _par("weder", "CCONJ", [("weder", {})]),
        _par("noch", "ADV", [("noch", {})]),
        _par("noch", "CCONJ", [("noch", {})]),
        _par("an", "ADP", [("an", {})]),
        _par("dass", "SCONJ", [("dass", {})]),
        _par("wenn", "SCONJ", [("wenn", {})]),
    ]
    data["constraints"] = [
        {"id": "np-membership", "shape": "zone_membership",
         "zone": "np", "categories": ["DET", "NOUN", "ADJ"]},
        {"id": "np-agreement", "shape": "bundle_incompatibility",
         "zone": "np", "mate_zone": "np", "features": ["Number"],
         "polarity_relevant": True,
         "audit_ref": "AUDIT-SHEET-de item 4 (case and "
                      "syncretism: agreement is bundle "
                      "compatibility)",
         "minimal_pair": "mp-np-agreement"},
        {"id": "anchor-membership", "shape": "zone_membership",
         "zone": "finite", "categories": ["VERB", "AUX"],
         "features": {"VerbForm": "Fin"}},
    ]
    data["constructions"] = [
        {"kind": "negator", "id": "nicht-sentence",
         "construction": "sentence", "lemma": "nicht",
         "zones": ["mittelfeld", "nachfeld"],
         "scope": "predicate_complex"},
        {"kind": "negator", "id": "nicht-constituent",
         "construction": "constituent", "lemma": "nicht",
         "zones": ["mittelfeld", "nachfeld"],
         "scope": "constituent",
         "rescue_constituent": "sondern"},
        {"kind": "negator", "id": "kein-determiner",
         "construction": "determiner", "lemma": "kein",
         "zones": ["vorfeld", "mittelfeld", "nachfeld"],
         "scope": "head"},
        {"kind": "paired", "id": "weder-noch",
         "carriers": ["weder", "noch"],
         "scope_zones": ["mittelfeld", "nachfeld"],
         "lone_member": "possible"},
    ]
    data["boundary_declarations"] = [
        {"id": "dass-comp", "kind": "complementiser",
         "surface": "dass", "match": "token",
         "effect": "excluded"},
        {"id": "wenn-cond", "kind": "conditional",
         "surface": "wenn", "match": "token",
         "effect": "excluded"},
    ]
    data["templates"] = [
        {"id": "de-main-v2", "family": "v2-bracket",
         "zones": [
             {"id": "vorfeld", "role": "any-constituent"},
             {"id": "finite", "role": "predicate-anchor",
              "position": 2},
             {"id": "mittelfeld",
              "role": "arguments-and-scope"},
             {"id": "verbalklammer",
              "role": "predicate-remainder"},
             {"id": "nachfeld", "role": "extraposed"}],
         "subject_zone": ["vorfeld", "mittelfeld"],
         "coordination": {"markers": ["aber"]}},
        {"id": "de-question-v1", "family": "v2-bracket",
         "zones": [
             {"id": "finite", "role": "predicate-anchor",
              "position": 1},
             {"id": "mittelfeld",
              "role": "arguments-and-scope"},
             {"id": "verbalklammer",
              "role": "predicate-remainder"}],
         "subject_zone": ["mittelfeld"]},
        {"id": "de-subordinate-final", "family": "v2-bracket",
         "zones": [
             {"id": "mittelfeld",
              "role": "arguments-and-scope"},
             {"id": "verbalklammer",
              "role": "predicate-remainder"},
             {"id": "finite", "role": "predicate-anchor"}],
         "subject_zone": ["mittelfeld"]},
    ]
    return data


class TestGermanFixture(unittest.TestCase):
    """The stage-6 probe shapes against the de fixture
    surface: F1 (the -en plural under a determiner), F2 (the
    V2 subject between anchor and *nicht*), F3 (the bare span
    cut from a marked embedding)."""

    @classmethod
    def setUpClass(cls):
        cls.surface = _surface(_de_artefact(), "lang-de")

    def verdict(self, subject, obj, quote, excerpt=None):
        return tc.template_verdict(
            self.surface,
            tc.Candidate(subject, "liefern", obj),
            quote, excerpt if excerpt is not None else quote)

    def test_f1_the_plural_keeps_its_noun_reading(self):
        # The corpus face of F1 (de-companies_positive): the
        # plural's verb readings no longer break the phrase —
        # the sentence attests.
        v = self.verdict(
            "Firma", "Schrauben",
            "Die Firma liefert Schrauben an die Werkstatt",
            "Die Firma liefert Schrauben an die Werkstatt.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_f1_the_negated_determiner_binds_the_plural(self):
        # The brief's F1 shape: the -en plural object under
        # *kein-* negation must not escape — the determiner
        # binds the plural as its head, and the affirmative
        # candidate is refused.
        v = self.verdict("Firma", "Schrauben",
                         "Die Firma liefert keine Schrauben",
                         "Die Firma liefert keine Schrauben.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:determiner:kein", v.effects)

    def test_f1_narrowing_leaves_the_noun_reading_in_the_np(self):
        instances = tc.instantiate_sentence(
            self.surface, "Die Firma liefert keine Schrauben.")
        main = next(i for i in instances
                    if i.template.id == "de-main-v2")
        token = next(t for t in main.zone_tokens("mittelfeld")
                     if t.folded == "schrauben")
        self.assertEqual(token.readings, frozenset({
            Reading("schraube", "NOUN",
                    (("Number", "Pl"),))}))

    def test_f2_subject_between_anchor_and_nicht(self):
        # F2's shape: V2, the subject after the finite verb,
        # *nicht* clause-final in the Mittelfeld. Scope is a
        # zone statement; the subject's position is not an
        # input, and the negation binds the complex.
        v = self.verdict(
            "Händler", "Schrauben",
            "Es liefert der Händler die Schrauben nicht",
            "Es liefert der Händler die Schrauben nicht.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:predicate_complex", v.effects)

    def test_f2_the_same_frame_without_nicht_attests(self):
        v = self.verdict(
            "Händler", "Schrauben",
            "Es liefert der Händler die Schrauben",
            "Es liefert der Händler die Schrauben.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_f2_topicalised_object_still_scopes_by_zone(self):
        v = self.verdict(
            "Firma", "Schrauben",
            "Schrauben liefert die Firma nicht",
            "Schrauben liefert die Firma nicht.")
        self.assertEqual(v.status, tc.REFUSED)

    def test_v1_question_instantiates(self):
        v = self.verdict("Firma", "Schrauben",
                         "Liefert die Firma Schrauben",
                         "Liefert die Firma Schrauben?")
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertEqual(v.template_id, "de-question-v1")

    def test_f3_bare_span_in_a_marked_embedding_refuses(self):
        # The span is clean on its own; the excerpt's boundary
        # marker puts it inside a nested instance whose
        # environment excludes it.
        v = self.verdict(
            "Unternehmen", "Schrauben",
            "das Unternehmen Schrauben liefert",
            "Der Direktor erklärte, dass das Unternehmen "
            "Schrauben liefert.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:complementiser", v.effects)

    def test_f3_the_same_span_as_a_root_instance_attests(self):
        v = self.verdict(
            "Unternehmen", "Schrauben",
            "das Unternehmen Schrauben liefert",
            "Das Unternehmen Schrauben liefert.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_f3_the_frame_included_in_the_quote_also_refuses(self):
        v = self.verdict(
            "Unternehmen", "Schrauben",
            "Der Direktor erklärte, dass das Unternehmen "
            "Schrauben liefert",
            "Der Direktor erklärte, dass das Unternehmen "
            "Schrauben liefert.")
        self.assertEqual(v.status, tc.REFUSED)

    def test_f3_a_conditional_antecedent_refuses(self):
        v = self.verdict(
            "Unternehmen", "Schrauben",
            "das Unternehmen Schrauben liefert",
            "Wenn das Unternehmen Schrauben liefert, gilt "
            "der Vertrag.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:conditional", v.effects)

    def test_naming_does_not_cross_an_instance_boundary(self):
        # The director is named in the matrix instance, the
        # predicate in the nested one: neither instance states
        # the candidate, and the nested one excludes its own
        # proposition — the candidate is not attested.
        v = self.verdict(
            "Direktor", "Schrauben",
            "Der Direktor erklärte, dass das Unternehmen "
            "Schrauben liefert",
            "Der Direktor erklärte, dass das Unternehmen "
            "Schrauben liefert.")
        self.assertEqual(v.status, tc.UNATTESTED)

    def test_constituent_rescue_rescopes_nicht(self):
        # "nicht Schrauben, sondern Muttern": the rescue
        # re-scopes the negator to its constituent — the
        # rescued object attests, the negated one refuses,
        # and the sentence construction of the same lemma
        # does not also fire.
        rescued = self.verdict(
            "Firma", "Muttern",
            "Die Firma liefert nicht Schrauben, sondern "
            "Muttern",
            "Die Firma liefert nicht Schrauben, sondern "
            "Muttern.")
        self.assertEqual(rescued.status, tc.ATTESTED)
        negated = self.verdict(
            "Firma", "Schrauben",
            "Die Firma liefert nicht Schrauben, sondern "
            "Muttern",
            "Die Firma liefert nicht Schrauben, sondern "
            "Muttern.")
        self.assertEqual(negated.status, tc.REFUSED)
        self.assertIn("negated:constituent:nicht-constituent",
                      negated.effects)

    def test_paired_construction_negates_both_spans(self):
        for obj in ("Schrauben", "Muttern"):
            with self.subTest(object=obj):
                v = self.verdict(
                    "Firma", obj,
                    "Die Firma liefert weder Schrauben noch "
                    "Muttern",
                    "Die Firma liefert weder Schrauben noch "
                    "Muttern.")
                self.assertEqual(v.status, tc.REFUSED)
                self.assertIn("negated:paired:weder-noch",
                              v.effects)

    def test_a_lone_pair_member_holds(self):
        # Temporal *noch* against the pair's close member:
        # the member reading is not forced — a competing
        # reading survives — so the clause holds rather than
        # the lone member negating as a fact.
        v = self.verdict(
            "Firma", "Schrauben",
            "Die Firma liefert noch Schrauben",
            "Die Firma liefert noch Schrauben.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("hold:lone_member:weder-noch", v.effects)

    def test_a_forced_lone_member_negates(self):
        # The same member with its competing reading gone:
        # every surviving reading is the carrier reading, the
        # member is forced, and its span negates.
        template = next(t for t in self.surface.templates
                        if t.id == "de-main-v2")
        carrier = tc.TokenItem(
            "noch", 3, frozenset(
                {Reading("noch", "CCONJ", ())}))
        obj = tc.TokenItem(
            "schrauben", 4, frozenset(
                {Reading("schraube", "NOUN",
                         (("Number", "Pl"),))}))
        instance = tc.Instance(
            template=template,
            zones=(("mittelfeld", (carrier, obj)),),
            steps=())
        effect = tc._paired_effect(
            self.surface,
            [(carrier, "mittelfeld"), (obj, "mittelfeld")],
            [obj])
        self.assertEqual(effect, "negated:paired:weder-noch")
        self.assertIsNotNone(instance)

    def test_predicate_inheritance_and_no_leak(self):
        # "keine Stärke, aber Mehl": the *aber* segment has
        # no anchor and inherits *liefert*; its own polarity
        # is its own — the donor's determiner negation binds
        # *Stärke* in the donor segment and does not leak
        # into the inherited occurrence.
        inherited = self.verdict(
            "Firma", "Mehl",
            "Die Firma liefert keine Stärke, aber Mehl",
            "Die Firma liefert keine Stärke, aber Mehl.")
        self.assertEqual(inherited.status, tc.ATTESTED)
        self.assertIn("predicate:inheritance",
                      inherited.effects)
        donor = self.verdict(
            "Firma", "Stärke",
            "Die Firma liefert keine Stärke, aber Mehl",
            "Die Firma liefert keine Stärke, aber Mehl.")
        self.assertEqual(donor.status, tc.REFUSED)
        self.assertIn("negated:determiner:kein", donor.effects)

    def test_the_fixtures_polarity_pair_runs(self):
        # The de fixture's polarity-relevant constraint
        # carries the same executed minimal pair discipline
        # as the reading-model gate: plural determiner, the
        # plural noun reading survives; singular, it is
        # removed.
        surface = self.surface
        constraint = next(
            c for c in surface.constraints
            if c.id == "np-agreement")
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


# ------------------------------------------------------------------
# predicate-final: a Korean-shaped surface (affix chains) and a
# Turkish-shaped one (affixal negation)
# ------------------------------------------------------------------


def _ko_artefact() -> dict:
    data = _base("ko")
    data["routing"] = {"capitalized_tokens": "excluded"}
    data["affix_chains"] = [
        {"lemma": "hoesa", "category": "NOUN", "stem": "hoesa",
         "slots": [{"id": "particle", "members": [
             {"form": "", "features": {}},
             {"form": "neun",
              "features": {"Role": "Topic"}},
             {"form": "ga",
              "features": {"Case": "Nom"}}]}]},
        {"lemma": "nasa", "category": "NOUN", "stem": "nasa",
         "slots": [{"id": "particle", "members": [
             {"form": "", "features": {}},
             {"form": "reul",
              "features": {"Case": "Acc"}},
             {"form": "neun",
              "features": {"Role": "Topic"}}]}]},
        {"lemma": "gonggeupha", "category": "VERB",
         "stem": "gonggeup",
         "slots": [{"id": "ending", "members": [
             {"form": "ha", "features": {"VerbForm": "Fin"}},
             {"form": "haji",
              "features": {"VerbForm": "Inf"}}]}]},
    ]
    data["paradigms"] = [
        _par("anh", "AUX", [("anh", {"VerbForm": "Fin",
                                     "Polarity": "Neg"})]),
    ]
    data["templates"] = [
        {"id": "ko-main-final", "family": "predicate-final",
         "zones": [
             {"id": "arguments",
              "role": "arguments-and-scope"},
             {"id": "remainder",
              "role": "predicate-remainder"},
             {"id": "predicate", "role": "predicate-anchor"}],
         "subject_zone": ["arguments"],
         "subject_recovery": "inheritance"},
    ]
    return data


def _tr_artefact() -> dict:
    data = _base("tr")
    data["routing"] = {"capitalized_tokens": "excluded"}
    data["paradigms"] = [
        _par("şirket", "NOUN", [("şirket", {"Number": "Sing"})]),
        _par("vida", "NOUN", [("vida", {"Number": "Sing"}),
                              ("vidaları", {"Case": "Acc",  # noqa: RUF001
                                             "Number": "Pl"})]),
    ]
    data["affix_chains"] = [
        {"lemma": "tedarik", "category": "VERB",
         "stem": "tedariket",
         "slots": [{"id": "ending", "members": [
             {"form": "ti",
              "features": {"VerbForm": "Fin",
                           "Tense": "Past"}},
             {"form": "medi",
              "features": {"VerbForm": "Fin",
                            "Tense": "Past",
                            "Polarity": "Neg"}}]}]},
    ]
    data["templates"] = [
        {"id": "tr-main-final", "family": "predicate-final",
         "zones": [
             {"id": "arguments",
              "role": "arguments-and-scope"},
             {"id": "predicate", "role": "predicate-anchor"}],
         "subject_zone": ["arguments"]},
    ]
    return data


class TestPredicateFinal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ko = _surface(_ko_artefact(), "lang-ko")
        cls.tr = _surface(_tr_artefact(), "lang-tr")

    def test_ko_affirmative_attests(self):
        v = tc.template_verdict(
            self.ko, tc.Candidate("hoesa", "gonggeupha", "nasa"),
            "hoesaneun nasareul gonggeupha",
            "hoesaneun nasareul gonggeupha.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_ko_negative_auxiliary_negates_the_complex(self):
        # The frame shape: the lexical verb stands in the
        # remainder zone as a non-finite reading, the negative
        # auxiliary in the anchor zone carries Polarity=Neg —
        # no negator construction need be present for the
        # complex to be negative under that reading, and the
        # affirmative candidate holds.
        v = tc.template_verdict(
            self.ko, tc.Candidate("hoesa", "gonggeupha", "nasa"),
            "hoesaneun nasareul gonggeuphaji anh",
            "hoesaneun nasareul gonggeuphaji anh.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("hold:polarity_neg_reading", v.effects)

    def test_tr_affixal_negation_on_the_predicates_reading(self):
        affirmative = tc.template_verdict(
            self.tr, tc.Candidate("şirket", "tedarik", "vida"),
            "şirket vidaları tedariketti",  # noqa: RUF001
            "şirket vidaları tedariketti.")  # noqa: RUF001
        self.assertEqual(affirmative.status, tc.ATTESTED)
        negative = tc.template_verdict(
            self.tr, tc.Candidate("şirket", "tedarik", "vida"),
            "şirket vidaları tedariketmedi",  # noqa: RUF001
            "şirket vidaları tedariketmedi.")  # noqa: RUF001
        self.assertEqual(negative.status, tc.REFUSED)
        self.assertIn("hold:polarity_neg_reading",
                      negative.effects)


# ------------------------------------------------------------------
# fixed-svo: a Spanish-shaped surface (concord, pro-drop,
# hold-effect) and an English-shaped one (do-support)
# ------------------------------------------------------------------


def _es_artefact() -> dict:
    data = _base("es")
    data["routing"] = {"capitalized_tokens": "excluded"}
    data["concord"] = "non-strict"
    data["paradigms"] = [
        _par("empresa", "NOUN",
             [("empresa", {"Number": "Sing"}),
              ("empresas", {"Number": "Pl"})]),
        _par("tornillo", "NOUN",
             [("tornillo", {"Number": "Sing"}),
              ("tornillos", {"Number": "Pl"})]),
        _par("suministrar", "VERB", [
            ("suministra", {"Person": "3", "Number": "Sing",
                            "VerbForm": "Fin",
                            "Tense": "Pres"}),
            ("suministran", {"Person": "3", "Number": "Pl",
                             "VerbForm": "Fin",
                             "Tense": "Pres"}),
            ("suministrar", {"VerbForm": "Inf"})]),
        _par("temer", "VERB", [
            ("teme", {"Person": "3", "Number": "Sing",
                      "VerbForm": "Fin", "Tense": "Pres"})]),
        _par("la", "DET",
             [("la", {"Gender": "Fem", "Number": "Sing"})]),
        _par("nadie", "PRON", [("nadie", {"Polarity": "Neg"})]),
        _par("nunca", "ADV", [("nunca", {"Polarity": "Neg"})]),
        _par("no", "ADV", [("no", {"Polarity": "Neg"})]),
        _par("que", "SCONJ", [("que", {})]),
    ]
    data["constructions"] = [
        {"kind": "negator", "id": "no-sentence",
         "construction": "sentence", "lemma": "no",
         "zones": ["negator"], "scope": "predicate_complex"},
        {"kind": "negator", "id": "nadie-member",
         "construction": "concord-member", "lemma": "nadie",
         "zones": ["subject", "arguments"],
         "scope": "predicate_complex"},
        {"kind": "negator", "id": "nunca-member",
         "construction": "concord-member", "lemma": "nunca",
         "zones": ["negator", "arguments"],
         "scope": "predicate_complex"},
        {"kind": "negator", "id": "expletive-no",
         "construction": "sentence", "lemma": "no",
         "zones": ["negator", "subject", "arguments"],
         "scope": "predicate_complex",
         "hold_effect": True, "fires_after": "bq"},
    ]
    data["boundary_declarations"] = [
        {"id": "bq", "kind": "complementiser",
         "surface": "que", "match": "token",
         "effect": "excluded"},
    ]
    data["templates"] = [
        {"id": "es-main-svo", "family": "fixed-svo",
         "zones": [
             {"id": "subject", "role": "subject"},
             {"id": "negator", "role": "negator-carrier"},
             {"id": "finite", "role": "predicate-anchor"},
             {"id": "remainder",
              "role": "predicate-remainder"},
             {"id": "arguments",
              "role": "arguments-and-scope"}],
         "subject_zone": ["subject"],
         "subject_recovery": "agreement"},
    ]
    return data


def _en_artefact() -> dict:
    data = _base("en")
    data["routing"] = {"capitalized_tokens": "excluded"}
    data["paradigms"] = [
        _par("company", "NOUN",
             [("company", {"Number": "Sing"})]),
        _par("screw", "NOUN", [("screw", {"Number": "Sing"}),
                               ("screws", {"Number": "Pl"})]),
        _par("supply", "VERB", [
            ("supplies", {"Person": "3", "Number": "Sing",
                          "VerbForm": "Fin", "Tense": "Pres"}),
            ("supply", {"VerbForm": "Inf"})]),
        _par("do", "AUX", [
            ("does", {"Person": "3", "Number": "Sing",
                      "VerbForm": "Fin", "Tense": "Pres"})]),
        _par("the", "DET", [("the", {})]),
        _par("not", "ADV", [("not", {"Polarity": "Neg"})]),
    ]
    data["constructions"] = [
        {"kind": "negator", "id": "not-sentence",
         "construction": "sentence", "lemma": "not",
         "zones": ["negator"], "scope": "predicate_complex"},
    ]
    data["templates"] = [
        {"id": "en-main-svo", "family": "fixed-svo",
         "zones": [
             {"id": "subject", "role": "subject"},
             {"id": "finite", "role": "predicate-anchor"},
             {"id": "negator", "role": "negator-carrier"},
             {"id": "remainder",
              "role": "predicate-remainder"},
             {"id": "arguments",
              "role": "arguments-and-scope"}],
         "subject_zone": ["subject"]},
    ]
    return data


class TestFixedSvo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.es = _surface(_es_artefact(), "lang-es")
        cls.en = _surface(_en_artefact(), "lang-en")

    def es_verdict(self, quote, excerpt=None):
        return tc.template_verdict(
            self.es,
            tc.Candidate("empresa", "suministrar", "tornillo"),
            quote, excerpt if excerpt is not None else quote)

    def test_es_affirmative_and_plain_negation(self):
        self.assertEqual(
            self.es_verdict(
                "La empresa suministra tornillos",
                "La empresa suministra tornillos.").status,
            tc.ATTESTED)
        v = self.es_verdict(
            "La empresa no suministra tornillos",
            "La empresa no suministra tornillos.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:predicate_complex", v.effects)

    def test_es_a_preverbal_concord_member_negates_alone(self):
        v = self.es_verdict("Nadie suministra tornillos",
                            "Nadie suministra tornillos.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:predicate_complex", v.effects)

    def test_es_a_postverbal_member_without_a_governor_holds(self):
        v = self.es_verdict(
            "La empresa suministra tornillos nunca",
            "La empresa suministra tornillos nunca.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("hold:concord_ungoverned", v.effects)

    def test_es_a_governed_member_collapses_to_one_negation(self):
        v = self.es_verdict(
            "La empresa no suministra tornillos nunca",
            "La empresa no suministra tornillos nunca.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:predicate_complex", v.effects)
        self.assertNotIn("hold:concord_ungoverned", v.effects)

    def test_es_prodrop_recovers_by_agreement(self):
        v = self.es_verdict("Suministra tornillos",
                            "Suministra tornillos.")
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertIn("subject:agreement", v.effects)

    def test_es_prodrop_incompatible_agreement_holds(self):
        # The half of the collision the redesign closes: the
        # anchor's bundle excludes the candidate's subject,
        # so the candidate cannot be the dropped subject.
        v = self.es_verdict("Suministran tornillos",
                            "Suministran tornillos.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("subject:agreement_incompatible",
                      v.effects)

    def test_es_expletive_no_holds_its_configuration(self):
        # The expletive construction fires in the instance
        # its boundary opens, and the clause holds — the
        # hold, not a negation, is the recorded pathway.
        v = self.es_verdict(
            "que no suministra tornillos",
            "La empresa teme que no suministra tornillos.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("hold:expletive-no", v.effects)

    def test_en_do_support_negation(self):
        affirmative = tc.template_verdict(
            self.en, tc.Candidate("company", "supply", "screw"),
            "The company supplies screws",
            "The company supplies screws.")
        self.assertEqual(affirmative.status, tc.ATTESTED)
        negative = tc.template_verdict(
            self.en, tc.Candidate("company", "supply", "screw"),
            "The company does not supply screws",
            "The company does not supply screws.")
        self.assertEqual(negative.status, tc.REFUSED)
        self.assertIn("negated:predicate_complex",
                      negative.effects)


# ------------------------------------------------------------------
# The three fixture-only families: bipartite,
# sentence-final-particle, verb-initial
# ------------------------------------------------------------------


def _fr_artefact() -> dict:
    data = _base("fr")
    data["routing"] = {"capitalized_tokens": "excluded"}
    data["paradigms"] = [
        _par("société", "NOUN",
             [("société", {"Number": "Sing"})]),
        _par("vis", "NOUN", [("vis", {"Number": "Sing"})]),
        _par("fournir", "VERB", [
            ("fournit", {"Person": "3", "Number": "Sing",
                         "VerbForm": "Fin", "Tense": "Pres"}),
            ("fournir", {"VerbForm": "Inf"})]),
        _par("la", "DET",
             [("la", {"Gender": "Fem", "Number": "Sing"})]),
        _par("les", "DET", [("les", {"Number": "Pl"})]),
        _par("ne", "PART", [("ne", {})]),
        _par("pas", "ADV", [("pas", {"Polarity": "Neg"})]),
    ]
    data["constructions"] = [
        {"kind": "negator", "id": "ne-pas",
         "construction": "sentence",
         "carriers": ["ne", "pas"],
         "zones": ["carrier-pre", "carrier-post"],
         "scope": "predicate_complex"},
    ]
    data["templates"] = [
        {"id": "fr-main-bipartite", "family": "bipartite",
         "zones": [
             {"id": "subject", "role": "subject"},
             {"id": "carrier-pre", "role": "negator-carrier"},
             {"id": "finite", "role": "predicate-anchor"},
             {"id": "carrier-post", "role": "negator-carrier"},
             {"id": "arguments",
              "role": "arguments-and-scope"}],
         "subject_zone": ["subject"]},
    ]
    return data


def _sfp_artefact(force: str) -> dict:
    data = _base("zh")
    data["routing"] = {"capitalized_tokens": "excluded"}
    data["paradigms"] = [
        _par("gongsi", "NOUN", [("gongsi", {})]),
        _par("luosi", "NOUN", [("luosi", {})]),
        _par("gongying", "VERB",
             [("gongying", {"VerbForm": "Fin"})]),
        _par("meiyou", "PART",
             [("meiyou", {"Polarity": "Neg"})]),
    ]
    data["constructions"] = [
        {"kind": "negator", "id": "final-neg",
         "construction": "sentence", "lemma": "meiyou",
         "zones": ["final"], "scope": "predicate_complex",
         "force": force},
    ]
    data["templates"] = [
        {"id": "zh-main-sfp",
         "family": "sentence-final-particle",
         "zones": [
             {"id": "subject", "role": "subject"},
             {"id": "predicate", "role": "predicate-anchor"},
             {"id": "arguments",
              "role": "arguments-and-scope"},
             {"id": "final", "role": "negator-carrier"}],
         "subject_zone": ["subject"]},
    ]
    return data


def _vso_artefact() -> dict:
    data = _base("ga")
    data["routing"] = {"capitalized_tokens": "excluded"}
    data["paradigms"] = [
        _par("comhlacht", "NOUN", [("comhlacht", {})]),
        _par("scriu", "NOUN", [("scriu", {}),
                               ("scriuna", {"Number": "Pl"})]),
        _par("solathair", "VERB",
             [("solathair", {"VerbForm": "Fin"})]),
        _par("ni", "PART", [("ni", {"Polarity": "Neg"})]),
    ]
    data["constructions"] = [
        {"kind": "negator", "id": "ni-sentence",
         "construction": "sentence", "lemma": "ni",
         "zones": ["carrier"], "scope": "predicate_complex"},
    ]
    data["templates"] = [
        {"id": "ga-main-vso", "family": "verb-initial",
         "zones": [
             {"id": "carrier", "role": "negator-carrier"},
             {"id": "finite", "role": "predicate-anchor"},
             {"id": "subject", "role": "subject"},
             {"id": "arguments",
              "role": "arguments-and-scope"}],
         "subject_zone": ["subject"]},
    ]
    return data


class TestFixtureOnlyFamilies(unittest.TestCase):
    def test_bipartite_carriers_jointly_negate(self):
        surface = _surface(_fr_artefact(), "lang-fr")
        cand = tc.Candidate("société", "fournir", "vis")
        affirmative = tc.template_verdict(
            surface, cand, "La société fournit les vis",
            "La société fournit les vis.")
        self.assertEqual(affirmative.status, tc.ATTESTED)
        negative = tc.template_verdict(
            surface, cand, "La société ne fournit pas les vis",
            "La société ne fournit pas les vis.")
        self.assertEqual(negative.status, tc.REFUSED)
        self.assertIn("negated:predicate_complex",
                      negative.effects)

    def test_bipartite_a_lone_carrier_holds(self):
        # One carrier alone is not the construction: the
        # negation is possible, not realised, and the clause
        # holds rather than attesting over it.
        surface = _surface(_fr_artefact(), "lang-fr")
        cand = tc.Candidate("société", "fournir", "vis")
        for quote in ("La société ne fournit les vis",
                      "La société fournit pas les vis"):
            with self.subTest(quote=quote):
                v = tc.template_verdict(
                    surface, cand, quote, quote + ".")
                self.assertEqual(v.status, tc.REFUSED)
                self.assertIn("hold:partial_carrier", v.effects)

    def test_sentence_final_particle_negates_when_declarative(self):
        surface = _surface(_sfp_artefact("declarative"),
                           "lang-zh")
        cand = tc.Candidate("gongsi", "gongying", "luosi")
        affirmative = tc.template_verdict(
            surface, cand, "gongsi gongying luosi",
            "gongsi gongying luosi.")
        self.assertEqual(affirmative.status, tc.ATTESTED)
        negative = tc.template_verdict(
            surface, cand, "gongsi gongying luosi meiyou",
            "gongsi gongying luosi meiyou.")
        self.assertEqual(negative.status, tc.REFUSED)
        self.assertIn("negated:predicate_complex",
                      negative.effects)

    def test_sentence_final_particles_force_is_declared(self):
        # The same final particle under an interrogative
        # force is a question, not a negation: the force is
        # part of the declaration, and the proposition does
        # not attest.
        surface = _surface(_sfp_artefact("interrogative"),
                           "lang-zh")
        cand = tc.Candidate("gongsi", "gongying", "luosi")
        v = tc.template_verdict(
            surface, cand, "gongsi gongying luosi meiyou",
            "gongsi gongying luosi meiyou.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("environment:interrogative:final-neg",
                      v.effects)

    def test_verb_initial_anchor_first(self):
        surface = _surface(_vso_artefact(), "lang-ga")
        cand = tc.Candidate("comhlacht", "solathair", "scriu")
        affirmative = tc.template_verdict(
            surface, cand, "solathair comhlacht scriuna",
            "solathair comhlacht scriuna.")
        self.assertEqual(affirmative.status, tc.ATTESTED)
        negative = tc.template_verdict(
            surface, cand, "ni solathair comhlacht scriuna",
            "ni solathair comhlacht scriuna.")
        self.assertEqual(negative.status, tc.REFUSED)
        self.assertIn("negated:predicate_complex",
                      negative.effects)


# ------------------------------------------------------------------
# Zone membership is assertion semantics (the R2 critic's
# condition, pinned where the template core consumes it)
# ------------------------------------------------------------------


class TestZoneMembershipSemantics(unittest.TestCase):
    def test_membership_removes_what_compatibility_keeps(self):
        # Shape 2 (zone membership) removes a reading that
        # does not ASSERT the membership feature: the anchor
        # zone must contain a token *carrying* a finite
        # reading, and carrying is asserting. Shape 1 (bundle
        # incompatibility) tests for conflict instead: an
        # unasserted feature conflicts with nothing, so the
        # same reading is supported and survives. A reader of
        # the design's compatibility definition alone would
        # predict the opposite for the membership shape; the
        # asymmetry is a tested fact here, not a docstring.
        unasserting = Reading("liefern", "VERB", ())
        asserting = Reading(
            "liefern", "VERB", (("VerbForm", "Fin"),))
        membership = ZoneMembershipConstraint(
            id="anchor-membership", zone="anchor",
            categories=("VERB", "AUX"),
            features=(("VerbForm", "Fin"),))
        result = narrow_reading_zones(
            {"anchor": [frozenset({unasserting, asserting})]},
            (membership,))
        self.assertEqual(result.zones["anchor"][0],
                         frozenset({asserting}))
        self.assertTrue(any(
            step.reading == unasserting
            and step.constraint_id == "anchor-membership"
            for step in result.steps))
        mate = Reading("firma", "NOUN", ())
        incompatibility = BundleIncompatibilityConstraint(
            id="support", zone="z", mate_zone="z",
            features=("VerbForm",))
        kept = narrow_reading_zones(
            {"z": [frozenset({unasserting}),
                   frozenset({mate})]},
            (incompatibility,))
        self.assertEqual(kept.zones["z"][0],
                         frozenset({unasserting}))
        # The two predicates, stated directly:
        self.assertFalse(
            unasserting.satisfies({"VerbForm": "Fin"}))
        self.assertTrue(
            unasserting.compatible(mate, ("VerbForm",)))

    def test_membership_at_the_template_level(self):
        # The de fixture's anchor zone declares the same
        # semantics — and the pin must be genuine at this
        # level too: the anchor candidate is syncretic
        # *liefern* in a verb-final instance, carrying an
        # infinitive reading (which asserts VerbForm=Inf)
        # and a reading that asserts nothing at all,
        # beside its finite reading. Membership removes
        # both: the infinitive asserts the wrong value, the
        # bare reading asserts no value. With narrowing
        # disabled the anchor keeps all three readings;
        # under compatibility semantics the bare reading
        # survives (it conflicts with nothing), so the
        # assertion below fails under both mutations. (The
        # earlier form of this test anchored on *liefert*,
        # whose reading set is a singleton by paradigm
        # construction — the assertion held with narrowing
        # disabled entirely.)
        data = _de_artefact()
        for par in data["paradigms"]:
            if par["lemma"] == "liefern":
                par["forms"].append(
                    {"form": "liefern", "features": {}})
        surface = _surface(data, "lang-de")
        instances = tc.instantiate_sentence(
            surface, "Die Firmen Schrauben liefern.")
        final = next(i for i in instances
                     if i.template.id == "de-subordinate-final")
        anchor = final.zone_tokens("finite")[0]
        self.assertEqual(anchor.folded, "liefern")
        self.assertEqual(anchor.readings, frozenset({
            Reading("liefern", "VERB", (
                ("Number", "Pl"), ("Person", "3"),
                ("Tense", "Pres"), ("VerbForm", "Fin")))}))


# ------------------------------------------------------------------
# Identification failure (§3.4) — the named closure rule, pinned
# ------------------------------------------------------------------


class TestIdentificationFailure(unittest.TestCase):
    """§3.4: a boundary marker whose span cannot be
    instantiated is an environment the mechanism cannot
    clear — the candidate whose quote stands in the span is
    refused with ``identification_failure:<id>``. An
    instantiable span is judged normally (here: excluded),
    and a root clause with no marker at stake attests."""

    @classmethod
    def setUpClass(cls):
        cls.surface = _surface(_es_artefact(), "lang-es")

    def verdict(self, quote):
        return tc.template_verdict(
            self.surface,
            tc.Candidate("empresa", "suministrar",
                         "tornillos"),
            quote, quote + ".")

    def test_uninstantiable_span_refuses(self):
        # The *que*-span carries no finite verb: no template
        # instantiates it, so the proposition the quote
        # stands in is not judged — it is refused.
        v = self.verdict(
            "La empresa teme que la empresa tornillos")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("identification_failure:bq", v.effects)

    def test_instantiable_span_is_judged_not_failed(self):
        # The same marker with an instantiable complement:
        # the span is judged and its boundary environment
        # excludes the attestation — a different refusal,
        # by a different rule.
        v = self.verdict(
            "La empresa teme que la empresa suministra "
            "tornillos")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:complementiser", v.effects)
        self.assertNotIn("identification_failure:bq",
                         v.effects)

    def test_root_clause_control_attests(self):
        v = self.verdict("La empresa suministra tornillos")
        self.assertEqual(v.status, tc.ATTESTED)


# ------------------------------------------------------------------
# Denial (§3.4) — a matrix template with a complement slot
# ------------------------------------------------------------------


def _de_denial_artefact() -> dict:
    """The de fixture surface extended with the denial
    typing: denial constructions (two verb-typed, one
    frame-typed), their paradigms, and a complementiser
    boundary carrying no effect of its own — the
    environment of a *dass* instance is applied by the
    matrix-side construction that governs it, not by the
    marker."""
    data = _de_artefact()
    data["boundary_declarations"] = [
        {"id": "dass-comp", "kind": "complementiser",
         "surface": "dass", "match": "token"},
        {"id": "wenn-cond", "kind": "conditional",
         "surface": "wenn", "match": "token",
         "effect": "excluded"},
    ]
    fin3 = {"Person": "3", "Number": "Sing",
            "VerbForm": "Fin", "Tense": "Pres"}
    data["paradigms"] = data["paradigms"] + [
        _par("sein", "AUX", [("ist", fin3)]),
        _par("wahr", "ADJ", [("wahr", {})]),
        _par("zu", "PART", [("zu", {})]),
        _par("planen", "VERB", [("plant", fin3),
                                ("planen",
                                 {"VerbForm": "Inf"})]),
        _par("leugnen", "VERB", [("leugnet", fin3),
                                 ("leugnen",
                                  {"VerbForm": "Inf"})]),
        _par("bestreiten", "VERB",
             [("bestreitet", fin3),
              ("bestreiten", {"VerbForm": "Inf"})]),
    ]
    data["constructions"] = data["constructions"] + [
        {"kind": "denial", "id": "leugnen-denial",
         "lemma": "leugnen", "unit": "sentence"},
        {"kind": "denial", "id": "bestreiten-denial",
         "lemma": "bestreiten", "unit": "sentence"},
        {"kind": "denial", "id": "nicht-wahr-frame",
         "carriers": ["es", "ist", "nicht", "wahr"],
         "unit": "sentence"},
    ]
    return data


class TestDenialTyping(unittest.TestCase):
    """§3.4's denial typing, on the frozen corpus shapes.
    A denied proposition is refused as denied — a verdict
    distinct from exclusion and from unattested — and the
    denial of a negated proposition holds instead of
    composing through."""

    @classmethod
    def setUpClass(cls):
        cls.surface = _surface(_de_denial_artefact(),
                               "lang-de")

    def verdict(self, subject, relation, obj, quote):
        return tc.template_verdict(
            self.surface,
            tc.Candidate(subject, relation, obj),
            quote, quote + ".")

    def test_leugnen_zu_complement_is_denied(self):
        # Acceptance shape (a): *leugnen* with a
        # zu-infinitive complement and no complementiser
        # token. The complement's predicate stands in the
        # matrix instance's remainder, the denial verb is
        # its anchor — the proposition is identified and
        # refused as denied.
        v = self.verdict("Firma", "liefern", "Schrauben",
                         "Die Firma leugnet, Schrauben zu "
                         "liefern")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("denied:leugnen-denial", v.effects)

    def test_denial_of_a_negated_complement_holds(self):
        # Acceptance shape (b): the complement states the
        # candidate's negation (*keine Schrauben*); the
        # denial of that negated proposition does not
        # resolve into an attestation of the affirmative —
        # the verdict holds.
        v = self.verdict("Firma", "liefern", "Schrauben",
                         "Die Firma bestreitet, keine "
                         "Schrauben zu liefern")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn(
            "hold:denial_of_negative:bestreiten-denial",
            v.effects)
        self.assertNotIn("denied:bestreiten-denial",
                         v.effects)

    def test_frame_denial_denies_the_dass_complement(self):
        # The frame stands in the matrix instance; the
        # *dass* span is its complement slot.
        v = self.verdict("Firma", "liefern", "Schrauben",
                         "Es ist nicht wahr, dass die Firma "
                         "Schrauben liefert")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("denied:nicht-wahr-frame", v.effects)

    def test_frame_control_attests(self):
        # Without the denial frame the same complement,
        # under a boundary carrying no effect, attests.
        v = self.verdict("Firma", "liefern", "Schrauben",
                         "Es ist wahr, dass die Firma "
                         "Schrauben liefert")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_zu_complement_of_a_plain_verb_attests(self):
        # The remainder site is the denial's only when the
        # anchor carries the denial: a plain verb's
        # infinitive complement attests normally.
        v = self.verdict("Firma", "liefern", "Schrauben",
                         "Die Firma plant, Schrauben zu "
                         "liefern")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_the_denial_predicate_itself_attests(self):
        # The denial verb as the candidate's own relation:
        # the occurrence is the anchor, not complement
        # material, and no conversion applies.
        v = self.verdict("Firma", "bestreiten", "Schrauben",
                         "Die Firma bestreitet die Schrauben")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_denial_declaration_validation(self):
        # A denial construction declares exactly one
        # carrier and the unit the core consumes.
        data = _de_denial_artefact()
        for entry in data["constructions"]:
            if entry.get("kind") == "denial" \
                    and entry["id"] == "leugnen-denial":
                entry["carriers"] = ["leugnet"]
        defects = f2.validate_format2_surface(data)
        self.assertTrue(any("exactly one carrier" in d
                            for d in defects), defects)
        data = _de_denial_artefact()
        for entry in data["constructions"]:
            if entry.get("kind") == "denial" \
                    and entry["id"] == "leugnen-denial":
                del entry["unit"]
        defects = f2.validate_format2_surface(data)
        self.assertTrue(any("unit" in d for d in defects),
                        defects)


# ------------------------------------------------------------------
# Endpoint naming — the single rule
# ------------------------------------------------------------------


class TestEndpointNaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.de = _surface(_de_artefact(), "lang-de")
        cls.ko = _surface(_ko_artefact(), "lang-ko")

    def test_the_lemma_path(self):
        token = tc.TokenItem(
            "Schrauben", 0, frozenset({
                Reading("schraube", "NOUN",
                        (("Number", "Pl"),)),
                Reading("schrauben", "VERB",
                        (("VerbForm", "Inf"),))}))
        lemmas = tc.endpoint_lemmas(self.de, "Schrauben", None)
        self.assertEqual(lemmas, frozenset({"schraube"}))
        self.assertTrue(tc.token_names_endpoint(
            self.de, token, "Schrauben", lemmas))

    def test_the_citation_form_path(self):
        token = tc.TokenItem("Acme", 0, frozenset())
        lemmas = tc.endpoint_lemmas(self.de, "Acme", None)
        self.assertEqual(lemmas, frozenset())
        self.assertTrue(tc.token_names_endpoint(
            self.de, token, "Acme", lemmas))

    def test_a_declared_affix_remainder_names(self):
        # The endpoint has no lemma path (a bare stem
        # fragment); the token carries it plus a remainder
        # that is a declared chain member of the pack.
        token = tc.TokenItem(
            "gonggeupha", 0, frozenset({
                Reading("gonggeupha", "VERB",
                        (("VerbForm", "Fin"),))}))
        lemmas = tc.endpoint_lemmas(self.ko, "gonggeup", None)
        self.assertEqual(lemmas, frozenset())
        self.assertTrue(tc.token_names_endpoint(
            self.ko, token, "gonggeup", lemmas))

    def test_substring_containment_names_nothing(self):
        # A compound token that merely contains the endpoint
        # string does not name it, on either path.
        compound = tc.TokenItem("Mehlproduktion", 0, frozenset())
        lemmas = tc.endpoint_lemmas(self.de, "Mehl", None)
        self.assertFalse(tc.token_names_endpoint(
            self.de, compound, "Mehl", lemmas))
        padded = tc.TokenItem("AcmeCorp", 0, frozenset())
        self.assertFalse(tc.token_names_endpoint(
            self.de, padded, "Acme", frozenset()))
        prefixed = tc.TokenItem("Xacme", 0, frozenset())
        self.assertFalse(tc.token_names_endpoint(
            self.de, prefixed, "Acme", frozenset()))


# ------------------------------------------------------------------
# Template declaration validation
# ------------------------------------------------------------------


class TestTemplateValidation(unittest.TestCase):
    def defects(self, data):
        return f2.validate_format2_surface(data)

    def test_two_anchor_zones_are_refused(self):
        data = _de_artefact()
        data["templates"][0]["zones"].append(
            {"id": "finite2", "role": "predicate-anchor"})
        self.assertTrue(any("exactly one" in d
                            for d in self.defects(data)))

    def test_an_unknown_zone_role_is_refused(self):
        data = _de_artefact()
        data["templates"][0]["zones"][0]["role"] = "topic"
        self.assertTrue(any("role" in d
                            for d in self.defects(data)))

    def test_a_subject_zone_must_name_a_zone(self):
        data = _de_artefact()
        data["templates"][0]["subject_zone"] = ["nowhere"]
        self.assertTrue(any("subject_zone" in d
                            for d in self.defects(data)))

    def test_an_unknown_concord_rule_is_refused(self):
        data = _de_artefact()
        data["concord"] = "loose"
        self.assertTrue(any("concord" in d
                            for d in self.defects(data)))

    def test_a_negator_without_a_carrier_is_refused(self):
        data = _de_artefact()
        del data["constructions"][0]["lemma"]
        self.assertTrue(any("carrier" in d
                            for d in self.defects(data)))

    def test_scope_prose_is_refused(self):
        data = _de_artefact()
        data["constructions"][0]["scope"] = \
            "the predicate complex of this instance"
        self.assertTrue(any("scope" in d
                            for d in self.defects(data)))

    def test_a_fires_after_must_resolve(self):
        data = _es_artefact()
        data["constructions"][3]["fires_after"] = "nope"
        self.assertTrue(any("fires_after" in d
                            for d in self.defects(data)))


if __name__ == "__main__":
    unittest.main()
