"""Boundary span direction and marker membership, pinned.

A boundary declaration states where its span stands
relative to its marker (the span follows the marker — a
complementiser's clause — or precedes it — the clause an
adnominal ending closes) and whether the marker token
belongs to the nested instance (inside: an adnominal
ending IS its clause's predicate) or to neither instance
(outside: the standing rule). These fixtures pin the four
combinations, the reading gate a suffix-matched ending
carries (``requires``: the ending is identified by the
reading that carries it, not by the string alone), and the
contested subject edge a precedes span opens: an embedded
clause and its matrix clause share one subject position at
the left edge, the string does not decide the attachment,
and both itemisations are judged.
"""
from __future__ import annotations

import copy
import unittest
from dataclasses import replace
from typing import ClassVar

from pipeline import format2_surface as f2
from pipeline import template_core as tc

VOCABULARY = {
    "source": "UD",
    "version": "2.14",
    "features": {
        "Case": ["Nom", "Acc"],
        "VerbForm": ["Fin", "Inf", "Part"],
        "Polarity": ["Neg", "Pos"],
        "Role": ["Topic"],
    },
}

DETECTION_EMPTY = {"scripts": [], "hint_words": [], "profiles": []}


def _surface(data: dict) -> f2.Format2Surface:
    return f2.format2_surface_from_artefact(
        data, pack_id="xx-fixture", pack_version="0.0.0",
        artefact_sha256="0" * 64)


def _par(lemma: str, category: str, forms: list) -> dict:
    return {"lemma": lemma, "category": category,
            "forms": [{"form": form, "features": feats}
                      for form, feats in forms]}


def _template() -> dict:
    return {
        "id": "predicate-final",
        "family": "verb_final_predicate",
        "zones": [
            {"id": "subject", "role": "subject"},
            {"id": "arguments",
             "role": "arguments-and-scope"},
            {"id": "remainder",
             "role": "predicate-remainder"},
            {"id": "predicate", "role": "predicate-anchor"},
        ],
        "subject_zone": ["subject", "arguments"],
        "subject_recovery": "inheritance",
    }


def _ko_shaped(boundaries: list) -> dict:
    return {
        "format": 2,
        "lang": "ko",
        "token_strategy": "unicode_word_runs",
        "feature_vocabulary": copy.deepcopy(VOCABULARY),
        "paradigms": [
            _par("회사", "NOUN", [
                ("회사가", {"Case": "Nom"}),
                ("회사는", {"Role": "Topic"}),
                ("회사를", {"Case": "Acc"}),
                ("회사", {})]),
            _par("한빛전자", "PROPN", [
                ("한빛전자가", {"Case": "Nom"}),
                ("한빛전자는", {"Role": "Topic"}),
                ("한빛전자", {})]),
            _par("부품", "NOUN", [
                ("부품이", {"Case": "Nom"}),
                ("부품은", {"Role": "Topic"}),
                ("부품을", {"Case": "Acc"}),
                ("부품", {})]),
            _par("공급하다", "VERB", [
                ("공급하는", {"VerbForm": "Fin"}),
                ("공급한다", {"VerbForm": "Fin"}),
                ("공급하지만", {"VerbForm": "Fin"}),
                ("공급하지", {"VerbForm": "Inf"}),
                ("공급하다", {"VerbForm": "Inf"})]),
            _par("사용하다", "VERB", [
                ("사용하는", {"VerbForm": "Fin"}),
                ("사용한다", {"VerbForm": "Fin"}),
                ("사용하다", {"VerbForm": "Inf"})]),
            _par("것", "NOUN", [
                ("것", {}),
                ("것은", {"Role": "Topic"}),
                ("것이", {"Case": "Nom"})]),
            _par("아니다", "VERB", [
                ("아니다", {"VerbForm": "Fin"})]),
            _par("회의", "NOUN", [("회의", {})]),
            _par("뒤에", "ADV", [("뒤에", {})]),
            _par("안", "ADV", [("안", {"Polarity": "Neg"})]),
            _par("못", "ADV", [("못", {"Polarity": "Neg"})]),
            _par("말하다", "VERB", [
                ("말했다", {"VerbForm": "Fin"})]),
        ],
        "routing": {"capitalized_tokens": "excluded"},
        "detection": copy.deepcopy(DETECTION_EMPTY),
        "boundary_declarations": boundaries,
        "templates": [_template()],
    }


ADNOMINAL = {
    "id": "adnominal-neun", "kind": "adnominal",
    "surface": "는", "match": "suffix",
    "span": "precedes", "marker_membership": "inside",
    "requires": {"VerbForm": "Fin"},
}


def _tokens(surface, text):
    return [tc.TokenItem(t, i, f2.readings_for_token(surface, t))
            for i, t in enumerate(
                tc._sentence_tokens(surface, text))]


def _head_lemma(surface, text):
    tokens = tc._sentence_tokens(surface, text)
    if not tokens:
        return None
    for reading in f2.readings_for_token(surface, tokens[0]):
        if reading.category in ("NOUN", "PROPN"):
            return reading.lemma
    return None


def _candidate(surface, subject, relation, object_):
    cand = tc.candidate_for_relation(
        surface, subject, relation, object_)
    return replace(
        cand,
        subject_lemma=_head_lemma(surface, subject),
        object_lemma=_head_lemma(surface, object_))


class TestPrecedesInside(unittest.TestCase):
    """The adnominal shape: the span precedes its marker
    and the marker is the span's own last token — its
    clause's predicate."""

    def setUp(self):
        self.surface = _surface(_ko_shaped([ADNOMINAL]))

    def test_marker_anchors_the_inner_instance(self):
        text = "한빛전자가 부품을 공급하는 회사"
        cand = _candidate(self.surface, "한빛전자", "공급하다",
                          "부품")
        verdict = tc.template_verdict(
            self.surface, cand, text, text)
        self.assertEqual(verdict.status, tc.ATTESTED)

    def test_span_structure(self):
        tokens = _tokens(self.surface,
                         "한빛전자가 부품을 공급하는 회사")
        items = tc._carve(self.surface, tokens)
        self.assertEqual(len(items), 2)
        block = items[0]
        self.assertIsInstance(block, tc.BlockItem)
        span = block.span
        self.assertEqual(
            [t.text for t in span.tokens],
            ["한빛전자가", "부품을", "공급하는"])
        self.assertEqual(span.marker.text, "공급하는")
        self.assertEqual(span.start, 0)
        self.assertEqual(span.end, 2)
        # The marker is the span's own last item.
        self.assertIs(span.items[-1], span.marker)
        self.assertIsInstance(items[1], tc.TokenItem)

    def test_requires_gate_blocks_a_noun_ending(self):
        # 회사는 ends in the adnominal syllable 는 but
        # carries no verbal reading: no boundary fires, and
        # the clause is judged at the root.
        text = "회사는 부품을 공급한다"
        tokens = _tokens(self.surface, text)
        items = tc._carve(self.surface, tokens)
        self.assertTrue(all(
            isinstance(it, tc.TokenItem) for it in items))
        cand = _candidate(self.surface, "회사", "공급하다",
                          "부품")
        verdict = tc.template_verdict(
            self.surface, cand, text, text)
        self.assertEqual(verdict.status, tc.ATTESTED)

    def test_contested_subject_edge_both_attachments(self):
        # 회사는 is the matrix clause's subject (the
        # embedded clause's subject is dropped): the
        # variant itemisation, with the subject outside the
        # span, is the one that attests the matrix relation.
        text = "회사는 공급하는 부품을 사용한다"
        cand = _candidate(self.surface, "회사", "사용하다",
                          "부품")
        verdict = tc.template_verdict(
            self.surface, cand, text, text)
        self.assertEqual(verdict.status, tc.ATTESTED)
        # The embedded relation is attested by the other
        # attachment: with the subject inside the span, the
        # span's head (부품, the token the span modifies)
        # binds the object role the span leaves open, and
        # the span holds the whole embedded proposition —
        # which is what the sentence states (the company
        # supplies the parts it uses).
        cand2 = _candidate(self.surface, "회사", "공급하다",
                           "부품")
        verdict2 = tc.template_verdict(
            self.surface, cand2, text, text)
        self.assertEqual(verdict2.status, tc.ATTESTED)
        # But the head binds only the open role: a subject
        # the span does not name is not supplied by the
        # head, and a different subject stays unattested.
        cand3 = _candidate(self.surface, "대양화학",
                           "공급하다", "부품")
        verdict3 = tc.template_verdict(
            self.surface, cand3, text, text)
        self.assertEqual(verdict3.status, tc.UNATTESTED)


class TestPrecedesOutside(unittest.TestCase):
    """A span that precedes its marker with the marker
    outside: the marker stays a direct token of the level."""

    def setUp(self):
        self.surface = _surface(_ko_shaped([{
            "id": "after-dwie", "kind": "adverbial",
            "surface": "뒤에", "match": "token",
            "span": "precedes",
        }]))

    def test_marker_stays_in_the_level(self):
        # The span's interior is a clause of its own: a
        # span stands as a block only if it instantiates
        # as its kind requires (§3.3), and the placement
        # this class pins is the admitted span's — the
        # marker outside the span, standing in the level
        # as its own token after the block it closes.
        tokens = _tokens(
            self.surface,
            "회사가 부품을 공급한다 뒤에 회사가 부품을 공급한다")
        items = tc._carve(self.surface, tokens)
        self.assertIsInstance(items[0], tc.BlockItem)
        self.assertEqual(
            [t.text for t in items[0].span.tokens],
            ["회사가", "부품을", "공급한다"])
        self.assertIsInstance(items[1], tc.TokenItem)
        self.assertEqual(items[1].text, "뒤에")


class TestFollowsInside(unittest.TestCase):
    """A span that follows its marker with the marker
    inside: the marker is the span's own first token."""

    def setUp(self):
        self.surface = _surface(_ko_shaped([{
            "id": "initial-that", "kind": "complementiser",
            "surface": "that", "match": "token",
            "marker_membership": "inside",
        }]))

    def test_marker_is_the_spans_first_item(self):
        tokens = _tokens(self.surface,
                         "that 회사가 부품을 공급한다")
        items = tc._carve(self.surface, tokens)
        self.assertEqual(len(items), 1)
        span = items[0].span
        self.assertEqual(span.tokens[0].text, "that")
        self.assertIs(span.items[0], span.marker)
        # The instance inside the span is built over the
        # marker like any token and attests its relation.
        cand = _candidate(self.surface, "회사", "공급하다",
                          "부품")
        verdict = tc.template_verdict(
            self.surface, cand, "that 회사가 부품을 공급한다",
            "that 회사가 부품을 공급한다")
        self.assertEqual(verdict.status, tc.ATTESTED)


class TestSuffixClosesCoordination(unittest.TestCase):
    """A connective ending is a coordination marker that
    matches by suffix and closes its own segment: the
    concessive clause's material, ending in the
    marker-carrying predicate, is one segment of the root
    instance, and the matrix clause after it is the next."""

    def setUp(self):
        data = _ko_shaped([])
        template = _template()
        template["zones"].append(
            {"id": "extraposed", "role": "extraposed"})
        template["coordination"] = {"markers": [
            {"form": "지만", "match": "suffix",
             "position": "closes"}]}
        data["templates"] = [template]
        self.surface = _surface(data)
        self.text = "한빛전자는 부품을 공급하지만 회사는 부품을 사용한다"

    def test_segments_split_at_the_closing_ending(self):
        instances = tc.instantiate_sentence(self.surface,
                                            self.text)
        self.assertEqual(len(instances), 1)
        inst = instances[0]
        flat = [(tok, zid) for zid, items in inst.zones
                for tok in items
                if isinstance(tok, tc.TokenItem)]
        segments = tc._segments(inst.template, flat)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0][-1][0].text, "공급하지만")
        self.assertEqual(segments[1][-1][0].text, "사용한다")

    def test_both_segments_attest(self):
        for subject, relation in (("한빛전자", "공급하다"),
                                  ("회사", "사용하다")):
            cand = _candidate(self.surface, subject, relation,
                              "부품")
            verdict = tc.template_verdict(
                self.surface, cand, self.text, self.text)
            self.assertEqual(verdict.status, tc.ATTESTED,
                             (subject, relation, verdict))


class TestNegatorIdentity(unittest.TestCase):
    """Two sentence negators of one kind are different
    propositions: a request carrying one is attested only
    by a clause stating that one, and is refused by a
    clause stating the other — the clause that states the
    one negation refuses the pair that requests the
    other."""

    def setUp(self):
        data = _ko_shaped([])
        data["constructions"] = [
            {"id": "neg-an", "kind": "negator",
             "construction": "sentence", "lemma": "안",
             "zones": ["arguments", "remainder"],
             "scope": "predicate_complex"},
            {"id": "neg-mot", "kind": "negator",
             "construction": "sentence", "lemma": "못",
             "zones": ["arguments", "remainder"],
             "scope": "predicate_complex"},
        ]
        self.surface = _surface(data)
        self.text = "회사는 부품을 안 공급한다"

    def _verdict(self, relation):
        cand = _candidate(self.surface, "회사", relation,
                          "부품")
        return tc.template_verdict(
            self.surface, cand, self.text, self.text)

    def test_same_negator_attests(self):
        self.assertEqual(self._verdict("안 공급한다").status,
                         tc.ATTESTED)

    def test_other_negator_is_refused(self):
        verdict = self._verdict("못 공급한다")
        self.assertEqual(verdict.status, tc.REFUSED)
        self.assertIn("negation:other_negator",
                      verdict.effects)

    def test_affirmative_request_is_refused(self):
        self.assertEqual(self._verdict("공급한다").status,
                         tc.REFUSED)


class TestVerbFinalComplementDenial(unittest.TestCase):
    """A verb-final denial predicate closes its level: its
    complement is the nominalised clause standing before
    it as its subject, not a span after it."""

    def setUp(self):
        data = _ko_shaped([ADNOMINAL])
        data["constructions"] = [
            {"kind": "denial", "id": "anida-denial",
             "lemma": "아니다", "unit": "sentence"}]
        self.surface = _surface(data)

    def test_final_denial_claims_the_preceding_span(self):
        text = "회사가 부품을 공급하는 것은 아니다"
        cand = _candidate(self.surface, "회사", "공급하다",
                          "부품")
        verdict = tc.template_verdict(
            self.surface, cand, text, text)
        self.assertEqual(verdict.status, tc.REFUSED)
        self.assertIn("denied:anida-denial", verdict.effects)

    def test_non_final_carrier_claims_nothing_backwards(self):
        text = "아니다 회사가 부품을 공급하는 것은"
        cand = _candidate(self.surface, "회사", "공급하다",
                          "부품")
        verdict = tc.template_verdict(
            self.surface, cand, text, text)
        self.assertEqual(verdict.status, tc.ATTESTED)


class TestCompatJamoComposition(unittest.TestCase):
    """The compatibility-jamo patch is format-2 surface
    data: a token written in compatibility jamo composes
    positionally into the syllables its readings name —
    the same source character takes its initial form at a
    syllable's head and its final form at its tail, which
    no closed expansion can state."""

    JAMO: ClassVar[list] = [
        {"source": "ㄱ", "choseong": "ᄀ", "jungseong": None,
         "jongseong": "ᆨ"},
        {"source": "ㄴ", "choseong": "ᄂ", "jungseong": None,
         "jongseong": "ᆫ"},
        {"source": "ㄷ", "choseong": "ᄃ", "jungseong": None,
         "jongseong": "ᆮ"},
        {"source": "ㅂ", "choseong": "ᄇ", "jungseong": None,
         "jongseong": "ᆸ"},
        {"source": "ㅇ", "choseong": "ᄋ", "jungseong": None,
         "jongseong": "ᆼ"},
        {"source": "ㅎ", "choseong": "ᄒ", "jungseong": None,
         "jongseong": "ᇂ"},
        {"source": "ㅏ", "choseong": None, "jungseong": "ᅡ",
         "jongseong": None},
        {"source": "ㅗ", "choseong": None, "jungseong": "ᅩ",
         "jongseong": None},
        {"source": "ㅡ", "choseong": None, "jungseong": "ᅳ",
         "jongseong": None},
    ]

    def setUp(self):
        data = _ko_shaped([])
        data["compat_jamo_map"] = self.JAMO
        self.surface = _surface(data)

    def test_jamo_token_composes_to_its_reading(self):
        readings = f2.readings_for_token(
            self.surface, "ㄱㅗㅇㄱㅡㅂㅎㅏㄴㄷㅏ")
        self.assertTrue(any(
            r.lemma == "공급하다" for r in readings))

    def test_token_stream_carries_the_composed_syllable(self):
        tokens = tc._sentence_tokens(
            self.surface, "회사는 부품을 ㄱㅗㅇㄱㅡㅂㅎㅏㄴㄷㅏ")
        self.assertIn("공급한다", tokens)
        cand = _candidate(self.surface, "회사", "공급하다",
                          "부품")
        text = "회사는 부품을 ㄱㅗㅇㄱㅡㅂㅎㅏㄴㄷㅏ"
        verdict = tc.template_verdict(
            self.surface, cand, text, text)
        self.assertEqual(verdict.status, tc.ATTESTED)


class TestBoundaryDeclarationValidation(unittest.TestCase):

    def test_span_and_membership_vocabularies(self):
        data = _ko_shaped([{
            "id": "bad", "kind": "adnominal", "surface": "는",
            "match": "suffix", "span": "sideways",
            "marker_membership": "halfway"}])
        defects = f2.validate_format2_surface(data)
        self.assertTrue(any("span" in d for d in defects))
        self.assertTrue(any(
            "marker_membership" in d for d in defects))

    def test_conditional_refuses_direction(self):
        data = _ko_shaped([{
            "id": "cond", "kind": "conditional",
            "surface": "면", "match": "suffix",
            "span": "precedes", "marker_membership": "inside",
            "requires": {"VerbForm": "Fin"}}])
        defects = f2.validate_format2_surface(data)
        self.assertTrue(any(
            "conditional" in d for d in defects))

    def test_requires_draws_on_the_vocabulary(self):
        data = _ko_shaped([{
            "id": "gate", "kind": "adnominal",
            "surface": "는", "match": "suffix",
            "span": "precedes", "marker_membership": "inside",
            "requires": {"VerbForm": "Subjunctive"}}])
        defects = f2.validate_format2_surface(data)
        self.assertTrue(any(
            "requires" in d for d in defects))


if __name__ == "__main__":
    unittest.main()
