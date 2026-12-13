"""The lang-ko format-2 migration gate.

What this file pins:

- the pack machinery: the format-2 artefact loads through
  profile_config, pinned beside the format-1 artefact at
  pack_version 0.4.0 (the de/es precedent: a version bump
  when the format-2 artefact lands, the payload version
  following), and the pack's routing declaration
  (capitalized_tokens: excluded — inert for a caseless
  script, declared as format 2 requires);
- the routing check: with de, es and ko all format-2 and
  the en view presented, a Korean quote routes to ko and
  an evidence-free quote abstains (the D4 rule);
- the conformance corpus (124 cases, the PR #114
  acceptance matrix among them) under the new mechanism:
  an old-vs-new diff in which every verdict change is
  explained in the gate record. The baseline is 124/124;
  the mismatches that remain are exactly the
  dispositioned set below — every one a legacy veto the
  new mechanism abstains on (hold), none a wrong verdict,
  except the one headship re-disposition named at the
  set's end (a legacy keep the premise refuses);
- the probes: the negator-identity composition (안 is not
  못), the adnominal head binding, the bound nominal
  inside the prospective periphrastic, the locative
  rescue for the noun 안, the citation-shaped auxiliary
  forms, and the 만들다 stem-class pin (만든다 is not
  derived).
"""
import json
import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "packs" / "lang-ko"
CASES_PATH = PACK_DIR / "conformance_cases.jsonl"

# The cases whose gold expectation the new mechanism does
# not meet, each dispositioned in the gate record with its
# cause. Every one but the last is a legacy veto the new
# mechanism abstains on: the legacy composed polarity at
# sentence level and vetoed aggressively; the mechanism
# judges inside instances and abstains where no instance
# states the proposition either way. The last entry is
# the headship re-disposition, in the other direction.
DISPOSITIONED = {
    # A competing proposition stated by another verb or
    # with another object: the clause that states it does
    # not address the candidate's pair, and the mechanism
    # abstains where the legacy vetoed the pair outright.
    "ko-lex_other_verb",
    "ko-lex_other_object",
    "ko-mixed_partial_attestation",
    # A report whose quote is the verb alone: the span
    # names neither endpoint, so no instance can attest,
    # and the denial has no clause complement to deny.
    "ko-denied_report_positive",
    "ko-denied_report_negative",
    "ko-denied_report_no_opposite_invention",
    "ko-denied_report_closed_quote",
    # The split 하다 form (공급을 한다): the fused form
    # alone is attested; the split form abstains.
    "ko2-split_pos",
    "ko2-split_neg_an",
    "ko2-split_neg_haji",
    # The 만들다 class chain declares no ㄴ다 member: the
    # ㄹ-drop form 만든다 is not derived, and the pin is
    # the absence of an attestation, not a veto.
    "ko2-native_make_l_drop",
    # 밖에's exclusivity (only) has no typing in format
    # 2: the pair with another object abstains. A design
    # question, recorded in the gate record.
    "ko2-scope_bakke_other",
    # 공급하지 as an unseparated stem form is undeclared:
    # the unrecognised NPI frame abstains.
    "ko2-scope_npi_unrecognised",
    # Fused spacing (공급한다를 붙인 형태): no reading
    # for the fused token — fail-closed by absence.
    "ko2-spacing_fused_long",
    "ko2-spacing_fused_short",
    # 부인 with a nominalised complement (공급 사실을
    # 부인한다): the complement is a noun phrase, not a
    # clause instance, so the denial has no complement
    # instance to deny.
    "ko2-denial_verb_buin",
    # A reason-clause fragment (않기 때문에): a
    # non-finite fragment does not instantiate.
    "ko2-emb_reason_clause",
    # A subjectless adnominal whose head the candidate
    # does not name: the head binds the span's subject
    # role, and the bound head is not the candidate's
    # subject, so the pair abstains.
    "ko2-topic_adnominal_reverse",
    # 공급(供給)한다: the hanja-glossed form is the
    # split shape with a parenthetical gloss — abstains
    # with the split forms.
    "ko2-mix_hanja_gloss",
    # The one entry in the other direction — a legacy
    # keep the endpoint-headship premise refuses (keep
    # -> hold): the copula construction names a genitive
    # dependent inside an ascription constituent
    # (대양화학의) as the object endpoint, and a
    # dependent heads no endpoint. Re-dispositioned
    # with the headship landing (the premise is senior,
    # the M6 genus).
    "ko2-copula_neg_faithful",
}


def _load_cases() -> list[dict]:
    return [json.loads(line) for line in
            CASES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _head_lemma(surface, text: str) -> str | None:
    """The lemma of an endpoint text's head: the first
    token of the text carrying a nominal reading under
    the surface."""
    for tok in tc._sentence_tokens(surface, text):
        for r in f2.readings_for_token(surface, tok):
            if r.category in ("NOUN", "PROPN"):
                return r.lemma
    return None


def _routing_view(lang: str) -> f2.Format2Surface:
    """A competing routing candidate for one unmigrated
    pack: its shipped detection data verbatim, its audit
    sheet's routing declaration, no paradigms — the router
    consults detection and routing only."""
    f1 = json.loads(
        (ROOT / "packs" / f"lang-{lang}" /
         "language_surface.json").read_text(encoding="utf-8"))
    return f2.format2_surface_from_artefact(
        {"format": 2, "lang": lang,
         "token_strategy": f1["token_strategy"],
         "feature_vocabulary": {
             "source": "UD", "version": "2.14",
             "features": {"Number": ["Sing", "Pl"]}},
         "paradigms": [],
         "routing": {"capitalized_tokens": "excluded"},
         "detection": f1["detection"]},
        pack_id=f"lang-{lang}", pack_version="0.0.0",
        artefact_sha256="0" * 64)


class _KoSurface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = pc.pack_language_surface_format2(
            PACK_DIR)

    def candidate(self, subject, relation, object_):
        cand = tc.candidate_for_relation(
            self.surface, subject, relation, object_)
        return replace(
            cand,
            subject_lemma=_head_lemma(self.surface, subject),
            object_lemma=_head_lemma(self.surface, object_))

    def verdict(self, subject, relation, object_, text):
        cand = self.candidate(subject, relation, object_)
        return tc.template_verdict(
            self.surface, cand, text, text)


class TestPackLoading(_KoSurface):
    def test_surface_loads_through_the_pack_machinery(self):
        self.assertIsNotNone(self.surface)
        self.assertEqual(self.surface.lang, "ko")
        self.assertEqual(self.surface.pack_id, "lang-ko")
        self.assertEqual(self.surface.pack_version, "0.4.0")
        self.assertEqual(
            self.surface.routing.capitalized_tokens,
            "excluded")

    def test_format1_surface_still_resolves(self):
        surfaces = pc.resolved_language_surfaces(ROOT)
        self.assertEqual(surfaces["ko"].lang, "ko")


class TestRouting(_KoSurface):
    def _candidates(self):
        cands = dict(
            pc.resolved_language_surfaces_format2(ROOT))
        cands["en"] = _routing_view("en")
        return cands

    def test_the_whole_candidate_set_is_presented(self):
        self.assertEqual(set(self._candidates()),
                         {"de", "es", "ko", "en"})

    def test_korean_quote_routes_to_ko(self):
        quote = ("푸른소재는 양극재를 공급하고 전해액을 "
                 "판매한다.")
        outcome = f2.route_pair_format2(
            quote, "en", self._candidates())
        self.assertEqual(outcome.status, "routed")
        self.assertEqual(outcome.surface.lang, "ko")

    def test_evidence_free_quote_abstains(self):
        outcome = f2.route_pair_format2(
            "blorp glib snarp wem", "en", self._candidates())
        self.assertEqual(outcome.status, "abstained")
        self.assertIsNone(outcome.surface)


_MAP = {tc.ATTESTED: "keep", tc.REFUSED: "veto",
        tc.UNATTESTED: "hold"}


class TestCorpusUnderTheNewMechanism(_KoSurface):
    def _new_verdict(self, case) -> str:
        try:
            cand = self.candidate(
                case["subject"], case["relation"],
                case["object"])
        except ValueError:
            return "veto"
        quote = case.get("quote")
        if quote is not None and quote != case["excerpt"]:
            v = tc.template_verdict(
                self.surface, cand, quote, case["excerpt"])
            return _MAP[v.status]
        statuses = [tc.template_verdict(
            self.surface, cand, s, s).status
            for s in tc._sentences(case["excerpt"])]
        if tc.ATTESTED in statuses and tc.REFUSED in statuses:
            return "veto"
        if tc.REFUSED in statuses:
            return "veto"
        if tc.ATTESTED in statuses:
            return "keep"
        return "hold"

    def test_corpus_shape(self):
        self.assertEqual(len(_load_cases()), 124)

    def test_new_mechanism_mismatches_are_exactly_the_dispositioned(
            self):
        mismatches = {
            case["id"] for case in _load_cases()
            if self._new_verdict(case) != case["expected"]}
        self.assertEqual(mismatches, DISPOSITIONED)


class TestProbes(_KoSurface):
    def test_negator_identity_composes(self):
        # A plain-negation request is attested by the
        # plain negator and refused by the inability
        # negator — and the other way round: the two are
        # different propositions of one kind.
        v = self.verdict("푸른소재", "안 공급한다", "양극재",
                         "푸른소재는 양극재를 안 공급한다.")
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict("푸른소재", "안 공급한다", "양극재",
                         "푸른소재는 양극재를 못 공급한다.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negation:other_negator", v.effects)
        v = self.verdict("푸른소재", "못 공급한다", "양극재",
                         "푸른소재는 양극재를 안 공급한다.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negation:other_negator", v.effects)

    def test_the_frame_negation_satisfies_beside_a_stray_short_form(
            self):
        # 공장 안 설비를 공급하지 않는다: a short-form
        # carrier (안, the noun's homograph) stands beside
        # the frame negation, and the faithful negative
        # request is attested by the frame negator the
        # clause states — the composition collects every
        # fired negator, not only the first.
        v = self.verdict(
            "푸른소재", "공급하지 않는다", "설비",
            "푸른소재는 공장 안 설비를 공급하지 않는다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_locative_rescue_for_the_noun_an(self):
        # 안에서: the locative-marked noun carries no
        # negative reading, so no negator fires and the
        # affirmative pair attests.
        v = self.verdict(
            "푸른소재", "공급한다", "양극재",
            "푸른소재는 공장 안에서 양극재를 공급한다.")
        self.assertEqual(v.status, tc.ATTESTED)
        # 안 작업장에서: the bare noun before a
        # locative-marked token is the noun, by the
        # declared rescue — the affirmative pair attests.
        v = self.verdict(
            "푸른소재", "공급한다", "양극재",
            "푸른소재는 공장 안 작업장에서 양극재를 "
            "공급한다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_adnominal_head_binds_the_open_object(self):
        # The relativised head is the embedded clause's
        # object: the negated adnominal refuses the pair
        # that names the head as its object.
        v = self.verdict(
            "푸른소재", "공급한다", "부품",
            "대양화학은 푸른소재가 공급하지 않는 부품을 "
            "직접 만든다.")
        self.assertEqual(v.status, tc.REFUSED)

    def test_adnominal_head_binds_the_open_subject(self):
        # The subjectless adnominal's head is its subject:
        # the pair naming the head as subject attests, and
        # a pair naming another subject abstains.
        text = ("양극재를 공급하는 회사는 부품을 만든다.")
        v = self.verdict("회사", "공급하다", "양극재", text)
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertIn("subject:head_bound", v.effects)
        v = self.verdict("푸른소재", "공급하다", "양극재",
                         text)
        self.assertEqual(v.status, tc.UNATTESTED)

    def test_the_bound_nominal_inside_the_periphrastic(self):
        # 공급할 수 없다: 수 is a bound nominal — the
        # surface gives it no case form — and stands
        # inside the predicate complex: the faithful
        # negative attests, the affirmative is refused.
        text = "푸른소재는 양극재를 공급할 수 없다."
        v = self.verdict("푸른소재", "공급할 수 없다",
                         "양극재", text)
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict("푸른소재", "공급하다", "양극재",
                         text)
        self.assertEqual(v.status, tc.REFUSED)

    def test_the_prospective_periphrastic_judges_flat(self):
        # 공급할 것이다: the prospective form and the
        # formal noun 것 are the matrix predicate's own
        # material; the pair attests.
        v = self.verdict(
            "푸른소재", "공급하다", "양극재",
            "푸른소재는 양극재를 공급할 것이다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_the_auxiliary_citation_shape_closes_a_clause(self):
        # …지 않다: the auxiliary's citation shape is its
        # plain finite form, and the negated pair attests.
        v = self.verdict(
            "푸른소재", "공급하지 않다", "양극재",
            "푸른소재는 양극재를 공급하지 않다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_the_mandeulda_pin(self):
        # 만든다 is not derived from 만들다: the class
        # chain declares no ㄴ다 member for the ㄹ stem,
        # so the form carries no reading of the lemma and
        # the pair is unattested — while the regular past
        # form attests.
        v = self.verdict(
            "푸른소재", "만들다", "양극재",
            "푸른소재는 양극재를 만든다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        v = self.verdict(
            "푸른소재", "만들다", "양극재",
            "푸른소재는 양극재를 만들었다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_question_mark_is_token_material_and_holds(self):
        # The sentence-final ? is declared token material
        # and stands in the postfield; the pack's
        # interrogative construction holds the pair — a
        # question does not state the proposition.
        v = self.verdict(
            "푸른소재", "공급한다", "양극재",
            "푸른소재는 양극재를 공급한다?")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertTrue(any(
            e.startswith("environment:interrogative")
            for e in v.effects), v.effects)


if __name__ == "__main__":
    unittest.main()
