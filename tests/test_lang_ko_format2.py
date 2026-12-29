"""The lang-ko format-2 migration gate.

What this file pins:

- the pack machinery: the format-2 artefact loads through
  profile_config, pinned beside the format-1 artefact at
  pack_version 0.5.0 (0.4.0 was the de/es-precedent bump
  when the format-2 artefact landed; 0.5.0 declares the
  closed-class paradigms and the bound nominals in the
  format-2 surface, the payload version following;
  0.5.1 adds the equative declaration to 같다's chain;
  0.5.2 declares the prohibition form 아니 in the 안
  paradigm; 0.5.3 declares the four prospective
  adnominal boundaries), and the pack's routing declaration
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
  derived);
- the purpose kind (H-2): the 위한 class is carved by
  its own boundary kind — a modifier clause whose head
  saturates no role of it — so kor-a3 closes, the
  saturation probe that separates the kind from the
  adnominal widening holds, and a purpose opening whose
  interior does not instantiate leaves nothing behind
  (no extent, no identification failure);
- the declared bound nominals: the ``bound_nominals``
  artefact field validates fail-closed, and under a
  surface declaring 수 the naming stations refuse it —
  it names no endpoint and saturates no role — while
  the shipped pack, declaring none, judges the same
  pairs exactly as before;
- the bound head's home segment: an adnominal instance
  whose object role the head saturates from the parent
  level is judged with the anchor's segment as its home,
  so a coordination marker splitting the span yields the
  verdict the judge owes instead of a ValueError — under
  a 거나-declaring test surface and under the shipped
  pack alike;
- the negator as its own operand, the chain-final
  auxiliary as anchor, and the enumeration member as
  complement: a candidate whose relation is the negator
  itself is not satisfied by that negator's firing; an
  occurrence token closing a predicate complex whose
  lexical head stands before it does not head the
  stated predicate; and under an identity predication —
  이다, and 같다 by the equative declaration (a
  ``copula`` slot) on its chain — an endpoint standing
  in one member of an enumeration names no complement,
  while a role verb's object may be a member;
- the determiner-led fallback's head: a head candidate
  the genitive makes a dependent of what follows is
  the following head's material, not a head — read off
  the candidate's nominal readings where the paradigm
  reads it, and off the declared affix chains where
  it does not — and a run whose candidates are all
  genitive dependents is headed by its last candidate.
"""
import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc
from pipeline.reading_model import Reading

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "packs" / "lang" / "lang-ko"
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
    # A denial whose clause subject is the
    # self-referential 자사, coreferent with the matrix
    # subject the candidate names: no coreference is
    # modelled, so the denial does not identify the
    # candidate's proposition. The veto reached the
    # identification only while the quotative span's
    # tail run stood unbounded and placed the matrix
    # subject inside the span; with the run bounded to
    # the clause the marker closes, the case abstains.
    "ko2-denial_verb_banbak",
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
        (ROOT / "packs" / "lang" / f"lang-{lang}" /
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
        self.assertEqual(self.surface.pack_version, "0.5.3")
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
                         {"de", "es", "ko", "en", "zh"})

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


class TestPurposeKind(_KoSurface):
    A3_TEXT = (
        "이 경우 행정자치부장관 또는 대통령령으로 정하는 "
        "전문기관은 피해 확산방지, 피해 복구 등을 위한 "
        "기술을 지원할 수 있다.")

    def test_kor_a3_closes(self):
        # 복구 is a bare conjunct inside the purpose
        # modifier "복구 등을 위한" of 기술: the span is
        # carved by the purpose kind, its interior is its
        # own instance's material, and no instance fills
        # the matrix subject role from it. The last fenced
        # control in the ko programme closes.
        v = self.verdict("복구", "지원한다", "기술",
                         self.A3_TEXT)
        self.assertEqual(v.status, tc.UNATTESTED)

    def test_the_head_saturates_no_role_of_the_purpose_clause(
            self):
        # The discriminating probe: posed as the purpose
        # clause's own proposition, (기술, 위한다, 복구)
        # holds — 기술 is not the purpose-holder (the
        # 전문기관 is), and the kind saturates nothing.
        # Under the adnominal widening this attests, and
        # it attests again if the purpose declarations
        # ever slip behind the adnominal group (위한's
        # last syllable is the adnominal suffix 한), so
        # this one probe pins the kind and the
        # declaration order together.
        v = self.verdict("기술", "위한다", "복구",
                         self.A3_TEXT)
        self.assertEqual(v.status, tc.UNATTESTED)

    def test_the_wihae_residue_holds(self):
        # Row 64 of the ko-comp route assignment: 보호를
        # stands inside the 위해 phrase as 위하다's
        # object; 지원한다's object is the 등을
        # coordination. The pair abstains.
        v = self.verdict(
            "소진예방센터는", "지원한다", "보호를",
            "소진예방센터는 종사자의 정신건강 관리와 권익 "
            "보호를 위해 심리검사·상담, 법률·노무 자문, "
            "피해사례 접수·대응, 회복 프로그램 등을 "
            "지원한다.")
        self.assertEqual(v.status, tc.UNATTESTED)

    def test_the_wihan_modifier_holds(self):
        # Route H, row 150: 구축을 stands inside "구축을
        # 위한 정보화전략계획", a 위한 modifier posed on a
        # matrix object — kor-a3's question in the object
        # slot.
        v = self.verdict(
            "내용은", "등이다", "구축을",
            "주요 증액 내용은 범죄피해자 구조금·치료비·"
            "생계비 지원 확대 37억 2000만 원, 스마일센터 "
            "주말·야간 심리상담 확대 5억 6000만 원, 피해자 "
            "국선전담변호사 및 상근 진술조력인 증원 등 "
            "15억 5000만 원, 형사절차 정보제공 시스템 "
            "구축을 위한 정보화전략계획 수립 3억 원 등이다.")
        self.assertEqual(v.status, tc.UNATTESTED)

    def test_the_nominalised_wihayeo_opening_leaves_nothing(
            self):
        # Control 33: 시행계획을 is the object of the -기
        # nominalisation 수립·추진하기 inside the 위하여
        # phrase. With the 위하여 declaration missing
        # this pair attested on the authoring alone; with
        # the opening typed by an embedding kind it was
        # refused by identification failure. Under the
        # purpose kind the opening dissolves recording
        # nothing, and the pair abstains cleanly.
        v = self.verdict(
            "장은", "요구할", "시행계획을",
            "③ 중앙행정기관의 장은 시행계획을 효율적으로 "
            "수립·추진하기 위하여 소관 분야의 "
            "개인정보처리자에게 제1항에 따른 자료제출 등을 "
            "요구할 수 있다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertFalse(any(
            e.startswith("identification_failure")
            for e in v.effects), v.effects)

    def test_the_bare_nominal_wihayeo_opening_leaves_nothing(
            self):
        # Control 119: 활성화를 is the bare nominal
        # standing before 위하여 ("활성화를 위하여") —
        # the admission-failure genus's other shape. The
        # opening does not instantiate; it leaves no
        # extent behind, and the pair naming the nominal
        # as the matrix object abstains on its own
        # demerits, not on an identification failure.
        v = self.verdict(
            "행정자치부장관은", "마련하여야", "활성화를",
            "⑤ 행정자치부장관은 영향평가의 활성화를 위하여 "
            "관계 전문가의 육성, 영향평가 기준의 개발·보급 "
            "등 필요한 조치를 마련하여야 한다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertFalse(any(
            e.startswith("identification_failure")
            for e in v.effects), v.effects)


def _geona_surface() -> f2.Format2Surface:
    """The shipped ko surface with 거나 declared as a
    coordination marker, in the shipped markers' own shape
    ({form, match: suffix, position: closes}). 거나's
    admission is the pack's own decision; this surface
    exists so the judge's behaviour under the declaration
    is pinned whether or not the pack admits it."""
    artefact = json.loads(
        (PACK_DIR / "language_surface_format2.json")
        .read_text(encoding="utf-8"))
    for template in artefact["templates"]:
        if template["id"] == "ko-main":
            template["coordination"]["markers"].append(
                {"form": "거나", "match": "suffix",
                 "position": "closes"})
    blob = json.dumps(
        artefact, ensure_ascii=False,
        sort_keys=True).encode("utf-8")
    return f2.format2_surface_from_artefact(
        artefact, pack_id="lang-ko",
        pack_version="test-geona",
        artefact_sha256=hashlib.sha256(blob).hexdigest())


def _bound_surface() -> f2.Format2Surface:
    """The shipped ko surface with 수 declared a bound
    nominal (``bound_nominals``). The declaration is the
    pack's own data decision; this surface exists so the
    naming rule's behaviour under a declaration is pinned
    whether or not the pack declares it."""
    artefact = json.loads(
        (PACK_DIR / "language_surface_format2.json")
        .read_text(encoding="utf-8"))
    artefact["bound_nominals"] = ["수"]
    blob = json.dumps(
        artefact, ensure_ascii=False,
        sort_keys=True).encode("utf-8")
    return f2.format2_surface_from_artefact(
        artefact, pack_id="lang-ko",
        pack_version="test-bound",
        artefact_sha256=hashlib.sha256(blob).hexdigest())


_PROSPECTIVE_IDS = {
    "adnominal-prospective-hal", "adnominal-prospective-il",
    "adnominal-prospective-doel", "adnominal-prospective-eul"}


def _silent_surface() -> f2.Format2Surface:
    """The shipped ko surface with the ``bound_nominals``
    declaration removed and the prospective adnominal
    boundary declarations stripped: it declares neither,
    so the naming rule is silent on its surface and no
    prospective span carves at the periphrastic's marker
    — the contrast arm for the shipped pack, which
    declares 수, 데, 뿐 and 바 bound and the four
    prospective boundaries."""
    artefact = json.loads(
        (PACK_DIR / "language_surface_format2.json")
        .read_text(encoding="utf-8"))
    artefact.pop("bound_nominals", None)
    artefact["boundary_declarations"] = [
        d for d in artefact["boundary_declarations"]
        if d["id"] not in _PROSPECTIVE_IDS]
    blob = json.dumps(
        artefact, ensure_ascii=False,
        sort_keys=True).encode("utf-8")
    return f2.format2_surface_from_artefact(
        artefact, pack_id="lang-ko",
        pack_version="test-silent",
        artefact_sha256=hashlib.sha256(blob).hexdigest())


# The sentence of negpop-ko idx 1973: two adnominal spans
# (법과대학을 졸업하거나 / 로스쿨을 졸업한) whose head is
# 법률가; under a 거나-declaring surface the marker splits
# the first span, and the head saturates the object role
# of both spans from the parent level.
_SENT_1973 = ("일반적으로 lawyer라고 하면 법과대학을 "
              "졸업하거나 로스쿨을 졸업한 법률가를 "
              "일컫는다.")

# The PIPA 제2조 definition sentence (wave-ko control
# idx 5): the 알아볼 수 있는 adnominal span's head is 것,
# its object saturated by that head, and the shipped
# 더라도 marker splits the span.
_SENT_CTRL5 = (
    "\"개인정보\"란 살아 있는 개인에 관한 정보로서 성명, "
    "주민등록번호 및 영상 등을 통하여 개인을 알아볼 수 "
    "있는 정보(해당 정보만으로는 특정 개인을 알아볼 수 "
    "없더라도 다른 정보와 쉽게 결합하여 알아볼 수 있는 "
    "것을 포함한다)를 말한다.")


class TestBoundHeadHomeSegment(_KoSurface):
    """The home segment of an instance whose object role
    is saturated by the bound head. The head stands in no
    segment of the span's instance, so the home segment is
    the anchor's segment: the saturated endpoint
    contributes no position of its own, and the proposition
    under judgement is the anchor's clause. Before this
    was defined, a coordination marker splitting such an
    instance made the judge raise ValueError from the
    segments.index sites instead of judging."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.geona = _geona_surface()

    def geona_verdict(self, subject, relation, object_,
                      text):
        cand = tc.candidate_for_relation(
            self.geona, subject, relation, object_)
        cand = replace(
            cand,
            subject_lemma=_head_lemma(self.geona, subject),
            object_lemma=_head_lemma(self.geona, object_))
        return tc.template_verdict(
            self.geona, cand, text, text)

    def test_split_span_with_bound_head_object_abstains(self):
        # The inheritance site: the 졸업한 spans name no
        # subject and inherit none, so the pair abstains
        # as subject:unrecovered — the verdict the judge
        # owed, where it previously raised.
        v = self.geona_verdict(
            "lawyer", "일컫다", "법률가", _SENT_1973)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("subject:unrecovered", v.effects)

    def test_subject_named_inside_the_split_span_does_not_attest(
            self):
        # The complex-modal site, re-dispositioned: the
        # pose this test pinned was semantically inverted
        # — 법과대학을 and 로스쿨을 are 졸업하다's accusative
        # objects, and 법률가, the bound head, is its
        # subject — and the attestation stood only because
        # availability read nothing on the accusative-
        # closed naming token. The naming's own form
        # evidence now governs it (the declared affix
        # closing the token carries the accusative), the
        # span instance does not attest, and the pair
        # abstains as subject:unrecovered, like the
        # inheritance site above. The battery's purpose —
        # crash-freedom at the modal site — is untouched.
        for subject in ("법과대학", "로스쿨"):
            v = self.geona_verdict(
                subject, "졸업하다", "법률가", _SENT_1973)
            self.assertEqual(v.status, tc.UNATTESTED,
                             (subject, v.effects))
            self.assertIn("subject:unrecovered", v.effects)

    def test_shipped_pack_split_span_judges(self):
        # Control idx 5 under the shipped pack: the nested
        # span abstains (subject:unrecovered) and the root
        # instance attests 포함한다, so the composed
        # verdict is the attestation — previously a raise.
        v = self.verdict(
            "관한", "포함한다", "것을", _SENT_CTRL5)
        self.assertEqual(v.status, tc.ATTESTED)

    def test_unsplit_bound_head_object_is_unchanged(self):
        # No-marker control: under the shipped pack no
        # marker splits the 졸업한 span, the home segment
        # is the single segment under either definition,
        # and the pair abstains exactly as it always has.
        v = self.verdict(
            "lawyer", "일컫다", "법률가", _SENT_1973)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("subject:unrecovered", v.effects)


class TestDeclaredBoundNominals(_KoSurface):
    """The declared bound nominal at naming. A token
    every reading of which is nominal and whose lemma
    the surface declares bound (``bound_nominals``)
    names no endpoint of an instance and saturates no
    role as a bound head: it stands only inside a
    predicate complex and heads no argument. The
    declaration is the surface's lexical fact; a surface
    declaring none is silent. The shipped pack declares
    수, 데, 뿐 and 바; the fixture surface below narrows
    the declaration to 수 alone so the naming rule's
    behaviour under a declaration is pinned independently
    of the pack's full list."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.bound = _bound_surface()
        cls.silent = _silent_surface()

    def bound_verdict(self, subject, relation, object_,
                      text):
        cand = tc.candidate_for_relation(
            self.bound, subject, relation, object_)
        cand = replace(
            cand,
            subject_lemma=_head_lemma(self.bound, subject),
            object_lemma=_head_lemma(self.bound, object_))
        return tc.template_verdict(
            self.bound, cand, text, text)

    def silent_verdict(self, subject, relation, object_,
                       text):
        cand = tc.candidate_for_relation(
            self.silent, subject, relation, object_)
        cand = replace(
            cand,
            subject_lemma=_head_lemma(self.silent, subject),
            object_lemma=_head_lemma(self.silent, object_))
        return tc.template_verdict(
            self.silent, cand, text, text)

    def test_the_field_parses(self):
        # The shipped pack declares 수, 데, 뿐 and 바;
        # the fixture surface carries its narrowed
        # declaration through the artefact machinery onto
        # the resolved surface.
        self.assertEqual(
            self.surface.bound_nominals,
            ("수", "데", "뿐", "바"))
        self.assertEqual(self.bound.bound_nominals, ("수",))

    def test_the_field_validates_fail_closed(self):
        artefact = json.loads(
            (PACK_DIR / "language_surface_format2.json")
            .read_text(encoding="utf-8"))
        for bad in ("수", ["수", ""], [3]):
            artefact["bound_nominals"] = bad
            defects = f2.validate_format2_surface(artefact)
            self.assertTrue(any(
                "bound_nominals" in d for d in defects),
                (bad, defects))
            with self.assertRaises(ValueError):
                f2.format2_surface_from_artefact(
                    artefact, pack_id="lang-ko",
                    pack_version="test-bound",
                    artefact_sha256="0" * 64)

    def test_the_naming_helper_reads_the_declaration(
            self):
        tok = tc.TokenItem(
            text="수", index=0,
            readings=f2.readings_for_token(
                self.surface, "수"))
        self.assertTrue(tok.readings)
        self.assertFalse(tc._bound_nominal_at_naming(
            self.silent, tok))
        self.assertTrue(tc._bound_nominal_at_naming(
            self.surface, tok))
        self.assertTrue(tc._bound_nominal_at_naming(
            self.bound, tok))

    def test_the_declared_bound_object_names_no_endpoint(
            self):
        # 수 is the bound nominal of the periphrastic
        # 해결할 수 없었다, standing inside the anchor's
        # own complex; posed as 없었다's object it
        # attests under a surface that declares nothing.
        # Under the shipped pack, which declares 수
        # bound, it names no endpoint, and the pair
        # abstains for want of an object. (The census
        # sentence this pin first used — academic 202,
        # 자체가 / 많다 / 수 over "…비교할 수 없을 만큼
        # 많다" — is an adjudicated cross-clause lift:
        # the clause seam downgrades it on any surface,
        # so it cannot isolate the declaration. The
        # replacement keeps the periphrastic and the
        # endpoints, with no clause boundary between the
        # object and the anchor.)
        text = "그는 문제를 해결할 수 없었다."
        v = self.silent_verdict("그", "없었다", "수", text)
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict("그", "없었다", "수", text)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_named", v.effects)
        v = self.bound_verdict("그", "없었다", "수", text)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_named", v.effects)

    def test_the_declared_bound_subject_names_no_endpoint(
            self):
        # The same nominal posed as a subject: under a
        # declaring surface no token names it, no
        # recovery fills the role, and the pair abstains.
        text = "을 얻을 수 있기 때문이다."
        v = self.silent_verdict("수", "때문이다", "있기", text)
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict("수", "때문이다", "있기", text)
        self.assertEqual(v.status, tc.UNATTESTED)
        v = self.bound_verdict("수", "때문이다", "있기",
                               text)
        self.assertEqual(v.status, tc.UNATTESTED)


class TestShippedClosedClassData(_KoSurface):
    """The shipped pack's closed-class declarations.
    The closed classes are finite, listable lexical
    classes of Korean; declaring them gives their tokens
    non-nominal readings, so their strings are not
    nominal citations and name no endpoint. 데, 뿐 and
    바 are authored as bound nominals beside 수: a NOUN
    paradigm for the bare form, and the declaration."""

    CLOSED: ClassVar[dict[str, str]] = {
        "아울러": "ADV", "한편": "ADV", "더욱": "ADV",
        "매우": "ADV", "훨씬": "ADV", "더": "ADV",
        "다소": "ADV", "먼저": "ADV", "충분히": "ADV",
        "급격히": "ADV", "수없이": "ADV",
        "및": "CCONJ",
        "등": "PART", "고": "PART",
        "다음": "DET", "각": "DET", "위": "DET",
        "몇": "DET",
    }

    def test_closed_class_tokens_read_as_declared(self):
        for token, category in self.CLOSED.items():
            readings = f2.readings_for_token(
                self.surface, token)
            self.assertTrue(readings, token)
            self.assertEqual(
                {r.category for r in readings},
                {category}, token)
            self.assertEqual(
                {r.lemma for r in readings},
                {token}, token)

    def test_bound_nominals_read_nominal_and_are_refused(
            self):
        for token in ("수", "데", "뿐", "바"):
            readings = f2.readings_for_token(
                self.surface, token)
            self.assertTrue(readings, token)
            self.assertEqual(
                {r.category for r in readings},
                {"NOUN"}, token)
            item = tc.TokenItem(
                text=token, index=0, readings=readings)
            self.assertTrue(
                tc._bound_nominal_at_naming(
                    self.surface, item), token)

    def test_an_undeclared_nominal_is_not_refused(self):
        # 것 has genuine argument uses and is not in the
        # declared class: it reads nominal and the naming
        # rule leaves it alone.
        readings = f2.readings_for_token(self.surface, "것")
        self.assertTrue(readings)
        item = tc.TokenItem(
            text="것", index=0, readings=readings)
        self.assertFalse(
            tc._bound_nominal_at_naming(self.surface, item))


class TestShippedProhibitionForm(_KoSurface):
    """The shipped pack's prohibition negator form.
    The 안 paradigm declares the form 아니 beside 안:
    아니 is the negator's pre-auxiliary form, the one
    the -어서는 아니 되다 frame carries. The form match
    is token-exact, so the neighbouring tokens (아니라,
    아니요, 아니다) gain no reading from it."""

    def test_the_prohibition_form_reads_as_the_negator(
            self):
        readings = f2.readings_for_token(self.surface, "아니")
        self.assertEqual(len(readings), 1)
        reading = next(iter(readings))
        self.assertEqual(reading.lemma, "안")
        self.assertEqual(reading.category, "ADV")
        self.assertEqual(
            dict(reading.features)["Polarity"], "Neg")

    def test_neighbouring_tokens_gain_no_negator_reading(
            self):
        for token in ("아니라", "아니요", "아니다", "아니한다"):
            readings = f2.readings_for_token(
                self.surface, token)
            self.assertFalse(
                any(r.lemma == "안" and r.category == "ADV"
                    for r in readings), token)

    def test_the_prohibition_frame_refuses_on_its_ground(
            self):
        # The clause states a prohibition (the ratio must
        # not exceed 50); the affirmative triple over it
        # is refused on the negator's own ground, where
        # the undeclared form left it attested.
        v = self.verdict(
            "분담비율은", "된다", "50을",
            "진비용 분담비율은 100분의 50을 초과하여서는 "
            "아니 된다”고 규정하고")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:sentence:neg-an", v.effects)


class TestShippedProspectiveDeclarations(_KoSurface):
    """The shipped pack's prospective adnominal
    boundaries. The format-2 surface declares the four
    prospective forms (할, 일, 될, 을) as adnominal
    boundaries gated {VerbForm: Part}: the span precedes
    the marker and the marker stands inside it, as with
    the finite adnominal declarations, and no effect is
    declared — the span is a plain nested instance. A
    prospective form that heads the following anchor's
    own complex is no boundary, so the periphrastic
    pairs judge flat under the shipped pack."""

    EXPECTED = (
        ("adnominal-prospective-hal", "할"),
        ("adnominal-prospective-il", "일"),
        ("adnominal-prospective-doel", "될"),
        ("adnominal-prospective-eul", "을"),
    )

    def test_the_four_declarations_are_shipped(self):
        decls = [d for d in self.surface.boundary_declarations
                 if d.id in _PROSPECTIVE_IDS]
        self.assertEqual(
            [(d.id, d.surface) for d in decls],
            list(self.EXPECTED))
        for d in decls:
            self.assertEqual(d.kind, "adnominal")
            self.assertEqual(d.match, "suffix")
            self.assertEqual(d.span, "precedes")
            self.assertEqual(d.marker_membership, "inside")
            self.assertEqual(
                d.requires, (("VerbForm", "Part"),))
            self.assertIsNone(d.effect)

    def test_the_modal_complex_judges_flat(self):
        v = self.verdict(
            "푸른소재", "공급하다", "양극재",
            "푸른소재는 양극재를 공급할 수 있다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_the_gosida_complex_judges_flat(self):
        v = self.verdict(
            "푸른소재", "공급하다", "양극재",
            "푸른소재는 양극재를 공급할 것이다.")
        self.assertEqual(v.status, tc.ATTESTED)


class TestNegatorAnchorEnumeration(_KoSurface):
    """The negator as its own operand, the chain-final
    auxiliary as anchor, and the enumeration member as
    an identity predication's complement."""

    def test_the_negator_is_not_its_own_operand(self):
        # The candidate's relation is the negator itself:
        # the clause states its lexical proposition under
        # that negator, and the negator's firing is the
        # operator at work, not a proposition the pair can
        # request. The pair is not attested by the firing
        # (the shipped judge attested both of these).
        v = self.verdict("비자가", "않는다", "플랫폼을",
                         "비자가 플랫폼을 이용하지는 않는다.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negation:other_negator", v.effects)
        v = self.verdict(
            "공정위는", "않았다", "이를",
            "었다고 주장하였으나 공정위는 이를 인정하지 않았다.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negation:other_negator", v.effects)

    def test_the_chain_final_auxiliary_does_not_head(self):
        # 있었다 closes the complex 가지고 있었다; the
        # clause's proposition is the head's (가지다), and
        # the auxiliary's own attestation is downgraded.
        v = self.verdict(
            "정량분석은", "있었다", "한계를",
            "정량분석은 전문가 중심의 논의에 대한 보조적인 "
            "수단이라는 한계를 가지고 있었다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("anchor:not_head", v.effects)

    def test_an_enumeration_member_names_no_complement(
            self):
        # 같다 is an identity predication by the pack's
        # declaration; 플랫폼개발관리반 is one member of
        # the colon enumeration that is the complement,
        # and no member names it.
        v = self.verdict(
            "명칭은", "같음", "플랫폼개발관리반",
            "주: \uf000반을 제외한 7개 겸임부서의 임시조직 내 "
            "명칭은 다음과 같음: 플랫폼개발관리반(\uf000본부), "
            "사회보장관리반(사")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:enumeration_member",
                      v.effects)
        # 이다 likewise: 범죄피해자 heads the first member
        # of the budget enumeration closed by 등이다.
        v = self.verdict(
            "내용은", "등이다", "범죄피해자",
            "주요 증액 내용은 범죄피해자 구조금·치료비·생계비 "
            "지원 확대 37억 2000만 원, 스마일센터 주말·야간 "
            "심리상담 확대 5억 6000만 원, 피해자 국선전담변호사 "
            "및 상근 진술조력인 증원 등 15억 5000만 원, "
            "형사절차 정보제공 시스템 구축을 위한 "
            "정보화전략계획 수립 3억 원 등이다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:enumeration_member",
                      v.effects)

    def test_the_equative_declaration_is_the_packs(self):
        # The identity predications are read off the
        # chains' copula slots: 이다's own declaration and
        # 같다's equative one, nothing else.
        copular = {ch.lemma for ch in
                   self.surface.affix_chains
                   if any(s.id == "copula"
                          for s in ch.slots)}
        self.assertEqual(copular, {"이다", "같다"})
        # The declaration is a slot, not a reading: 같다's
        # forms read exactly as before.
        for form in ("같다", "같았다", "같고", "같으면"):
            readings = f2.readings_for_token(
                self.surface, form)
            self.assertTrue(readings)
            self.assertTrue(all(
                r.lemma == "같다" for r in readings))

    def test_a_role_verb_object_may_be_a_member(self):
        # The premise is identity predications': under a
        # role verb a member of an enumeration can
        # saturate the role, and attests.
        text = "위원회는 보고서, 개선안을 발표했다."
        v = self.verdict("위원회는", "발표했다", "개선안을",
                         text)
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict("위원회는", "발표했다", "보고서",
                         text)
        self.assertEqual(v.status, tc.ATTESTED)


class TestDeterminerLedFallbackHead(_KoSurface):
    """The own-subject guard's determiner-led fallback:
    a run _np_spans does not return (its head carries
    no nominal reading) is headed by its first head
    candidate that is not a genitive dependent. The
    genitive is the one nominal feature that makes
    its bearer a dependent of what follows instead of
    the phrase's head, so a genitive-formed candidate
    standing in a run is the following head's
    material; promoting it manufactures a constituent
    whose head is really another constituent's
    dependent. Where every candidate is a genitive
    dependent, the head is the run's last candidate.
    The fields below are judged by the guard's field
    question directly (_segment_own_subject)."""

    def _own_subject(self, field, subject, relation,
                     object_):
        toks = [tc.TokenItem(
            text, i,
            f2.readings_for_token(self.surface, text))
            for i, text in enumerate(field)]
        anchor = tc.TokenItem(
            "가진다", len(field),
            f2.readings_for_token(self.surface, "가진다"))
        segment = [(t, "arguments") for t in toks]
        segment.append((anchor, "anchor"))
        return tc._segment_own_subject(
            self.surface, self.surface.templates[0],
            segment, anchor,
            self.candidate(subject, relation, object_),
            frozenset())

    def test_genitive_formed_candidate_is_passed_over(
            self):
        # 호의 is unread; its form closes with the
        # declared genitive affix, so it is the
        # following head's material — the run's head
        # is 권리를, which names the candidate's
        # object, and the field names no subject of
        # its own. Promoting 호의 instead made the
        # object phrase look like another subject's
        # constituent.
        self.assertFalse(self._own_subject(
            ["다음", "각", "호의", "권리를"],
            "정보주체는", "가지다", "권리를"))

    def test_all_genitive_run_takes_its_last_candidate(
            self):
        # No non-genitive candidate follows: the head
        # is the run's last candidate, and a head
        # naming neither endpoint is still another
        # subject's constituent.
        self.assertTrue(self._own_subject(
            ["각", "호의"],
            "정보주체는", "가지다", "권리를"))

    def test_non_genitive_candidate_heads_as_shipped(
            self):
        # The repair differs from the shipped rule
        # only where the first head candidate is a
        # genitive dependent: 결과를 carries no
        # genitive marking, heads the run at once,
        # and the endpoint comparison proceeds as
        # before — no veto when it names the object,
        # a veto when it names neither endpoint.
        self.assertFalse(self._own_subject(
            ["다음", "각", "결과를"],
            "정보주체는", "가지다", "결과를"))
        self.assertTrue(self._own_subject(
            ["다음", "각", "결과를"],
            "정보주체는", "가지다", "권리를"))

    def test_stem_final_genitive_coincidence(self):
        # The named residual of the form channel: a
        # form closing with the genitive affix can be
        # a stem-final syllable — 회의 ("meeting") is
        # unread and its form closes with 의 — and
        # the channel cannot tell the two apart, so
        # an unread endpoint-naming candidate of that
        # shape is passed over like a dependent and
        # the field reads as another subject's. The
        # configuration is priced at zero in every
        # measured population; the pin keeps its shape
        # visible so a change to it is a decision, not
        # a drift.
        self.assertTrue(self._own_subject(
            ["각", "회의", "결과를"],
            "회의", "가지다", "권리를"))

    def test_genitive_dependent_readings(self):
        def tok(text, readings=()):
            return tc.TokenItem(text, 0, frozenset(readings))

        surface = self.surface
        # Unread, closing with the declared genitive
        # affix and no non-genitive case or role
        # affix: a dependent.
        self.assertTrue(tc._genitive_dependent(
            surface, tok("호의")))
        # Unread, closing with a declared accusative
        # affix: a closing token, not a dependent.
        self.assertFalse(tc._genitive_dependent(
            surface, tok("권리를")))
        # A determiner reading is no nominal reading:
        # not a dependent.
        self.assertFalse(tc._genitive_dependent(
            surface, tok("다음",
                         f2.readings_for_token(surface,
                                               "다음"))))
        # Read side: every nominal reading genitive
        # and none carrying another case or a role.
        self.assertTrue(tc._genitive_dependent(
            surface, tok("호의", (
                Reading("호", "NOUN", (("Case", "Gen"),)),))))
        self.assertFalse(tc._genitive_dependent(
            surface, tok("호의", (
                Reading("호", "NOUN",
                        (("Case", "Gen"),
                         ("Role", "Topic"))),))))
        self.assertFalse(tc._genitive_dependent(
            surface, tok("호의", (
                Reading("호", "NOUN", (("Case", "Gen"),)),
                Reading("호", "NOUN", (("Case", "Nom"),)),))))
        # No nominal reading at all: not a dependent.
        self.assertFalse(tc._genitive_dependent(
            surface, tok("가진다", (
                Reading("가지다", "VERB",
                        (("VerbForm", "Fin"),)),))))


if __name__ == "__main__":
    unittest.main()
