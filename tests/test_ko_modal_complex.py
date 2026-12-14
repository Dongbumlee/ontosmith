"""The prospective marker inside its own complex.

What this file pins:

- the restatement: a form that is the following finite
  anchor's own complex material is not a boundary. A
  boundary declaration (precedes, membership inside)
  identifies no boundary at a marker token that carries
  a Part reading and no finite reading and stands inside
  the bracket the next finite anchor reads as its own
  (``_in_own_complex``) — the token stays in the level
  as the complex's lexical material;
- the fixture surface: the shipped lang-ko artefact
  plus the four prospective boundary declarations
  (``adnominal-prospective-hal/-il/-doel/-eul``, gated
  ``{VerbForm: Part}``). The declarations are a pack
  decision exercised here as fixture data; the shipped
  pack declares none of them;
- the six ``-ㄹ 수 있다`` control sentences: under the
  fixture declarations their candidates attest — the
  prospective token is the matrix anchor's own complex
  material, so no span forms at it and the candidate
  judges flat, exactly as under the shipped pack;
- the ``-ㄹ 것이다`` sentence: spared by the same
  geometry — 것 is fused into the anchor token 것이다,
  whose bracket the prospective form heads;
- the gate's fail-safe: a marker token carrying a
  finite reading beside its Part reading still
  identifies the boundary — a form that can anchor an
  instance is not merely the next anchor's material;
- the scope: the purpose form (위하여, VerbForm=Inf)
  is not in scope — its sentence carves identically
  under the shipped and fixture surfaces.
"""
import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc
from pipeline.reading_model import Reading

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "packs" / "lang-ko"

_PROSPECTIVE = [
    {"id": "adnominal-prospective-hal", "kind": "adnominal",
     "surface": "할", "match": "suffix", "span": "precedes",
     "marker_membership": "inside",
     "requires": {"VerbForm": "Part"}},
    {"id": "adnominal-prospective-il", "kind": "adnominal",
     "surface": "일", "match": "suffix", "span": "precedes",
     "marker_membership": "inside",
     "requires": {"VerbForm": "Part"}},
    {"id": "adnominal-prospective-doel", "kind": "adnominal",
     "surface": "될", "match": "suffix", "span": "precedes",
     "marker_membership": "inside",
     "requires": {"VerbForm": "Part"}},
    {"id": "adnominal-prospective-eul", "kind": "adnominal",
     "surface": "을", "match": "suffix", "span": "precedes",
     "marker_membership": "inside",
     "requires": {"VerbForm": "Part"}},
]


def _fixture_surface() -> f2.Format2Surface:
    """The shipped ko surface plus the four prospective
    boundary declarations, as fixture data."""
    artefact = json.loads(
        (PACK_DIR / "language_surface_format2.json")
        .read_text(encoding="utf-8"))
    artefact["boundary_declarations"] = (
        artefact["boundary_declarations"] + _PROSPECTIVE)
    blob = json.dumps(
        artefact, ensure_ascii=False,
        sort_keys=True).encode("utf-8")
    return f2.format2_surface_from_artefact(
        artefact, pack_id="lang-ko",
        pack_version="test-prospective",
        artefact_sha256=hashlib.sha256(blob).hexdigest())


def _head_lemma(surface, text: str) -> str | None:
    for tok in tc._sentence_tokens(surface, text):
        for r in f2.readings_for_token(surface, tok):
            if r.category in ("NOUN", "PROPN"):
                return r.lemma
    return None


def _token_items(surface, text: str) -> list[tc.TokenItem]:
    return [
        tc._token_item(
            surface, tok, i,
            f2.readings_for_token(surface, tok))
        for i, tok in enumerate(
            tc._sentence_tokens(surface, text))]


def _carve_shape(surface, text: str):
    items, _extents, inert = tc._carve_level(
        surface, _token_items(surface, text))
    shape = [
        ("block", it.span.boundary.id)
        if isinstance(it, tc.BlockItem) else ("token", it.text)
        for it in items]
    return shape, inert


class _FixtureSurface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = pc.pack_language_surface_format2(
            PACK_DIR)
        cls.fixture = _fixture_surface()

    def verdict(self, surface, subject, relation, object_,
                text):
        cand = tc.candidate_for_relation(
            surface, subject, relation, object_)
        cand = replace(
            cand,
            subject_lemma=_head_lemma(surface, subject),
            object_lemma=_head_lemma(surface, object_))
        return tc.template_verdict(
            surface, cand, text, text)


class TestProspectiveDeclarationsUnderTheMechanism(
        _FixtureSurface):
    """The six modal control sentences and the 것이다
    sentence, judged under the fixture declarations.
    The candidate names its relation by the citation
    form, except where the row's relation token is the
    prospective form itself — the light-verb rows, whose
    citation form the surface refuses as garbled; there
    the candidate names the token (할), as the census
    driver does."""

    ROWS = (
        ("행정자치부장관은", "실시하다", "조사를",
         "② 행정자치부장관은 개인정보 보호 정책 추진, "
         "성과평가 등을 위하여 필요한 경우 개인정보처리자, "
         "관계 중앙행정기관의 장, 지방자치단체의 장 및 "
         "관계 기관·단체 등을 대상으로 개인정보관리 수준 "
         "및 실태파악 등을 위한 조사를 실시할 수 있다."),
        ("정보주체는", "요구하다", "정지를",
         "제37조(개인정보의 처리정지 등) ① 정보주체는 "
         "개인정보처리자에 대하여 자신의 개인정보 처리의 "
         "정지를 요구할 수 있다."),
        ("법정대리인은", "할", "열람등요구를",
         "② 만 14세 미만 아동의 법정대리인은 "
         "개인정보처리자에게 그 아동의 개인정보 "
         "열람등요구를 할 수 있다."),
        ("정보주체는", "변경하다", "청구를",
         "③ 제39조에 따라 손해배상을 청구한 정보주체는 "
         "사실심(事實審)의 변론이 종결되기 전까지 그 "
         "청구를 제1항에 따른 청구로 변경할 수 있다."),
        ("보호위원회는", "처리하다", "사무를",
         "⑧ 보호위원회는 분쟁조정 접수, 사실 확인 등 "
         "분쟁조정에 필요한 사무를 처리할 수 있다."),
        ("장은", "할", "공표를",
         "② 관계 중앙행정기관의 장은 소관 법률에 따라 "
         "제1항에 따른 공표를 할 수 있다."),
    )

    def test_the_six_modal_sentences_attest(self):
        for subject, relation, object_, text in self.ROWS:
            with self.subTest(subject=subject,
                              relation=relation):
                v = self.verdict(
                    self.fixture, subject, relation,
                    object_, text)
                self.assertEqual(v.status, tc.ATTESTED)

    def test_the_gosida_sentence_is_spared(self):
        # 요구할 것이다: 것 is fused into the anchor
        # token 것이다, and the prospective form heads
        # its bracket — under the declarations the pair
        # still attests, as under the shipped pack.
        text = ("다만, 이러한 전환은 매우 긴 시간과 큰 "
                "노력을 요구할 것이다.")
        v = self.verdict(
            self.fixture, "전환은", "요구하다", "노력을",
            text)
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict(
            self.surface, "전환은", "요구하다", "노력을",
            text)
        self.assertEqual(v.status, tc.ATTESTED)


class TestTheBracketWalk(_FixtureSurface):
    """``_in_own_complex``: the walk over the marker's
    following material. Predicate material and bound
    nominals continue the run; the finite anchor that
    completes it closes the bracket; anything else —
    a comma, a nominal argument, an unread token, or
    the end of the level — breaks it."""

    def walk(self, text, i=0):
        return tc._in_own_complex(
            self.surface, _token_items(self.surface, text),
            i)

    def test_the_clean_modal_run(self):
        self.assertTrue(self.walk("요구할 수 있다"))

    def test_the_stacked_complex(self):
        self.assertTrue(self.walk("할 수 있을 것이다"))

    def test_the_gosida_geometry(self):
        self.assertTrue(self.walk("요구할 것이다"))

    def test_the_negative_complex(self):
        self.assertTrue(self.walk("공급할 수 없다"))

    def test_a_comma_breaks_the_run(self):
        toks = [
            tc._token_item(
                self.surface, "요구할", 0,
                f2.readings_for_token(self.surface, "요구할")),
            tc.TokenItem(",", 1, frozenset()),
            tc._token_item(
                self.surface, "있다", 2,
                f2.readings_for_token(self.surface, "있다")),
        ]
        self.assertFalse(
            tc._in_own_complex(self.surface, toks, 0))

    def test_a_nominal_argument_breaks_the_run(self):
        self.assertFalse(
            self.walk("요구할 양극재를 있다"))

    def test_an_unread_token_breaks_the_run(self):
        self.assertFalse(
            self.walk("요구할 미등록어휘를 있다"))

    def test_no_following_anchor(self):
        self.assertFalse(self.walk("요구할 수"))


class TestTheGateFailsSafe(_FixtureSurface):
    """At the carve's identification point: a marker
    token whose readings include a finite reading
    beside the Part reading still identifies the
    boundary the declaration names — the gate tests
    every reading the token carries. A marker carrying
    only the Part reading, standing in the anchor's
    bracket, identifies none."""

    def _sequence(self, marker):
        return [
            tc._token_item(
                self.fixture, "정보주체는", 0,
                f2.readings_for_token(
                    self.fixture, "정보주체는")),
            marker,
            tc._token_item(
                self.fixture, "수", 2,
                f2.readings_for_token(self.fixture, "수")),
            tc._token_item(
                self.fixture, "있다", 3,
                f2.readings_for_token(self.fixture, "있다")),
        ]

    def test_a_part_and_finite_marker_still_bounds(self):
        marker = tc.TokenItem(
            "요구할", 1,
            frozenset({
                Reading("요구하다", "VERB",
                        (("VerbForm", "Part"),)),
                Reading("요구하다", "VERB",
                        (("VerbForm", "Fin"),)),
            }))
        items, _extents, _inert = tc._carve_level(
            self.fixture, self._sequence(marker))
        self.assertTrue(any(
            isinstance(it, tc.BlockItem) for it in items))

    def test_a_part_only_marker_in_the_bracket_does_not(
            self):
        marker = tc._token_item(
            self.fixture, "요구할", 1,
            f2.readings_for_token(self.fixture, "요구할"))
        items, _extents, _inert = tc._carve_level(
            self.fixture, self._sequence(marker))
        self.assertFalse(any(
            isinstance(it, tc.BlockItem) for it in items))


class TestThePurposeFormIsOutOfScope(_FixtureSurface):
    def test_the_purpose_sentence_carves_identically(self):
        # 보호하기 위하여: the purpose form closes its
        # clause backward and heads no following complex;
        # the Part-scoped gate does not reach it, and the
        # sentence carves the same under the fixture
        # declarations as under the shipped pack.
        text = "개인정보를 보호하기 위하여 노력한다."
        self.assertEqual(
            _carve_shape(self.fixture, text),
            _carve_shape(self.surface, text))


if __name__ == "__main__":
    unittest.main()
