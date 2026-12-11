"""The Korean language pack (lang-ko).

The pack ships as a draft: its surface artefact is authored
and validated, it resolves through the ordinary pack
machinery, and per-candidate routing selects it for Korean
quotes. What is pinned here is the data and the live seam
behaviour over it — pack validation, the payload identity,
detection and routing, the comparison pipeline's jamo
composition and closed expansions, and the stem machinery
(citation-form stripping and form recognition, including the
irregular classes) running over the declared data.

The scoped-polarity consumer the data feeds is the gate
path's missing piece; the corpus-level consequences are
pinned in tests/test_lang_ko_conformance.py.
"""
import hashlib
import json
import unittest
from pathlib import Path

from pipeline import adjudication as adj
from pipeline import language_surface as ls
from pipeline import pack_schema, profile_config

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "packs" / "lang-ko"


def _pack_artefact() -> tuple[dict, dict]:
    manifest = profile_config.load_pack_manifest(PACK_DIR)
    art = next(a for a in manifest["artefacts"]
               if a["kind"] == "language_surface")
    raw = (ROOT / art["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == art["sha256"]
    return manifest, json.loads(raw.decode("utf-8"))


def _ko() -> ls.Surface:
    surf = profile_config.pack_language_surface(PACK_DIR)
    assert surf is not None
    return surf


class TestKoreanPack(unittest.TestCase):
    def test_pack_dir_validates(self):
        self.assertEqual(pack_schema.validate_pack_dir(PACK_DIR),
                         [])

    def test_pack_is_a_draft_until_the_stage_six_verdict(self):
        manifest = profile_config.load_pack_manifest(PACK_DIR)
        self.assertEqual(manifest["status"], "draft")
        self.assertEqual(manifest["pack_version"], "0.1.0")

    def test_payload_is_the_minimal_metadata(self):
        cfg = profile_config.pack_setup_config(PACK_DIR)
        self.assertEqual(cfg, {"family": "lang-ko",
                               "language": "ko",
                               "pack_id": "lang-ko",
                               "pack_version": "0.1.0",
                               "profile_version": 1})

    def test_surface_resolves_through_the_pack_machinery(self):
        surf = _ko()
        self.assertEqual(surf.lang, "ko")
        self.assertEqual(surf.pack_id, "lang-ko")
        manifest, _ = _pack_artefact()
        self.assertEqual(surf.pack_version,
                         manifest["pack_version"])
        self.assertEqual(surf.token_strategy,
                         "unicode_word_runs")
        self.assertTrue(surf.scoped_polarity)
        self.assertTrue(surf.word_cut_check)
        self.assertTrue(surf.subject_inheritance)
        self.assertTrue(surf.subject_required)
        self.assertEqual(surf.denial_match_unit, "clause")
        self.assertEqual(surf.sentence_boundaries,
                         ".!?;\n。！？")  # noqa: RUF001 — the
        # fullwidth boundary set is the declared data.
        self.assertEqual(surf.garbled_relations,
                         frozenset({"이다", "있다", "하다"}))

    def test_surface_carries_the_declared_inventories(self):
        surf = _ko()
        token_negs = [n for n in surf.negators
                      if n.form == "token"]
        frame_negs = [n for n in surf.negators
                      if n.form == "frame"]
        self.assertEqual(
            {(n.surface, n.polarity) for n in token_negs},
            {("안", "negative"), ("못", "unable")})
        self.assertEqual({n.template for n in frame_negs},
                         {"하지 {neg}", "지 {neg}", "수 {neg}",
                          "고 있지 {neg}"})
        self.assertEqual(len(surf.denial_frames), 11)
        self.assertEqual(len(surf.predicate_forms), 4)
        self.assertEqual(surf.quantifier_holds,
                         ("모든", "모두", "전부", "밖에"))
        self.assertEqual(len(surf.npi_surfaces), 5)
        # 102 letters carry a role form inside the modern
        # syllable composition ranges; the compatibility
        # block's archaic-only letters declare none and are
        # not in the table.
        self.assertEqual(len(surf.compat_jamo_map), 102)
        self.assertEqual(len(surf.closed_expansions), 165)
        self.assertEqual(len(surf.detection.profiles), 300)
        self.assertEqual(len(surf.detection.hint_words), 16)
        self.assertIsNotNone(surf.particles)
        self.assertEqual(surf.particles.locative_suffixes,
                         ("에서", "에", "으로"))

    def test_language_pack_dirs_finds_the_pack(self):
        self.assertIn(PACK_DIR,
                      profile_config.language_pack_dirs(ROOT))
        surfaces = profile_config.resolved_language_surfaces(
            ROOT)
        self.assertEqual(surfaces["ko"], _ko())


class TestComparisonPipeline(unittest.TestCase):
    def setUp(self):
        self.ko = _ko()
        self.en = ls.ENGLISH

    def test_tokenize_korean_sentence(self):
        norm = ls.comparison_norm(
            "푸른소재는 양극재를 공급한다.", self.ko)
        self.assertEqual(ls.tokenize(norm, self.ko),
                         ["푸른소재는", "양극재를", "공급한다"])

    def test_nfd_input_composes(self):
        import unicodedata
        nfd = unicodedata.normalize(
            "NFD", "푸른소재는 양극재를 공급한다.")
        self.assertEqual(
            adj.relation_attested("공급한다", nfd, surface=self.ko),
            True)

    def test_compat_jamo_composes_positionally(self):
        self.assertEqual(ls.comparison_norm("ㄱㅏㄴ", self.ko),
                         "간")
        self.assertEqual(
            ls.comparison_norm("ㄱㅗㅇㄱㅡㅂ", self.ko), "공급")
        # A consonant letter followed by a vowel letter is an
        # onset, not a final: the positional rule reads
        # ㄱㅗㄱㅜ as 고구, never 곡우.
        self.assertEqual(
            ls.comparison_norm("ㄱㅏㄴㄱㅗㄱㅜ", self.ko),
            "간고구")

    def test_halfwidth_jamo_composes(self):
        # Halfwidth ㄱ (U+FFA1), ㅏ (U+FFC2), ㄴ (U+FFA4),
        # built from escapes so the codepoints are exact.
        halfwidth = "".join(chr(cp) for cp in
                            (0xFFA1, 0xFFC2, 0xFFA4))
        self.assertEqual(ls.comparison_norm(halfwidth, self.ko),
                         "간")

    def test_closed_expansion_applies(self):
        self.assertEqual(
            ls.comparison_norm("㈜푸른소재", self.ko), "(주)푸른소재")
        self.assertEqual(ls.comparison_norm("①", self.ko), "1")

    def test_detection_picks_korean(self):
        outcome = ls.detect_language(
            "공급자는 계약 기간 동안 매월 정해진 수량의 제품을 "
            "구매자에게 공급한다.", [self.en, self.ko])
        self.assertEqual(outcome.lang, "ko")
        self.assertFalse(outcome.defaulted)

    def test_routing_picks_the_quote_language(self):
        surfaces = {"en": self.en, "ko": self.ko}
        self.assertEqual(
            ls.surface_for_pair(
                "푸른소재는 양극재를 공급한다.", "en",
                surfaces).lang,
            "ko")
        self.assertEqual(
            ls.surface_for_pair(
                "Pureun Materials supplies cathode material.",
                "ko", surfaces).lang,
            "en")


class TestStemMachineryOverPackData(unittest.TestCase):
    """The citation-form handling stage 3 left to this stage:
    the consumer strips a declared ending off the relation's
    predicate token to reach the stem, and the pack's class
    data names stem forms."""

    def setUp(self):
        self.ko = _ko()
        self.hada, self.native, self.pieup, self.copula = \
            self.ko.predicate_forms

    def test_citation_ending_strips_to_the_stem(self):
        self.assertEqual(
            ls.strip_ending("공급한다", self.hada, self.ko), "공급")
        self.assertEqual(
            ls.strip_ending("읽다", self.native, self.ko), "읽")
        self.assertEqual(
            ls.strip_ending("돕다", self.pieup, self.ko), "돕")

    def test_hada_forms_recognised_across_registers(self):
        for token in ("공급한다", "공급합니다", "공급해요",
                      "공급하지", "공급하지만", "공급하신다"):
            self.assertTrue(
                ls.form_matches("공급", token, self.hada, self.ko),
                token)

    def test_native_regular_forms_recognised(self):
        for stem, token in (("읽", "읽는다"), ("읽", "읽어요"),
                            ("잡", "잡아요"), ("벗", "벗어요")):
            self.assertTrue(
                ls.form_matches(stem, token, self.native,
                                self.ko),
                (stem, token))

    def test_irregular_classes_derive_their_forms(self):
        walks = (("돕", "도와요", self.pieup),
                 ("쉽", "쉬워요", self.pieup),
                 ("모르", "몰라요", self.native),
                 ("낫", "나아요", self.native),
                 ("짓", "지어요", self.native),
                 ("붓", "부어요", self.native),
                 ("듣", "들어요", self.native),
                 ("그렇", "그래요", self.native))
        for stem, token, entry in walks:
            self.assertTrue(
                ls.form_matches(stem, token, entry, self.ko),
                (stem, token))

    def test_l_drop_is_a_pinned_limitation(self):
        # 만든다 (from 만들다) deletes the stem-final ㄹ; no
        # declared class can delete a stem-final jamo, so the
        # form is not derivable and the shape fails closed.
        self.assertFalse(
            ls.form_matches("만들", "만든다", self.native,
                            self.ko))

    def test_copula_entry_declares_the_frame(self):
        self.assertEqual(self.copula.affirmative, "이다")
        self.assertEqual(self.copula.negative, "아니다")


if __name__ == "__main__":
    unittest.main()
