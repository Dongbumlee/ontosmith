"""The Korean language pack (lang-ko).

The pack is in force: its surface artefact is authored and
validated, it resolves through the ordinary pack machinery,
per-candidate routing selects it for Korean quotes, and the
gate path consumes its scoped-polarity data through the
§1.3 mechanism. What is pinned here is the data and the
live seam behaviour over it — pack validation, the payload
identity, detection and routing, the comparison pipeline's
jamo composition and closed expansions, the stem machinery
(citation-form stripping and form recognition, including
the irregular classes) running over the declared data, and
the inventory audit against the published KoNUBench frame.

The corpus-level consequences are pinned in
tests/test_lang_ko_conformance.py.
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

    def test_pack_is_in_force(self):
        # In force since the §1.3 consumer landed in the
        # gate path (conformance record K-4): the mechanism
        # the pack's data declares is now the mechanism that
        # judges Korean candidates.
        manifest = profile_config.load_pack_manifest(PACK_DIR)
        self.assertEqual(manifest["status"], "in_force")
        self.assertEqual(manifest["pack_version"], "0.2.0")

    def test_payload_is_the_minimal_metadata(self):
        cfg = profile_config.pack_setup_config(PACK_DIR)
        self.assertEqual(cfg, {"family": "lang-ko",
                               "language": "ko",
                               "pack_id": "lang-ko",
                               "pack_version": "0.2.0",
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


class TestScopedMechanism(unittest.TestCase):
    """The §1.3 consumer in the gate path, pinned at the
    operations the corpus exercises only indirectly: the
    word-cut check (mechanism 7), the excerpt-level
    re-check (step 8) and its containing-sentence narrowing,
    and the endpoint-less polarity reading."""

    def setUp(self):
        self.ko = _ko()

    def test_word_cut_quote_is_truncated(self):
        excerpt = ("푸른소재는 양극재를 공급한다는 보도는 "
                   "사실이 아니다.")
        self.assertEqual(
            adj.quote_failure_class(
                "푸른소재는 양극재를 공급한다", "푸른소재",
                "공급한다", "양극재", excerpt, surface=self.ko),
            "truncated_quote")

    def test_closed_quote_is_not_a_word_cut(self):
        excerpt = "푸른소재는 양극재를 공급한다."
        self.assertIsNone(
            adj.quote_failure_class(
                "푸른소재는 양극재를 공급한다", "푸른소재",
                "공급한다", "양극재", excerpt, surface=self.ko))

    def test_excerpt_recheck_catches_the_omitted_denial(self):
        excerpt = ("푸른소재는 양극재를 \"공급한다\"는 보도는 "
                   "사실이 아니다.")
        self.assertEqual(
            adj.quote_failure_class(
                "푸른소재는 양극재를 \"공급한다\"", "푸른소재",
                "공급한다", "양극재", excerpt, surface=self.ko),
            "relation_unattested")

    def test_containing_sentence_narrowing(self):
        # §1.3 step 8's chosen narrowing: a sibling
        # sentence's contradiction is not reached — the
        # re-check reads the containing sentence only. (The
        # two seed corpus cases that expect the wider,
        # PR #114 rule are recorded holds, conformance
        # record K-4.)
        excerpt = ("푸른소재는 양극재를 공급한다. "
                   "푸른소재는 양극재를 안 공급한다.")
        self.assertIsNone(
            adj.quote_failure_class(
                "푸른소재는 양극재를 공급한다.", "푸른소재",
                "공급한다", "양극재", excerpt, surface=self.ko))

    def test_endpoint_less_reading_judges_polarity(self):
        self.assertTrue(adj.relation_attested(
            "공급한다", "푸른소재는 양극재를 공급한다.",
            surface=self.ko))
        self.assertFalse(adj.relation_attested(
            "공급한다", "푸른소재는 양극재를 안 공급한다.",
            surface=self.ko))


class TestInventoryAudit(unittest.TestCase):
    """The KoNUBench inventory audit (conformance record
    K-5): every form class in the published frame — the
    long -지 않다 family and -지 못하다, the short forms,
    말다 — has a declared counterpart in the pack's
    inventories."""

    def setUp(self):
        self.ko = _ko()

    def test_short_forms_are_the_token_negators(self):
        self.assertEqual(
            {n.surface for n in self.ko.negators
             if n.form == "token"},
            {"안", "못"})

    def test_long_frames_carry_the_published_negators(self):
        frame_negators: set[str] = set()
        templates = set()
        for n in self.ko.negators:
            if n.form == "frame":
                frame_negators.update(n.negators)
                templates.add(n.template)
        # 않 (-지 않다), 못 (-지 못하다), 말 (말다), and 아니
        # (the formal -지 아니하다 reading).
        self.assertTrue(
            {"않", "못", "말", "아니"} <= frame_negators)
        self.assertIn("하지 {neg}", templates)
        self.assertIn("지 {neg}", templates)

    def test_frames_beyond_the_benchmarks_classes(self):
        templates = {n.template for n in self.ko.negators
                     if n.form == "frame"}
        self.assertIn("수 {neg}", templates)
        self.assertIn("고 있지 {neg}", templates)


if __name__ == "__main__":
    unittest.main()
