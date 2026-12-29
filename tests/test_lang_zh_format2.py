"""The Chinese (lang-zh) format-2 pack: loading, the
folding table and its derived pins, and the verdict shapes
the design's dispositions promise.

The pack is format-2 only (no format-1 surface is
authored), declares the substring token strategy, the
sentence boundaries 。！？.!? and the comma signals {, ，}.
Its folding table is carried from OpenCC ver.1.1.9; the
merge set (inverted STCharacters) and the protection set
(TSPhrases entries whose expansion differs from
char-by-char folding) are pinned inside the pack and
checked against the surface here.
"""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "packs" / "lang" / "lang-zh"


def _load(name):
    return json.loads((PACK / name).read_text(
        encoding="utf-8"))


class _ZhSurface(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = _load("language_surface_format2.json")
        cls.surface = f2.format2_surface_from_artefact(
            cls.data, pack_id="lang-zh",
            pack_version="0.1.0", artefact_sha256="0" * 64)

    def _verdict(self, subject, relation, obj, text):
        cand = tc.candidate_for_relation(
            self.surface, subject, relation, obj)
        self.assertIsNotNone(cand)
        return tc.template_verdict(
            self.surface, cand, text, text)


class TestPackLoading(_ZhSurface):

    def test_surface_validates_clean(self):
        self.assertEqual(
            f2.validate_format2_surface(self.data), [])

    def test_resolved_from_the_installed_tree(self):
        resolved = pc.resolved_language_surfaces_format2(ROOT)
        self.assertEqual(resolved["zh"].pack_id, "lang-zh")
        self.assertEqual(
            resolved["zh"].token_strategy, "substring")

    def test_declared_punctuation_sets(self):
        self.assertEqual(
            self.surface.sentence_boundaries,
            "。\uFF01\uFF1F.!?")
        self.assertEqual(
            self.surface.comma_signals,
            frozenset({",", "\uFF0C"}))


class TestFoldingPins(_ZhSurface):

    def test_merge_set_matches_the_surface_table(self):
        merge = _load("merge_set.json")
        self.assertEqual(merge["size"],
                         len(merge["groups"]))
        folding = [{"source": e["source"],
                    "expansion": e["expansion"]}
                   for e in self.data["closed_expansions"]]
        sha = hashlib.sha256(json.dumps(
            folding, ensure_ascii=False,
            sort_keys=True).encode("utf-8")).hexdigest()
        self.assertEqual(merge["folding_table_sha256"], sha)
        # The identity-branch groups the reverse derivation
        # exists to catch.
        groups = {g["simplified"]: g["traditional"]
                  for g in merge["groups"]}
        self.assertEqual(groups["后"], ["后", "後"])
        self.assertEqual(groups["表"], ["表", "錶"])
        self.assertIn("隻", groups["只"])
        self.assertEqual(groups["发"], ["發", "髮"])

    def test_protection_entries_stand_in_the_table(self):
        protection = _load("protection_set.json")
        table = {(e["source"], e["expansion"])
                 for e in self.data["closed_expansions"]}
        self.assertEqual(protection["count"],
                         len(protection["entries"]))
        for entry in protection["entries"]:
            self.assertIn(
                (entry["source"], entry["expansion"]),
                table)
        listing = "\n".join(
            f"{e['source']}\t{e['expansion']}"
            for e in protection["entries"])
        self.assertEqual(
            protection["entries_sha256"],
            hashlib.sha256(
                listing.encode("utf-8")).hexdigest())


class TestVerdictShapes(_ZhSurface):

    def test_plain_svo_attests(self):
        v = self._verdict("政府", "保护", "环境",
                          "政府保护环境。")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_negation_refuses(self):
        v = self._verdict("政府", "保护", "环境",
                          "政府不保护环境。")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertTrue(any(
            e.startswith("negated:") for e in v.effects))

    def test_traditional_twin_attests_by_folding(self):
        v = self._verdict("政府", "保护", "环境",
                          "政府保護環境。")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_protected_form_survives_folding(self):
        # 乾隆: char folding alone would give 干隆; the
        # word-level identity entry holds the form, alone
        # and inside the longer protected word.
        self.assertEqual(
            tc._sentence_tokens(self.surface, "乾隆"),
            ["乾隆"])
        self.assertEqual(
            tc._sentence_tokens(self.surface, "乾隆皇帝"),
            ["乾隆皇帝"])

    def test_aspect_and_plural_forms_attest(self):
        v = self._verdict("学生", "学习", "中文",
                          "学生学习了中文。")
        self.assertEqual(v.status, tc.ATTESTED)
        v = self._verdict("学生们", "学习", "中文",
                          "学生们学习中文。")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_modal_scopes_the_plain_candidate_out(self):
        v = self._verdict("政府", "保护", "环境",
                          "政府应该保护环境。")
        self.assertEqual(v.status, tc.REFUSED)
        # The modal lemmas that are not auxiliaries
        # modalise on the same terms.
        v = self._verdict("政府", "保护", "环境",
                          "政府要保护环境。")
        self.assertEqual(v.status, tc.REFUSED)
        v = self._verdict("政府", "保护", "环境",
                          "政府得保护环境。")
        self.assertEqual(v.status, tc.REFUSED)

    def test_wrong_object_does_not_attest(self):
        v = self._verdict("政府", "保护", "经济",
                          "政府保护环境。")
        self.assertEqual(v.status, tc.UNATTESTED)


if __name__ == "__main__":
    unittest.main()
