"""The lang-zh conformance corpus: shape, coverage of
the design's batteries, and full agreement with the
format-2 verdict path.

The corpus (ZH-PACK-DESIGN §7) is the genre core with
traditional twins, the merge battery (one pair per merge
group at minimum), the protection battery (a keep case
per protection entry), and the ambiguity / separative /
disposition pairs. Expectations are keep / veto /
abstain for ATTESTED / REFUSED / UNATTESTED; the abstain
column is reported separately and never folded into the
keep/veto rates (§7-3).
"""
from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "packs" / "lang" / "lang-zh"
STRATA = {"administrative", "legislation", "news",
          "technical", "academic", "fiction", "control"}
SCOPES = {"none", "sentence", "modal", "report"}
POLARITIES = {"positive", "negative"}
MAP = {"keep": tc.ATTESTED, "veto": tc.REFUSED,
       "abstain": tc.UNATTESTED}


def _cases():
    return [json.loads(line) for line in
            (PACK / "conformance_cases.jsonl").read_text(
                encoding="utf-8").splitlines() if line]


class _Corpus(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cases = _cases()
        cls.surface = pc.pack_language_surface_format2(
            PACK)

    def _verdict(self, case):
        cand = tc.candidate_for_relation(
            self.surface, case["subject"],
            case["relation"], case["object"])
        self.assertIsNotNone(cand, case["id"])
        return tc.template_verdict(
            self.surface, cand, case["excerpt"],
            case["excerpt"])


class TestCorpusShape(_Corpus):

    def test_ids_unique(self):
        ids = [c["id"] for c in self.cases]
        self.assertEqual(len(ids), len(set(ids)))

    def test_labels_in_vocabulary(self):
        for case in self.cases:
            self.assertEqual(case["lang"], "zh")
            self.assertIn(case["expected"], MAP)
            self.assertIn(case["scope"], SCOPES)
            self.assertIn(case["polarity"], POLARITIES)

    def test_no_genre_over_half(self):
        counts = Counter(c["category"] for c in self.cases)
        for stratum in STRATA:
            self.assertIn(stratum, counts)
            self.assertLess(counts[stratum],
                            len(self.cases) / 2)

    def test_genre_core_twins_complete(self):
        by_id = {c["id"]: c for c in self.cases}
        for case in self.cases:
            if case["category"] in STRATA \
                    and not case["id"].endswith("-t"):
                twin = by_id[case["id"] + "-t"]
                self.assertEqual(
                    twin["expected"], case["expected"])
                self.assertEqual(
                    twin["subject"], case["subject"])
                self.assertEqual(
                    twin["object"], case["object"])


class TestBatteryCoverage(_Corpus):

    def test_every_merge_group_has_a_pair(self):
        merge = json.loads(
            (PACK / "merge_set.json").read_text(
                encoding="utf-8"))
        covered = set()
        for case in self.cases:
            if case["category"] == "merge_pair":
                # ids: zh-merge-<group>-...
                covered.add(
                    int(case["id"].split("-")[2]))
        self.assertEqual(covered,
                         set(range(1, merge["size"] + 1)))

    def test_every_protection_entry_has_a_case(self):
        protection = json.loads(
            (PACK / "protection_set.json").read_text(
                encoding="utf-8"))
        keeps = {c["object"] for c in self.cases
                 if c["category"] == "protection"
                 and c["expected"] == "keep"}
        for entry in protection["entries"]:
            self.assertIn(entry["expansion"], keeps)


class TestAgreement(_Corpus):

    def test_full_corpus_agreement(self):
        mismatches = {}
        for case in self.cases:
            got = self._verdict(case).status
            if got != MAP[case["expected"]]:
                mismatches[case["id"]] = (
                    case["expected"], got)
        self.assertEqual(mismatches, {})

    def test_abstain_is_its_own_column(self):
        counts = Counter(c["expected"] for c in self.cases)
        self.assertGreater(counts["abstain"], 0)
        self.assertGreater(counts["keep"], 0)
        self.assertGreater(counts["veto"], 0)


class TestRouting(_Corpus):

    def test_chinese_excerpts_route_to_zh(self):
        candidates = pc.resolved_language_surfaces_format2(
            ROOT)
        checked = 0
        for case in self.cases:
            if case["category"] not in STRATA:
                continue
            if len(case["excerpt"]) < 8:
                continue
            checked += 1
            outcome = f2.route_pair_format2(
                case["excerpt"], "en", candidates)
            self.assertEqual(
                outcome.surface.lang, "zh", case["id"])
        self.assertGreaterEqual(checked, 40)


if __name__ == "__main__":
    unittest.main()
