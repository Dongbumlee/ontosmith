"""O-44 stage 2 wiring: the format-2 freeze, the router
adapter, and the abstention columns.

What is pinned here:

- batch creation resolves and freezes the format-2 surface
  map beside the format-1 map, and the language pin is
  honoured by either map — `--language zh` creates a batch
  (zh ships no format-1 artefact), with the batch record's
  provenance carrying zh's format-2 pin;
- a run whose frozen config carries the format-2 set
  detects and routes by it: a Chinese document is detected
  zh at INGEST, and a pair the format-2 router abstains on
  takes the "abstain" decision row at ADJUDICATE and the
  "abstained" outcome at SHIP_GATE — its own columns,
  counted by the accounting identity's abstained term.

Stage 3 completed the wiring this file's stage-2 form left
open, and two pins below moved with it:

- a zh pair is JUDGED under the zh format-2 surface (the
  stage-2 named refusal is gone): TestZhAdjudicated;
- a batch frozen WITHOUT the format-2 set resolves the
  installed format-2 set at run start, so the same
  evidence-free pair abstains there too — there is no
  legacy-routed run since stage 3.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pipeline import batch_cli, batch_run
from pipeline import profile_config as pc
from pipeline.batch import Batch, BatchConfig, BatchStatus, batch_dir

ROOT = Path(__file__).resolve().parent.parent

EN_DOC = ("The supplier shall deliver the goods within thirty "
          "days of the purchase order. If delivery is delayed "
          "beyond the agreed date, the buyer may cancel the "
          "order and claim a refund of any amounts already paid "
          "under this agreement.")
ZH_DOC = (
    "\u672c\u5408\u540c\u89c4\u5b9a\u4e86\u4f9b\u5e94\u5546\u4ea4"
    "\u4ed8\u8d27\u7269\u7684\u6761\u4ef6\u548c\u53cc\u65b9\u7684"
    "\u6743\u5229\u4e49\u52a1\u3002\u4f9b\u5e94\u5546\u5e94\u5f53"
    "\u5728\u4e09\u5341\u65e5\u5185\u4ea4\u4ed8\u8d27\u7269\uff0c"
    "\u4e70\u65b9\u5e94\u5f53\u6309\u65f6\u652f\u4ed8\u8d27\u6b3e"
    "\u3002\u5982\u679c\u4e00\u65b9\u8fdd\u53cd\u5408\u540c\uff0c"
    "\u53e6\u4e00\u65b9\u6709\u6743\u8981\u6c42\u8d54\u507f\u635f"
    "\u5931\u3002")
# An evidence-free pair under the shipped format-2 set: the
# format-2 router abstains on it (empty_evidence) where the
# legacy router fell back to the document language.
ABSTAIN_QUOTE = "Mara Voss founded Acme Corp in 2019"
MIXED_DOC = ("The company supplies screws to the factory. "
             "Mara Voss founded Acme Corp in 2019.")
ZH_JUDGED_DOC = ("公司提供服务。"
                 "本合同规定了供应商交付货物的条件。")


def _provenance(pin="auto"):
    f1 = pc.resolved_language_surfaces(ROOT)
    f2 = pc.resolved_language_surfaces_format2(ROOT)
    return {
        "pin": pin,
        "packs": {
            lang: {
                "pack_id": (f1.get(lang) or f2[lang]).pack_id,
                "pack_version": (f1.get(lang) or f2[lang])
                .pack_version,
                "surface_sha256": f1[lang].artefact_sha256
                if lang in f1 else None,
                "format2_surface_sha256":
                    f2[lang].artefact_sha256
                    if lang in f2 else None}
            for lang in sorted(set(f1) | set(f2))},
    }


def _frozen_cfg(*, format2=True, pin="auto"):
    cfg = {"adjudication_layer": True,
           "full_verification_gate": True,
           "language": pin,
           "language_surfaces": pc.language_surface_data(ROOT)}
    if format2:
        cfg["language_surfaces_format2"] = \
            pc.language_surface_format2_data(ROOT)
    return cfg


def _fake_chat(prompt, model=None):
    out = []
    for block in re.split(r"\nCandidate ", prompt)[1:]:
        cid = block.split(":", 1)[0].strip()
        m = re.search(r"Triple: \((.*?) \| (.*?) \| (.*?)\)\n"
                      r"Evidence quote: (.*)\n", block)
        s, r, o, q = m.groups()
        out.append({"candidate_id": cid, "decision": "keep",
                    "final_subject": s, "final_relation": r,
                    "final_object": o, "final_quote": q,
                    "r5_remedy": "none", "clause": None,
                    "reason": ""})
    return json.dumps(out), 0.001


def _pass_chat(prompt, model=None):
    return json.dumps({"verdict": "pass", "failure_class": None,
                       "reason": "ok", "corrected": None}), 0.001


class _TmpRoot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patcher = mock.patch.object(
            pc, "installed_packs_dir",
            return_value=self.root / "no-installed-tree")
        patcher.start()
        self.addCleanup(patcher.stop)

    def _batch(self, batch_id, *, pin="auto", format2=True,
               status=BatchStatus.CREATED):
        b = Batch(batch_id=batch_id, run_id="run-1",
                  source="corp", collection="docs", doc_ids=[],
                  config=BatchConfig(), status=status,
                  profile_family="testfam")
        b.language_provenance = _provenance(pin)
        d = batch_dir(self.root, batch_id)
        d.mkdir(parents=True)
        (d / "setup_config.resolved.json").write_text(
            json.dumps(_frozen_cfg(format2=format2, pin=pin)))
        return b, d


class TestFormat2FreezeValidation(unittest.TestCase):
    def test_format2_data_covers_the_zh_pack(self):
        data = pc.language_surface_format2_data(ROOT)
        self.assertEqual(sorted(data),
                         ["de", "en", "es", "ko", "zh"])
        self.assertEqual(data["zh"]["lang"], "zh")
        # zh has no format-1 artefact to freeze.
        self.assertNotIn("zh", pc.language_surface_data(ROOT))

    def test_setup_config_validation_accepts_the_key(self):
        self.assertEqual(pc.setup_config_errors(
            {"language_surfaces_format2": {"zh": {"lang": "zh"}}
             }), [])
        errs = pc.setup_config_errors(
            {"language_surfaces_format2": ["zh"]})
        self.assertTrue(any("language_surfaces_format2" in e
                            for e in errs))


class TestZhCreate(_TmpRoot):
    def setUp(self):
        super().setUp()
        pack_profile = self.root / "packs" / "industry" \
            / "bio-medical" / "profile"
        pack_profile.mkdir(parents=True)
        shutil.copy(ROOT / "packs/industry/bio-medical/pack.json",
                    self.root / "packs/industry/bio-medical"
                    / "pack.json")
        for name in ("profile.json", "setup_config.json",
                     "setup_config_v5.json"):
            shutil.copy(ROOT / "packs/industry/bio-medical"
                        / "profile" / name, pack_profile / name)
        shutil.copytree(ROOT / "packs/core",
                        self.root / "packs/core")
        (self.root / "docs").mkdir()
        (self.root / "docs/a.txt").write_text(ZH_DOC)

    def test_zh_pin_creates_and_freezes(self):
        args = argparse.Namespace(
            source="src", collection="coll",
            docs=[str(self.root / "docs/*.txt")],
            profile=str(self.root / "profile.json"),
            batch_id="zh-pin", language="zh")
        (self.root / "profile.json").write_text(json.dumps(
            {"family": "biored", "profile_hash": "testhash"}))
        out = io.StringIO()
        with mock.patch.object(batch_cli, "ROOT", self.root):
            with contextlib.redirect_stdout(out):
                batch_cli.cmd_create(args)
        from pipeline.batch import load_batch
        batch = load_batch(self.root, "zh-pin")
        self.assertEqual(batch.language_provenance["pin"], "zh")
        prov = batch.language_provenance["packs"]["zh"]
        self.assertEqual(prov["pack_id"], "lang-zh")
        self.assertIsNone(prov["surface_sha256"])
        f2 = pc.resolved_language_surfaces_format2(ROOT)
        self.assertEqual(prov["format2_surface_sha256"],
                         f2["zh"].artefact_sha256)
        frozen = json.loads(
            (batch_dir(self.root, "zh-pin")
             / "setup_config.resolved.json").read_text())
        self.assertEqual(frozen["language"], "zh")
        self.assertEqual(
            frozen["language_surfaces_format2"]["zh"]["lang"],
            "zh")
        self.assertNotIn("zh", frozen["language_surfaces"])
        self.assertIn("zh", out.getvalue())


class TestZhIngest(_TmpRoot):
    def test_pinned_zh_skips_detection(self):
        b, _d = self._batch("zh-ingest-pin", pin="zh")
        batch_run.stage_ingest(b, self.root,
                               {"zh.txt": ZH_DOC}, [])
        rows = [json.loads(line) for line in open(
            batch_dir(self.root, "zh-ingest-pin")
            / "texts.jsonl")]
        self.assertEqual(
            [(r["language"], r["language_source"]) for r in rows],
            [("zh", "pinned")])

    def test_auto_detects_zh_from_the_format2_set(self):
        b, _d = self._batch("zh-ingest-auto")
        batch_run.stage_ingest(b, self.root,
                               {"zh.txt": ZH_DOC,
                                "en.txt": EN_DOC}, [])
        rows = {r["source_path"]: (r["language"],
                                   r["language_source"])
                for r in (json.loads(line) for line in open(
                    batch_dir(self.root, "zh-ingest-auto")
                    / "texts.jsonl"))}
        self.assertEqual(rows["zh.txt"], ("zh", "detected"))
        self.assertEqual(rows["en.txt"], ("en", "detected"))


class TestZhAdjudicated(_TmpRoot):
    def test_zh_pairs_are_judged_under_zh(self):
        # Stage 3: the stage-2 named refusal is gone — zh
        # pairs are judged by the format-2 layer under the zh
        # surface, and the decision rows record it.
        b, d = self._batch("zh-adj", pin="zh",
                           status=BatchStatus.CANDIDATES_DONE)
        with open(d / "texts.jsonl", "w") as f:
            f.write(json.dumps(
                {"doc_id": "doc-zh", "text": ZH_JUDGED_DOC,
                 "source_path": "zh.txt", "language": "zh",
                 "language_source": "pinned"}) + "\n")
        cands = [
            {"doc_id": "doc-zh", "subject": "公司",
             "relation": "提供", "object": "服务",
             "quote": "公司提供服务",
             "method": "llm", "context": ""},
            {"doc_id": "doc-zh", "subject": "本合同",
             "relation": "规定了", "object": "条件",
             "quote": "本合同规定了供应商交付货物的条件。",
             "method": "llm", "context": ""},
        ]
        with open(d / "candidates.jsonl", "w") as f:
            for c in cands:
                f.write(json.dumps(c) + "\n")
        batch_run.stage_adjudicate(b, self.root, [], _fake_chat)
        rows = [json.loads(line) for line in
                open(d / "adjudication.jsonl")]
        self.assertEqual([r["surface_lang"] for r in rows],
                         ["zh", "zh"])
        # The attesting pair keeps; the pair whose object the
        # zh verdict does not name is vetoed by the format-2
        # layer — judged, not refused.
        self.assertEqual(rows[0]["decision"], "keep")
        self.assertEqual(rows[1]["decision"], "veto")
        self.assertEqual(rows[1]["enforcement"],
                         "quote_incomplete")
        self.assertIn("relation_unattested",
                      rows[1]["retype_failure"]["missing"])


class TestAbstainColumns(_TmpRoot):
    def _adjudicate_batch(self, batch_id, *, format2):
        b, d = self._batch(batch_id, format2=format2,
                           status=BatchStatus.CANDIDATES_DONE)
        with open(d / "texts.jsonl", "w") as f:
            f.write(json.dumps(
                {"doc_id": "doc-1", "text": MIXED_DOC,
                 "source_path": "doc.txt", "language": "en",
                 "language_source": "detected"}) + "\n")
        cands = [
            {"doc_id": "doc-1", "subject": "The company",
             "relation": "supplies", "object": "screws",
             "quote": "The company supplies screws "
                      "to the factory",
             "method": "llm", "context": ""},
            {"doc_id": "doc-1", "subject": "Mara Voss",
             "relation": "founded", "object": "Acme Corp",
             "quote": ABSTAIN_QUOTE,
             "method": "llm", "context": ""},
        ]
        with open(d / "candidates.jsonl", "w") as f:
            for c in cands:
                f.write(json.dumps(c) + "\n")
        batch_run.stage_adjudicate(b, self.root, [], _fake_chat)
        rows = [json.loads(line) for line in
                open(d / "adjudication.jsonl")]
        return b, d, rows

    def test_abstain_decision_row(self):
        b, d, rows = self._adjudicate_batch("abstain-adj",
                                            format2=True)
        self.assertEqual([r["decision"] for r in rows],
                         ["keep", "abstain"])
        row = rows[1]
        self.assertEqual(row["candidate_id"], "cand-1")
        self.assertIsNone(row["surface_lang"])
        self.assertIsNone(row["enforcement"])
        self.assertIsNone(row["retype_attempt"])
        self.assertIsNone(row["retype_failure"])
        self.assertEqual(row["r5_remedy"], "none")
        self.assertEqual(row["routing"],
                         {"status": "abstained",
                          "reason": "empty_evidence"})
        self.assertEqual(row["final_subject"], "Mara Voss")
        self.assertEqual(b.metrics["adjudication"]["abstain"], 1)
        self.assertEqual(b.metrics["adjudication"]["keep"], 1)
        survivors = [json.loads(line) for line in
                     open(d / "candidates_adjudicated.jsonl")]
        self.assertEqual(len(survivors), 1)
        self.assertEqual(survivors[0]["subject"], "The company")

    def test_freeze_without_format2_resolves_installed_set(self):
        _b, _d, rows = self._adjudicate_batch("legacy-adj",
                                              format2=False)
        # No format-2 set in the freeze: since stage 3 the
        # run resolves the installed format-2 set at run
        # start (the same two-source structure the format-1
        # set always had), so the same evidence-free pair
        # abstains here too — there is no legacy-routed run.
        self.assertEqual([r["decision"] for r in rows],
                         ["keep", "abstain"])
        self.assertIsNone(rows[1]["surface_lang"])

    def test_ship_gate_abstained_outcome(self):
        b, d = self._batch("abstain-gate",
                           status=BatchStatus.ROUTED)
        b.metrics["route"] = {"tier1": 2, "tier2": 0,
                              "dropped": 0}
        with open(d / "texts.jsonl", "w") as f:
            f.write(json.dumps(
                {"doc_id": "doc-1", "text": MIXED_DOC,
                 "source_path": "doc.txt", "language": "en",
                 "language_source": "detected"}) + "\n")
        rows = [
            {"doc_id": "doc-1", "subject": "The company",
             "relation": "supplies", "object": "screws",
             "quote": "The company supplies screws "
                      "to the factory",
             "method": "llm", "context": "", "p_true": 0.9,
             "tier": 1},
            {"doc_id": "doc-1", "subject": "Mara Voss",
             "relation": "founded", "object": "Acme Corp",
             "quote": ABSTAIN_QUOTE,
             "method": "llm", "context": "", "p_true": 0.9,
             "tier": 1},
        ]
        with open(d / "routed.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(d / "candidates.jsonl", "w") as f:
            for _ in rows:
                f.write(json.dumps({"doc_id": "doc-1"}) + "\n")
        batch_run.stage_ship_gate(b, self.root, [], _pass_chat)
        records = [json.loads(line) for line in
                   open(d / "verification_gate.jsonl")]
        self.assertEqual([r["outcome"] for r in records],
                         ["shipped", "abstained"])
        rec = records[1]
        self.assertIsNone(rec["surface_lang"])
        self.assertEqual(rec["rounds"], [])
        self.assertIsNone(rec["remedy"])
        self.assertIsNone(rec["excluded_class"])
        self.assertEqual(rec["routing"],
                         {"status": "abstained",
                          "reason": "empty_evidence"})
        self.assertEqual(b.metrics["ship_gate"]["abstained"], 1)
        self.assertEqual(b.metrics["accounting"], {
            "candidates": 2, "vetoed": 0, "abstained": 1,
            "review": 0, "dropped": 0, "shipped": 1,
            "excluded": 0})


if __name__ == "__main__":
    unittest.main()
