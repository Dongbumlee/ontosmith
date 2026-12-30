"""O-44 stage 3: the deterministic layer judges by format-2.

What is pinned here:

- the failure-class vocabulary of the format-2 layer
  (stage-1 decision 2): UNATTESTED maps to
  relation_unattested, a REFUSED verdict takes the new
  relation_refused class, truncated_quote survives as the
  verbatim pre-check, and subject_not_named /
  object_overreach no longer exist as production classes;
- the garbled translations (stage-1 decision 3): a relation
  that builds no format-2 candidate is recorded exactly as
  the legacy garbled arm recorded it at each entry point —
  garbled_relation_keep at keep, an unbuildable conversion
  attempt at veto, a failed validation at correction, and
  relation_unattested at the ship-gate audit;
- the doc-subject exemption at the candidate-construction
  site: a clause-slot candidate is judged on its object's
  naming alone;
- the abstain row's authorship: adjudicate_candidates
  writes it (stage-1 decision 1), with no chat call spent
  on the abstained pair;
- zh pairs judged by the format-2 layer directly.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from pipeline import adjudication as adj
from pipeline import profile_config as pc

ROOT = Path(__file__).resolve().parent.parent
SURFACES = pc.resolved_language_surfaces_format2(ROOT)
EN = SURFACES["en"]
ZH = SURFACES["zh"]

TEXT = ("The company supplies screws to the factory. "
        "The company delivers machines to the factory.")


def _cand(**kw):
    c = {"doc_id": "doc-1", "subject": "The company",
         "relation": "supplies", "object": "screws",
         "quote": "The company supplies screws to the factory",
         "method": "llm", "context": ""}
    c.update(kw)
    return c


class TestFailureClassVocabulary(unittest.TestCase):
    def test_refused_verdict_takes_relation_refused(self):
        # The quote negates the relation: the format-2
        # verdict refuses the affirmative candidate, and the
        # class is the new relation_refused — not a veto of
        # the unattested kind.
        negated = "The company does not supply screws " \
                  "to the factory"
        cls = adj._pair_failure_class(
            negated, "The company", "supplies", "screws",
            TEXT + " " + negated, surface=EN)
        self.assertEqual(cls, "relation_refused")

    def test_refused_keep_is_vetoed_with_the_new_class(self):
        negated = "The company does not supply screws " \
                  "to the factory"
        row = adj.enforce_decision(
            {"decision": "keep", "clause": None,
             "reason": "ok", "r5_remedy": "none"},
            _cand(quote=negated), "cand-0",
            TEXT + " " + negated, surface=EN)
        self.assertEqual(row["decision"], "veto")
        self.assertEqual(row["enforcement"], "quote_incomplete")
        self.assertIn("relation_refused",
                      row["retype_failure"]["missing"])

    def test_truncated_quote_survives_as_verbatim_precheck(self):
        cls = adj._pair_failure_class(
            "The company supplies screws to Boston",
            "The company", "supplies", "screws", TEXT,
            surface=EN)
        self.assertEqual(cls, "truncated_quote")

    def test_unnamed_endpoints_are_unattested_not_named_classes(self):
        # subject_not_named and object_overreach are gone:
        # an endpoint the quote does not name falls under
        # the verdict's unattested class.
        cls = adj._pair_failure_class(
            "The company supplies screws to the factory",
            "The company", "supplies", "bolts", TEXT,
            surface=EN)
        self.assertEqual(cls, "relation_unattested")


class TestGarbledTranslations(unittest.TestCase):
    def test_keep_with_unbuildable_relation_is_garbled_veto(self):
        row = adj.enforce_decision(
            {"decision": "keep", "clause": None,
             "reason": "ok", "r5_remedy": "none"},
            _cand(relation="is"), "cand-0", TEXT, surface=EN)
        self.assertEqual(row["decision"], "veto")
        self.assertEqual(row["enforcement"],
                         "garbled_relation_keep")

    def test_veto_with_unbuildable_attempt_does_not_convert(self):
        row = adj.enforce_decision(
            {"decision": "veto", "clause": 1, "reason": "bad",
             "retype_attempt": {
                 "subject": "The company", "relation": "is",
                 "object": "screws"},
             "retype_failure": {"clause": 1, "missing": "n/a"}},
            _cand(), "cand-0", TEXT, surface=EN)
        self.assertEqual(row["decision"], "veto")
        self.assertIsNone(row["enforcement"])

    def test_audit_records_unbuildable_as_unattested(self):
        # The ship-gate asymmetry, kept: the deterministic
        # audit of a row whose relation builds no candidate
        # records relation_unattested.
        row = {"doc_id": "doc-1", "subject": "The company",
               "relation": "is", "object": "screws",
               "quote": "The company supplies screws "
                        "to the factory",
               "method": "llm"}
        ok, cls, verdict, _cost = adj._audit_once(
            lambda prompt, model=None: ("{}", 0.0), row, TEXT,
            surface=EN)
        self.assertFalse(ok)
        self.assertEqual(cls, "relation_unattested")
        self.assertIsNone(verdict)

    def test_correction_with_unbuildable_relation_fails(self):
        verdict = {"verdict": "fail",
                   "failure_class": "relation_unattested",
                   "reason": "wrong relation",
                   "corrected": {
                       "subject": "The company",
                       "relation": "is",
                       "object": "screws",
                       "quote": "The company supplies screws "
                                "to the factory"}}
        row = {"doc_id": "doc-1", "subject": "The company",
               "relation": "delivers", "object": "screws",
               "quote": "The company supplies screws "
                        "to the factory",
               "method": "llm"}
        self.assertIsNone(adj._validated_correction(
            verdict, row, TEXT, surface=EN))


class TestDocSubjectExemption(unittest.TestCase):
    def test_clause_slot_judged_on_object_naming_alone(self):
        # The category label builds no candidate; the
        # exemption at the construction site judges the pair
        # on the quote naming its object.
        self.assertIsNone(adj._pair_failure_class(
            "The company supplies screws to the factory",
            "contract.txt", "Supply Object", "screws", TEXT,
            doc_subject=True, surface=EN))
        self.assertEqual(adj._pair_failure_class(
            "The company supplies screws to the factory",
            "contract.txt", "Supply Object", "machines", TEXT,
            doc_subject=True, surface=EN),
            "relation_unattested")


class TestAbstainRowAuthorship(unittest.TestCase):
    def test_adjudicate_candidates_writes_the_abstain_row(self):
        from pipeline.format2_surface import RoutingOutcome
        calls = []

        def chat(prompt, model=None):
            calls.append(prompt)
            return json.dumps([{
                "candidate_id": "cand-1", "decision": "keep",
                "clause": None, "reason": "ok",
                "r5_remedy": "none"}]), 0.0

        def resolver(candidate, quote):
            if candidate.get("object") == "bolts":
                return None, RoutingOutcome(
                    status="abstained", surface=None,
                    reason="empty_evidence")
            return EN, RoutingOutcome(
                status="routed", surface=EN, reason="script")

        cands = [_cand(object="bolts"), _cand()]
        rows, survivors, _cost = adj.adjudicate_candidates(
            chat, cands, {"doc-1": TEXT},
            surface_resolver=resolver)
        self.assertEqual([r["decision"] for r in rows],
                         ["abstain", "keep"])
        row = rows[0]
        self.assertEqual(row["candidate_id"], "cand-0")
        self.assertIsNone(row["surface_lang"])
        self.assertIsNone(row["enforcement"])
        self.assertIsNone(row["retype_attempt"])
        self.assertIsNone(row["retype_failure"])
        self.assertEqual(row["routing"],
                         {"status": "abstained",
                          "reason": "empty_evidence"})
        self.assertEqual(len(survivors), 1)
        # The abstained pair spent no chat call: the one call
        # carried only the judged candidate.
        self.assertEqual(len(calls), 1)
        self.assertNotIn("cand-0", calls[0])


class TestZhPairVerdict(unittest.TestCase):
    def test_zh_attested_pair_passes(self):
        self.assertIsNone(adj._pair_failure_class(
            "公司提供服务", "公司", "提供", "服务",
            "公司提供服务", surface=ZH))

    def test_zh_unattested_pair_takes_the_class(self):
        self.assertEqual(adj._pair_failure_class(
            "公司提供服务", "公司", "提供", "货物",
            "公司提供服务", surface=ZH),
            "relation_unattested")


if __name__ == "__main__":
    unittest.main()
