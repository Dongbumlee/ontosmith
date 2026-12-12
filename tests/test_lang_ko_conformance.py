"""The lang-ko conformance corpus, scored by component.

The corpus (packs/lang-ko/conformance_cases.jsonl) carries,
per case, a keep/veto expectation plus three component
labels: the cue (the polarity-bearing surface and its kind),
its scope relative to the candidate, and the candidate
proposition's polarity. The components are scored separately,
never as one pass number:

- cue coverage — every declared cue surface is present in
  the case's excerpt and declared in the pack inventory for
  its kind. This scores the authored data; it is a hard
  assertion.
- routing — every case's quote is routed to the ko surface
  by the real per-pair selection, and every excerpt with
  enough Hangul volume detects as Korean. Hard assertions.
- polarity outcome — the verdict the real gate path
  (quote_failure_class plus the extend_quote remedy, in the
  adjudication enforcement's own order) returns, against
  the expectation. The gate path consumes the pack's
  scoped-polarity data through the §1.3 mechanism, and the
  full-corpus agreement test asserts agreement everywhere
  except the holds recorded in the pack's conformance
  record (K-4) — asserted exactly, in both directions, so
  the record cannot drift from the behaviour silently.
"""
import itertools
import json
import re
import unittest
from pathlib import Path

from pipeline import adjudication as adj
from pipeline import language_surface as ls
from pipeline import profile_config as pc

ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = ROOT / "packs" / "lang-ko" / "conformance_cases.jsonl"

CUE_KINDS = {"short_negator", "long_frame", "formal_frame",
             "prohibition_frame", "inability_frame",
             "progressive_frame", "copula_negation",
             "denial_frame", "denial_verb", "npi", "quantifier"}
SCOPES = {"candidate", "other_object", "other_subject",
          "embedded", "none"}
POLARITIES = {"positive", "negative", "unable", "denied",
              "unresolved"}

SEED_IDS = {
    "ko-lex_exact", "ko-lex_other_verb", "ko-lex_other_object",
    "ko-an_false_positive", "ko-an_faithful_negative",
    "ko-an_invented_negative", "ko-mot_false_positive",
    "ko-mot_faithful_negative", "ko-mot_invented_negative",
    "ko-long_an_false_positive", "ko-long_an_faithful_negative",
    "ko-long_an_invented_negative",
    "ko-long_mot_false_positive",
    "ko-long_mot_faithful_negative",
    "ko-long_mot_invented_negative", "ko-an_not_mot",
    "ko-mot_not_an", "ko-polite_positive",
    "ko-polite_long_negative", "ko-polite_false_positive",
    "ko-other_verb_negative", "ko-other_verb_positive",
    "ko-objects_positive", "ko-objects_false_positive",
    "ko-objects_faithful_negative", "ko-companies_positive",
    "ko-companies_false_positive",
    "ko-companies_faithful_negative",
    "ko-companies_clause_positive",
    "ko-companies_clause_false_positive",
    "ko-unrelated_clear_positive",
    "ko-unrelated_clause_positive", "ko-safe_adverb",
    "ko-place_an", "ko-place_an_separated",
    "ko-denied_report_positive", "ko-denied_report_negative",
    "ko-denied_report_no_opposite_invention",
    "ko-double_neg_positive_hold", "ko-double_neg_negative_hold",
    "ko-conflict_positive_hold", "ko-conflict_negative_hold",
    "ko-extension_false_positive", "ko-extension_positive",
    "ko-denied_report_truncated_quote",
    "ko-denied_report_closed_quote",
    "ko-positive_quote_hides_conflict",
    "ko-negative_quote_hides_conflict",
    "ko-mixed_partial_attestation",
}


def _load_cases() -> list[dict]:
    return [json.loads(line) for line in
            CASES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _denial_expanded(surface: ls.Surface) -> set[str]:
    out: set[str] = set()
    for frame in surface.denial_frames:
        if frame.kind in ("surface", "verb"):
            out.add(frame.surface or "")
        elif frame.kind == "template":
            alts = dict(frame.alternatives)
            order = re.findall(r"\{(\w+)\}", frame.template or "")
            for combo in itertools.product(
                    *(alts[name] for name in order)):
                text = frame.template or ""
                for name, value in zip(order, combo,
                                       strict=True):
                    text = text.replace(
                        "{" + name + "}", value, 1)
                out.add(text)
    return out


class _Corpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = _load_cases()
        cls.surfaces = pc.resolved_language_surfaces(ROOT)
        cls.ko = cls.surfaces["ko"]
        cls.en = cls.surfaces["en"]

    def _gate_verdict(self, case: dict) -> str:
        """The real gate path: the R5 audit, then the
        extend_quote remedy on the failures it addresses,
        with the full check re-run on the widened span — the
        adjudication enforcement's own order."""
        quote = case.get("quote", case["excerpt"])
        surface = ls.surface_for_pair(
            quote, "en", self.surfaces)
        cls = adj.quote_failure_class(
            quote, case["subject"], case["relation"],
            case["object"], case["excerpt"], surface=surface)
        if cls in ("subject_not_named", "object_overreach",
                   "truncated_quote"):
            span = adj.find_extending_span(
                case["excerpt"], quote, case["subject"],
                case["object"], surface=surface)
            if span is not None:
                cls = adj.quote_failure_class(
                    span, case["subject"], case["relation"],
                    case["object"], case["excerpt"],
                    surface=surface)
        return "keep" if cls is None else "veto"

    def _verbatim_contained(self, case: dict) -> bool:
        quote = case.get("quote", case["excerpt"])
        rtoks = ls.tokenize(
            ls.comparison_norm(case["relation"], self.ko),
            self.ko)
        qtoks = set(ls.tokenize(
            ls.comparison_norm(quote, self.ko), self.ko))
        content = [t for t in rtoks
                   if t not in self.ko.stopwords]
        return bool(content) and all(t in qtoks for t in content)


class TestCorpusShape(_Corpus):
    def test_ids_unique_and_seed_retained(self):
        ids = [c["id"] for c in self.cases]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(SEED_IDS.issubset(set(ids)))

    def test_component_labels_are_in_vocabulary(self):
        for case in self.cases:
            self.assertIn(case["expected"], ("keep", "veto"))
            self.assertIn(case["scope"], SCOPES)
            self.assertIn(case["polarity"], POLARITIES)
            if case["cue"] is not None:
                self.assertIn(case["cue"]["kind"], CUE_KINDS)
                self.assertTrue(case["cue"]["surfaces"])


class TestCueCoverage(_Corpus):
    def _declared(self, kind: str) -> set[str]:
        ko = self.ko
        if kind == "short_negator":
            return {n.surface for n in ko.negators
                    if n.form == "token" and n.surface}
        if kind in ("long_frame", "formal_frame",
                    "prohibition_frame"):
            out = {"하지", "지"}
            for n in ko.negators:
                if n.form == "frame":
                    out.update(n.negators)
            return out
        if kind == "inability_frame":
            return {"수", "없"}
        if kind == "progressive_frame":
            return {"고 있지", "않", "아니"}
        if kind == "copula_negation":
            copula = next(e for e in ko.predicate_forms
                          if e.form == "copula")
            return {copula.negative}
        if kind == "denial_frame":
            return _denial_expanded(ko)
        if kind == "denial_verb":
            return {f.surface for f in ko.denial_frames
                    if f.kind == "verb" and f.surface}
        if kind == "npi":
            return set(ko.npi_surfaces)
        if kind == "quantifier":
            return set(ko.quantifier_holds)
        raise AssertionError(kind)

    def test_every_cue_surface_is_present_and_declared(self):
        failures = []
        for case in self.cases:
            if case["cue"] is None:
                continue
            norm = ls.comparison_norm(case["excerpt"], self.ko)
            declared = self._declared(case["cue"]["kind"])
            for surface in case["cue"]["surfaces"]:
                if ls.comparison_norm(surface, self.ko) \
                        not in norm:
                    failures.append(
                        (case["id"], "absent", surface))
                if surface not in declared:
                    failures.append(
                        (case["id"], "undeclared", surface))
        self.assertEqual(failures, [])


class TestRouting(_Corpus):
    def test_every_case_routes_to_korean(self):
        for case in self.cases:
            quote = case.get("quote", case["excerpt"])
            surface = ls.surface_for_pair(
                quote, "en", self.surfaces)
            self.assertEqual(surface.lang, "ko", case["id"])

    def test_detection_on_volume_excerpts(self):
        checked = 0
        for case in self.cases:
            hangul = sum(1 for ch in case["excerpt"]
                         if "가" <= ch <= "힣")
            if hangul < 8:
                continue
            checked += 1
            outcome = ls.detect_language(
                case["excerpt"], [self.en, self.ko])
            self.assertEqual(outcome.lang, "ko", case["id"])
            self.assertFalse(outcome.defaulted, case["id"])
        self.assertGreaterEqual(checked, 120)


class TestPolarityOutcome(_Corpus):
    def test_encoding_cases_pass_today(self):
        # The comparison pipeline (NFC composition, the jamo
        # patch, closed expansions) is live mechanism: the
        # encoding family passes through the gate path now.
        for case in self.cases:
            if case["category"] != "encoding":
                continue
            self.assertEqual(self._gate_verdict(case),
                             case["expected"], case["id"])

    def test_uncontained_relations_veto_today(self):
        # A veto-expected case whose relation is not even
        # containment-attested is decided by the live path.
        # Cases carrying a distinct quote are excluded: the
        # extend_quote remedy can widen those into a span
        # whose containment differs.
        for case in self.cases:
            if case["expected"] == "veto" \
                    and "quote" not in case \
                    and not self._verbatim_contained(case):
                self.assertEqual(self._gate_verdict(case),
                                 "veto", case["id"])

    def test_verbatim_uncued_keeps_pass_today(self):
        for case in self.cases:
            if case["expected"] == "keep" \
                    and case["cue"] is None \
                    and case["scope"] == "none" \
                    and self._verbatim_contained(case):
                self.assertEqual(self._gate_verdict(case),
                                 "keep", case["id"])

    def test_full_corpus_agreement(self):
        # The §1.3 consumer has landed: the gate path runs
        # the mechanism over the pack's data, and the corpus
        # agrees in full except the seven holds recorded
        # with their causes in the pack's conformance record
        # (K-4) — cases that turn on data or scope the
        # frozen design does not declare, or on an
        # expectation the frozen design's text supersedes.
        # The assertion is exact in both directions: a new
        # disagreement fails it, and a recorded hold that
        # starts passing fails it too, so the record and
        # the behaviour cannot drift apart silently.
        holds = {
            # The step-8 containing-sentence narrowing
            # against the seed matrix's wider rule.
            "ko-positive_quote_hides_conflict",
            "ko-negative_quote_hides_conflict",
            # The pinned ㄹ-drop limitation.
            "ko2-native_make_adnominal",
            # Past-tense triggers the declared classes do
            # not carry.
            "ko2-native_help_past",
            "ko2-native_mor_past",
            # The step-3 embedding classes the artefact
            # schema has no field to declare.
            "ko2-emb_conditional",
            "ko2-emb_quotation_neutral",
        }
        mismatches = {
            case["id"] for case in self.cases
            if self._gate_verdict(case) != case["expected"]}
        self.assertEqual(mismatches, holds)


if __name__ == "__main__":
    unittest.main()
