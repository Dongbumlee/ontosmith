"""The lang-es conformance corpus, scored by component.

The corpus (packs/lang-es/conformance_cases.jsonl) carries,
per case, a keep/veto expectation plus three component
labels: the cue (the polarity-bearing surface and its kind),
its scope relative to the candidate, and the candidate
proposition's polarity. The components are scored separately,
never as one pass number:

- cue coverage — every declared cue surface is present in
  the case's excerpt and declared in the pack inventory for
  its kind; the lexical-negator kind asserts the opposite
  (the surface is declared nowhere — the pack's stated
  position, record E-1). Hard assertions.
- routing — every case is judged under the es surface by
  the real per-pair selection for a Spanish document, the
  quotes carrying a Spanish-only discriminator character
  route to es even against an English document language,
  and every excerpt with volume detects as Spanish. Hard
  assertions.
- polarity outcome — the verdict the real gate path
  (quote_failure_class plus the extend_quote remedy, in the
  adjudication enforcement's own order) returns, against
  the expectation. Agreement is 102 of 111; the nine
  disagreements are the residue recorded at E-2, each with
  its cause named on the case — four undeclared
  stem-alternation classes, two stemming collisions, the
  no dudo que frame trap, the unquoted report complement,
  and the step-4 donor gap. The full-corpus test asserts
  the mismatch set is exactly the recorded residue, in
  both directions, so the record and the behaviour cannot
  drift apart silently.
"""
import json
import unittest
from pathlib import Path

from pipeline import adjudication as adj
from pipeline import language_surface as ls
from pipeline import profile_config as pc

ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = ROOT / "packs" / "lang-es" / "conformance_cases.jsonl"

CUE_KINDS = {"plain_negator", "concord_member",
             "concord_determiner", "denial_frame",
             "denial_verb", "expletive_frame", "licenser_frame",
             "conditional_marker", "modal_surface",
             "report_verb", "interrogative_span",
             "undeclared_lexical"}
SCOPES = {"candidate", "other_object", "other_subject",
          "embedded", "none"}
POLARITIES = {"positive", "negative", "unable", "denied",
              "unresolved"}

SEED_IDS = {
    "es-lex_exact", "es-lex_other_verb", "es-lex_other_object",
    "es-neg_false_positive", "es-neg_faithful",
    "es-neg_invented", "es-neg_nunca_false_positive",
    "es-neg_nunca_faithful", "es-neg_concord",
    "es-neg_concord_faithful", "es-formal_positive",
    "es-formal_negative_false_positive",
    "es-other_verb_negative", "es-other_verb_positive",
    "es-objects_positive", "es-objects_false_positive",
    "es-objects_faithful_negative", "es-companies_positive",
    "es-companies_false_positive",
    "es-companies_faithful_negative", "es-unrelated_negative",
    "es-no_solo_trap", "es-no_solo_trap_object2",
    "es-denial_positive", "es-denial_negative",
    "es-double_neg_positive_hold",
    "es-double_neg_negative_hold", "es-conflict_positive_hold",
    "es-conflict_negative_hold", "es-extension_false_positive",
    "es-extension_positive", "es-denial_truncated_quote",
}

# The recorded residue (conformance record E-2): the cases
# whose gate verdict disagrees with the expectation, each
# with its cause named on the case. Asserted exactly, in
# both directions.
RESIDUE_IDS = {
    # Undeclared stem-alternation classes (the stage-6
    # class decision, the coverage audit's G3 ruling).
    "es2-form_contar_preterite", "es2-form_pedir_imperfect",
    "es2-form_strong_preterite",
    "es2-form_irregular_participle",
    # Stemming collisions: desinence-final names defeat the
    # different-subject reading.
    "es-companies_faithful_negative",
    "es2-prodrop_other_subject_collision",
    # A sentence-unit denial frame cannot scope a negator
    # preceding its head; no anti-frame mechanism exists.
    "es2-denial_no_dudo_trap",
    # The report exclusion reads quoted spans only; the
    # design's step 3 speaks of report complements.
    "es2-embedding_report_unquoted",
    # Step 4's donor pool must name the candidate's object;
    # the design donates from any coordinated sibling under
    # the same subject.
    "es-no_solo_trap_object2",
}


def _load_cases() -> list[dict]:
    return [json.loads(line) for line in
            CASES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()]


class _Corpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = _load_cases()
        cls.surfaces = pc.resolved_language_surfaces(ROOT)
        cls.es = cls.surfaces["es"]
        cls.en = cls.surfaces["en"]

    def _gate_verdict(self, case: dict) -> str:
        """The real gate path: the R5 audit, then the
        extend_quote remedy on the failures it addresses,
        with the full check re-run on the widened span — the
        adjudication enforcement's own order. The corpus's
        documents are Spanish, so per-pair selection runs
        with the document language the pipeline state would
        carry for them."""
        quote = case.get("quote", case["excerpt"])
        surface = ls.surface_for_pair(
            quote, "es", self.surfaces)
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
            ls.comparison_norm(case["relation"], self.es),
            self.es)
        qtoks = set(ls.tokenize(
            ls.comparison_norm(quote, self.es), self.es))
        content = [t for t in rtoks
                   if t not in self.es.stopwords]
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

    def test_residue_cases_carry_their_cause(self):
        for case in self.cases:
            if case["id"] in RESIDUE_IDS:
                self.assertIn("Residue", case.get("note", ""),
                              case["id"])


class TestCueCoverage(_Corpus):
    def _declared(self, kind: str) -> set[str]:
        es = self.es
        if kind == "plain_negator":
            return {n.surface for n in es.negators
                    if n.form == "token" and n.surface
                    and not n.concord_group}
        if kind == "concord_member":
            return {n.surface for n in es.negators
                    if n.form == "token" and n.surface
                    and n.concord_group}
        if kind == "concord_determiner":
            return {form for n in es.negators
                    for form in n.paradigm}
        if kind == "denial_frame":
            return {f.surface for f in es.denial_frames
                    if f.kind == "surface" and f.surface}
        if kind == "denial_verb":
            return {f.surface for f in es.denial_frames
                    if f.kind == "verb" and f.surface}
        if kind == "expletive_frame":
            return {e.negator for e in es.lookalikes}
        if kind == "licenser_frame":
            return set(es.licenser_frames)
        if kind == "conditional_marker":
            return {m.surface for m in es.conditional_markers}
        if kind == "modal_surface":
            return {m.surface for m in es.modal_surfaces}
        if kind == "report_verb":
            return set(es.report_verbs)
        if kind == "interrogative_span":
            return {pair[0] for pair in es.interrogative_pairs}
        raise AssertionError(kind)

    def _all_declared(self) -> set[str]:
        out: set[str] = set()
        for kind in CUE_KINDS - {"undeclared_lexical"}:
            out |= self._declared(kind)
        return out

    def test_every_cue_surface_is_present_and_declared(self):
        failures = []
        for case in self.cases:
            if case["cue"] is None:
                continue
            kind = case["cue"]["kind"]
            norm = ls.comparison_norm(case["excerpt"], self.es)
            for surface in case["cue"]["surfaces"]:
                if ls.comparison_norm(surface, self.es) \
                        not in norm:
                    failures.append(
                        (case["id"], "absent", surface))
                if kind == "undeclared_lexical":
                    # The stated position: the surface is a
                    # cue nowhere in the pack.
                    if surface in self._all_declared():
                        failures.append(
                            (case["id"], "declared", surface))
                elif surface not in self._declared(kind):
                    failures.append(
                        (case["id"], "undeclared", surface))
        self.assertEqual(failures, [])


class TestRouting(_Corpus):
    def test_every_case_is_judged_under_spanish(self):
        for case in self.cases:
            quote = case.get("quote", case["excerpt"])
            surface = ls.surface_for_pair(
                quote, "es", self.surfaces)
            self.assertEqual(surface.lang, "es", case["id"])

    def test_discriminator_quotes_route_from_english(self):
        # A quote carrying a character attested for Spanish
        # alone, at signal volume, singles es out against
        # an English document language.
        unique = ls._unique_chars(
            tuple(self.surfaces.values()))["es"]
        checked = 0
        for case in self.cases:
            quote = case.get("quote", case["excerpt"])
            if len(ls.tokenize(quote, self.es)) < 8:
                continue
            if not unique & set(quote):
                continue
            checked += 1
            surface = ls.surface_for_pair(
                quote, "en", self.surfaces)
            self.assertEqual(surface.lang, "es", case["id"])
        self.assertGreaterEqual(checked, 45)

    def test_detection_on_volume_excerpts(self):
        checked = 0
        for case in self.cases:
            if len(ls.tokenize(case["excerpt"], self.es)) < 10:
                continue
            checked += 1
            outcome = ls.detect_language(
                case["excerpt"], list(self.surfaces.values()))
            self.assertEqual(outcome.lang, "es", case["id"])
            self.assertFalse(outcome.defaulted, case["id"])
        self.assertGreaterEqual(checked, 28)


class TestPolarityOutcome(_Corpus):
    def test_encoding_cases_pass_today(self):
        # The comparison pipeline (NFC composition, closed
        # expansions) is live mechanism: the encoding family
        # passes through the gate path now.
        for case in self.cases:
            if case["category"] != "encoding":
                continue
            self.assertEqual(self._gate_verdict(case),
                             case["expected"], case["id"])

    def test_uncontained_relations_veto_today(self):
        for case in self.cases:
            if case["expected"] == "veto" \
                    and "quote" not in case \
                    and case["id"] not in RESIDUE_IDS \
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

    def test_full_corpus_agreement_modulo_the_record(self):
        # 102 of 111 agree; the mismatch set is exactly the
        # residue recorded at E-2 — a regression, a closed
        # residue, or an expectation edited without the
        # behaviour all fail this assertion, so the record
        # and the behaviour cannot drift apart silently.
        mismatches = {
            case["id"] for case in self.cases
            if self._gate_verdict(case) != case["expected"]}
        self.assertEqual(mismatches, RESIDUE_IDS)


if __name__ == "__main__":
    unittest.main()
