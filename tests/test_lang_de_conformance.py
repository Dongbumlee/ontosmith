"""The lang-de conformance corpus, scored by component.

The corpus (packs/lang-de/conformance_cases.jsonl) carries,
per case, a keep/veto expectation plus three component
labels: the cue (the polarity-bearing surface and its kind),
its scope relative to the candidate, and the candidate
proposition's polarity. The components are scored separately,
never as one pass number:

- cue coverage — every declared cue surface is present in
  the case's excerpt and declared in the pack inventory for
  its kind; the lexical-negator kind asserts the opposite
  (the surface is declared nowhere — the pack's stated
  position, record D-1). Hard assertions.
- routing — every case is judged under the de surface by
  the real per-pair selection for a German document, the
  quotes carrying a German-only discriminator character
  route to de even against an English document language,
  and every excerpt with volume detects as German. Hard
  assertions.
- polarity outcome — the verdict the real gate path
  (quote_failure_class plus the extend_quote remedy, in the
  adjudication enforcement's own order) returns, against
  the expectation. Agreement is 86 of 101; the fifteen
  disagreements are the residue recorded at D-1, each with
  its cause named on the case — the determiner-in-relation
  gap, the clause-final/Mittelfeld negator boundary, the
  determiner scan's scope overreach, phantom stem forms,
  the lone-close frame reading, and the verb-form reach
  classes stage 6 enumerates. The full-corpus test asserts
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
CASES_PATH = ROOT / "packs" / "lang-de" / "conformance_cases.jsonl"

CUE_KINDS = {"plain_negator", "determiner_paradigm",
             "paired_frame", "denial_frame", "denial_verb",
             "lookalike_frame", "conditional_marker",
             "modal_surface", "report_verb",
             "undeclared_lexical"}
SCOPES = {"candidate", "other_object", "other_subject",
          "embedded", "none"}
POLARITIES = {"positive", "negative", "denied",
              "unresolved"}

SEED_IDS = {
    "de-lex_exact", "de-lex_other_verb", "de-lex_other_object",
    "de-neg_kein_false_positive", "de-neg_kein_faithful",
    "de-neg_kein_invented", "de-neg_nicht_false_positive",
    "de-neg_nicht_faithful", "de-neg_niemals_false_positive",
    "de-subordinate_verbfinal", "de-separable_verb",
    "de-objects_positive", "de-objects_false_positive",
    "de-objects_faithful_negative", "de-companies_positive",
    "de-companies_false_positive",
    "de-companies_faithful_negative", "de-unrelated_negative",
    "de-nicht_nur_trap", "de-nicht_nur_trap_object2",
    "de-denial_positive", "de-denial_negative",
    "de-double_neg_positive_hold",
    "de-double_neg_negative_hold", "de-conflict_positive_hold",
    "de-conflict_negative_hold", "de-extension_false_positive",
    "de-extension_positive", "de-denial_truncated_quote",
    "de-umlaut_token",
}

# The recorded residue (conformance record D-1): the cases
# whose gate verdict disagrees with the expectation, each
# with its cause named on the case. Asserted exactly, in
# both directions.
RESIDUE_IDS = {
    # The determiner-in-relation gap: a relation spelled
    # with the determiner inside it gets no requested
    # polarity, and the clause-side negated endpoint then
    # refuses the faithful candidate.
    "de-neg_kein_faithful", "de-objects_faithful_negative",
    "de-companies_faithful_negative",
    # The clause-final / Mittelfeld negator boundary: the
    # negator stands after the definite object or before
    # the object phrase, where the adjacency binding forms
    # no occurrence.
    "de-neg_nicht_false_positive",
    "de-neg_niemals_false_positive", "de-nicht_mehr_residue",
    "de-noch_nicht_residue",
    "de-subordinate_negated_faithful_residue",
    # The determiner scan binds the first form token after
    # the determiner, across the noun it actually scopes.
    "de-keinem_dative_residue",
    # Phantom stem forms and the constituent scan: the
    # subject token enumerates as a verb form; the endpoint
    # constituent scan does not consult the lookalike
    # cancellation set.
    "de-companies_positive", "de-nicht_nur_trap",
    # The lone-close frame reading: bare noch (still) is
    # read as a split weder…noch close.
    "de-noch_still_residue",
    # Verb-form reach: ablaut preterites and ge- participles
    # are not forms of the finite stem (the stage-6
    # alternation decision).
    "de-strong_preterite_residue",
    "de-perfect_finite_residue", "de-passive_finite_residue",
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
        cls.de = cls.surfaces["de"]
        cls.en = cls.surfaces["en"]

    def _gate_verdict(self, case: dict) -> str:
        """The real gate path: the R5 audit, then the
        extend_quote remedy on the failures it addresses,
        with the full check re-run on the widened span — the
        adjudication enforcement's own order. The corpus's
        documents are German, so per-pair selection runs
        with the document language the pipeline state would
        carry for them."""
        quote = case.get("quote", case["excerpt"])
        surface = ls.surface_for_pair(
            quote, "de", self.surfaces)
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
            ls.comparison_norm(case["relation"], self.de),
            self.de)
        qtoks = set(ls.tokenize(
            ls.comparison_norm(quote, self.de), self.de))
        content = [t for t in rtoks
                   if t not in self.de.stopwords]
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
        de = self.de
        if kind == "plain_negator":
            return {n.surface for n in de.negators
                    if n.form == "token" and n.surface
                    and not n.concord_group}
        if kind == "determiner_paradigm":
            return {form for n in de.negators
                    for form in n.paradigm}
        if kind == "paired_frame":
            return {side for f in de.paired_frames
                    for side in (f.open, f.close)}
        if kind == "denial_frame":
            return {f.surface for f in de.denial_frames
                    if f.kind == "surface" and f.surface}
        if kind == "denial_verb":
            return {f.surface for f in de.denial_frames
                    if f.kind == "verb" and f.surface}
        if kind == "lookalike_frame":
            return {e.negator for e in de.lookalikes}
        if kind == "conditional_marker":
            return {m.surface for m in de.conditional_markers}
        if kind == "modal_surface":
            return {m.surface for m in de.modal_surfaces}
        if kind == "report_verb":
            return set(de.report_verbs)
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
            norm = ls.comparison_norm(case["excerpt"], self.de)
            etoks = ls.tokenize(norm, self.de)
            for surface in case["cue"]["surfaces"]:
                # Presence is containment in the comparison
                # norm, or token-sequence containment: the
                # frames are declared in token form (the
                # comma before dass is punctuation, not a
                # token), so a frame spanning the comma is
                # present as a token sequence.
                snorm = ls.comparison_norm(surface, self.de)
                stoks = ls.tokenize(snorm, self.de)
                present = snorm in norm or (bool(stoks) and
                    any(etoks[i:i + len(stoks)] == stoks
                        for i in range(
                            len(etoks) - len(stoks) + 1)))
                if not present:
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
    def test_every_case_is_judged_under_german(self):
        for case in self.cases:
            quote = case.get("quote", case["excerpt"])
            surface = ls.surface_for_pair(
                quote, "de", self.surfaces)
            self.assertEqual(surface.lang, "de", case["id"])

    def test_discriminator_quotes_route_from_english(self):
        # A quote carrying a character attested for German
        # alone, at signal volume, singles de out against
        # an English document language.
        unique = ls._unique_chars(
            tuple(self.surfaces.values()))["de"]
        checked = 0
        for case in self.cases:
            quote = case.get("quote", case["excerpt"])
            if len(ls.tokenize(quote, self.de)) < 8:
                continue
            if not unique & set(quote):
                continue
            checked += 1
            surface = ls.surface_for_pair(
                quote, "en", self.surfaces)
            self.assertEqual(surface.lang, "de", case["id"])
        self.assertGreaterEqual(checked, 15)

    def test_detection_on_volume_excerpts(self):
        checked = 0
        for case in self.cases:
            if len(ls.tokenize(case["excerpt"], self.de)) < 10:
                continue
            checked += 1
            outcome = ls.detect_language(
                case["excerpt"], list(self.surfaces.values()))
            self.assertEqual(outcome.lang, "de", case["id"])
            self.assertFalse(outcome.defaulted, case["id"])
        self.assertGreaterEqual(checked, 4)


class TestPolarityOutcome(_Corpus):
    def test_encoding_cases_pass_today(self):
        # The comparison pipeline (NFC composition, closed
        # expansions, no-fold spelling positions) is live
        # mechanism: the encoding family passes through the
        # gate path now.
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
        # 86 of 101 agree; the mismatch set is exactly the
        # residue recorded at D-1 — a regression, a closed
        # residue, or an expectation edited without the
        # behaviour all fail this assertion, so the record
        # and the behaviour cannot drift apart silently.
        mismatches = {
            case["id"] for case in self.cases
            if self._gate_verdict(case) != case["expected"]}
        self.assertEqual(mismatches, RESIDUE_IDS)


if __name__ == "__main__":
    unittest.main()
