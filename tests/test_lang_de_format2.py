"""The lang-de format-2 surface: the German pack's
migration to the reading model.

The pack ships its format-2 surface as a second pinned
artefact beside the format-1 surface. These tests pin:

- loading — the surface resolves through the pack
  machinery, and the installed format-2 candidate set is
  the whole set the router consumes (all four packs have
  migrated, so the set is the four, presented whole);
- routing — against competing views of the other packs
  built from their shipped detection data and their audit
  sheets' routing declarations, a German quote routes to
  de and an evidence-free quote abstains (the D4 rule: no
  document-language fallback);
- the conformance corpus under the new mechanism — the
  101 shipped cases judged by the template core, with the
  verdict changes against the legacy mechanism recorded
  in the migration's gate record. Agreement with the
  corpus expectations is total: the one case whose stage-5
  expectation the redesign's compound ruling superseded
  (endpoint naming is lemma- or citation-based; a
  compound-internal partial match is not attestation) had
  its expectation corrected in the release's corpus
  record (F-2), on the format-2 side of the corpus;
- the R1 probe families the census could not size:
  constituent negation without a rescue for the negated
  constituent, and the crossed separable complex;
- the noun-phrase agreement minimal pair the pack's
  constraint record names;
- governed complements beside conditionals: a report or
  denial conversion over a *dass* complement is not
  downgraded by a conditional standing in the same
  sentence, and a complement inside a conditional
  antecedent is refused by its governor's conversion;
- the interrogative mark: the pack declares the question
  mark as token material and as the interrogative
  construction's carrier, so a question holds; verb-first
  order without the mark carries no force and is not
  caught;
- the cross-segment own-subject guard on the donor path:
  where the judged predicate complex is inherited from
  an earlier segment, a home segment carrying its own
  overt subject — before its own verb, or, in the
  gapping shape, with no verb of its own — refuses the
  candidate as another subject's, while a subjectless
  coordinated segment still inherits.
"""
import json
import unittest
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "packs" / "lang" / "lang-de"
CASES_PATH = PACK_DIR / "conformance_cases.jsonl"

# The corpus cases whose expectation the redesign
# supersedes, with the verdict the new mechanism returns.
# One case: de-compound_substring_keep — its stage-5
# expectation records the legacy mechanism's tolerance
# (substring endpoint naming inside compounds); the
# redesign's naming rule (design §1.6) is token-boundary:
# a compound-internal partial match is not attestation,
# so the case's object is not named and the case vetoes.
# The expectation correction belongs to the release's
# corpus record (F-2) and stands here, on the format-2
# side: the case is asserted against the corrected
# expectation, not merely tolerated as a mismatch.
DISPOSITIONED = {"de-compound_substring_keep": "veto"}


def _load_cases() -> list[dict]:
    return [json.loads(line) for line in
            CASES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _routing_view(lang: str) -> f2.Format2Surface:
    """A competing routing candidate for one unmigrated
    pack: its shipped detection data verbatim, its audit
    sheet's routing declaration, no paradigms — the router
    consults detection and routing only."""
    f1 = json.loads(
        (ROOT / "packs" / "lang" / f"lang-{lang}" /
         "language_surface.json").read_text(encoding="utf-8"))
    return f2.format2_surface_from_artefact(
        {"format": 2, "lang": lang,
         "token_strategy": f1["token_strategy"],
         "feature_vocabulary": {
             "source": "UD", "version": "2.14",
             "features": {"Number": ["Sing", "Pl"]}},
         "paradigms": [],
         "routing": {"capitalized_tokens": "excluded"},
         "detection": f1["detection"]},
        pack_id=f"lang-{lang}", pack_version="0.0.0",
        artefact_sha256="0" * 64)


class _DeSurface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = pc.pack_language_surface_format2(
            PACK_DIR)

    def verdict(self, subject, relation, object_, text):
        cand = tc.candidate_for_relation(
            self.surface, subject, relation, object_)
        out = []
        for s in tc._sentences(text):
            out.append(tc.template_verdict(
                self.surface, cand, s, s))
        if any(v.status == tc.REFUSED for v in out):
            return next(v for v in out
                        if v.status == tc.REFUSED)
        if any(v.status == tc.ATTESTED for v in out):
            return next(v for v in out
                        if v.status == tc.ATTESTED)
        return out[0]


class TestPackLoading(_DeSurface):
    def test_surface_loads_through_the_pack_machinery(self):
        self.assertIsNotNone(self.surface)
        self.assertEqual(self.surface.lang, "de")
        self.assertEqual(self.surface.pack_id, "lang-de")
        self.assertEqual(self.surface.pack_version, "0.2.0")
        self.assertEqual(
            self.surface.routing.capitalized_tokens,
            "evidence")

    def test_installed_candidate_set_is_presented_whole(self):
        resolved = pc.resolved_language_surfaces_format2(ROOT)
        self.assertEqual(set(resolved),
                         {"de", "es", "ko", "en", "zh"})
        self.assertEqual(resolved["de"].pack_id, "lang-de")
        self.assertEqual(resolved["es"].pack_id, "lang-es")

    def test_format1_surface_still_resolves(self):
        surfaces = pc.resolved_language_surfaces(ROOT)
        self.assertEqual(surfaces["de"].lang, "de")


class TestRouting(_DeSurface):
    def _candidates(self):
        cands = {"de": self.surface}
        for lang in ("en", "es", "ko"):
            cands[lang] = _routing_view(lang)
        return cands

    def test_german_quote_routes_to_de(self):
        quote = ("Der Käufer überweist den Betrag auf das "
                 "Konto des Lieferanten und meldet die "
                 "Zahlung dem Vertrieb.")
        outcome = f2.route_pair_format2(
            quote, "en", self._candidates())
        self.assertEqual(outcome.status, "routed")
        self.assertEqual(outcome.surface.lang, "de")

    def test_evidence_free_quote_abstains(self):
        # No hint word, no discriminator character, no
        # profile traction, in any candidate's data: the
        # pair abstains rather than falling back to the
        # document language (the D4 rule).
        outcome = f2.route_pair_format2(
            "blorp glib snarp wem", "en", self._candidates())
        self.assertEqual(outcome.status, "abstained")
        self.assertIsNone(outcome.surface)


class TestCorpusUnderTheNewMechanism(_DeSurface):
    def _new_verdict(self, case) -> str:
        try:
            cand = tc.candidate_for_relation(
                self.surface, case["subject"],
                case["relation"], case["object"])
        except ValueError:
            return "veto"
        quote = case.get("quote")
        if quote is not None and quote != case["excerpt"]:
            v = tc.template_verdict(
                self.surface, cand, quote, case["excerpt"])
            return ("keep" if v.status == tc.ATTESTED
                    else "veto")
        verdicts = [tc.template_verdict(self.surface, cand, s, s)
                    for s in tc._sentences(case["excerpt"])]
        if any(v.status == tc.REFUSED for v in verdicts):
            return "veto"
        if any(v.status == tc.ATTESTED for v in verdicts):
            return "keep"
        return "veto"

    def test_corpus_agreement_is_total(self):
        for case in _load_cases():
            expected = DISPOSITIONED.get(
                case["id"], case["expected"])
            self.assertEqual(
                self._new_verdict(case), expected,
                f"{case['id']}: expected {expected}")


class TestProbeFamilies(_DeSurface):
    def test_constituent_nicht_no_sondern(self):
        # The negated constituent is refused; the rescued
        # constituent attests. *sondern* rescues only the
        # constituent it coordinates.
        text = ("Südmühlen liefert nicht Mehl, "
                "sondern Stärke.")
        v = self.verdict("Südmühlen", "liefert", "Mehl", text)
        self.assertEqual(v.status, tc.REFUSED)
        self.assertTrue(any(
            e.startswith("negated:constituent")
            for e in v.effects), v.effects)
        v = self.verdict("Südmühlen", "liefert", "Stärke",
                         text)
        self.assertEqual(v.status, tc.ATTESTED)

    def test_constituent_rescue_pairing_unmoved(self):
        # D-6 P-8, the de radius witness: de declares
        # the constituent+rescue construction, and its
        # designed pairing — the rescue standing after
        # the carrier — must be visibly unmoved by the
        # D-6 pairing repair.
        text = ("Die Firma liefert nicht Schrauben, "
                "sondern Bolzen.")
        v = self.verdict("Firma", "liefert",
                         "Schrauben", text)
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:constituent:"
                      "nicht-constituent", v.effects)
        v = self.verdict("Firma", "liefert", "Bolzen",
                         text)
        self.assertEqual(v.status, tc.ATTESTED)

    def test_separable_crossed(self):
        # Stem and particle form one complex in one segment:
        # uncrossed, both complexes attest; crossed, neither
        # does — the particle stranded by the other verb is
        # not the requested occurrence.
        plain = ("Die Firma lagert Mehl ein und liefert "
                 "Stärke aus.")
        v = self.verdict("Firma", "liefert aus", "Stärke",
                         plain)
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict("Firma", "lagert ein", "Mehl", plain)
        self.assertEqual(v.status, tc.ATTESTED)
        crossed = ("Die Firma liefert Mehl ein und lagert "
                   "Stärke aus.")
        v = self.verdict("Firma", "liefert aus", "Mehl",
                         crossed)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("occurrence:particle_not_found",
                      v.effects)
        v = self.verdict("Firma", "lagert ein", "Stärke",
                         crossed)
        self.assertEqual(v.status, tc.UNATTESTED)


class TestOwnSubjectGuardOnTheDonorPath(_DeSurface):
    """The candidate's subject is named in the first
    clause and its object stands in a coordinated second
    clause: the predicate complex the second clause is
    judged by is the first clause's, inherited — the
    instance anchor stands in the earlier segment. The
    guard reads the home segment's OWN pre-anchor field
    (before its own verb, or the whole segment when it
    carries none): a second clause with its own overt
    subject is another subject's clause, and the
    candidate is refused as such. A coordinated segment
    with no subject of its own still inherits."""

    def test_coordinated_same_verb_other_subject(self):
        v = self.verdict(
            "Firma", "liefert", "Stärke",
            "Die Firma liefert Mehl, und die "
            "Genossenschaft liefert Stärke.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("subject:other_subject", v.effects)

    def test_coordinated_different_verb_other_subject(
            self):
        v = self.verdict(
            "Firma", "liefert", "Stärke",
            "Die Firma liefert Mehl, und die "
            "Genossenschaft kauft Stärke.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("subject:other_subject", v.effects)

    def test_gapping_other_subject(self):
        # The second clause carries no verb of its own;
        # its whole field is its own, and the subject
        # constituent standing in it is another subject's.
        v = self.verdict(
            "Firma", "liefert", "Stärke",
            "Die Firma liefert Mehl, und die "
            "Genossenschaft Stärke.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("subject:other_subject", v.effects)

    def test_subjectless_segment_still_inherits(self):
        # The control: the second segment names no subject
        # of its own — the bare constituent standing in it
        # is the candidate's object — so the first
        # clause's subject carries and the occurrence
        # attests by inheritance.
        v = self.verdict(
            "Firma", "liefert", "Mehl",
            "Die Firma liefert keine Stärke, aber Mehl.")
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertIn("predicate:inheritance", v.effects)


class TestGovernedComplementsBesideConditionals(_DeSurface):
    """A governed complement's conversion is read from the
    level it stands in; a conditional standing in the same
    sentence — whose span is the whole level — must not
    discard the complement's block or downgrade its
    refusal to a hold. The candidate is Firma/liefern/
    Schrauben throughout, judged on the *dass* clause."""

    QUOTE = "dass die Firma Schrauben liefert"

    def judge(self, text):
        cand = tc.candidate_for_relation(
            self.surface, "Firma", "liefert", "Schrauben")
        return tc.template_verdict(
            self.surface, cand, self.QUOTE, text)

    def test_report_governor_conversion(self):
        # The report governor, not the complementiser,
        # excludes its complement: *erklärt, dass …* is
        # refused as reported.
        v = self.judge(
            "Die Firma erklärt, dass die Firma Schrauben "
            "liefert.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:report:report-erklären",
                      v.effects)

    def test_denial_complement_refused(self):
        v = self.judge(
            "Die Firma leugnet, dass die Firma Schrauben "
            "liefert.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("denied:leugnen-denial", v.effects)

    def test_report_refusal_survives_a_trailing_conditional(
            self):
        v = self.judge(
            "Die Firma erklärt, dass die Firma Schrauben "
            "liefert, wenn der Preis stimmt.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:report:report-erklären",
                      v.effects)

    def test_denial_refusal_survives_a_trailing_conditional(
            self):
        v = self.judge(
            "Die Firma leugnet, dass die Firma Schrauben "
            "liefert, wenn der Preis stimmt.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("denied:leugnen-denial", v.effects)

    def test_complement_inside_a_conditional_antecedent(
            self):
        # The proposition is unasserted twice over — it is
        # reported content, and it stands inside a
        # conditional antecedent. The verdict the rules
        # dictate is REFUSED, not a hold: the report
        # governor's conversion is identified at the
        # complement's own level and applies, exactly as
        # in the unconditioned shape, and the conditional's
        # exclusion independently covers the antecedent.
        v = self.judge(
            "Wenn die Firma erklärt, dass die Firma "
            "Schrauben liefert, steigt der Preis.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:report:report-erklären",
                      v.effects)


class TestInterrogativeMark(_DeSurface):
    """Interrogative force is typed on a declared carrier,
    and German's carrier is the question mark: the pack
    declares it as token material, and the fragezeichen
    construction reads it. A question's proposition does
    not attest — it holds. The candidate is the census
    shape (Das Unternehmen / liefern / Schrauben, the
    phrase endpoint named by its head's lemma)."""

    def judge(self, text):
        cand = tc.Candidate(
            "Das Unternehmen", "liefern", "Schrauben",
            subject_lemma="unternehmen")
        return tc.template_verdict(
            self.surface, cand, text, text)

    def test_verb_first_question_holds(self):
        v = self.judge("Liefert das Unternehmen Schrauben?")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn(
            "environment:interrogative:fragezeichen",
            v.effects)

    def test_auxiliary_question_holds(self):
        v = self.judge(
            "Hat das Unternehmen Schrauben geliefert?")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn(
            "environment:interrogative:fragezeichen",
            v.effects)

    def test_declarative_control_attests(self):
        v = self.judge("Das Unternehmen liefert Schrauben.")
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertFalse(any(
            e.startswith("environment:interrogative")
            for e in v.effects), v.effects)

    def test_verb_first_without_the_mark_is_not_caught(self):
        # No mark, no carrier: the mechanism does not infer
        # force from verb-first order, so the string is
        # judged as it was before the mark was admitted.
        v = self.judge("Liefert das Unternehmen Schrauben.")
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertFalse(any(
            e.startswith("environment:interrogative")
            for e in v.effects), v.effects)

    def test_verb_first_conditional_without_the_mark(self):
        # A verb-first conditional has no conditional
        # marker either; without the question mark the
        # interrogative environment does not catch it.
        v = self.judge(
            "Liefert das Unternehmen Schrauben, "
            "steigt der Preis.")
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertFalse(any(
            e.startswith("environment:interrogative")
            for e in v.effects), v.effects)


class TestAgreementMinimalPair(_DeSurface):
    def test_mp_np_agreement(self):
        # The pair the pack's np-agreement constraint names:
        # an agreeing determiner binds the plural head and
        # the affirmative candidate is refused; a clashing
        # determiner cannot form the phrase with the head at
        # all, so nothing binds — and nothing attests.
        v = self.verdict(
            "Südmühlen", "liefert", "Schrauben",
            "Südmühlen liefert keine Schrauben an Händler.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertTrue(any(
            e.startswith("negated:determiner")
            for e in v.effects), v.effects)
        v = self.verdict(
            "Südmühlen", "liefert", "Schrauben",
            "Südmühlen liefert kein Schrauben an Händler.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertFalse(any(
            e.startswith("negated:determiner")
            for e in v.effects), v.effects)


if __name__ == "__main__":
    unittest.main()
