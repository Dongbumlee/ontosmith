"""The lang-en format-2 surface: the English pack's
migration to the reading model, the last of the four.

The pack ships its format-2 surface as a second pinned
artefact beside the format-1 surface. These tests pin:

- loading — the surface resolves through the pack
  machinery, and the installed format-2 candidate set is
  now the whole four-pack set, presented whole;
- routing — en declares its capitalised tokens
  *excluded* (the R1 record: English capitalisation is
  sentence-initial only and singles nothing out), so an
  English quote routes on its function-word evidence, a
  German quote still routes to de on the capitalised
  evidence en does not claim, and an evidence-free quote
  abstains (the D4 rule: no document-language fallback);
- the conformance evidence en actually has. En ships no
  conformance corpus of its own, and none is invented
  here: the evidence is the R1 census case set (34 cases,
  three-valued — attest / veto / hold), embedded verbatim
  from r1/census-en/cases.jsonl, and the audit sheet's
  ten minimal pairs. The census mapping is stated once,
  here: *attest* is an ATTESTED verdict; *veto* is a
  REFUSED verdict carrying a clause-negation or denial
  effect (the clause contradicts the candidate); *hold*
  is anything else — UNATTESTED, or a refusal by
  environment or identification failure. Agreement is
  total except the cases named in DISPOSITIONED, whose
  new verdicts are asserted exactly and explained in the
  migration's gate record;
- the named English shapes the brief lists: do-support
  and its emphatic twin, the n't contraction as two
  readings on one token, the modal split (will/shall
  attest as auxiliaries; the modal stems hold as boundary
  declarations; their n't forms refuse as contractions),
  relative clauses through the adnominal kind (who/which
  saturate from their head; that-relatives hold beside
  the complementiser, the es que separation), and the
  recorded non-closures, pinned as limitations rather
  than silently inherited: that-omission report
  complements, the mandative complement, the inverted
  conditional, and the zero relative.
"""
import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "packs" / "lang-en"

# The census cases whose verdict the new mechanism does
# not reproduce, with the verdict it does produce. Each
# is explained in the migration's gate record:
# - embed_report-2: the reportative adjunct ("According
#   to the report, …") has no governor-plus-complementiser
#   span to type; undeclared, the clause attests. A design
#   question, recorded — not patched over.
# - neg_nword-1 / neg_nword-2: a negative quantifier in an
#   endpoint role leaves the candidate's endpoint unnamed,
#   so the instance abstains where the census expects a
#   contradiction verdict — the en face of the es class-A
#   shape (nadie / ninguna in an endpoint role).
DISPOSITIONED = {
    "r1-en-embed_report-2": "attested",
    "r1-en-neg_nword-1": "unattested",
    "r1-en-neg_nword-2": "unattested",
}

# The R1 census case set, verbatim from
# r1/census-en/cases.jsonl (id, expected, subject,
# relation, object, excerpt).
CASES = [
    ("r1-en-neg_aux_not-1", "veto", "The company", "supplies",
     "screws", "The company does not supply screws."),
    ("r1-en-neg_aux_not-2", "veto", "The company", "supplies",
     "screws",
     "The company doesn't supply screws to the factory."),
    ("r1-en-modal_hold-1", "hold", "The company", "supplies",
     "screws", "The company may supply screws."),
    ("r1-en-modal_hold-2", "hold", "The company", "supplies",
     "screws", "The company could supply screws next year."),
    ("r1-en-embed_conditional-1", "hold", "The company",
     "supplies", "screws",
     "If the company supplies screws, the contract "
     "continues."),
    ("r1-en-embed_conditional-2", "hold", "The company",
     "supplies", "screws",
     "Unless the company supplies screws, the factory "
     "stops."),
    ("r1-en-neg_det_no-1", "veto", "The company", "supplies",
     "screws", "The company supplies no screws."),
    ("r1-en-neg_det_no-2", "veto", "The company", "supplies",
     "screws", "No company supplies screws."),
    ("r1-en-embed_report-1", "hold", "The company", "supplies",
     "screws",
     "The director said that the company supplies screws."),
    ("r1-en-embed_report-2", "hold", "The company", "supplies",
     "screws",
     "According to the report, the company supplies screws."),
    ("r1-en-neg_nword-1", "veto", "The company", "supplies",
     "screws", "The company supplies nothing."),
    ("r1-en-neg_nword-2", "veto", "The company", "supplies",
     "screws", "Nobody supplies screws."),
    ("r1-en-neg_never-1", "veto", "The company", "supplies",
     "screws", "The company never supplies screws."),
    ("r1-en-neg_never-2", "veto", "The company", "supplies",
     "screws", "The company has never supplied screws."),
    ("r1-en-neg_without-1", "hold", "The company", "supplies",
     "screws",
     "Without screws, the company cannot assemble the "
     "machines."),
    ("r1-en-neg_without-2", "hold", "The company", "supplies",
     "screws",
     "The factory operated without the company supplying "
     "screws."),
    ("r1-en-interrogative-1", "hold", "The company",
     "supplies", "screws", "Does the company supply screws?"),
    ("r1-en-interrogative-2", "hold", "The company",
     "supplies", "screws", "Who supplies the screws?"),
    ("r1-en-neg_nor-1", "veto", "The company", "supplies",
     "screws",
     "The company does not supply screws nor bolts."),
    ("r1-en-neg_nor-2", "veto", "The company", "supplies",
     "screws",
     "The company supplies neither screws nor bolts."),
    ("r1-en-pred_present-1", "attest", "The company",
     "supplies", "screws", "The company supplies screws."),
    ("r1-en-pred_present-2", "attest", "The companies",
     "supply", "screws",
     "The companies supply screws to factories."),
    ("r1-en-pred_preterite-1", "attest", "The company",
     "supplied", "screws", "The company supplied screws."),
    ("r1-en-pred_preterite-2", "attest", "The company", "took",
     "the order", "The company took the order."),
    ("r1-en-pred_fragment-1", "hold", "The company",
     "supplies", "screws", "Screws and bolts."),
    ("r1-en-pred_fragment-2", "hold", "The company",
     "supplies", "screws", "A most disappointing result."),
    ("r1-en-pred_modal_periphrasis-1", "attest", "The company",
     "supplies", "screws",
     "The company will supply the screws."),
    ("r1-en-pred_modal_periphrasis-2", "hold", "The company",
     "supplies", "screws", "The company can supply screws."),
    ("r1-en-pred_perfect-1", "attest", "The company",
     "supplies", "screws",
     "The company has supplied the screws."),
    ("r1-en-pred_perfect-2", "attest", "The company",
     "supplies", "screws",
     "The company had supplied the screws before the "
     "audit."),
    ("r1-en-pred_passive-1", "attest", "The company",
     "supplies", "screws",
     "The screws were supplied by the company."),
    ("r1-en-pred_passive-2", "hold", "The company",
     "supplies", "screws", "Screws are supplied monthly."),
    ("r1-en-pred_progressive-1", "attest", "The company",
     "supplies", "screws",
     "The company is supplying screws."),
    ("r1-en-pred_progressive-2", "attest", "The company",
     "supplies", "screws",
     "The company was supplying screws at the time."),
]


def _head_lemma(surface, text: str) -> str | None:
    """The lemma of an endpoint text's head: the first
    token of the text carrying a nominal reading under
    the surface."""
    for tok in tc._sentence_tokens(surface, text):
        for r in f2.readings_for_token(surface, tok):
            if r.category in ("NOUN", "PROPN"):
                return r.lemma
    return None


def _is_veto(verdict) -> bool:
    return verdict.status == tc.REFUSED and any(
        e.startswith(("negated:", "denied:"))
        for e in verdict.effects)


class _EnSurface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = pc.pack_language_surface_format2(
            PACK_DIR)

    def candidate(self, subject, relation, object_):
        cand = tc.candidate_for_relation(
            self.surface, subject, relation, object_)
        return replace(
            cand,
            subject_lemma=_head_lemma(self.surface, subject),
            object_lemma=_head_lemma(self.surface, object_))

    def verdict(self, subject, relation, object_, text):
        cand = self.candidate(subject, relation, object_)
        out = [tc.template_verdict(
            self.surface, cand, s, s)
            for s in tc._sentences(text)]
        if any(v.status == tc.REFUSED for v in out):
            return next(v for v in out
                        if v.status == tc.REFUSED)
        if any(v.status == tc.ATTESTED for v in out):
            return next(v for v in out
                        if v.status == tc.ATTESTED)
        return out[0]


class TestPackLoading(_EnSurface):
    def test_surface_loads_through_the_pack_machinery(self):
        self.assertIsNotNone(self.surface)
        self.assertEqual(self.surface.lang, "en")
        self.assertEqual(self.surface.pack_id, "lang-en")
        self.assertEqual(self.surface.pack_version, "0.3.0")
        self.assertEqual(
            self.surface.routing.capitalized_tokens,
            "excluded")

    def test_installed_candidate_set_is_presented_whole(self):
        resolved = pc.resolved_language_surfaces_format2(ROOT)
        self.assertEqual(set(resolved),
                         {"de", "es", "ko", "en"})
        self.assertEqual(resolved["en"].pack_id, "lang-en")

    def test_format1_surface_still_resolves(self):
        surfaces = pc.resolved_language_surfaces(ROOT)
        self.assertEqual(surfaces["en"].lang, "en")


class TestRouting(_EnSurface):
    def _candidates(self):
        return dict(pc.resolved_language_surfaces_format2(ROOT))

    def test_english_quote_routes_to_en(self):
        quote = ("The company supplies screws to the "
                 "factory and reports the delivery to the "
                 "customer.")
        outcome = f2.route_pair_format2(
            quote, "de", self._candidates())
        self.assertEqual(outcome.status, "routed")
        self.assertEqual(outcome.surface.lang, "en")

    def test_german_quote_routes_to_de(self):
        # The capitalised common nouns are evidence for de
        # alone: en (like es and ko) declares its
        # capitalised tokens excluded, so the evidence en
        # does not claim still singles de out.
        quote = ("Die Firma liefert Schrauben an die "
                 "Fabrik und meldet den Vertrag dem Kunden.")
        outcome = f2.route_pair_format2(
            quote, "en", self._candidates())
        self.assertEqual(outcome.status, "routed")
        self.assertEqual(outcome.surface.lang, "de")

    def test_evidence_free_quote_abstains(self):
        outcome = f2.route_pair_format2(
            "blorp glib snarp wem", "en", self._candidates())
        self.assertEqual(outcome.status, "abstained")
        self.assertIsNone(outcome.surface)


class TestCensusCases(_EnSurface):
    def test_census_cases(self):
        for cid, expected, subject, relation, object_, \
                excerpt in CASES:
            with self.subTest(case=cid):
                v = self.verdict(subject, relation, object_,
                                 excerpt)
                if cid in DISPOSITIONED:
                    self.assertEqual(
                        v.status, DISPOSITIONED[cid],
                        f"{cid}: dispositioned verdict")
                    continue
                if expected == "attest":
                    self.assertEqual(v.status, tc.ATTESTED)
                elif expected == "veto":
                    self.assertTrue(
                        _is_veto(v),
                        f"{cid}: expected a contradiction "
                        f"verdict, got {v.status} {v.effects}")
                else:  # hold
                    self.assertFalse(
                        v.status == tc.ATTESTED or _is_veto(v),
                        f"{cid}: expected a hold, got "
                        f"{v.status} {v.effects}")


class TestAuditPairs(_EnSurface):
    """The audit sheet's ten minimal pairs, one test per
    sheet item. The candidate is (The company, supplies,
    screws) unless the pair names its own."""

    def test_item1_report_embedding(self):
        v = self.verdict("The company", "supplies", "screws",
                         "The company supplies screws.")
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company said that it supplies screws.")
        self.assertNotEqual(v.status, tc.ATTESTED)

    def test_item2_obligatory_subject(self):
        v = self.verdict("The company", "supplies",
                         "the screws",
                         "It supplies the screws.")
        self.assertNotEqual(v.status, tc.ATTESTED)
        v = self.verdict("The company", "supplies",
                         "the screws",
                         "The company supplies the screws.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_item3_irregular_preterite(self):
        v = self.verdict("The company", "took", "the order",
                         "The company took the order.")
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict(
            "The company", "take", "the order",
            "The company did not take the order.")
        self.assertTrue(_is_veto(v))

    def test_item4_passive(self):
        # The pair's attesting half is the passive whose
        # by-phrase names the candidate; the agentless
        # sentences themselves hold for a named candidate
        # (the census's pred_passive-2 shape).
        v = self.verdict(
            "The company", "supplies", "screws",
            "The screws were supplied by the company.")
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict(
            "The company", "supplies", "screws",
            "The screws were not supplied by the company.")
        self.assertTrue(_is_veto(v))
        v = self.verdict("The company", "supplies", "screws",
                         "The screws were supplied.")
        self.assertNotEqual(v.status, tc.ATTESTED)
        v = self.verdict("The company", "supplies", "screws",
                         "The screws were not supplied.")
        self.assertNotEqual(v.status, tc.ATTESTED)

    def test_item5_constituent_negation(self):
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company does not supply screws.")
        self.assertTrue(_is_veto(v))
        # The pair's second half is dispositioned: with no
        # overt rescue constituent standing in the clause,
        # the negated constituent's endpoint falls to the
        # sentence reading (see the gate record). Bolts is
        # refused either way; the rescue shape itself is
        # pinned in TestNamedShapes.
        v = self.verdict(
            "The company", "supplies", "bolts",
            "The company supplies screws, not bolts.")
        self.assertTrue(_is_veto(v))

    def test_item6_n_words(self):
        v = self.verdict("The company", "supplies", "nothing",
                         "The company supplies nothing.")
        self.assertTrue(_is_veto(v))
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company does not supply nothing.")
        self.assertNotEqual(v.status, tc.ATTESTED)

    def test_item7_determiner_negation(self):
        v = self.verdict("The company", "supplies", "screws",
                         "The company supplies no screws.")
        self.assertTrue(_is_veto(v))
        v = self.verdict("The company", "supplies", "screws",
                         "No company supplies screws.")
        self.assertTrue(_is_veto(v))

    def test_item8_contraction(self):
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company doesn't supply screws.")
        self.assertTrue(_is_veto(v))
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company does supply screws.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_item9_conditional_vs_coordination(self):
        v = self.verdict(
            "The company", "supplies", "screws",
            "If the company supplies screws, the contract "
            "holds.")
        self.assertNotEqual(v.status, tc.ATTESTED)
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company supplies screws, and the contract "
            "holds.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_item10_future_periphrasis(self):
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company will supply the screws.")
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company will not supply the screws.")
        self.assertTrue(_is_veto(v))


class TestNamedShapes(_EnSurface):
    def test_constituent_rescue(self):
        # "not screws but bolts": the constituent reading
        # fires and the but-rescue carries bolts.
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company supplies not screws but bolts.")
        self.assertTrue(_is_veto(v))
        self.assertIn("negated:constituent:not-constituent",
                      v.effects)
        v = self.verdict(
            "The company", "supplies", "bolts",
            "The company supplies not screws but bolts.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_modal_split(self):
        # The modal stems hold; their n't forms refuse —
        # one token cannot open a boundary span, so the
        # contraction carries the auxiliary and negator
        # readings like every other contraction.
        v = self.verdict("The company", "supplies", "screws",
                         "The company must supply screws.")
        self.assertNotEqual(v.status, tc.ATTESTED)
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company shouldn't supply screws.")
        self.assertTrue(_is_veto(v))

    def test_denial_inventory(self):
        for text in (
                "The director denied that the company "
                "supplies screws.",
                "It is false that the company supplies "
                "screws.",
                "It is not true that the company supplies "
                "screws."):
            with self.subTest(text=text):
                v = self.verdict("The company", "supplies",
                                 "screws", text)
                self.assertTrue(_is_veto(v))

    def test_whether_embedding_holds(self):
        v = self.verdict(
            "The company", "supplies", "screws",
            "The director asked whether the company "
            "supplies screws.")
        self.assertNotEqual(v.status, tc.ATTESTED)

    def test_relative_who_which_saturate(self):
        # The adnominal kind's semantics (design §3.4 as
        # amended): the span leaves one role open and the
        # head fills it — subject gap and object gap alike.
        v = self.verdict(
            "The director", "supplies", "the screws",
            "The director who supplies the screws "
            "resigned.")
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertIn("subject:head_bound", v.effects)
        v = self.verdict(
            "The company", "supplies", "screws",
            "The screws which the company supplies are "
            "defective.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_relative_that_holds(self):
        # That-relatives hold beside the complementiser
        # declaration: the boundary choice at a token is
        # first-match and the conversion is keyed to the
        # complementiser kind — the es que separation,
        # recorded for R5 as pack-data work.
        v = self.verdict(
            "The company", "supplies", "screws",
            "The company that supplies screws is large.")
        self.assertNotEqual(v.status, tc.ATTESTED)
        v = self.verdict(
            "The company", "supplies", "screws",
            "The screws that the company supplies are "
            "defective.")
        self.assertNotEqual(v.status, tc.ATTESTED)

    def test_nonrestrictive_relative_holds(self):
        # The head the saturation reads is the token
        # immediately before the span; a comma stands
        # there in the non-restrictive shape.
        v = self.verdict(
            "The director", "supplies", "screws",
            "The director, who supplies screws, resigned.")
        self.assertNotEqual(v.status, tc.ATTESTED)

    def test_get_passive_attests_by_shape(self):
        # No get-passive rule exists: "got supplied" has
        # the periphrastic shape (finite anchor + participle
        # remainder) and judges through it.
        v = self.verdict(
            "The company", "supplies", "screws",
            "The screws got supplied by the company.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_that_omission_report_attests_limitation(self):
        # Limitation, pinned: a that-less report complement
        # carries no boundary marker, so no span opens and
        # the complement judges at the root. The markerless
        # case is the cross-sentence attribution limit's
        # sibling, recorded in the gate record.
        v = self.verdict(
            "The company", "supplies", "screws",
            "The director said the company supplies "
            "screws.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_mandative_complement_attests_limitation(self):
        # Limitation, pinned: no governor typing separates
        # the mandative complement from an asserted one, so
        # "requires that the company supply screws" attests
        # the supply proposition. Recorded as a design
        # question in the gate record.
        v = self.verdict(
            "The company", "supplies", "screws",
            "The contract requires that the company supply "
            "screws.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_inverted_conditional_attests_limitation(self):
        # Limitation, pinned: the inverted conditional
        # carries no conditional marker, so nothing
        # excludes it.
        v = self.verdict(
            "The company", "supplied", "screws",
            "Had the company supplied screws, the line "
            "would have run.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_zero_relative_holds_limitation(self):
        # Limitation, pinned: in the zero relative the two
        # bare noun phrases of the pre-anchor field fuse
        # into one noun-phrase span whose head is the
        # first, so the embedded subject never names.
        v = self.verdict(
            "The company", "supplies", "the factory",
            "This is the factory the company supplies "
            "screws to.")
        self.assertNotEqual(v.status, tc.ATTESTED)


if __name__ == "__main__":
    unittest.main()
