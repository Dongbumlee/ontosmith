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
  declarations; every contracted negation in the inventory
  refuses as a contraction — the modal stems' n't forms
  included: mayn't, mightn't and shan't carry the same two
  readings as can't, on paradigms that carry only the
  contracted forms, as do oughtn't, needn't and daren't),
  relative clauses through the adnominal kind (who/which
  saturate from their head; that-relatives hold beside
  the complementiser, the es que separation), and the
  recorded non-closures, pinned as limitations rather
  than silently inherited: the inverted conditional, and
  the zero relative. (That-omission report complements
  and the mandative complement stood in this list until
  the bare report claim and the directive governor kind
  closed them; their pins are restated with their new
  grounds below.)
"""
import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "packs" / "lang" / "lang-en"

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
                         {"de", "es", "ko", "en", "zh"})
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

    def test_rescue_before_carrier_idx290(self):
        # D-6 P-1, negpop en idx 290 verbatim: the rescue
        # stands before the carrier and bounds no
        # constituent with it, so the carrier is not
        # consumed and the sentence construction fires.
        # (Shipped, the position-blind pairing consumed
        # the carrier and the negated proposition
        # attested — the false keep the D-6 repair was
        # taken on.)
        v = self.verdict(
            "I", "felt", "comfortable",
            "ridiculous but I did not feel comfortable.")
        self.assertTrue(_is_veto(v))
        self.assertIn("negated:sentence:not-sentence",
                      v.effects)

    def test_rescue_sentence_initial(self):
        # D-6 P-2: a sentence-initial rescue likewise
        # bounds nothing with the carrier that follows.
        v = self.verdict(
            "I", "felt", "comfortable",
            "But I did not feel comfortable.")
        self.assertTrue(_is_veto(v))
        self.assertIn("negated:sentence:not-sentence",
                      v.effects)

    def test_rescue_on_both_sides(self):
        # D-6 P-3: with a rescue on both sides, the
        # carrier pairs with the first rescue standing
        # after it; the constituent the two bound holds
        # the candidate's object, so the constituent
        # reading fires.
        v = self.verdict(
            "I", "felt", "comfortable",
            "But I did not feel comfortable, but I left.")
        self.assertTrue(_is_veto(v))
        self.assertIn("negated:constituent:not-constituent",
                      v.effects)

    def test_fronted_rescue_other_instance_attests(self):
        # D-6 P-4: the legitimate fronted-"but" control.
        # The negation stands in a different (relative-
        # clause) instance; the candidate's own instance
        # is affirmative and attests. The repair may not
        # buy its flips by refusing the family wholesale.
        v = self.verdict(
            "The company", "supplies", "bolts",
            "But the company, which does not supply "
            "screws, supplies bolts.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_rescue_after_carrier_following_conjunct(self):
        # D-6 P-6 (the R5A-CRITIC control, promoted to a
        # pin): the rescue stands after the carrier and
        # the candidate's object stands between them, so
        # the constituent reading fires exactly as
        # designed.
        v = self.verdict(
            "I", "felt", "comfortable",
            "I did not feel comfortable, but I left.")
        self.assertTrue(_is_veto(v))
        self.assertIn("negated:constituent:not-constituent",
                      v.effects)

    def test_idx3634_g_a4_instance(self):
        # D-6 P-7, negpop en idx 3634 verbatim, pinned
        # AS the named third instance of the G-a4 class:
        # sentence negation read over the sentence
        # segment rather than the candidate's own
        # constituent, fail-closed. The candidate names
        # the affirmed first conjunct ("substantial
        # performance"); the negation's own constituent
        # is the second ("not complete performance").
        # The repair returns the carrier to the sentence
        # family unconsumed; distinguishing the "A but
        # not B" coordination is a separate premise act
        # (coordination geometry), and a future programme
        # meets this price first.
        v = self.verdict(
            "performance", "has been", "substantial",
            "In some cases there may have been substantial "
            "performance but not complete performance, "
            "which allows the performing party to be "
            "partially compensated.")
        self.assertTrue(_is_veto(v))
        self.assertIn("negated:sentence:not-sentence",
                      v.effects)

    def test_mixed_two_carrier_g_a4(self):
        # D-6 P-9 (the design critic's R-2): the mixed
        # two-carrier shape. The designed pair behaves
        # (screws is pinned by test_constituent_rescue's
        # sentence shape); here the second conjunct
        # carries its own sentence negation. Washers is
        # the confirmatory flip: the proposition is
        # negated, and the shipped pairing disarmed its
        # carrier with the rescue standing before it
        # (shipped: hold). Bolts is pinned AS a G-a4-
        # class over-veto, fail-closed: the affirmed
        # pair's object, refused because the second
        # conjunct's unconsumed carrier fires the
        # sentence construction over the whole segment.
        # The class's reach stays visible here for the
        # future coordination-geometry programme.
        text = ("The company supplies not screws but "
                "bolts, but it does not supply washers.")
        v = self.verdict("The company", "supplies",
                         "washers", text)
        self.assertTrue(_is_veto(v))
        self.assertIn("negated:sentence:not-sentence",
                      v.effects)
        v = self.verdict("The company", "supplies",
                         "bolts", text)
        self.assertTrue(_is_veto(v))
        self.assertIn("negated:sentence:not-sentence",
                      v.effects)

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
        # The stems with no paradigm of their own hold the
        # same way (may is also census modal_hold-1), and
        # their n't forms refuse on paradigms that carry
        # only the contracted forms — the can precedent.
        # A contracted form with no readings anywhere
        # would be invisible material in the clause, and
        # the negated clause would attest its affirmative.
        for text in ("The company may supply screws.",
                     "The company might supply screws."):
            with self.subTest(text=text):
                v = self.verdict("The company", "supplies",
                                 "screws", text)
                self.assertNotEqual(v.status, tc.ATTESTED)
        for text in ("The company mayn't supply screws.",
                     "The company mightn't supply screws."):
            with self.subTest(text=text):
                v = self.verdict("The company", "supplies",
                                 "screws", text)
                self.assertTrue(_is_veto(v))

    def test_will_shall_contrast(self):
        # The attesting auxiliaries' contractions refuse:
        # the uncontracted stem attests, the contracted
        # form carries the negator reading and refuses.
        v = self.verdict("The company", "supplies", "screws",
                         "The company shall supply the "
                         "screws.")
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict("The company", "supplies", "screws",
                         "The company shan't supply screws.")
        self.assertTrue(_is_veto(v))
        v = self.verdict("The company", "supplies", "screws",
                         "The company will supply the "
                         "screws.")
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict("The company", "supplies", "screws",
                         "The company won't supply screws.")
        self.assertTrue(_is_veto(v))

    def test_contraction_inventory_refuses(self):
        # Every contracted negation the pack declares
        # refuses its clause: the auxiliary's finite
        # reading and the negator's adverb reading stand
        # on the one token, whichever auxiliary carries
        # it — do, be, have, will, shall, can and the
        # modal stems alike.
        frames = [
            ("The company", "supplies", "screws",
             "The company doesn't supply screws."),
            ("The companies", "supply", "screws",
             "The companies don't supply screws."),
            ("The company", "supplies", "screws",
             "The company didn't supply screws."),
            ("The company", "supplies", "screws",
             "The company isn't supplying screws."),
            ("The companies", "supply", "screws",
             "The companies aren't supplying screws."),
            ("The company", "supplies", "screws",
             "The company wasn't supplying screws."),
            ("The companies", "supply", "screws",
             "The companies weren't supplying screws."),
            ("The company", "supplies", "screws",
             "The company hasn't supplied screws."),
            ("The companies", "supply", "screws",
             "The companies haven't supplied screws."),
            ("The company", "supplies", "screws",
             "The company hadn't supplied screws."),
            ("The company", "supplies", "screws",
             "The company won't supply screws."),
            ("The company", "supplies", "screws",
             "The company can't supply screws."),
            ("The company", "supplies", "screws",
             "The company cannot supply screws."),
            ("The company", "supplies", "screws",
             "The company wouldn't supply screws."),
            ("The company", "supplies", "screws",
             "The company shouldn't supply screws."),
            ("The company", "supplies", "screws",
             "The company couldn't supply screws."),
            ("The company", "supplies", "screws",
             "The company mustn't supply screws."),
            ("The company", "supplies", "screws",
             "The company mayn't supply screws."),
            ("The company", "supplies", "screws",
             "The company mightn't supply screws."),
            ("The company", "supplies", "screws",
             "The company shan't supply screws."),
            ("The company", "supplies", "screws",
             "The company oughtn't to supply screws."),
            ("The company", "supplies", "screws",
             "The company needn't supply screws."),
            ("The company", "supplies", "screws",
             "The company daren't supply screws."),
        ]
        for subject, relation, object_, text in frames:
            with self.subTest(text=text):
                v = self.verdict(subject, relation, object_,
                                 text)
                self.assertTrue(
                    _is_veto(v),
                    f"{text}: expected a contradiction "
                    f"verdict, got {v.status} {v.effects}")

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

    def test_nonrestrictive_relative_saturates(self):
        # The head the saturation reads is the nearest
        # direct token on the span's side, boundary
        # markers and boundary signals skipped (§3.4 as
        # amended): the comma of the non-restrictive shape
        # is a boundary signal, not a head, and the head
        # across it saturates the relative's open role.
        v = self.verdict(
            "The director", "supplies", "screws",
            "The director, who supplies screws, resigned.")
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertIn("subject:head_bound", v.effects)

    def test_get_passive_attests_by_shape(self):
        # "got supplied" has the periphrastic shape
        # (finite anchor + participle remainder); its
        # agent attests under the declared get/by passive
        # frame, which the shape satisfies exactly
        # (auxiliary lemma + participle + the by agent
        # governor).
        v = self.verdict(
            "The company", "supplies", "screws",
            "The screws got supplied by the company.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_that_omission_report_refuses_as_reported(self):
        # Re-pinned as ground: this pin stood as a
        # limitation — a that-less report complement
        # carries no boundary marker, so no span opened
        # and the complement judged at the root. The bare
        # report claim reads the clause itself as the
        # carrier's complement: a finite report carrier
        # with a subject of its own governs the clause
        # that fills its complement slot, and the
        # proposition is the source's, exactly as the
        # complementiser and quotative forms' is. The row
        # now refuses on the report ground.
        v = self.verdict(
            "The company", "supplies", "screws",
            "The director said the company supplies "
            "screws.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:report:report-say",
                      v.effects)

    def test_mandative_complement_refuses_as_directed(self):
        # Re-pinned as ground: this pin stood as a
        # limitation — no governor typing separated the
        # mandative complement from an asserted one, so
        # "requires that the company supply screws"
        # attested the supply proposition. The directive
        # governor kind types the carrier: its
        # complementiser complement is presented as
        # content to be realised, not asserted, and the
        # row now refuses on the directive ground.
        v = self.verdict(
            "The company", "supplies", "screws",
            "The contract requires that the company supply "
            "screws.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn(
            "environment:directive:directive-require",
            v.effects)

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
