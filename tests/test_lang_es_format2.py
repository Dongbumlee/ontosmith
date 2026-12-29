"""The lang-es format-2 migration gate.

What this file pins:

- the pack machinery: the format-2 artefact loads through
  profile_config, pinned beside the format-1 artefact at
  pack_version 0.2.0, and the pack's routing declaration
  (capitalized_tokens: excluded, from the audit sheet);
- the two-surface routing check: with de and es both
  format-2 and the en/ko views presented whole, a German
  quote routes to de on capitalised-token evidence, a
  Spanish quote routes to es, and an evidence-free quote
  abstains — the D4 abstention is observable in
  production, not only in form;
- the conformance corpus (111 cases) under the new
  mechanism: an old-vs-new diff in which every verdict
  change is explained in the gate record. The six baseline
  mismatches the format-1 record carries all close; the
  mismatches that remain are exactly the dispositioned
  set below, each a keep the new mechanism refuses, with
  its cause recorded in the gate record;
- the probes: the audit sheet's SV/VS pair, the
  stem-change classes as paradigm data, non-strict
  concord, the expletive no as a hold-effect construction
  that fires only in its declared configuration, the
  denial-frame governance rule, the cross-segment
  own-subject guard, and the np-agreement minimal pair
  the pack's constraint names.
"""
import json
import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc
from pipeline.reading_model import narrow_reading_zones

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "packs" / "lang" / "lang-es"
CASES_PATH = PACK_DIR / "conformance_cases.jsonl"

# The cases whose gold expectation the new mechanism does
# not meet, each dispositioned in the gate record with its
# cause. Every one is a legacy keep the new mechanism
# refuses — the refusal direction.
DISPOSITIONED = {
    # The clause's subject is a negative quantifier: the
    # instance names no subject for the candidate, and
    # attesting the candidate's negative proposition from
    # it is universal instantiation — judge-layer work.
    "es2-concord_nadie_faithful",
    "es2-concord_ninguna_faithful",
    # The candidate's subject stands in the matrix clause;
    # the hasta que clause is a nested instance, and
    # subject naming does not cross an instance boundary.
    "es2-expletive_hasta_que_no",
    # The candidate's object is the relativised head,
    # standing in the matrix; the proposition stands in
    # the que instance. Naming does not cross the
    # boundary in either direction.
    "es2-expletive_comparative_que_no",
    "es2-relative_negative_faithful",
    "es2-relative_positive",
    # no dejar de + infinitive: the negation binds the
    # aspectual anchor, not the embedded infinitive — a
    # periphrasis scope the construction inventory does
    # not type; the sentence negation reads over the
    # whole predicate complex and refuses.
    "es2-expletive_no_dejar_de",
    # The licensing adjuncts (§3.3 admission): the sin
    # adjunct's interior and the comparative / antes-de
    # que spans do not instantiate under the pack's one
    # finite template, so the spans do not stand as
    # blocks; their material stands in the level, and the
    # concord member each contained (nada, nunca, nadie)
    # stands in the matrix instance postverbal and
    # ungoverned, which the standing concord composition
    # holds. The extent refusal for candidates whose
    # material stands inside is unchanged (§3.4); these
    # are the hosting level's own candidates, priced in
    # the §3 programme's appendix class.
    "es2-licensing_sin_nada",
    "es2-licensing_comparative",
    "es2-licensing_antes_de",
    # The endpoint-headship premise (§3.4): the object
    # phrase is headed by its postposed adjective under
    # the closing-token reading ([equipos, médicos]);
    # the corpus expectation encodes the stock layer's
    # looser attestation. A premise-correct refusal,
    # entered on the pack's re-examination list with the
    # headship landing.
    "es-formal_positive",
    # The posed object heads a governed postfield phrase
    # (a la oficina central) while the clause's direct
    # object ([equipos]) is elected first: the premise
    # refuses the governed naming. Same disposition path
    # as es-formal_positive.
    "es2-encoding_ligature",
}

# The six mismatches the format-1 baseline carries
# (105/111, record E-1): all six close under the new
# mechanism.
BASELINE_RESIDUE = {
    "es-companies_faithful_negative",
    "es2-form_contar_preterite",
    "es2-form_pedir_imperfect",
    "es2-form_strong_preterite",
    "es2-form_irregular_participle",
    "es2-prodrop_other_subject_collision",
}


def _load_cases() -> list[dict]:
    return [json.loads(line) for line in
            CASES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _head_lemma(surface, text: str) -> str | None:
    """The lemma of an endpoint text's head: the first
    token of the text carrying a nominal reading under the
    surface. The corpus's endpoints are phrases (Molinos
    del Sur, equipos médicos); the template core names
    endpoints by lemma or citation form, and a phrase
    endpoint names by its head's lemma."""
    for tok in tc._sentence_tokens(surface, text):
        for r in f2.readings_for_token(surface, tok):
            if r.category in ("NOUN", "PROPN"):
                return r.lemma
    return None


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


class _EsSurface(unittest.TestCase):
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


class TestPackLoading(_EsSurface):
    def test_surface_loads_through_the_pack_machinery(self):
        self.assertIsNotNone(self.surface)
        self.assertEqual(self.surface.lang, "es")
        self.assertEqual(self.surface.pack_id, "lang-es")
        self.assertEqual(self.surface.pack_version, "0.2.0")
        self.assertEqual(
            self.surface.routing.capitalized_tokens,
            "excluded")

    def test_format1_surface_still_resolves(self):
        surfaces = pc.resolved_language_surfaces(ROOT)
        self.assertEqual(surfaces["es"].lang, "es")


class TestRoutingTwoSurfaces(_EsSurface):
    def _candidates(self):
        cands = dict(
            pc.resolved_language_surfaces_format2(ROOT))
        for lang in ("en", "ko"):
            cands[lang] = _routing_view(lang)
        return cands

    def test_the_whole_candidate_set_is_presented(self):
        # The router sees every installed format-2 surface
        # plus the unmigrated packs' views: with a partial
        # set the empty-evidence abstention would be
        # vacuous.
        self.assertEqual(set(self._candidates()),
                         {"de", "es", "en", "ko", "zh"})

    def test_german_quote_routes_to_de(self):
        quote = ("Der Käufer überweist den Betrag auf das "
                 "Konto des Lieferanten und meldet die "
                 "Zahlung dem Vertrieb.")
        outcome = f2.route_pair_format2(
            quote, "en", self._candidates())
        self.assertEqual(outcome.status, "routed")
        self.assertEqual(outcome.surface.lang, "de")

    def test_spanish_quote_routes_to_es(self):
        quote = ("El proveedor entregó la mercancía en el "
                 "almacén y avisó al cliente de la llegada "
                 "del pedido.")
        outcome = f2.route_pair_format2(
            quote, "en", self._candidates())
        self.assertEqual(outcome.status, "routed")
        self.assertEqual(outcome.surface.lang, "es")

    def test_evidence_free_quote_abstains(self):
        # No hint word, no discriminator character, no
        # profile traction, in any candidate's data: the
        # pair abstains rather than falling back to the
        # document language (the D4 rule, observable now
        # that two real surfaces compete).
        outcome = f2.route_pair_format2(
            "blorp glib snarp wem", "en", self._candidates())
        self.assertEqual(outcome.status, "abstained")
        self.assertIsNone(outcome.surface)


class TestCorpusUnderTheNewMechanism(_EsSurface):
    def _new_verdict(self, case) -> str:
        try:
            cand = self.candidate(
                case["subject"], case["relation"],
                case["object"])
        except ValueError:
            return "veto"
        quote = case.get("quote")
        if quote is not None and quote != case["excerpt"]:
            v = tc.template_verdict(
                self.surface, cand, quote, case["excerpt"])
            return ("keep" if v.status == tc.ATTESTED
                    else "veto")
        verdicts = [tc.template_verdict(
            self.surface, cand, s, s)
            for s in tc._sentences(case["excerpt"])]
        if any(v.status == tc.REFUSED for v in verdicts):
            return "veto"
        if any(v.status == tc.ATTESTED for v in verdicts):
            return "keep"
        return "veto"

    def test_corpus_shape(self):
        self.assertEqual(len(_load_cases()), 111)

    def test_new_mechanism_mismatches_are_exactly_the_dispositioned(
            self):
        mismatches = {
            case["id"] for case in _load_cases()
            if self._new_verdict(case) != case["expected"]}
        self.assertEqual(mismatches, DISPOSITIONED)

    def test_the_baseline_residue_closes(self):
        for case in _load_cases():
            if case["id"] in BASELINE_RESIDUE:
                self.assertEqual(
                    self._new_verdict(case),
                    case["expected"], case["id"])


class TestProbes(_EsSurface):
    # The audit sheet's item 1 pair: canonical SV attests,
    # and the VS variant attests with the subject read from
    # the post-verbal zone.
    def test_sv_and_vs_orders_attest(self):
        v = self.verdict(
            "La empresa", "suministra", "tornillos",
            "La empresa suministra tornillos.")
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict(
            "La empresa", "suministra", "tornillos",
            "Suministra tornillos la empresa.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_paradigm_triples_carry_the_stem_classes(self):
        # The four residue stem classes, as paradigm data:
        # o->ue with a regular preterite stem, e->i, the
        # strong preterite, the irregular participle.
        for relation, text in (
                ("contó", "La empresa contó los tornillos."),
                ("pedía", "La empresa pedía los tornillos."),
                ("tuvo", "La empresa tuvo los tornillos."),
                ("ha puesto",
                 "La empresa ha puesto los tornillos.")):
            v = self.verdict(
                "La empresa", relation, "tornillos", text)
            self.assertEqual(v.status, tc.ATTESTED,
                             (relation, v.effects))

    def test_undeclared_series_fail_closed(self):
        # E-1 decision (2), carried: no subjunctive and no
        # conditional series are declared, so those forms
        # carry no readings and their clauses do not
        # instantiate.
        for form in ("suministre", "suministraría",
                     "reciba"):
            self.assertEqual(
                f2.readings_for_token(self.surface, form),
                frozenset(), form)
        v = self.verdict(
            "La empresa", "suministra", "tornillos",
            "La empresa suministre tornillos.")
        self.assertEqual(v.status, tc.UNATTESTED)

    def test_a_preverbal_member_negates_alone(self):
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur nunca suministra harina.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:predicate_complex", v.effects)

    def test_a_member_request_is_met_by_a_member_clause(self):
        # The request side reads a concord member in the
        # relation text as the whole-proposition negation
        # its clause-side composition states.
        v = self.verdict(
            "Molinos del Sur", "nunca suministra", "harina",
            "Molinos del Sur nunca suministra harina.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_an_ungoverned_postverbal_member_holds(self):
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur suministra harina nunca.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("hold:concord_ungoverned", v.effects)

    def test_a_governed_member_collapses(self):
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur no suministra harina nunca.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:predicate_complex", v.effects)
        self.assertNotIn("hold:concord_ungoverned",
                         v.effects)

    def test_expletive_no_holds_in_its_configuration(self):
        # The fear-verb configuration: the complement the
        # complementiser opens, with the candidate's
        # subject named inside it. The derivation cites
        # the hold, not a negation.
        v = self.verdict(
            "La empresa", "suministra", "tornillos",
            "La empresa teme que la empresa no suministra "
            "tornillos.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("hold:expletive-no", v.effects)
        self.assertNotIn("negated:predicate_complex",
                         v.effects)

    def test_expletive_no_is_not_cited_outside_it(self):
        # The same token in a root instance is the plain
        # negator's carrier: the derivation cites
        # no-sentence alone — a fires_after construction
        # fires only in the instance its boundary opens.
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur no suministra harina.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:sentence:no-sentence",
                      v.effects)
        self.assertNotIn("negated:sentence:expletive-no",
                         v.effects)

    def test_a_negated_doubt_frame_does_not_deny(self):
        # Record E-5's rule in the new typing: a frame whose
        # carrier run is governed by the sentence negator
        # does not fire; the complement attests on its own.
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "No dudo que Molinos del Sur suministra harina.")
        self.assertEqual(v.status, tc.ATTESTED)
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Dudo que Molinos del Sur suministra harina.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("denied:denial-dudo-que", v.effects)

    def test_a_denial_frame_denies_an_indicative_complement(
            self):
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Es falso que Molinos del Sur suministra harina.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("denied:denial-es-falso-que", v.effects)

    def test_a_report_complement_is_excluded(self):
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "La empresa anunció que Molinos del Sur "
            "suministra harina.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertTrue(any(
            e.startswith("environment:report")
            for e in v.effects), v.effects)

    def test_a_modalised_clause_refuses_by_conversion(self):
        # Modality is a property of the predicate complex
        # (§3.3): the modalised clause is judged by its own
        # instance and the unmodalised candidate is refused
        # by conversion — the path this case took when the
        # modal kind was a boundary (identification failure
        # of the span) is the same refusal, restated.
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur puede suministrar harina.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:modal", v.effects)

    def test_a_conditional_taints_the_sentence(self):
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Si Molinos del Sur suministra harina, el "
            "precio bajará.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:conditional", v.effects)

    def test_sin_governs_an_adjunct_instance(self):
        # The candidate's material inside the sin adjunct
        # refuses by identification failure — over the
        # adjunct's extent (§3.4), whether or not the span
        # stands as a block. The adjunct's interior does
        # not instantiate (decir is non-finite and the
        # pack's one template is finite), so under §3.3
        # the span does not stand; its material stands in
        # the level, and the concord member it contained
        # stands in the matrix instance postverbal and
        # ungoverned, which the standing concord
        # composition holds — the licensing the block's
        # containment used to perform is not reproduced
        # for a span that does not stand.
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur salió sin suministrar la "
            "harina.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("identification_failure:sin-adjunct",
                      v.effects)
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur suministra harina sin decir "
            "nada.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("hold:concord_ungoverned", v.effects)

    def test_prodrop_inheritance_and_the_own_subject_guard(
            self):
        # Inheritance within the instance: the subject
        # named by the first clause carries into the
        # coordinated second clause, whose field is empty.
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur es el proveedor regional, y "
            "suministra harina a granel.")
        self.assertEqual(v.status, tc.ATTESTED)
        # The same shape with the second clause's own
        # subject named: the naming does not carry, and
        # the instance refuses — the clause is another
        # subject's.
        v = self.verdict(
            "Molinos del Sur", "suministra", "cemento",
            "Molinos del Sur es el proveedor regional, y "
            "Aceros del Norte suministra el cemento.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("subject:other_subject", v.effects)

    def test_gapping_other_subject_refuses_on_the_donor_path(
            self):
        # The gapping shape: the coordinated second clause
        # carries no verb of its own, so the judged
        # predicate complex is inherited from the first
        # clause — the donor path, where the instance
        # anchor stands in the earlier segment. The home
        # segment's own field is the whole segment, and
        # the subject constituent standing in it is
        # another subject's: the candidate is refused,
        # not attested from the first clause's subject.
        v = self.verdict(
            "Molinos del Sur", "suministra", "cemento",
            "Molinos del Sur suministra harina, y Aceros "
            "del Norte el cemento.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("subject:other_subject", v.effects)

    def test_interrogative_and_exclamative_marks_hold(self):
        for text in (
                "¿Suministra Molinos del Sur harina?",
                "¡Suministra Molinos del Sur harina!"):
            v = self.verdict(
                "Molinos del Sur", "suministra", "harina",
                text)
            self.assertEqual(v.status, tc.UNATTESTED, text)
            self.assertTrue(any(
                e.startswith("environment:interrogative")
                for e in v.effects), (text, v.effects))

    def test_the_passive_reads_the_participle_agreement(
            self):
        v = self.verdict(
            "La empresa", "suministra", "tornillos",
            "Los tornillos son suministrados por la "
            "empresa.")
        self.assertEqual(v.status, tc.ATTESTED)


class TestAgreementMinimalPair(_EsSurface):
    def test_mp_np_agreement(self):
        # The pair the pack's np-agreement constraint
        # names: an agreeing determiner binds the head and
        # the affirmative candidate is refused; a clashing
        # determiner cannot form the phrase with the head
        # at all, so nothing binds — and nothing attests.
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur suministra ninguna harina.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertTrue(any(
            e.startswith("negated:determiner")
            for e in v.effects), v.effects)
        v = self.verdict(
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur suministra ninguno harina.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertFalse(any(
            e.startswith("negated:determiner")
            for e in v.effects), v.effects)

    def test_the_pair_at_the_reading_level(self):
        # The reading-model half of the pair: the agreeing
        # determiner keeps the head's reading in the np
        # zone; the clashing one removes it.
        surface = self.surface
        constraint = next(
            c for c in surface.constraints
            if c.id == "np-agreement")
        agreeing = narrow_reading_zones(
            {"np": [f2.readings_for_token(surface, "ninguna"),
                    f2.readings_for_token(surface, "harina")]},
            (constraint,))
        self.assertIn(
            f2.Reading("harina", "NOUN",
                       (("Gender", "Fem"),
                        ("Number", "Sing"))),
            agreeing.zones["np"][1])
        clashing = narrow_reading_zones(
            {"np": [f2.readings_for_token(surface, "ninguno"),
                    f2.readings_for_token(surface, "harina")]},
            (constraint,))
        self.assertNotIn(
            f2.Reading("harina", "NOUN",
                       (("Gender", "Fem"),
                        ("Number", "Sing"))),
            clashing.zones["np"][1])


if __name__ == "__main__":
    unittest.main()
