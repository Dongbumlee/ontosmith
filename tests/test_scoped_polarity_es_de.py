"""Stage 5, part A: the §1.3 step-5 operations and the
second schema amendment's two fields, exercised on fixture
surfaces (Spanish-shaped and German-shaped declarations,
not shipped packs).

Most tests here discriminate on the declaration alone:
the same text and candidate flip when the one declaration
the operation reads is removed or cleared — the mechanism
is core machinery over declared data, and an undeclared
surface behaves exactly as before. The discriminating
tests are the orphan and separated-preverbal concord
tests, the licensing test, all three lookalike tests, the
nicht/sondern constituent test, the determiner tests, the
paired-frame test, both interrogative tests, and the
different-subject pair. (The sibling-clause determiner
test discriminates on one leg and pins the clause scoping
on the other.)

The rest pin behaviour rather than flip on a declaration:
the governed-postverbal concord test (identical verdicts
whether the member is grouped or declared plain — the
governing negator carries the verdict either way), the
rescue-side and verb-adjacency constituent tests, the
ordinary-negation non-regression test, the pro-drop
keep test, and the adjacent-donor test.
"""
from __future__ import annotations

import unittest

from pipeline import adjudication as adj
from pipeline import language_surface as ls


def _base(**overrides):
    base = dict(
        lang="es", pack_id="lang-es", pack_version="0.0.0",
        artefact_sha256="fixture",
        token_strategy=ls.UNICODE_WORD_RUNS,
        garbled_relations=frozenset(), stopwords=frozenset(),
        negators=(), paired_frames=(), denial_frames=(),
        denial_match_unit="sentence", lookalikes=(),
        clause_connectors=(), suffix_connectors=(),
        sentence_boundaries=".!?\n", predicate_forms=(),
        quantifier_holds=(), npi_surfaces=(), particles=None,
        detection=ls.DetectionData((), (), ()),
        compat_jamo_map=(), closed_expansions=(),
        protected_forms=frozenset(),
        accent_exception_pairs=(), subject_inheritance=False,
        subject_required=False, scoped_polarity=True,
        word_cut_check=False)
    base.update(overrides)
    return ls.Surface(**base)


def _negator(**kw):
    fields = dict(form="token", surface=None, polarity=None,
                  direction=None, template=None, negators=(),
                  stem_binding=None, paradigm=(),
                  concord_group=None)
    fields.update(kw)
    return ls.Negator(**fields)


def _suffix_forms(*endings):
    return (ls.PredicateForm(
        form=None, stem_strategy="suffix_strip",
        affirmative_endings=endings, negated_frame=None,
        stem_alternations=(), vowel_coalescence=(),
        affirmative=None, negative=None),)


_ES_NWORDS = "es-nwords"


def _es(**overrides):
    base = dict(
        stopwords=frozenset({
            "el", "la", "los", "las", "de", "en", "que", "se",
            "un", "una"}),
        negators=(
            _negator(surface="no", polarity="negative",
                     direction="pre"),
            _negator(surface="nunca", polarity="negative",
                     concord_group=_ES_NWORDS),
            _negator(surface="nadie", polarity="negative",
                     concord_group=_ES_NWORDS),
            _negator(surface="nada", polarity="negative",
                     concord_group=_ES_NWORDS),
            _negator(form="determiner",
                     paradigm=("ningún", "ninguno", "ninguna",
                               "ningunas"),
                     concord_group=_ES_NWORDS)),
        clause_connectors=("pero", "y"),
        predicate_forms=_suffix_forms("a", "ado", "e", "ido"))
    base.update(overrides)
    return _base(**base)


def _de(**overrides):
    base = dict(
        lang="de", pack_id="lang-de",
        stopwords=frozenset({
            "der", "die", "das", "und", "im", "ein", "eine",
            "dass", "von"}),
        negators=(
            _negator(surface="nicht", polarity="negative",
                     direction="pre"),
            _negator(form="determiner",
                     paradigm=("kein", "keine", "keinen",
                               "keinem", "keiner", "keines")),
            _negator(form="determiner",
                     paradigm=("keinerlei",))),
        paired_frames=(ls.PairedFrame("weder", "noch",
                                      "negative"),),
        lookalikes=(ls.Lookalike("nicht", "sondern",
                                 "affirmative"),),
        clause_connectors=("aber", "sondern"),
        predicate_forms=_suffix_forms("t"))
    base.update(overrides)
    return _base(**base)


def _attested(surface, relation, text, subject, object_):
    return adj.relation_attested(
        relation, text, surface=surface, subject=subject,
        object_=object_)


class TestConcordCollapse(unittest.TestCase):
    """M1: a concord group's members count once, by the
    candidate occurrence's position class."""

    def test_governed_postverbal_member_collapses(self):
        # no ... nunca is one negation: the negative
        # candidate attests, the positive is refused.
        text = "Acme no suministra harina nunca."
        es = _es()
        self.assertTrue(_attested(
            es, "no suministra", text, "Acme", "harina"))
        self.assertFalse(_attested(
            es, "suministra", text, "Acme", "harina"))

    def test_orphan_postverbal_member_is_unresolved(self):
        # A postverbal member with no governing negator
        # negates nothing, and polarity resting on it is
        # unresolved: both candidates are refused. With
        # the member out of the inventory the word is
        # invisible and the positive candidate attests.
        text = "Acme suministra harina nunca."
        es = _es()
        self.assertFalse(_attested(
            es, "suministra", text, "Acme", "harina"))
        self.assertFalse(_attested(
            es, "no suministra", text, "Acme", "harina"))
        bare = _es(negators=(
            _negator(surface="no", polarity="negative",
                     direction="pre"),))
        self.assertTrue(_attested(
            bare, "suministra", text, "Acme", "harina"))

    def test_separated_preverbal_member_negates_alone(self):
        # A preverbal member standing apart from the verb
        # negates alone: the negative candidate attests.
        # Declared without its group, the same word binds
        # nothing (it does not stand before the predicate
        # token) and the positive candidate attests instead
        # — the position class is what flips.
        text = "Nunca Acme suministra harina."
        es = _es()
        self.assertTrue(_attested(
            es, "no suministra", text, "Acme", "harina"))
        self.assertFalse(_attested(
            es, "suministra", text, "Acme", "harina"))
        plain = _es(negators=(
            _negator(surface="no", polarity="negative",
                     direction="pre"),
            _negator(surface="nunca", polarity="negative",
                     direction="pre")))
        self.assertTrue(_attested(
            plain, "suministra", text, "Acme", "harina"))
        self.assertFalse(_attested(
            plain, "no suministra", text, "Acme", "harina"))


class TestLicensing(unittest.TestCase):
    """M6: a member inside a declared licenser frame
    carries its any-reading."""

    def test_licensed_member_negates_nothing(self):
        # sin nada: with the frame declared on the second
        # amendment's field, nada is licensed and the
        # positive candidate attests; undeclared, the
        # member is an ungoverned postverbal n-word and
        # the clause is unresolved.
        text = "Acme suministra harina sin nada."
        licensed = _es(licenser_frames=("sin",))
        self.assertTrue(_attested(
            licensed, "suministra", text, "Acme", "harina"))
        self.assertFalse(_attested(
            _es(), "suministra", text, "Acme", "harina"))


class TestLookalikes(unittest.TestCase):
    """M5/M7: multi-token lookalike frames cancel the
    negators they cover; hold-reading frames refuse."""

    def test_expletive_frame_cancels(self):
        # hasta que no: the no is expletive. Declared, the
        # positive candidate attests and the negative does
        # not; undeclared, the plain reading holds.
        text = "Acme hasta que no recibe la mercancía."
        es = _es(lookalikes=(
            ls.Lookalike("hasta que no", "hasta que",
                         "affirmative"),))
        self.assertTrue(_attested(
            es, "recibe", text, "Acme", "mercancía"))
        self.assertFalse(_attested(
            es, "no recibe", text, "Acme", "mercancía"))
        plain = _es()
        self.assertFalse(_attested(
            plain, "recibe", text, "Acme", "mercancía"))
        self.assertTrue(_attested(
            plain, "no recibe", text, "Acme", "mercancía"))

    def test_comparative_frame_cancels(self):
        # más ... que no: the comparative's no is
        # expletive; the cancelled negator is the second
        # verb's, and the first verb is untouched either
        # way.
        text = "Acme suministra más harina que no vende."
        es = _es(lookalikes=(
            ls.Lookalike("que no", "más", "affirmative"),))
        self.assertTrue(_attested(
            es, "vende", text, "Acme", "harina"))
        self.assertFalse(_attested(
            _es(), "vende", text, "Acme", "harina"))
        for surf in (es, _es()):
            self.assertTrue(_attested(
                surf, "suministra", text, "Acme", "harina"))

    def test_ambiguous_frame_holds(self):
        # teme que no is genuinely ambiguous (expletive or
        # real): the hold reading refuses the clause for
        # both candidates. Undeclared, the plain negative
        # reading attests the negative candidate.
        text = "El cliente teme que no recibe la mercancía."
        es = _es(lookalikes=(
            ls.Lookalike("teme que no", "teme que", "hold"),))
        self.assertFalse(_attested(
            es, "no recibe", text, "cliente", "mercancía"))
        self.assertFalse(_attested(
            es, "recibe", text, "cliente", "mercancía"))
        self.assertTrue(_attested(
            _es(), "no recibe", text, "cliente", "mercancía"))


class TestConstituentNegation(unittest.TestCase):
    """M4: a plain negator with a declared rescue negates
    its constituent, not the predicate."""

    def test_nicht_sondern_scopes_to_the_constituent(self):
        text = "Acme liefert nicht Mehl, sondern Stärke."
        de = _de()
        self.assertFalse(_attested(
            de, "liefert", text, "Acme", "Mehl"))
        # The declared reading consumes the negator: it
        # contributes nothing to the predicate, so the
        # negated candidate does not attest either.
        self.assertFalse(_attested(
            de, "nicht liefert", text, "Acme", "Mehl"))
        # Undeclared, the negator forms no adjacent
        # occurrence on the verb (it stands before the
        # noun), so the widening reads it on the clause's
        # predicate: the plain candidate is refused and
        # the negated candidate attests.
        plain = _de(lookalikes=())
        self.assertFalse(_attested(
            plain, "liefert", text, "Acme", "Mehl"))
        self.assertTrue(_attested(
            plain, "nicht liefert", text, "Acme", "Mehl"))

    def test_rescue_side_predicate_is_untouched(self):
        text = ("Acme liefert nicht Mehl, "
                "sondern liefert Stärke.")
        de = _de()
        self.assertTrue(_attested(
            de, "liefert", text, "Acme", "Stärke"))
        self.assertFalse(_attested(
            de, "liefert", text, "Acme", "Mehl"))

    def test_verb_adjacent_negator_stays_predicate_negation(self):
        # The guard: a negator standing immediately before
        # the predicate token is the predicate's own
        # negator, even with a rescue later in the sentence
        # — it is not re-read as constituent negation of
        # the object.
        text = "Acme no suministra harina, sino cemento."
        es = _es(lookalikes=(
            ls.Lookalike("no", "sino", "affirmative"),))
        self.assertTrue(_attested(
            es, "no suministra", text, "Acme", "harina"))
        self.assertFalse(_attested(
            es, "suministra", text, "Acme", "harina"))

    def test_ordinary_negation_unaffected(self):
        # Verb-adjacent negation in a verb-final clause
        # reads as before, lookalike declared or not.
        text = ("Der Bericht sagt, dass Acme das Mehl "
                "nicht liefert.")
        for surf in (_de(), _de(lookalikes=())):
            self.assertFalse(_attested(
                surf, "liefert", text, "Acme", "Mehl"))
            self.assertTrue(_attested(
                surf, "nicht liefert", text, "Acme", "Mehl"))


class TestDeterminerBinding(unittest.TestCase):
    """M2: a paradigm form negates the noun phrase it
    heads, or the subject argument when it stands for it."""

    def test_determiner_binds_across_an_adjective(self):
        text = "Acme liefert kein frisches Mehl."
        de = _de()
        self.assertFalse(_attested(
            de, "liefert", text, "Acme", "Mehl"))
        # The determiner negates the object argument, a
        # different triple: it does not attest the
        # negative candidate either.
        self.assertFalse(_attested(
            de, "nicht liefert", text, "Acme", "Mehl"))
        bare = _de(negators=(
            _negator(surface="nicht", polarity="negative",
                     direction="pre"),))
        self.assertTrue(_attested(
            bare, "liefert", text, "Acme", "Mehl"))

    def test_determiner_does_not_reach_a_sibling_clause(self):
        # Endpoint effects are clause-scoped: the
        # determiner negates Stärke in its own clause, and
        # the sibling clause's own predicate attests Mehl
        # untouched.
        text = ("Acme liefert keine Stärke, "
                "sondern liefert Mehl.")
        de = _de()
        self.assertTrue(_attested(
            de, "liefert", text, "Acme", "Mehl"))
        self.assertFalse(_attested(
            de, "liefert", text, "Acme", "Stärke"))

    def test_pronominal_determiner_negates_the_subject(self):
        # Keiner liefert Mehl: the paradigm form stands
        # for the subject argument itself, so a positive
        # candidate under any named subject is refused.
        # The refusal is the determiner's: with the
        # paradigm undeclared, the endpoint-less reading
        # attests the same text.
        text = "Keiner liefert Mehl."
        de = _de()
        self.assertFalse(_attested(
            de, "liefert", text, "Acme", "Mehl"))
        self.assertFalse(adj.relation_attested(
            "liefert", text, surface=de, object_="Mehl"))
        bare = _de(negators=(
            _negator(surface="nicht", polarity="negative",
                     direction="pre"),))
        self.assertTrue(adj.relation_attested(
            "liefert", text, surface=bare, object_="Mehl"))


class TestPairedFrames(unittest.TestCase):
    """M3: a negating pair negates each conjunct."""

    def test_weder_noch_negates_both_conjuncts(self):
        text = "Acme liefert weder Stärke noch Mehl."
        de = _de()
        self.assertFalse(_attested(
            de, "liefert", text, "Acme", "Mehl"))
        self.assertFalse(_attested(
            de, "liefert", text, "Acme", "Stärke"))
        bare = _de(paired_frames=())
        self.assertTrue(_attested(
            bare, "liefert", text, "Acme", "Mehl"))
        self.assertTrue(_attested(
            bare, "liefert", text, "Acme", "Stärke"))


class TestInterrogativeExclusion(unittest.TestCase):
    """M8: a span between declared inverted punctuation
    pairs asserts nothing."""

    _PAIRS = (("¿", "?"), ("¡", "!"))

    def test_question_does_not_attest(self):
        text = "¿Acme suministra harina?"
        es = _es(interrogative_pairs=self._PAIRS)
        self.assertFalse(_attested(
            es, "suministra", text, "Acme", "harina"))
        self.assertTrue(_attested(
            _es(), "suministra", text, "Acme", "harina"))

    def test_span_is_scoped_to_the_question(self):
        text = ("Acme suministra harina. "
                "¿Globex suministra cemento?")
        es = _es(interrogative_pairs=self._PAIRS)
        self.assertTrue(_attested(
            es, "suministra", text, "Acme", "harina"))
        self.assertFalse(_attested(
            es, "suministra", text, "Globex", "cemento"))
        self.assertTrue(_attested(
            _es(), "suministra", text, "Globex", "cemento"))


class TestDifferentSubject(unittest.TestCase):
    """M9: under the pro-drop profile, a clause naming a
    different subject before its predicate is not kept."""

    _TEXT = ("Acme suministra harina, "
             "Globex suministra cemento.")

    def test_pro_drop_sentence_keeps_attesting(self):
        self.assertTrue(_attested(
            _es(), "suministra", "Suministra harina.",
            "Acme", "harina"))

    def test_different_subject_clause_is_excluded(self):
        es = _es()
        self.assertFalse(_attested(
            es, "suministra", self._TEXT, "Acme", "cemento"))
        self.assertTrue(_attested(
            es, "suministra", self._TEXT, "Globex", "cemento"))
        self.assertTrue(_attested(
            es, "suministra", self._TEXT, "Acme", "harina"))

    def test_inheriting_profile_reads_the_clause(self):
        # The exclusion is the pro-drop profile's: a
        # surface that inherits the subject reads the
        # second clause under the inherited subject.
        inheriting = _es(subject_inheritance=True)
        self.assertTrue(_attested(
            inheriting, "suministra", self._TEXT,
            "Acme", "cemento"))


class TestDonorBoundNegator(unittest.TestCase):
    """Step 4's donor leg: a bound realization in the
    donor — a token negator standing immediately before
    its stem — is the predicate's own negation and
    transfers to the inheriting candidate unchanged; the
    per-object scoping of a widened donor negator does
    not reach it."""

    def test_adjacent_donor_negator_refuses_the_inheriting_candidate(self):
        de = _de()
        self.assertFalse(_attested(
            de, "liefert",
            "acme nicht liefert mehl, aber stärke",
            "acme", "stärke"))
        # The affirmative donor donates: the refusal
        # above is the negator's, not the donor path's.
        self.assertTrue(_attested(
            de, "liefert", "acme liefert mehl, aber stärke",
            "acme", "stärke"))


if __name__ == "__main__":
    unittest.main()
