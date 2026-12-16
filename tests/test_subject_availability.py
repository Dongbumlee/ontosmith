"""Subject availability and the passive frame.

A token fills an instance's subject role only under a
naming that is subject-available: a naming is governed —
and so unavailable — when every reading under which the
token names the endpoint carries an oblique case or a
governed role (feature governance), or when the token's
constituent, the noun-phrase span it heads or the bare run
it terminates, is immediately preceded in its zone by a
token carrying an ADP reading (adposition governance).
The one declared route by which a governed naming fills
the subject role is the passive frame: a construction
declaration (auxiliary lemma, agent governor, the anchor
and remainder zones) under which the agent-governed head,
and only that head, is available in a passive instance.

These tests pin the rule's decided shapes:

- the adposition-governed adjunct heads the repair closes
  (a to/in/for-phrase head posed as subject, a fronted
  adjunct's head, an into-phrase's head named through a
  nested report's subject reach);
- the true subjects standing beside those phrases,
  unchanged;
- the by-agent of a declared passive attesting in all
  three frame-declaring packs, the agentless passive
  holding, and a second adposition phrase beside the
  agent phrase staying unavailable in the same instance;
- adnominal saturation, which is not an availability
  site, unchanged;
- one neighbouring false keep of a distinct mechanism
  (negative-determiner composition), which stood in this
  list until the determiner binding's constituency
  restatement closed it; its pin is restated with its
  new ground below;
- and one limitation, pinned as such: a bare head whose
  pre-head material carries no reading in the shipped
  pack (an undeclared adjective) terminates its bare run
  at that material, so the run does not reach the
  adposition and the pose still attests. The rule reads
  declared data; where the pack declares nothing, there
  is no governance to read.

The bare phrase a naming heads is the maximal phrase the
chain reading draws for that head, not a run truncated at
the phrase's own pre-head material: a governed phrase's
dependent-shaped material (a bare form, a genitive form,
an unread form) stands inside the phrase, so the token
before the phrase — the governor candidate — is the
phrase's own governor, and a head inside such a phrase
does not present as a subject. The classes below pin
that reading: the truncation sub-shapes it closes, the
two priced TRUE keeps it costs (the as-family), and the
fronted-phrase limit it names.
"""
import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent


def _head_lemma(surface, text):
    for tok in tc._sentence_tokens(surface, text):
        for r in f2.readings_for_token(surface, tok):
            if r.category in ("NOUN", "PROPN"):
                return r.lemma
    return None


class _Surface(unittest.TestCase):
    LANG = "en"

    @classmethod
    def setUpClass(cls):
        cls.surface = pc.pack_language_surface_format2(
            ROOT / "packs" / "lang" / f"lang-{cls.LANG}")

    def verdict(self, subject, relation, object_, text):
        cand = tc.candidate_for_relation(
            self.surface, subject, relation, object_)
        cand = replace(
            cand,
            subject_lemma=_head_lemma(self.surface, subject),
            object_lemma=_head_lemma(self.surface, object_))
        out = [tc.template_verdict(self.surface, cand, s, s)
               for s in tc._sentences(text)]
        if any(v.status == tc.REFUSED for v in out):
            return next(v for v in out
                        if v.status == tc.REFUSED)
        if any(v.status == tc.ATTESTED for v in out):
            return next(v for v in out
                        if v.status == tc.ATTESTED)
        return out[0]

    def assertAttested(self, subject, relation, object_,
                       text):
        v = self.verdict(subject, relation, object_, text)
        self.assertEqual(v.status, tc.ATTESTED,
                         f"{text!r}: {v.status} {v.effects}")

    def assertNotAttested(self, subject, relation, object_,
                          text):
        v = self.verdict(subject, relation, object_, text)
        self.assertNotEqual(v.status, tc.ATTESTED,
                            f"{text!r}: {v.status} {v.effects}")


class TestAdpositionGovernance(_Surface):
    LANG = "en"

    def test_governed_adjunct_heads_do_not_attest(self):
        self.assertNotAttested(
            "The factory", "supplies", "screws",
            "The company supplies screws to the factory.")
        self.assertNotAttested(
            "The factory", "supplies", "screws",
            "The company supplies screws in the factory.")
        self.assertNotAttested(
            "The factory", "supplies", "screws",
            "The company supplies screws for the factory.")

    def test_true_subject_beside_the_phrase_attests(self):
        self.assertAttested(
            "The company", "supplies", "screws",
            "The company supplies screws to the factory.")

    def test_fronted_adjunct_head_does_not_attest(self):
        self.assertNotAttested(
            "morning", "supplied", "screws",
            "In the morning, the company supplied screws.")
        self.assertAttested(
            "The company", "supplied", "screws",
            "In the morning, the company supplied screws.")

    def test_into_phrase_head_in_a_report_reach(self):
        # The crowd stands in the report instance's subject
        # reach; the room, governed by "into" in the matrix,
        # is not available as the brought-proposition's
        # subject.
        self.assertNotAttested(
            "room", "brought", "crowd",
            "The report of the pistol brought a crowd into "
            "the room.")

    def test_absent_endpoint_still_holds(self):
        self.assertNotAttested(
            "The factory", "supplies", "screws",
            "The company supplies screws.")

    def test_postposed_ungoverned_subject_attests(self):
        self.assertAttested(
            "machine", "stood", "factory",
            "In the factory stood the machine.")

    def test_bare_run_limitation(self):
        # Re-pinned: this was the limitation pin for
        # dq3-ctl-16 — "large" carried no reading in the
        # shipped pack, so the bare run of "warehouses"
        # stopped at it — an unread token is a head
        # candidate, not this head's material — and the
        # run never reached "into", so the pose attested.
        # The G-1 authoring (PR #135) declares the
        # adjective, the precondition this pin named; the
        # run now reaches "into", "warehouses" is
        # governed, and the pose holds. The companion pose
        # below still attests.
        self.assertNotAttested(
            "warehouses", "delivered", "screws",
            "The company delivered screws into large "
            "warehouses.")
        self.assertAttested(
            "The company", "delivered", "screws",
            "The company delivered screws into large "
            "warehouses.")


class TestPassiveFrameEn(_Surface):
    LANG = "en"

    def test_by_agent_attests(self):
        self.assertAttested(
            "The company", "supplies", "screws",
            "The screws were supplied by the company.")

    def test_agentless_passive_holds(self):
        self.assertNotAttested(
            "The company", "supplies", "screws",
            "Screws are supplied monthly.")

    def test_agent_beside_a_second_phrase(self):
        # The by-agent is available under the frame; the
        # to-phrase head in the same instance is not.
        self.assertAttested(
            "The company", "supplies", "screws",
            "The screws were supplied to the factory by "
            "the company.")
        self.assertNotAttested(
            "The factory", "supplies", "screws",
            "The screws were supplied to the factory by "
            "the company.")

    def test_get_passive_agent_attests(self):
        # The get-passive meets the frame criteria
        # (auxiliary + participle + the by agent governor),
        # so en declares a second frame for it: the agent
        # is available under the declared frame, not by
        # the periphrastic shape alone.
        self.assertAttested(
            "The company", "supplies", "screws",
            "The screws got supplied by the company.")

    def test_get_passive_agent_beside_a_second_phrase(self):
        self.assertAttested(
            "The company", "supplies", "screws",
            "The screws got supplied to the factory by "
            "the company.")
        self.assertNotAttested(
            "The factory", "supplies", "screws",
            "The screws got supplied to the factory by "
            "the company.")


class TestPassiveFrameEs(_Surface):
    LANG = "es"

    def test_by_agent_attests(self):
        self.assertAttested(
            "La empresa", "suministra", "tornillos",
            "Los tornillos son suministrados por la "
            "empresa.")

    def test_agentless_passive_holds(self):
        self.assertNotAttested(
            "La empresa", "suministra", "tornillos",
            "Los tornillos fueron suministrados.")


class TestPassiveFrameDe(_Surface):
    LANG = "de"

    def test_agent_attests_through_the_vom_form(self):
        self.assertAttested(
            "Das Unternehmen", "liefert", "Schrauben",
            "Die Schrauben werden vom Unternehmen "
            "geliefert.")

    def test_agentless_passive_holds(self):
        self.assertNotAttested(
            "Das Unternehmen", "liefert", "Schrauben",
            "Die Schrauben wurden geliefert.")

    def test_syncretic_nominative_subject_attests(self):
        # A naming reading carrying Case=Nom beside an
        # oblique one is available under the nominative
        # reading.
        self.assertAttested(
            "Das Unternehmen", "liefert", "Schrauben",
            "Das Unternehmen liefert die Schrauben.")


class TestSaturationIsNotASite(_Surface):
    LANG = "ko"

    def test_adnominal_saturation_unchanged(self):
        self.assertAttested(
            "장소", "보관한다", "임치물",
            "임치물은 그 보관한 장소에서 반환하여야 한다.")


class TestConstituentReadingDe(_Surface):
    LANG = "de"

    def test_governed_relative_pronoun_does_not_govern(self):
        # The span construction merges the relative
        # pronoun "der" — governed by "nach" — into the
        # subject's span. For governance reading the
        # head's constituent is its own determiner-led
        # material, "die Zahlung", which "nach" does not
        # govern — the naming stands, and no availability
        # refusal issues. (The merged span itself is
        # unchanged; protection, narrowing and binding
        # still act on it.) The candidate nevertheless
        # does not attest on the composed tree: under
        # the §3 carve theory the finite modal "soll"
        # is a member of the candidate's own predicate
        # complex, so the instance converts and refuses
        # on the modal ground — the fifth GAP-family
        # conversion, accepted with that programme's
        # merge. The refusal names the modal ground
        # only; the void-matrix mechanism this case was
        # first registered under remains open.
        v = self.verdict(
            "Zahlung", "erfolgen", "später",
            "Eine Vereinbarung, nach der die Zahlung des "
            "Gehalts später erfolgen soll, ist nichtig.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:modal", v.effects)


class TestNegativeDeterminerNeighbour(_Surface):
    LANG = "en"

    def test_negative_determiner_neighbour_refuses_as_negated(self):
        # Re-pinned as ground: this pin stood as a
        # neighbouring false keep of the negative-
        # determiner composition mechanism, which subject
        # availability did not touch. The determiner
        # binding now reads the phrase the negator opens
        # by the constituency reading over the clause —
        # not by the fragment of it that shares the
        # carrier's template zone — and the head it binds
        # needs no reading of its own. "No friend" heads
        # its phrase and the candidate's object is that
        # head, so the row now refuses on the determiner-
        # negation ground.
        v = self.verdict(
            "I", "find", "friend",
            "Well, these are useless complaints; I shall "
            "certainly find no friend on the wide ocean, "
            "nor even here in Archangel, among merchants "
            "and seamen.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:determiner:no", v.effects)


class TestBarePhraseGovernance(_Surface):
    LANG = "en"

    def test_bare_governed_heads_stay_refused(self):
        # The already-standing refusals: no pre-head
        # material stands between the governor and the
        # head, and the run already reached the governor.
        self.assertNotAttested(
            "shores", "brought", "boulders",
            "icebergs formerly brought boulders to shores")
        self.assertNotAttested(
            "wolves", "meet", "eye",
            "as the bloodshot eyes of wolves meet the eye "
            "of their")
        self.assertNotAttested(
            "wolves", "meet", "eye",
            "as the bloodshot eyes of the wolves meet the "
            "eye of their")

    def test_unread_pre_head_material_does_not_truncate(self):
        # "western" carries no reading in the pack; the
        # old run stopped at it, inside the phrase, and
        # read the governor as the phrase's own material.
        # The phrase extends over it and the governor is
        # "to".
        self.assertNotAttested(
            "shores", "brought", "boulders",
            "icebergs formerly brought boulders to western "
            "shores")

    def test_genitive_dependent_does_not_truncate(self):
        # Technical 13673, one of the class's two members:
        # "its" is a genitive dependent of "shores"; the
        # phrase extends over it and over "western", and
        # the governor is "to".
        self.assertNotAttested(
            "shores", "brought", "boulders",
            "icebergs formerly brought boulders to its "
            "western shores, and they may")

    def test_read_dependent_does_not_truncate(self):
        # Fiction 7969 (wolves), the class's other member:
        # "prairie" carries a reading, but it is
        # dependent-shaped material of the phrase "eyes
        # of the prairie wolves"; the phrase extends over
        # it and the governor of "wolves" is "of".
        self.assertNotAttested(
            "wolves", "meet", "eye",
            "as the bloodshot eyes of the prairie wolves "
            "meet the eye of their")

    def test_genuine_subject_beside_the_phrase_attests(self):
        self.assertAttested(
            "goats", "meet", "eye",
            "the mountain goats meet the eye of the storm")

    def test_read_adjective_form_stays_refused(self):
        # With the adjective read ("large"), the baseline
        # already refused the eyes pose; the corrected
        # walk keeps that refusal.
        self.assertNotAttested(
            "eyes", "meet", "eye",
            "as the large eyes of the prairie wolves meet "
            "the eye of their")


class TestAsFamilyPrice(_Surface):
    LANG = "en"

    def test_fiction_7969_eyes(self):
        # fiction:7969 — a genuine subject of an
        # as-clause, priced as this repair's cost. The
        # baseline attested it only because the unread
        # adjective "bloodshot" truncated the run before
        # the clause's adposition; substituting the read
        # adjective "large" makes the baseline refuse it
        # too (governor "as"), so the attestation rested
        # on the truncation accident, not on a reading of
        # the clause. The repair applies the standing
        # any-adposition refusal uniformly, and the row
        # falls with it — a re-disposition under the
        # administrative:215 precedent, named and priced,
        # not silent.
        v = self.verdict(
            "eyes", "meet", "eye",
            "as the bloodshot eyes of the prairie wolves "
            "meet the eye of their")
        self.assertNotEqual(v.status, tc.ATTESTED)
        self.assertIn("subject:not_named", v.effects)
        self.assertNotAttested(
            "eyes", "meet", "eye",
            "as the large eyes of the prairie wolves meet "
            "the eye of their")

    def test_fiction_8666_tree(self):
        # fiction:8666 — the same family and the same
        # ground: a genuine subject of an as-clause,
        # attested at baseline only through the unread
        # "smitten" truncating the run; with "large"
        # substituted, the baseline refuses it too.
        # Priced with 7969 as this repair's TRUE cost of
        # two.
        v = self.verdict(
            "tree", "gives", "birth",
            "terrible events,\u2014as the smitten tree "
            "gives birth to its fungi; but, in")
        self.assertNotEqual(v.status, tc.ATTESTED)
        self.assertIn("subject:not_named", v.effects)
        self.assertNotAttested(
            "tree", "gives", "birth",
            "terrible events,\u2014as the large tree gives "
            "birth to its fungi; but, in")


class TestFrontedPhraseSwallow(_Surface):
    LANG = "en"

    def test_fronted_phrase_without_comma_swallows(self):
        # The restatement's named evidence limit: where a
        # fronted phrase's head carries no closing
        # evidence and no comma follows it, the walk
        # cannot distinguish the phrase's unclosed bare
        # head from the following bare subject's own
        # phrase — the chain reading merges the same
        # material — and the genuine subject is refused
        # as governed. Pinned as the limit it is; the
        # comma variant below is the boundary.
        self.assertNotAttested(
            "wolves", "meet", "hunters",
            "In the valley wolves meet hunters")
        self.assertNotAttested(
            "wolves", "meet", "hunters",
            "On the hill wolves meet hunters")

    def test_fronted_phrase_with_comma_attests(self):
        self.assertAttested(
            "wolves", "meet", "hunters",
            "In the valley, wolves meet hunters")


class TestGenitiveDependentDe(_Surface):
    LANG = "de"

    def test_genitive_dependent_in_a_fronted_phrase(self):
        # "Jahresabschlusses" is a genitive dependent
        # inside the fronted phrase "Über die Feststellung
        # des Jahresabschlusses"; posed as the subject of
        # "entscheiden" it attested under the truncated
        # run. The phrase extends over the genitive
        # dependent, the governor is "Über", and the pose
        # holds. The genuine subject is "Gesellschafter".
        self.assertNotAttested(
            "Jahresabschlusses", "entscheiden",
            "Gesellschafter",
            "Über die Feststellung des "
            "Jahresabschlusses entscheiden die "
            "Gesellschafter durch Beschluss.")


class TestFrameDeclarations(unittest.TestCase):
    def frames(self, lang):
        surface = pc.pack_language_surface_format2(
            ROOT / "packs" / "lang" / f"lang-{lang}")
        return [c for c in surface.constructions
                if c.kind == "passive_frame"]

    def test_declared_frames(self):
        # en declares two frames — be and get, both with
        # the by agent governor; es and de declare one
        # each.
        self.assertEqual(
            {(f.lemma, f.agent_governor)
             for f in self.frames("en")},
            {("be", "by"), ("get", "by")})
        for lang, lemma, governor in (
                ("es", "ser", "por"), ("de", "werden", "von")):
            frames = self.frames(lang)
            self.assertEqual(len(frames), 1, lang)
            self.assertEqual(frames[0].lemma, lemma, lang)
            self.assertEqual(frames[0].agent_governor,
                             governor, lang)

    def test_ko_declares_no_frame(self):
        # Fail-closed absence: with no frame declared, no
        # governed head is available through a passive.
        self.assertEqual(self.frames("ko"), [])


if __name__ == "__main__":
    unittest.main()
