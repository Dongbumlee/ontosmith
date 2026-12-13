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
  (negative-determiner composition), unchanged;
- and one limitation, pinned as such: a bare head whose
  pre-head material carries no reading in the shipped
  pack (an undeclared adjective) terminates its bare run
  at that material, so the run does not reach the
  adposition and the pose still attests. The rule reads
  declared data; where the pack declares nothing, there
  is no governance to read.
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
            ROOT / "packs" / f"lang-{cls.LANG}")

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


class TestNeighbourUnchanged(_Surface):
    LANG = "en"

    def test_negative_determiner_neighbour(self):
        # A false keep of the negative-determiner
        # composition mechanism, not of subject naming:
        # availability does not touch it.
        self.assertAttested(
            "I", "find", "friend",
            "Well, these are useless complaints; I shall "
            "certainly find no friend on the wide ocean, "
            "nor even here in Archangel, among merchants "
            "and seamen.")


class TestFrameDeclarations(unittest.TestCase):
    def frames(self, lang):
        surface = pc.pack_language_surface_format2(
            ROOT / "packs" / f"lang-{lang}")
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
