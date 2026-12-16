"""Pins for the ko clause-edge declarations.

Each pin is a verdict over an authored sentence, in the
corpus style: a subordinate or coordinate clause's
material is judged in its own instance, under its
kind's conversion — asserted adjunct content attests
through its own instance, excluded environments refuse
the candidates that name their material, and a matrix
candidate whose endpoints stand in its own clause is
untouched by the carve.
"""
import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc

KO_PACK = Path(__file__).resolve().parent.parent \
    / "packs" / "lang" / "lang-ko"


def _head_lemma(surface, text):
    for tok in tc._sentence_tokens(surface, text):
        for r in f2.readings_for_token(surface, tok):
            if r.category in ("NOUN", "PROPN"):
                return r.lemma
    return None


class TestKoClauseEdges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = pc.pack_language_surface_format2(
            KO_PACK)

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

    def test_causal_clause_attests_in_its_own_instance(self):
        # The -eoseo clause is asserted: its own candidate
        # attests, judged in the clause's own instance.
        v = self.verdict(
            "정부", "발표했다", "정책",
            "정부가 정책을 발표해서 시장은 반응했다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_causal_material_does_not_compose_onto_matrix(self):
        # The matrix subject cannot take the causal
        # clause's predicate and object as its own.
        v = self.verdict(
            "시장", "발표했다", "정책",
            "정부가 정책을 발표해서 시장은 반응했다.")
        self.assertEqual(v.status, tc.UNATTESTED)

    def test_simultaneous_clause_attests_in_its_own_instance(self):
        v = self.verdict(
            "그", "읽었다", "책",
            "그는 책을 읽으면서 음악을 들었다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_coordination_first_conjunct_attests(self):
        v = self.verdict(
            "위원회", "검토했다", "보고서",
            "위원회는 보고서를 검토했으며, 후속 조치를 논의했다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_interrogative_complement_leaves_matrix_untouched(self):
        # The embedded question is the matrix verb's
        # complement, not its asserted content: the
        # matrix candidate attests on its own clause.
        v = self.verdict(
            "장관", "검토했다", "방안",
            "장관은 방안이 적절한지 검토했다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_decision_complement_leaves_matrix_untouched(self):
        v = self.verdict(
            "정부", "발표했다", "지원",
            "정부는 지원을 확대하기로 발표했다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_conditional_adjunct_refuses_as_environment(self):
        # The -geodeun adjunct is not asserted: a
        # candidate naming its proposition is refused
        # as environment.
        v = self.verdict(
            "정부", "발표했다", "정책",
            "정부가 정책을 발표하거든 시장은 반응할 것이다.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:adverbial", v.effects)

    def test_quoted_material_refuses_as_environment(self):
        # Quoted content is reported speech: the bare
        # candidate naming it is refused as environment,
        # and the matrix candidate cannot take the
        # quoted object as its own.
        v = self.verdict(
            "정부", "발표했다", "정책",
            "장관은 \"정부가 정책을 발표했다\"고 말했다.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:quotative", v.effects)
        v = self.verdict(
            "장관", "말했다", "정책",
            "장관은 \"정부가 정책을 발표했다\"고 말했다.")
        self.assertEqual(v.status, tc.UNATTESTED)


if __name__ == "__main__":
    unittest.main()
