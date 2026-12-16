"""Pins for the ko clause seam, the own-subject guard
realignment, and the decision-complement clause.

The seam pins are verdicts over sentences whose candidate
attested before the seam landed: an endpoint fills a role
of the anchor's clause only if no other clause's predicate
closes between the endpoint and the anchor inside their
shared segment, so each of these candidates is downgraded
with the seam's own effect and the seam's own log entry.

The adjunct-intervention pins carry the probe shapes —
fronted subject and fronted object, each with an
intervening concessive, conditional, quotative, or
temporal adjunct clause — at the verdicts the shipped
machinery and the seam give them today, so a future
pack-data change that brings such forms into flat segments
is caught instead of silently barring true roles.

The clause pins separate the decision-complement clause
from the seam: the registered fixture's complement
interior is sheltered (the attestation stands and the
clause's own log records the shelter), while a complement
interior the clause does not shelter still seams.
"""
import unittest
from pathlib import Path

from pipeline import profile_config as pc
from pipeline import template_core as tc

KO_PACK = Path(__file__).resolve().parent.parent \
    / "packs" / "lang" / "lang-ko"


class TestKoClauseSeam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = pc.pack_language_surface_format2(
            KO_PACK)

    def judged(self, subject, relation, object_, text):
        cand = tc.candidate_for_relation(
            self.surface, subject, relation, object_)
        seam_before = len(tc._SEAM_LOG)
        clause_before = len(tc._DECISION_COMPLEMENT_LOG)
        verdict = tc.template_verdict(
            self.surface, cand, text, text)
        return (verdict,
                len(tc._SEAM_LOG) - seam_before,
                len(tc._DECISION_COMPLEMENT_LOG)
                - clause_before)

    # -- the seam's four channels -------------------------

    def test_object_read_seam(self):
        # The date is the commencement clause's own
        # material; the later anchor cannot claim it as
        # its object across the read predicate that closes
        # the commencement clause.
        v, seam_fires, _ = self.judged(
            "대리점법", "반영함", "2016.12.23",
            "2) 대리점법이 2016.12.23.부터 시행되어, 사건 처리 "
            "실적은 2017년부터 반영함.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:clause_seam", v.effects)
        self.assertGreater(seam_fires, 0)

    def test_object_form_seam(self):
        # The quotative form token closes the complement
        # clause between the object and the anchor.
        v, seam_fires, clause_shelters = self.judged(
            "정부", "발표했다", "지원",
            "정부는 지원을 늘리겠다고 발표했다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:clause_seam", v.effects)
        self.assertGreater(seam_fires, 0)
        self.assertEqual(clause_shelters, 0)

    def test_subject_read_seam(self):
        # The fronted subject belongs to the first
        # clause; a read predicate of a second clause
        # closes between it and the anchor that claims it.
        v, seam_fires, _ = self.judged(
            "가치", "결정한다", "규범",
            "전통적 가치는 권위주의로 회귀하고 AI 알고리즘이 "
            "사회 규범을 결정한다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("subject:other_subject", v.effects)
        self.assertGreater(seam_fires, 0)

    def test_subject_form_seam(self):
        # The conditional form token closes the payment
        # clause between the fronted subject and the
        # anchor that claims it.
        v, seam_fires, _ = self.judged(
            "부모", "지원합니다", "원",
            "중위소득 50% 초과 100% 이하 가구의 경우 부모가 "
            "50만 원을 납입하면 정부가 그 두 배인 100만 원을 "
            "지원합니다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("subject:other_subject", v.effects)
        self.assertGreater(seam_fires, 0)

    # -- the guard realignment ----------------------------

    def test_guard_rejects_without_a_seam_fire(self):
        # The segment's own subject is an affix-carrying
        # head the realigned guard admits; the candidate
        # naming a later clause's subject-object pair is
        # refused by the guard alone — the seam's log
        # records no fire for this sentence.
        v, seam_fires, _ = self.judged(
            "4건", "발표했다", "7건",
            "이 가운데 디딤돌 주택자금 대출, 버팀목 전세자금 "
            "대출, 보금자리론 소득요건 완화 등 4건은 지난 8월 "
            "13일 부동산 대책에서 발표했으며, 이번 회의에서는 "
            "신규 과제 7건을 발표했다.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("subject:other_subject", v.effects)
        self.assertEqual(seam_fires, 0)

    # -- the decision-complement clause ------------------

    def test_fixture_complement_interior_is_sheltered(self):
        # The registered fixture (정부, 발표했다, 지원):
        # the seam does not fire on the complement
        # interior the clause shelters, the attestation
        # stands, and the shelter is on the clause's own
        # log, apart from the seam's accounting.
        v, seam_fires, clause_shelters = self.judged(
            "정부", "발표했다", "지원",
            "정부는 지원을 확대하기로 발표했다.")
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertEqual(seam_fires, 0)
        self.assertGreater(clause_shelters, 0)

    # -- adjunct-intervention probe shapes -----------------

    def test_fronted_subject_concessive_adjunct_attests(self):
        v, _, _ = self.judged(
            "정부", "마련한다", "지원책",
            "정부는 여건이 나빠도 지원책을 마련한다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_fronted_subject_temporal_adjunct_attests(self):
        v, _, _ = self.judged(
            "정부", "마련했다", "지원책",
            "정부는 시장이 안정된 뒤에 지원책을 마련했다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_fronted_subject_quotative_adjunct_attests(self):
        v, _, _ = self.judged(
            "정부", "마련했다", "지원책",
            "정부는 전문가가 필요하다고 판단해 지원책을 "
            "마련했다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_fronted_subject_conditional_anchor_refused(self):
        # A candidate whose anchor is the conditional
        # clause's own predicate is refused by the shipped
        # environment machinery; the seam does not fire.
        v, seam_fires, _ = self.judged(
            "정부", "마련하면", "지원책",
            "정부가 지원책을 마련하면 시장은 반응한다.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("identification_failure:myeon-cond",
                      v.effects)
        self.assertEqual(seam_fires, 0)

    def test_fronted_object_concessive_adjunct_attests(self):
        v, _, _ = self.judged(
            "정부", "마련했다", "지원책",
            "지원책을 정부가 여건이 나빠도 마련했다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_fronted_object_temporal_adjunct_attests(self):
        v, _, _ = self.judged(
            "정부", "마련했다", "지원책",
            "지원책을 정부가 회의 뒤에 마련했다.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_fronted_object_conditional_anchor_refused(self):
        v, seam_fires, _ = self.judged(
            "정부", "마련하면", "지원책",
            "지원책을 정부가 마련하면 시장은 반응한다.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("identification_failure:myeon-cond",
                      v.effects)
        self.assertEqual(seam_fires, 0)

    def test_fronted_object_inside_quotative_seams(self):
        # An object named inside a quotative complement
        # is the complement clause's own material; the
        # matrix anchor cannot claim it across the
        # quotative form token.
        v, seam_fires, _ = self.judged(
            "정부", "발표했다", "지원",
            "지원을 정부가 확대한다고 발표했다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:clause_seam", v.effects)
        self.assertGreater(seam_fires, 0)


if __name__ == "__main__":
    unittest.main()
