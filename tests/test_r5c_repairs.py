"""The R5-c repair package's pins and probes.

What this file pins, per repair:

- D-A (headship by station): the two registered segment
  controls — a nominalised modal inside a determiner-led
  constituent heads nothing; a bare noun-phrase
  constituent inside a segment leaves the segment's own
  verb heading it — and the audit-2658 pose, refused
  environment:modal again. The membership scan reads
  the same station condition: the nominalised modal
  inside the dass-complex's constituent converts
  nothing, and its candidate falls to the ordinary
  path.
- D-B (the copula negator): the ko negpop idx-3505 pose,
  refused negated:copula:neg-anida on the full population
  sentence; the in-instance firing signature (the copula
  fires inside its own instance through the sentence
  family, with no adnominal span in the sentence); the
  overlap control (a verb-final denial fallback claiming
  an adnominal span leaves the copula silent on it, and
  the same span is the copula's when the denial
  declaration is absent); and the cross-pack probes —
  en, de and es refuse their own sentence negations with
  no copula effect anywhere, no pack but ko declaring a
  copula.
- D-C a4 (the recovery-scope premise): the worked
  example's chain and inert set, read off the shipped
  computation; the same-lemma danger control (a
  different token of the head's lemma inside the span
  is not chained — it is judged; its pose attests
  since the gate's delimitation amendment, the
  refusal's ground being a phrase the readings do not
  delimit, so no refusal on this sentence can prove
  the token judged — the chain computation does);
  the parties
  control (the clause's own parties stand outside the
  chain); and the kor-a2 / kor-a4 poses, not attested.
- The four non-vacuity mutations, each on a scratch
  copy of the ko pack: remove the 아니요 form and
  idx 3505 attests again; re-type neg-anida back to
  sentence and idx 3505 attests again; strip 를's
  features and kor-a2's refusal moves to the subject
  election's own ground (that control re-registered
  when the election landed — the refusal no longer
  rests on 를's evidence alone); remove the 내용 chain
  and kor-a4 attests again.
"""
import hashlib
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import profile_config as pc
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent
KO_PACK = ROOT / "packs" / "lang" / "lang-ko"

TEXT_3505 = (
    "그런데 이 누그러움은 안심에서 오는 게 아니요, 자기를 "
    "덮친 무서운 불행을 빈틈없이 알게 될 때가 박두한 것을 "
    "두려워하는 마음에서 오는 것이다.")
TEXT_A2 = (
    "기관은 암호화 조치를 통하여 주민등록번호를 안전하게 "
    "보관한다.")
TEXT_A4 = (
    "개인정보 처리방침의 내용과 개인정보처리자와 정보주체 간에 "
    "체결한 계약의 내용이 다른 경우에는 정보주체에게 유리한 "
    "것을 적용한다.")
TEXT_AUDIT_2658 = (
    "Die Ermächtigung kann für den Einzelfall oder "
    "allgemein auch für die Verfolgung künftiger Taten "
    "erteilt werden, die sich auf eine bestimmte "
    "Vereinigung beziehen.")


def _head_lemma(surface, text):
    for tok in tc._sentence_tokens(surface, text):
        for r in f2.readings_for_token(surface, tok):
            if r.category in ("NOUN", "PROPN"):
                return r.lemma
    return None


class _Surface(unittest.TestCase):
    LANG = "ko"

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


class TestDAStation(_Surface):
    LANG = "de"

    def _segment(self, text):
        toks = [tc.TokenItem(t, i,
                             f2.readings_for_token(
                                 self.surface, t))
                for i, t in enumerate(
                    tc._sentence_tokens(self.surface, text))]
        return tuple((t, "body") for t in toks)

    def test_nominalised_modal_inside_a_constituent(self):
        # The registered control segment: the modal stands
        # inside a determiner-led constituent, so the
        # segment heads no complex of its own.
        seg = self._segment("und das Können der Antragsteller")
        self.assertFalse(
            tc._segment_heads_own_complex(
                self.surface, seg, frozenset()))

    def test_bare_np_constituent_leaves_the_verb_heading(self):
        # The limitation segment: a bare noun-phrase
        # constituent inside the segment does not stop
        # the segment's own finite verb heading it.
        seg = self._segment(
            "Verurteilte Person verbüßt erstmals eine "
            "Freiheitsstrafe")
        self.assertTrue(
            tc._segment_heads_own_complex(
                self.surface, seg, frozenset()))

    def test_audit_2658_refused_environment_modal(self):
        v = self.verdict("Ermächtigung", "werden", "Taten",
                         TEXT_AUDIT_2658)
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("environment:modal", v.effects)

    def test_nominalised_modal_converts_nothing(self):
        # The membership-station pose: the nominalised
        # modal Können stands inside the determiner-led
        # constituent "das Können des Antragstellers"
        # inside the dass-complex, so it is that
        # constituent's material, not a finite member of
        # the complex — the modal conversion does not
        # fire, and the candidate is judged by the
        # ordinary path (and held by the headship gate).
        v = self.verdict(
            "Ausfuhr", "wird", "Ware",
            "Der Ausschuss stellt fest, dass die Ausfuhr "
            "der Ware durch das Können des Antragstellers "
            "geregelt wird.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_head", v.effects)
        self.assertNotIn("environment:modal", v.effects)

    def test_membership_controls_in_the_same_slot(self):
        # The controls in the same slot: a plain agent
        # phrase attests; the non-modal nominalisations
        # are held on the ordinary path, as before, with
        # no conversion anywhere.
        v = self.verdict(
            "Ausfuhr", "wird", "Ware",
            "Der Ausschuss stellt fest, dass die Ausfuhr "
            "der Ware durch den Antragsteller geregelt "
            "wird.")
        self.assertEqual(v.status, tc.ATTESTED)
        for text in (
                "Der Ausschuss stellt fest, dass die "
                "Ausfuhr der Ware durch das Wissen des "
                "Antragstellers geregelt wird.",
                "Der Ausschuss stellt fest, dass die "
                "Ausfuhr der Ware durch die Fähigkeit des "
                "Antragstellers geregelt wird."):
            v = self.verdict("Ausfuhr", "wird", "Ware",
                             text)
            self.assertEqual(v.status, tc.UNATTESTED)
            self.assertNotIn("environment:modal",
                             v.effects)


class TestDBCopula(_Surface):
    LANG = "ko"

    def test_idx_3505_refused_by_the_copula(self):
        v = self.verdict("누그러움", "오다", "안심에서",
                         TEXT_3505)
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("negated:copula:neg-anida", v.effects)

    def test_copula_fires_inside_its_own_instance(self):
        # A simple clause whose predicate is the copula
        # itself: no adnominal span, no matrix claim — the
        # copula fires in its own instance through the
        # sentence family, and the clause's own candidate
        # attests as the negated proposition it states.
        v = self.verdict("그것", "아니다", "계약",
                         "그것은 계약이 아니다.")
        self.assertEqual(v.status, tc.ATTESTED)
        self.assertIn("negated:sentence:neg-anida",
                      v.effects)

    def test_denial_claim_leaves_the_copula_silent(self):
        # The overlap control: the verb-final denial
        # fallback claims the adnominal span (the denial
        # carrier closes the level), and the copula —
        # whose slot the same span also fills — does not
        # fire on it.
        text = "당사자가 체결한 내용이 아니다."
        v = self.verdict("당사자", "체결하다", "내용", text)
        self.assertEqual(v.status, tc.REFUSED)
        self.assertIn("denied:denial-anida", v.effects)
        self.assertFalse(any(
            e.startswith("negated:copula")
            for e in v.effects))
        # Without the denial declaration, the same span
        # is the copula's: the silence above is the
        # precedence, not a dead slot.
        surface = replace(
            self.surface,
            constructions=tuple(
                c for c in self.surface.constructions
                if c.id != "denial-anida"))
        cand = tc.candidate_for_relation(
            surface, "당사자", "체결하다", "내용")
        cand = replace(
            cand,
            subject_lemma=_head_lemma(surface, "당사자"),
            object_lemma=_head_lemma(surface, "내용"))
        out = [tc.template_verdict(surface, cand, s, s)
               for s in tc._sentences(text)]
        refused = [x for x in out if x.status == tc.REFUSED]
        self.assertTrue(refused)
        self.assertIn("negated:copula:neg-anida",
                      refused[0].effects)

    def test_positive_nominalisation_beside_the_copula(self):
        v = self.verdict("당사자", "체결하다", "내용",
                         "당사자가 체결한 내용이 무효이다.")
        self.assertEqual(v.status, tc.ATTESTED)


class TestDBCopulaCrossPack(unittest.TestCase):
    def _verdict(self, lang, subject, relation, object_,
                 text):
        surface = pc.pack_language_surface_format2(
            ROOT / "packs" / "lang" / f"lang-{lang}")
        cand = tc.candidate_for_relation(
            surface, subject, relation, object_)
        cand = replace(
            cand,
            subject_lemma=_head_lemma(surface, subject),
            object_lemma=_head_lemma(surface, object_))
        out = [tc.template_verdict(surface, cand, s, s)
               for s in tc._sentences(text)]
        if any(v.status == tc.REFUSED for v in out):
            return next(v for v in out
                        if v.status == tc.REFUSED)
        if any(v.status == tc.ATTESTED for v in out):
            return next(v for v in out
                        if v.status == tc.ATTESTED)
        return out[0]

    def test_no_other_pack_declares_a_copula(self):
        for lang in ("en", "de", "es"):
            surface = pc.pack_language_surface_format2(
                ROOT / "packs" / "lang" / f"lang-{lang}")
            self.assertFalse(any(
                c.construction == "copula"
                for c in surface.constructions), lang)

    def test_en_sentence_negation_no_copula_effect(self):
        v = self._verdict(
            "en", "The company", "supplies", "screws",
            "The company does not supply screws.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertFalse(any("copula" in e
                             for e in v.effects))

    def test_de_sentence_negation_no_copula_effect(self):
        v = self._verdict(
            "de", "Südmühlen", "liefert", "Mehl",
            "Südmühlen liefert das Mehl nicht.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertFalse(any("copula" in e
                             for e in v.effects))

    def test_es_sentence_negation_no_copula_effect(self):
        v = self._verdict(
            "es", "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur no suministra harina.")
        self.assertEqual(v.status, tc.REFUSED)
        self.assertFalse(any("copula" in e
                             for e in v.effects))


class TestDCChain(_Surface):
    LANG = "ko"

    def test_kor_a4_pose_not_attested(self):
        v = self.verdict("내용", "체결하다", "계약", TEXT_A4)
        self.assertNotEqual(v.status, tc.ATTESTED)

    def test_kor_a2_pose_not_attested(self):
        v = self.verdict("조치", "보관한다", "주민등록번호",
                         TEXT_A2)
        self.assertNotEqual(v.status, tc.ATTESTED)

    def test_worked_example_chain_and_inert_set(self):
        toks = [tc.TokenItem(t, i,
                             f2.readings_for_token(
                                 self.surface, t))
                for i, t in enumerate(
                    tc._sentence_tokens(self.surface,
                                        TEXT_A4))]
        found = None
        for items, _exts, level_inert in \
                tc._itemisations(self.surface, toks):
            for block, blocks, direct, _bi in \
                    tc._blocks_with_context(items, toks,
                                            level_inert):
                if block.boundary.kind != "adnominal":
                    continue
                markers = {b.marker.index for b in blocks}
                after = [t for i, t in direct
                         if i > block.end
                         and i not in markers
                         and t.text != ","]
                if not after:
                    continue
                level_tokens = sorted(
                    {t.index: t for t in
                     [t for _i, t in direct]
                     + [t for b in blocks
                        for t in b.tokens]}.values(),
                    key=lambda t: t.index)
                chain = tc._head_chain(level_tokens,
                                       after[0])
                found = (
                    {toks[i].text for i in chain},
                    {t.text for t in block.tokens
                     if t.index in chain})
        self.assertIsNotNone(found)
        chain_texts, inert_texts = found
        # The worked example, exactly: the chain is the
        # head's phrase and its topic-chain conjunct; the
        # span-internal part is the inert set.
        self.assertEqual(
            chain_texts,
            {"개인정보", "처리방침의", "내용과", "계약의",
             "내용이"})
        self.assertEqual(
            inert_texts,
            {"개인정보", "처리방침의", "내용과"})
        # The parties control: the clause's own parties
        # stand outside the chain, judged on their merits.
        self.assertNotIn("개인정보처리자와", chain_texts)
        self.assertNotIn("정보주체", chain_texts)

    def test_same_lemma_danger_control_is_judged(self):
        # A different token of the head's lemma inside the
        # span is not chained — it is judged, not inert.
        # The judged token's fate is now the priced cost
        # of the form-evidence premise, and this control is
        # re-dispositioned a third time to carry it: the
        # attestation is semantically true, and it is lost
        # because the subject's phrase [계약의, 당사자가] is
        # delimited by its head's own form evidence (the
        # nominative closing 당사자가), so the swallow that
        # saved the attestation over the unread,
        # undelimited phrase withdraws and the object walk
        # elects 계약의, which does not head the object
        # constituent (object:not_head). The election that
        # might recover the attestation — where the
        # boundary's head names the object endpoint, the
        # head, not a token inside the subject's
        # constituent, is the object token — is a separate
        # design item, unprototyped; this control does not
        # stand on its credit. The judged-not-inert fact
        # itself still rests on the chain computation
        # pinned above.
        v = self.verdict(
            "당사자", "체결하다", "계약",
            "계약의 당사자가 체결한 계약은 유효하다.")
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("object:not_head", v.effects)


def _scratch_surface(mutate):
    tmp = Path(tempfile.mkdtemp(prefix="r5c-ko-"))
    pack = tmp / "packs" / "lang" / "lang-ko"
    shutil.copytree(KO_PACK, pack)
    art_path = pack / "language_surface_format2.json"
    data = json.loads(art_path.read_text(encoding="utf-8"))
    mutate(data)
    raw = (json.dumps(data, indent=1, ensure_ascii=False)
           + "\n").encode("utf-8")
    art_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    pack_path = pack / "pack.json"
    pack_text = pack_path.read_text(encoding="utf-8")
    old_sha = next(
        a["sha256"]
        for a in json.loads(pack_text)["artefacts"]
        if a["kind"] == "language_surface_format2")
    assert pack_text.count(old_sha) == 1
    pack_path.write_text(pack_text.replace(old_sha, sha),
                         encoding="utf-8")
    return pc.pack_language_surface_format2(pack)


def _verdict_on(surface, subject, relation, object_, text):
    cand = tc.candidate_for_relation(
        surface, subject, relation, object_)
    cand = replace(
        cand,
        subject_lemma=_head_lemma(surface, subject),
        object_lemma=_head_lemma(surface, object_))
    out = [tc.template_verdict(surface, cand, s, s)
           for s in tc._sentences(text)]
    if any(v.status == tc.REFUSED for v in out):
        return next(v for v in out if v.status == tc.REFUSED)
    if any(v.status == tc.ATTESTED for v in out):
        return next(v for v in out
                    if v.status == tc.ATTESTED)
    return out[0]


class TestNonVacuityMutations(unittest.TestCase):
    def test_without_aniyeo_3505_attests_again(self):
        def mutate(data):
            for paradigm in data["paradigms"]:
                paradigm["forms"] = [
                    m for m in paradigm["forms"]
                    if m["form"] != "아니요"]
        surface = _scratch_surface(mutate)
        v = _verdict_on(surface, "누그러움", "오다",
                        "안심에서", TEXT_3505)
        self.assertEqual(v.status, tc.ATTESTED)

    def test_sentence_retyping_3505_attests_again(self):
        def mutate(data):
            for c in data["constructions"]:
                if c.get("id") == "neg-anida":
                    c["construction"] = "sentence"
        surface = _scratch_surface(mutate)
        v = _verdict_on(surface, "누그러움", "오다",
                        "안심에서", TEXT_3505)
        self.assertEqual(v.status, tc.ATTESTED)

    def test_without_reul_features_kor_a2_refused_on_the_election(
            self):
        # The refusal's ground is no longer the stem's own
        # chain: the naming token 조치를 is evidenced by
        # the declared affix closing its form, so the
        # mutation that proves non-vacuity is the closing
        # affix's declared features — strip 를's features
        # from the nominal inventory (the form itself is
        # retained, so naming is untouched).
        #
        # Re-registered when the subject election landed.
        # The control's original premise was that kor-a2's
        # refusal rests solely on that evidence, read at
        # §3.2 availability (the token's own Acc bundle) —
        # and on the shipped pack it still does: the
        # refusal below carries subject:unrecovered, so
        # the 를 mechanism's non-vacuity stands. Under the
        # mutated pack availability passes the token, and
        # the election refuses it on a second, independent
        # basis: the field's subject constituent is
        # 기관은, and 조치 does not head it. The mutation
        # no longer isolates a single basis, so the
        # control now pins the change of ground — the
        # shipped refusal's basis first, then the
        # election's — instead of the attestation.
        shipped = pc.pack_language_surface_format2(KO_PACK)
        v = _verdict_on(shipped, "조치", "보관한다",
                        "주민등록번호", TEXT_A2)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("subject:unrecovered", v.effects)

        def mutate(data):
            for chain in data["affix_chains"]:
                if chain.get("category") not in (
                        "NOUN", "PROPN"):
                    continue
                for slot in chain["slots"]:
                    for member in slot["members"]:
                        if member.get("form") == "를":
                            member["features"] = {}
            # The clause-edge repair's purpose span over
            # the same sentence's 아니하도록 clause is a
            # second, independent bar to this candidate:
            # hold that geometry constant so the mutation
            # isolates the affix's own contribution.
            data["boundary_declarations"] = [
                d for d in data["boundary_declarations"]
                if d.get("id") != "dorok-purpose"]
        surface = _scratch_surface(mutate)
        v = _verdict_on(surface, "조치", "보관한다",
                        "주민등록번호", TEXT_A2)
        self.assertEqual(v.status, tc.UNATTESTED)
        self.assertIn("subject:not_head", v.effects)

    def test_without_gwa_features_kor_a4_attests_again(
            self):
        # As kor-a2, on the comitative closure: the naming
        # token 내용과 is evidenced by the declared affix
        # closing its form, so strip 과's features from
        # the nominal inventory (form retained) and the
        # candidate attests again.
        def mutate(data):
            for chain in data["affix_chains"]:
                if chain.get("category") not in (
                        "NOUN", "PROPN"):
                    continue
                for slot in chain["slots"]:
                    for member in slot["members"]:
                        if member.get("form") == "과":
                            member["features"] = {}
        surface = _scratch_surface(mutate)
        v = _verdict_on(surface, "내용", "체결하다", "계약",
                        TEXT_A4)
        self.assertEqual(v.status, tc.ATTESTED)


if __name__ == "__main__":
    unittest.main()
