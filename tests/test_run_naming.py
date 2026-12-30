"""Run naming (PROPN-MECHANISM-DESIGN §5): the
citation-form path of the one naming rule, generalised
from a single token to a run of consecutive tokens.

The gate this file fixes (§8): names coined at gate
time, verified absent from every pack's data, corpora
and tests in the tree — Vantara Kestrel (en), Lorenz
Hahnebach (de), Nerea Altube (es), 도담 전자 (ko),
蓝桥公司 (zh). For each pack the positive twin (the
name standing as a verbatim run names the endpoint at
the run's last token) and the negative twins (partial
standing, reordered tokens, standing inside a larger
token, standing only in another sentence — none of
them names) are pinned at the naming layer, and the
verdict layer is pinned where the full path attests.

The ship-probe names of EN-INVENTORY-DESIGN (Mara Voss,
Alder & Finch) are pinned at the naming layer too: that
is the layer this mechanism closes (§9 — their
predicate gaps are the en vehicle's, not naming's).
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from pipeline import format2_surface as f2
from pipeline import template_core as tc

ROOT = Path(__file__).resolve().parent.parent


def _surface(code: str) -> f2.Format2Surface:
    data = json.loads(
        (ROOT / "packs" / "lang" / f"lang-{code}"
         / "language_surface_format2.json").read_text(
            encoding="utf-8"))
    return f2.format2_surface_from_artefact(
        data, pack_id=f"lang-{code}", pack_version="0.1.0",
        artefact_sha256="0" * 64)


def _tokens(surface, sentence: str):
    return [tc._token_item(surface, text, i,
                           f2.readings_for_token(surface,
                                                 text))
            for i, text in enumerate(
                tc._sentence_tokens(surface, sentence))]


def _names_anywhere(surface, sentence: str,
                    endpoint: str) -> bool:
    items = _tokens(surface, sentence)
    lemmas = tc.endpoint_lemmas(surface, endpoint, None)
    return any(tc.run_names_endpoint(surface, items, pos,
                                     endpoint, lemmas)
               for pos in range(len(items)))


def _verdict(surface, subject, relation, object_, text):
    cand = tc.candidate_for_relation(surface, subject,
                                     relation, object_)
    return tc.template_verdict(surface, cand, text, text)


class _PackCases:
    code = ""
    name = ""
    sentence = ""
    partial = ""
    reordered = ""
    other_sentence = ""
    fused_token = ""

    @classmethod
    def setUpClass(cls):
        cls.surface = _surface(cls.code)

    def test_the_verbatim_run_names(self):
        items = _tokens(self.surface, self.sentence)
        lemmas = tc.endpoint_lemmas(self.surface,
                                    self.name, None)
        self.assertEqual(lemmas, frozenset())
        self.assertTrue(any(
            tc.run_names_endpoint(self.surface, items, pos,
                                  self.name, lemmas)
            for pos in range(len(items))))

    def test_partial_standing_names_nothing(self):
        self.assertFalse(_names_anywhere(
            self.surface, self.partial, self.name))

    def test_reordered_tokens_name_nothing(self):
        self.assertFalse(_names_anywhere(
            self.surface, self.reordered, self.name))

    def test_inside_a_larger_token_names_nothing(self):
        # The endpoint string standing inside one larger
        # token, closed by material that is no declared
        # affix of the pack: token-boundary alignment is
        # the rule's substance, so this names nothing.
        token = tc.TokenItem(self.fused_token, 0,
                             frozenset())
        self.assertFalse(tc.run_names_endpoint(
            self.surface, [token], 0, self.name,
            frozenset()))

    def test_standing_only_elsewhere_names_nothing(self):
        self.assertFalse(_names_anywhere(
            self.surface, self.other_sentence, self.name))


class TestEnRunNaming(_PackCases, unittest.TestCase):
    code = "en"
    name = "Vantara Kestrel"
    sentence = "Vantara Kestrel supplies screws."
    partial = "Vantara supplies screws."
    reordered = "Kestrel Vantara supplies screws."
    other_sentence = "The company supplies screws."
    fused_token = "Vantarakestrelx"

    def test_the_verdict_attests(self):
        v = _verdict(self.surface, self.name, "supplies",
                     "screws", self.sentence)
        self.assertEqual(v.status, tc.ATTESTED)

    def test_the_partial_verdict_does_not_attest(self):
        v = _verdict(self.surface, self.name, "supplies",
                     "screws", self.partial)
        self.assertEqual(v.status, tc.UNATTESTED)

    def test_the_reordered_verdict_does_not_attest(self):
        v = _verdict(self.surface, self.name, "supplies",
                     "screws", self.reordered)
        self.assertEqual(v.status, tc.UNATTESTED)


class TestDeRunNaming(_PackCases, unittest.TestCase):
    code = "de"
    name = "Lorenz Hahnebach"
    sentence = "Lorenz Hahnebach liefert Mehl."
    partial = "Lorenz liefert Mehl."
    reordered = "Hahnebach Lorenz liefert Mehl."
    other_sentence = "Die Firma liefert Mehl."
    fused_token = "Lorenzhahnebachx"

    def test_the_verdict_attests(self):
        v = _verdict(self.surface, self.name, "liefert",
                     "Mehl", self.sentence)
        self.assertEqual(v.status, tc.ATTESTED)


class TestEsRunNaming(_PackCases, unittest.TestCase):
    # The naming layer closes for es; the verdict layer
    # is not pinned here — the instantiation carve admits
    # no unread phrase material to the subject zone, so a
    # citation-path phrase subject's run never reaches
    # the subject station. That admission is another
    # layer's doctrine, recorded as this vehicle's
    # residual in PROPN-IMPL-PROGRESS.
    code = "es"
    name = "Nerea Altube"
    sentence = "Nerea Altube suministra harina."
    partial = "Nerea suministra harina."
    reordered = "Altube Nerea suministra harina."
    other_sentence = "La empresa suministra harina."
    fused_token = "Nereaaltubex"


class TestKoRunNaming(_PackCases, unittest.TestCase):
    code = "ko"
    name = "도담 전자"
    sentence = "도담 전자는 양극재를 공급한다."
    partial = "도담은 양극재를 공급한다."
    reordered = "전자 도담은 양극재를 공급한다."
    other_sentence = "푸른소재는 양극재를 공급한다."
    fused_token = "도담전자제품"

    def test_the_verdict_attests(self):
        v = _verdict(self.surface, self.name, "공급한다",
                     "양극재", self.sentence)
        self.assertEqual(v.status, tc.ATTESTED)


class TestZhRunNaming(_PackCases, unittest.TestCase):
    code = "zh"
    name = "蓝桥公司"
    sentence = "蓝桥公司保护环境。"
    partial = "蓝桥保护环境。"
    reordered = "公司蓝桥保护环境。"
    other_sentence = "政府保护环境。"
    fused_token = "蓝桥公司旁边"

    def test_the_verdict_attests(self):
        v = _verdict(self.surface, self.name, "保护",
                     "环境", self.sentence)
        self.assertEqual(v.status, tc.ATTESTED)


class TestShipProbeNames(unittest.TestCase):
    """The ship-probe endpoints of EN-INVENTORY-DESIGN,
    closed at the naming layer (§8)."""

    @classmethod
    def setUpClass(cls):
        cls.surface = _surface("en")

    def test_mara_voss_names(self):
        self.assertTrue(_names_anywhere(
            self.surface, "Mara Voss supplies screws.",
            "Mara Voss"))

    def test_alder_and_finch_names(self):
        # The ampersand is not token material: the name
        # stands as the run of its two word tokens, and
        # the endpoint's citation form is read into the
        # same space by the same stream.
        self.assertTrue(_names_anywhere(
            self.surface, "Alder & Finch supplies screws.",
            "Alder & Finch"))


class TestNamingIsNotAttestation(unittest.TestCase):
    """§6's boundary, on the en surface: naming is an
    existence check, and the predicate layer still
    carries the relation's truth. A common-noun endpoint
    is named by the same rule — that is not a leak,
    because nothing is attested by naming alone."""

    @classmethod
    def setUpClass(cls):
        cls.surface = _surface("en")

    def test_a_common_noun_endpoint_names_by_run(self):
        self.assertTrue(_names_anywhere(
            self.surface,
            "Vantara Kestrel supplies the screws.",
            "the screws"))

    def test_a_named_object_attests_when_it_stands(self):
        v = _verdict(self.surface, "Vantara Kestrel",
                     "supplies", "the screws",
                     "Vantara Kestrel supplies the screws.")
        self.assertEqual(v.status, tc.ATTESTED)

    def test_an_absent_object_is_not_attested(self):
        # Both endpoints' naming is open, yet the object
        # does not stand in the quote: no attestation is
        # manufactured by the subject's naming.
        v = _verdict(self.surface, "Vantara Kestrel",
                     "supplies", "the screws",
                     "Vantara Kestrel supplies the bolts.")
        self.assertEqual(v.status, tc.UNATTESTED)

    def test_a_different_predicate_is_not_attested(self):
        # Both endpoints stand verbatim; the relation the
        # quote carries is another one. Naming opened no
        # path around the predicate layer.
        v = _verdict(self.surface, "Vantara Kestrel",
                     "assembles", "screws",
                     "Vantara Kestrel supplies screws.")
        self.assertEqual(v.status, tc.UNATTESTED)


class TestSingleTokenRunIsTheStandingRule(unittest.TestCase):
    """A run of one token is the standing citation-form
    rule unchanged — the generalisation did not move the
    single-token boundary in either direction."""

    @classmethod
    def setUpClass(cls):
        cls.surface = _surface("de")

    def test_citation_equality_still_names(self):
        token = tc.TokenItem("Acme", 0, frozenset())
        self.assertTrue(tc.run_names_endpoint(
            self.surface, [token], 0, "Acme", frozenset()))
        self.assertTrue(tc.token_names_endpoint(
            self.surface, token, "Acme", frozenset()))

    def test_containment_still_names_nothing(self):
        token = tc.TokenItem("AcmeCorp", 0, frozenset())
        self.assertFalse(tc.run_names_endpoint(
            self.surface, [token], 0, "Acme", frozenset()))
        self.assertFalse(tc.token_names_endpoint(
            self.surface, token, "Acme", frozenset()))


if __name__ == "__main__":
    unittest.main()
