"""Language detection: the measured corpus the floors ship with.

The acceptance floors in pipeline/language_surface.py are
core constants, and this corpus is the measurement they were
fixed against (the frozen design fixes the floor form at
this stage, by measuring on exactly this population):

- in-set documents (en/es/de/ko) at document length and at
  quote length, which must be assigned their language;
- out-of-set Latin documents (pt/it/fr/nl), which must fall
  to the English default — in a closed candidate world an
  unshipped language is never force-assigned to a sibling;
- boilerplate-mixed documents (one language's furniture over
  another's body), which must be assigned the body's
  language.

The es/de/ko surfaces here are test fixtures: their
detection profiles are generated from training paragraphs
that are disjoint from every measured text (no measured
sentence appears in training), so the corpus measures
generalization, not recall. The shipped packs' own data is
authored with their stages; this corpus pins the mechanism
and the floors.

A separate regression class below pins the script stage's
boundary: a disjoint-script pack installed beside English
must be invisible to Latin documents — the script stage
excludes candidates, it does not identify a language on a
shared script.
"""
from __future__ import annotations

import dataclasses
import unittest

from pipeline import language_surface as ls

LATIN = (("0041", "005A", 1.0), ("0061", "007A", 1.0),
         ("00C0", "00FF", 1.0), ("0100", "017F", 1.0))
HANGUL = (("AC00", "D7A3", 1.0), ("1100", "11FF", 1.0),
          ("3130", "318F", 1.0))

EN_TRAIN = (
    "This agreement sets out the terms under which the company will "
    "provide the services described in the schedule. The parties "
    "agree that any amendment must be made in writing and signed by "
    "both of them. The term of this agreement is twelve months from "
    "the date of signature, renewable for successive periods unless "
    "either party gives notice to the contrary at least thirty days "
    "in advance. In the event of a material breach, the other party "
    "may terminate the agreement with immediate effect. The company "
    "shall keep confidential all information received in the course "
    "of performing this agreement, during its term and afterwards.")
EN_HINTS = ("the", "of", "and", "a", "an", "in", "to", "is",
            "shall", "any", "under", "this", "that", "with",
            "for", "from", "will", "may", "party", "agreement")
ES_TRAIN = (
    "El presente contrato establece las condiciones bajo las cuales "
    "la empresa prestará los servicios descritos en el anexo. Las "
    "partes acuerdan que cualquier modificación deberá constar por "
    "escrito y ser firmada por ambas. El plazo de vigencia será de "
    "doce meses contados desde la fecha de suscripción, renovable "
    "por períodos iguales salvo aviso en contrario con treinta "
    "días de antelación. En caso de incumplimiento, la parte "
    "afectada podrá resolver el contrato de pleno derecho. La "
    "empresa se obliga a mantener la confidencialidad de toda la "
    "información recibida durante la ejecución del presente "
    "instrumento y después de su terminación.")
ES_HINTS = ("el", "la", "los", "las", "de", "del", "que", "en",
            "una", "con", "por", "para", "este", "esta", "será",
            "podrá", "durante", "entre")
DE_TRAIN = (
    "Der vorliegende Vertrag regelt die Bedingungen, unter denen "
    "das Unternehmen die im Anhang beschriebenen Leistungen "
    "erbringt. Die Parteien vereinbaren, dass jede Änderung der "
    "Schriftform bedarf und von beiden Seiten zu unterzeichnen "
    "ist. Die Laufzeit beträgt zwölf Monate ab dem Datum der "
    "Unterzeichnung und verlängert sich jeweils um denselben "
    "Zeitraum, sofern keine der Parteien widerspricht. Bei einer "
    "wesentlichen Pflichtverletzung ist die andere Partei zur "
    "fristlosen Kündigung berechtigt. Das Unternehmen "
    "verpflichtet sich, alle während der Durchführung erhaltenen "
    "Informationen streng vertraulich zu behandeln.")
DE_HINTS = ("der", "die", "das", "und", "ist", "von", "mit",
            "sich", "eine", "einen", "wird", "bei", "nach",
            "über", "dass", "jede", "beiden", "zur")
KO_TRAIN = (
    "본 계약은 회사가 부속서에 기술된 서비스를 제공하는 조건을 규정한다. "
    "당사자는 모든 변경 사항이 서면으로 작성되고 양 당사자가 서명해야 한다는 데 "
    "동의한다. 계약 기간은 서명일로부터 십이 개월이며 어느 당사자도 반대하지 않는 한 "
    "동일한 기간으로 연장된다. 중대한 의무 위반이 있는 경우 상대방은 즉시 계약을 "
    "해지할 수 있다. 회사는 계약 이행 과정에서 취득한 모든 정보를 엄격하게 비밀로 "
    "유지해야 한다.")


def _fixture(lang, train, hints, scripts=LATIN):
    return dataclasses.replace(
        ls.ENGLISH, lang=lang, pack_id=f"lang-{lang}",
        detection=ls.DetectionData(
            scripts=scripts, hint_words=hints,
            profiles=tuple(ls.trigram_profile(train, 300))))


SURFACES = [_fixture("en", EN_TRAIN, EN_HINTS),
            _fixture("es", ES_TRAIN, ES_HINTS),
            _fixture("de", DE_TRAIN, DE_HINTS),
            _fixture("ko", KO_TRAIN, (), HANGUL)]

# (name, expected outcome, text); "default" = the English
# default, flagged defaulted — never a forced assignment.
CASES = [
    ("en-doc", "en",
     "The supplier shall deliver the goods within thirty days of "
     "the purchase order. If delivery is delayed beyond the "
     "agreed date, the buyer may cancel the order and claim a "
     "refund of any amounts already paid under this agreement. "
     "Neither party shall be liable for failures caused by "
     "events beyond its reasonable control. This agreement is "
     "governed by the laws of the state named in the schedule."),
    ("es-doc", "es",
     "El proveedor deberá entregar la mercancía en un plazo de "
     "treinta días desde la orden de compra. Si la entrega se "
     "retrasa más allá de la fecha acordada, el comprador podrá "
     "cancelar el pedido y reclamar la devolución de las "
     "cantidades ya abonadas en virtud del presente acuerdo. "
     "Ninguna de las partes será responsable por los "
     "incumplimientos derivados de causas ajenas a su control "
     "razonable."),
    ("de-doc", "de",
     "Der Lieferant hat die Ware innerhalb von dreißig Tagen "
     "nach der Bestellung zu liefern. Verzögert sich die "
     "Lieferung über den vereinbarten Termin hinaus, kann der "
     "Käufer die Bestellung stornieren und die Rückerstattung "
     "der bereits gezahlten Beträge verlangen. Keine der "
     "Parteien haftet für Ausfälle, die auf Umstände außerhalb "
     "ihrer angemessenen Kontrolle zurückzuführen sind."),
    ("ko-doc", "ko",
     "공급자는 구매 주문일로부터 삼십 일 이내에 물품을 인도해야 한다. 인도가 "
     "합의된 날짜를 초과하여 지연되는 경우 구매자는 주문을 취소하고 이미 지급한 "
     "금액의 환불을 청구할 수 있다. 어느 당사자도 합리적인 통제를 벗어난 사유로 "
     "인한 불이행에 대해 책임을 지지 않는다."),
    ("pt-doc", "default",
     "O fornecedor deverá entregar a mercadoria no prazo de "
     "trinta dias a contar da ordem de compra. Se a entrega "
     "atrasar além da data acordada, o comprador poderá cancelar "
     "o pedido e solicitar o reembolso dos valores já pagos ao "
     "abrigo do presente acordo. Nenhuma das partes será "
     "responsável por falhas causadas por eventos fora do seu "
     "controlo razoável."),
    ("it-doc", "default",
     "Il fornitore dovrà consegnare la merce entro trenta "
     "giorni dall'ordine di acquisto. Se la consegna subisce un "
     "ritardo oltre la data concordata, l'acquirente può "
     "annullare l'ordine e richiedere il rimborso degli importi "
     "già pagati ai sensi del presente accordo. Nessuna delle "
     "parti sarà responsabile per inadempienze causate da "
     "eventi al di fuori del suo ragionevole controllo."),
    ("fr-doc", "default",
     "Le fournisseur doit livrer la marchandise dans un délai "
     "de trente jours à compter de la commande. Si la livraison "
     "est retardée au-delà de la date convenue, l'acheteur peut "
     "annuler la commande et demander le remboursement des "
     "montants déjà payés au titre du présent accord. Aucune "
     "des parties ne sera responsable des manquements "
     "résultant de causes échappant à son contrôle raisonnable."),
    ("nl-doc", "default",
     "De leverancier dient de goederen binnen dertig dagen na "
     "de bestelling te leveren. Indien de levering wordt "
     "vertraagd tot na de overeengekomen datum, kan de koper de "
     "bestelling annuleren en terugbetaling vorderen van de "
     "reeds betaalde bedragen uit hoofde van deze overeenkomst. "
     "Geen van de partijen is aansprakelijk voor "
     "tekortkomingen die worden veroorzaakt door omstandigheden "
     "buiten haar redelijke controle."),
    ("en-quote", "en",
     "The supplier shall deliver the goods within thirty days "
     "of the purchase order."),
    ("es-quote", "es",
     "El proveedor deberá entregar la mercancía en un plazo de "
     "treinta días desde la orden de compra."),
    ("de-quote", "de",
     "Der Lieferant hat die Ware innerhalb von dreißig Tagen "
     "nach der Bestellung zu liefern."),
    ("pt-quote", "default",
     "O fornecedor deverá entregar a mercadoria no prazo de "
     "trinta dias a contar da ordem de compra."),
    ("mix-es", "es",
     "Supply Agreement. This document was prepared by the legal "
     "department. El proveedor deberá entregar la mercancía en "
     "un plazo de treinta días desde la orden de compra. Si la "
     "entrega se retrasa más allá de la fecha acordada, el "
     "comprador podrá cancelar el pedido y reclamar la "
     "devolución de las cantidades ya abonadas."),
    ("mix-de", "de",
     "Delivery Terms and Conditions. Version two. Der "
     "Lieferant hat die Ware innerhalb von dreißig Tagen nach "
     "der Bestellung zu liefern. Verzögert sich die Lieferung "
     "über den vereinbarten Termin hinaus, kann der Käufer die "
     "Bestellung stornieren und die Rückerstattung verlangen."),
    ("mix-en", "en",
     "Contrato de suministro. Documento interno. The supplier "
     "shall deliver the goods within thirty days of the "
     "purchase order. If delivery is delayed beyond the agreed "
     "date, the buyer may cancel the order and claim a refund "
     "of any amounts already paid under this agreement."),
    ("short-en", "en", "Payment is due within thirty days."),
    ("short-es", "es", "El pago vence en treinta días."),
    ("short-de", "de", "Die Zahlung ist in dreißig Tagen fällig."),
]


class TestDetectionCorpus(unittest.TestCase):
    def test_corpus_outcomes(self):
        for name, want, text in CASES:
            with self.subTest(case=name):
                outcome = ls.detect_language(text, SURFACES)
                if want == "default":
                    self.assertTrue(
                        outcome.defaulted,
                        f"{name}: expected the default, got "
                        f"{outcome.lang} (abs "
                        f"{outcome.absolute_evidence:.3f}, "
                        f"margin {outcome.margin:.3f})")
                    self.assertEqual(outcome.lang, "en")
                else:
                    self.assertFalse(outcome.defaulted,
                                     f"{name}: defaulted")
                    self.assertEqual(outcome.lang, want)

    def test_no_candidates_defaults(self):
        outcome = ls.detect_language("Any text at all.", [])
        self.assertTrue(outcome.defaulted)
        self.assertEqual(outcome.lang, "en")

    def test_unshipped_script_defaults(self):
        # Cyrillic text in a Latin/Hangul candidate world: no
        # script evidence at all — the default, never a guess.
        outcome = ls.detect_language(
            "П\u043e\u0441т\u0430вщик д\u043eлж\u0435н "
            "п\u043e\u0441т\u0430вить т\u043eв\u0430\u0440 в "
            "т\u0435ч\u0435ни\u0435 т\u0440идц\u0430ти дн\u0435й "
            "\u0441 д\u0430ты з\u0430к\u0430з\u0430.", SURFACES)
        self.assertTrue(outcome.defaulted)

    def test_shipped_english_surface_detects_english(self):
        text = dict((n, t) for n, _w, t in CASES)["en-doc"]
        outcome = ls.detect_language(text, [ls.ENGLISH])
        self.assertFalse(outcome.defaulted)
        self.assertEqual(outcome.lang, "en")

    def test_shipped_english_surface_defaults_spanish(self):
        # With English the only installed surface, a Spanish
        # document must record the default, not a detection:
        # its function-word rate against the English hints is
        # far below the floor.
        text = dict((n, t) for n, _w, t in CASES)["es-doc"]
        outcome = ls.detect_language(text, [ls.ENGLISH])
        self.assertTrue(outcome.defaulted)
        self.assertEqual(outcome.lang, "en")


class TestDetectionWithDisjointScriptPack(unittest.TestCase):
    """English plus one disjoint-script pack — the candidate
    world a Korean pack's installation creates. The script
    stage may rule the Hangul candidate out for a Latin
    document, but Latin is a shared script (the default
    surface's own, and the script of languages with no
    pack), so ruling out is not identifying: the Latin
    leader must earn its assignment in the within-script
    stage, and script share must not appear as its
    evidence."""

    EN_KO = (SURFACES[0], SURFACES[3])

    def _text(self, name):
        return dict((n, t) for n, _w, t in CASES)[name]

    def test_unshipped_latin_documents_default(self):
        # In-set siblings of the full corpus (es, de) are
        # unshipped in this candidate world, and the
        # out-of-set Latin documents (pt, it, fr, nl) were
        # never shipped anywhere: all of them land on the
        # default, none wears an English detection.
        for name in ("es-doc", "de-doc", "pt-doc", "it-doc",
                     "fr-doc", "nl-doc"):
            with self.subTest(case=name):
                outcome = ls.detect_language(
                    self._text(name), self.EN_KO)
                self.assertTrue(
                    outcome.defaulted,
                    f"{name}: expected the default, got "
                    f"{outcome.lang} (abs "
                    f"{outcome.absolute_evidence:.3f}, "
                    f"margin {outcome.margin:.3f})")
                self.assertEqual(outcome.lang, "en")

    def test_latin_quotes_default(self):
        for name in ("es-quote", "pt-quote", "de-quote",
                     "short-es"):
            with self.subTest(case=name):
                outcome = ls.detect_language(
                    self._text(name), self.EN_KO)
                self.assertTrue(outcome.defaulted,
                                f"{name}: expected the default")
                self.assertEqual(outcome.lang, "en")

    def test_genuine_english_detects_on_within_evidence(self):
        for name in ("en-doc", "en-quote", "short-en"):
            with self.subTest(case=name):
                outcome = ls.detect_language(
                    self._text(name), self.EN_KO)
                self.assertFalse(outcome.defaulted,
                                 f"{name}: defaulted")
                self.assertEqual(outcome.lang, "en")
                # The evidence is the within-script stage's
                # profile evidence. The script share of any
                # Latin document in this candidate world is
                # 1.000; it must not be what is recorded.
                self.assertLess(outcome.absolute_evidence, 1.0)
                self.assertLess(outcome.margin, 1.0)

    def test_disjoint_script_document_still_detects(self):
        # The script class stays decisive where the script
        # identifies the language: Hangul is Korean's alone
        # in this candidate world.
        outcome = ls.detect_language(self._text("ko-doc"),
                                     self.EN_KO)
        self.assertFalse(outcome.defaulted)
        self.assertEqual(outcome.lang, "ko")

    def test_the_pack_is_invisible_to_latin_documents(self):
        # Beside the shipped English surface, installing the
        # disjoint-script pack changes no Latin outcome —
        # language, defaulted flag, or the evidence numbers.
        with_pack = [ls.ENGLISH, SURFACES[3]]
        for name in ("en-doc", "es-doc", "pt-doc", "nl-doc"):
            with self.subTest(case=name):
                alone = ls.detect_language(
                    self._text(name), [ls.ENGLISH])
                beside = ls.detect_language(
                    self._text(name), with_pack)
                self.assertEqual(beside.lang, alone.lang)
                self.assertEqual(beside.defaulted,
                                 alone.defaulted)
                self.assertEqual(beside.absolute_evidence,
                                 alone.absolute_evidence)
                self.assertEqual(beside.margin, alone.margin)


class TestSurfaceForPair(unittest.TestCase):
    def test_document_language_when_quote_is_neutral(self):
        # A quote of names and numbers carries no evidence of
        # its own: the document's language governs.
        surfaces = {s.lang: s for s in SURFACES}
        surf = ls.surface_for_pair(
            "Acme GmbH, 12,000 units, 2024.", "de", surfaces)
        self.assertEqual(surf.lang, "de")

    def test_embedded_korean_quote_uses_its_own_script(self):
        surfaces = {s.lang: s for s in SURFACES}
        surf = ls.surface_for_pair(
            "공급자는 물품을 인도해야 한다", "en", surfaces)
        self.assertEqual(surf.lang, "ko")

    def test_spanish_quote_in_english_document(self):
        surfaces = {s.lang: s for s in SURFACES}
        surf = ls.surface_for_pair(
            "El proveedor deberá entregar la mercancía en un "
            "plazo de treinta días desde la orden de compra.",
            "en", surfaces)
        self.assertEqual(surf.lang, "es")

    def test_single_surface_set(self):
        surf = ls.surface_for_pair(
            "anything at all", "en", {"en": ls.ENGLISH})
        self.assertEqual(surf.lang, "en")

    def test_numerals_carry_no_evidence(self):
        # §4.2's numeral/unit rule, pinned as mechanism: a
        # candidate whose declared evidence would single it
        # out on digits alone — the same letter inventory as
        # its pair, plus a profile containing a digit
        # trigram and a script range covering the digits —
        # still earns no evidence from a numeral token. The
        # quote's words are shared and single out nobody, so
        # the document's language governs. (When the scan
        # consulted non-letter characters, the digit was
        # unique to this candidate and singled it out.)
        plain = _fixture("zz", ES_TRAIN, ES_HINTS)
        digit = dataclasses.replace(
            plain, lang="num", pack_id="lang-num",
            detection=ls.DetectionData(
                scripts=(*LATIN, ("0030", "0039", 1.0)),
                hint_words=ES_HINTS,
                profiles=(*tuple(
                    ls.trigram_profile(ES_TRAIN, 300)),
                    "111")))
        surfaces = {"num": digit, "zz": plain}
        surf = ls.surface_for_pair(
            "el 111 contrato", "zz", surfaces)
        self.assertEqual(surf.lang, "zz")

    def test_empty_set_is_the_english_default(self):
        surf = ls.surface_for_pair("anything", "de", {})
        self.assertEqual(surf.lang, "en")


if __name__ == "__main__":
    unittest.main()
