"""The Spanish language pack (lang-es).

The pack ships as a draft: its surface artefact is authored
and validated, it resolves through the ordinary pack
machinery, per-candidate routing selects it for Spanish
quotes, and the gate path consumes its scoped-polarity data
through the §1.3 mechanism. The in-force decision belongs
to the stage-6 verdict (conformance record E-1). What is
pinned here is the data and the live seam behaviour over
it — pack validation, the payload identity, detection and
routing, the comparison pipeline's composition and closed
expansions, the stem machinery (citation-form stripping,
form recognition across the tense families, and the
conjugation-class split that refuses subjunctive forms)
running over the declared data, and the inventory audit
against the published NUBes frame.

The corpus-level consequences are pinned in
tests/test_lang_es_conformance.py.
"""
import hashlib
import json
import unittest
from pathlib import Path
from typing import ClassVar

from pipeline import adjudication as adj
from pipeline import language_surface as ls
from pipeline import pack_schema, profile_config

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "packs" / "lang" / "lang-es"


def _pack_artefact() -> tuple[dict, dict]:
    manifest = profile_config.load_pack_manifest(PACK_DIR)
    art = next(a for a in manifest["artefacts"]
               if a["kind"] == "language_surface")
    raw = (ROOT / art["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == art["sha256"]
    return manifest, json.loads(raw.decode("utf-8"))


def _es() -> ls.Surface:
    surf = profile_config.pack_language_surface(PACK_DIR)
    assert surf is not None
    return surf


class TestSpanishPack(unittest.TestCase):
    def test_pack_dir_validates(self):
        self.assertEqual(pack_schema.validate_pack_dir(PACK_DIR),
                         [])

    def test_pack_is_a_draft(self):
        # Draft at 0.2.0: the pack is assembled and its data
        # is live for resolution, but the in-force flip is
        # the stage-6 verdict's, recorded at E-1. The 0.2.0
        # bump is the format-2 surface landing beside the
        # format-1 surface as a second pinned artefact.
        manifest = profile_config.load_pack_manifest(PACK_DIR)
        self.assertEqual(manifest["status"], "draft")
        self.assertEqual(manifest["pack_version"], "0.2.0")

    def test_payload_is_the_minimal_metadata(self):
        cfg = profile_config.pack_setup_config(PACK_DIR)
        self.assertEqual(cfg, {"family": "lang-es",
                               "language": "es",
                               "pack_id": "lang-es",
                               "pack_version": "0.2.0",
                               "profile_version": 1})

    def test_surface_resolves_through_the_pack_machinery(self):
        surf = _es()
        self.assertEqual(surf.lang, "es")
        self.assertEqual(surf.pack_id, "lang-es")
        manifest, _ = _pack_artefact()
        self.assertEqual(surf.pack_version,
                         manifest["pack_version"])
        self.assertEqual(surf.token_strategy,
                         "unicode_word_runs")
        self.assertTrue(surf.scoped_polarity)
        self.assertTrue(surf.word_cut_check)
        # The pro-drop profile: no subject inheritance, no
        # subject requirement — the different-subject
        # reading does the exclusion work instead.
        self.assertFalse(surf.subject_inheritance)
        self.assertFalse(surf.subject_required)
        self.assertEqual(surf.denial_match_unit, "sentence")
        self.assertEqual(surf.sentence_boundaries, ".!?\n")
        self.assertEqual(len(surf.garbled_relations), 17)
        self.assertIn("hay", surf.garbled_relations)
        self.assertIn("fue", surf.garbled_relations)

    def test_surface_carries_the_declared_inventories(self):
        surf = _es()
        plain = [n for n in surf.negators
                 if n.form == "token" and not n.concord_group]
        self.assertEqual(
            {(n.surface, n.polarity, n.direction)
             for n in plain},
            {("no", "negative", "pre"),
             ("sin", "negative", "pre")})
        members = [n for n in surf.negators
                   if n.concord_group == "es-nwords"]
        self.assertEqual(
            {n.surface for n in members if n.form == "token"},
            {"nadie", "nada", "nunca", "jamás", "tampoco",
             "ni"})
        determiner = next(n for n in members
                          if n.form == "determiner")
        self.assertEqual(
            determiner.paradigm,
            ("ningún", "ninguno", "ninguna", "ningunos",
             "ningunas"))
        self.assertEqual(len(surf.denial_frames), 24)
        self.assertEqual(
            sum(1 for f in surf.denial_frames
                if f.kind == "surface"), 16)
        self.assertEqual(
            {f.surface for f in surf.denial_frames
             if f.kind == "verb"},
            {"niega", "niegan", "negó", "negaron", "desmiente",
             "desmienten", "desmintió", "desmintieron"})
        self.assertEqual(len(surf.lookalikes), 10)
        self.assertEqual(
            surf.licenser_frames,
            ("sin", "sin que", "antes de", "antes de que",
             "más que", "menos que", "no hay quien"))
        self.assertEqual(
            [(m.surface, m.match)
             for m in surf.conditional_markers],
            [("si", "token")])
        self.assertEqual(len(surf.modal_surfaces), 10)
        self.assertEqual(len(surf.report_verbs), 19)
        self.assertEqual(surf.interrogative_pairs,
                         (("¿", "?"), ("¡", "!")))
        self.assertEqual(len(surf.accent_exception_pairs), 10)
        # The deliberate emptinesses of record E-1: no
        # protected forms, no token-unit NPI surfaces, no
        # quantifier holds, no stem alternations.
        self.assertEqual(surf.protected_forms, frozenset())
        self.assertEqual(surf.npi_surfaces, ())
        self.assertEqual(surf.quantifier_holds, ())
        for entry in surf.predicate_forms:
            self.assertEqual(entry.stem_alternations, ())
        self.assertEqual(len(surf.closed_expansions), 5)
        self.assertEqual(len(surf.detection.profiles), 300)
        self.assertEqual(len(surf.detection.hint_words), 49)

    def test_language_pack_dirs_finds_the_pack(self):
        self.assertIn(PACK_DIR,
                      profile_config.language_pack_dirs(ROOT))
        surfaces = profile_config.resolved_language_surfaces(
            ROOT)
        self.assertEqual(surfaces["es"], _es())


class TestComparisonPipeline(unittest.TestCase):
    def setUp(self):
        self.es = _es()

    def test_tokenize_spanish_sentence(self):
        self.assertEqual(
            ls.tokenize("Molinos del Sur no suministra "
                        "harina.", self.es),
            ["Molinos", "del", "Sur", "no", "suministra",
             "harina"])

    def test_nfd_input_composes(self):
        nfd = "Molinos del Sur suministra almidón."
        self.assertEqual(
            ls.comparison_norm(nfd, self.es),
            "molinos del sur suministra almidón.")

    def test_closed_expansion_applies(self):
        self.assertEqual(
            ls.comparison_norm("la oﬁcina central",
                               self.es),
            "la oficina central")

    def test_detection_picks_spanish(self):
        surfaces = profile_config.resolved_language_surfaces(
            ROOT)
        contract = (
            "El proveedor deberá entregar la mercancía en un "
            "plazo de treinta días desde la orden de compra. "
            "Si la entrega se retrasa más allá de la fecha "
            "acordada, el comprador podrá cancelar el pedido "
            "y reclamar la devolución de las cantidades ya "
            "abonadas en virtud del presente acuerdo.")
        outcome = ls.detect_language(
            contract, list(surfaces.values()))
        self.assertEqual(outcome.lang, "es")
        self.assertFalse(outcome.defaulted)

    def test_routing_picks_the_quote_language(self):
        surfaces = profile_config.resolved_language_surfaces(
            ROOT)
        quote = "Molinos del Sur no suministra almidón."
        surface = ls.surface_for_pair(quote, "en", surfaces)
        self.assertEqual(surface.lang, "es")


class TestStemMachineryOverPackData(unittest.TestCase):
    """Form recognition over the three conjugation-class
    entries: 24 endings each, indicative and future series
    plus infinitive, gerund and participle."""

    def setUp(self):
        self.es = _es()

    def _matches(self, relation: str, token: str) -> bool:
        shape = adj._relation_shape(relation, self.es)
        return bool(adj._stem_pairs_for(token, self.es,
                                        shape.stems))

    def test_citation_ending_strips_to_the_stem(self):
        self.assertEqual(
            adj._stem_candidates("suministra", self.es),
            {("suministr", 0)})
        self.assertEqual(
            adj._stem_candidates("recibe", self.es),
            {("recib", 1), ("recib", 2)})

    def test_present_and_past_forms_recognised(self):
        for token in ("suministra", "suministran", "suministró",
                      "suministraba", "suministrará",
                      "suministrado", "suministrando",
                      "suministrar"):
            self.assertTrue(
                self._matches("suministra", token), token)

    def test_subjunctive_forms_match_nothing(self):
        # The class split is the refusal: suministre strips
        # under the -er entry, never under the relation's
        # -ar entry; reciba strips under -ar, never under
        # -er/-ir.
        self.assertFalse(
            self._matches("suministra", "suministre"))
        self.assertFalse(self._matches("recibe", "reciba"))
        self.assertFalse(
            self._matches("suministra", "suministrara"))

    def test_first_person_desinence_is_not_declared(self):
        # Record E-1 decision 3: the bare -o desinence is
        # not in any table, so the noun suministro and the
        # first-person verb form alike form no occurrence.
        self.assertEqual(
            adj._stem_candidates("suministro", self.es), set())
        self.assertFalse(
            adj.relation_attested(
                "suministra",
                "El suministro de harina se realiza a granel.",
                surface=self.es, subject="Molinos del Sur",
                object_="harina"))


class TestScopedMechanism(unittest.TestCase):
    def setUp(self):
        self.es = _es()

    def test_word_cut_quote_is_truncated(self):
        cls = adj.quote_failure_class(
            "Molinos del Sur suministra hari",
            "Molinos del Sur", "suministra", "harina",
            "Molinos del Sur suministra harina.",
            surface=self.es)
        self.assertEqual(cls, "truncated_quote")

    def test_conditional_sentence_does_not_attest(self):
        self.assertFalse(adj.relation_attested(
            "suministra",
            "Si Molinos del Sur suministra harina, el precio "
            "bajará.", surface=self.es,
            subject="Molinos del Sur", object_="harina"))

    def test_modal_surface_excludes_its_clause(self):
        self.assertFalse(adj.relation_attested(
            "suministra",
            "Molinos del Sur podría suministrar harina.",
            surface=self.es, subject="Molinos del Sur",
            object_="harina"))

    def test_orphan_member_is_unresolved(self):
        # A postverbal member with no governing plain
        # negator refuses both readings.
        self.assertFalse(adj.relation_attested(
            "suministra",
            "Molinos del Sur suministra harina nunca.",
            surface=self.es, subject="Molinos del Sur",
            object_="harina"))
        self.assertFalse(adj.relation_attested(
            "no suministra",
            "Molinos del Sur suministra harina nunca.",
            surface=self.es, subject="Molinos del Sur",
            object_="harina"))


class TestInventoryAudit(unittest.TestCase):
    """The NUBes completeness audit (conformance record
    E-2): the published frame's classes checked against the
    declared inventories. The frame fixture is the
    double-annotated sample of 96 clinical documents from
    Vicomtech's NUBes corpus: NegSynMarker 613 tokens / 7
    types, NegLexMarker 138 / 68, NegMorMarker 34 / 14.
    The audit's unit is the class: a clinical sample's
    frequencies do not bound a general pack's inventory."""

    FRAME_SYNTACTIC: ClassVar[dict] = {
        "no": 414, "sin": 193, "nunca": 2, "tampoco": 1,
        "excepto": 1, "salvo": 1, "ninguna de las dos": 1}
    FRAME_LEXICAL_TOP: ClassVar[dict] = {
        "niega": 8, "falta de": 7, "ausencia de": 3,
        "imposibilidad para": 6}
    FRAME_MORPHOLOGICAL: ClassVar[dict] = {
        "afebril": 7, "asintomático": 6, "asintomática": 4,
        "desorientado": 4, "inestabilidad": 3}

    def setUp(self):
        self.es = _es()

    def _cue_union(self) -> set[str]:
        surf = self.es
        out: set[str] = set()
        for n in surf.negators:
            if n.surface:
                out.add(n.surface)
            out.update(n.paradigm)
        for f in surf.denial_frames:
            if f.surface:
                out.add(f.surface)
        out.update(e.negator for e in surf.lookalikes)
        out.update(surf.licenser_frames)
        out.update(m.surface for m in surf.conditional_markers)
        out.update(m.surface for m in surf.modal_surfaces)
        out.update(surf.report_verbs)
        return out

    def test_syntactic_class_core_is_declared(self):
        plain = {n.surface for n in self.es.negators
                 if n.form == "token" and not n.concord_group}
        members = {n.surface for n in self.es.negators
                   if n.concord_group}
        paradigm = {form for n in self.es.negators
                    for form in n.paradigm}
        self.assertIn("no", plain)
        self.assertIn("sin", plain)
        self.assertIn("nunca", members)
        self.assertIn("tampoco", members)
        # The frame's one determiner span is carried by its
        # head's paradigm form.
        self.assertIn("ninguna", paradigm)

    def test_syntactic_class_beyond_the_sample_is_declared(self):
        # The class, not the sample: the n-words the
        # clinical documents barely show are declared in
        # full.
        members = {n.surface for n in self.es.negators
                   if n.concord_group}
        paradigm = {form for n in self.es.negators
                    for form in n.paradigm}
        self.assertTrue(
            {"nadie", "nada", "ni", "jamás"} <= members)
        self.assertTrue(
            {"ningún", "ninguno", "ningunas"} <= paradigm)

    def test_exception_prepositions_are_not_cues(self):
        # excepto / salvo scope a noun phrase, not a
        # proposition's polarity: the pack takes no cue
        # from them (record E-2).
        cues = self._cue_union()
        self.assertNotIn("excepto", cues)
        self.assertNotIn("salvo", cues)

    def test_sin_carries_both_roles(self):
        plain = {n.surface for n in self.es.negators
                 if n.form == "token" and not n.concord_group}
        self.assertIn("sin", plain)
        self.assertIn("sin", self.es.licenser_frames)

    def test_lexical_class_is_not_a_cue_class(self):
        # The open lexical class is undeclared by position;
        # its one systematic member in the frame, niega, is
        # carried as a verb-headed denial entry instead.
        cues = self._cue_union()
        for surface in ("falta de", "ausencia de",
                        "imposibilidad para"):
            self.assertNotIn(surface, cues)
        self.assertIn(
            "niega",
            {f.surface for f in self.es.denial_frames
             if f.kind == "verb"})

    def test_morphological_class_is_not_a_cue_class(self):
        cues = self._cue_union()
        for surface in self.FRAME_MORPHOLOGICAL:
            self.assertNotIn(surface, cues)


if __name__ == "__main__":
    unittest.main()
