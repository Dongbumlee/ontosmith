"""The German language pack (lang-de).

The pack ships as a draft: its surface artefact is authored
and validated, it resolves through the ordinary pack
machinery, per-candidate routing selects it for German
quotes, and the gate path consumes its scoped-polarity data
through the §1.3 mechanism. The in-force decision belongs
to the stage-6 verdict (conformance record D-1). What is
pinned here is the data and the live seam behaviour over
it — pack validation, the payload identity, detection and
routing, the comparison pipeline's composition, closed
expansions and no-fold spelling positions, the stem
machinery (one suffix_strip entry over the German ending
set, with the bare -e desinence withheld) running over the
declared data, the scoped mechanism's German shapes
(verb-final subordinate negation, the weder…noch frame,
and the clause-final-nicht boundary recorded as a
mechanism finding), and the inventory audit against the
published MACSS trigger list.

The corpus-level consequences are pinned in
tests/test_lang_de_conformance.py.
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
PACK_DIR = ROOT / "packs" / "lang" / "lang-de"


def _pack_artefact() -> tuple[dict, dict]:
    manifest = profile_config.load_pack_manifest(PACK_DIR)
    art = next(a for a in manifest["artefacts"]
               if a["kind"] == "language_surface")
    raw = (ROOT / art["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == art["sha256"]
    return manifest, json.loads(raw.decode("utf-8"))


def _de() -> ls.Surface:
    surf = profile_config.pack_language_surface(PACK_DIR)
    assert surf is not None
    return surf


class TestGermanPack(unittest.TestCase):
    def test_pack_dir_validates(self):
        self.assertEqual(pack_schema.validate_pack_dir(PACK_DIR),
                         [])

    def test_pack_is_in_force(self):
        # In force at 0.2.0: the pack re-earned in_force at
        # the redesign's re-verification (R5-c), conditional
        # on the merge package, which executed; the 0.2.3
        # freeze declares the composition en, de and ko
        # in force. The 0.2.0 bump was the format-2 surface
        # landing beside the format-1 surface as a second
        # pinned artefact.
        manifest = profile_config.load_pack_manifest(PACK_DIR)
        self.assertEqual(manifest["status"], "in_force")
        self.assertEqual(manifest["pack_version"], "0.2.0")

    def test_payload_is_the_minimal_metadata(self):
        cfg = profile_config.pack_setup_config(PACK_DIR)
        self.assertEqual(cfg, {"family": "lang-de",
                               "language": "de",
                               "pack_id": "lang-de",
                               "pack_version": "0.2.0",
                               "profile_version": 1})

    def test_surface_resolves_through_the_pack_machinery(self):
        surf = _de()
        self.assertEqual(surf.lang, "de")
        self.assertEqual(surf.pack_id, "lang-de")
        manifest, _ = _pack_artefact()
        self.assertEqual(surf.pack_version,
                         manifest["pack_version"])
        self.assertEqual(surf.token_strategy,
                         "unicode_word_runs")
        self.assertTrue(surf.scoped_polarity)
        self.assertTrue(surf.word_cut_check)
        # No subject inheritance, no subject requirement:
        # German is not pro-drop, and the different-subject
        # reading does the exclusion work instead.
        self.assertFalse(surf.subject_inheritance)
        self.assertFalse(surf.subject_required)
        self.assertEqual(surf.denial_match_unit, "sentence")
        self.assertEqual(surf.sentence_boundaries, ".!?\n")
        self.assertEqual(len(surf.garbled_relations), 11)
        self.assertIn("hat", surf.garbled_relations)
        self.assertIn("ist der", surf.garbled_relations)

    def test_surface_carries_the_declared_inventories(self):
        surf = _de()
        plain = [n for n in surf.negators
                 if n.form == "token" and not n.concord_group]
        self.assertEqual(
            {(n.surface, n.polarity, n.direction)
             for n in plain},
            {("nicht", "negative", "pre"),
             ("nie", "negative", "pre"),
             ("niemals", "negative", "pre"),
             ("nichts", "negative", "pre"),
             ("niemand", "negative", "pre"),
             ("nirgends", "negative", "pre"),
             ("keineswegs", "negative", "pre"),
             ("keinesfalls", "negative", "pre")})
        determiners = [n for n in surf.negators
                       if n.form == "determiner"]
        self.assertEqual(
            [n.paradigm for n in determiners],
            [("kein", "keine", "keinen", "keinem", "keiner",
              "keines"), ("keinerlei",)])
        self.assertEqual(
            [(f.open, f.close, f.polarity)
             for f in surf.paired_frames],
            [("weder", "noch", "negative")])
        self.assertEqual(len(surf.denial_frames), 19)
        self.assertEqual(
            sum(1 for f in surf.denial_frames
                if f.kind == "surface"), 8)
        self.assertEqual(
            {f.surface for f in surf.denial_frames
             if f.kind == "verb"},
            {"bestreitet", "bestreiten", "bestritt",
             "bestritten", "leugnet", "leugnen", "leugnete",
             "leugneten", "verneint", "verneinen",
             "verneinte"})
        self.assertEqual(
            {(e.negator, e.rescue, e.reading)
             for e in surf.lookalikes},
            {("nicht nur", "sondern auch", "affirmative"),
             ("nicht", "sondern", "affirmative"),
             ("nicht selten", "selten", "affirmative"),
             ("nicht unwesentlich", "unwesentlich",
              "affirmative"),
             ("nicht zuletzt", "zuletzt", "affirmative")})
        self.assertEqual(
            surf.clause_connectors,
            ("aber", "sondern", "und", "oder", "während",
             "obwohl", "weil", "denn"))
        self.assertEqual(
            [(m.surface, m.match)
             for m in surf.conditional_markers],
            [("wenn", "token"), ("falls", "token"),
             ("sofern", "token")])
        self.assertEqual(len(surf.modal_surfaces), 26)
        self.assertEqual(len(surf.report_verbs), 21)
        self.assertEqual(surf.interrogative_pairs, ())
        self.assertEqual(len(surf.accent_exception_pairs), 5)
        # The closed function classes whose phantom stem
        # forms break named operations are protected; the
        # corpus nouns are not (record D-1).
        self.assertEqual(
            surf.protected_forms,
            frozenset({"kein", "keine", "keinen", "keinem",
                       "keiner", "keines", "keinerlei",
                       "nicht"}))
        # The deliberate emptinesses of record D-1: no
        # token-unit NPI surfaces, no quantifier holds, no
        # licenser frames (German declares no concord
        # members to license), no stem alternations (the
        # alternation decision rides stage 6).
        self.assertEqual(surf.npi_surfaces, ())
        self.assertEqual(surf.quantifier_holds, ())
        self.assertEqual(surf.licenser_frames, ())
        for entry in surf.predicate_forms:
            self.assertEqual(entry.stem_alternations, ())
        self.assertEqual(len(surf.closed_expansions), 5)
        self.assertEqual(len(surf.detection.profiles), 300)
        self.assertEqual(len(surf.detection.hint_words), 59)

    def test_language_pack_dirs_finds_the_pack(self):
        self.assertIn(PACK_DIR,
                      profile_config.language_pack_dirs(ROOT))
        surfaces = profile_config.resolved_language_surfaces(
            ROOT)
        self.assertEqual(surfaces["de"], _de())


class TestComparisonPipeline(unittest.TestCase):
    def setUp(self):
        self.de = _de()

    def test_tokenize_keeps_umlaut_tokens(self):
        self.assertEqual(
            ls.tokenize("Südmühlen liefert Mehl an "
                        "Bäckereien.", self.de),
            ["Südmühlen", "liefert", "Mehl", "an",
             "Bäckereien"])

    def test_nfd_input_composes(self):
        nfd = "Su\u0308dmu\u0308hlen liefert Mehl."
        self.assertEqual(
            ls.comparison_norm(nfd, self.de),
            "südmühlen liefert mehl.")

    def test_closed_expansion_applies(self):
        self.assertEqual(
            ls.comparison_norm("Südmühlen liefert Stoﬀ.",
                               self.de),
            "südmühlen liefert stoff.")

    def test_eszett_is_not_folded(self):
        # The design's spelling position: ß and ss are
        # distinct spellings of distinct lexemes here —
        # Masse does not name Maße, and the Swiss ss
        # spelling does not name the ß form.
        self.assertNotEqual(
            ls.comparison_norm("Maße", self.de),
            ls.comparison_norm("Masse", self.de))
        self.assertNotEqual(
            ls.comparison_norm("Großhändler", self.de),
            ls.comparison_norm("Grosshändler", self.de))
        self.assertNotEqual(
            ls.comparison_norm("Müller", self.de),
            ls.comparison_norm("Mueller", self.de))

    def test_detection_picks_german(self):
        surfaces = profile_config.resolved_language_surfaces(
            ROOT)
        contract = (
            "Der Lieferant hat die Ware innerhalb von "
            "dreißig Tagen nach der Bestellung zu liefern. "
            "Verzögert sich die Lieferung über den "
            "vereinbarten Termin hinaus, kann der Käufer "
            "die Bestellung stornieren und die "
            "Rückerstattung der bereits gezahlten Beträge "
            "verlangen.")
        outcome = ls.detect_language(
            contract, list(surfaces.values()))
        self.assertEqual(outcome.lang, "de")
        self.assertFalse(outcome.defaulted)

    def test_out_of_set_latin_defaults(self):
        # Dutch is Latin-script and close to German, but it
        # is not in the shipped set: the default, never a
        # forced assignment.
        surfaces = profile_config.resolved_language_surfaces(
            ROOT)
        dutch = (
            "De leverancier dient de goederen binnen dertig "
            "dagen na de bestelling te leveren. Indien de "
            "levering wordt vertraagd tot na de "
            "overeengekomen datum, kan de koper de "
            "bestelling annuleren en terugbetaling vorderen "
            "van de reeds betaalde bedragen uit hoofde van "
            "deze overeenkomst.")
        outcome = ls.detect_language(
            dutch, list(surfaces.values()))
        self.assertTrue(outcome.defaulted)
        self.assertEqual(outcome.lang, "en")

    def test_routing_picks_the_quote_language(self):
        surfaces = profile_config.resolved_language_surfaces(
            ROOT)
        quote = "Südmühlen liefert Mehl an Bäckereien."
        surface = ls.surface_for_pair(quote, "en", surfaces)
        self.assertEqual(surface.lang, "de")


class TestStemMachineryOverPackData(unittest.TestCase):
    """Form recognition over the single suffix_strip entry:
    the German ending set, the withheld bare -e, and the
    protected function words."""

    def setUp(self):
        self.de = _de()

    def _matches(self, relation: str, token: str) -> bool:
        shape = adj._relation_shape(relation, self.de)
        return bool(adj._stem_pairs_for(token, self.de,
                                        shape.stems))

    def test_infinitive_and_present_forms_recognised(self):
        for token in ("liefert", "liefern", "lieferst",
                      "liefert"):
            self.assertTrue(
                self._matches("liefert", token), token)

    def test_weak_preterite_recognised(self):
        self.assertTrue(self._matches("liefert", "lieferte"))
        self.assertTrue(self._matches("liefert", "lieferten"))

    def test_bare_e_desinence_is_not_declared(self):
        # The bare -e ending is withheld (the lang-es -o
        # precedent): first-person present and Konjunktiv-I
        # forms in -e form no occurrence and fail closed;
        # their collision rate is stage 6's measurement.
        self.assertFalse(self._matches("liefert", "liefere"))
        self.assertEqual(
            adj._stem_candidates("liefere", self.de), set())

    def test_protected_forms_form_no_occurrence(self):
        # kein would strip to kei, nicht to nich: both are
        # protected, so the determiner and the negator
        # never appear as phantom verb forms.
        self.assertEqual(
            adj._stem_candidates("keine", self.de), set())
        self.assertEqual(
            adj._stem_candidates("nicht", self.de), set())

    def test_participle_is_not_a_form_of_the_finite_stem(self):
        # The reach gap the corpus records as residue:
        # geliefert strips to geliefer, and no prefix
        # operation relates the ge- participle to liefert.
        self.assertFalse(
            self._matches("liefert", "geliefert"))

    def test_strong_preterite_is_not_a_form(self):
        # Ablaut is a stem alternation; none are declared,
        # so trug forms no occurrence for trägt.
        self.assertFalse(self._matches("trägt", "trug"))


class TestScopedMechanism(unittest.TestCase):
    def setUp(self):
        self.de = _de()

    def test_word_cut_quote_is_truncated(self):
        cls = adj.quote_failure_class(
            "Südmühlen liefert Meh",
            "Südmühlen", "liefert", "Mehl",
            "Südmühlen liefert Mehl.", surface=self.de)
        self.assertEqual(cls, "truncated_quote")

    def test_verb_final_subordinate_negation_vetoes(self):
        # In the verb-final subordinate clause the negator
        # stands immediately before the verb form, so the
        # adjacency binding forms the occurrence the
        # main-clause shapes cannot.
        quote = ("Es ist bekannt, dass Südmühlen das Mehl "
                 "nicht liefert.")
        self.assertFalse(adj.relation_attested(
            "liefert", quote, surface=self.de,
            subject="Südmühlen", object_="Mehl"))
        # The faithful negated candidate attests: the
        # negated-relation shape composes with the
        # verb-final occurrence — its winner span is read
        # by extent, not by token order, so the negator
        # token standing after the stem token in the
        # relation's own spelling is the occurrence's
        # negator, not extra content.
        self.assertTrue(adj.relation_attested(
            "liefert nicht", quote, surface=self.de,
            subject="Südmühlen", object_="Mehl"))

    def test_mittelfeld_negator_negates_the_clause(self):
        # A Mittelfeld negator after the finite verb forms
        # no adjacent occurrence either; the widening reads
        # it on the clause's predicate, so the plain
        # candidate is refused and the faithful negated
        # candidate attests.
        quote = "Südmühlen liefert niemals Mehl."
        self.assertFalse(adj.relation_attested(
            "liefert", quote, surface=self.de,
            subject="Südmühlen", object_="Mehl"))
        self.assertTrue(adj.relation_attested(
            "liefert niemals", quote, surface=self.de,
            subject="Südmühlen", object_="Mehl"))

    def test_determiner_in_relation_composes(self):
        # A candidate whose relation carries the negating
        # determiner requests the determiner's proposition:
        # the clause that negates its object attests it,
        # and the clause that leaves the object affirmative
        # refuses it — the plain candidate reads the same
        # pair from the other side.
        negated = "Südmühlen liefert kein Mehl."
        plain = "Südmühlen liefert Mehl."
        self.assertTrue(adj.relation_attested(
            "liefert kein", negated, surface=self.de,
            subject="Südmühlen", object_="Mehl"))
        self.assertFalse(adj.relation_attested(
            "liefert kein", plain, surface=self.de,
            subject="Südmühlen", object_="Mehl"))
        self.assertFalse(adj.relation_attested(
            "liefert", negated, surface=self.de,
            subject="Südmühlen", object_="Mehl"))
        self.assertTrue(adj.relation_attested(
            "liefert", plain, surface=self.de,
            subject="Südmühlen", object_="Mehl"))

    def test_determiner_scan_stops_at_its_head_noun(self):
        # The dative phrase scopes its own head: keinem
        # Händler negates the recipient, and the object
        # that follows the closed phrase is not the
        # determiner's to bind — the plain candidate
        # attests.
        self.assertTrue(adj.relation_attested(
            "liefert",
            "Südmühlen liefert keinem Händler Mehl.",
            surface=self.de, subject="Südmühlen",
            object_="Mehl"))
        # Inside the headed phrase a modifier may
        # intervene: the scan crosses the adjective and
        # binds the object it heads.
        self.assertFalse(adj.relation_attested(
            "liefert",
            "Südmühlen liefert kein frisches Mehl.",
            surface=self.de, subject="Südmühlen",
            object_="Mehl"))
        # The head's own PP material still belongs to the
        # phrase: a subject named inside it is the negated
        # argument.
        self.assertFalse(adj.relation_attested(
            "liefert",
            "Keine Tochtergesellschaft von Südmühlen "
            "liefert Mehl.",
            surface=self.de, subject="Südmühlen",
            object_="Mehl"))

    def test_paired_frame_vetoes_both_disjuncts(self):
        quote = "Südmühlen liefert weder Mehl noch Stärke."
        for obj in ("Mehl", "Stärke"):
            self.assertFalse(adj.relation_attested(
                "liefert", quote, surface=self.de,
                subject="Südmühlen", object_=obj), obj)

    def test_conditional_sentence_does_not_attest(self):
        self.assertFalse(adj.relation_attested(
            "liefert",
            "Wenn Südmühlen Mehl liefert, steigt der "
            "Preis.", surface=self.de, subject="Südmühlen",
            object_="Mehl"))

    def test_modal_surface_excludes_its_clause(self):
        self.assertFalse(adj.relation_attested(
            "liefert", "Südmühlen kann Mehl liefern.",
            surface=self.de, subject="Südmühlen",
            object_="Mehl"))

    def test_clause_final_nicht_negates_the_clause(self):
        # Main-clause Satznegation places nicht after the
        # definite object. §1.3 states no adjacency
        # requirement and names clause-final nicht the
        # sentence-negation signature: the negator forms
        # no adjacent occurrence, so it contributes its
        # polarity to the clause's predicate occurrence —
        # the plain candidate is refused and the negated
        # candidate attests, the pair distinguished.
        self.assertFalse(adj.relation_attested(
            "liefert", "Südmühlen liefert das Mehl nicht.",
            surface=self.de, subject="Südmühlen",
            object_="Mehl"))
        self.assertTrue(adj.relation_attested(
            "liefert nicht",
            "Südmühlen liefert das Mehl nicht.",
            surface=self.de, subject="Südmühlen",
            object_="Mehl"))

    def test_widened_donor_negator_scopes_to_the_donors_object(self):
        # Step 4 computes the inherited predicate's
        # polarity per object: the clause-final negator in
        # the donor clause negates the donor's own named
        # object, so the elliptical clause affirming the
        # other object under the inherited predicate
        # attests — while the donor's own object stays
        # refused, read in the donor clause itself.
        quote = "Südmühlen liefert das Mehl nicht, aber Stärke."
        self.assertTrue(adj.relation_attested(
            "liefert", quote, surface=self.de,
            subject="Südmühlen", object_="Stärke"))
        self.assertFalse(adj.relation_attested(
            "liefert", quote, surface=self.de,
            subject="Südmühlen", object_="Mehl"))

    def test_mittelfeld_donor_negator_scopes_the_same_way(self):
        # A loose Mittelfeld negator in the donor is the
        # same widened realization standing beside the
        # verb, not a bound one: scoped to the donor's
        # object, it leaves the inheriting candidate
        # attested and its own object refused.
        quote = "Südmühlen liefert niemals Mehl, aber Stärke."
        self.assertTrue(adj.relation_attested(
            "liefert", quote, surface=self.de,
            subject="Südmühlen", object_="Stärke"))
        self.assertFalse(adj.relation_attested(
            "liefert", quote, surface=self.de,
            subject="Südmühlen", object_="Mehl"))

    def test_determiner_donor_negation_stays_per_object(self):
        # The determiner route's accounting, unchanged:
        # keine binds the object it heads, the sibling
        # object inherits the affirmative predicate.
        quote = "Südmühlen liefert keine Stärke, aber Mehl."
        self.assertTrue(adj.relation_attested(
            "liefert", quote, surface=self.de,
            subject="Südmühlen", object_="Mehl"))
        self.assertFalse(adj.relation_attested(
            "liefert", quote, surface=self.de,
            subject="Südmühlen", object_="Stärke"))

    def test_widened_donor_negator_on_the_candidates_object_refuses(self):
        # Where the donor names the candidate's own
        # object, its widened negator negates this
        # candidate's proposition: nothing is scoped away,
        # and the elliptical clause repeating the object
        # does not attest it.
        quote = ("Südmühlen liefert die Stärke nicht, "
                 "aber Stärke in Säcken.")
        self.assertFalse(adj.relation_attested(
            "liefert", quote, surface=self.de,
            subject="Südmühlen", object_="Stärke"))


class TestInventoryAudit(unittest.TestCase):
    """The MACSS completeness audit (conformance record
    D-2): the published German negation trigger list from
    the MACSS project (DFKI; Cotik et al. 2016), checked
    against the declared inventories. The archived list
    carries 512 tagged entries — PREN 97, POST 41, CONJ
    242, PSEU 107, PREP 12, POSP 12, POSN 1 (the paper
    describes 506 triggers). The audit's unit is the class
    and the position: a clinical list's frequencies do not
    bound a general pack's inventory, but every class the
    list attests is either declared or carried as a stated
    position."""

    # Negation heads over the list's PREN + POST entries
    # (138 entries), counted on the archived list.
    HEAD_COUNTS: ClassVar[dict] = {
        "nicht": 50, "kein-": 50, "ohne": 8,
        "ausschliessen": 6, "nie": 3, "niemals": 3,
        "other": 18}
    # The kein- paradigm forms attested as trigger heads.
    KEIN_HEADS: ClassVar[set] = {
        "kein", "keine", "keinen", "keinem", "keiner",
        "keines"}
    # Denial verbs attested in the list's negation classes.
    DENIAL_HEADS: ClassVar[set] = {
        "bestreitet", "bestritt", "bestreiten", "verneint",
        "verneinte"}

    def setUp(self):
        self.de = _de()

    def _cue_union(self) -> set[str]:
        surf = self.de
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

    def test_syntactic_core_is_declared_in_full(self):
        plain = {n.surface for n in self.de.negators
                 if n.form == "token" and not n.concord_group}
        self.assertIn("nicht", plain)
        self.assertIn("nie", plain)
        self.assertIn("niemals", plain)
        paradigm = {form for n in self.de.negators
                    for form in n.paradigm}
        # Every paradigm form the list attests as a head
        # is declared, and the paradigm is the full
        # six-form declension.
        self.assertTrue(self.KEIN_HEADS <= paradigm)

    def test_denial_verbs_are_carried_as_verb_frames(self):
        verbs = {f.surface for f in self.de.denial_frames
                 if f.kind == "verb"}
        self.assertTrue(self.DENIAL_HEADS <= verbs)
        # leugnen is declared from the design's denial-verb
        # inventory; the clinical list attests bestreiten
        # and verneinen instead — both are carried.
        self.assertIn("leugnet", verbs)

    def test_ohne_is_not_a_cue(self):
        # ohne heads 8 of the list's triggers, as a
        # privative preposition scoping a noun phrase, not
        # a proposition: the pack takes no cue from it
        # (the lang-es excepto/salvo parallel, record D-2).
        self.assertNotIn("ohne", self._cue_union())

    def test_absence_predicates_are_content(self):
        # The ausschliessen family and the finding-absence
        # phrases (nicht vorhanden, nicht nachweisbar) are
        # clinical content predicates; their negator is
        # declared, the predicates are not cues.
        cues = self._cue_union()
        for surface in ("ausgeschlossen", "auszuschliessen",
                        "vorhanden", "nachweisbar"):
            self.assertNotIn(surface, cues)

    def test_pseudo_class_positions(self):
        # PSEU (107 entries): the list's own nicht nur is
        # carried as a lookalike; the gram-negativ family
        # is clinical morphology, not a cue.
        lookalikes = {e.negator for e in self.de.lookalikes}
        self.assertIn("nicht nur", lookalikes)
        self.assertNotIn("gram-negativ", self._cue_union())

    def test_speculation_classes_are_not_cued(self):
        # PREP/POSP/POSN (25 entries) mark speculation and
        # epistemic uncertainty (unwahrscheinlich, nicht
        # bekannt), not negation: no cue is taken from
        # them.
        plain = {n.surface for n in self.de.negators
                 if n.form == "token"}
        self.assertNotIn("unwahrscheinlich", plain)
        frames = {f.surface for f in self.de.denial_frames
                  if f.surface}
        self.assertNotIn("nicht bekannt", frames)

    def test_conj_class_is_carried_by_the_connectors(self):
        # CONJ is the list's largest class (242 entries),
        # the termination class: in general prose its role
        # is carried by the clause-connector inventory, not
        # by enumerating the list's clinical variants; the
        # list's own first exemplar is aber.
        self.assertIn("aber", self.de.clause_connectors)
        self.assertIn("sondern", self.de.clause_connectors)


if __name__ == "__main__":
    unittest.main()
