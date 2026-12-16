"""Language surfaces: the English pack extraction.

The attestation gate's English surface data — the garbled
set, the stopword set, the token rule, the sentence
boundaries — used to be compiled-in constants in
pipeline/adjudication.py. It now ships as the lang-en
language pack's pinned surface artefact, consumed through
pipeline.language_surface as the gate's default Surface.

Pinned here:
- the shipped pack loads through the ordinary pack machinery
  (manifest, payload, schema) and its artefact resolves to
  exactly the default surface the gate runs with;
- the package-internal fallback copy is byte-identical to
  the pack artefact, so the two can never drift;
- the gate actually consumes the surface (a modified surface
  changes verdicts), it does not merely carry it;
- artefact validation refuses malformed data fail-closed;
- ASCII equivalence: on a fixed corpus of ASCII
  relation/quote pairs drawn from the existing fixtures, the
  surface-driven gate returns exactly what the
  pre-extraction rule returned, case by case. The
  pre-extraction rule is reimplemented below from the
  constants it carried, in the shape of
  tests/test_search_language_arms.py's pinned token stream.
"""
import copy
import hashlib
import json
import re
import string
import unicodedata
import unittest
from dataclasses import replace
from pathlib import Path

from pipeline import adjudication as adj
from pipeline import language_surface as ls
from pipeline import pack_schema, profile_config
from pipeline.proposer import norm_ws

ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "packs" / "lang" / "lang-en"

TEXT = ("Acme Corp is headquartered in New York. "
        "The agreement is governed by the laws of the State of "
        "New York. Mara Voss founded Acme Corp in 2019.")


def _pack_artefact() -> tuple[dict, dict]:
    manifest = profile_config.load_pack_manifest(PACK_DIR)
    art = next(a for a in manifest["artefacts"]
               if a["kind"] == "language_surface")
    raw = (ROOT / art["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == art["sha256"]
    return manifest, json.loads(raw.decode("utf-8"))


class TestEnglishPack(unittest.TestCase):
    def test_pack_dir_validates(self):
        self.assertEqual(pack_schema.validate_pack_dir(PACK_DIR),
                         [])

    def test_payload_is_the_minimal_metadata(self):
        cfg = profile_config.pack_setup_config(PACK_DIR)
        self.assertEqual(cfg, {"family": "lang-en",
                               "language": "en",
                               "pack_id": "lang-en",
                               "pack_version": "0.3.0",
                               "profile_version": 1})

    def test_artefact_resolves_to_the_default_surface(self):
        manifest, data = _pack_artefact()
        art = next(a for a in manifest["artefacts"]
                   if a["kind"] == "language_surface")
        surface = ls.surface_from_artefact(
            data, pack_id=manifest["pack_id"],
            pack_version=manifest["pack_version"],
            artefact_sha256=art["sha256"])
        self.assertEqual(surface, ls.ENGLISH)

    def test_default_surface_carries_the_extracted_data(self):
        e = ls.ENGLISH
        self.assertEqual(e.lang, "en")
        self.assertEqual(e.pack_id, "lang-en")
        self.assertEqual(e.pack_version,
                         profile_config.load_pack_manifest(
                             PACK_DIR)["pack_version"])
        self.assertEqual(
            e.artefact_sha256,
            hashlib.sha256(
                (PACK_DIR / "language_surface.json")
                .read_bytes()).hexdigest())
        self.assertEqual(e.token_strategy,
                         "ascii_apostrophe_runs")
        self.assertEqual(e.sentence_boundaries, ".!?\n")
        self.assertFalse(e.scoped_polarity)
        self.assertFalse(e.word_cut_check)
        self.assertEqual(len(e.garbled_relations), 14)
        self.assertEqual(len(e.stopwords), 24)
        self.assertEqual(
            dict(e.closed_expansions),
            {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl",
             "ﬃ": "ffi", "ﬄ": "ffl"})
        self.assertEqual(e.negators, ())
        self.assertEqual(e.denial_frames, ())
        # The detection block is authored: Latin script
        # ranges, a function-word hint list, and a ranked
        # trigram profile.
        self.assertEqual(
            e.detection.scripts,
            (("0041", "005A", 1.0), ("0061", "007A", 1.0),
             ("00C0", "00FF", 1.0), ("0100", "017F", 1.0)))
        self.assertIn("the", e.detection.hint_words)
        self.assertEqual(len(e.detection.profiles), 300)
        self.assertIsNone(e.particles)


class TestInternalCopy(unittest.TestCase):
    def test_copies_byte_identical(self):
        internal = (ROOT / "pipeline"
                    / ls.ENGLISH_RESOURCE).read_bytes()
        pack_copy = (PACK_DIR / "language_surface.json") \
            .read_bytes()
        self.assertEqual(internal, pack_copy)

    def test_fallback_pin_matches_the_manifest(self):
        manifest, _ = _pack_artefact()
        art = next(a for a in manifest["artefacts"]
                   if a["kind"] == "language_surface")
        self.assertEqual(ls.ENGLISH.artefact_sha256,
                         art["sha256"])
        self.assertEqual(ls.ENGLISH_PACK_VERSION,
                         manifest["pack_version"])


class TestGateConsumesSurface(unittest.TestCase):
    def test_modified_surface_changes_verdicts(self):
        custom = replace(
            ls.ENGLISH, garbled_relations=frozenset({"supplies"}))
        self.assertFalse(adj.relation_garbled("supplies"))
        self.assertTrue(
            adj.relation_garbled("supplies", surface=custom))
        # With "is" struck from the stopword set it becomes
        # content: a quote that does not state it no longer
        # attests the relation.
        no_is = replace(ls.ENGLISH, stopwords=frozenset(
            s for s in ls.ENGLISH.stopwords if s != "is"))
        quote = "Acme Corp headquartered in New York."
        self.assertTrue(adj.relation_attested(
            "is headquartered in", quote))
        self.assertFalse(adj.relation_attested(
            "is headquartered in", quote, surface=no_is))

    def test_default_is_the_english_surface(self):
        self.assertEqual(
            adj.relation_garbled("is the"),
            adj.relation_garbled("is the", surface=ls.ENGLISH))
        self.assertEqual(
            adj.quote_failure_class(
                "Acme Corp is headquartered in New York",
                "Acme Corp", "is headquartered in", "New York",
                TEXT),
            adj.quote_failure_class(
                "Acme Corp is headquartered in New York",
                "Acme Corp", "is headquartered in", "New York",
                TEXT, surface=ls.ENGLISH))


class TestValidation(unittest.TestCase):
    def _data(self) -> dict:
        _, data = _pack_artefact()
        return copy.deepcopy(data)

    def _refused(self, data) -> None:
        self.assertTrue(ls.validate_surface(data))
        with self.assertRaises(ValueError):
            ls.surface_from_artefact(
                data, pack_id="lang-en", pack_version="0.1.0",
                artefact_sha256="0" * 64)

    def test_shipped_artefact_is_valid(self):
        self.assertEqual(ls.validate_surface(self._data()), [])

    def test_unknown_field_refused(self):
        data = self._data()
        data["stem_pattern"] = "[a-z]+"
        self._refused(data)

    def test_missing_field_refused(self):
        data = self._data()
        del data["stopwords"]
        self._refused(data)

    def test_empty_garbled_set_refused(self):
        data = self._data()
        data["garbled_relations"] = []
        self._refused(data)

    def test_uppercase_surface_refused(self):
        data = self._data()
        data["stopwords"] = ["The"]
        self._refused(data)

    def test_nfd_surface_refused(self):
        data = self._data()
        data["stopwords"] = [
            unicodedata.normalize("NFD", "café")]
        self._refused(data)

    def test_substring_strategy_refused(self):
        data = self._data()
        data["token_strategy"] = "substring"
        self._refused(data)

    def test_unknown_strategy_refused(self):
        data = self._data()
        data["token_strategy"] = "regex_from_pack"
        self._refused(data)

    def test_scoped_polarity_needs_negators(self):
        data = self._data()
        data["scoped_polarity"] = True
        self._refused(data)

    def test_duplicate_expansion_source_refused(self):
        data = self._data()
        data["closed_expansions"].append(
            {"source": "ﬁ", "expansion": "fi"})
        self._refused(data)

    def test_detection_range_reversed_refused(self):
        data = self._data()
        data["detection"]["scripts"] = [
            {"range": ["D7A3", "AC00"], "weight": 1.0}]
        self._refused(data)

    def test_detection_range_non_hex_refused(self):
        data = self._data()
        data["detection"]["scripts"] = [
            {"range": ["XYZ", "AC00"], "weight": 1.0}]
        self._refused(data)

    def test_profile_entry_must_be_a_trigram(self):
        data = self._data()
        data["detection"]["profiles"] = ["abcd"]
        self._refused(data)

    def test_unknown_negator_form_refused(self):
        data = self._data()
        data["negators"] = [{"form": "regex", "surface": "no",
                             "polarity": "negative",
                             "direction": "pre"}]
        self._refused(data)

    def test_concord_member_declares_no_direction(self):
        data = self._data()
        data["negators"] = [{
            "form": "token", "surface": "nunca",
            "polarity": "negative", "direction": "pre",
            "concord_group": "es-nwords"}]
        self._refused(data)

    def test_amendment_fields_may_be_absent(self):
        # The shipped English artefact predates the schema
        # amendment and declares none of its four fields:
        # absent resolves to empty, the pre-amendment
        # behaviour exactly (test_shipped_artefact_is_valid
        # pins the validation side).
        surf = ls.surface_from_artefact(
            self._data(), pack_id="lang-en",
            pack_version="0.2.0", artefact_sha256="0" * 64)
        self.assertEqual(surf.conditional_markers, ())
        self.assertEqual(surf.modal_surfaces, ())
        self.assertEqual(surf.report_verbs, ())
        self.assertEqual(surf.only_particles, ())

    def test_amendment_fields_validate_and_resolve(self):
        data = self._data()
        data["conditional_markers"] = [
            {"surface": "si", "match": "token"}]
        data["modal_surfaces"] = [
            {"surface": "puede", "match": "token"}]
        data["report_verbs"] = ["dice"]
        data["only_particles"] = ["solo"]
        self.assertEqual(ls.validate_surface(data), [])
        surf = ls.surface_from_artefact(
            data, pack_id="lang-en", pack_version="0.2.0",
            artefact_sha256="0" * 64)
        self.assertEqual(
            [(m.surface, m.match)
             for m in surf.conditional_markers],
            [("si", "token")])
        self.assertEqual(surf.report_verbs, ("dice",))
        self.assertEqual(surf.only_particles, ("solo",))

    def test_amendment2_fields_may_be_absent(self):
        # The second amendment's two fields default to
        # empty like the first's: an artefact declaring
        # neither resolves with both empty, and an artefact
        # declaring them explicitly empty resolves to the
        # identical surface — undeclared behaviour is
        # byte-identical by construction.
        absent = ls.surface_from_artefact(
            self._data(), pack_id="lang-en",
            pack_version="0.2.0", artefact_sha256="0" * 64)
        self.assertEqual(absent.interrogative_pairs, ())
        self.assertEqual(absent.licenser_frames, ())
        data = self._data()
        data["interrogative_pairs"] = []
        data["licenser_frames"] = []
        empty = ls.surface_from_artefact(
            data, pack_id="lang-en", pack_version="0.2.0",
            artefact_sha256="0" * 64)
        self.assertEqual(absent, empty)

    def test_amendment2_fields_validate_and_resolve(self):
        data = self._data()
        data["interrogative_pairs"] = [
            {"open": "¿", "close": "?"},
            {"open": "¡", "close": "!"}]
        data["licenser_frames"] = ["sin", "no hay"]
        self.assertEqual(ls.validate_surface(data), [])
        surf = ls.surface_from_artefact(
            data, pack_id="lang-en", pack_version="0.2.0",
            artefact_sha256="0" * 64)
        self.assertEqual(surf.interrogative_pairs,
                         (("¿", "?"), ("¡", "!")))
        self.assertEqual(surf.licenser_frames,
                         ("sin", "no hay"))

    def test_interrogative_pair_missing_close_refused(self):
        data = self._data()
        data["interrogative_pairs"] = [{"open": "¿"}]
        self._refused(data)

    def test_interrogative_pair_extra_key_refused(self):
        data = self._data()
        data["interrogative_pairs"] = [
            {"open": "¿", "close": "?", "match": "token"}]
        self._refused(data)

    def test_unfolded_licenser_frame_refused(self):
        data = self._data()
        data["licenser_frames"] = ["Sin"]
        self._refused(data)

    def test_unknown_match_mode_refused(self):
        data = self._data()
        data["conditional_markers"] = [
            {"surface": "si", "match": "substring"}]
        self._refused(data)

    def test_marker_without_match_refused(self):
        data = self._data()
        data["modal_surfaces"] = [{"surface": "puede"}]
        self._refused(data)

    def test_unfolded_report_verb_refused(self):
        data = self._data()
        data["report_verbs"] = ["Dice"]
        self._refused(data)


# ------------------------------------------------------------------
# ASCII equivalence: the pre-extraction rule, pinned.
# ------------------------------------------------------------------

_OLD_GARBLED = frozenset({
    "is", "is the", "is a", "is an", "are", "are the",
    "was", "were", "has", "have", "had", "does", "do", "did",
})
_OLD_STOPWORDS = frozenset({
    "shall", "will", "must", "may", "might", "is", "are", "was",
    "were", "has", "have", "had", "does", "do", "did", "can",
    "could", "should", "would", "be", "been", "the", "a", "an",
})
_OLD_SEPARATORS = frozenset(string.punctuation) | {
    "\u2010", "\u2011"}
_OLD_TOKEN = re.compile(r"[a-z0-9']+")


def _old_unprovable(norm: str) -> list[str]:
    consumed = [False] * len(norm)
    for m in _OLD_TOKEN.finditer(norm):
        for i in range(m.start(), m.end()):
            consumed[i] = True
    return [ch for i, ch in enumerate(norm)
            if not consumed[i] and not ch.isspace()
            and ch not in _OLD_SEPARATORS]


def _old_garbled(relation: str) -> bool:
    norm = norm_ws(relation)
    if norm in _OLD_GARBLED:
        return True
    if _old_unprovable(norm):
        return True
    content = [t for t in _OLD_TOKEN.findall(norm)
               if t not in _OLD_STOPWORDS]
    return not content


def _old_attested(relation: str, quote: str) -> bool:
    if _old_garbled(relation):
        return False
    quote_tokens = set(_OLD_TOKEN.findall(norm_ws(quote)))
    content = [t for t in _OLD_TOKEN.findall(norm_ws(relation))
               if t not in _OLD_STOPWORDS]
    return all(t in quote_tokens for t in content)


def _old_named(endpoint: str, quote: str) -> bool:
    return bool(endpoint) and norm_ws(endpoint) in norm_ws(quote)


def _old_failure_class(quote, subject, relation, object_,
                       excerpt, doc_subject=False):
    if not quote or not adj.quote_is_verbatim(excerpt, quote):
        return "truncated_quote"
    if not doc_subject and not _old_named(subject, quote):
        return "subject_not_named"
    if not _old_named(object_, quote):
        return "object_overreach"
    if not doc_subject and not _old_attested(relation, quote):
        return "relation_unattested"
    return None


# (subject, relation, object, quote, excerpt, doc_subject)
_CASES = [
    ("Acme Corp", "is headquartered in", "New York",
     "Acme Corp is headquartered in New York", TEXT, False),
    ("Acme Corp", "is headquartered in", "New York",
     "Acme Corp is headquartered in New", TEXT, False),
    ("Acme Corp", "is headquartered in", "Boston",
     "Acme Corp is headquartered in Boston", TEXT, False),
    ("Acme Corp", "is governed by", "New York",
     "The agreement is governed by the laws of the State of "
     "New York", TEXT, False),
    ("Acme Corp", "acquired", "New York",
     "Acme Corp is headquartered in New York", TEXT, False),
    ("Acme Corp", "is", "New York",
     "Acme Corp is headquartered in New York", TEXT, False),
    ("Acme Corp", "is the", "New York",
     "Acme Corp is headquartered in New York", TEXT, False),
    ("Acme Corp", "are", "New York",
     "Acme Corp is headquartered in New York", TEXT, False),
    ("Mara Voss", "founded", "Acme Corp",
     "Mara Voss founded Acme Corp in 2019.", TEXT, False),
    ("Mara Voss", "shall be", "Acme Corp",
     "Mara Voss founded Acme Corp in 2019.", TEXT, False),
    ("contract.txt", "Governing Law", "State of New York",
     "governed by the laws of the State of New York",
     TEXT, True),
    ("She", "co-founded", "the firm",
     "She co-founded the firm in 2019.",
     "She co-founded the firm in 2019.", False),
    ("Acme Corp", "U.S.-based", "New York",
     "Acme Corp is U.S.-based in New York.",
     "Acme Corp is U.S.-based in New York.", False),
    ("Acme Corp", "owns 51%", "Beta LLC",
     "Acme Corp owns 51% of Beta LLC.",
     "Acme Corp owns 51% of Beta LLC.", False),
    ("Acme Corp", "headquartered in: New York (HQ)", "New York",
     "Acme Corp is headquartered in: New York (HQ).",
     "Acme Corp is headquartered in: New York (HQ).", False),
    ("Supplier", "supplier's", "Acme Corp",
     "The supplier's obligations to Acme Corp are listed.",
     "The supplier's obligations to Acme Corp are listed.",
     False),
    ("Acme Corp", "will supply", "Beta LLC",
     "Acme Corp will supply Beta LLC with parts.",
     "Acme Corp will supply Beta LLC with parts.", False),
    ("Acme Corp", "must deliver", "the goods",
     "Acme Corp must deliver the goods by Friday.",
     "Acme Corp must deliver the goods by Friday.", False),
    ("Beta LLC", "was acquired by", "Acme Corp",
     "Beta LLC was acquired by Acme Corp in 2020.",
     "Beta LLC was acquired by Acme Corp in 2020.", False),
    ("Acme Corp", "is known as", "Acme",
     "Acme Corp is known as Acme in the trade press.",
     "Acme Corp is known as Acme in the trade press.", False),
]


class TestAsciiEquivalence(unittest.TestCase):
    def test_gate_matches_pre_extraction_rule_case_by_case(self):
        for (subject, relation, object_, quote, excerpt,
             doc_subject) in _CASES:
            with self.subTest(relation=relation, quote=quote):
                self.assertEqual(
                    adj.relation_garbled(relation),
                    _old_garbled(relation))
                self.assertEqual(
                    adj.relation_attested(relation, quote),
                    _old_attested(relation, quote))
                self.assertEqual(
                    adj.quote_failure_class(
                        quote, subject, relation, object_,
                        excerpt, doc_subject=doc_subject),
                    _old_failure_class(
                        quote, subject, relation, object_,
                        excerpt, doc_subject=doc_subject))

    def test_extending_span_matches_on_fixture_text(self):
        # find_extending_span's widening runs on the
        # surface's sentence boundaries; on the ASCII fixture
        # the span it returns is the pre-extraction span.
        span = adj.find_extending_span(
            TEXT, "governed by the laws of the State of",
            "The agreement", "New York")
        self.assertEqual(
            span,
            "The agreement is governed by the laws of the "
            "State of New York.")
        self.assertIsNone(adj.find_extending_span(
            TEXT, "Acme Corp is headquartered in New York",
            "Acme Corp", "Boston"))


def _unicode_surface(**overrides):
    """A minimal unicode_word_runs surface for the core
    mechanism tests (fixture data, not a shipped pack)."""
    base = dict(
        lang="ko", pack_id="lang-ko", pack_version="0.0.0",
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
        subject_required=False, scoped_polarity=False,
        word_cut_check=False)
    base.update(overrides)
    return ls.Surface(**base)


class TestComparisonNorm(unittest.TestCase):
    """The named six-step pipeline, and the stage-3 identity
    gate's four permitted divergence classes — each pinned
    here: on ASCII input the normalized form is exactly the
    pre-seam norm_ws form; off ASCII, only the curly
    apostrophe, the ligature, the soft hyphen, and the
    fullwidth form may change an outcome."""

    def test_ascii_identity(self):
        for text in ("The Supplier SHALL Deliver",
                     "  multiple   spaces\tand\ttabs ",
                     "don't, co-founded: 51% (HQ)",
                     "U.S.-based supplier's agreement"):
            self.assertEqual(
                ls.comparison_norm(text, ls.ENGLISH),
                norm_ws(text))

    def test_divergence_curly_apostrophe(self):
        # Pre-seam, a typographic apostrophe split the token
        # (don / t); the pipeline folds it to the ASCII form,
        # so the curly spelling judges exactly as typed.
        self.assertEqual(
            ls.comparison_norm("don\u2019t", ls.ENGLISH), "don't")
        self.assertTrue(adj.relation_attested(
            "doesn't apply", "The clause doesn\u2019t apply here."))

    def test_divergence_ligature(self):
        self.assertEqual(
            ls.comparison_norm("ﬁle", ls.ENGLISH), "file")
        self.assertTrue(adj.relation_attested(
            "filed", "The motion was ﬁled on Tuesday."))

    def test_divergence_soft_hyphen(self):
        self.assertEqual(
            ls.comparison_norm("co\u00adfounder", ls.ENGLISH),
            "cofounder")
        self.assertTrue(adj.relation_attested(
            "cofounder", "She is a co\u00adfounder of the firm."))

    def test_invisible_strip_set_is_closed(self):
        # The strip set is closed by enumeration at the six
        # characters the design names. U+180E (Mongolian vowel
        # separator) is not one of them: it stays in the
        # normalized form, and a word divided by it stays
        # unprovable rather than joining into a clean token.
        self.assertEqual(
            ls.comparison_norm("co\u180eoperate", ls.ENGLISH),
            "co\u180eoperate")
        self.assertFalse(adj.relation_attested(
            "cooperate", "She will co\u180eoperate fully."))
        self.assertTrue(adj.relation_garbled("co\u180eoperate"))

    def test_divergence_fullwidth(self):
        self.assertEqual(
            ls.comparison_norm("\uff37\uff2f\uff32\uff24", ls.ENGLISH), "word")
        self.assertEqual(
            ls.comparison_norm("\uff15\uff11\uff05", ls.ENGLISH), "51%")

    def test_nfkc_stays_refused(self):
        # The vulgar fraction is not rewritten into a
        # digit-slash form: quantities are evidence.
        self.assertEqual(
            ls.comparison_norm("\u00bd share", ls.ENGLISH), "\u00bd share")

    def test_case_fold_is_lower_not_casefold(self):
        # The named fold: .lower() leaves ß distinct from ss.
        self.assertEqual(
            ls.comparison_norm("STRASSE", ls.ENGLISH), "strasse")
        self.assertEqual(
            ls.comparison_norm("straße", ls.ENGLISH), "straße")

    def test_jamo_positional_composition(self):
        jamo = (
            ls.JamoForms(source="ㄱ", choseong="ᄀ",
                         jungseong=None, jongseong="ᆨ"),
            ls.JamoForms(source="ㄴ", choseong="ᄂ",
                         jungseong=None, jongseong="ᆫ"),
            ls.JamoForms(source="ㅎ", choseong="ᄒ",
                         jungseong=None, jongseong="ᇂ"),
            ls.JamoForms(source="ㅜ", choseong=None,
                         jungseong="ᅮ", jongseong=None),
            ls.JamoForms(source="ㅏ", choseong=None,
                         jungseong="ᅡ", jongseong=None),
        )
        surf = _unicode_surface(compat_jamo_map=jamo)
        self.assertEqual(
            ls.comparison_norm("ㄱㅏㄴ", surf), "간")
        self.assertEqual(
            ls.comparison_norm("ㅎㅏㄴㄱㅜㄱ", surf), "한국")
        # A surface without the table leaves the run as-is
        # (the comparison then fails closed on the loose
        # jamo, never silently equal).
        self.assertEqual(
            ls.comparison_norm("ㄱㅏㄴ", _unicode_surface()),
            "ㄱㅏㄴ")


class TestUnicodeWordRuns(unittest.TestCase):
    """The UAX #29 strategy: boundaries the standard draws —
    apostrophes and decimal separators stay inside tokens,
    scripts tokenise on their own letters."""

    def setUp(self):
        self.surf = _unicode_surface()

    def tokens(self, text):
        return ls.tokenize(
            ls.comparison_norm(text, self.surf), self.surf)

    def test_apostrophes_stay_inside(self):
        self.assertEqual(self.tokens("don't"), ["don't"])
        self.assertEqual(self.tokens("rock'n'roll"),
                         ["rock'n'roll"])
        self.assertEqual(self.tokens("l'amour"), ["l'amour"])

    def test_decimal_separators_stay_inside(self):
        self.assertEqual(self.tokens("3,8"), ["3,8"])
        self.assertEqual(self.tokens("3.8"), ["3.8"])
        self.assertEqual(self.tokens("1,234.56"), ["1,234.56"])

    def test_hangul_tokenises(self):
        self.assertEqual(self.tokens("한국어 텍스트"),
                         ["한국어", "텍스트"])

    def test_unprovable_accounting(self):
        # A currency symbol is neither token nor separator:
        # unprovable, never silently dropped.
        self.assertEqual(
            ls.unprovable_chars("price €5", self.surf), ["€"])
        # Punctuation segments are separators.
        self.assertEqual(
            ls.unprovable_chars("«bonjour» — oui", self.surf),
            [])

    def test_recorded_unicode_version(self):
        import unicodedata
        self.assertEqual(ls.UNICODE_VERSION,
                         unicodedata.unidata_version)


class TestStemStrategies(unittest.TestCase):
    """suffix_strip and stem_rewrite: derivation-based
    recognition over declared data, protected forms exempt."""

    def _entry(self, strategy, endings, **kw):
        return ls.PredicateForm(
            form=None, stem_strategy=strategy,
            affirmative_endings=endings, negated_frame=None,
            stem_alternations=kw.get("alts", ()),
            vowel_coalescence=kw.get("coal", ()),
            affirmative=None, negative=None)

    def test_suffix_strip_longest_match_once(self):
        entry = self._entry("suffix_strip", ("s", "es"))
        self.assertEqual(
            ls.strip_ending("supplies", entry, ls.ENGLISH),
            "suppli")
        self.assertTrue(ls.form_matches(
            "suppli", "supplies", entry, ls.ENGLISH))
        self.assertFalse(ls.form_matches(
            "supplies", "suppliesx", entry, ls.ENGLISH))

    def test_protected_form_never_strips_or_rewrites(self):
        entry = self._entry("suffix_strip", ("s", "es"))
        surf = replace(
            ls.ENGLISH, protected_forms=frozenset({"supplies"}))
        self.assertEqual(
            ls.strip_ending("supplies", entry, surf),
            "supplies")
        self.assertFalse(ls.form_matches(
            "suppli", "supplies", entry, surf))
        self.assertTrue(ls.form_matches(
            "supplies", "supplies", entry, surf))

    def test_stem_rewrite_b_class_walk(self):
        # The design's worked walk: 돕 + the ㅂ class +
        # 아요, with coalescence ㅜ+ㅏ→ㅘ, derives 도와요.
        entry = self._entry(
            "stem_rewrite", ("한다",),
            alts=(ls.StemAlternation(
                stem_final="ᆸ", stem_form="우",
                trigger_endings=("아요", "어요"),
                ending_initial_map=(), verbs=("돕",),
                exceptions=()),),
            coal=(ls.VowelCoalescence(
                      stem_vowel="ᅮ", ending_vowel="ᅡ",
                      merged="ᅪ"),
                  ls.VowelCoalescence(
                      stem_vowel="ᅮ", ending_vowel="ᅥ",
                      merged="ᅯ")))
        forms = ls.derive_inflected_forms("돕", entry,
                                          ls.ENGLISH)
        self.assertIn("도와요", forms)
        self.assertIn("도워요", forms)
        self.assertNotIn("도우아요", forms)
        self.assertTrue(ls.form_matches(
            "돕", "도와요", entry, ls.ENGLISH))
        self.assertFalse(ls.form_matches(
            "돕", "도움", entry, ls.ENGLISH))

    def test_stem_rewrite_re_class_walk(self):
        # The 르 class: the ending-initial map moves the
        # stem's ㄹ into the ending's onset — 몰라요.
        entry = self._entry(
            "stem_rewrite", ("한다",),
            alts=(ls.StemAlternation(
                stem_final="르", stem_form="ᆯ",
                trigger_endings=("아요",),
                ending_initial_map=(("ᄋ", "ᄅ"),),
                verbs=("모르",), exceptions=()),))
        self.assertTrue(ls.form_matches(
            "모르", "몰라요", entry, ls.ENGLISH))

    def test_stem_rewrite_membership_is_lexical(self):
        # A stem the class does not claim does not rewrite,
        # even with the same final jamo (regular verbs keep
        # their ㅂ: 잡아요, not 자와요).
        entry = self._entry(
            "stem_rewrite", ("한다",),
            alts=(ls.StemAlternation(
                stem_final="ᆸ", stem_form="우",
                trigger_endings=("아요",),
                ending_initial_map=(), verbs=("돕",),
                exceptions=()),),
            coal=(ls.VowelCoalescence(
                      stem_vowel="ᅮ", ending_vowel="ᅡ",
                      merged="ᅪ"),))
        self.assertFalse(ls.form_matches(
            "잡", "자와요", entry, ls.ENGLISH))
        self.assertNotIn("자와요", ls.derive_inflected_forms(
            "잡", entry, ls.ENGLISH))


if __name__ == "__main__":
    unittest.main()
