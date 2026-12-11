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
PACK_DIR = ROOT / "packs" / "lang-en"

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
                               "pack_id": "lang-en",
                               "pack_version": "0.1.0",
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
        self.assertEqual(e.detection.scripts, ())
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


if __name__ == "__main__":
    unittest.main()
