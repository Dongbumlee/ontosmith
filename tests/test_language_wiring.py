"""Language-pack wiring: loaders, creation, ingest, threading.

The seam's moving parts, end to end:

- the §2.3 loaders (pack_language_surface, language_pack_dirs,
  resolved_language_surfaces) and the installed-set rules
  they enforce — the duplicate rule and the shared-script
  profile rule;
- batch creation: the reserved lang-* namespace refused as
  a domain pack, the language pin (CLI over declared over
  "auto"), the freeze of the pin and the surface artefacts
  into the batch's resolved config, and the batch record's
  language_provenance;
- ingest: each document's language recorded with its source
  (pinned / detected / defaulted);
- the gate threading: adjudication rows and ship-gate
  records carry the surface language each pair was judged
  under.

Fixture packs are built from the shipped lang-en artefact
with mutated language/detection data — wiring fixtures, not
shipped pack content.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pipeline import batch_cli, batch_run
from pipeline import language_surface as ls
from pipeline import profile_config as pc
from pipeline.batch import Batch, BatchConfig, BatchStatus, batch_dir

ROOT = Path(__file__).resolve().parent.parent

LATIN = (("0041", "005A", 1.0), ("0061", "007A", 1.0),
         ("00C0", "00FF", 1.0), ("0100", "017F", 1.0))

ES_TRAIN = (
    "El presente contrato establece las condiciones bajo las "
    "cuales la empresa prestará los servicios descritos en el "
    "anexo. Las partes acuerdan que cualquier modificación "
    "deberá constar por escrito y ser firmada por ambas. El "
    "plazo de vigencia será de doce meses contados desde la "
    "fecha de suscripción, renovable por períodos iguales "
    "salvo aviso en contrario con treinta días de antelación.")
ES_HINTS = ["el", "la", "los", "las", "de", "del", "que", "en",
            "una", "con", "por", "para", "este", "esta", "será",
            "podrá", "durante", "entre"]
FR_TRAIN = (
    "Le présent contrat établit les conditions dans "
    "lesquelles l'entreprise fournira les services décrits "
    "dans l'annexe. Les parties conviennent que toute "
    "modification devra être consignée par écrit et signée "
    "par les deux parties. Le délai de validité sera de "
    "douze mois à compter de la date de signature, "
    "renouvelable par périodes égales sauf avis contraire "
    "donné trente jours à l'avance.")
FR_HINTS = ["le", "la", "les", "des", "de", "du", "que",
            "dans", "une", "avec", "pour", "par", "sera",
            "pourra", "pendant", "entre"]
EN_DOC = ("The supplier shall deliver the goods within thirty "
          "days of the purchase order. If delivery is delayed "
          "beyond the agreed date, the buyer may cancel the "
          "order and claim a refund of any amounts already paid "
          "under this agreement.")
ES_DOC = ("El proveedor deberá entregar la mercancía en un "
          "plazo de treinta días desde la orden de compra. Si "
          "la entrega se retrasa más allá de la fecha acordada, "
          "el comprador podrá cancelar el pedido y reclamar la "
          "devolución de las cantidades ya abonadas en virtud "
          "del presente acuerdo.")
IT_DOC = ("Il fornitore dovrà consegnare la merce entro trenta "
          "giorni dalla data dell'ordine di acquisto. Se la "
          "consegna viene ritardata oltre la data concordata, "
          "l'acquirente potrà annullare l'ordine e richiedere "
          "il rimborso delle somme già versate ai sensi del "
          "presente accordo.")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _artefact(lang, *, profiles=(), hints=()):
    data = json.loads(
        (ROOT / "packs/lang/lang-en/language_surface.json")
        .read_text())
    data["lang"] = lang
    data["detection"] = {
        "scripts": [{"range": [lo, hi], "weight": w}
                    for lo, hi, w in LATIN],
        "hint_words": list(hints),
        "profiles": list(profiles)}
    return data


def _write_lang_pack(root: Path, lang: str, artefact: dict, *,
                     pack_id: str | None = None,
                     version: str = "0.1.0") -> Path:
    pack_id = pack_id or f"lang-{lang}"
    pack_dir = root / "packs" / pack_id
    (pack_dir / "profile").mkdir(parents=True)
    raw = json.dumps(artefact, ensure_ascii=False, indent=2,
                     sort_keys=True) + "\n"
    (pack_dir / "language_surface.json").write_text(raw)
    payload = {"family": pack_id, "language": lang,
               "pack_id": pack_id, "pack_version": version,
               "profile_version": 1}
    praw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    (pack_dir / "profile" / "setup_config.json").write_text(praw)
    manifest = {
        "pack_format": 1, "pack_id": pack_id,
        "pack_version": version, "status": "in_force",
        "display_name": f"{pack_id} (fixture)",
        "profile_family": pack_id, "assembled": "2026-12-11",
        "conformance_record": "conformance.json",
        "contents_index": {"language_surface": "fixture",
                           "payload": "fixture"},
        "artefacts": [{
            "kind": "language_surface",
            "path": f"packs/{pack_id}/language_surface.json",
            "sha256": _sha(raw), "status": "in_force"}],
        "payload": {
            "kind": "setup_config",
            "path": f"packs/{pack_id}/profile/setup_config.json",
            "profile_version": 1, "sha256": _sha(praw)},
    }
    (pack_dir / "pack.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (pack_dir / "conformance.json").write_text("{}\n")
    return pack_dir


class _TmpRoot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Isolate the installed tree: the package tree still
        # contributes the shipped lang-en, as it does for any
        # fresh state root.
        patcher = mock.patch.object(
            pc, "installed_packs_dir",
            return_value=self.root / "no-installed-tree")
        patcher.start()
        self.addCleanup(patcher.stop)


class TestPackLanguageSurface(unittest.TestCase):
    def test_shipped_pack_resolves(self):
        surf = pc.pack_language_surface(ROOT / "packs/lang/lang-en")
        self.assertIsNotNone(surf)
        self.assertEqual(surf.lang, "en")
        self.assertEqual(surf, ls.ENGLISH)

    def test_domain_pack_is_not_a_language_pack(self):
        self.assertIsNone(
            pc.pack_language_surface(ROOT / "packs/core"))

    def test_language_pack_dirs_finds_the_shipped_pack(self):
        dirs = pc.language_pack_dirs(ROOT)
        self.assertIn(ROOT / "packs/lang/lang-en", dirs)


class TestInstalledSetRules(_TmpRoot):
    def test_duplicate_language_in_one_tree_refuses(self):
        _write_lang_pack(self.root, "en", _artefact("en"))
        _write_lang_pack(self.root, "en", _artefact("en"),
                         pack_id="lang-xx")
        with self.assertRaises(ValueError) as cm:
            pc.resolved_language_surfaces(self.root)
        self.assertIn("two language packs for 'en'",
                      str(cm.exception))

    def test_cross_tree_conflict_refuses(self):
        # A root-local lang-en whose bytes differ from the
        # shipped pack's: two trees, one language, two pins.
        _write_lang_pack(self.root, "en", _artefact("en"))
        with self.assertRaises(ValueError) as cm:
            pc.resolved_language_surfaces(self.root)
        self.assertIn("different surfaces in two trees",
                      str(cm.exception))

    def test_cross_tree_identical_dedupes(self):
        shipped = json.loads(
            (ROOT / "packs/lang/lang-en/language_surface.json")
            .read_text())
        _write_lang_pack(self.root, "en", shipped,
                         version="0.3.0")
        surfaces = pc.resolved_language_surfaces(self.root)
        self.assertEqual(sorted(surfaces),
                         ["de", "en", "es", "ko"])
        self.assertEqual(surfaces["en"], ls.ENGLISH)

    def test_shared_script_profile_rule(self):
        # fr competes with en/it inside the Latin script: an
        # empty profile refuses the set's resolution, naming
        # the pack. (The fixture language is an unshipped
        # one: a shipped language's fixture would collide
        # with the shipped pack across trees first.)
        _write_lang_pack(self.root, "fr", _artefact("fr"))
        _write_lang_pack(
            self.root, "it",
            _artefact("it", profiles=ls.trigram_profile(
                "Der Vertrag regelt die Bedingungen der "
                "Leistungen und die Pflichten der Parteien.", 50)))
        with self.assertRaises(ValueError) as cm:
            pc.resolved_language_surfaces(self.root)
        self.assertIn("lang-fr", str(cm.exception))
        self.assertIn("empty detection profile",
                      str(cm.exception))

    def test_shared_script_profiles_resolve(self):
        _write_lang_pack(
            self.root, "fr",
            _artefact("fr",
                      profiles=ls.trigram_profile(FR_TRAIN, 300),
                      hints=FR_HINTS))
        surfaces = pc.resolved_language_surfaces(self.root)
        self.assertEqual(sorted(surfaces),
                         ["de", "en", "es", "fr", "ko"])
        self.assertEqual(surfaces["fr"].lang, "fr")


class _CreateCase(_TmpRoot):
    def setUp(self):
        super().setUp()
        pack_profile = self.root / "packs" / "industry" / "bio-medical" \
            / "profile"
        pack_profile.mkdir(parents=True)
        shutil.copy(ROOT / "packs/industry/bio-medical/pack.json",
                    self.root / "packs/industry/bio-medical/pack.json")
        for name in ("profile.json", "setup_config.json",
                     "setup_config_v5.json"):
            shutil.copy(ROOT / "packs/industry/bio-medical/profile"
                        / name, pack_profile / name)
        shutil.copytree(ROOT / "packs/core",
                        self.root / "packs/core")
        (self.root / "docs").mkdir()
        (self.root / "docs/a.txt").write_text("hello world")

    def _create(self, batch_id, **extra):
        args = argparse.Namespace(
            source="src", collection="coll",
            docs=[str(self.root / "docs/*.txt")],
            profile=str(self.root / "profile.json"),
            batch_id=batch_id, **extra)
        (self.root / "profile.json").write_text(json.dumps(
            {"family": "biored", "profile_hash": "testhash"}))
        out = io.StringIO()
        with mock.patch.object(batch_cli, "ROOT", self.root):
            with contextlib.redirect_stdout(out):
                batch_cli.cmd_create(args)
        from pipeline.batch import load_batch
        return load_batch(self.root, batch_id), out.getvalue()


class TestCreateLanguageWiring(_CreateCase):
    def test_language_pack_refused_as_domain_pack(self):
        args = argparse.Namespace(
            source="src", collection="coll",
            docs=[str(self.root / "docs/*.txt")],
            profile=None, pack="lang-en", batch_id="guard1")
        with mock.patch.object(batch_cli, "ROOT", self.root):
            with self.assertRaises(SystemExit):
                batch_cli.cmd_create(args)

    def test_unknown_pin_refuses_at_creation(self):
        # The unknown example is a language with no shipped
        # pack (this test named ko until the ko pack shipped).
        with self.assertRaises(SystemExit):
            self._create("pin-fr", language="fr")

    def test_malformed_pin_refuses_at_creation(self):
        with self.assertRaises(SystemExit):
            self._create("pin-bad", language="EN")

    def test_cli_pin_freezes_and_stamps(self):
        batch, _out = self._create("pin-en", language="en")
        self.assertEqual(batch.language_provenance["pin"], "en")
        frozen = json.loads(
            (batch_dir(self.root, "pin-en")
             / "setup_config.resolved.json").read_text())
        self.assertEqual(frozen["language"], "en")
        self.assertEqual(
            frozen["language_surfaces"]["en"]["lang"], "en")
        prov = batch.language_provenance["packs"]["en"]
        self.assertEqual(prov["pack_id"], "lang-en")
        self.assertEqual(prov["pack_version"], "0.3.0")
        self.assertEqual(
            prov["surface_sha256"],
            ls.ENGLISH.artefact_sha256)

    def test_declared_pin_from_profile(self):
        prof_dir = self.root / "profiles" / "biored"
        prof_dir.mkdir(parents=True)
        (prof_dir / "setup_config.json").write_text(json.dumps(
            {"family": "biored", "language": "en"}))
        batch, _out = self._create("pin-declared")
        self.assertEqual(batch.language_provenance["pin"], "en")
        frozen = json.loads(
            (batch_dir(self.root, "pin-declared")
             / "setup_config.resolved.json").read_text())
        self.assertEqual(frozen["language"], "en")

    def test_broken_language_pack_refuses_creation(self):
        # A language pack whose artefact bytes no longer
        # match its manifest pin: creation refuses by name
        # rather than running under an unverified surface.
        pack_dir = _write_lang_pack(
            self.root, "fr",
            _artefact("fr",
                      profiles=ls.trigram_profile(FR_TRAIN, 300),
                      hints=FR_HINTS))
        artefact = pack_dir / "language_surface.json"
        artefact.write_text(
            artefact.read_text().replace(
                '"lang": "fr"', '"lang": "fr" '))
        with self.assertRaises(SystemExit):
            self._create("broken-pack")

    def test_cli_pin_overrides_declared(self):
        prof_dir = self.root / "profiles" / "biored"
        prof_dir.mkdir(parents=True)
        (prof_dir / "setup_config.json").write_text(json.dumps(
            {"family": "biored", "language": "en"}))
        batch, _out = self._create("pin-override",
                                   language="auto")
        self.assertEqual(batch.language_provenance["pin"],
                         "auto")


class TestIngestLanguage(_TmpRoot):
    def _batch(self, batch_id, provenance=None):
        b = Batch(batch_id=batch_id, run_id="run-1",
                  source="corp", collection="docs", doc_ids=[],
                  config=BatchConfig())
        if provenance is not None:
            b.language_provenance = provenance
        d = batch_dir(self.root, batch_id)
        d.mkdir(parents=True)
        return b

    def _ingest(self, b, texts):
        batch_run.stage_ingest(b, self.root, texts, [])
        rows = [json.loads(line) for line in
                open(batch_dir(self.root, b.batch_id)
                     / "texts.jsonl")]
        return {r["source_path"]: (r["language"],
                                   r["language_source"])
                for r in rows}

    def test_detected_and_defaulted(self):
        # The detection script stage leaves a shared-script
        # (Latin) leader to the within-script stage, where
        # the two-condition floor decides (design §6
        # item 11): a genuine English document records
        # ("en", "detected"), a genuine Spanish document
        # records ("es", "detected") now that lang-es is
        # installed, and an out-of-set Latin document lands
        # below the floor and records ("en", "defaulted")
        # rather than wearing an in-set label — with a
        # disjoint-script pack (ko) installed.
        b = self._batch("ingest-auto")
        got = self._ingest(b, {"en.txt": EN_DOC,
                               "es.txt": ES_DOC,
                               "it.txt": IT_DOC})
        self.assertEqual(got["en.txt"], ("en", "detected"))
        self.assertEqual(got["es.txt"], ("es", "detected"))
        self.assertEqual(got["it.txt"], ("en", "defaulted"))

    def test_pinned_skips_detection(self):
        b = self._batch(
            "ingest-pin",
            {"pin": "en",
             "packs": {"en": {"pack_id": "lang-en",
                              "pack_version": "0.2.0",
                              "surface_sha256":
                                  ls.ENGLISH.artefact_sha256}}})
        got = self._ingest(b, {"es.txt": ES_DOC})
        self.assertEqual(got["es.txt"], ("en", "pinned"))


def _fake_chat(decisions_by_id, cost=0.001):
    def chat(prompt, model=None):
        out = []
        for block in re.split(r"\nCandidate ", prompt)[1:]:
            cid = block.split(":", 1)[0].strip()
            m = re.search(
                r"Triple: \((.*?) \| (.*?) \| (.*?)\)\n"
                r"Evidence quote: (.*)\n", block)
            s, r, o, q = m.groups()
            d = dict(decisions_by_id.get(
                cid, {"decision": "keep"}))
            d.setdefault("candidate_id", cid)
            d.setdefault("final_subject", s)
            d.setdefault("final_relation", r)
            d.setdefault("final_object", o)
            d.setdefault("final_quote", q)
            d.setdefault("r5_remedy", "none")
            d.setdefault("clause", None)
            d.setdefault("reason", "")
            out.append(d)
        return json.dumps(out), cost
    return chat


class TestGateThreading(_TmpRoot):
    """A frozen two-language batch: adjudication and the
    ship gate judge each pair under its own surface and
    record the language."""

    def setUp(self):
        super().setUp()
        self.b = Batch(
            batch_id="thread-test", run_id="run-1",
            source="corp", collection="docs",
            doc_ids=["doc-en", "doc-es"], config=BatchConfig(),
            status=BatchStatus.CANDIDATES_DONE,
            profile_family="testfam")
        es_art = _artefact(
            "es", profiles=ls.trigram_profile(ES_TRAIN, 300),
            hints=ES_HINTS)
        # The shipped es pack declares the unicode strategy;
        # the fixture models it (the English artefact it is
        # derived from declares the ascii strategy).
        es_art["token_strategy"] = "unicode_word_runs"
        en_art = json.loads(
            (ROOT / "packs/lang/lang-en/language_surface.json")
            .read_text())
        self.b.language_provenance = {
            "pin": "auto",
            "packs": {
                "en": {"pack_id": "lang-en",
                       "pack_version": "0.2.0",
                       "surface_sha256":
                           ls.ENGLISH.artefact_sha256},
                "es": {"pack_id": "lang-es",
                       "pack_version": "0.1.0",
                       "surface_sha256": "fixture"}}}
        d = batch_dir(self.root, "thread-test")
        d.mkdir(parents=True)
        (d / "setup_config.resolved.json").write_text(json.dumps(
            {"adjudication_layer": True,
             "full_verification_gate": True,
             "language": "auto",
             "language_surfaces": {"en": en_art, "es": es_art}}))
        with open(d / "texts.jsonl", "w") as f:
            f.write(json.dumps(
                {"doc_id": "doc-en", "text": EN_DOC,
                 "source_path": "en.txt", "language": "en",
                 "language_source": "detected"}) + "\n")
            f.write(json.dumps(
                {"doc_id": "doc-es", "text": ES_DOC,
                 "source_path": "es.txt", "language": "es",
                 "language_source": "detected"}) + "\n")
        self.d = d

    def test_adjudication_rows_carry_surface_lang(self):
        cands = [
            {"doc_id": "doc-es", "subject": "El proveedor",
             "relation": "deberá entregar",
             "object": "la mercancía",
             "quote": "El proveedor deberá entregar la "
                      "mercancía en un plazo de treinta días",
             "method": "llm", "context": ""},
            {"doc_id": "doc-en", "subject": "The supplier",
             "relation": "shall deliver", "object": "the goods",
             "quote": "The supplier shall deliver the goods "
                      "within thirty days",
             "method": "llm", "context": ""},
        ]
        with open(self.d / "candidates.jsonl", "w") as f:
            for c in cands:
                f.write(json.dumps(c) + "\n")
        batch_run.stage_adjudicate(
            self.b, self.root, [], _fake_chat({}))
        rows = [json.loads(line) for line in
                open(self.d / "adjudication.jsonl")]
        self.assertEqual([r["surface_lang"] for r in rows],
                         ["es", "en"])

    def test_ship_gate_records_carry_surface_lang(self):
        self.b.status = BatchStatus.ROUTED
        self.b.metrics["route"] = {"tier1": 1, "tier2": 0,
                                   "dropped": 0}
        row = {"doc_id": "doc-es", "subject": "El proveedor",
               "relation": "deberá entregar",
               "object": "la mercancía",
               "quote": "El proveedor deberá entregar la "
                        "mercancía en un plazo de treinta días",
               "method": "llm", "context": "", "p_true": 0.9,
               "tier": 1}
        with open(self.d / "routed.jsonl", "w") as f:
            f.write(json.dumps(row) + "\n")
        with open(self.d / "candidates.jsonl", "w") as f:
            f.write(json.dumps({"doc_id": "doc-es"}) + "\n")

        def audit_chat(prompt, model=None):
            return json.dumps(
                {"verdict": "pass", "failure_class": None,
                 "reason": "ok", "corrected": None}), 0.001

        batch_run.stage_ship_gate(self.b, self.root, [],
                                  audit_chat)
        records = [json.loads(line) for line in
                   open(self.d / "verification_gate.jsonl")]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["surface_lang"], "es")
        self.assertEqual(records[0]["outcome"], "shipped")


if __name__ == "__main__":
    unittest.main()
