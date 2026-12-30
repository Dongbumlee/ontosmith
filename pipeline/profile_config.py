"""Profile setup_config layer.

The stage-0 corpus profile's setup_config.json is the config layer
that carries a corpus's ontology into the pipeline. Three jobs:

1. FAIL-CLOSED VALIDATION. Every key in a setup_config must have a
   registered consumer (CONSUMED_KEYS) or be declared metadata
   (METADATA_KEYS / any ``*_note`` annotation). Batch creation
   refuses a config with an unregistered key and names it. Before
   this registry existed, a key could sit in the profile forever
   with no reader: BioRED v1's entity_types / relation_types were
   consumed by NOTHING (the wiring
   audit) — the profile looked wired
   and was decoration. That state is now impossible at creation.

2. THE GUIDANCE CHANNEL. derive_guidance() renders the
   profile's schema into the guidance text stage_candidates threads
   into the proposer prompt: an explicit ``proposer_guidance``
   string wins verbatim; otherwise the ``schema_front`` inventory
   (entity types with definitions + boundary examples, relation
   inventory with endpoint signatures and extraction intents,
   merge prohibitions) is rendered deterministically. A profile
   with neither key yields "" — and with empty guidance the
   constructed proposer prompt is byte-identical to the
   pre-channel construction (pinned by
   scripts/test_profile_wiring.py).

3. TYPED MENTIONS. The helpers below define the type
   vocabulary candidates are validated against
   (endpoint_type_names) and the merge prohibitions WRITE's ER
   consults in BOTH channels (prohibited_type_pairs /
   type_pair_prohibited): config key
   ``merge_prohibited_type_pairs`` = a list of [typeA, typeB]
   unordered pairs that must never merge.

4. INDUSTRY PACKS (docs/PACK_DESIGN.md). The pack
   loader at the bottom of this module binds a versioned pack
   manifest (packs/<id>/pack.json) to the profile payload it
   pins by sha256 and returns the payload as a setup_config dict
   through this module's own fail-closed validation — the pack
   layer adds identity, versioning, and a conformance record
   around the channel, never a second content path.
   resolve_setup_config() layers the core/default pack
   under a specified pack (§1.3 resolution: the pack's
   declared keys govern, undeclared keys keep the core
   defaults the core pack carries).

5. DOMAIN FRAMING. The proposer and pair-judge
   base templates are domain-neutral core text; a family's
   domain framing (proposer_framing / slot_framing / slot_rules
   / pair_judge_generic_relation) is profile data, accessed via
   the helpers at the bottom of this module and threaded by
   stage_candidates. Before this, the core templates carried
   one family's (CUAD's) contract text as the compiled-in
   default, and the pair judge's evidence template named
   BioRED's "Association" in core code.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import value_normalize
from .language_surface import Surface, surface_from_artefact

# Keys a pipeline stage actually reads. Value = the consumer, for
# humans auditing this registry.
CONSUMED_KEYS: dict[str, str] = {
    # CANDIDATES (stage_candidates)
    "label_categories": "CANDIDATES slot categories "
                        "(proposer.propose_slots_for_doc)",
    "role_word_rules_from_profile": "CANDIDATES role-word guard "
                                     "switch (proposer.guard_triples)",
    "role_words": "CANDIDATES role-word guard vocabulary "
                  "(proposer.guard_triples), resolved from the "
                  "declaring pack's role_words artefact "
                  "(pack_role_words; frozen into the resolved "
                  "config by resolve_setup_config)",
    "proposer_guidance": "CANDIDATES -> proposer prompt guidance "
                         "(derive_guidance)",
    "schema_front": "CANDIDATES -> proposer prompt guidance + "
                    "endpoint type vocabulary "
                    "(derive_guidance / endpoint_type_names)",
    "entity_types": "CANDIDATES endpoint-type validation vocabulary "
                    "(endpoint_type_names) and guidance "
                    "vocabulary when no schema_front is declared "
                    "(derive_guidance fallback rendering)",
    "relation_types": "CANDIDATES guidance vocabulary when no "
                      "schema_front is declared (derive_guidance "
                      "fallback rendering: closed relation list)",
    # CANDIDATES pair-enumeration branch: with
    # pair_enumeration on, stage_candidates replaces
    # the free generative proposer with the roster pair census
    # (pipeline/pair_proposer.py); pair_window selects the enumeration
    # window; roster_pass declares that the batch's roster file is
    # the mention-first roster-pass product (roster_v2.jsonl).
    "pair_enumeration": "CANDIDATES pair-enumeration branch switch "
                        "(stage_candidates)",
    "pair_window": "CANDIDATES pair-enumeration window: "
                   "'sentence' | 'adjacent' (stage_candidates)",
    "roster_pass": "CANDIDATES roster source declaration: true = "
                   "the batch roster is roster_v2.jsonl, built by "
                   "the mention-first roster pass "
                   "(pipeline/roster_pass.py; stage_candidates)",
    # CANDIDATES pair-judge variant: the
    # factorial's winning judge (abstract context x evidence
    # instruction) selected by setup_config; absent = the
    # the default judge (sentence x standard), byte-identical.
    "pair_judge_context": "CANDIDATES pair-enumeration judge "
                          "context: 'sentence' | 'abstract' "
                          "(stage_candidates -> "
                          "pair_proposer.build_pair_prompt_judge)",
    "pair_judge_instruction": "CANDIDATES pair-enumeration judge "
                              "instruction: 'standard' | 'evidence' "
                              "(stage_candidates -> "
                              "pair_proposer.build_pair_prompt_judge)",
    "pair_judge_format": "CANDIDATES pair-enumeration judge "
                         "answer format: 'jf1' = the JF-F1 "
                         "direction slot (stage_candidates -> "
                         "pair_proposer.propose_pairs_for_doc "
                         "jf1=True). Absent = "
                         "the legacy answer format, byte-identical.",
    "pair_judge_symmetric_source": "CANDIDATES pair-enumeration "
                                   "judge: path (repo-root relative "
                                   "or absolute) of the pinned "
                                   "direction-declarations artefact "
                                   "the JF-F1 symmetric relation set "
                                   "is read from (stage_candidates; "
                                   "the family pack's declarations "
                                   "artefact)",
    # CANDIDATES emission-guard relaxations: registered so a
    # pack payload may declare them; absent = the frozen legacy
    # behavior, so registering the keys changes no run that does
    # not declare them).
    "pair_abbrev_guard": "CANDIDATES pair-enumeration sentence "
                         "splitter abbreviation guard "
                         "(stage_candidates -> "
                         "pair_proposer.split_sentences_r3 "
                         "abbrev_guard)",
    "pair_theme_attest_sentence": "CANDIDATES pair-item theme "
                                  "attestation reads the posed "
                                  "pair sentence instead of the "
                                  "item span (stage_candidates "
                                  "guards)",
    "quote_punct_insensitive": "CANDIDATES quote verification "
                               "accepts punctuation-spacing-"
                               "equivalent quotes (stage_candidates "
                               "guards)",
    "identity_seat_decisions": "CANDIDATES identity seat "
                               "decisions file: path (batch-root "
                               "relative or absolute) of the frozen "
                               "JSONL verdicts an offline judge "
                               "produced for rule 4 of identity "
                               "resolution (stage_candidates -> "
                               "proposer.guard_triples "
                               "identity_seat); declaring it "
                               "supersedes the live default — the "
                               "corpus-bound form beats the general "
                               "one",
    "identity_seat_decisions_global": "CANDIDATES identity "
                               "seat decisions file, global "
                               "form: path (batch-root "
                               "relative or absolute) of a "
                               "corpus-level freeze (produced "
                               "by `ontosmith identity-freeze`) "
                               "keying verdicts by the "
                               "(fragment, candidate) pair "
                               "instead of by document; pairs "
                               "the freeze promoted to "
                               "ambiguous defer to the rule "
                               "chain and are surfaced in the "
                               "batch's identity_ambiguous.jsonl "
                               "(stage_candidates -> "
                               "proposer.guard_triples "
                               "identity_seat); declaring it "
                               "supersedes the live default, "
                               "and declaring both file forms "
                               "is refused",
    "identity_seat_live": "CANDIDATES identity seat judged "
                          "live in-run by the frozen completion "
                          "process (rules + decision model over "
                          "assembled evidence dossiers), with "
                          "verdicts recorded in the batch's "
                          "identity_verdicts.jsonl ledger; the "
                          "core baseline declares it on — a pack "
                          "may declare it false to run the "
                          "deterministic rule chain alone, or "
                          "declare identity_seat_decisions "
                          "instead (the frozen file supersedes)",
    "theme_attest_chunk": "CANDIDATES theme-presence guard "
                          "accepts a verb+preposition relation's "
                          "object attested anywhere in the "
                          "proposal's chunk, not only inside the "
                          "shortest quote (stage_candidates -> "
                          "proposer.guard_triples, for packs "
                          "whose relations are verb+preposition "
                          "forms — absent = the quote-only test)",
    # Domain framing for the proposer base prompts: the core
    # templates in
    # pipeline/proposer.py and pipeline/pair_proposer.py are
    # domain-neutral; a family's domain framing is profile data,
    # never a core literal. Absent = the neutral core default.
    "proposer_framing": "CANDIDATES free-proposer triple prompt "
                        "opening line (stage_candidates -> "
                        "proposer.propose_triples_for_doc)",
    "proposer_max_per_chunk": "CANDIDATES free-proposer "
                              "per-chunk proposal ceiling "
                              "(stage_candidates -> "
                              "proposer.propose_triples_for_doc "
                              "max_per_chunk; absent = the core "
                              "default MAX_PER_CHUNK)",
    "proposer_draw_framings": "CANDIDATES free-proposer "
                              "additional draws: one framing "
                              "string per extra pass over every "
                              "chunk, unioned with the base "
                              "draw before the guards "
                              "(stage_candidates -> "
                              "proposer.propose_triples_for_doc "
                              "per framing; absent = a single "
                              "draw under proposer_framing)",
    "proposer_complement_draw": "CANDIDATES free-proposer "
                              "complement pass: one final pass "
                              "that receives the earlier draws' "
                              "items per chunk and extracts only "
                              "what they do not cover "
                              "(stage_candidates -> "
                              "proposer.propose_triples_for_doc "
                              "prior; the core baseline "
                              "declares it on, so a resolved "
                              "config runs the pass unless the "
                              "pack declares it false; absent "
                              "from a bare config = no "
                              "complement pass. The "
                              "pair-enumeration branch does "
                              "not consume this switch)",
    "mention_layer": "CANDIDATES->GATES mention layer "
                     ": the free proposer emits "
                     "per-endpoint mention spans + types + "
                     "verbatim antecedent resolutions, the "
                     "guards verify both spans, and GATES "
                     "judges each resolution before the fact "
                     "(stage_candidates / stage_gates -> "
                     "proposer.mention_layer_enabled; absent "
                     "= off, byte-identical legacy path)",
    "entity_sweep": "CANDIDATES entity sweep: "
                    "an additive, entity-centered second "
                    "proposal pass inside the free-proposer "
                    "branch — a deterministic code census "
                    "names the document's entities, the ones "
                    "that appear as no endpoint of any "
                    "chunk-pass item become anchors, and each "
                    "anchor is re-asked in its own mention "
                    "context under the chunk prompt plus one "
                    "anchor rule; sweep items pass the same "
                    "guards and merge behind the chunk "
                    "channel, which is never shadowed "
                    "(stage_candidates -> "
                    "proposer.entity_sweep_enabled / "
                    "proposer.propose_sweep_for_doc; absent "
                    "= off, byte-identical legacy path)",
    "pair_probe_gate": "CANDIDATES probe gate: an additive "
                       "pair channel inside the "
                       "free-proposer branch — the gate "
                       "builds the document's pair census "
                       "over the free channel's own endpoints "
                       "(the proposer roster), judges a "
                       "random probe sample first, and runs "
                       "the full census only when the "
                       "probe's hit rate clears the policy "
                       "floor (pipeline/probe_gate.py); pair "
                       "records merge behind the free channel. "
                       "Requires a declared relation "
                       "inventory — an open-inventory profile "
                       "leaves the gate inert (stage_candidates "
                       "-> profile_config."
                       "pair_probe_gate_enabled / "
                       "pair_proposer.propose_pairs_subset; "
                       "absent = off, byte-identical legacy "
                       "path)",
    "slot_framing": "CANDIDATES clause-slot prompt opening line "
                    "(stage_candidates -> "
                    "proposer.propose_slots_for_doc)",
    "slot_rules": "CANDIDATES clause-slot prompt rules block "
                  "(stage_candidates -> "
                  "proposer.propose_slots_for_doc)",
    "pair_judge_generic_relation": "CANDIDATES pair-judge evidence "
                                   "instruction: the inventory's "
                                   "generic-member relation name "
                                   "(stage_candidates -> "
                                   "pair_proposer."
                                   "build_pair_prompt_judge)",
    # ADJUDICATE (stage_adjudicate, 0.2.1 two-pass build):
    # the Pass D adjudication layer between CANDIDATES and
    # GATES — every candidate is decided keep / retype / veto
    # under the eight proposal-discipline clauses with full-
    # excerpt evidence, and every decision is recorded in the
    # batch's adjudication.jsonl (pipeline/adjudication.py).
    "adjudication_layer": "ADJUDICATE Pass D adjudication "
                          "layer switch (stage_adjudicate -> "
                          "pipeline.adjudication; absent = off, "
                          "byte-identical single-pass path)",
    # SHIP_GATE (stage_ship_gate, 0.2.1): the full-population
    # verification gate between ROUTE and WRITE — every
    # store-bound triple is independently audited against
    # quote completeness; failures get one retype + re-audit,
    # second failures are excluded, and the batch record
    # carries the shipped / excluded / vetoed accounting.
    "full_verification_gate": "SHIP_GATE full-population "
                              "verification gate switch "
                              "(stage_ship_gate -> "
                              "pipeline.adjudication; absent "
                              "= off, byte-identical path)",
    # CANDIDATES canonical vocabularies (0.2.1 recording-time
    # normalisation): per declared slot category, a
    # surface -> canonical-key map. Candidates in a declared
    # category carry the canonical key beside the verbatim
    # value from CANDIDATES on; WRITE stores the value under
    # the canonical key. Unmapped values are named, counted
    # build events — never silently dropped.
    "canonical_vocabularies": "CANDIDATES/WRITE recording-time "
                              "canonical vocabularies: "
                              "{category: {surface: canonical}} "
                              "(stage_candidates / stage_write "
                              "-> pipeline.profile_config."
                              "canonical_key_for; absent = no "
                              "canonicalisation)",
    # Language resolution (batch creation + ADJUDICATE /
    # SHIP_GATE): the run's language pin and the surface
    # artefacts it froze. Creation reads the pin (batch_cli
    # --language overrides it), resolves the installed
    # language packs, and freezes both keys into the batch's
    # resolved config; the stages rebuild the run's Surfaces
    # from the frozen artefacts (batch_run language
    # resolution). Any profile or pack payload may declare
    # the pin.
    "language": "Language pin: 'auto' or a language code; "
                "read at batch creation (batch_cli.cmd_create) "
                "and honoured by the run's language resolution "
                "(batch_run: ingest detection + ADJUDICATE / "
                "SHIP_GATE surface threading)",
    "language_surfaces": "The frozen {lang: surface artefact} "
                         "map batch creation resolved from the "
                         "installed language packs "
                         "(batch_cli.cmd_create); ADJUDICATE / "
                         "SHIP_GATE rebuild the run's Surfaces "
                         "from it (batch_run)",
    "language_surfaces_format2": "The frozen {lang: format-2 "
                         "surface artefact} map batch creation "
                         "resolved from the installed language "
                         "packs beside the format-1 map "
                         "(batch_cli.cmd_create); its presence "
                         "in the frozen config is what puts a "
                         "run on the format-2 router — a batch "
                         "frozen without it keeps the legacy "
                         "routing byte-identically (batch_run "
                         "language resolution)",
    # ROUTE (stage_route)
    "c1_whitelist": "ROUTE Arm C C1 demotions (_c1_whitelist)",
    # WRITE (stage_write)
    "relation_map": "WRITE relation normalization "
                    "(RelationNormalizer profile_map)",
    "relation_declarations_source": "WRITE relation "
                    "declarations: path (repo-root relative or "
                    "absolute) of the pinned relation-"
                    "declarations artefact the WRITE map's "
                    "canonicalizations and declared vocabulary "
                    "are read from (stage_write -> "
                    "relation_map.write_map; the family pack's "
                    "declarations artefact)",
    "merge_prohibited_type_pairs": "WRITE ER merge prohibitions, "
                                   "both channels "
                                   "(prohibited_type_pairs)",
}

# Declared metadata: provenance and batch-parameter declarations.
# These keys carry no pipeline behavior promise — batch parameters
# are BatchConfig values; the profile records the declared values
# the batch was authored under — but they are legitimate profile
# content, so validation accepts them explicitly rather than by
# silence. Any OTHER unregistered key fails validation.
METADATA_KEYS: set[str] = {
    "family", "profile_version", "profile_hash", "corpus_scope",
    "consumption_note",
    # industry-pack declaration (docs/PACK_DESIGN.md):
    # a setup_config may declare the pack it is the payload of;
    # the declaration is provenance metadata in v0 — the pack
    # manifest (packs/<id>/pack.json) is the identity record.
    "pack_id", "pack_version",
    # batch-parameter declarations (mirrored into BatchConfig)
    "triple_threshold", "review_band", "er_threshold",
    "er_cross_doc_min_p_same", "chunk_window_chars",
    "chunk_min_chars", "route_baseline", "er_auto_merge",
    "er_alias_sources", "batch_cost_cap_usd",
    # LEGACY declarations: inert
    # mirrors that NAME connection-layer bindings — the live
    # embed binding is BatchConfig.embed_model (defaulted from
    # the reference profile) and the live provider routing is
    # the transports' reference-profile preset. Accepted only
    # so the shipped hash-pinned payloads keep validating;
    # dropped from payloads at their next version bump, after
    # which these two entries leave the registry too.
    "embed_model", "provider_sort",
    # observed-corpus annotations (setup-service records)
    "redaction_markers_observed",
}


#: The domain-framing keys (§5 of the module docstring):
#: the one setup_config surface a family's own generated
#: profile may redeclare over a binding pack's payload at
#: batch creation (docs/PACK_DESIGN.md §1.3, the framing
#: exception). Every other key keeps the §1.3 precedence —
#: the pack governs where it declares, the core elsewhere.
FRAMING_KEYS = ("proposer_framing", "proposer_draw_framings",
                "slot_framing",
                "slot_rules", "pair_judge_generic_relation")


def framing_declarations(cfg: dict | None) -> dict:
    """The framing declarations a setup_config carries:
    exactly the FRAMING_KEYS it declares, verbatim ({} when
    it declares none)."""
    cfg = cfg or {}
    return {k: cfg[k] for k in FRAMING_KEYS if k in cfg}


def _is_registered(key: str) -> bool:
    return (key in CONSUMED_KEYS or key in METADATA_KEYS
            or key.endswith("_note"))


_LANGUAGE_CODE_RE = re.compile(r"[a-z]{2,3}")


def is_language_pin(value) -> bool:
    """A well-formed language pin: the string ``"auto"`` or a
    language code (two or three lowercase letters)."""
    return isinstance(value, str) and (
        value == "auto"
        or _LANGUAGE_CODE_RE.fullmatch(value) is not None)


def setup_config_errors(cfg: dict, *, merged: bool = False) -> list[str]:
    """Fail-closed validation of one setup_config dict.

    Returns a list of human-readable errors (empty = valid). Every
    unregistered key is named — an unconsumed key is exactly the
    silent-no-op failure these keys were declared for.

    ``merged`` marks a post-resolution dict (core baseline overlaid
    by a pack): checks that only make sense within a single
    authored layer are skipped there.
    """
    errors: list[str] = []
    if not isinstance(cfg, dict):
        return [f"setup_config is not a JSON object "
                f"({type(cfg).__name__})"]
    for key in cfg:
        if not _is_registered(key):
            errors.append(
                f"setup_config key {key!r} has no registered "
                f"consumer (pipeline/profile_config.py CONSUMED_KEYS / "
                f"METADATA_KEYS) — register it, declare it metadata, "
                f"or remove it; an unconsumed key is a silent no-op")
    g = cfg.get("proposer_guidance")
    if g is not None and not isinstance(g, str):
        errors.append("setup_config key 'proposer_guidance' must be "
                      "a string")
    isl = cfg.get("identity_seat_live")
    if isl is not None and not isinstance(isl, bool):
        errors.append("setup_config key 'identity_seat_live' must be "
                      "a boolean")
    for _bool_key in ("adjudication_layer", "full_verification_gate"):
        _bv = cfg.get(_bool_key)
        if _bv is not None and not isinstance(_bv, bool):
            errors.append(f"setup_config key {_bool_key!r} must be "
                          "a boolean")
    lang_pin = cfg.get("language")
    if lang_pin is not None and not is_language_pin(lang_pin):
        errors.append(
            "setup_config key 'language' must be a string: "
            "'auto' or a well-formed language code (two or "
            "three lowercase letters)")
    lang_surfaces = cfg.get("language_surfaces")
    if lang_surfaces is not None:
        if not isinstance(lang_surfaces, dict) or not all(
                isinstance(k, str) and isinstance(v, dict)
                for k, v in lang_surfaces.items()):
            errors.append(
                "setup_config key 'language_surfaces' must be "
                "an object mapping language codes to surface "
                "artefacts (it is written by batch creation, "
                "not authored)")
    lang_surfaces_f2 = cfg.get("language_surfaces_format2")
    if lang_surfaces_f2 is not None:
        if not isinstance(lang_surfaces_f2, dict) or not all(
                isinstance(k, str) and isinstance(v, dict)
                for k, v in lang_surfaces_f2.items()):
            errors.append(
                "setup_config key 'language_surfaces_format2' "
                "must be an object mapping language codes to "
                "format-2 surface artefacts (it is written by "
                "batch creation, not authored)")
    cv = cfg.get("canonical_vocabularies")
    if cv is not None:
        if not isinstance(cv, dict):
            errors.append("setup_config key 'canonical_vocabularies' "
                          "must be an object {category: "
                          "{surface: canonical}}")
        else:
            for cat, mapping in cv.items():
                if not isinstance(mapping, dict) or not mapping \
                        or not all(
                            isinstance(s, str) and s.strip()
                            and isinstance(c, str) and c.strip()
                            for s, c in mapping.items()):
                    errors.append(
                        f"canonical_vocabularies[{cat!r}] must be a "
                        "non-empty object of non-empty string "
                        "surface -> canonical entries")
    if not merged and isl is True \
            and cfg.get("identity_seat_decisions") is not None:
        # One payload, two seat forms is an authoring
        # ambiguity: refuse it here. Across layers the
        # merge is NOT an error — the core baseline's
        # live default under a domain pack's decisions
        # file is the normal supersede (the stage honors
        # the file form).
        errors.append("setup_config declares both identity seat "
                      "forms (identity_seat_live and "
                      "identity_seat_decisions); declare one — "
                      "the decisions file, or the live seat "
                      "(identity_seat_live false + a decisions "
                      "file is the explicit file form)")
    isdg = cfg.get("identity_seat_decisions_global")
    if isdg is not None and not isinstance(isdg, str):
        errors.append("setup_config key "
                      "'identity_seat_decisions_global' must be "
                      "a string (the freeze file's path)")
    if not merged and isdg is not None \
            and cfg.get("identity_seat_decisions") is not None:
        # Two file forms in one payload: the per-document
        # file and the global freeze key the same verdicts
        # differently, so which one governs is an authoring
        # ambiguity — refuse it, as with the live form.
        errors.append("setup_config declares both identity "
                      "decisions file forms "
                      "(identity_seat_decisions and "
                      "identity_seat_decisions_global); declare "
                      "one — the per-document file, or the "
                      "global freeze")
    if not merged and isl is True and isdg is not None:
        errors.append("setup_config declares both identity seat "
                      "forms (identity_seat_live and "
                      "identity_seat_decisions_global); declare "
                      "one — the global freeze file, or the "
                      "live seat (identity_seat_live false + a "
                      "freeze file is the explicit file form)")
    sf = cfg.get("schema_front")
    if sf is not None and not isinstance(sf, dict):
        errors.append("setup_config key 'schema_front' must be an "
                      "object with entity_inventory / "
                      "relation_inventory")
    if isinstance(sf, dict):
        # Directionality declarations (schema data consumed
        # by _render_schema_front): values are a closed vocabulary,
        # validated here so a typo fails closed at creation rather
        # than silently rendering the default statement.
        rd = sf.get("relation_directionality")
        if rd is not None and rd not in ("directed", "undirected"):
            errors.append(
                "schema_front key 'relation_directionality' must "
                "be 'directed' or 'undirected'")
        for r in sf.get("relation_inventory") or []:
            if not isinstance(r, dict):
                continue
            d = r.get("direction")
            if d is not None and d not in ("directed", "symmetric"):
                errors.append(
                    f"schema_front relation {r.get('type')!r}: "
                    f"'direction' must be 'directed' or "
                    f"'symmetric'")
            inv = r.get("inverse_of")
            if inv is not None and not (isinstance(inv, str)
                                        and inv.strip()):
                errors.append(
                    f"schema_front relation {r.get('type')!r}: "
                    f"'inverse_of' must be a non-empty relation "
                    f"name")
        for e in sf.get("entity_inventory") or []:
            if not isinstance(e, dict):
                continue
            for defect in attribute_declaration_defects(
                    e.get("attributes")):
                errors.append(
                    f"schema_front entity {e.get('type')!r}: "
                    f"{defect}")
    for bkey in ("pair_enumeration", "roster_pass",
                 "pair_abbrev_guard", "pair_theme_attest_sentence",
                 "quote_punct_insensitive", "theme_attest_chunk"):
        bv = cfg.get(bkey)
        if bv is not None and not isinstance(bv, bool):
            errors.append(
                f"setup_config key {bkey!r} must be a boolean")
    rw = cfg.get("role_words")
    if rw is not None and not (
            isinstance(rw, (list, tuple)) and rw and all(
                isinstance(w, str) and w.strip() for w in rw)):
        errors.append(
            "setup_config key 'role_words' must be a non-empty "
            "list of non-empty strings (the role-word guard "
            "vocabulary, resolved from pack data)")
    pw = cfg.get("pair_window")
    if pw is not None and pw not in ("sentence", "adjacent"):
        errors.append(
            "setup_config key 'pair_window' must be 'sentence' or "
            "'adjacent'")
    pjc = cfg.get("pair_judge_context")
    if pjc is not None and pjc not in ("sentence", "abstract"):
        errors.append(
            "setup_config key 'pair_judge_context' must be "
            "'sentence' or 'abstract'")
    pji = cfg.get("pair_judge_instruction")
    if pji is not None and pji not in ("standard", "evidence"):
        errors.append(
            "setup_config key 'pair_judge_instruction' must be "
            "'standard' or 'evidence'")
    pjf = cfg.get("pair_judge_format")
    if pjf is not None and pjf != "jf1":
        errors.append(
            "setup_config key 'pair_judge_format' must be 'jf1' "
            "(the only registered format; omit the key for the "
            "legacy format)")
    pss = cfg.get("pair_judge_symmetric_source")
    if pss is not None and not (isinstance(pss, str) and pss.strip()):
        errors.append(
            "setup_config key 'pair_judge_symmetric_source' must "
            "be a non-empty string (path to the pinned direction-"
            "declarations artefact)")
    if pjf == "jf1" and not (isinstance(pss, str) and pss.strip()):
        errors.append(
            "setup_config key 'pair_judge_format' is 'jf1' but "
            "'pair_judge_symmetric_source' is not declared — the "
            "JF-F1 symmetric set must come from a pinned pack "
            "artefact, never from core code (fail closed)")
    rds = cfg.get("relation_declarations_source")
    if rds is not None and not (isinstance(rds, str) and rds.strip()):
        errors.append(
            "setup_config key 'relation_declarations_source' must "
            "be a non-empty string (path to the pinned relation-"
            "declarations artefact)")
    rmap = cfg.get("relation_map")
    if rmap is not None:
        if not isinstance(rmap, dict):
            errors.append(
                "setup_config key 'relation_map' must be an "
                "object mapping surface -> canonical")
        else:
            for surf, target in rmap.items():
                if isinstance(target, str) and target:
                    continue
                if isinstance(target, dict) \
                        and isinstance(target.get("canonical"), str) \
                        and target["canonical"] \
                        and isinstance(target.get("flipped"), bool):
                    continue
                errors.append(
                    f"setup_config 'relation_map' entry {surf!r} "
                    "must be a canonical relation string or a "
                    "{'canonical': str, 'flipped': bool} "
                    "declaration object")
    for fkey in FRAMING_KEYS:
        if fkey == "proposer_draw_framings":
            continue  # list-typed; validated by its own rule below
        fv = cfg.get(fkey)
        if fv is not None and not (isinstance(fv, str) and fv.strip()):
            errors.append(
                f"setup_config key {fkey!r} must be a non-empty "
                f"string (domain framing carried as profile data)")
    df = cfg.get("proposer_draw_framings")
    if df is not None and not (
            isinstance(df, list) and 1 <= len(df) <= 4 and all(
                isinstance(x, str) and x.strip() for x in df)):
        errors.append(
            "setup_config key 'proposer_draw_framings' must be "
            "a list of 1-4 non-empty framing strings")
    cd = cfg.get("proposer_complement_draw")
    if cd is not None and not isinstance(cd, bool):
        errors.append(
            "setup_config key 'proposer_complement_draw' must "
            "be a boolean")
    pairs = cfg.get("merge_prohibited_type_pairs")
    if pairs is not None:
        ok = isinstance(pairs, list) and all(
            isinstance(p, (list, tuple)) and len(p) == 2
            and all(isinstance(t, str) and t for t in p)
            and p[0] != p[1]
            for p in pairs)
        if not ok:
            errors.append(
                "setup_config key 'merge_prohibited_type_pairs' "
                "must be a list of [typeA, typeB] string pairs with "
                "typeA != typeB")
    return errors


def attribute_declaration_defects(attributes) -> list[str]:
    """Shape defects of one entity entry's ``attributes``
    declaration list (schema_front value attributes). Returns human-readable defect strings
    (empty = valid); an absent list is valid — a type that
    declares no attributes behaves exactly as before. The
    vocabulary is closed: a snake_case name, a value_type in
    pipeline.value_normalize.VALUE_TYPES, boolean
    required/multi flags, an optional non-empty definition.
    Shared by setup_config validation here and the ontology
    builder's draft validation, so a declaration is held to
    one shape in both places."""
    if attributes is None:
        return []
    if not isinstance(attributes, list):
        return ["'attributes' must be a list of declaration "
                "objects"]
    defects: list[str] = []
    seen: set[str] = set()
    for i, decl in enumerate(attributes):
        where = f"attributes[{i}]"
        if not isinstance(decl, dict):
            defects.append(f"{where}: declaration is not an "
                           f"object")
            continue
        name = decl.get("name")
        if not (isinstance(name, str) and name):
            defects.append(f"{where}: declaration has no "
                           f"non-empty 'name'")
            continue
        if not value_normalize.ATTRIBUTE_NAME_RE.match(name):
            defects.append(
                f"{where}: attribute name {name!r} is not a "
                f"snake_case slug (^[a-z][a-z0-9_]*$) — the "
                f"name becomes a graph property name")
        if name in seen:
            defects.append(
                f"{where}: attribute {name!r} is declared "
                f"twice on this type — an attribute is "
                f"defined in exactly one place")
        seen.add(name)
        value_type = decl.get("value_type")
        if value_type not in value_normalize.VALUE_TYPES:
            defects.append(
                f"{where}: value_type {value_type!r} is not "
                f"one of the closed set "
                f"{value_normalize.VALUE_TYPES} — there is "
                f"no free-string value type")
        for flag in ("required", "multi"):
            if flag in decl and not isinstance(decl[flag],
                                               bool):
                defects.append(
                    f"{where}: {flag!r} must be a boolean")
        definition = decl.get("definition")
        if definition is not None and not (
                isinstance(definition, str)
                and definition.strip()):
            defects.append(
                f"{where}: 'definition' must be a non-empty "
                f"string when present")
    return defects


def entity_attributes(cfg: dict | None,
                      entity_type: str) -> list[dict]:
    """The value attributes the profile's schema_front
    declares for one entity type (declaration dicts, in
    declaration order). Empty when the profile carries no
    schema_front, the type is not in the inventory, or the
    type declares none."""
    sf = (cfg or {}).get("schema_front")
    if not isinstance(sf, dict):
        return []
    for entry in sf.get("entity_inventory") or []:
        if isinstance(entry, dict) \
                and entry.get("type") == entity_type:
            return [a for a in entry.get("attributes") or []
                    if isinstance(a, dict)]
    return []


def declared_attribute(cfg: dict | None, entity_type: str,
                       name: str) -> dict | None:
    """One declared attribute by (entity type, name), or
    None — an undeclared attribute does not exist for
    extraction (design: declaration first)."""
    for decl in entity_attributes(cfg, entity_type):
        if decl.get("name") == name:
            return decl
    return None


def schema_front_has_attributes(cfg: dict | None) -> bool:
    """True when any entity type in the profile's
    schema_front declares at least one value attribute."""
    sf = (cfg or {}).get("schema_front")
    if not isinstance(sf, dict):
        return False
    return any(isinstance(e, dict) and e.get("attributes")
               for e in sf.get("entity_inventory") or [])


def entity_type_names(cfg: dict | None) -> set[str]:
    """The profile's declared entity-type vocabulary.

    Accepts both authored shapes: a list of type-name strings, or a
    list of {"type": name, ...} objects.
    """
    out: set[str] = set()
    for e in (cfg or {}).get("entity_types") or []:
        if isinstance(e, str) and e:
            out.add(e)
        elif isinstance(e, dict) and e.get("type"):
            out.add(str(e["type"]))
    return out


def endpoint_type_names(cfg: dict | None) -> set[str]:
    """Types a relation endpoint may carry (the validation set).

    When the profile carries a schema_front, its entity inventory
    is authoritative: entries whose role is not "entity" (e.g.
    OrganismTaxon, role qualifier_never_entity) are NOT
    endpoint types — a proposer tagging an endpoint with one has
    the tag dropped at the guards, exactly like an unknown type.
    Without a schema_front, the declared entity_types vocabulary
    is the set.
    """
    cfg = cfg or {}
    sf = cfg.get("schema_front")
    if isinstance(sf, dict) and sf.get("entity_inventory"):
        return {str(e["type"]) for e in sf["entity_inventory"]
                if isinstance(e, dict) and e.get("type")
                and e.get("role", "entity") == "entity"}
    return entity_type_names(cfg)


def prohibited_type_pairs(cfg: dict | None) -> set[frozenset]:
    """Configured merge prohibitions as a set of unordered pairs."""
    out: set[frozenset] = set()
    for p in (cfg or {}).get("merge_prohibited_type_pairs") or []:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            out.add(frozenset((str(p[0]), str(p[1]))))
    return out


def type_pair_prohibited(type_a: str, type_b: str,
                         pairs: set[frozenset]) -> bool:
    """True iff both types are present, differ, and the unordered
    pair is configured prohibited. An untyped side (empty string)
    is never prohibited — untyped pairs keep legacy behavior."""
    if not type_a or not type_b or type_a == type_b or not pairs:
        return False
    return frozenset((type_a, type_b)) in pairs


def _render_schema_front(sf: dict) -> str:
    """Deterministic rendering of a schema_front inventory into
    proposer guidance text. Data-driven: every string below comes
    from the profile except the fixed framing/instructions."""
    lines: list[str] = []
    lines.append(
        "## Corpus schema (from this corpus's profile — binding)")
    lines.append(
        "The excerpt is NOT a commercial contract excerpt; it is a "
        "document from the corpus this schema describes. Where the "
        "generic instructions above conflict with this schema, this "
        "schema wins.")
    entities = [e for e in sf.get("entity_inventory") or []
                if isinstance(e, dict) and e.get("type")]
    if entities:
        lines.append("")
        lines.append("### Entity types (closed inventory)")
        lines.append(
            "Extract ONLY entities of the types marked [entity]. "
            "Report each endpoint's type as \"subject_type\" / "
            "\"object_type\" using the exact type name.")
        not_entities: dict[str, list[str]] = {}
        for e in entities:
            role = e.get("role", "entity")
            head = f"- {e['type']} [{role}]: {e.get('definition', '')}"
            lines.append(head)
            forms = [str(x) for x in e.get("form_examples") or []]
            if forms:
                lines.append(f"  Typical forms: {'; '.join(forms)}")
            # Declared value attributes render only when the
            # entry declares them — an entry without an
            # "attributes" list renders byte-identically to
            # before, so frozen guidance never moves.
            for a in e.get("attributes") or []:
                if not (isinstance(a, dict) and a.get("name")):
                    continue
                flags = [str(a.get("value_type") or "")]
                if a.get("required"):
                    flags.append("required")
                if a.get("multi"):
                    flags.append("multiple values allowed")
                head = (f"  Attribute {a['name']} "
                        f"({', '.join(flags)})")
                if a.get("definition"):
                    head += f": {a['definition']}"
                lines.append(head)
            if role != "entity":
                lines.append(
                    "  NEVER an entity and NEVER a relation "
                    "endpoint; do not extract it.")
            for cat, examples in (e.get("not_entities")
                                  or {}).items():
                bucket = not_entities.setdefault(str(cat), [])
                for ex in examples or []:
                    if str(ex) not in bucket:
                        bucket.append(str(ex))
        if not_entities:
            lines.append("")
            lines.append("### Never entities (any type)")
            lines.append(
                "The following are NOT entities and must never "
                "appear as a subject or object:")
            for cat, examples in not_entities.items():
                lines.append(
                    f"- {cat.replace('_', ' ')}: "
                    f"{'; '.join(examples)}")
    relations = [r for r in sf.get("relation_inventory") or []
                 if isinstance(r, dict) and r.get("type")]
    if relations:
        lines.append("")
        lines.append("### Relation inventory (closed)")
        # The directionality statement is schema DATA, not
        # a core constant. A schema_front declaring
        # relation_directionality="directed" gets the directed
        # statement; an undeclared schema_front (and one declaring
        # "undirected") gets the historical sentence byte-for-byte,
        # so frozen guidance (BioRED's, whose profile records the
        # undirected decision) is unchanged.
        if sf.get("relation_directionality") == "directed":
            dir_stmt = (
                "Relations are directed: report the subject and "
                "object in the direction the relation holds — do "
                "not swap endpoints; the inventory marks the "
                "symmetric exceptions.")
        else:
            dir_stmt = ("Relations are undirected: endpoint order "
                        "does not matter.")
        lines.append(
            "Extract ONLY these relations, and report \"relation\" "
            "as the exact inventory name (not a verb phrase from "
            f"the text). {dir_stmt}")
        for r in relations:
            lines.append(f"- {r['type']}: {r.get('definition', '')}")
            sig = r.get("endpoint_signature") or []
            if sig:
                lines.append(
                    f"  Endpoint signature: {'; '.join(str(s) for s in sig)}")
            if r.get("signature_note"):
                lines.append(f"  {r['signature_note']}")
            # Per-relation direction declarations render as
            # note lines when the payload declares them; payloads
            # declaring neither field render exactly as before.
            if r.get("direction") == "symmetric":
                lines.append(
                    "  Direction: symmetric — endpoint order does "
                    "not matter for this relation.")
            if r.get("inverse_of"):
                lines.append(
                    f"  Inverse: {r['inverse_of']} — the same fact "
                    "in the opposite direction is stated with that "
                    "relation and the endpoints swapped.")
            if r.get("extraction_intent"):
                lines.append(
                    f"  Extraction intent: {r['extraction_intent']}")
    prohibitions = [p for p in sf.get("merge_prohibitions") or []
                    if isinstance(p, dict) and p.get("rule")]
    if prohibitions:
        lines.append("")
        lines.append("### Merge prohibitions (identity rules)")
        for p in prohibitions:
            pid = f"{p['id']}: " if p.get("id") else ""
            lines.append(f"- {pid}{p['rule']}")
        lines.append(
            "These bind extraction too: never report one surface "
            "under two different types.")
    lines.append("")
    lines.append(
        "Output shape per triple: {\"subject\": ..., "
        "\"subject_type\": ..., \"relation\": <exact inventory "
        "name>, \"object\": ..., \"object_type\": ..., "
        "\"quote\": ...}. The quote rules above are unchanged: "
        "shortest verbatim phrase, character-for-character.")
    if any(isinstance(e, dict) and e.get("attributes")
           for e in entities):
        lines.append(
            "Declared value attributes: when the text states "
            "a value for an attribute declared above, report "
            "it as its own item in the same array: "
            "{\"entity\": <the entity's surface>, "
            "\"entity_type\": <exact type name>, \"attribute\": "
            "<exact attribute name>, \"value\": <the value "
            "exactly as written>, \"quote\": ...}. A value is "
            "not an entity — never report one as a subject or "
            "object, and report only attributes the schema "
            "declares.")
    return "\n".join(lines)


def _render_vocabularies(cfg: dict) -> str:
    """Fallback guidance for a profile that declares type/relation
    vocabularies but no schema_front: the closed inventories alone,
    without definitions. Keeps entity_types / relation_types real
    consumers of the guidance channel for such profiles."""
    lines = ["## Corpus schema (from this corpus's profile — "
             "binding)",
             "The excerpt is NOT a commercial contract excerpt; "
             "it is a document from the corpus this profile "
             "describes. Where the generic instructions above "
             "conflict with this schema, this schema wins."]
    etypes = sorted(entity_type_names(cfg))
    if etypes:
        lines.append("")
        lines.append("### Entity types (closed inventory)")
        lines.append(
            "Extract ONLY entities of these types. Report each "
            "endpoint's type as \"subject_type\" / \"object_type\" "
            "using the exact type name.")
        for t in etypes:
            lines.append(f"- {t}")
    rtypes = [str(r) for r in cfg.get("relation_types") or []]
    if rtypes:
        lines.append("")
        lines.append("### Relation inventory (closed)")
        lines.append(
            "Extract ONLY these relations, and report \"relation\" "
            "as the exact inventory name (not a verb phrase from "
            "the text).")
        for t in rtypes:
            lines.append(f"- {t}")
    lines.append("")
    lines.append(
        "Output shape per triple: {\"subject\": ..., "
        "\"subject_type\": ..., \"relation\": <exact inventory "
        "name>, \"object\": ..., \"object_type\": ..., "
        "\"quote\": ...}. The quote rules above are unchanged: "
        "shortest verbatim phrase, character-for-character.")
    return "\n".join(lines)


# ------------------------------------------------------------------
# Industry packs (docs/PACK_DESIGN.md).
#
# A pack is the versioned home of one domain's content. Its
# manifest (packs/<pack_id>/pack.json) names the profile payload
# it binds — a setup_config file, pinned by sha256 — so the pack
# never forks content: the payload stays the single source the
# profile channel consumes, and the pin is the definition-fixing
# rule made executable. Loading is fail-closed in the #51 sense:
# a malformed manifest, a payload whose bytes no longer match
# the pin, or a payload that fails setup_config validation all
# refuse to load, naming the reason. A pack whose pin verifies
# and whose payload validates loads to exactly the setup_config
# dict the channel already consumes — byte-identical behavior is
# proven by scripts/test_pack_v0.py.
#
# RESOLUTION. resolve_setup_config()
# layers the core/default pack (packs/core/) under a
# specified domain pack: the core payload is the baseline,
# and for each key the specified pack declares, the pack's
# value governs — for every key it does not declare, the
# core default governs (docs/PACK_DESIGN.md §1.3).
# Both layers load through pack_setup_config, so both pins
# verify and both payloads validate before the merge; the
# merged dict is validated again, and any failure refuses the
# whole resolution — there is no fallback to the baseline
# under a specified pack's name (§1.4).
# ------------------------------------------------------------------

_PACK_REQUIRED_FIELDS = ("pack_format", "pack_id", "pack_version",
                         "profile_family", "payload")
_PACK_PAYLOAD_REQUIRED = ("kind", "path", "sha256")


def _pack_root(pack_dir) -> Path:
    """The workspace root a pack directory belongs to:
    the parent of the ``packs`` tree the pack sits in —
    ``packs/<pack>`` or ``packs/<category>/<pack>``.
    Artefact paths in a manifest are workspace-relative,
    so they resolve against this root."""
    p = Path(pack_dir).resolve()
    for ancestor in p.parents:
        if ancestor.name == "packs":
            return ancestor.parent
    return p.parent.parent


def load_pack_manifest(pack_dir) -> dict:
    """Parse + structurally validate a pack manifest.

    Fail-closed: a missing file, invalid JSON, a missing required
    field, or an unsupported pack_format raises ValueError naming
    the defect. The manifest is then validated against the pack
    schema (packs/pack.schema.json, via pipeline.pack_schema —
    the field-level definition of pack_format 1): any schema
    defect — a bad enum value, a malformed pin, a field the
    format does not define — also refuses, naming each defect.
    The payload pin is verified by pack_setup_config, not here
    (manifest-level checks only)."""
    import json
    from pathlib import Path
    pack_dir = Path(pack_dir)
    mpath = pack_dir / "pack.json"
    if not mpath.exists():
        raise ValueError(f"pack manifest not found: {mpath}")
    try:
        manifest = json.loads(mpath.read_text())
    except Exception as e:
        raise ValueError(f"pack manifest {mpath} is not valid "
                         f"JSON: {e}") from e
    if not isinstance(manifest, dict):
        raise ValueError(f"pack manifest {mpath} is not a JSON "
                         f"object")
    for f in _PACK_REQUIRED_FIELDS:
        if f not in manifest:
            raise ValueError(f"pack manifest {mpath} is missing "
                             f"required field {f!r}")
    if manifest["pack_format"] != 1:
        raise ValueError(f"pack {manifest.get('pack_id')!r}: "
                         f"unsupported pack_format "
                         f"{manifest['pack_format']!r} (this loader "
                         f"reads format 1)")
    payload = manifest["payload"]
    if not isinstance(payload, dict):
        raise ValueError(f"pack {manifest['pack_id']!r}: payload "
                         f"is not an object")
    for f in _PACK_PAYLOAD_REQUIRED:
        if f not in payload:
            raise ValueError(f"pack {manifest['pack_id']!r}: "
                             f"payload is missing {f!r}")
    if payload["kind"] != "setup_config":
        raise ValueError(f"pack {manifest['pack_id']!r}: payload "
                         f"kind {payload['kind']!r} is not "
                         f"'setup_config' (format 1 carries one "
                         f"setup_config payload)")
    from . import pack_schema
    defects = pack_schema.validate_pack_manifest(
        manifest, hint_dirs=[mpath.parent.parent])
    if defects:
        raise ValueError(
            f"pack manifest {mpath} fails the pack schema "
            f"(packs/pack.schema.json): "
            + "; ".join(defects))
    return manifest


def pack_setup_config(pack_dir) -> dict:
    """The pack's payload as a setup_config dict, pin-verified.

    The payload bytes must hash to the manifest's pin (a drifted
    payload is a different pack version, never a silent edit) and
    must pass the same fail-closed setup_config validation as any
    profile config. Any failure raises ValueError naming it."""
    import hashlib
    import json
    manifest = load_pack_manifest(pack_dir)
    root = _pack_root(pack_dir)
    ppath = root / manifest["payload"]["path"]
    if not ppath.exists():
        raise ValueError(f"pack {manifest['pack_id']!r}: payload "
                         f"file not found: {ppath}")
    digest = hashlib.sha256(ppath.read_bytes()).hexdigest()
    if digest != manifest["payload"]["sha256"]:
        raise ValueError(
            f"pack {manifest['pack_id']!r}: payload pin mismatch "
            f"— manifest pins sha256:{manifest['payload']['sha256'][:16]}… "
            f"but {ppath} hashes to sha256:{digest[:16]}…; a "
            f"changed payload is a new pack version, not an edit")
    try:
        payload_text = ppath.read_text()
    except FileNotFoundError as e:
        raise ValueError(f"pack {manifest['pack_id']!r}: payload "
                         f"file not found: {ppath}") from e
    try:
        cfg = json.loads(payload_text)
    except Exception as e:
        raise ValueError(f"pack {manifest['pack_id']!r}: payload "
                         f"{ppath} is not valid JSON: {e}") from e
    errs = setup_config_errors(cfg)
    if errs:
        raise ValueError(f"pack {manifest['pack_id']!r}: payload "
                         f"fails setup_config validation: "
                         + "; ".join(errs))
    return cfg


def pack_role_words(pack_dir) -> frozenset | None:
    """The pack's role-word guard vocabulary, or None.

    The vocabulary is pack DATA: a pack whose payload
    declares ``role_word_rules_from_profile`` ships the word
    set as a ``role_words`` artefact in its manifest, sha256
    -pinned like the payload (the fitted-qualifiers route).
    Returns None when the manifest lists no such
    artefact. Fail-closed: a listed artefact that is missing,
    malformed, or pin-drifted raises ValueError naming the
    defect — a declared guard never runs with a guessed
    vocabulary.
    """
    import hashlib
    import json
    manifest = load_pack_manifest(pack_dir)
    root = _pack_root(pack_dir)
    for art in manifest.get("artefacts") or []:
        if not isinstance(art, dict) \
                or art.get("kind") != "role_words":
            continue
        apath = root / art["path"]
        if not apath.exists():
            raise ValueError(
                f"pack {manifest['pack_id']!r}: role_words "
                f"artefact not found: {apath}")
        digest = hashlib.sha256(apath.read_bytes()).hexdigest()
        if art.get("sha256") and digest != art["sha256"]:
            raise ValueError(
                f"pack {manifest['pack_id']!r}: role_words "
                f"artefact pin mismatch — manifest pins "
                f"sha256:{art['sha256'][:16]}… but {apath} "
                f"hashes to sha256:{digest[:16]}…")
        try:
            artefact_text = apath.read_text()
        except FileNotFoundError as e:
            raise ValueError(
                f"pack {manifest['pack_id']!r}: role_words "
                f"artefact not found: {apath}") from e
        try:
            data = json.loads(artefact_text)
        except Exception as e:
            raise ValueError(
                f"pack {manifest['pack_id']!r}: role_words "
                f"artefact {apath} is not valid JSON: {e}") from e
        words = data.get("words") if isinstance(data, dict) \
            else None
        if not isinstance(words, list) or not words or not all(
                isinstance(w, str) and w.strip() for w in words):
            raise ValueError(
                f"pack {manifest['pack_id']!r}: role_words "
                f"artefact {apath} must carry a non-empty "
                f"'words' list of non-empty strings")
        return frozenset(" ".join(w.split()).lower()
                         for w in words)
    return None


def effective_role_words(root, cfg) -> frozenset | None:
    """The role-word vocabulary a run executes with, or None.

    Resolution order: (1) the run's setup_config already
    carries the resolved vocabulary — the frozen
    ``setup_config.resolved.json`` batch creation writes;
    (2) the binding pack's ``role_words`` artefact, found by
    the config's declared family. None when the config
    declares no role-word rules (the guard is off). A config
    that declares the rules with no resolvable vocabulary
    raises — fail-closed: the guard never silently runs
    empty.
    """
    if not cfg or not cfg.get("role_word_rules_from_profile"):
        return None
    declared = cfg.get("role_words")
    if declared:
        return frozenset(declared)
    family = cfg.get("family")
    pdir = pack_dir_for_family(root, family) if family else None
    vocab = pack_role_words(pdir) if pdir is not None else None
    if vocab is None:
        raise ValueError(
            "setup_config declares role_word_rules_from_profile "
            f"but no role_words vocabulary resolves (family "
            f"{family!r}); the declaring pack must ship a "
            "role_words artefact")
    return vocab


def pack_relation_declarations(pack_dir) -> dict | None:
    """The pack's relation declarations, or None.

    The declarations are pack DATA: a pack ships them as a
    ``relation_declarations`` artefact in its manifest,
    sha256-pinned like the payload. Returns None when the
    manifest lists no such artefact. Fail-closed: a listed
    artefact that is missing, pin-drifted, or structurally
    invalid raises ValueError naming the defect — a declared
    mapping never runs on a guessed table.
    """
    import hashlib

    from .relation_map import load_relation_declarations
    manifest = load_pack_manifest(pack_dir)
    root = _pack_root(pack_dir)
    for art in manifest.get("artefacts") or []:
        if not isinstance(art, dict) \
                or art.get("kind") != "relation_declarations":
            continue
        apath = root / art["path"]
        if not apath.exists():
            raise ValueError(
                f"pack {manifest['pack_id']!r}: "
                f"relation_declarations artefact not found: "
                f"{apath}")
        digest = hashlib.sha256(apath.read_bytes()).hexdigest()
        if art.get("sha256") and digest != art["sha256"]:
            raise ValueError(
                f"pack {manifest['pack_id']!r}: "
                f"relation_declarations artefact pin mismatch — "
                f"manifest pins sha256:{art['sha256'][:16]}… but "
                f"{apath} hashes to sha256:{digest[:16]}…")
        return load_relation_declarations(apath)
    return None


def pack_language_surface(pack_dir) -> Surface | None:
    """The pack's language surface, or None.

    The surface is pack DATA: a language pack ships it as a
    ``language_surface`` artefact in its manifest,
    sha256-pinned like every other artefact. Returns None
    when the manifest lists no such artefact — a directory
    whose manifest declares no language surface is not a
    language pack, whatever its name. Fail-closed: a listed
    artefact that is missing, pin-drifted, or fails surface
    validation raises ValueError naming the defect.
    """
    import hashlib
    import json

    manifest = load_pack_manifest(pack_dir)
    root = _pack_root(pack_dir)
    for art in manifest.get("artefacts") or []:
        if not isinstance(art, dict) \
                or art.get("kind") != "language_surface":
            continue
        apath = root / art["path"]
        if not apath.exists():
            raise ValueError(
                f"pack {manifest['pack_id']!r}: "
                f"language_surface artefact not found: {apath}")
        raw = apath.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if art.get("sha256") and digest != art["sha256"]:
            raise ValueError(
                f"pack {manifest['pack_id']!r}: "
                f"language_surface artefact pin mismatch — "
                f"manifest pins sha256:{art['sha256'][:16]}… "
                f"but {apath} hashes to sha256:{digest[:16]}…")
        data = json.loads(raw.decode("utf-8"))
        return surface_from_artefact(
            data, pack_id=manifest["pack_id"],
            pack_version=manifest["pack_version"],
            artefact_sha256=digest)
    return None

def _iter_pack_dirs(packs_dir) -> list:
    """Every pack directory in a packs tree, sorted.

    Packs live either directly under the tree
    (``packs/<pack>``) or one category level down
    (``packs/lang/<pack>``, ``packs/industry/<pack>``);
    a pack directory is a directory carrying a
    ``pack.json``. Category directories carry no manifest
    and are never yielded. The two levels are the layout
    rule, not a search: nothing deeper is a pack.
    """
    found = []
    if not packs_dir.is_dir():
        return found
    for child in sorted(packs_dir.iterdir()):
        if not child.is_dir():
            continue
        if (child / "pack.json").exists():
            found.append(child)
            continue
        for grandchild in sorted(child.iterdir()):
            if grandchild.is_dir() \
                    and (grandchild / "pack.json").exists():
                found.append(grandchild)
    return sorted(found)


def _language_pack_entries(root) -> dict[str, dict]:
    """Every installed language pack, keyed by language:
    {lang: {pack_dir, manifest, data, sha256}}.

    Discovery walks every tree packs_dir_candidates consults,
    in precedence order. The duplicate rule is a property of
    the installed set, enforced here: two packs for one
    language inside one tree refuse; the same language in two
    trees resolves silently only when the surface pins are
    identical (the same pack seen through two layouts), and
    refuses — naming both trees and both pack versions —
    when they differ.
    """
    import hashlib
    import json

    entries: dict[str, dict] = {}
    origin: dict[str, Path] = {}
    for tree in packs_dir_candidates(root):
        if not tree.is_dir():
            continue
        seen_in_tree: dict[str, str] = {}
        for pack_dir in _iter_pack_dirs(tree):
            manifest = load_pack_manifest(pack_dir)
            arts = [a for a in manifest.get("artefacts") or []
                    if isinstance(a, dict)
                    and a.get("kind") == "language_surface"]
            if not arts:
                continue
            art = arts[0]
            apath = _pack_root(pack_dir) / art["path"]
            if not apath.exists():
                raise ValueError(
                    f"pack {manifest['pack_id']!r}: "
                    f"language_surface artefact not found: "
                    f"{apath}")
            raw = apath.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if art.get("sha256") and digest != art["sha256"]:
                raise ValueError(
                    f"pack {manifest['pack_id']!r}: "
                    f"language_surface artefact pin mismatch "
                    f"— manifest pins "
                    f"sha256:{art['sha256'][:16]}… but {apath} "
                    f"hashes to sha256:{digest[:16]}…")
            data = json.loads(raw.decode("utf-8"))
            lang = data.get("lang") if isinstance(data, dict) \
                else None
            if not isinstance(lang, str) or not lang:
                raise ValueError(
                    f"pack {manifest['pack_id']!r}: "
                    f"language_surface artefact declares no "
                    f"language")
            if lang in seen_in_tree:
                raise ValueError(
                    f"two language packs for {lang!r} in one "
                    f"tree ({tree}): "
                    f"{seen_in_tree[lang]!r} and "
                    f"{manifest['pack_id']!r}; the installed "
                    f"set must resolve each language to "
                    f"exactly one pack per tree")
            seen_in_tree[lang] = manifest["pack_id"]
            if lang in entries:
                prev = entries[lang]
                if prev["sha256"] != digest:
                    raise ValueError(
                        f"language {lang!r} resolves to "
                        f"different surfaces in two trees: "
                        f"{prev['manifest']['pack_id']!r} "
                        f"{prev['manifest']['pack_version']} "
                        f"({origin[lang]}) and "
                        f"{manifest['pack_id']!r} "
                        f"{manifest['pack_version']} ({tree}); "
                        f"refusing to choose between them")
                continue
            entries[lang] = {
                "pack_dir": pack_dir, "manifest": manifest,
                "data": data, "sha256": digest}
            origin[lang] = tree
    return entries


def language_pack_dirs(root) -> list[Path]:
    """The installed language packs' directories, in
    resolution (precedence) order — the packs whose manifests
    declare a language_surface artefact."""
    return [e["pack_dir"]
            for e in _language_pack_entries(root).values()]


def language_surface_data(root) -> dict[str, dict]:
    """The installed language packs' surface artefacts as
    parsed data, keyed by language — the form batch creation
    freezes into the batch's resolved config."""
    return {lang: e["data"]
            for lang, e in _language_pack_entries(root).items()}


def resolved_language_surfaces(root) -> dict[str, Surface]:
    """The run's language surfaces, resolved from the
    installed language packs: {lang: Surface}.

    Set-level enforcement lives here, where the set is
    visible: the duplicate rule (in _language_pack_entries)
    and the shared-script profile rule — two surfaces whose
    declared script ranges overlap compete within one
    script, so each must declare a non-empty detection
    profile; a profile-less surface in a shared script would
    be silently unscoreable at detection time.
    """
    entries = _language_pack_entries(root)
    surfaces: dict[str, Surface] = {}
    for lang, e in entries.items():
        surfaces[lang] = surface_from_artefact(
            e["data"], pack_id=e["manifest"]["pack_id"],
            pack_version=e["manifest"]["pack_version"],
            artefact_sha256=e["sha256"])
    langs = sorted(surfaces)
    for i, a_lang in enumerate(langs):
        for b_lang in langs[i + 1:]:
            a, b = surfaces[a_lang], surfaces[b_lang]
            overlap = any(
                int(a_lo, 16) <= int(b_hi, 16)
                and int(b_lo, 16) <= int(a_hi, 16)
                for a_lo, a_hi, _ in a.detection.scripts
                for b_lo, b_hi, _ in b.detection.scripts)
            if not overlap:
                continue
            for s in (a, b):
                if not s.detection.profiles:
                    raise ValueError(
                        f"language pack {s.pack_id!r} "
                        f"({s.lang}) shares a script with "
                        f"another installed language pack but "
                        f"declares an empty detection profile; "
                        f"a surface competing within a shared "
                        f"script must declare a non-empty "
                        f"profile")
    return surfaces


def pack_language_surface_format2(pack_dir):
    """The pack's format-2 language surface, or None.

    The format-2 surface is pack DATA beside the format-1
    surface: a language pack ships it as a
    ``language_surface_format2`` artefact in its manifest,
    sha256-pinned like every other artefact. Returns None
    when the manifest lists no such artefact — the pack has
    not migrated. Fail-closed: a listed artefact that is
    missing, pin-drifted, or fails format-2 validation
    raises ValueError naming the defect.
    """
    import hashlib
    import json

    from .format2_surface import format2_surface_from_artefact
    manifest = load_pack_manifest(pack_dir)
    root = _pack_root(pack_dir)
    for art in manifest.get("artefacts") or []:
        if not isinstance(art, dict) \
                or art.get("kind") != "language_surface_format2":
            continue
        apath = root / art["path"]
        if not apath.exists():
            raise ValueError(
                f"pack {manifest['pack_id']!r}: "
                f"language_surface_format2 artefact not found: "
                f"{apath}")
        raw = apath.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if art.get("sha256") and digest != art["sha256"]:
            raise ValueError(
                f"pack {manifest['pack_id']!r}: "
                f"language_surface_format2 artefact pin "
                f"mismatch — manifest pins "
                f"sha256:{art['sha256'][:16]}… but {apath} "
                f"hashes to sha256:{digest[:16]}…")
        data = json.loads(raw.decode("utf-8"))
        return format2_surface_from_artefact(
            data, pack_id=manifest["pack_id"],
            pack_version=manifest["pack_version"],
            artefact_sha256=digest)
    return None


def _language_pack_entries_format2(root) -> dict[str, dict]:
    """Every installed language pack's format-2 entry, keyed
    by language: {lang: {pack_dir, manifest, data, sha256}}.

    The format-2 counterpart of _language_pack_entries, with
    the same installed-set rules: two packs for one language
    inside one tree refuse; the same language in two trees
    resolves only when the format-2 pins are identical. A
    pack with no format-2 artefact is simply absent — it has
    not migrated, which is a fact about the pack, not a
    defect.
    """
    import hashlib
    import json

    entries: dict[str, dict] = {}
    origin: dict[str, Path] = {}
    for tree in packs_dir_candidates(root):
        if not tree.is_dir():
            continue
        seen_in_tree: dict[str, str] = {}
        for pack_dir in _iter_pack_dirs(tree):
            manifest = load_pack_manifest(pack_dir)
            arts = [a for a in manifest.get("artefacts") or []
                    if isinstance(a, dict)
                    and a.get("kind")
                    == "language_surface_format2"]
            if not arts:
                continue
            art = arts[0]
            apath = _pack_root(pack_dir) / art["path"]
            if not apath.exists():
                raise ValueError(
                    f"pack {manifest['pack_id']!r}: "
                    f"language_surface_format2 artefact not "
                    f"found: {apath}")
            raw = apath.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if art.get("sha256") and digest != art["sha256"]:
                raise ValueError(
                    f"pack {manifest['pack_id']!r}: "
                    f"language_surface_format2 artefact pin "
                    f"mismatch — manifest pins "
                    f"sha256:{art['sha256'][:16]}… but {apath} "
                    f"hashes to sha256:{digest[:16]}…")
            data = json.loads(raw.decode("utf-8"))
            lang = data.get("lang") if isinstance(data, dict) \
                else None
            if not isinstance(lang, str) or not lang:
                raise ValueError(
                    f"pack {manifest['pack_id']!r}: "
                    f"language_surface_format2 artefact "
                    f"declares no language")
            if lang in seen_in_tree:
                raise ValueError(
                    f"two language packs for {lang!r} in one "
                    f"tree ({tree}): "
                    f"{seen_in_tree[lang]!r} and "
                    f"{manifest['pack_id']!r}; the installed "
                    f"set must resolve each language to "
                    f"exactly one pack per tree")
            seen_in_tree[lang] = manifest["pack_id"]
            if lang in entries:
                prev = entries[lang]
                if prev["sha256"] != digest:
                    raise ValueError(
                        f"language {lang!r} resolves to "
                        f"different format-2 surfaces in two "
                        f"trees: "
                        f"{prev['manifest']['pack_id']!r} "
                        f"{prev['manifest']['pack_version']} "
                        f"({origin[lang]}) and "
                        f"{manifest['pack_id']!r} "
                        f"{manifest['pack_version']} ({tree}); "
                        f"refusing to choose between them")
                continue
            entries[lang] = {
                "pack_dir": pack_dir, "manifest": manifest,
                "data": data, "sha256": digest}
            origin[lang] = tree
    return entries


def language_surface_format2_data(root) -> dict[str, dict]:
    """The installed language packs' format-2 surface
    artefacts as parsed data, keyed by language — the form
    batch creation freezes into the batch's resolved config
    beside the format-1 map."""
    return {lang: e["data"]
            for lang, e in
            _language_pack_entries_format2(root).items()}


def resolved_language_surfaces_format2(root) -> dict:
    """The installed packs' format-2 surfaces, resolved as
    one set: {lang: Format2Surface}.

    This is the candidate set the format-2 router consumes:
    every installed pack that has migrated, presented whole
    — a routing decision is only ever made against the full
    installed set, so the router's abstention is never
    voided by a hand-assembled subset. The duplicate rule
    of _language_pack_entries applies unchanged: two packs
    for one language inside one tree refuse; the same
    language in two trees resolves only when the format-2
    pins are identical.
    """
    from .format2_surface import format2_surface_from_artefact
    return {
        lang: format2_surface_from_artefact(
            e["data"], pack_id=e["manifest"]["pack_id"],
            pack_version=e["manifest"]["pack_version"],
            artefact_sha256=e["sha256"])
        for lang, e in
        _language_pack_entries_format2(root).items()}


def installed_packs_dir() -> Path:
    """The pack tree of an installed (wheel) layout.

    The packaging ships the packs as data files under
    ``share/ontosmith/packs`` (pyproject data-files); pip
    places them at the interpreter's sysconfig ``data``
    path. A source checkout never needs this — its own
    ``packs/`` resolves first (packs_dir_candidates) —
    but a wheel install has no ``packs/`` beside the code
    at all, so this is the only tree it can resolve from."""
    import sysconfig
    from pathlib import Path
    return Path(sysconfig.get_path("data")) / "share" / \
        "ontosmith" / "packs"


def resolve_pack_artefact(root, rel_path):
    """Resolve a pack-declared artefact path to a file, or None.

    Pack profiles name artefacts by workspace-relative paths
    (``packs/<pack>/<file>``). A batch run may execute from a
    state root that carries no ``packs/`` tree of its own — a
    fresh root, or a wheel install whose packs live in the
    data-files tree — so a root-only resolution fails closed
    on runs the pack lookup itself accepted. Resolution order:
    the state root (the checkout layout, which always wins),
    then every packs tree a lookup may consult
    (packs_dir_candidates: root/packs, the installed tree),
    then the tree beside this package in a source checkout,
    with the leading ``packs/`` segment mapped onto each tree.
    None when no candidate holds the file — callers fail
    closed on None exactly as on a missing root-relative file.
    """
    from pathlib import Path
    rel = Path(rel_path)
    if rel.is_absolute():
        return rel if rel.exists() else None
    direct = Path(root) / rel
    if direct.exists():
        return direct
    parts = rel.parts
    if parts and parts[0] == "packs":
        rest = Path(*parts[1:])
        trees = list(packs_dir_candidates(root))
        pkg_tree = Path(__file__).resolve().parents[1] / "packs"
        if pkg_tree.is_dir() and all(
                pkg_tree.resolve() != t.resolve() for t in trees):
            trees.append(pkg_tree)
        for tree in trees:
            cand = tree / rest
            if cand.exists():
                return cand
    return None


def packs_dir_candidates(root) -> list:
    """Every ``packs/`` directory a lookup may consult, in
    resolution order: ``root/packs`` first (a source tree
    or explicit root always wins), then the installed
    data-files tree, then the tree beside this package in
    a source checkout — each only when it is a different
    directory from the ones before it.

    The package-tree fallback keeps a run whose root is a
    fresh state directory (ONTOSMITH_ROOT pointing at a
    workspace, the layout the guides and the quickstart
    use) resolving the checkout's shipped packs, while the
    root's own ``packs/`` — when it carries one — shadows
    them: a pack placed beside the user's data is the pack
    the user means. (Before this fallback existed in the
    candidate list, batch creation anchored the lookup at
    the code tree and a state root's ``packs/`` was silently
    ignored; artefact resolution already fell back this
    way, so the two lookups disagreed.)

    Missing directories are simply absent from the list —
    a lookup that finds no candidate behaves exactly as
    before (fail-closed refusals, None returns)."""
    from pathlib import Path
    candidates = []
    local = Path(root) / "packs"
    if local.is_dir():
        candidates.append(local)
    installed = installed_packs_dir()
    if installed.is_dir() and all(
            installed.resolve() != c.resolve()
            for c in candidates):
        candidates.append(installed)
    pkg_tree = Path(__file__).resolve().parents[1] / "packs"
    if pkg_tree.is_dir() and all(
            pkg_tree.resolve() != c.resolve()
            for c in candidates):
        candidates.append(pkg_tree)
    return candidates


def _core_pack_dir(root, pack_dir=None) -> Path:
    """Locate the core (baseline) pack directory.

    The baseline that governs a resolution is the core
    pack of the same tree the specified pack came from,
    when that tree carries one (an installed run resolves
    entirely inside its installed tree); otherwise the
    first candidate tree carrying a core pack, in
    packs_dir_candidates order. When no tree carries one,
    the ``root/packs/core`` path is
    returned so the loader's refusal names the expected
    location."""
    from pathlib import Path
    if pack_dir is not None:
        sibling = Path(pack_dir).parent / "core"
        if (sibling / "pack.json").exists():
            return sibling
    for packs_dir in packs_dir_candidates(root):
        core = packs_dir / "core"
        if (core / "pack.json").exists():
            return core
    return Path(root) / "packs" / "core"


def resolve_setup_config(root, pack_dir=None) -> dict:
    """Resolve a run's effective setup_config: core baseline
    overlaid by a specified pack (docs/PACK_DESIGN.md §1.3).

    The core/default pack (``packs/core/`` — under
    ``root``, or in the installed data-files tree for a
    wheel install; _core_pack_dir) is the baseline
    layer. With no ``pack_dir``, the baseline
    payload is the resolution — the domain-neutral defaults a
    new user starts with. With a specified pack, that pack's
    payload overlays the baseline per key: every key it
    declares governs, and every key it does not declare keeps
    the core default, so partial packs stay legal.

    Fail-closed (§1.4): both layers load through
    pack_setup_config (pin verification + setup_config
    validation), and the merged dict must pass
    setup_config_errors — any failure raises ValueError and
    the resolution is refused as a whole; a specified pack
    that cannot load never degrades to the baseline under its
    own name.

    Role words: when the merged config declares
    ``role_word_rules_from_profile``, the declaring pack's
    ``role_words`` artefact is resolved and frozen into the
    merged dict under ``role_words`` — the vocabulary is pack
    data, never a core literal.
    """
    from pathlib import Path
    core_dir = _core_pack_dir(root, pack_dir)
    resolved = pack_setup_config(core_dir)
    specified = pack_dir is not None and \
        Path(pack_dir).resolve() != core_dir.resolve()
    if specified:
        overlay = pack_setup_config(pack_dir)
        resolved = {**resolved, **overlay}
    # A payload declaring the role-word guard carries
    # its vocabulary as pack data; resolve it into the merged
    # config so the frozen resolved config is self-contained.
    # A declaration without the artefact refuses the whole
    # resolution (§1.4) — the guard never runs empty.
    if resolved.get("role_word_rules_from_profile"):
        declaring_dir = Path(pack_dir) if specified \
            else core_dir
        vocab = pack_role_words(declaring_dir)
        if vocab is None:
            raise ValueError(
                "resolved setup_config declares "
                "role_word_rules_from_profile but pack "
                f"{declaring_dir.name!r} ships no role_words "
                "artefact; the guard vocabulary is pack data "
                "and a declared guard never runs empty")
        resolved["role_words"] = sorted(vocab)
    if specified:
        errs = setup_config_errors(resolved, merged=True)
        if errs:
            raise ValueError(
                "resolved setup_config (core baseline + "
                f"{Path(pack_dir).name}) fails validation: "
                + "; ".join(errs))
    return resolved


def pack_dir_for_family(root, family: str) -> Path | None:
    """The staged pack directory whose manifest binds ``family``.

    The match is on the manifest's ``profile_family`` field —
    never on directory names, which carry the pack's public
    (domain) name. Every candidate tree is searched
    (packs_dir_candidates: the root's own tree first, then
    the installed data-files tree). Returns None when no
    staged pack binds the family. A manifest that cannot be
    parsed raises (fail closed): a broken pack must not
    silently unbind a run.
    """
    for packs_dir in packs_dir_candidates(root):
        for pdir in _iter_pack_dirs(packs_dir):
            manifest = load_pack_manifest(pdir)
            if manifest.get("profile_family") == family:
                return pdir
    return None


def find_pack_dir(root, pack_ref) -> Path:
    """Resolve a user pack reference to a pack directory.

    ``pack_ref`` may be a path to a pack directory, a path to a
    pack.json, or a pack_id / profile_family to look up in the
    candidate trees (packs_dir_candidates: ``root/packs``
    first, then the installed data-files tree). Raises
    ValueError naming the reference when nothing matches
    (fail closed — a named pack that cannot be found never
    degrades to another pack or to no pack).
    """
    from pathlib import Path
    ref = Path(pack_ref)
    if ref.is_dir() and (ref / "pack.json").exists():
        return ref
    if ref.is_file() and ref.name == "pack.json":
        return ref.parent
    for packs_dir in packs_dir_candidates(root):
        by_id = packs_dir / str(pack_ref)
        if (by_id / "pack.json").exists():
            return by_id
        for pdir in _iter_pack_dirs(packs_dir):
            manifest = load_pack_manifest(pdir)
            if manifest.get("pack_id") == str(pack_ref) or \
                    manifest.get("profile_family") == str(pack_ref):
                return pdir
    raise ValueError(f"pack reference {pack_ref!r} does not "
                     f"resolve to a pack directory")


def pack_provenance(pack_dir) -> dict:
    """The provenance triple a run under this pack records
    (docs/PACK_DESIGN.md §1.5): pack identity + version + the
    payload pin, alongside the profile_family / profile_version
    the payload itself declares."""
    manifest = load_pack_manifest(pack_dir)
    return {
        "pack_id": manifest["pack_id"],
        "pack_version": manifest["pack_version"],
        "pack_payload_sha256": manifest["payload"]["sha256"],
        "profile_family": manifest["profile_family"],
        "profile_version": manifest["payload"].get("profile_version"),
    }


def pack_for_setup_config(root, family: str,
                          setup_config_bytes: bytes) -> dict | None:
    """The pack provenance triple binding a run, or None.

    Provenance (docs/PACK_DESIGN.md §1.5): a run executes
    under a pack iff some pack manifest names the run's family
    AND pins exactly the setup_config bytes the run executes
    with — byte equality with the pinned payload, the same
    identity the loader itself enforces. (The payload IS the
    file the profile_hash lineage pins; the two hash lineages —
    the stage-0 profile document's and the setup_config's own —
    do not coincide for every family, so bytes are the binding
    key, never a hash-field comparison.) The binding is exact
    or absent, never approximate. Fail-closed in the loader's
    sense: a pack manifest that cannot be read, or a
    same-family pack whose payload fails its pin / validation,
    raises rather than silently unbinding the run from its
    record."""
    import hashlib
    import json
    candidates = packs_dir_candidates(root)
    if not candidates:
        return None
    digest = hashlib.sha256(setup_config_bytes).hexdigest()
    for packs_dir in candidates:
        for pdir in _iter_pack_dirs(packs_dir):
            mpath = pdir / "pack.json"
            try:
                raw = json.loads(mpath.read_text())
            except Exception as e:
                raise ValueError(f"pack manifest {mpath} is not "
                                 f"valid JSON: {e}") from e
            if not isinstance(raw, dict) \
                    or raw.get("profile_family") != family:
                continue
            manifest = load_pack_manifest(pdir)
            if manifest["payload"]["sha256"] != digest:
                continue
            pack_setup_config(pdir)  # pin + validation, fail-closed
            return pack_provenance(pdir)
    return None


def generated_profile_setup_config(state_root, family: str):
    """The family's generated profile setup_config, or None.

    The generated profile is the one `ontosmith profile`
    wrote for the user's own corpus, at
    ``<state_root>/profiles/<family>/setup_config.json`` —
    distinct from any pack's staged profile. Returns the
    parsed dict, or None when the family has no generated
    profile in this state root. A file that exists but
    cannot be read as a JSON object raises ValueError
    (fail closed: a declaration that cannot be read never
    silently degrades to absent)."""
    import json
    path = Path(state_root) / "profiles" / family \
        / "setup_config.json"
    if not path.exists():
        return None
    try:
        cfg = json.loads(path.read_text())
    except Exception as e:
        raise ValueError(
            f"generated profile setup_config {path} is not "
            f"valid JSON: {e}") from e
    if not isinstance(cfg, dict):
        raise ValueError(
            f"generated profile setup_config {path} is not "
            f"a JSON object")
    return cfg


def profile_setup_config_path(root, family: str):
    """Locate a family's in-force setup_config in the pack layout.

    Public layout: each pack directory carries its profile at
    ``packs/<pack>/profile/`` (profile.json + setup_config.json).
    The family is matched on the profile document's ``family``
    field — never on directory names, which carry the pack's
    public (domain) name, not the profile lineage.

    Returns the setup_config Path, or None when no staged pack
    carries the family or the file is absent. Every candidate
    tree is searched (packs_dir_candidates)."""
    import json
    for packs_dir in packs_dir_candidates(root):
        for pdir in _iter_pack_dirs(packs_dir):
            prof_path = pdir / "profile" / "profile.json"
            if not prof_path.exists():
                continue
            try:
                fam = json.loads(prof_path.read_text()).get("family")
            except Exception:
                continue
            if fam != family:
                continue
            sc_path = pdir / "profile" / "setup_config.json"
            if sc_path.exists():
                return sc_path
    return None


def derive_guidance(cfg: dict | None) -> str:
    """The guidance channel: profile -> proposer guidance.

    An explicit ``proposer_guidance`` string is used verbatim.
    Otherwise a ``schema_front`` inventory is rendered; failing
    that, declared entity_types / relation_types vocabularies are
    rendered as closed inventories. None of them present -> ""
    (no guidance; the proposer prompt construction is then
    byte-identical to the pre-channel behavior).
    """
    cfg = cfg or {}
    g = cfg.get("proposer_guidance")
    if isinstance(g, str) and g.strip():
        return g
    sf = cfg.get("schema_front")
    if isinstance(sf, dict) and (sf.get("entity_inventory")
                                 or sf.get("relation_inventory")):
        return _render_schema_front(sf)
    if entity_type_names(cfg) or cfg.get("relation_types"):
        return _render_vocabularies(cfg)
    return ""


# ------------------------------------------------------------------
# Domain framing accessors.
#
# The proposer and pair-judge base templates in pipeline/proposer.py
# and pipeline/pair_proposer.py are domain-neutral core text. A
# family's domain framing (the contract opening line for CUAD,
# the slot rules block, the pair inventory's generic-member name
# for BioRED) is profile DATA, declared in the family's
# setup_config under the keys registered in CONSUMED_KEYS above
# and threaded by stage_candidates. Each accessor returns None
# when the profile declares nothing — the builders then use
# their neutral core defaults, and no domain text appears.
# ------------------------------------------------------------------

def _framing_value(cfg: dict | None, key: str) -> str | None:
    v = (cfg or {}).get(key)
    return v if isinstance(v, str) and v.strip() else None


def proposer_framing(cfg: dict | None) -> str | None:
    """The family's declared opening line for the free-proposer
    triple prompt; None = neutral core default."""
    return _framing_value(cfg, "proposer_framing")


def proposer_max_per_chunk(cfg: dict | None) -> int | None:
    """The family's declared per-chunk proposal ceiling for
    the free proposer; None = the core default
    (proposer.MAX_PER_CHUNK, the CUAD standalone recipe's
    value). A declared value must be a positive integer —
    anything else fails closed, like the other recipe
    declarations."""
    v = (cfg or {}).get("proposer_max_per_chunk")
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(
            f"proposer_max_per_chunk must be a positive "
            f"integer, got {v!r} (fail closed)")
    return v


def proposer_draw_framings(cfg: dict | None) -> list:
    """The family's declared ADDITIONAL free-proposer draws:
    one framing string per extra pass over every chunk,
    unioned with the base draw (proposer_framing) before the
    guards. Draw measurement is the design's
    evidence: extra passes recover facts a single pass
    misses, but only a differently-framed pass reaches the
    systematic blind spots — so a draw IS a framing, not a
    repeat count. Absent = []. A declared value must be a
    list of 1-4 non-empty strings — anything else fails
    closed, like the other recipe declarations."""
    v = (cfg or {}).get("proposer_draw_framings")
    if v is None:
        return []
    if not isinstance(v, list) or not 1 <= len(v) <= 4 or \
            any(not isinstance(x, str) or not x.strip()
                for x in v):
        raise ValueError(
            f"proposer_draw_framings must be a list of 1-4 "
            f"non-empty framing strings, got {v!r} "
            f"(fail closed)")
    return list(v)


def proposer_complement_draw(cfg: dict | None) -> bool:
    """The family's complement-pass declaration: one final
    free-proposer pass that receives the earlier draws'
    items per chunk and extracts only what they do not
    cover. The pass is domain-neutral by construction —
    its narrowing block is generated from the document's
    own extraction state, never from a content category.
    Absent = False — the bare-config reading; the core
    pack baseline declares the switch on, so every
    pack-resolved config carries the declaration and a
    pack's explicit false is the opt-out. A declared
    value must be a boolean — anything else fails
    closed."""
    v = (cfg or {}).get("proposer_complement_draw")
    if v is None:
        return False
    if not isinstance(v, bool):
        raise ValueError(
            f"proposer_complement_draw must be a boolean, "
            f"got {v!r} (fail closed)")
    return v


def mention_layer_enabled(cfg: dict | None) -> bool:
    """The family's mention-layer declaration.

    Absent = off: the free proposer runs the legacy prompt
    and the CANDIDATES->GATES path is byte-identical to the
    layer-off behavior. A declared value must be a boolean —
    anything else fails closed, like the other recipe
    declarations."""
    v = (cfg or {}).get("mention_layer")
    if v is None:
        return False
    if not isinstance(v, bool):
        raise ValueError(
            f"mention_layer must be a boolean, got {v!r} "
            "(fail closed)")
    return v


def entity_sweep_enabled(cfg: dict | None) -> bool:
    """The family's entity-sweep declaration.

    Absent = off: the free proposer runs only its chunk
    pass and CANDIDATES is byte-identical to the sweep-off
    behavior. A declared value must be a boolean — anything
    else fails closed, like the other recipe declarations."""
    v = (cfg or {}).get("entity_sweep")
    if v is None:
        return False
    if not isinstance(v, bool):
        raise ValueError(
            f"entity_sweep must be a boolean, got {v!r} "
            "(fail closed)")
    return v


def pair_probe_gate_enabled(cfg: dict | None) -> bool:
    """The family's probe-gate declaration: the additive
    pair channel inside the free-proposer branch (the pair
    census runs over the free channel's own endpoints and is
    opened per document by a probe sample —
    pipeline/probe_gate.py).

    Absent = off: CANDIDATES is byte-identical to the
    pre-gate behavior. A declared value must be a boolean —
    anything else fails closed, like the other recipe
    declarations."""
    v = (cfg or {}).get("pair_probe_gate")
    if v is None:
        return False
    if not isinstance(v, bool):
        raise ValueError(
            f"pair_probe_gate must be a boolean, got {v!r} "
            f"(fail closed)")
    return v


def adjudication_layer_enabled(cfg: dict | None) -> bool:
    """The profile's Pass D adjudication declaration (0.2.1
    two-pass build): between CANDIDATES and GATES, every
    candidate is adjudicated keep / retype / veto under the
    proposal-discipline clauses and every decision is
    recorded (pipeline/adjudication.py).

    Absent = off: CANDIDATES flows into GATES exactly as
    before, byte-identical. A declared value must be a
    boolean — anything else fails closed."""
    v = (cfg or {}).get("adjudication_layer")
    if v is None:
        return False
    if not isinstance(v, bool):
        raise ValueError(
            f"adjudication_layer must be a boolean, got {v!r} "
            f"(fail closed)")
    return v


def full_verification_gate_enabled(cfg: dict | None) -> bool:
    """The profile's full-population verification-gate
    declaration (0.2.1): between ROUTE and WRITE, every
    store-bound triple is independently audited against
    quote completeness — one retype + re-audit on failure,
    exclusion on second failure (stage_ship_gate).

    Absent = off: ROUTE flows into WRITE exactly as before,
    byte-identical. A declared value must be a boolean —
    anything else fails closed."""
    v = (cfg or {}).get("full_verification_gate")
    if v is None:
        return False
    if not isinstance(v, bool):
        raise ValueError(
            f"full_verification_gate must be a boolean, got "
            f"{v!r} (fail closed)")
    return v


def canonical_vocabularies(cfg: dict | None) -> dict:
    """The profile's recording-time canonical vocabularies
    (0.2.1): {category: {surface: canonical key}}. Absent =
    {} (no canonicalisation anywhere). The shape is
    validated by setup_config_errors at creation; a malformed
    declaration reaching this accessor fails closed."""
    v = (cfg or {}).get("canonical_vocabularies")
    if v is None:
        return {}
    if not isinstance(v, dict) or not all(
            isinstance(m, dict) for m in v.values()):
        raise ValueError(
            f"canonical_vocabularies must be an object of "
            f"objects, got {v!r} (fail closed)")
    return v


def canonical_key_for(cfg: dict | None, category: str,
                      value: str) -> str | None:
    """The canonical key a declared vocabulary assigns to a
    verbatim slot value, or None when the category declares
    no vocabulary or the value is unmapped. Lookup is
    whitespace/case-insensitive on the surface, matching how
    the values arrive from the text; the canonical key is
    returned exactly as declared."""
    mapping = canonical_vocabularies(cfg).get(category)
    if not mapping:
        return None
    want = " ".join(str(value).split()).strip().lower()
    for surface, canonical in mapping.items():
        if " ".join(str(surface).split()).strip().lower() == want:
            return canonical
    return None


def slot_framing(cfg: dict | None) -> str | None:
    """The family's declared opening line for the clause-slot
    prompt; None = neutral core default."""
    return _framing_value(cfg, "slot_framing")


def slot_rules(cfg: dict | None) -> str | None:
    """The family's declared rules block for the clause-slot
    prompt; None = neutral core default rules."""
    return _framing_value(cfg, "slot_rules")


def pair_judge_generic_relation(cfg: dict | None) -> str | None:
    """The relation inventory's generic-member name for the
    pair judge's evidence instruction — e.g. BioRED's
    "Association", declared in its profile; None = the neutral
    fallback wording in pair_proposer."""
    return _framing_value(cfg, "pair_judge_generic_relation")
