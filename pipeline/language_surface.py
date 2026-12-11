"""Language surfaces: the attestation gate's per-language data.

The deterministic attestation layer (pipeline/adjudication.py)
judges relation surfaces against quotes. The rules it applies
are core mechanism; the surface data those rules consume —
which relation fragments state no connection, which tokens
carry no relational content, where sentences end — is a fact
of a language, and lives in a language pack as declared data
(packs/lang-<code>/language_surface.json, sha256-pinned by the
pack's manifest like every other pack artefact).

This module is core's side of that seam:

- ``Surface`` — the immutable value a pack's surface artefact
  resolves to. The gate functions take it as an explicit,
  defaulted parameter; the default is the English surface, so
  callers that pass nothing get today's behaviour.
- ``validate_surface`` / ``surface_from_artefact`` — the
  fail-closed structural validation of an artefact and its
  resolution to a ``Surface``. Unknown fields are refused,
  required fields must be present and well-typed, every
  declared string non-empty, and every string the gate matches
  against normalized text must already be in the folded form
  (NFC-composed, lower-folded) — an NFD or uppercase surface
  would load and silently never match, so it refuses instead.
- The token strategies. A pack names a strategy; it never
  ships a pattern. Strategies are core-owned mechanism with
  their own tests: ``ascii_apostrophe_runs`` (the gate's
  original rule) is implemented here; ``unicode_word_runs``
  (UAX #29 word boundaries) is a registered name whose
  implementation lands with the seam wiring; ``substring`` is
  registered for spaceless scripts but not shippable — an
  artefact naming it refuses the load.

The English surface is resolved at import from the
package-internal copy of the lang-en artefact
(``pipeline/lang_en_surface.json``, package data). The pack
artefact (``packs/lang-en/language_surface.json``) is the
canonical copy; a test pins the two byte-identical, so the
fallback can never drift from the pack.
"""
from __future__ import annotations

import hashlib
import json
import re
import string
import unicodedata
from dataclasses import dataclass
from importlib import resources

# ------------------------------------------------------------------
# Value types (the artefact's resolved form)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class Particles:
    topic: tuple[str, ...]
    nominative: tuple[str, ...]
    accusative: tuple[str, ...]
    locative_suffixes: tuple[str, ...]


@dataclass(frozen=True)
class DetectionData:
    # (range start, range end, weight) — code points as hex
    # strings, exactly as declared.
    scripts: tuple[tuple[str, str, float], ...]
    hint_words: tuple[str, ...]
    profiles: tuple[str, ...]  # ranked character trigrams


@dataclass(frozen=True)
class JamoForms:
    source: str                    # compatibility or halfwidth jamo
    choseong: str | None           # conjoining initial form
    jungseong: str | None          # conjoining medial form
    jongseong: str | None          # conjoining final form


@dataclass(frozen=True)
class Negator:
    form: str                      # "token" | "frame" | "determiner"
    surface: str | None            # token entries
    polarity: str | None           # token entries: "negative" | "unable"
    direction: str | None          # "pre" | "post"; None = concord member
    template: str | None           # frame entries
    negators: tuple[str, ...]      # frame entries' own negator list
    stem_binding: str | None       # frame entries
    paradigm: tuple[str, ...]      # determiner entries' agreement forms
    concord_group: str | None


@dataclass(frozen=True)
class PairedFrame:
    open: str
    close: str
    polarity: str


@dataclass(frozen=True)
class DenialFrame:
    kind: str                      # "surface" | "template" | "verb"
    surface: str | None            # plain + verb entries
    template: str | None           # template entries
    alternatives: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class Lookalike:
    negator: str
    rescue: str
    reading: str


@dataclass(frozen=True)
class StemAlternation:
    stem_final: str
    stem_form: str
    trigger_endings: tuple[str, ...]
    ending_initial_map: tuple[tuple[str, str], ...]
    verbs: tuple[str, ...]
    exceptions: tuple[str, ...]


@dataclass(frozen=True)
class VowelCoalescence:
    stem_vowel: str
    ending_vowel: str
    merged: str


@dataclass(frozen=True)
class PredicateForm:
    form: str | None               # "copula" for a copula entry
    stem_strategy: str | None      # stem entries
    affirmative_endings: tuple[str, ...]
    negated_frame: str | None
    stem_alternations: tuple[StemAlternation, ...]
    vowel_coalescence: tuple[VowelCoalescence, ...]
    affirmative: str | None        # copula entries
    negative: str | None           # copula entries


@dataclass(frozen=True)
class Surface:
    lang: str                      # "en" | "ko" | "es" | "de"
    pack_id: str                   # e.g. "lang-ko"
    pack_version: str              # the owning pack's version
    artefact_sha256: str           # pin of the surface artefact bytes
    token_strategy: str            # core-owned strategy name
    garbled_relations: frozenset[str]
    stopwords: frozenset[str]
    negators: tuple[Negator, ...]
    paired_frames: tuple[PairedFrame, ...]
    denial_frames: tuple[DenialFrame, ...]
    denial_match_unit: str         # "sentence" | "clause"
    lookalikes: tuple[Lookalike, ...]
    clause_connectors: tuple[str, ...]
    suffix_connectors: tuple[str, ...]
    sentence_boundaries: str       # boundary characters, e.g. ".!?\n"
    predicate_forms: tuple[PredicateForm, ...]
    quantifier_holds: tuple[str, ...]
    npi_surfaces: tuple[str, ...]
    particles: Particles | None
    detection: DetectionData
    compat_jamo_map: tuple[JamoForms, ...]
    closed_expansions: tuple[tuple[str, str], ...]
    protected_forms: frozenset[str]
    accent_exception_pairs: tuple[tuple[str, str], ...]
    subject_inheritance: bool
    subject_required: bool
    scoped_polarity: bool
    word_cut_check: bool


# ------------------------------------------------------------------
# Token strategies (core-owned mechanism; a pack names one)
# ------------------------------------------------------------------

ASCII_APOSTROPHE_RUNS = "ascii_apostrophe_runs"
UNICODE_WORD_RUNS = "unicode_word_runs"
SUBSTRING = "substring"

#: Strategy names an artefact may declare and this loader
#: accepts as a known name. ``substring`` is deliberately not
#: among them: the slot is registered for spaceless scripts,
#: but the strategy is not implemented, so an artefact naming
#: it refuses the load rather than shipping by the back door.
_KNOWN_STRATEGIES = (ASCII_APOSTROPHE_RUNS, UNICODE_WORD_RUNS)

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9']+")

#: Characters that legitimately separate tokens under the
#: ascii strategy: every ASCII punctuation character, plus the
#: typographic hyphens U+2010/U+2011 (a relation spelled with
#: one is provable, not unprovable). The set is closed by
#: definition — the strategy tokenises only [a-z0-9'], so no
#: other ASCII character can be a token character.
_ASCII_SEPARATORS = frozenset(string.punctuation) | {
    "\u2010", "\u2011"}


def tokenize(text: str, surface: Surface) -> list[str]:
    """The tokens of already-normalized text under the
    surface's token strategy."""
    if surface.token_strategy == ASCII_APOSTROPHE_RUNS:
        return _ASCII_TOKEN_RE.findall(text)
    raise ValueError(
        f"token strategy {surface.token_strategy!r} is "
        f"registered but not implemented in this build")


def separators(surface: Surface) -> frozenset[str]:
    """The non-token characters that are legitimate boundaries
    under the surface's token strategy."""
    if surface.token_strategy == ASCII_APOSTROPHE_RUNS:
        return _ASCII_SEPARATORS
    raise ValueError(
        f"token strategy {surface.token_strategy!r} is "
        f"registered but not implemented in this build")


def unprovable_chars(text: str, surface: Surface) -> list[str]:
    """Characters of normalized text that the surface's token
    strategy neither consumes into a token nor treats as a
    separator: content the strategy cannot read — a letter or
    digit of a script it does not tokenise. Such content is
    never silently dropped before the attestation check; it
    makes the relation unprovable as typed."""
    if surface.token_strategy != ASCII_APOSTROPHE_RUNS:
        raise ValueError(
            f"token strategy {surface.token_strategy!r} is "
            f"registered but not implemented in this build")
    consumed = [False] * len(text)
    for m in _ASCII_TOKEN_RE.finditer(text):
        for i in range(m.start(), m.end()):
            consumed[i] = True
    seps = _ASCII_SEPARATORS
    return [ch for i, ch in enumerate(text)
            if not consumed[i] and not ch.isspace()
            and ch not in seps]


# ------------------------------------------------------------------
# Artefact validation (fail-closed, structural)
# ------------------------------------------------------------------

_ARTEFACT_FIELDS = {
    "format", "lang", "token_strategy", "scoped_polarity",
    "word_cut_check", "sentence_boundaries", "garbled_relations",
    "stopwords", "negators", "paired_frames", "denial_frames",
    "denial_match_unit", "lookalikes", "clause_connectors",
    "suffix_connectors", "particles", "predicate_forms",
    "quantifier_holds", "npi_surfaces", "compat_jamo_map",
    "closed_expansions", "protected_forms",
    "accent_exception_pairs", "subject_inheritance",
    "subject_required", "detection",
}

_NEGATOR_FORMS = ("token", "frame", "determiner")
_TOKEN_POLARITIES = ("negative", "unable")
_DIRECTIONS = ("pre", "post")
_DENIAL_UNITS = ("sentence", "clause")
_STEM_STRATEGIES = ("suffix_strip", "stem_rewrite")


def _folded(s: str) -> bool:
    """True when a declared surface string is already in the
    form the gate compares against: NFC-composed and folded
    by the named case fold (.lower()). A string that is not
    would load and silently never match."""
    return unicodedata.normalize("NFC", s) == s and s.lower() == s


def _str_list(value, field: str, defects: list[str], *,
              folded: bool = True) -> list[str] | None:
    """Validate a list-of-strings field. Returns the list, or
    None (defects appended) when malformed. Every string must
    be non-empty; strings the gate matches against normalized
    text must additionally be in folded form."""
    if not isinstance(value, list):
        defects.append(f"{field} must be a list of strings")
        return None
    out = []
    for i, item in enumerate(value):
        if not isinstance(item, str) or not item:
            defects.append(
                f"{field}[{i}] must be a non-empty string")
            return None
        if folded and not _folded(item):
            defects.append(
                f"{field}[{i}] {item!r} is not in folded form "
                f"(NFC-composed, lower-folded); declared "
                f"surfaces are written folded, as the gate "
                f"compares them against normalized text")
            return None
        out.append(item)
    return out


def _obj_list(value, field: str, defects: list[str]) \
        -> list[dict] | None:
    if not isinstance(value, list) or not all(
            isinstance(v, dict) for v in value):
        defects.append(f"{field} must be a list of objects")
        return None
    return value


def _check_keys(obj: dict, allowed: set[str], required: set[str],
                field: str, defects: list[str]) -> bool:
    ok = True
    for k in obj:
        if k not in allowed:
            defects.append(f"{field}: unknown field {k!r}")
            ok = False
    for k in required:
        if k not in obj:
            defects.append(f"{field}: missing field {k!r}")
            ok = False
    return ok


def _folded_str(obj: dict, key: str, field: str,
                defects: list[str], *, required: bool = True) \
        -> str | None:
    if key not in obj:
        if required:
            defects.append(f"{field}: missing field {key!r}")
        return None
    v = obj[key]
    if not isinstance(v, str) or not v:
        defects.append(
            f"{field}.{key} must be a non-empty string")
        return None
    if not _folded(v):
        defects.append(
            f"{field}.{key} {v!r} is not in folded form "
            f"(NFC-composed, lower-folded)")
        return None
    return v


def _validate_negators(value, defects: list[str]) -> None:
    entries = _obj_list(value, "negators", defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"negators[{i}]"
        form = e.get("form")
        if form not in _NEGATOR_FORMS:
            defects.append(
                f"{f}.form {form!r} is not a negator form the "
                f"core implements {list(_NEGATOR_FORMS)}")
            continue
        concord = e.get("concord_group")
        if concord is not None and (
                not isinstance(concord, str) or not concord):
            defects.append(
                f"{f}.concord_group must be a non-empty string")
        direction = e.get("direction")
        if concord is None:
            if direction not in _DIRECTIONS:
                defects.append(
                    f"{f}.direction must be one of "
                    f"{list(_DIRECTIONS)} (a concord-group "
                    f"member declares none — its behaviour is "
                    f"the concord rule's)")
        elif direction is not None:
            defects.append(
                f"{f} declares both concord_group and "
                f"direction; position class is computed from "
                f"the occurrence, never declared per word")
        if form == "token":
            if not _check_keys(
                    e, {"form", "surface", "polarity",
                        "direction", "concord_group"},
                    {"form", "surface", "polarity"}, f, defects):
                continue
            _folded_str(e, "surface", f, defects)
            if e.get("polarity") not in _TOKEN_POLARITIES:
                defects.append(
                    f"{f}.polarity must be one of "
                    f"{list(_TOKEN_POLARITIES)}")
        elif form == "frame":
            if not _check_keys(
                    e, {"form", "template", "negators",
                        "stem_binding", "direction",
                        "concord_group"},
                    {"form", "template", "negators",
                     "stem_binding"}, f, defects):
                continue
            _folded_str(e, "template", f, defects)
            _str_list(e["negators"], f"{f}.negators", defects)
            sb = e["stem_binding"]
            if not isinstance(sb, str) or not sb:
                defects.append(
                    f"{f}.stem_binding must be a non-empty "
                    f"string")
        else:  # determiner
            if not _check_keys(
                    e, {"form", "paradigm", "direction",
                        "concord_group"},
                    {"form", "paradigm"}, f, defects):
                continue
            _str_list(e["paradigm"], f"{f}.paradigm", defects)


def _validate_paired_frames(value, defects: list[str]) -> None:
    entries = _obj_list(value, "paired_frames", defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"paired_frames[{i}]"
        if not _check_keys(e, {"open", "close", "polarity"},
                           {"open", "close", "polarity"},
                           f, defects):
            continue
        _folded_str(e, "open", f, defects)
        _folded_str(e, "close", f, defects)
        _folded_str(e, "polarity", f, defects)


def _validate_denial_frames(value, defects: list[str]) -> None:
    if not isinstance(value, list):
        defects.append("denial_frames must be a list")
        return
    for i, e in enumerate(value):
        f = f"denial_frames[{i}]"
        if isinstance(e, str):
            if not e:
                defects.append(f"{f} must be a non-empty string")
            elif not _folded(e):
                defects.append(
                    f"{f} {e!r} is not in folded form")
            continue
        if not isinstance(e, dict):
            defects.append(
                f"{f} must be a string or an object")
            continue
        if e.get("form") == "verb":
            if not _check_keys(e, {"form", "surface"},
                               {"form", "surface"}, f, defects):
                continue
            _folded_str(e, "surface", f, defects)
        elif "template" in e:
            if not _check_keys(e, {"template", "alternatives"},
                               {"template", "alternatives"},
                               f, defects):
                continue
            _folded_str(e, "template", f, defects)
            alts = e["alternatives"]
            if not isinstance(alts, dict) or not alts:
                defects.append(
                    f"{f}.alternatives must be a non-empty "
                    f"object of name -> surface list")
                continue
            for name, surfaces in alts.items():
                if not isinstance(name, str) or not name:
                    defects.append(
                        f"{f}.alternatives keys must be "
                        f"non-empty strings")
                _str_list(surfaces,
                          f"{f}.alternatives[{name!r}]", defects)
        else:
            defects.append(
                f"{f} is neither a template entry nor a "
                f"verb-headed entry")


def _validate_lookalikes(value, defects: list[str]) -> None:
    entries = _obj_list(value, "lookalikes", defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"lookalikes[{i}]"
        if not _check_keys(e, {"negator", "rescue", "reading"},
                           {"negator", "rescue", "reading"},
                           f, defects):
            continue
        for k in ("negator", "rescue", "reading"):
            _folded_str(e, k, f, defects)


def _validate_particles(value, defects: list[str]) -> None:
    if value is None:
        return
    if not isinstance(value, dict):
        defects.append("particles must be an object")
        return
    keys = {"topic", "nominative", "accusative",
            "locative_suffixes"}
    if not _check_keys(value, keys, keys, "particles", defects):
        return
    for k in sorted(keys):
        _str_list(value[k], f"particles.{k}", defects)


def _validate_predicate_forms(value, defects: list[str]) -> None:
    entries = _obj_list(value, "predicate_forms", defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"predicate_forms[{i}]"
        if e.get("form") == "copula":
            if not _check_keys(e, {"form", "affirmative",
                                   "negative"},
                               {"form", "affirmative",
                                "negative"}, f, defects):
                continue
            _folded_str(e, "affirmative", f, defects)
            _folded_str(e, "negative", f, defects)
            continue
        if "form" in e:
            defects.append(
                f"{f}.form {e['form']!r} is not a predicate "
                f"form the core implements (a stem entry "
                f"carries no form; the copula entry is "
                f"'copula')")
            continue
        if not _check_keys(
                e, {"stem_strategy", "affirmative_endings",
                    "negated_frame", "stem_alternations",
                    "vowel_coalescence"},
                {"stem_strategy", "affirmative_endings"},
                f, defects):
            continue
        if e["stem_strategy"] not in _STEM_STRATEGIES:
            defects.append(
                f"{f}.stem_strategy "
                f"{e['stem_strategy']!r} is not a stem "
                f"strategy the core implements "
                f"{list(_STEM_STRATEGIES)}")
        _str_list(e["affirmative_endings"],
                  f"{f}.affirmative_endings", defects)
        if e.get("negated_frame") is not None:
            _folded_str(e, "negated_frame", f, defects)
        alts = e.get("stem_alternations") or []
        if not isinstance(alts, list) or not all(
                isinstance(a, dict) for a in alts):
            defects.append(
                f"{f}.stem_alternations must be a list of "
                f"objects")
            alts = []
        for j, a in enumerate(alts):
            af = f"{f}.stem_alternations[{j}]"
            if not _check_keys(
                    a, {"stem_final", "stem_form",
                        "trigger_endings", "ending_initial_map",
                        "verbs", "exceptions"},
                    {"stem_final", "stem_form",
                     "trigger_endings"}, af, defects):
                continue
            # stem_final / stem_form / the coalescence
            # operands are jamo-level forms, consumed below
            # the syllable level; they are checked as
            # non-empty strings, not as folded match surfaces
            # (a jamo sequence is not NFC-stable by design).
            for k in ("stem_final", "stem_form"):
                if not isinstance(a[k], str) or not a[k]:
                    defects.append(
                        f"{af}.{k} must be a non-empty string")
            _str_list(a["trigger_endings"],
                      f"{af}.trigger_endings", defects)
            eim = a.get("ending_initial_map") or {}
            if not isinstance(eim, dict) or not all(
                    isinstance(k, str) and k
                    and isinstance(v, str) and v
                    for k, v in eim.items()):
                defects.append(
                    f"{af}.ending_initial_map must be an "
                    f"object of non-empty string -> string")
            for k in ("verbs", "exceptions"):
                if a.get(k) is not None:
                    _str_list(a[k], f"{af}.{k}", defects)
        coals = e.get("vowel_coalescence") or []
        if not isinstance(coals, list) or not all(
                isinstance(c, dict) for c in coals):
            defects.append(
                f"{f}.vowel_coalescence must be a list of "
                f"objects")
            coals = []
        for j, c in enumerate(coals):
            cf = f"{f}.vowel_coalescence[{j}]"
            if not _check_keys(
                    c, {"stem_vowel", "ending_vowel", "merged"},
                    {"stem_vowel", "ending_vowel", "merged"},
                    cf, defects):
                continue
            for k in ("stem_vowel", "ending_vowel", "merged"):
                if not isinstance(c[k], str) or not c[k]:
                    defects.append(
                        f"{cf}.{k} must be a non-empty string")


def _validate_jamo_map(value, defects: list[str]) -> None:
    entries = _obj_list(value, "compat_jamo_map", defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"compat_jamo_map[{i}]"
        if not _check_keys(
                e, {"source", "choseong", "jungseong",
                    "jongseong"},
                {"source", "choseong", "jungseong",
                 "jongseong"}, f, defects):
            continue
        # Jamo letters and their conjoining forms are
        # operands of the composition step, not match
        # surfaces: non-empty strings (or null where a
        # syllable role has no form), no folded-form check.
        if not isinstance(e["source"], str) or not e["source"]:
            defects.append(
                f"{f}.source must be a non-empty string")
        roles = [e[k] for k in
                 ("choseong", "jungseong", "jongseong")]
        for k, v in zip(("choseong", "jungseong", "jongseong"),
                        roles, strict=True):
            if v is not None and (
                    not isinstance(v, str) or not v):
                defects.append(
                    f"{f}.{k} must be a non-empty string "
                    f"or null")
        if all(v is None for v in roles):
            defects.append(
                f"{f} declares no conjoining form in any "
                f"syllable role")


def _validate_closed_expansions(value, defects: list[str]) \
        -> None:
    entries = _obj_list(value, "closed_expansions", defects)
    if entries is None:
        return
    seen: set[str] = set()
    for i, e in enumerate(entries):
        f = f"closed_expansions[{i}]"
        if not _check_keys(e, {"source", "expansion"},
                           {"source", "expansion"}, f, defects):
            continue
        src = _folded_str(e, "source", f, defects)
        _folded_str(e, "expansion", f, defects)
        if src is not None:
            if src in seen:
                defects.append(
                    f"{f}.source {src!r} is declared twice; "
                    f"a closed expansion table carries one "
                    f"expansion per source")
            seen.add(src)


def _validate_accent_pairs(value, defects: list[str]) -> None:
    if not isinstance(value, list):
        defects.append(
            "accent_exception_pairs must be a list of "
            "[surface, surface] pairs")
        return
    for i, e in enumerate(value):
        f = f"accent_exception_pairs[{i}]"
        if not isinstance(e, list) or len(e) != 2 or not all(
                isinstance(s, str) and s for s in e):
            defects.append(
                f"{f} must be a pair of non-empty strings")
            continue
        for s in e:
            if not _folded(s):
                defects.append(
                    f"{f} {s!r} is not in folded form")


def _validate_detection(value, defects: list[str]) -> None:
    if not isinstance(value, dict):
        defects.append("detection must be an object")
        return
    if not _check_keys(value, {"scripts", "hint_words",
                                "profiles"},
                       {"scripts", "hint_words", "profiles"},
                       "detection", defects):
        return
    scripts = value["scripts"]
    if not isinstance(scripts, list) or not all(
            isinstance(s, dict) for s in scripts):
        defects.append(
            "detection.scripts must be a list of objects")
    else:
        for i, s in enumerate(scripts):
            f = f"detection.scripts[{i}]"
            if not _check_keys(s, {"range", "weight"},
                               {"range", "weight"}, f, defects):
                continue
            rng = s["range"]
            parsed = None
            if isinstance(rng, list) and len(rng) == 2 and all(
                    isinstance(h, str) and h for h in rng):
                try:
                    parsed = (int(rng[0], 16), int(rng[1], 16))
                except ValueError:
                    parsed = None
            if parsed is None:
                defects.append(
                    f"{f}.range must be a pair of hex "
                    f"code-point strings")
            elif parsed[0] > parsed[1]:
                defects.append(
                    f"{f}.range start {rng[0]!r} is after "
                    f"end {rng[1]!r}")
            w = s["weight"]
            if not isinstance(w, (int, float)) \
                    or isinstance(w, bool):
                defects.append(f"{f}.weight must be a number")
    _str_list(value["hint_words"], "detection.hint_words",
              defects)
    profiles = value["profiles"]
    if not isinstance(profiles, list) or not all(
            isinstance(p, str) for p in profiles):
        defects.append(
            "detection.profiles must be a list of strings")
    else:
        for i, p in enumerate(profiles):
            if len(p) != 3:
                defects.append(
                    f"detection.profiles[{i}] {p!r} is not a "
                    f"three-character trigram")
            elif not _folded(p):
                defects.append(
                    f"detection.profiles[{i}] {p!r} is not "
                    f"in folded form")


def validate_surface(data) -> list[str]:
    """Structural validation of one surface artefact (the
    parsed JSON). Returns the defect list (empty = valid).

    Fail-closed discipline: unknown fields are refused,
    required fields must be present and well-typed, every
    declared string is non-empty, and strings the gate matches
    against normalized text must already be in folded form."""
    defects: list[str] = []
    if not isinstance(data, dict):
        return ["surface artefact is not a JSON object"]
    for k in data:
        if k not in _ARTEFACT_FIELDS:
            defects.append(f"unknown field {k!r}")
    for k in sorted(_ARTEFACT_FIELDS - {"particles"}):
        if k not in data:
            defects.append(f"missing field {k!r}")
    if defects:
        return defects
    if data["format"] != 1:
        defects.append(
            f"format {data['format']!r} is not 1 (this loader "
            f"reads surface format 1)")
    lang = data["lang"]
    if not isinstance(lang, str) or not lang:
        defects.append("lang must be a non-empty string")
    strategy = data["token_strategy"]
    if strategy == SUBSTRING:
        defects.append(
            "token_strategy 'substring' is registered for "
            "spaceless scripts but not shippable: the "
            "strategy is not implemented, so an artefact "
            "naming it refuses the load")
    elif strategy not in _KNOWN_STRATEGIES:
        defects.append(
            f"token_strategy {strategy!r} is not a strategy "
            f"the core implements {list(_KNOWN_STRATEGIES)}")
    for k in ("scoped_polarity", "word_cut_check",
              "subject_inheritance", "subject_required"):
        if not isinstance(data[k], bool):
            defects.append(f"{k} must be a boolean")
    sb = data["sentence_boundaries"]
    if not isinstance(sb, str) or not sb:
        defects.append(
            "sentence_boundaries must be a non-empty string")
    garbled = _str_list(data["garbled_relations"],
                        "garbled_relations", defects)
    if garbled is not None and not garbled:
        defects.append(
            "garbled_relations must be non-empty: the "
            "garbled test is load-bearing for every surface")
    _str_list(data["stopwords"], "stopwords", defects)
    _validate_negators(data["negators"], defects)
    _validate_paired_frames(data["paired_frames"], defects)
    _validate_denial_frames(data["denial_frames"], defects)
    unit = data["denial_match_unit"]
    if unit not in _DENIAL_UNITS:
        defects.append(
            f"denial_match_unit {unit!r} must be one of "
            f"{list(_DENIAL_UNITS)}")
    if data["scoped_polarity"] is True:
        if not data["negators"]:
            defects.append(
                "a surface with scoped_polarity true must "
                "declare at least one negator")
    _validate_lookalikes(data["lookalikes"], defects)
    _str_list(data["clause_connectors"], "clause_connectors",
              defects)
    _str_list(data["suffix_connectors"], "suffix_connectors",
              defects)
    _validate_particles(data.get("particles"), defects)
    _validate_predicate_forms(data["predicate_forms"], defects)
    _str_list(data["quantifier_holds"], "quantifier_holds",
              defects)
    _str_list(data["npi_surfaces"], "npi_surfaces", defects)
    _validate_jamo_map(data["compat_jamo_map"], defects)
    _validate_closed_expansions(data["closed_expansions"],
                                defects)
    _str_list(data["protected_forms"], "protected_forms",
              defects)
    _validate_accent_pairs(data["accent_exception_pairs"],
                            defects)
    _validate_detection(data["detection"], defects)
    return defects


# ------------------------------------------------------------------
# Resolution: artefact -> Surface
# ------------------------------------------------------------------


def _negator(e: dict) -> Negator:
    return Negator(
        form=e["form"],
        surface=e.get("surface"),
        polarity=e.get("polarity"),
        direction=e.get("direction"),
        template=e.get("template"),
        negators=tuple(e.get("negators") or ()),
        stem_binding=e.get("stem_binding"),
        paradigm=tuple(e.get("paradigm") or ()),
        concord_group=e.get("concord_group"))


def _denial_frame(e) -> DenialFrame:
    if isinstance(e, str):
        return DenialFrame(kind="surface", surface=e,
                           template=None, alternatives=())
    if e.get("form") == "verb":
        return DenialFrame(kind="verb", surface=e["surface"],
                           template=None, alternatives=())
    return DenialFrame(
        kind="template", surface=None, template=e["template"],
        alternatives=tuple(
            (name, tuple(surfaces))
            for name, surfaces in e["alternatives"].items()))


def _predicate_form(e: dict) -> PredicateForm:
    if e.get("form") == "copula":
        return PredicateForm(
            form="copula", stem_strategy=None,
            affirmative_endings=(), negated_frame=None,
            stem_alternations=(), vowel_coalescence=(),
            affirmative=e["affirmative"],
            negative=e["negative"])
    return PredicateForm(
        form=None, stem_strategy=e["stem_strategy"],
        affirmative_endings=tuple(e["affirmative_endings"]),
        negated_frame=e.get("negated_frame"),
        stem_alternations=tuple(
            StemAlternation(
                stem_final=a["stem_final"],
                stem_form=a["stem_form"],
                trigger_endings=tuple(a["trigger_endings"]),
                ending_initial_map=tuple(
                    (a.get("ending_initial_map") or {}).items()),
                verbs=tuple(a.get("verbs") or ()),
                exceptions=tuple(a.get("exceptions") or ()))
            for a in e.get("stem_alternations") or ()),
        vowel_coalescence=tuple(
            VowelCoalescence(stem_vowel=c["stem_vowel"],
                             ending_vowel=c["ending_vowel"],
                             merged=c["merged"])
            for c in e.get("vowel_coalescence") or ()),
        affirmative=None, negative=None)


def surface_from_artefact(data, *, pack_id: str,
                          pack_version: str,
                          artefact_sha256: str) -> Surface:
    """Resolve one parsed surface artefact to a ``Surface``.

    Raises ValueError naming every defect when the artefact
    fails validation — a surface the gate judges with is
    never built from a guessed reading of the data."""
    defects = validate_surface(data)
    if defects:
        raise ValueError(
            "surface artefact fails validation: "
            + "; ".join(defects))
    det = data["detection"]
    particles = data.get("particles")
    return Surface(
        lang=data["lang"],
        pack_id=pack_id,
        pack_version=pack_version,
        artefact_sha256=artefact_sha256,
        token_strategy=data["token_strategy"],
        garbled_relations=frozenset(data["garbled_relations"]),
        stopwords=frozenset(data["stopwords"]),
        negators=tuple(_negator(e) for e in data["negators"]),
        paired_frames=tuple(
            PairedFrame(open=e["open"], close=e["close"],
                        polarity=e["polarity"])
            for e in data["paired_frames"]),
        denial_frames=tuple(
            _denial_frame(e) for e in data["denial_frames"]),
        denial_match_unit=data["denial_match_unit"],
        lookalikes=tuple(
            Lookalike(negator=e["negator"], rescue=e["rescue"],
                      reading=e["reading"])
            for e in data["lookalikes"]),
        clause_connectors=tuple(data["clause_connectors"]),
        suffix_connectors=tuple(data["suffix_connectors"]),
        sentence_boundaries=data["sentence_boundaries"],
        predicate_forms=tuple(
            _predicate_form(e) for e in data["predicate_forms"]),
        quantifier_holds=tuple(data["quantifier_holds"]),
        npi_surfaces=tuple(data["npi_surfaces"]),
        particles=None if particles is None else Particles(
            topic=tuple(particles["topic"]),
            nominative=tuple(particles["nominative"]),
            accusative=tuple(particles["accusative"]),
            locative_suffixes=tuple(
                particles["locative_suffixes"])),
        detection=DetectionData(
            scripts=tuple(
                (s["range"][0], s["range"][1],
                 float(s["weight"]))
                for s in det["scripts"]),
            hint_words=tuple(det["hint_words"]),
            profiles=tuple(det["profiles"])),
        compat_jamo_map=tuple(
            JamoForms(source=e["source"],
                      choseong=e["choseong"],
                      jungseong=e["jungseong"],
                      jongseong=e["jongseong"])
            for e in data["compat_jamo_map"]),
        closed_expansions=tuple(
            (e["source"], e["expansion"])
            for e in data["closed_expansions"]),
        protected_forms=frozenset(data["protected_forms"]),
        accent_exception_pairs=tuple(
            (p[0], p[1]) for p in data["accent_exception_pairs"]),
        subject_inheritance=data["subject_inheritance"],
        subject_required=data["subject_required"],
        scoped_polarity=data["scoped_polarity"],
        word_cut_check=data["word_cut_check"])


# ------------------------------------------------------------------
# The default surface: English, from the lang-en pack's data
# ------------------------------------------------------------------

#: The package-internal copy of the lang-en surface artefact.
#: The canonical copy is packs/lang-en/language_surface.json;
#: a test pins the two byte-identical.
ENGLISH_RESOURCE = "lang_en_surface.json"

#: The pack the internal copy belongs to (its manifest is the
#: identity record; a test pins this version against it).
ENGLISH_PACK_ID = "lang-en"
ENGLISH_PACK_VERSION = "0.1.0"


def _load_english() -> Surface:
    raw = resources.files("pipeline").joinpath(
        ENGLISH_RESOURCE).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    return surface_from_artefact(
        data, pack_id=ENGLISH_PACK_ID,
        pack_version=ENGLISH_PACK_VERSION,
        artefact_sha256=hashlib.sha256(raw).hexdigest())


#: The default surface every gate caller gets when it passes
#: none: English, resolved from the lang-en pack's artefact.
ENGLISH = _load_english()
