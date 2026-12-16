"""Language surfaces: the attestation gate's per-language data.

The deterministic attestation layer (pipeline/adjudication.py)
judges relation surfaces against quotes. The rules it applies
are core mechanism; the surface data those rules consume —
which relation fragments state no connection, which tokens
carry no relational content, where sentences end — is a fact
of a language, and lives in a language pack as declared data
(packs/lang/lang-<code>/language_surface.json, sha256-pinned by the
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
  original rule) and ``unicode_word_runs`` (UAX #29 word
  boundaries, implemented below against the interpreter's
  unicodedata database) are implemented here; ``substring``
  is registered for spaceless scripts but not shippable — an
  artefact naming it refuses the load.
- ``comparison_norm`` — the one normalization every gate
  comparison runs (the named six-step pipeline), plus the
  stem strategies (``suffix_strip`` / ``stem_rewrite``) the
  predicate-form entries consume.
- Language detection (``detect_language``) and the per-pair
  surface choice (``surface_for_pair``): the mechanism is
  core's, the evidence (script ranges, hint words, trigram
  profiles) is each surface's declared data, and the
  acceptance floors are core constants measured against the
  detection corpus the test suite carries.

The English surface is resolved at import from the
package-internal copy of the lang-en artefact
(``pipeline/lang_en_surface.json``, package data). The pack
artefact (``packs/lang/lang-en/language_surface.json``) is the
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
from functools import lru_cache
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
class EmbeddingSurface:
    """One declared embedding-environment surface (the
    schema amendment's conditional markers and modal
    surfaces): the surface string and how it matches a
    token — ``token`` (the whole token) or ``suffix`` (the
    token ends in the surface, for markers that ride inside
    a predicate eojeol)."""
    surface: str
    match: str                     # "token" | "suffix"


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
    # The embedding classes of §1.3 step 3, carried by the
    # first schema amendment: an artefact that declares
    # none of them resolves with all four empty, which is
    # the pre-amendment behaviour exactly.
    conditional_markers: tuple[EmbeddingSurface, ...] = ()
    modal_surfaces: tuple[EmbeddingSurface, ...] = ()
    report_verbs: tuple[str, ...] = ()
    only_particles: tuple[str, ...] = ()
    # The second amendment's two fields: the inverted
    # punctuation pairs whose spans step 3 excludes, and
    # the licenser frames inside which an n-word carries
    # its any-reading (step 5). Declared-empty by default,
    # like the first amendment's fields.
    interrogative_pairs: tuple[tuple[str, str], ...] = ()
    licenser_frames: tuple[str, ...] = ()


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
    if surface.token_strategy == UNICODE_WORD_RUNS:
        return [seg for seg in _uax29_segments(text)
                if _is_word_segment(seg)]
    raise ValueError(
        f"token strategy {surface.token_strategy!r} is "
        f"registered but not implemented in this build")


def separators(surface: Surface) -> frozenset[str]:
    """The non-token characters that are legitimate boundaries
    under the surface's token strategy. Defined for the ascii
    strategy (stage 1's unprovable computation consults it);
    the unicode strategy's separator accounting runs on
    segmenter output instead (``unprovable_chars``)."""
    if surface.token_strategy == ASCII_APOSTROPHE_RUNS:
        return _ASCII_SEPARATORS
    raise ValueError(
        f"separators are defined for the ascii strategy; "
        f"strategy {surface.token_strategy!r} accounts for "
        f"separators on segmenter output")


def unprovable_chars(text: str, surface: Surface) -> list[str]:
    """Characters of normalized text that the surface's token
    strategy neither consumes into a token nor treats as a
    separator: content the strategy cannot read — a letter or
    digit of a script it does not tokenise. Such content is
    never silently dropped before the attestation check; it
    makes the relation unprovable as typed."""
    if surface.token_strategy == UNICODE_WORD_RUNS:
        out: list[str] = []
        for seg in _uax29_segments(text):
            if _is_word_segment(seg):
                continue
            if all(ch.isspace()
                   or unicodedata.category(ch).startswith("P")
                   for ch in seg):
                continue
            out.extend(seg)
        return out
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
# UAX #29 word segmentation (the unicode_word_runs strategy)
# ------------------------------------------------------------------

#: The Unicode version this segmentation is written against:
#: the unicodedata database of the interpreter running the
#: gate. Word-break classes are derived from that database at
#: call time, so the segmenter and the recorded version can
#: never disagree about a character's class.
UNICODE_VERSION = unicodedata.unidata_version

# Word_Break classes are derived from general categories plus
# the standard's closed class tables below (the members the
# categories do not determine). Two documented approximations:
# Numeric takes every No character (the standard's set is Nd
# plus a named few; the extra members are digit-shaped and
# segment with digits either way), and Extended_Pictographic
# is approximated by the symbol ranges (it feeds only WB3c,
# and the ZWJ it keys on is stripped by comparison_norm before
# the gate tokenises).
_MID_LETTER = frozenset({"\u00b7", "\u0387", "\u05f3"})
_MID_NUM = frozenset({",", ":", ";", "\ufe50", "\ufe54",
                      "\uff0c", "\uff1a", "\uff1b"})
_MID_NUM_LET = frozenset({".", "\ufe52", "\uff0e"})
_MID_NUM_LET_Q = frozenset({"\u2019", "\u2018", "\uff07"})
_EXTEND_NUM_LET = frozenset(
    {"_", "\u203f", "\u2040", "\ufe33", "\ufe34", "\uff3f"})
_NUMERIC_EXTRA = frozenset({"\u00bc", "\u00bd", "\u00be"})


def _wb_class(ch: str) -> str:
    cp = ord(ch)
    if ch == "\r":
        return "CR"
    if ch == "\n":
        return "LF"
    if ch in ("\u000b", "\u000c", "\u0085") or unicodedata.category(ch) in (
            "Zl", "Zp"):
        return "Newline"
    if ch == "\u200d":
        return "ZWJ"
    if ch == "\u200c":
        return "Extend"
    cat = unicodedata.category(ch)
    if cat in ("Mn", "Me") or ch in ("゙", "゚"):
        return "Extend"
    if cat == "Mc":
        return "Extend"
    if cat in ("Cc", "Cf"):
        return "Control"
    if ch in _MID_LETTER:
        return "MidLetter"
    if ch in _MID_NUM:
        return "MidNum"
    if ch in _MID_NUM_LET:
        return "MidNumLet"
    if ch == "'":
        return "Single_Quote"
    if ch in _MID_NUM_LET_Q:
        return "MidNumLetQ"
    if ch in _EXTEND_NUM_LET:
        return "ExtendNumLet"
    if cat in ("Nd", "No") or ch in _NUMERIC_EXTRA:
        return "Numeric"
    if 0x30A0 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF \
            or 0xFF66 <= cp <= 0xFF9D:
        return "Katakana"
    if ch == '"':
        return "Double_Quote"
    if (0x0590 <= cp <= 0x05FF or 0xFB1D <= cp <= 0xFB4F) \
            and cat.startswith("L"):
        return "Hebrew_Letter"
    if 0x1F1E6 <= cp <= 0x1F1FF:
        return "Regional_Indicator"
    if cat == "So" and (0x1F000 <= cp <= 0x1FAFF
                        or 0x2600 <= cp <= 0x27BF):
        return "Extended_Pictographic"
    if cat.startswith("L"):
        return "ALetter"
    return "Other"


_WB_IGNORED = ("Extend", "Format", "ZWJ")
_WB_LETTERS = ("ALetter", "Hebrew_Letter")
# The rule sets written (MidLetter | MidNumLetQ) and
# (MidNum | MidNumLetQ) in the standard use its MidNumLetQ
# abbreviation, which covers MidNumLet and Single_Quote as
# well — the reading under which a decimal point or comma
# stays inside a number and an abbreviation's periods stay
# inside the word.
_WB_MID_FOR_LETTER = ("MidLetter", "MidNumLet", "MidNumLetQ",
                      "Single_Quote")
_WB_MID_FOR_NUM = ("MidNum", "MidNumLet", "MidNumLetQ",
                   "Single_Quote")


def _wb_break(cls: list[str], i: int) -> bool:
    """True when a word break falls before index ``i``
    (UAX #29 WB1–WB16, in rule order; WB3d's space runs and
    WB7b/7c's Hebrew punctuation pairs are outside the scoped
    subset — no shipped surface's evidence turns on them)."""
    prev, cur = cls[i - 1], cls[i]
    if prev == "CR" and cur == "LF":                       # WB3
        return False
    if prev in ("Newline", "CR", "LF") \
            or cur in ("Newline", "CR", "LF"):             # WB3a/b
        return True
    if prev == "Control" or cur == "Control":              # WB3a/b
        return True
    if prev == "ZWJ" and cur == "Extended_Pictographic":   # WB3c
        return False
    if cur in _WB_IGNORED:                                 # WB4
        return False
    j = i - 1
    while j >= 0 and cls[j] in _WB_IGNORED:
        j -= 1
    back = cls[j] if j >= 0 else None
    # The lookahead of WB6/WB12: the first non-ignored class
    # after the character at i (the mid character itself).
    k = i + 1
    while k < len(cls) and cls[k] in _WB_IGNORED:
        k += 1
    ahead = cls[k] if k < len(cls) else None

    def before_back() -> str | None:
        jj = j - 1
        while jj >= 0 and cls[jj] in _WB_IGNORED:
            jj -= 1
        return cls[jj] if jj >= 0 else None

    if back in _WB_LETTERS and cur in _WB_LETTERS:         # WB5
        return False
    if back in _WB_LETTERS and cur in _WB_MID_FOR_LETTER \
            and ahead in _WB_LETTERS:                      # WB6
        return False
    if back in _WB_MID_FOR_LETTER and cur in _WB_LETTERS \
            and before_back() in _WB_LETTERS:              # WB7
        return False
    if back == "Hebrew_Letter" and cur == "Single_Quote":  # WB7a
        return False
    if back == "Numeric" and cur == "Numeric":             # WB8
        return False
    if back in _WB_LETTERS and cur == "Numeric":           # WB9
        return False
    if back == "Numeric" and cur in _WB_LETTERS:           # WB10
        return False
    if back in _WB_MID_FOR_NUM and cur == "Numeric" \
            and before_back() == "Numeric":                # WB11
        return False
    if back == "Numeric" and cur in _WB_MID_FOR_NUM \
            and ahead == "Numeric":                        # WB12
        return False
    if back == "Katakana" and cur == "Katakana":           # WB13
        return False
    if back in ("ALetter", "Hebrew_Letter", "Numeric",
                "Katakana", "ExtendNumLet") \
            and cur == "ExtendNumLet":                     # WB13a
        return False
    if back == "ExtendNumLet" and cur in (
            "ALetter", "Hebrew_Letter", "Numeric",
            "Katakana"):                                   # WB13b
        return False
    if back == "Regional_Indicator" \
            and cur == "Regional_Indicator":               # WB15/16
        run = 0
        jj = i - 1
        while jj >= 0 and cls[jj] == "Regional_Indicator":
            run += 1
            jj -= 1
        return run % 2 == 0
    return True                                            # WB999


def _uax29_segments(text: str) -> list[str]:
    """The UAX #29 word segments of text (every segment,
    tokens and separators alike)."""
    if not text:
        return []
    cls = [_wb_class(ch) for ch in text]
    bounds = [0]
    for i in range(1, len(text)):
        if _wb_break(cls, i):
            bounds.append(i)
    bounds.append(len(text))
    return [text[bounds[k]:bounds[k + 1]]
            for k in range(len(bounds) - 1)]


def _is_word_segment(seg: str) -> bool:
    """A segment is a token when it carries at least one
    letter or number character."""
    return any(unicodedata.category(ch)[0] in ("L", "N")
               for ch in seg)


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
    "conditional_markers", "modal_surfaces", "report_verbs",
    "only_particles", "interrogative_pairs",
    "licenser_frames",
}

#: Fields an artefact may omit: ``particles`` (a pack that
#: declares none gets plain substring topic behaviour) and
#: the schema amendments' optional fields, which default
#: to empty — an artefact written before an amendment
#: stays valid and behaves exactly as it did.
_OPTIONAL_FIELDS = {
    "particles", "conditional_markers", "modal_surfaces",
    "report_verbs", "only_particles", "interrogative_pairs",
    "licenser_frames",
}

_MARK_MODES = ("token", "suffix")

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


def _validate_marked_surfaces(value, field: str,
                              defects: list[str]) -> None:
    """The amendment's marker fields (conditional_markers,
    modal_surfaces): entries of {surface, match}, the
    surface folded, the match one of the modes the core
    implements."""
    entries = _obj_list(value, field, defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"{field}[{i}]"
        if not _check_keys(e, {"surface", "match"},
                           {"surface", "match"}, f, defects):
            continue
        _folded_str(e, "surface", f, defects)
        if e.get("match") not in _MARK_MODES:
            defects.append(
                f"{f}.match {e.get('match')!r} is not a "
                f"match mode the core implements "
                f"{list(_MARK_MODES)}")


def _validate_interrogative_pairs(value,
                                  defects: list[str]) -> None:
    """The second amendment's punctuation pairs: entries of
    {open, close}, both folded non-empty strings — the
    inverted marks whose span §1.3 step 3 excludes."""
    entries = _obj_list(value, "interrogative_pairs", defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"interrogative_pairs[{i}]"
        if not _check_keys(e, {"open", "close"},
                           {"open", "close"}, f, defects):
            continue
        _folded_str(e, "open", f, defects)
        _folded_str(e, "close", f, defects)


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
    for k in sorted(_ARTEFACT_FIELDS - _OPTIONAL_FIELDS):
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
    if "conditional_markers" in data:
        _validate_marked_surfaces(
            data["conditional_markers"], "conditional_markers",
            defects)
    if "modal_surfaces" in data:
        _validate_marked_surfaces(
            data["modal_surfaces"], "modal_surfaces", defects)
    if "report_verbs" in data:
        _str_list(data["report_verbs"], "report_verbs",
                  defects)
    if "only_particles" in data:
        _str_list(data["only_particles"], "only_particles",
                  defects)
    if "interrogative_pairs" in data:
        _validate_interrogative_pairs(
            data["interrogative_pairs"], defects)
    if "licenser_frames" in data:
        _str_list(data["licenser_frames"], "licenser_frames",
                  defects)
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
        word_cut_check=data["word_cut_check"],
        conditional_markers=tuple(
            EmbeddingSurface(surface=e["surface"],
                             match=e["match"])
            for e in data.get("conditional_markers") or ()),
        modal_surfaces=tuple(
            EmbeddingSurface(surface=e["surface"],
                             match=e["match"])
            for e in data.get("modal_surfaces") or ()),
        report_verbs=tuple(data.get("report_verbs") or ()),
        only_particles=tuple(data.get("only_particles")
                             or ()),
        interrogative_pairs=tuple(
            (e["open"], e["close"])
            for e in data.get("interrogative_pairs") or ()),
        licenser_frames=tuple(data.get("licenser_frames")
                              or ()))


# ------------------------------------------------------------------
# Comparison normalization (the one pipeline every gate
# comparison runs)
# ------------------------------------------------------------------

#: Format characters the pipeline strips, as a closed list:
#: characters whose only effect is to make the same word
#: compare unequal (a soft hyphen inside a word, a zero-width
#: joiner, a byte-order mark). Closed by enumeration — a
#: character not listed is never silently dropped.
_INVISIBLE_STRIP = frozenset({
    "\u00ad",   # soft hyphen
    "\u200b",   # zero width space
    "\u200c",   # zero width non-joiner
    "\u200d",   # zero width joiner
    "\u2060",   # word joiner
    "\ufeff",   # zero width no-break space / BOM
})

#: The curly apostrophes fold to the ASCII apostrophe, so a
#: typographic quote tokenises exactly like a typed one.
_CURLY_APOSTROPHES = {"\u2018": "'", "\u2019": "'"}

_WS_RUN = re.compile(r"\s+")


def _jamo_compose(text: str, jamo_map: tuple[JamoForms, ...]) \
        -> str:
    """Apply a surface's compatibility-jamo patch: each
    maximal run of mapped characters is rewritten to
    conjoining jamo by syllable role, so the NFC step that
    follows composes real syllables. Within a run, a jamo
    takes its jongseong form when the jamo before it was a
    medial and the jamo after it is not a medial; a medial
    follows an initial; anything else takes the initial form.
    A role the table leaves null passes the character through
    unconverted — the run then stays uncomposed and the
    comparison fails closed."""
    if not jamo_map:
        return text
    by_source = {e.source: e for e in jamo_map}
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] not in by_source:
            out.append(text[i])
            i += 1
            continue
        j = i
        while j < n and text[j] in by_source:
            j += 1
        run = text[i:j]
        prev_medial = False
        for k, ch in enumerate(run):
            entry = by_source[ch]
            nxt = by_source[run[k + 1]] if k + 1 < len(run) \
                else None
            next_medial = nxt is not None \
                and nxt.jungseong is not None
            if entry.jungseong is not None \
                    and entry.choseong is None:
                # A vowel letter: the medial form, wherever
                # it lands (after an initial it composes; a
                # stray medial stays uncomposed and the
                # comparison fails closed).
                out.append(entry.jungseong)
                prev_medial = True
            elif prev_medial and not next_medial \
                    and entry.jongseong is not None:
                out.append(entry.jongseong)
                prev_medial = False
            elif entry.choseong is not None:
                out.append(entry.choseong)
                prev_medial = False
            elif entry.jongseong is not None:
                out.append(entry.jongseong)
                prev_medial = False
            else:
                out.append(ch)
                prev_medial = False
        i = j
    return "".join(out)


def comparison_norm(text: str, surface: Surface) -> str:
    """The normalized form every gate comparison uses, as a
    named six-step pipeline:

    1. strip the closed invisible-character list;
    2. map the curly apostrophes to the ASCII apostrophe;
    3. fold fullwidth ASCII variants (U+FF01–U+FF5E) to ASCII
       (the arithmetic block only — full NFKC stays refused:
       it would rewrite quantities like ½ into 1⁄2);
    4. apply the surface's declared closed expansions and
       its compatibility-jamo patch (positional composition);
    5. NFC-compose;
    6. fold case by the named fold, ``.lower()`` — casefold
       is deliberately not adopted (it merges Maße/Masse);
       the ß cost of the named fold is accepted and recorded.

    The whitespace-run collapse the gate has always applied
    (proposer.norm_ws) rides along, so existing ASCII
    behaviour is unchanged. Normalization applies to
    comparison copies only; stored quotes and spans stay
    verbatim."""
    t = "".join(ch for ch in text if ch not in _INVISIBLE_STRIP)
    t = "".join(_CURLY_APOSTROPHES.get(ch, ch) for ch in t)
    t = "".join(
        chr(ord(ch) - 0xFEE0) if 0xFF01 <= ord(ch) <= 0xFF5E
        else ch for ch in t)
    for source, expansion in surface.closed_expansions:
        t = t.replace(source, expansion)
    t = _jamo_compose(t, surface.compat_jamo_map)
    t = unicodedata.normalize("NFC", t)
    t = t.lower()
    return _WS_RUN.sub(" ", t).strip()


# ------------------------------------------------------------------
# Stem strategies (core-owned; the data is the pack's)
# ------------------------------------------------------------------


def strip_ending(token: str, entry: PredicateForm,
                 surface: Surface) -> str:
    """``suffix_strip``: remove the entry's longest declared
    ending the token carries, once. A protected form is never
    stripped."""
    if token in surface.protected_forms:
        return token
    best = ""
    for e in entry.affirmative_endings:
        if e and len(e) > len(best) and token.endswith(e) \
                and len(token) > len(e):
            best = e
    return token[:len(token) - len(best)] if best else token


def _coalesce(stem_j: str, ending_j: str,
              table: tuple[VowelCoalescence, ...]) -> str | None:
    """Vowel coalescence at a stem/ending junction, at the
    jamo level: when the (rewritten) stem ends in a vowel
    syllable and the ending opens with a vowel syllable, a
    declared (stem vowel, ending vowel) -> merged triple
    merges the two syllables — the merged syllable carries
    the stem syllable's onset, the ending syllable's final,
    and the merged vowel. Returns the merged jamo sequence,
    or None when the pair is not declared (no coalescence)."""
    if not table or not stem_j or not ending_j:
        return None
    # The stem's final syllable must be vowel-final: its last
    # jamo is a medial.
    if not (0x1160 <= ord(stem_j[-1]) <= 0x11A7):
        return None
    stem_vowel = stem_j[-1]
    # The ending's first syllable: optional choseong, then
    # its medial.
    idx = 0
    if 0x1100 <= ord(ending_j[0]) <= 0x115F:
        idx = 1
    if idx >= len(ending_j) \
            or not (0x1160 <= ord(ending_j[idx]) <= 0x11A7):
        return None
    ending_vowel = ending_j[idx]
    for c in table:
        if c.stem_vowel == stem_vowel \
                and c.ending_vowel == ending_vowel:
            return stem_j[:-1] + c.merged + ending_j[idx + 1:]
    return None


def derive_inflected_forms(stem: str, entry: PredicateForm,
                           surface: Surface) -> frozenset[str]:
    """The inflected surface forms a stem entry derives, for
    recognition by derivation (``stem_rewrite`` derives;
    recognition never strips an inflected token back and
    hopes). The set holds the citation stem and its plain
    ending attachments; a ``stem_rewrite`` entry additionally
    derives, per alternation class that claims the stem, the
    class rewrite joined to each trigger ending — with the
    class's ending-initial map applied and vowel coalescence
    applied where the surface's table declares the pair.

    Class membership is lexical, as declared: ``verbs`` and
    ``exceptions`` name stem forms (the form this function
    receives). A protected stem derives nothing but itself."""
    forms = {stem}
    if stem in surface.protected_forms:
        return frozenset(forms)
    for e in entry.affirmative_endings:
        forms.add(stem + e)
    if entry.stem_strategy != "stem_rewrite":
        return frozenset(forms)
    stem_j = unicodedata.normalize("NFD", stem)
    for a in entry.stem_alternations:
        if a.verbs and stem not in a.verbs:
            continue
        if stem in a.exceptions:
            continue
        if not a.stem_final \
                or not stem_j.endswith(a.stem_final):
            continue
        rewritten_j = stem_j[:len(stem_j) - len(a.stem_final)] \
            + a.stem_form
        initial_map = dict(a.ending_initial_map)
        for e in a.trigger_endings:
            ending_j = unicodedata.normalize("NFD", e)
            if initial_map and ending_j \
                    and ending_j[0] in initial_map:
                ending_j = initial_map[ending_j[0]] \
                    + ending_j[1:]
            merged = _coalesce(rewritten_j, ending_j,
                                entry.vowel_coalescence)
            joined = merged if merged is not None \
                else rewritten_j + ending_j
            forms.add(unicodedata.normalize("NFC", joined))
    return frozenset(forms)


def form_matches(stem: str, token: str, entry: PredicateForm,
                 surface: Surface) -> bool:
    """True when ``token`` is a form of ``stem`` under the
    entry's stem strategy: the citation form itself, a
    ``suffix_strip`` strip back to the stem, or a derived
    ``stem_rewrite`` form. A protected token matches only as
    itself — it is exempt from stripping and rewriting
    alike."""
    if token == stem:
        return True
    if token in surface.protected_forms:
        return False
    if entry.stem_strategy == "stem_rewrite":
        return token in derive_inflected_forms(stem, entry,
                                               surface)
    return strip_ending(token, entry, surface) == stem


# ------------------------------------------------------------------
# Language detection (mechanism core's; evidence the packs')
# ------------------------------------------------------------------


@dataclass(frozen=True)
class DetectionOutcome:
    """One detection's result: the language, the winner's
    absolute evidence, its margin over the runner-up, the
    signal volume the evidence rests on, and whether the
    language is the English default rather than a detection
    (the batch record's ``"defaulted"`` source)."""
    lang: str
    absolute_evidence: float
    margin: float
    volume: int
    defaulted: bool = False


#: Detection acceptance floors (core constants; measured
#: against the corpus tests/test_detection.py carries —
#: in-set documents at document and quote lengths, out-of-set
#: Latin documents that must default, boilerplate mixes).
#: The script stage accepts on share alone, but only for a
#: script that identifies its language (disjoint from every
#: other candidate's ranges and from the default surface's
#: shared script). The within-script
#: stage accepts only when the winner clears three floors
#: together: its absolute profile evidence, its margin over
#: the runner-up (the floor decreasing as volume grows — a
#: long document may win narrowly; a short quote must win
#: clearly), and its hint-word hit rate. The third condition
#: is the measurement's own finding: at equal volume a
#: sibling-language document (Portuguese scored against the
#: Spanish profile) can hold a wider margin than a genuine
#: boilerplate-mixed document of an installed language, so
#: no margin-only floor separates them — the winner's
#: function-word rate is the signal that does.
_SCRIPT_SHARE_FLOOR = 0.6
_MIN_SCRIPT_VOLUME = 8
_MIN_WITHIN_VOLUME = 5
_ABS_WITHIN_FLOOR = 0.25
_MARGIN_AT_MIN_VOLUME = 0.10
_HINT_FLOOR = 0.15
_DOC_PROFILE_LIMIT = 200


def trigram_profile(text: str, limit: int = _DOC_PROFILE_LIMIT) \
        -> list[str]:
    """The ranked character-trigram profile of text
    (Cavnar–Trenkle): trigrams by frequency, ties by first
    occurrence, over the detection fold (NFC, lower, whitespace
    runs collapsed). The same function generates a pack's
    declared profile from its training text and a document's
    profile at detection time, so the two are commensurable."""
    folded = _WS_RUN.sub(
        " ", unicodedata.normalize("NFC", text).lower()).strip()
    counts: dict[str, int] = {}
    order: dict[str, int] = {}
    for i in range(len(folded) - 2):
        g = folded[i:i + 3]
        if g not in counts:
            order[g] = len(order)
        counts[g] = counts.get(g, 0) + 1
    ranked = sorted(counts, key=lambda g: (-counts[g], order[g]))
    return ranked[:limit]


def _ranges_overlap(a: Surface, b: Surface) -> bool:
    for a_lo, a_hi, _ in a.detection.scripts:
        for b_lo, b_hi, _ in b.detection.scripts:
            if int(a_lo, 16) <= int(b_hi, 16) \
                    and int(b_lo, 16) <= int(a_hi, 16):
                return True
    return False


def _script_scores(text: str, surfaces: list[Surface]) \
        -> tuple[dict[str, float], int]:
    """Per-language weighted character counts over the
    surfaces' declared script ranges, and the signal volume
    (characters falling in at least one declared range)."""
    parsed = {
        s.lang: [(int(lo, 16), int(hi, 16), w)
                 for lo, hi, w in s.detection.scripts]
        for s in surfaces}
    scores = {s.lang: 0.0 for s in surfaces}
    counted = [False] * len(text)
    for i, ch in enumerate(text):
        cp = ord(ch)
        for s in surfaces:
            for lo, hi, w in parsed[s.lang]:
                if lo <= cp <= hi:
                    scores[s.lang] += w
                    counted[i] = True
                    break
    return scores, sum(counted)


def _margin_floor(volume: int) -> float:
    return _MARGIN_AT_MIN_VOLUME * (
        _MIN_WITHIN_VOLUME / max(volume, _MIN_WITHIN_VOLUME)) ** 0.5


def _detect_within(text: str, candidates: list[Surface]) \
        -> DetectionOutcome:
    """The within-script stage: profile scoring over the
    candidates that share a script. Acceptance requires the
    two-condition floor — absolute evidence and margin —
    over the minimum signal volume."""
    folded = unicodedata.normalize("NFC", text).lower()
    tokens = [seg for seg in _uax29_segments(
        _WS_RUN.sub(" ", folded).strip())
        if _is_word_segment(seg)]
    volume = len(tokens)
    default = DetectionOutcome("en", 0.0, 0.0, volume, True)
    if volume < _MIN_WITHIN_VOLUME:
        return default
    doc_profile = trigram_profile(text)
    if not doc_profile:
        return default
    scored: list[tuple[int, float, str, float]] = []
    for s in candidates:
        if not s.detection.profiles:
            continue
        rank = {g: i for i, g in enumerate(s.detection.profiles)}
        distance = sum(
            abs(i - rank.get(g, len(s.detection.profiles)))
            for i, g in enumerate(doc_profile))
        match = 1.0 - distance / (
            len(doc_profile) * len(s.detection.profiles))
        hints = set(s.detection.hint_words)
        hit = sum(1 for t in tokens if t in hints) / volume \
            if hints else 0.0
        scored.append((distance, -hit, s.lang, match))
    if not scored:
        return default
    scored.sort()
    best = scored[0]
    # Hint-word hit rate breaks exact distance ties.
    tied = [r for r in scored if r[0] == best[0]]
    if len(tied) > 1:
        tied.sort(key=lambda r: (r[1], r[2]))
        best = tied[0]
    absolute = best[3]
    margin = absolute - scored[1][3] if len(scored) > 1 \
        else absolute
    if absolute >= _ABS_WITHIN_FLOOR \
            and margin >= _margin_floor(volume) \
            and -best[1] >= _HINT_FLOOR:
        return DetectionOutcome(best[2], absolute, margin,
                                volume, False)
    return DetectionOutcome("en", absolute, margin, volume,
                            True)


def detect_language(text: str,
                    surfaces: list[Surface]) -> DetectionOutcome:
    """Detect a document's language against the candidate
    surfaces. Two classes, in order:

    - the script class: when exactly one candidate leads,
      its script ranges are disjoint from every other
      candidate's and from the default surface's, and it
      takes at least the share floor of the signal
      characters, the script decides (Hangul against a Latin
      field is near-determined). A leader on the default's
      shared script decides nothing here — exclusion of the
      disjoint candidates is not identification — and falls
      through to the within-script class;
    - the within-script class: Cavnar–Trenkle profile
      scoring over the candidates sharing the leading
      script, accepted only over the acceptance floors
      (absolute evidence, margin, hint rate).

    Below the floors the outcome is the English default,
    flagged ``defaulted`` — never a forced assignment. A
    language with no installed surface is never assigned."""
    default = DetectionOutcome("en", 0.0, 0.0, 0, True)
    if not surfaces or not text:
        return default
    folded = unicodedata.normalize("NFC", text)
    scores, svol = _script_scores(folded, surfaces)
    top = max(scores.values()) if scores else 0.0
    if top <= 0:
        return default
    leaders = [s for s in surfaces if scores[s.lang] == top]
    if len(leaders) == 1:
        lead = leaders[0]
        others = [s for s in surfaces if s is not lead]
        # The script class separates scripts from each
        # other: it has evidence only when another scripted
        # candidate exists to be ruled out. A lone candidate's
        # script is vacuously disjoint — a Latin document in
        # an English-only world still has to earn its
        # assignment in the within-script stage.
        #
        # The class is decisive only when the leading script
        # identifies the language: disjoint from every other
        # candidate's ranges AND from the default surface's.
        # The default's script is a shared script — Latin is
        # also the script of languages with no pack
        # (Portuguese, Dutch) — so a leader on it has excluded
        # the disjoint candidates without identifying
        # anything. Such a leader goes to the within-script
        # stage, whose floors decide between a detection and
        # the default, and script share is never written as
        # its evidence.
        default_surface = next(
            (s for s in surfaces if s.lang == "en"), ENGLISH)
        if any(o.detection.scripts for o in others) and all(
                not _ranges_overlap(lead, o) for o in others) \
                and not _ranges_overlap(lead, default_surface):
            share = top / svol if svol else 0.0
            runner = max((scores[s.lang] for s in others),
                         default=0.0)
            if share >= _SCRIPT_SHARE_FLOOR \
                    and svol >= _MIN_SCRIPT_VOLUME:
                return DetectionOutcome(
                    lead.lang, share,
                    share - (runner / svol if svol else 0.0),
                    svol, False)
    candidates = [s for s in surfaces
                  if scores[s.lang] > 0
                  and any(_ranges_overlap(s, lead)
                          for lead in leaders)]
    if not candidates:
        return default
    return _detect_within(folded, candidates)


@lru_cache(maxsize=8)
def _unique_chars(surfaces: tuple[Surface, ...]) \
        -> dict[str, frozenset[str]]:
    """The discriminator inventory of a candidate set: for
    each language, the characters attested for it alone —
    present in its script ranges, its profile trigrams, or
    its hint words, and in no other candidate's. Computed
    from the surfaces (never declared), cached per candidate
    set: the per-pair path consults it per candidate."""
    char_sets: dict[str, set[str]] = {}
    range_sets: dict[str, set[int]] = {}
    for s in surfaces:
        chars: set[str] = set()
        for g in s.detection.profiles:
            chars |= set(g)
        for w in s.detection.hint_words:
            chars |= set(w)
        char_sets[s.lang] = chars
        cps: set[int] = set()
        for lo, hi, _ in s.detection.scripts:
            cps |= set(range(int(lo, 16), int(hi, 16) + 1))
        range_sets[s.lang] = cps
    out: dict[str, frozenset[str]] = {}
    for s in surfaces:
        chars = set(char_sets[s.lang])
        cps = set(range_sets[s.lang])
        for o in surfaces:
            if o is not s:
                chars -= char_sets[o.lang]
                cps -= range_sets[o.lang]
        out[s.lang] = frozenset(chars | {chr(cp) for cp in cps})
    return out


def _discriminator_languages(quote: str,
                             surfaces: list[Surface]) \
        -> set[str]:
    """The signal-bearing rule's evidence over one quote:
    the languages a remaining token singles out — a token
    that is exactly one candidate's hint word, or carries a
    character attested for exactly one candidate (in its
    script ranges, its profile trigrams, or its hint words;
    the discriminator inventory is computed from the frozen
    surfaces, never declared). Non-evidence tokens — tokens
    with no letter, and proper-noun-shaped tokens (capitalized,
    not quote-initial, no candidate's hint word) — are removed
    before the scan, so a name identical across languages
    cannot carry the decision.

    The no-letter removal is the numeral/unit rule, and it
    is mechanism, not data: a numeral or a unit symbol is
    the same in every language that uses the script, so it
    singles out none — whatever a candidate's profile or
    script ranges happen to declare. The scan therefore
    drops letter-less tokens outright and consults letter
    characters only, so the property holds even against a
    profile that contains digit trigrams or a script range
    that covers the digits."""
    if len(surfaces) < 2:
        return set()
    hint_sets = {s.lang: set(s.detection.hint_words)
                 for s in surfaces}
    all_hints: set[str] = set()
    for hs in hint_sets.values():
        all_hints |= hs
    unique_chars = _unique_chars(tuple(surfaces))
    folded = unicodedata.normalize("NFC", quote)
    found: set[str] = set()
    first = True
    for seg in _uax29_segments(folded):
        if not _is_word_segment(seg):
            continue
        if not any(ch.isalpha() for ch in seg):
            # A numeral or unit token: removed before the
            # scan, like every non-evidence token — it does
            # not even take the quote-initial slot.
            continue
        is_first = first
        first = False
        low = seg.lower()
        if not is_first and seg[:1].isupper() \
                and low not in all_hints:
            continue
        for lang, hs in hint_sets.items():
            if low in hs and all(
                    low not in hint_sets[o]
                    for o in hint_sets if o != lang):
                found.add(lang)
        for ch in seg:
            if not ch.isalpha():
                continue
            for lang, chars in unique_chars.items():
                if ch in chars:
                    found.add(lang)
    return found


def surface_for_pair(quote: str, doc_lang: str,
                     surfaces: dict[str, Surface]) -> Surface:
    """The surface one (relation, quote) pair is judged
    under, chosen from the run's resolved surfaces:

    1. the quote's own script, when it is dominant and
       disjoint (the script class of detection);
    2. the signal-bearing rule: a quote whose remaining
       tokens single out exactly one installed language, or
       that clears the detection floors on its own, is judged
       under that language — an embedded foreign quotation
       inside a document is judged by the words that carry
       evidence, not by the document around it;
    3. the document's recorded language;
    4. the English default."""
    en = surfaces.get("en", ENGLISH)
    if not surfaces:
        return en
    if len(surfaces) == 1:
        return next(iter(surfaces.values()))
    candidates = list(surfaces.values())
    folded = unicodedata.normalize("NFC", quote)
    scores, svol = _script_scores(folded, candidates)
    top = max(scores.values()) if scores else 0.0
    if top > 0:
        leaders = [s for s in candidates
                   if scores[s.lang] == top]
        if len(leaders) == 1:
            lead = leaders[0]
            others = [s for s in candidates if s is not lead]
            if any(o.detection.scripts for o in others) \
                    and all(not _ranges_overlap(lead, o)
                            for o in others) \
                    and svol >= _MIN_SCRIPT_VOLUME \
                    and top / svol >= _SCRIPT_SHARE_FLOOR:
                return lead
    singled = _discriminator_languages(quote, candidates)
    if len(singled) == 1:
        return surfaces[next(iter(singled))]
    outcome = detect_language(quote, candidates)
    if not outcome.defaulted and outcome.lang in surfaces:
        return surfaces[outcome.lang]
    if doc_lang in surfaces:
        return surfaces[doc_lang]
    return en


# ------------------------------------------------------------------
# The default surface: English, from the lang-en pack's data
# ------------------------------------------------------------------

#: The package-internal copy of the lang-en surface artefact.
#: The canonical copy is packs/lang/lang-en/language_surface.json;
#: a test pins the two byte-identical.
ENGLISH_RESOURCE = "lang_en_surface.json"

#: The pack the internal copy belongs to (its manifest is the
#: identity record; a test pins this version against it).
ENGLISH_PACK_ID = "lang-en"
ENGLISH_PACK_VERSION = "0.3.0"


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
