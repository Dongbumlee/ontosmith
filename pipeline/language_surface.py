"""Language data machinery shared by the format-2 layer.

The format-2 judgement layer (pipeline/format2_surface.py,
pipeline/template_core.py) stands on a small set of
language-data primitives that are core mechanism over
pack-declared data. They live here:

- the shared value types: ``DetectionData`` (a surface's
  declared detection evidence: script ranges, hint words,
  trigram profile) and ``JamoForms`` (one compatibility-jamo
  patch entry);
- the token-strategy registry: the strategy names a pack
  may declare (``ascii_apostrophe_runs``,
  ``unicode_word_runs``, ``substring``) — a pack names a
  strategy; it never ships a pattern;
- UAX #29 word segmentation (the segmenter the word-run
  strategies tokenise with), implemented against the
  interpreter's unicodedata database;
- the fail-closed artefact-validation helpers the format-2
  loader checks declared data with (key sets, folded-form
  checks, and the detection / jamo-map validators);
- compatibility-jamo composition, the positional rewrite
  that lets the NFC step compose real syllables from
  compatibility or halfwidth jamo;
- language detection (``detect_language``): the mechanism
  is core's, the evidence (script ranges, hint words,
  trigram profiles) is each surface's declared data, and
  the acceptance floors are core constants measured
  against the detection corpus the test suite carries.
  The detection functions read only ``lang`` and
  ``detection`` from each surface value.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# ------------------------------------------------------------------
# Value types (the artefact's resolved form)
# ------------------------------------------------------------------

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


# ------------------------------------------------------------------
# Token strategies (core-owned mechanism; a pack names one)
# ------------------------------------------------------------------

ASCII_APOSTROPHE_RUNS = "ascii_apostrophe_runs"
UNICODE_WORD_RUNS = "unicode_word_runs"
SUBSTRING = "substring"

#: The word-run strategy names. ``substring`` is registered
#: separately: the format-2 loader accepts it beside these
#: two (a spaceless script's strategy), and the template
#: core branches on it by name.
_KNOWN_STRATEGIES = (ASCII_APOSTROPHE_RUNS, UNICODE_WORD_RUNS)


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
# is approximated by the symbol ranges (it feeds only WB3c).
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
# Artefact validation helpers (fail-closed, structural)
# ------------------------------------------------------------------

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


# ------------------------------------------------------------------
# Compatibility-jamo composition
# ------------------------------------------------------------------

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


def _ranges_overlap(a, b) -> bool:
    for a_lo, a_hi, _ in a.detection.scripts:
        for b_lo, b_hi, _ in b.detection.scripts:
            if int(a_lo, 16) <= int(b_hi, 16) \
                    and int(b_lo, 16) <= int(a_hi, 16):
                return True
    return False


def _script_scores(text: str, surfaces: list) \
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


def _detect_within(text: str, candidates: list) \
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
                    surfaces: list) -> DetectionOutcome:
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
        # The default surface is the candidate set's own
        # English member (resolution always installs one);
        # a hand-built set without one has no default to be
        # disjoint from, and the check passes vacuously.
        default_surface = next(
            (s for s in surfaces if s.lang == "en"), None)
        if any(o.detection.scripts for o in others) and all(
                not _ranges_overlap(lead, o) for o in others) \
                and (default_surface is None
                     or not _ranges_overlap(lead,
                                            default_surface)):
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

