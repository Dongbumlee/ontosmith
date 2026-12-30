"""The format-2 template core: clause templates, zones, nesting.

A clause template is declared pack data — a named zone
structure (``pipeline/format2_surface.py``) — and this module
is the one generic engine that consumes declarations. It
never branches on a template's family: families group
templates for the audit sheet, and instantiation, scope, and
binding are stated over zones and roles alone.

The instance unit is the sentence. A sentence instantiates
as one root instance; its coordinated clauses are segments of
that one instance, not sibling instances. A declared boundary
marker (complementiser, quotative, report verb, conditional
marker, adnominal ending) does two things the carve keeps
separate (§3.1): it *identifies* an environment extent — a
verdict-level fact, established by the marker's presence
under its declaration's gate — and it opens a *nested*
instance inside a zone of its parent, a geometry-level fact.
A carved span stands as a block in its level only if it is
admitted (§3.3): an embedding span where its interior
instantiates at all, an adnominal span only where at least
one of its instances is structurally unsaturated — the kind's
whole being is the open role its head saturates. A span that
does not stand leaves its level standing in its place; an
embedding kind's extent is recorded regardless, and refuses
at the verdict the candidate whose own material stands in it
(§3.4). What may cross an instance boundary is fixed by the
kind of the boundary that opened the instance: scope —
negation, subject inheritance and recovery, concord
government — crosses no boundary of any kind, and naming
crosses only as the adnominal kind's saturation declares;
an undeclared crossing is a defect. The environment that
excludes an embedded proposition is a property of the nested
instance, declared on the boundary marker that opened it.
Modality is not a boundary kind: a modal construction over
the predicate complex (§3.3) modalises the clause whose own
anchor carries its lemma, and the unmodalised candidate is
refused by conversion in that clause's own instance.

Instantiation assigns a sentence's tokens to a template's
zones left to right, per the zone sequence:

- the anchor zone holds exactly one token, the anchor
  candidate; a candidate segmentation stands only when, after
  licensed narrowing, that token still carries a surviving
  finite VERB/AUX reading. Finite readings on tokens in other
  zones do not compete for the anchor. Zero surviving
  candidates — or an anchor zone whose declared constituent
  position the pre-anchor material does not meet — leaves the
  clause uninstantiated, and an uninstantiated clause does
  not attest;
- the predicate-remainder zone, when declared, collects the
  instance's non-finite predicate material on its side of the
  anchor: tokens carrying a non-finite VERB/AUX reading (or a
  PART reading) and no NOUN/PROPN reading, outside any
  noun-phrase span — where the remainder precedes the anchor
  (the verb-final bracket), only the run adjacent to the
  anchor is taken, because that is where the bracket puts it;
- every other zone takes contiguous constituents in order: a
  noun-phrase span or a single token each, the last zone of a
  gap taking what remains. A zone with the ``subject`` role
  takes only a noun-phrase-shaped constituent (a determiner-
  led span, or a token carrying a NOUN/PROPN/PRON reading) —
  anything else leaves it empty rather than letting a
  non-argument token pose as the subject.

A noun-phrase span inside a zone starts at a token carrying a
DET reading and continues while a crossed token keeps a
reading that can continue it (DET/ADJ/NOUN/PROPN/NUM): a
crossed token ends the span only when *no* surviving reading
of it continues the span, never because one of its readings
is verbal.

The verdict vocabulary is the legacy mechanism's —
``attested`` / ``unattested`` / ``refused`` — and a verdict
carries its derivation: the template that judged, the effects
that fired, and the narrowing steps that licensed them.
Sentence segmentation uses the terminators ``.``, ``?``,
``!`` until a pack declares its own boundary data at
migration; segmentation is not a polarity premise.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace

from . import format2_surface as f2
from . import language_surface as _ls
from .format2_surface import Format2Surface, Template
from .reading_model import (
    BundleIncompatibilityConstraint,
    Constraint,
    NarrowingStep,
    Reading,
    ZoneMembershipConstraint,
    narrow_reading_zones,
)

ATTESTED = "attested"
UNATTESTED = "unattested"
REFUSED = "refused"

_FINITE = {"VerbForm": "Fin"}
_SUBJ = {"Mood": "Subj"}
_IND = {"Mood": "Ind"}
_PART = {"VerbForm": "Part"}
_NONFINITE = ({"VerbForm": "Inf"}, {"VerbForm": "Part"})
_ANCHOR_CATEGORIES = ("VERB", "AUX")
_NP_CONTINUATION = ("DET", "ADJ", "NOUN", "PROPN", "NUM")
_NP_HEAD = ("NOUN", "PROPN")
_SUBJECT_FEATURES = ("Person", "Number")

_SENTENCE_SPLIT = re.compile(r"(?<=[.?!])\s+|(?<=[.?!])(?=\()|;\s*")


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def _sentences(text: str, boundaries: str = "") -> list[str]:
    """The sentences of one excerpt. A surface that declares
    no ``sentence_boundaries`` gets the standing rule,
    unchanged. A declaring surface gets the declared
    semantics, stated in full: the split happens immediately
    after a declared terminator character, the terminator
    stays at the end of the sentence it closes, and no
    whitespace is required after it. (The format-1 surface
    field of the same name carries a different meaning —
    that pipeline consumes its boundary characters — and
    none of it is imported here.)"""
    if not boundaries:
        return [part.strip()
                for part in _SENTENCE_SPLIT.split(text)
                if part.strip()]
    parts = []
    start = 0
    for i, ch in enumerate(text):
        if ch in boundaries:
            parts.append(text[start:i + 1])
            start = i + 1
    if start < len(text):
        parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def _sentence_tokens(surface: Format2Surface,
                     sentence: str) -> list[str]:
    """The token stream of one sentence: word segments, plus
    the comma — a declared boundary signal the nested-span
    rule reads — plus any further non-word segments the
    surface declares as token material (a question mark,
    where the pack declares it: the carrier of interrogative
    force). Other punctuation is not token material."""
    if surface.token_strategy == _ls.SUBSTRING:
        return _substring_segment(surface, sentence)[0]
    folded = unicodedata.normalize("NFC", sentence)
    out: list[str] = []
    for seg in _ls._uax29_segments(folded):
        if seg in surface.comma_signals:
            out.append(seg)
        elif seg in surface.token_material:
            out.append(seg)
        elif _ls._is_word_segment(seg) and any(
                ch.isalnum() for ch in seg):
            # The token stream is a comparison copy: the
            # pack's declared closed expansions apply here,
            # as they do in the reading lookup, and so does
            # its compatibility-jamo patch — the composed
            # syllable is the token the readings name.
            for source, expansion in surface.closed_expansions:
                seg = seg.replace(source, expansion)
            if surface.compat_jamo_map:
                seg = unicodedata.normalize(
                    "NFC", _ls._jamo_compose(
                        seg, surface.compat_jamo_map))
            out.append(seg)
    return out


# ------------------------------------------------------------------
# Substring segmentation — the token stream of a surface
# declaring the ``substring`` strategy
# ------------------------------------------------------------------
#
# The contract (ZH-PACK-DESIGN §2.2): the folded sentence is
# covered by declared forms as much as possible, in as few
# tokens as possible, longest forms first. Formally the
# winning segmentation minimises, in order, (1) the number
# of uncovered word characters, (2) the number of tokens,
# and (3) is the lexicographically largest token-length
# sequence among the survivors — a total order, so the
# winner is unique by construction and no frequency,
# probability or context enters anywhere. Characters that
# are neither word characters nor declared token material
# are not tokens and are not uncovered mass either: they
# leave the stream and both sides of the census fraction.
# Uncovered word characters stay in the stream as maximal
# runs with empty reading sets, so unreadable content
# blocks judgement at its address instead of dropping.

def _substring_segment(surface: Format2Surface,
                       sentence: str):
    """Segment one sentence under the substring strategy.
    Returns ``(tokens, tie_positions)``: the token stream,
    and the character positions where the winner was decided
    by the length-sequence rule over an equally optimal
    rival — the boundary-tie exposure the census counts."""
    by_first = surface.substring_by_first
    singletons = surface.substring_singletons
    s = f2.apply_expansions_single_pass(
        surface.closed_expansions,
        unicodedata.normalize("NFC", sentence))
    n = len(s)

    # Suffix DP over (position, in_run). A state's value is
    # (uncovered, tokens, length_sequence, step). For an
    # in_run state the sequence's first entry is the run's
    # continuation length from this position, so sequences
    # compare exactly at every state; a run's token is
    # counted where the run starts.
    def compose(i, run, step):
        kind = step[0]
        if kind == "form":
            length = step[1]
            u, t, seq, _ = best[i + length][0]
            if run:
                return (u, t + 1, (0, length, *seq))
            return (u, t + 1, (length, *seq))
        if kind == "drop":
            u, t, seq, _ = best[i + 1][0]
            if run:
                return (u, t, (0, *seq))
            return (u, t, seq)
        # "skip": one uncovered word character.
        u, t, seq, _ = best[i + 1][1]
        return (u + 1, t if run else t + 1,
                (seq[0] + 1, *seq[1:]))

    def steps_at(i, run):
        ch = s[i]
        matched = [form for form in by_first.get(ch, ())
                   if s.startswith(form, i)]
        for form in matched:
            yield ("form", len(form))
        if not ch.isalnum() and ch not in singletons:
            # A declared form made only of non-word
            # characters could never win against dropping
            # its characters one by one (equal coverage,
            # fewer tokens), so where such a form matches,
            # the drop step is not offered: a declaration
            # the stream can never realise would be silently
            # nullified. Word-bearing forms need no such
            # guard — coverage and the length sequence
            # already let them win their spans.
            if not any(not any(c.isalnum() for c in form)
                       for form in matched):
                yield ("drop",)
        if ch.isalnum():
            yield ("skip",)

    def better(a, b):
        # (uncovered, tokens) minimised, then the length
        # sequence maximised. Sequences compared here always
        # have equal length when the first two tie (equal
        # token counts), so the lexicographic comparison is
        # the total order the contract names.
        if a[:2] != b[:2]:
            return a if a[:2] < b[:2] else b
        return a if a[2] >= b[2] else b

    best = [[None, None] for _ in range(n + 1)]
    best[n][0] = (0, 0, (), None)
    best[n][1] = (0, 0, (0,), None)
    for i in range(n - 1, -1, -1):
        for run in (0, 1):
            winner = None
            for step in steps_at(i, run):
                cand = (*compose(i, run, step), step)
                winner = cand if winner is None \
                    else better(winner, cand)
            best[i][run] = winner

    tokens: list[str] = []
    ties: list[int] = []
    run_chars: list[str] = []
    i, run = 0, 0
    while i < n:
        _, _, win_seq, step = best[i][run]
        for alt in steps_at(i, run):
            if alt == step:
                continue
            cand = compose(i, run, alt)
            if cand[:2] == best[i][run][:2] \
                    and cand[2] != win_seq:
                ties.append(i)
                break
        kind = step[0]
        if kind == "form":
            if run_chars:
                tokens.append("".join(run_chars))
                run_chars = []
            tokens.append(s[i:i + step[1]])
            i += step[1]
            run = 0
        elif kind == "drop":
            if run_chars:
                tokens.append("".join(run_chars))
                run_chars = []
            i += 1
            run = 0
        else:
            run_chars.append(s[i])
            i += 1
            run = 1
    if run_chars:
        tokens.append("".join(run_chars))
    return tokens, ties


def _sentence_tokens_detailed(surface: Format2Surface,
                              sentence: str):
    """``_sentence_tokens`` with the substring strategy's
    boundary-tie positions; word-run surfaces report no
    ties."""
    if surface.token_strategy == _ls.SUBSTRING:
        return _substring_segment(surface, sentence)
    return _sentence_tokens(surface, sentence), []


# ------------------------------------------------------------------
# Value types
# ------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """One candidate proposition: endpoint texts, the
    relation's lemma, and — where the pack declares them —
    the endpoints' lemmas. An endpoint with no lemma (given
    or derivable from its own readings) is named by the
    citation-form path alone.

    The relation side may itself carry a declared shape:
    ``relation_negation`` names the negation the relation
    text requests ("determiner" — the negated-determiner
    proposition; "sentence" — the predicate-complex
    negation), ``relation_negator`` names the lemma of the
    negator the relation text carries, when it carries one
    (two negators of one kind are different propositions —
    a plain negation and an inability negation — and a
    clause stating the one does not state the other), and
    ``relation_particle`` names a separable
    predicate complex by the lemma its stranded particle
    carries, the stem standing in ``relation``. A candidate
    is attested only by a clause stating the proposition
    *as requested*: the same machinery judges the request
    side (§1.5)."""

    subject: str
    relation: str
    object_: str
    subject_lemma: str | None = None
    object_lemma: str | None = None
    relation_negation: str | None = None
    relation_particle: str | None = None
    relation_negator: str | None = None


@dataclass(frozen=True)
class TemplateVerdict:
    status: str                    # ATTESTED | UNATTESTED | REFUSED
    template_id: str | None
    effects: tuple[str, ...]
    steps: tuple[NarrowingStep, ...]


@dataclass(frozen=True)
class TokenItem:
    text: str
    index: int                     # position in the sentence
    readings: frozenset[Reading]
    form_bundle: frozenset | None = None
    # The feature bundle the pack's declared data assigns
    # to the affixes closing this token's form (see
    # _form_bundle): the token's Case/Role evidence where
    # the pack draws no reading for it.
    affix_bundle: frozenset | None = None
    # The feature bundle the pack's declared data assigns
    # to this token's own form as a declared affix form,
    # where the form is one: a postposition standing as
    # its own token carries its declared features itself.

    @property
    def folded(self) -> str:
        return _fold(self.text)


@dataclass(frozen=True)
class Extent:
    """An embedding boundary's identified environment
    extent (§3.1): the marker and the tokens its span
    covers, in sentence order. Identification is a
    verdict-level act over the extent, independent of
    whether the span stands as a block in any itemisation:
    an extent whose span yields no instance is unjudged,
    and refuses the candidate whose own material stands
    in it. Extents are recorded where a span is not
    admitted, and promoted through every level that
    contains them, so the verdict enumerates an extent
    wherever its material stands."""

    boundary: f2.BoundaryDeclaration
    marker: TokenItem
    tokens: tuple[TokenItem, ...]


@dataclass(frozen=True)
class NestedSpan:
    """A boundary marker's span inside a parent instance:
    the marker, the tokens it governs, and the span's own
    instantiations (empty when the span cannot be
    instantiated — identification failure, which refuses).
    ``items`` is the span's own level: the items carved
    from its tokens, retained beside the instances built
    from them — a block carved in the span that no instance
    absorbed still stands in this level, so the verdict can
    enumerate it with the level's context. ``extents`` is
    the same level's recorded extents: the environments
    identified inside the span whose spans were not
    admitted there, promoted to the verdict through the
    span that contains them. ``inert`` is the set of token
    indices returned into the span's own level by spans
    dissolved inside it (§3.3, amended)."""

    boundary: f2.BoundaryDeclaration
    marker: TokenItem
    tokens: tuple[TokenItem, ...]
    instances: tuple[Instance, ...]
    items: tuple[Item, ...] = ()
    extents: tuple[Extent, ...] = ()
    inert: frozenset[int] = frozenset()

    @property
    def start(self) -> int:
        # A span whose material precedes its marker (an
        # adnominal ending's clause) starts at its first
        # token, not at the marker; a span that follows its
        # marker starts at the marker, as it always has.
        if self.tokens and self.tokens[0].index \
                < self.marker.index:
            return self.tokens[0].index
        return self.marker.index

    @property
    def end(self) -> int:
        return self.tokens[-1].index if self.tokens \
            else self.marker.index


@dataclass(frozen=True)
class BlockItem:
    span: NestedSpan


Item = TokenItem | BlockItem


@dataclass(frozen=True)
class Instance:
    """One instantiated clause: a template, its zones (item
    tuples in template order — which is sentence order, as
    the zones partition the item sequence), and the
    narrowing steps its derivation cites. ``inert`` is the
    set of token indices standing in this instance's level
    that were returned to it by a dissolved span (§3.3,
    amended): they stand in the level — their readings
    narrow, spans carved inside them stand — but they are
    role-inert there: they fill no role of this instance
    and name no endpoint for it."""

    template: Template
    zones: tuple[tuple[str, tuple[Item, ...]], ...]
    steps: tuple[NarrowingStep, ...]
    inert: frozenset[int] = frozenset()

    def zone_items(self, zone_id: str) -> tuple[Item, ...]:
        for zid, items in self.zones:
            if zid == zone_id:
                return items
        return ()

    def zone_tokens(self, zone_id: str) -> tuple[TokenItem, ...]:
        return tuple(it for it in self.zone_items(zone_id)
                     if isinstance(it, TokenItem))

    def tokens(self) -> tuple[TokenItem, ...]:
        """Every token item of the instance, in order. Nested
        spans' tokens are not the parent's tokens: they stand
        in the parent only as blocks."""
        return tuple(it for _zid, items in self.zones
                     for it in items
                     if isinstance(it, TokenItem))

    def blocks(self) -> tuple[NestedSpan, ...]:
        return tuple(it.span for _zid, items in self.zones
                     for it in items
                     if isinstance(it, BlockItem))


# ------------------------------------------------------------------
# Endpoint naming — the single rule
# ------------------------------------------------------------------


def endpoint_lemmas(surface: Format2Surface, text: str,
                    lemma: str | None) -> frozenset[str]:
    """The endpoint token's declared lemma set: the given
    lemma, or the nominal lemmas of the endpoint text's own
    readings. Empty when the endpoint has no lemma path — a
    proper noun, or a stem the pack does not declare."""
    if lemma is not None:
        return frozenset({lemma})
    return frozenset(
        r.lemma for r in f2.readings_for_token(surface, text)
        if r.category in _NP_HEAD)


def _declared_affixes(surface: Format2Surface) -> frozenset[str]:
    """The pack's declared affix/particle forms: its
    affix-chain slot members. The citation-form path's
    remainder must be one of these — the remainder is data,
    or the token does not name."""
    return frozenset(
        member.form
        for chain in surface.affix_chains
        for slot in chain.slots
        for member in slot.members if member.form)


_AFFIX_INVENTORY: dict[int, tuple[Format2Surface,
                                  dict[str, frozenset],
                                  tuple[str, ...]]] = {}


_ADP_CHANNEL: dict[int, tuple[Format2Surface, bool]] = {}


def _surface_reads_adpositions(surface: Format2Surface) -> bool:
    """Whether the surface declares any adposition
    reading — whether §3.2's adposition half is a live
    read for this pack at all. A pack that declares no
    adposition reading has no adposition governance to
    read, and none to fail to exclude: the half is
    vacuous for it, and its namings are decided by the
    halves that do read them (feature, follow)."""
    key = id(surface)
    hit = _ADP_CHANNEL.get(key)
    if hit is not None and hit[0] is surface:
        return hit[1]
    out = any(r.category == "ADP"
              for rs in surface.readings_by_form.values()
              for r in rs)
    _ADP_CHANNEL[key] = (surface, out)
    return out


def _affix_inventory(surface: Format2Surface) \
        -> tuple[dict[str, frozenset], tuple[str, ...]]:
    """The pack's declared nominal-affix evidence: every
    form the nominal chains declare, with the union of the
    features the chain data assigns it, and the forms
    longest first. The inventory is the nominal paradigm's
    — a verb chain's endings are not a nominal token's
    closing affixes."""
    key = id(surface)
    hit = _AFFIX_INVENTORY.get(key)
    if hit is not None and hit[0] is surface:
        return hit[1], hit[2]
    bundles: dict[str, set] = {}
    for chain in surface.affix_chains:
        if chain.category not in _NP_HEAD:
            continue
        for slot in chain.slots:
            for member in slot.members:
                if member.form:
                    bundles.setdefault(
                        _fold(member.form), set()).update(
                        member.features)
    out = {form: frozenset(feats)
           for form, feats in bundles.items()}
    forms = tuple(sorted(out, key=len, reverse=True))
    _AFFIX_INVENTORY[key] = (surface, out, forms)
    return out, forms


def _form_bundle(surface: Format2Surface,
                 folded: str) -> frozenset | None:
    """The feature bundle the pack's declared data assigns
    to the affixes closing a token's form: the maximal
    decomposition of the form's tail into declared nominal
    affixes, outermost first, carrying the features the
    chain data assigns them — the same inventory the
    citation-form path's remainder test trusts.

    The decomposition is admitted only where it is
    generation-independent. Every reading the pack draws
    carries at most one Case value, so a decomposition
    composing two Case values is extra-generative: it has
    either eaten into the stem (a stem-final syllable that
    spells a particle) or composed a genuine stack the
    pack's generation does not draw. In either case only
    the outermost affix — the form's surface closure — is
    evidence, and the bundle falls back to it alone."""
    bundles, forms = _affix_inventory(surface)
    if not bundles:
        return None
    rest = folded
    feats: set = set()
    first: str | None = None
    while True:
        hit = next((f for f in forms
                    if len(rest) > len(f)
                    and rest.endswith(f)), None)
        if hit is None:
            break
        if first is None:
            first = hit
        feats.update(bundles[hit])
        rest = rest[: -len(hit)]
    if first is None:
        return None
    cases = {v for k, v in feats if k == "Case"}
    return frozenset(feats) if len(cases) <= 1 \
        else bundles[first]


def _token_item(surface: Format2Surface, text: str,
                index: int,
                readings: frozenset[Reading]) -> TokenItem:
    """A token item with its form evidence resolved at
    tokenisation: the bundle of the declared affixes
    closing its form, and the features its own form
    carries as a declared affix form."""
    bundles, _forms = _affix_inventory(surface)
    folded = _fold(text)
    return TokenItem(text, index, readings,
                     _form_bundle(surface, folded),
                     bundles.get(folded))


def _token_form_bundle(tok: TokenItem) -> frozenset | None:
    """The token's form evidence. A token carrying readings
    is evidenced by its readings; the bundle of the
    declared affixes closing its form is the evidence
    only of a token the pack does not read."""
    if tok.readings:
        return None
    return tok.form_bundle


def _bundle_governed(bundle: frozenset) -> bool:
    """The _reading_governed predicate over a form bundle:
    an oblique case or a governed role among the bundle's
    features."""
    return any((k == "Case" and v != "Nom")
               or (k == "Role" and v != "Topic")
               for k, v in bundle)


def _bundle_closing(bundle: frozenset) -> bool:
    """The _phrase_closing predicate over a form bundle:
    a case other than the genitive, or any role."""
    return any(k == "Role" or (k == "Case" and v != "Gen")
               for k, v in bundle)


def _token_closing_ev(tok: TokenItem) -> bool:
    """Whether the token closes the bare phrase it stands
    in, read off its drawn evidence: a closing reading, or
    a closing declared affix on its form."""
    if _phrase_closing(tok.readings):
        return True
    bundle = _token_form_bundle(tok)
    return bundle is not None and _bundle_closing(bundle)


def _bare_affix_governed(tok: TokenItem) -> bool:
    """Whether the token is a bare declared affix form
    whose declared features govern — a postposition
    standing as its own token, as tokenisation leaves it
    after punctuation."""
    if tok.readings:
        return False
    return tok.affix_bundle is not None \
        and _bundle_governed(tok.affix_bundle)


def token_names_endpoint(surface: Format2Surface,
                         token: TokenItem,
                         endpoint_text: str,
                         lemmas: frozenset[str]) -> bool:
    """The one naming rule. A token names an endpoint token
    when either path fires:

    1. lemma path — one of the token's surviving readings
       has a lemma in the endpoint's lemma set;
    2. citation-form path — the endpoint has no lemma path,
       and the token's folded form equals the endpoint's
       folded citation form, or begins with it and the
       remainder is a declared affix/particle form of the
       pack.

    Substring containment names nothing: a token that merely
    contains the endpoint string does not name it."""
    if lemmas:
        return any(r.lemma in lemmas for r in token.readings)
    citation = _fold(endpoint_text)
    if not citation:
        return False
    folded = token.folded
    if folded == citation:
        return True
    if folded.startswith(citation):
        remainder = folded[len(citation):]
        return remainder in _declared_affixes(surface)
    return False


def _run_citation(surface: Format2Surface,
                  endpoint_text: str) -> str:
    """The endpoint's citation form in run space: the
    endpoint text read as the token stream's space is
    built — its word segments in order, with separators
    and other non-token material dropped — each segment
    in its standing folded form. The pack's declared
    expansions and jamo patch are not applied here: they
    are the stream's read of text into the pack's space,
    and the endpoint already stands in that space, as
    the standing citation-form rule has always read it.
    Applying them to the endpoint a second time would
    rewrite the very forms the pack's protection data
    holds apart. An endpoint with no word segment has
    no citation form here and names nothing."""
    if surface.token_strategy == _ls.SUBSTRING:
        singletons = surface.substring_singletons
        return "".join(
            ch for ch in _fold(endpoint_text)
            if ch.isalnum() or ch in singletons)
    parts = []
    for seg in _ls._uax29_segments(
            unicodedata.normalize("NFC", endpoint_text)):
        if seg in surface.comma_signals \
                or seg in surface.token_material \
                or (_ls._is_word_segment(seg) and any(
                    ch.isalnum() for ch in seg)):
            parts.append(_fold(seg))
    return "".join(parts)


def run_names_endpoint(surface: Format2Surface,
                       tokens, end: int,
                       endpoint_text: str,
                       lemmas: frozenset[str]) -> bool:
    """Whether a run of consecutive tokens ending at
    ``tokens[end]`` names the endpoint — the citation-form
    path of the one naming rule, generalised from a single
    token to a run. The endpoint has no lemma path; the
    run's folded forms, concatenated in order, begin with
    the endpoint's folded citation form, and the excess
    stands inside the run's last token only, as nothing
    or as one declared affix/particle form of the pack.

    Token-boundary alignment is the substance: the run is
    consecutive tokens of the text, so an endpoint string
    standing inside a larger token names nothing, exactly
    as the single-token rule has always held — and a run
    of one token is that rule unchanged. The lemma path
    is not generalised: an endpoint with a lemma set is
    named by a single token's readings, as before. The
    rule's inputs are only what every surface already
    declares — its token stream, its folding, its affix
    inventory; no pack declares a switch for it, and no
    threshold, ratio or score stands anywhere in it."""
    if lemmas:
        return token_names_endpoint(surface, tokens[end],
                                    endpoint_text, lemmas)
    citation = _run_citation(surface, endpoint_text)
    if not citation:
        return False
    affixes = _declared_affixes(surface)
    last = tokens[end].folded
    joined = last
    head = 0
    start = end
    while True:
        if joined.startswith(citation) \
                and head <= len(citation):
            tail = last[len(citation) - head:]
            if not tail or tail in affixes:
                return True
        if start == 0 or head > len(citation):
            return False
        prev = tokens[start - 1]
        if prev.index != tokens[start].index - 1:
            return False
        start -= 1
        head += len(prev.folded)
        joined = prev.folded + joined


# ------------------------------------------------------------------
# Instantiation
# ------------------------------------------------------------------


def _has_finite_reading(readings: frozenset[Reading]) -> bool:
    return any(r.category in _ANCHOR_CATEGORIES
               and r.satisfies(_FINITE) for r in readings)


def _is_predicate_material(readings: frozenset[Reading]) -> bool:
    """Non-finite predicate material for the remainder zone:
    a non-finite VERB/AUX reading, or a PART reading — and no
    nominal reading. A token that can be a noun is argument
    material, however verbal its other readings are."""
    if any(r.category in _NP_HEAD for r in readings):
        return False
    return any(
        (r.category in _ANCHOR_CATEGORIES
         and any(r.satisfies(f) for f in _NONFINITE))
        or r.category == "PART"
        for r in readings)


def _bound_nominal_at_naming(surface: Format2Surface,
                             tok: TokenItem) -> bool:
    """Whether a token is a bound nominal at the naming
    stations: every reading of it is nominal and every
    reading's lemma is one the surface declares bound
    (``bound_nominals``). A declared bound nominal names
    no endpoint of an instance and saturates no role as
    a bound head: it stands only inside a predicate
    complex and heads no argument. Whether a nominal is
    bound is a lexical fact the surface declares; no
    feature geometry derives it — a zero-marked
    nominative and a minimally declared paradigm are
    legitimate modelling of argument nouns, and a
    derivation misreads both. This is not the carve's
    geometric test (``_is_bound_nominal``), which
    classifies bracket material inside the anchor's
    bracket and refuses no endpoint. A surface that
    declares none is silent here."""
    if not tok.readings or not surface.bound_nominals:
        return False
    bound = set(surface.bound_nominals)
    return all(r.category in _NP_HEAD and r.lemma in bound
               for r in tok.readings)


def _is_bound_nominal(surface: Format2Surface,
                      readings: frozenset[Reading]) -> bool:
    """A bound nominal: every reading of the token is
    nominal, and the surface declares no featured form —
    no case or role form — for any of its lemmas: a noun
    that can never head an argument and stands only
    inside a predicate complex (the formal noun of a
    periphrastic predicate). Inside the anchor's bracket
    such a token is complex material, not an argument. A
    noun that merely stands bare in this sentence, while
    the surface gives it case forms, is an argument."""
    if not readings:
        return False
    lemmas = set()
    for r in readings:
        if r.category not in _NP_HEAD:
            return False
        lemmas.add(r.lemma)
    for lemma in lemmas:
        for p in surface.paradigms:
            if p.lemma == lemma and any(
                    f.features for f in p.forms):
                return False
        for ch in surface.affix_chains:
            if ch.lemma == lemma and any(
                    m.features for s in ch.slots
                    for m in s.members):
                return False
    return True


def _continues_np(readings: frozenset[Reading]) -> bool:
    return any(r.category in _NP_CONTINUATION for r in readings)


def _is_head_candidate(readings: frozenset[Reading]) -> bool:
    """Whether a token can head a phrase: it carries a
    nominal reading, or it carries no readings at all.
    The constituent question is structural, not about the
    head's readings (the precedent of
    ``_segment_own_subject``'s determiner-led fallback and
    of ``_bare_run_start``): a phrase whose head the pack
    leaves unread still stands as a constituent."""
    return not readings or any(
        r.category in _NP_HEAD for r in readings)


def _np_spans(tokens: list[TokenItem]) -> list[list[int]]:
    """Noun-phrase spans over a token sequence: a span starts
    at a token carrying a DET reading and continues over
    pre-head material (determiners, adjectives, numerals)
    and over the span's one head noun. A second head noun
    is a new phrase, not a continuation — two bare nouns
    side by side are two phrases (a dative object and an
    accusative object), and a span that swallowed both
    would bind the first phrase's determiner to the
    second phrase's head. A run with no head noun at all
    is not a phrase: a determiner-shaped token standing
    alone (a separable particle in determiner's clothing)
    forms no span, and no span operation — protection,
    membership narrowing, binding — may act on it.
    Positions are indices into ``tokens``."""
    spans: list[list[int]] = []
    i = 0
    while i < len(tokens):
        if any(r.category == "DET" for r in tokens[i].readings):
            j = i + 1
            head_seen = any(
                r.category in _NP_HEAD
                for r in tokens[i].readings)
            while j < len(tokens):
                readings = tokens[j].readings
                is_head = any(r.category in _NP_HEAD
                              for r in readings)
                if is_head and head_seen:
                    break
                if not _continues_np(readings):
                    break
                head_seen = head_seen or is_head
                j += 1
            if head_seen:
                spans.append(list(range(i, j)))
            i = j
        else:
            i += 1
    return spans


def _phrase_material(readings: tuple[f2.Reading, ...]) -> bool:
    """Whether a token can stand inside a bare nominal
    phrase (§3.4's chain reading): it carries a nominal
    reading, continues a noun phrase, or carries no
    reading at all — a token the pack does not read can
    head a phrase and so can stand in one."""
    return not readings or any(
        r.category in _NP_HEAD for r in readings) \
        or _continues_np(readings)


def _phrase_closing(readings: tuple[f2.Reading, ...]) -> bool:
    """Whether a token closes the bare phrase it stands
    in: it carries the phrase's own case or role on a
    nominal reading — a feature other than the genitive,
    the one nominal feature that makes its bearer a
    dependent of what follows instead of the phrase's
    head."""
    return any(r.category in _NP_HEAD
               and any(k == "Role"
                       or (k == "Case" and v != "Gen")
                       for k, v in r.features)
               for r in readings)


def _nominal_phrases(
        tokens: list[TokenItem],
        close_ev: bool = False) -> list[tuple[list[int], int]]:
    """The nominal constituents of a token sequence, as
    (positions, head position) pairs (§3.4's chain
    reading): the determiner-led spans ``_np_spans``
    reads — their head is the span's first head
    candidate, as the headship station reads it — and
    the bare phrases between them: a maximal run of
    phrase material in which every token but the last
    is dependent-shaped (a bare form, or a genitive
    form: a possessor dependent of the phrase) and the
    last closes the phrase, carrying the phrase's own
    case or role, or stands as the run's last token
    where the run closes unfeatured; a bare phrase's
    head is its closing token."""
    out: list[tuple[list[int], int]] = []
    covered: set[int] = set()
    for s in _np_spans(tokens):
        head = next(p for p in s
                    if _is_head_candidate(tokens[p].readings))
        out.append((list(s), head))
        covered.update(s)
    n = len(tokens)
    i = 0
    while i < n:
        if i in covered \
                or not _phrase_material(tokens[i].readings):
            i += 1
            continue
        j = i
        while j < n and j not in covered \
                and _phrase_material(tokens[j].readings):
            closing = _token_closing_ev(tokens[j]) \
                if close_ev else _phrase_closing(
                    tokens[j].readings)
            j += 1
            if closing:
                break
        out.append((list(range(i, j)), j - 1))
        i = j
    return sorted(out)


def _comitative_head(token: TokenItem) -> bool:
    """Whether a phrase's head declares the phrase a
    non-final conjunct: a nominal reading carrying the
    coordination feature the packs declare for the
    comitative (ko {Case: Com})."""
    return any(r.category in _NP_HEAD
               and ("Case", "Com") in r.features
               for r in token.readings)


def _head_chain(
        tokens: list[TokenItem],
        head: TokenItem) -> frozenset[int]:
    """The head's own chain (§3.4, the recovery-scope
    premise), read over a level's token sequence: the
    nominal constituent containing the head — a
    determiner-led span or a bare phrase, the possessor
    phrase inside it included, as the genitive reading
    is phrase-internal material — extended over the
    head's coordination: the chain is the whole
    coordination, every conjunct's constituent, each
    conjunct read by the same constituent reading. A
    coordination is read from the marks the packs
    declare: a phrase whose head carries the comitative
    feature (ko {Case: Com}), or that a coordination
    marker joins to what follows, is a non-final
    conjunct and opens (or continues) a coordination;
    the coordination closes at the first following
    phrase whose head the pack reads and which is not
    itself a non-final conjunct. A phrase whose head
    the pack does not read declares no mark and takes
    no part — it neither opens, continues nor closes a
    coordination — and a span's own argument phrases
    take no part either: their heads close their own
    phrases inside the span, and the coordination the
    head stands in is read over the level's phrases,
    the span's extent notwithstanding. The chain is a
    token graph: a different token of the head's lemma
    inside a span is not chained, and a clause-internal
    possessor or subject belongs to no constituent of
    the head's coordination and is untouched."""
    phrases = _nominal_phrases(tokens)
    home = next(
        (k for k, (positions, _h) in enumerate(phrases)
         if any(tokens[p] is head for p in positions)),
        None)
    if home is None:
        return frozenset({head.index})

    def head_tok(k: int) -> TokenItem:
        return tokens[phrases[k][1]]

    def non_final(k: int) -> bool:
        positions = phrases[k][0]
        following = phrases[k + 1][0][0] \
            if k + 1 < len(phrases) else None
        return _comitative_head(head_tok(k)) or (
            following is not None and any(
                any(r.category == "CCONJ"
                    for r in tokens[p].readings)
                for p in range(positions[-1] + 1, following)))

    coordinations: list[list[int]] = []
    open_conjuncts: list[int] | None = None
    for k in range(len(phrases)):
        if non_final(k):
            if open_conjuncts is None:
                open_conjuncts = [k]
            else:
                open_conjuncts.append(k)
        elif head_tok(k).readings:
            if open_conjuncts is not None:
                coordinations.append([*open_conjuncts, k])
                open_conjuncts = None
    chain = {tokens[p].index for p in phrases[home][0]}
    for coordination in coordinations:
        if home in coordination:
            for k in coordination:
                chain.update(tokens[p].index
                             for p in phrases[k][0])
    return frozenset(chain)


def _take_constituent(items: list[Item],
                      np_shaped_only: bool) \
        -> tuple[tuple[Item, ...], list[Item]]:
    """One constituent off the front of ``items``: a nested
    block, a noun-phrase span, or a single token. Under
    ``np_shaped_only`` (a subject-role zone) a constituent
    that is not noun-phrase-shaped — no DET-led span, no
    NOUN/PROPN/PRON token — is not taken at all."""
    if not items:
        return (), items
    first = items[0]
    if isinstance(first, BlockItem):
        return (first,), items[1:]
    tokens = [it for it in items if isinstance(it, TokenItem)]
    if tokens and tokens[0] is first:
        spans = _np_spans(tokens)
        if spans and spans[0][0] == 0:
            span = spans[0]
            taken = tuple(items[:len(span)])
            return taken, items[len(span):]
    if np_shaped_only and not any(
            r.category in _NP_CONTINUATION[:1] + _NP_HEAD
            or r.category == "PRON"
            for r in first.readings):
        return (), items
    return (first,), items[1:]


def _distribute(zones: tuple[f2.TemplateZone, ...],
                items: list[Item],
                spans: dict[str, tuple[Item, ...]]) -> bool:
    """Fill ``zones`` from ``items`` in order: each zone but
    the last non-extraposed one takes one constituent (a
    subject-role zone only a noun-phrase-shaped one); the
    last non-extraposed zone takes what remains — a field
    runs to its bracket. Trailing nested blocks are reserved
    for extraposed zones (extraposed material is clausal).
    Zones may end empty; items left over with no zone to
    take them fail the assignment."""
    extraposed = [z for z in zones if z.role == "extraposed"]
    rest = list(items)
    tail: list[Item] = []
    if extraposed:
        while rest and isinstance(rest[-1], BlockItem):
            tail.insert(0, rest.pop())
    takers = [z for z in zones if z.role != "extraposed"]
    remaining = rest
    for k, zone in enumerate(takers):
        if k == len(takers) - 1:
            spans[zone.id] = tuple(remaining)
            remaining = []
        else:
            taken, remaining = _take_constituent(
                remaining, zone.role == "subject")
            spans[zone.id] = taken
    for k, zone in enumerate(extraposed):
        if k == len(extraposed) - 1:
            spans[zone.id] = tuple(tail)
            tail = []
        else:
            taken, tail = _take_constituent(tail, False)
            spans[zone.id] = taken
    return not remaining and not tail


def _assign_zones(surface: Format2Surface,
                  template: Template, items: list[Item],
                  anchor_at: int) \
        -> dict[str, tuple[Item, ...]] | None:
    """The zone assignment of one anchor candidate, or None
    when the item sequence does not fit the template around
    that anchor."""
    zones = template.zones
    za = next(i for i, z in enumerate(zones)
              if z.role == "predicate-anchor")
    anchor_zone = zones[za]
    pre_zones = zones[:za]
    post_zones = zones[za + 1:]
    pre_items = items[:anchor_at]
    post_items = items[anchor_at + 1:]
    spans: dict[str, tuple[Item, ...]] = {
        anchor_zone.id: (items[anchor_at],)}
    if pre_zones:
        if not _fill_side(surface, pre_zones, pre_items,
                          spans, template, before=True):
            return None
    elif pre_items:
        return None
    if post_zones:
        if not _fill_side(surface, post_zones, post_items,
                          spans, template, before=False):
            return None
    elif post_items:
        return None
    return spans


def _fill_side(surface: Format2Surface,
               zones: tuple[f2.TemplateZone, ...],
               items: list[Item],
               spans: dict[str, tuple[Item, ...]],
               template: Template, *, before: bool) -> bool:
    """Fill the zones on one side of the anchor. The
    remainder zone, when it stands on this side, first takes
    its predicate material; the remaining zones then
    distribute what is left in order."""
    remainder = next(
        (z for z in zones if z.role == "predicate-remainder"),
        None)
    rest = list(items)
    if remainder is not None:
        others = tuple(z for z in zones if z is not remainder)
        if before:
            # The verb-final bracket: the material is the run
            # adjacent to the anchor — the tail of this side.
            # A bound nominal inside the run (the formal
            # noun of a periphrastic complex) is material of
            # the complex, not an argument that breaks it.
            run: list[Item] = []
            while rest and isinstance(rest[-1], TokenItem) \
                    and (_is_predicate_material(
                        rest[-1].readings)
                    or _is_bound_nominal(
                        surface, rest[-1].readings)):
                run.insert(0, rest.pop())
            spans[remainder.id] = tuple(run)
            if others:
                return _distribute(others, rest, spans)
            return not rest
        # After the anchor: the predicate material is every
        # predicate-side token of the side outside a
        # noun-phrase span; the side's other zones then
        # distribute what is left in order.
        tokens = [it for it in rest
                  if isinstance(it, TokenItem)]
        protected: set[int] = set()
        for span in _np_spans(tokens):
            protected.update(tokens[p].index for p in span)
        material = tuple(
            it for it in rest
            if isinstance(it, TokenItem)
            and _is_predicate_material(it.readings)
            and it.index not in protected)
        spans[remainder.id] = material
        middle = [it for it in rest if it not in material]
        if others:
            return _distribute(others, middle, spans)
        return not middle
    return _distribute(zones, rest, spans)


def _constituent_count(items: list[Item]) -> int:
    count = 0
    remaining = list(items)
    while remaining:
        _taken, remaining = _take_constituent(remaining, False)
        count += 1
    return count


def _expand_constraints(
        constraints: tuple[Constraint, ...],
        spans: dict[str, tuple[Item, ...]],
        np_keys: dict[str, str]) -> tuple[Constraint, ...]:
    """Map the surface's declared constraints onto this
    instance's zones. A constraint naming the zone ``np``
    applies inside each noun-phrase span of the instance
    (one copy per span); a constraint naming a clause zone
    applies to that zone. A constraint whose zone this
    template does not have does not fire here."""
    def keys_for(name: str) -> list[str]:
        if name == "np":
            return list(np_keys.values())
        if name in spans:
            return [name]
        return []

    out: list[Constraint] = []
    for c in constraints:
        if isinstance(c, BundleIncompatibilityConstraint):
            for zk in keys_for(c.zone):
                for mk in keys_for(c.mate_zone):
                    if c.zone == "np" and c.mate_zone == "np" \
                            and zk != mk:
                        continue
                    out.append(replace(c, zone=zk,
                                       mate_zone=mk))
        elif isinstance(c, ZoneMembershipConstraint):
            for zk in keys_for(c.zone):
                out.append(replace(c, zone=zk))
    return tuple(out)


def _narrow_instance(
        surface: Format2Surface, template: Template,
        spans: dict[str, tuple[Item, ...]]) \
        -> tuple[dict[str, tuple[Item, ...]],
                 tuple[NarrowingStep, ...]]:
    """Apply the surface's licensed narrowing to one
    instance's zones: the closure runs once over the clause
    zones and every noun-phrase span together; a token
    standing in both a clause zone and a noun-phrase span
    keeps the intersection of its narrowed sets (narrowing
    only removes, so the intersection is the union of the
    licensed removals)."""
    zone_sets: dict[str, list[frozenset[Reading]]] = {}
    np_keys: dict[str, str] = {}
    for zid, items in spans.items():
        tokens = [it for it in items
                  if isinstance(it, TokenItem)]
        zone_sets[zid] = [it.readings for it in tokens]
        for n, span in enumerate(_np_spans(tokens)):
            key = f"np:{zid}:{n}"
            np_keys[f"{zid}:{n}"] = key
            zone_sets[key] = [tokens[p].readings for p in span]
    if not surface.constraints:
        return spans, ()
    result = narrow_reading_zones(
        zone_sets,
        _expand_constraints(surface.constraints, spans,
                            np_keys))
    final: dict[int, frozenset[Reading]] = {}
    for zid, items in spans.items():
        tokens = [it for it in items
                  if isinstance(it, TokenItem)]
        for pos, it in enumerate(tokens):
            final[it.index] = result.zones[zid][pos]
    for label, key in np_keys.items():
        zid, n = label.rsplit(":", 1)
        tokens = [it for it in spans[zid]
                  if isinstance(it, TokenItem)]
        span = _np_spans(tokens)[int(n)]
        for pos_in_span, p in enumerate(span):
            it = tokens[p]
            final[it.index] = final[it.index] \
                & result.zones[key][pos_in_span]
    narrowed = {
        zid: tuple(
            TokenItem(it.text, it.index, final[it.index],
                      it.form_bundle, it.affix_bundle)
            if isinstance(it, TokenItem) else it
            for it in items)
        for zid, items in spans.items()}
    return narrowed, result.steps


def _in_own_complex(surface: Format2Surface,
                    tokens: list[TokenItem], i: int) -> bool:
    """Whether the token at ``i`` stands inside the
    predicate complex it begins: the material that
    follows it in its level is that complex's own
    continuation — predicate material and bound
    nominals, the bracket's members, the same classes
    the remainder-zone run in ``_fill_side`` reads —
    up to the finite anchor that completes the
    complex. A comma, a nominal argument or an unread
    token breaks the run: the complex spans none of
    them, and no bracket is read across them."""
    j = i + 1
    while j < len(tokens):
        tok = tokens[j]
        if _is_predicate_material(tok.readings) \
                or _is_bound_nominal(surface, tok.readings):
            j += 1
            continue
        return _has_finite_reading(tok.readings)
    return False


def _boundary_at(surface: Format2Surface,
                 token: TokenItem) -> f2.BoundaryDeclaration | None:
    for decl in surface.boundary_declarations:
        if not ((decl.match == "token"
                 and token.folded == decl.surface)
                or (decl.match == "suffix"
                    and token.folded.endswith(decl.surface))):
            continue
        if decl.requires and not any(
                r.satisfies(dict(decl.requires))
                for r in token.readings):
            # The declaration's reading gate: the ending's
            # syllables on a token that carries no reading
            # the gate names (a topic-marked noun ending in
            # the adnominal syllable) do not open a span.
            continue
        return decl
    return None


def _conditional_instances(
        surface: Format2Surface,
        span_items: list[Item],
        inert: frozenset[int] = frozenset()) \
        -> tuple[Instance, ...]:
    """A conditional span's instances, built per
    comma-separated run of the span's items — the comma
    being the tokeniser's one boundary signal: the
    antecedent instantiates as the subordinate clause it
    is, the consequent as a main clause, and the boundary's
    environment covers both. The runs are item runs, not
    token runs: a block carved inside a run stands in the
    run as the block it is, and whether or not a run
    instantiates, the block itself survives in the span's
    items for the verdict to enumerate."""
    instances: list[Instance] = []
    run: list[Item] = []

    def flush() -> None:
        for template in surface.templates:
            instances.extend(
                _instantiate(surface, template, run, inert))

    for it in span_items:
        if isinstance(it, TokenItem) \
                and it.text in surface.comma_signals:
            if run:
                flush()
            run = []
        else:
            run.append(it)
    if run:
        flush()
    return tuple(instances)


def _build_span(surface: Format2Surface,
                decl: f2.BoundaryDeclaration,
                marker: TokenItem,
                interior: list[TokenItem]) -> NestedSpan:
    """Build one boundary marker's span from its interior
    tokens (the span's material, marker excluded): the
    interior carved and instantiated, with the marker
    placed by the declaration's membership — outside, the
    standing rule (the marker belongs to neither instance;
    it is the boundary signal), or inside as the span's own
    first (span follows) or last (span precedes) item, where
    it stands as a plain token of the span's level: an
    adnominal ending IS its clause's predicate, and the
    instance it anchors is built over it like any token.
    The span's instances are the union over the interior's
    itemisations, so a contested edge inside the span is
    judged in both attachments, exactly as at the root."""
    variants = _itemisations(surface, interior)
    full_variants: list[list[Item]] = []
    variant_inerts: list[frozenset[int]] = []
    for variant, _variant_extents, variant_inert in variants:
        if decl.marker_membership == "inside" \
                and decl.span == "precedes":
            full_variants.append([*variant, marker])
        elif decl.marker_membership == "inside":
            full_variants.append([marker, *variant])
        else:
            full_variants.append(variant)
        variant_inerts.append(variant_inert)
    instances: list[Instance] = []
    for full, full_inert in zip(full_variants, variant_inerts,
                                strict=True):
        for template in surface.templates:
            instances.extend(
                _instantiate(surface, template, full,
                             full_inert))
    if decl.marker_membership == "inside" \
            and decl.span == "precedes":
        span_tokens = (*interior, marker)
    elif decl.marker_membership == "inside":
        span_tokens = (marker, *interior)
    else:
        span_tokens = tuple(interior)
    return NestedSpan(
        boundary=decl, marker=marker, tokens=span_tokens,
        instances=tuple(instances),
        items=tuple(full_variants[0]),
        extents=variants[0][1],
        inert=variants[0][2])


def _subject_filler(inst: Instance) -> TokenItem | None:
    """The token filling an instance's subject role, in
    the judgement layer's own skeleton, minus the
    candidate: a token standing in a subject zone that
    heads an NP span there, or a bare nominal standing
    before the subject zone's first phrase — the head
    computation `_judge_instance` performs before it ever
    asks what the token names. A role-inert token (§3.3,
    amended) fills no role, so it is not the filler."""
    template = inst.template
    for zid in template.subject_zone:
        zt = [tok for tok in inst.zone_tokens(zid)
              if tok.index not in inst.inert]
        if not zt:
            continue
        spans = _np_spans(zt)
        in_span = {p for s in spans for p in s}
        heads: set[int] = set()
        for s in spans:
            head = next(
                (p for p in s
                 if any(r.category in _NP_HEAD
                        for r in zt[p].readings)), None)
            heads.add(head if head is not None else s[-1])
        first_start = spans[0][0] if spans else None
        for pos, tok in enumerate(zt):
            if pos in heads:
                return tok
            if pos not in in_span and (
                    first_start is None
                    or pos < first_start) and any(
                    r.category in _NP_HEAD
                    for r in tok.readings):
                return tok
    return None


def _object_filler(inst: Instance,
                   subject_filler: TokenItem | None) \
        -> TokenItem | None:
    """The token filling an instance's object role: a
    nominal-head token distinct from the subject's filler
    (one token fills at most one role, as saturation
    itself fills at most one), standing in the instance
    outside the anchor and remainder zones — the
    predicate complex is not an argument."""
    template = inst.template
    complex_ids = {template.anchor_zone().id}
    remainder = template.remainder_zone()
    if remainder is not None:
        complex_ids.add(remainder.id)
    for zid, items in inst.zones:
        if zid in complex_ids:
            continue
        zt = [it for it in items
              if isinstance(it, TokenItem)
              and it.index not in inst.inert]
        for s in _np_spans(zt):
            head = next(
                (zt[p] for p in s
                 if any(r.category in _NP_HEAD
                        for r in zt[p].readings)), None)
            head = head if head is not None else zt[s[-1]]
            if head is not subject_filler:
                return head
    return None


def _instance_unsaturated(inst: Instance) -> bool:
    """Whether an instance leaves a saturable role
    structurally open (§3.3): the subject role unfilled,
    or the object role unfilled. The test is a
    candidate-independent predicate over the recorded
    instance — its zones and their tokens; what a token
    names is a judgement-level fact the test never
    asks."""
    filler = _subject_filler(inst)
    if filler is None:
        return True
    return _object_filler(inst, filler) is None


def _span_admitted(span: NestedSpan) -> bool:
    """Whether a carved span stands as a block in its
    level (§3.3). The requirement is the kind's own
    semantics. The adnominal kind's whole being is the
    unsaturated instance — a modifier clause that leaves
    a role open for the head it modifies — so it stands
    only where at least one of its instances is
    unsaturated in that sense; an interior that
    instantiates only saturated, or not at all, is not
    shown to be one. An embedding kind stands where its
    interior instantiates at all: at least one instance
    over the interior's itemisations, under any template.
    (The conditional kind is not tested here: its span
    replaces its level rather than standing in it, and
    the carve builds it on its own path.)"""
    if span.boundary.kind == "adnominal":
        return any(_instance_unsaturated(inst)
                   for inst in span.instances)
    return bool(span.instances)


def _span_tokens_in_order(span: NestedSpan) \
        -> tuple[TokenItem, ...]:
    """The span's full material in sentence order: its
    tokens and its marker, wherever the declaration's
    membership places the marker."""
    by_index = {span.marker.index: span.marker}
    for t in span.tokens:
        by_index[t.index] = t
    return tuple(by_index[k] for k in sorted(by_index))


def _admit(surface: Format2Surface,
           span: NestedSpan,
           extents: list[Extent]) -> tuple[list[Item], bool,
                                           frozenset[int]]:
    """Place a carved span in its level (§3.3): admitted,
    it stands as a block; not admitted, the span's own
    level stands in this level in its place — its items,
    with their full initial reading sets, the blocks
    carved inside it standing as the blocks they are —
    and its marker placed by the declaration's
    membership, as the level's own token where the
    membership is outside. What persists of a span that
    does not stand is decided by its kind: an embedding
    kind's environment was identified by its marker and
    is unaffected by admission, so its extent is recorded
    for the verdict — and the extents recorded inside the
    span are promoted to this level, since the level that
    contained them no longer stands to carry them. An
    adnominal opening that does not stand leaves nothing
    behind but its interior's own extents: the kind has
    no environment, and where the unsaturated instance
    does not exist the opening did not occur.

    The third return is the set of token indices the
    dissolution returns to this level: the placed items'
    own tokens, and the marker where the membership
    places it here. They stand in the level, but they
    are role-inert in it (§3.3, amended): the level's
    instances record them in their `inert` set, and no
    role of those instances is filled from them. An
    admitted span returns nothing."""
    if _span_admitted(span):
        return [BlockItem(span)], True, frozenset()
    placed, returned = _dissolve(surface, span, extents)
    return placed, False, returned


def _dissolve(surface: Format2Surface,
              span: NestedSpan,
              extents: list[Extent]) \
        -> tuple[list[Item], frozenset[int]]:
    """Dissolve a span into its level (the second half
    of `_admit`, and the carve's settle pass): the
    span's own level stands in this level in its place,
    its extent is recorded (but for the kinds that leave
    none), its extents are promoted, and the returned
    set is the placed tokens, role-inert — but for a
    paired-mark quotative, whose words are not returned
    material at all (below)."""
    extents.extend(span.extents)
    if span.boundary.kind not in ("adnominal", "purpose"):
        extents.append(Extent(
            boundary=span.boundary, marker=span.marker,
            tokens=_span_tokens_in_order(span)))
    placed: list[Item] = list(span.items)
    if span.boundary.marker_membership == "outside":
        if span.boundary.span == "precedes":
            placed = [*placed, span.marker]
        else:
            placed = [span.marker, *placed]
    returned = frozenset(
        it.index for it in placed
        if isinstance(it, TokenItem))
    if span.boundary.kind == "quotative" \
            and span.boundary.effect is None \
            and span.boundary.match == "token":
        # A quotation that presents no proposition in its
        # level is the level's own wording (the premise of
        # the report claim: the marks alone exclude
        # nothing). Where the pack declares the boundary
        # as paired-mark structure — a token-matched
        # quotation with no effect of its own — the
        # dissolved span's words are the level's own
        # wording: a mentioned phrase standing in a matrix
        # constituent, filling the level's roles as any
        # wording does, not returned material. The pair's
        # own tokens are not wording: the opening marker,
        # and the closing token where the span closed on
        # one, are the boundary signal, and they stand in
        # the level as a dissolved span's boundary
        # material stands — role-inert, in the returned
        # set. Its extent is recorded above all the same:
        # where a governor's frame claims the span, the
        # verdict's identification reads the extent. The
        # rule reaches paired marks only: a suffix-matched
        # quotative is a grammatical complement marker
        # (ko's -라고/-다고 family), whose spans keep the
        # standing dissolution semantics, and a boundary
        # carrying its own declared effect (ko's excluded
        # quotatives) is the pack's own exclusion, which
        # this rule does not reach either.
        marks = {span.marker.index}
        close = dict(surface.quote_pairs).get(
            span.marker.folded)
        if close is not None and span.tokens:
            last = span.tokens[-1]
            if last is not span.marker \
                    and last.folded == close:
                marks.add(last.index)
        returned = frozenset(
            i for i in returned if i in marks)
    return placed, returned


def _settle_quotatives(surface: Format2Surface,
                       items: list[Item],
                       extents: list[Extent]) \
        -> tuple[list[Item], frozenset[int]]:
    """Complete a carved level's paired-mark quotative
    admissions: the wording rule's standing test, read in
    the level where the span stands. A paired-mark
    quotation stands in its level only where it presents
    a proposition there — where a governor's claim takes
    it as a complement (the claim geometry of
    `_complement_report` / `_complement_denial`, read over
    the carved level), or where it is the level's own
    clause material: no direct token of the level carries
    a finite reading, so the level has no matrix clause
    of its own and the quotation is the clause the level
    presents. A quotation standing in neither arrangement
    stands inside a matrix constituent — the object of a
    matrix predicate that does not govern it, a phrase
    inside a matrix noun phrase — and its words are the
    level's own wording: the span dissolves
    (`_dissolve`), its extent recorded, so the verdict's
    identification still reads a governor's claim over
    the extent exactly as for a span that never stood.
    Interior instantiation alone is not propositional
    standing: a mentioned phrase whose interior happens
    to instantiate — a subordinate clause standing inside
    the phrase, a template artefact over phrase material
    — is wording by the same rule as a phrase that
    instantiates nothing, and a presented clause whose
    interior instantiates nothing at all is governed
    through its extent by the same rule's other side.
    The test is the span's standing in its level, never
    the shape of its interior."""
    blocks = [it.span for it in items
              if isinstance(it, BlockItem)]
    paired = {id(b) for b in blocks
              if b.boundary.kind == "quotative"
              and b.boundary.effect is None
              and b.boundary.match == "token"}
    if not paired:
        return items, frozenset()
    direct = [(t.index, t) for t in items
              if isinstance(t, TokenItem)]
    matrix_clause = any(
        _has_finite_reading(t.readings)
        for _i, t in direct)
    if not matrix_clause:
        return items, frozenset()
    out: list[Item] = []
    inert: set[int] = set()
    for it in items:
        if isinstance(it, BlockItem) \
                and id(it.span) in paired \
                and _complement_denial(
                    surface, blocks, direct, it.span) is None \
                and _complement_report(
                    surface, blocks, direct, it.span) is None:
            placed, returned = _dissolve(
                surface, it.span, extents)
            out.extend(placed)
            inert |= returned
        else:
            out.append(it)
    return out, frozenset(inert)


def _subject_shaped(token: TokenItem) -> bool:
    """A token that can stand as a clause's subject
    constituent: a nominal reading whose bundle marks it
    with the subject's own role data — nominative case or
    the topic role, the features §2.4's chain data assigns
    to subject particles."""
    return any(
        r.category in _NP_HEAD
        and (r.satisfies({"Case": "Nom"})
             or r.satisfies({"Role": "Topic"}))
        for r in token.readings)


def _clause_closing(token: TokenItem) -> bool:
    """A token carrying a clause-closing verbal form: a
    VERB/AUX reading whose VerbForm is Fin or Inf, the
    forms that terminate a predicate (as opposed to the
    adnominal and nominalised forms that continue a
    phrase)."""
    return any(
        r.category in _ANCHOR_CATEGORIES
        and (r.satisfies({"VerbForm": "Fin"})
             or r.satisfies({"VerbForm": "Inf"}))
        for r in token.readings)


def _tailrun_cut(tail: list[TokenItem],
                 subject_bound: bool) -> int:
    """The index at which a precedes span's tail run
    begins. The run is the material of the one clause
    the marker closes, so it starts at that clause's
    own left edge: at its subject-shaped token where
    the clause presents one — the subject-shaped token
    nearest the marker; a subject-shaped token further
    left is another clause's — and after the nearest
    clause-closing verbal token that is followed
    inside the run by material of the marker's own
    clause. The run's final token, standing immediately
    before the marker, never bounds: where the marker
    attaches to a preceding predicate that token is
    the marker clause's own closing predicate material
    (a main verb under an auxiliary, the verb of a
    periphrastic complex, the last conjunct), and a
    foreign clause closing there would leave the
    marker's clause with no predicate at all.
    Whichever bound stands nearer the marker governs.

    The subject limb is keyed on the declaration's
    kind by the caller: an adnominal clause presents
    no subject of its own — the instance is
    unsaturated, the role it lacks supplied from
    outside the span — so no subject-shaped token in
    an adnominal run is that clause's left edge."""
    cut = 0
    if subject_bound:
        for idx in range(len(tail) - 1, -1, -1):
            if _subject_shaped(tail[idx]):
                cut = max(cut, idx)
                break
    for idx in range(len(tail) - 2, -1, -1):
        if _clause_closing(tail[idx]):
            cut = max(cut, idx + 1)
            break
    return cut


def _itemisations(surface: Format2Surface,
                  tokens: list[TokenItem]) \
        -> list[tuple[list[Item], tuple[Extent, ...],
                      frozenset[int]]]:
    """The itemisations of one token list: the carved items
    with the level's recorded extents, plus — for each span
    a precedes boundary opened whose first item is a single
    subject-shaped token — the variant in which that token
    stands in this level instead of inside the span. A
    verb-final language's embedded clause and its matrix
    clause contest one subject position at the left edge:
    the maximal span reads the token as the embedded
    clause's subject, the variant as the matrix clause's,
    and the string alone does not decide between them — so
    both are judged, and the verdicts compose by the
    standing rule (an attestation stands only when no
    judging instance refuses). A follows boundary produces
    no variant: its span begins after its marker, where no
    subject constituent stands contested. One variant per
    contested span, each derived from the base itemisation
    — the cross-product of two contested spans in one level
    is not generated. A variant span and its base span are
    distinct computed spans and are admission-tested
    independently (§3.3): a variant span that is not
    admitted dissolves in that variant only — its remaining
    tokens stand in the variant's level, role-inert there
    (§3.3, amended), and its extent is recorded there —
    and the base itemisation's admission is unaffected.
    Each itemisation also carries the level's inert set:
    the indices of the tokens dissolutions returned to
    it."""
    base, base_extents, base_inert = _carve_level(
        surface, tokens)
    out = [(base, base_extents, base_inert)]
    for k, item in enumerate(base):
        if not isinstance(item, BlockItem):
            continue
        span = item.span
        if span.boundary.span != "precedes" or not span.items:
            continue
        first = span.items[0]
        if not isinstance(first, TokenItem) \
                or not _subject_shaped(first):
            continue
        if not span.tokens or span.tokens[0] is not first:
            continue
        interior = [t for t in span.tokens
                    if t is not first
                    and t is not span.marker]
        variant_span = _build_span(
            surface, span.boundary, span.marker, interior)
        variant_extents = list(base_extents)
        placed, _admitted, returned = _admit(
            surface, variant_span, variant_extents)
        out.append(([*base[:k], first, *placed,
                     *base[k + 1:]],
                    tuple(variant_extents),
                    base_inert | returned))
    return out


def _carve_level(surface: Format2Surface,
                 tokens: list[TokenItem]) \
        -> tuple[list[Item], tuple[Extent, ...],
                 frozenset[int]]:
    """Carve one level: replace boundary-marker spans with
    blocks, and record the level's extents. A marker
    whose span follows it opens a nested span running to
    the end of the environment the marker identifies:
    where the marker opens a quote pair the surface
    declares, the span runs to the pair's close — the
    token carrying the close is the span's last — and
    where no close stands in the level the span runs to
    the next comma, the next marker, or the end of the
    token list, as before; a marker whose span precedes
    it closes a
    span over the run of plain tokens carved immediately
    before it, back to the last block or comma, and
    bounded to the one clause the marker closes — the
    embedded clause the ending terminates: the run
    begins at that clause's own subject-shaped token
    where the clause presents one, and after the
    nearest clause-closing verbal token followed by
    material of the marker's own clause; the run's
    final token never bounds (`_tailrun_cut`). The marker's
    membership is the declaration's: outside, it belongs
    to neither instance; inside, it is the span's own
    first or last token. Nested spans are instantiated
    recursively, and each span retains the items carved
    from its own tokens as its level: a block carved
    anywhere in a level stands in that level's items,
    never discarded because a sibling construction did
    not absorb it.

    One identification the level declines: a precedes
    marker, its membership inside, that is the following
    finite anchor's own complex material. A prospective
    form — a Part reading, and no finite reading among
    the token's readings — heading the periphrastic
    complex the next anchor completes stands inside
    that anchor's bracket (`_in_own_complex`); the
    complex is read from its anchor, so the declaration
    that names the form's ending a boundary does not
    fire there, and the token stays in the level as the
    anchor's lexical material, not a clause edge.

    A carved span stands in the level only if it is
    admitted (§3.3, `_admit`): a span that is not
    admitted dissolves into its tokens, and what persists
    of it — an embedding kind's extent, the extents
    recorded inside it — is recorded in the level's
    extents. The order is well-founded: a span's
    instances are computed from its interior's own
    itemisations before the span is placed, nesting is
    strict token containment, and parent-level
    instantiation — which consumes the admission-filtered
    itemisation — never feeds back into any span's
    interior. A paired-mark quotative's admission is
    completed once the level is carved
    (`_settle_quotatives`): the span stands only where
    the level presents it as a proposition — claimed by
    a governor, or the level's own clause material —
    and a quotation standing inside a matrix constituent
    dissolves there as the level's own wording, however
    its interior instantiated.

    A conditional marker follows the semantics its kind
    declares (the amendment-1 ruling): a conditional
    asserts neither the antecedent nor the consequent,
    wherever in the sentence it stands, so its instance
    spans the whole level — the
    span is every token of the level but the marker, and
    the level's items are that one block. The span's own
    level is the whole level carved as usual: the items
    this level carved before the marker, joined with the
    items carved from the tokens after it — a governed
    complement standing anywhere in the level keeps the
    level context (its governor among the direct tokens)
    that its conversion is read from. The conditional
    span is not admission-tested: it does not stand in
    its level, it replaces it, and the extents recorded
    on either side of its marker are carried into the
    span, whose level they stand in."""
    items: list[Item] = []
    extents: list[Extent] = []
    inert: set[int] = set()
    i = 0
    while i < len(tokens):
        decl = _boundary_at(surface, tokens[i])
        if decl is not None and decl.span == "precedes" \
                and decl.marker_membership == "inside" \
                and not _has_finite_reading(
                    tokens[i].readings) \
                and any(r.satisfies(_PART)
                        for r in tokens[i].readings) \
                and _in_own_complex(surface, tokens, i):
            # A form that is the following anchor's own
            # complex material is not a boundary: the
            # marker anchors no clause of its own — a
            # prospective form carries no finite reading
            # — and stands inside the bracket the next
            # finite anchor reads as its own, so the
            # declaration identifies no boundary here and
            # the token stays in the level as the
            # complex's lexical material.
            decl = None
        if decl is None:
            items.append(tokens[i])
            i += 1
            continue
        if decl.kind == "conditional":
            span_tokens = [t for k, t in enumerate(tokens)
                           if k != i]
            post_items, post_extents, post_inert = \
                _carve_level(surface, tokens[i + 1:])
            span_items = items + post_items
            span_inert = frozenset(inert) | post_inert
            settle_extents: list[Extent] = []
            span_items, settle_inert = _settle_quotatives(
                surface, span_items, settle_extents)
            span_inert |= settle_inert
            return [BlockItem(NestedSpan(
                boundary=decl, marker=tokens[i],
                tokens=tuple(span_tokens),
                instances=_conditional_instances(
                    surface, span_items, span_inert),
                items=tuple(span_items),
                extents=tuple(extents)
                + tuple(post_extents)
                + tuple(settle_extents),
                inert=span_inert))], [], frozenset()
        if decl.span == "precedes":
            tail: list[TokenItem] = []
            while items and isinstance(items[-1], TokenItem) \
                    and items[-1].text not in surface.comma_signals:
                tail.insert(0, items.pop())
            # The run is bounded to the one clause the
            # marker closes (`_tailrun_cut`); what the
            # bound excludes returns to the level before
            # the span is built.
            cut = _tailrun_cut(
                tail, subject_bound=decl.kind != "adnominal")
            if cut:
                items.extend(tail[:cut])
                tail = tail[cut:]
            placed, admitted, returned = _admit(
                surface,
                _build_span(surface, decl, tokens[i], tail),
                extents)
            items.extend(placed)
            inert |= returned
            if admitted \
                    and decl.marker_membership == "outside":
                # The marker is no part of the span it
                # closes: it stands in the level as its own
                # token, after the block it terminates.
                items.append(tokens[i])
            i += 1
            continue
        j = i + 1
        span_tokens: list[TokenItem] = []
        close = next(
            (c for o, c in surface.quote_pairs
             if tokens[i].folded == o), None)
        if close is not None:
            while j < len(tokens):
                span_tokens.append(tokens[j])
                j += 1
                if span_tokens[-1].folded.endswith(close):
                    break
            else:
                span_tokens = []
                j = i + 1
        if not span_tokens:
            while j < len(tokens):
                if tokens[j].text in surface.comma_signals:
                    break
                if _boundary_at(surface, tokens[j]) \
                        is not None:
                    break
                span_tokens.append(tokens[j])
                j += 1
        placed, _admitted, returned = _admit(
            surface,
            _build_span(surface, decl, tokens[i],
                        span_tokens),
            extents)
        items.extend(placed)
        inert |= returned
        i = j
    items, settle_inert = _settle_quotatives(
        surface, items, extents)
    return items, tuple(extents), \
        frozenset(inert) | settle_inert


def _carve(surface: Format2Surface,
           tokens: list[TokenItem]) -> list[Item]:
    """The carved items of one token list (the level's
    extents are `_carve_level`'s second return)."""
    return _carve_level(surface, tokens)[0]


def _instantiate(surface: Format2Surface, template: Template,
                 items: list[Item],
                 inert: frozenset[int] = frozenset()) \
        -> list[Instance]:
    anchor_zone = template.anchor_zone()
    out: list[Instance] = []
    for at, item in enumerate(items):
        if not isinstance(item, TokenItem):
            continue
        if not _has_finite_reading(item.readings):
            continue
        spans = _assign_zones(surface, template, items, at)
        if spans is None:
            continue
        if anchor_zone.position is not None and \
                _constituent_count(items[:at]) \
                != anchor_zone.position - 1:
            continue
        narrowed, steps = _narrow_instance(
            surface, template, spans)
        survivors = [it for it in
                     narrowed[anchor_zone.id]
                     if isinstance(it, TokenItem)
                     and _has_finite_reading(it.readings)]
        if len(survivors) != 1 \
                or survivors[0].index != item.index:
            continue
        out.append(Instance(
            template=template,
            zones=tuple((z.id, narrowed[z.id])
                        for z in template.zones),
            steps=steps,
            inert=inert))
    return out


def _carve_and_build(
        surface: Format2Surface,
        tokens: list[TokenItem]) \
        -> tuple[list[Item], tuple[Instance, ...],
                 tuple[Extent, ...]]:
    """Carve a token list and instantiate the carved items
    under every template: the items and the instances built
    from them, side by side — a span keeps both, because a
    carved block no instance absorbed still has to be
    enumerable as a block. The instances are the union over
    the token list's itemisations; the items and extents
    returned are the base itemisation's."""
    variants = _itemisations(surface, tokens)
    out: list[Instance] = []
    for variant, _variant_extents, variant_inert in variants:
        for template in surface.templates:
            out.extend(_instantiate(surface, template,
                                    variant, variant_inert))
    return variants[0][0], tuple(out), variants[0][1]


def _build_instances(surface: Format2Surface,
                     tokens: list[TokenItem]) -> tuple[Instance, ...]:
    return _carve_and_build(surface, tokens)[1]


def instantiate_sentence(surface: Format2Surface,
                         sentence: str) -> tuple[Instance, ...]:
    """Every valid instantiation of one sentence under the
    surface's templates (root instances; nested spans ride in
    their blocks). An empty tuple means the sentence is
    uninstantiated — it does not attest."""
    tokens = [_token_item(surface, text, i,
                          f2.readings_for_token(surface, text))
              for i, text in enumerate(
                  _sentence_tokens(surface, sentence))]
    return _build_instances(surface, tokens)


# ------------------------------------------------------------------
# The verdict over one instance
# ------------------------------------------------------------------

ZoneTokens = list[tuple[TokenItem, str]]


def _coordination_hit(
        markers: tuple[f2.CoordinationMarker, ...] | None,
        token: TokenItem) -> f2.CoordinationMarker | None:
    """The coordination marker a token carries, if any: a
    token-matched marker is the token; a suffix-matched
    marker is an ending the token ends in."""
    for m in markers or ():
        if m.match == "suffix":
            if token.folded.endswith(m.form):
                return m
        elif token.folded == m.form:
            return m
    return None


def _segments(template: Template,
              toks: ZoneTokens) -> list[ZoneTokens]:
    """The instance's clause segments, split at the
    template's declared coordination markers: an opening
    marker begins the segment it introduces; a closing
    marker ends the segment it terminates — a connective
    ending stands on its own clause's predicate, so the
    segment it closes is the material before and including
    it. No coordination declaration — one segment, the
    whole instance. Segments are the unit predicate
    inheritance and construction scope read over."""
    markers = template.coordination_markers
    if markers is None:
        return [toks]
    segments: list[ZoneTokens] = [[]]
    for pair in toks:
        hit = _coordination_hit(markers, pair[0])
        if hit is not None and hit.position == "opens" \
                and segments[-1]:
            segments.append([pair])
            continue
        segments[-1].append(pair)
        if hit is not None and hit.position == "closes":
            segments.append([])
    return [s for s in segments if s]


def _carrier_tokens(construction: f2.Construction,
                    scope: ZoneTokens) -> list[TokenItem]:
    """The tokens of ``scope`` carrying a lemma-typed
    construction: a surviving reading with the construction's
    lemma, standing in one of its declared zones. Two
    reading-level conditions keep a homograph from carrying
    a construction it does not state: the token must carry
    a negative-polarity reading somewhere in its set — a
    negator's carrier is a negative form, and a token all
    of whose readings are non-negative (a locative-marked
    noun sharing the negator's lemma) does not carry the
    negation; and the declared noun rescue — a carrier
    that also carries a nominal reading of the lemma,
    standing immediately before a locative-marked token,
    is the noun the particle data names, not the negator
    (§2.2)."""
    if construction.lemma is None:
        return []
    out: list[TokenItem] = []
    for pos, (tok, zid) in enumerate(scope):
        if zid not in construction.zones:
            continue
        if not any(r.lemma == construction.lemma
                   for r in tok.readings):
            continue
        if not any(r.satisfies({"Polarity": "Neg"})
                   for r in tok.readings):
            continue
        if any(r.lemma == construction.lemma
               and r.category in _NP_HEAD
               for r in tok.readings) \
                and pos + 1 < len(scope) \
                and any(r.satisfies({"Case": "Loc"})
                        for r in scope[pos + 1][0].readings):
            continue
        out.append(tok)
    return out


def _jointly_realised(construction: f2.Construction,
                      scope: ZoneTokens) -> tuple[bool, bool]:
    """A carrier-forms construction: (all carriers stand in
    declared zones of the scope, some but not all do). A
    construction with no carrier forms is never jointly
    realised — vacuous truth would fire every lemma-typed
    construction everywhere."""
    if not construction.carriers:
        return False, False
    present = []
    for form in construction.carriers:
        present.append(any(
            tok.folded == form and zid in construction.zones
            for tok, zid in scope))
    return all(present), any(present) and not all(present)


def _compatible(a: Reading, b: Reading) -> bool:
    names = tuple(sorted(
        {n for n, _v in a.features} | {n for n, _v in b.features}))
    return a.compatible(b, names)


def _determiner_binding(surface: Format2Surface,
                        inst: Instance,
                        scope: ZoneTokens,
                        obj_tok: TokenItem,
                        boundary_id: str | None = None) -> str | None:
    """Determiner negation over the object: a negated
    determiner reading binds the head of the nominal
    phrase it opens. The phrase and its head are read
    by the core's constituency reading (§3.4) over the
    scope — the phrase is one constituent of the clause,
    not the fragment of it that shares the carrier's
    template zone, and a head the pack leaves unread
    still heads it. The binding is forced only when
    the phrase's head is the candidate's endpoint and
    no second bundle-compatible head candidate survives
    in the phrase (§3.3's head selection); a second
    compatible candidate holds the clause. Returns an
    effect string, or None when no determiner
    construction binds this candidate."""
    scope_tokens = [tok for tok, _z in scope]
    det_spans = _np_spans(scope_tokens)
    for c in surface.constructions:
        if c.kind != "negator" or c.construction != "determiner":
            continue
        if c.fires_after is not None \
                and c.fires_after != boundary_id:
            continue
        for carrier in _carrier_tokens(c, scope):
            readings = [r for r in carrier.readings
                        if r.category == "DET"
                        and r.lemma == c.lemma
                        and r.satisfies({"Polarity": "Neg"})]
            if not readings:
                continue
            hit = next(
                ((ps, h) for ps, h in
                 _nominal_phrases(scope_tokens)
                 if any(scope_tokens[p] is carrier
                        for p in ps)),
                None)
            if hit is None:
                continue
            positions, _head_pos = hit
            members = [scope_tokens[p] for p in positions]
            cpos = next(i for i, t in enumerate(members)
                        if t is carrier)
            # The carrier opens the phrase it negates:
            # no head candidate of the phrase stands
            # before it.
            if any(_is_head_candidate(t.readings)
                   for t in members[:cpos]):
                continue
            head = _constituent_head(
                members, span=positions in det_spans)
            if head is None:
                continue
            compat = [t for t in members if t is not carrier
                      and any(r.category in _NP_HEAD
                              and any(_compatible(r, cr)
                                      for cr in readings)
                              for r in t.readings)]
            if head.readings:
                # A read head binds only under a reading
                # bundle-compatible with the determiner's,
                # and only as the phrase's one compatible
                # head candidate (§3.3).
                if head not in compat:
                    continue
                if len(compat) > 1:
                    if obj_tok in compat:
                        return "hold:head_selection"
                    continue
                if head is obj_tok:
                    return f"negated:determiner:{c.lemma}"
            else:
                # An unread head carries no reading the
                # determiner's could fail to match: it
                # binds the endpoint it heads. A read
                # compatible candidate standing in the
                # phrase contests that headship — the
                # binding is not forced over it.
                if compat:
                    if obj_tok in compat and len(compat) > 1:
                        return "hold:head_selection"
                    continue
                if head is obj_tok:
                    return f"negated:determiner:{c.lemma}"
    return None


def _paired_effect(surface: Format2Surface,
                   scope: ZoneTokens,
                   endpoints: list[TokenItem]) -> str | None:
    """A paired construction negates two spans: between its
    carriers, and after the close carrier. A lone carrier is
    a possible negation, not a fact: it negates its span only
    when the member reading is forced (every surviving
    reading of the token is the carrier reading); a competing
    reading surviving over a candidate in the span holds the
    clause."""
    for c in surface.constructions:
        if c.kind != "paired" or len(c.carriers) != 2:
            continue
        open_form, close_form = c.carriers

        def carriers(form: str,
                     zones: tuple[str, ...] = c.scope_zones
                     ) -> list[TokenItem]:
            return [tok for tok, zid in scope
                    if tok.folded == form
                    and zid in zones
                    and any(r.category == "CCONJ"
                            for r in tok.readings)]

        def forced(tok: TokenItem) -> bool:
            return bool(tok.readings) and all(
                r.category == "CCONJ" for r in tok.readings)

        opens, closes = carriers(open_form), carriers(close_form)
        scope_tokens = [tok for tok, _zid in scope]
        if opens and closes:
            o, cl = opens[0], closes[0]
            between = [t for t in scope_tokens
                       if o.index < t.index < cl.index]
            after = [t for t in scope_tokens
                     if t.index > cl.index]
            if any(t in between or t in after
                   for t in endpoints):
                return f"negated:paired:{c.id}"
        elif opens or closes:
            lone = (opens or closes)[0]
            after = [t for t in scope_tokens
                     if t.index > lone.index]
            if any(t in after for t in endpoints):
                if forced(lone):
                    return f"negated:paired:{c.id}"
                return f"hold:lone_member:{c.id}"
    return None


def _cancelled(surface: Format2Surface, scope: ZoneTokens,
               carrier_tok: TokenItem) \
        -> f2.Construction | None:
    """The cancellation construction cancelling this
    carrier, if one stands in the scope (§3.3): its frame —
    the negator form first, then the forms that complete
    it — stands contiguously in the scope with the carrier
    at the frame's head. Cancellation is declared, never
    recognised from the forms alone: no declared frame, no
    cancellation."""
    forms = [tok.folded for tok, _z in scope]
    for canc in surface.constructions:
        if canc.kind != "cancellation" or not canc.carriers:
            continue
        if canc.carriers[0] != carrier_tok.folded:
            continue
        n = len(canc.carriers)
        for k in range(len(forms) - n + 1):
            if tuple(forms[k:k + n]) == canc.carriers \
                    and scope[k][0] is carrier_tok:
                return canc
    return None


def _polarity(surface: Format2Surface, inst: Instance,
              scope: ZoneTokens,
              complex_tokens: list[TokenItem],
              obj_tok: TokenItem,
              subj_tokens: list[TokenItem],
              anchor_tok: TokenItem,
              boundary_id: str | None) -> tuple[str, list[str]]:
    """The predicate complex's polarity for an affirmative
    candidate, judged over one segment: constructions fire by
    their declared type, zones, and configuration — never by
    a token's linear position. Returns (status, effects);
    ATTESTED here means nothing in the segment negates or
    holds the candidate."""
    effects: list[str] = []
    # A construction declaring fires_after fires only in
    # the instance its boundary opens: outside that
    # configuration it is not cited by any loop below, in
    # any of its readings.
    def _in_configuration(c: f2.Construction) -> bool:
        return c.fires_after is None \
            or c.fires_after == boundary_id

    # Hold-effect and interrogative-force constructions
    # first: a clause that holds does not attest, whatever
    # else fires.
    for c in surface.constructions:
        if c.kind != "negator" or not _in_configuration(c):
            continue
        fired = bool(_carrier_tokens(c, scope)) or \
            _jointly_realised(c, scope)[0]
        if not fired:
            continue
        if c.hold_effect and (c.fires_after is None
                              or c.fires_after == boundary_id):
            return REFUSED, [*effects, f"hold:{c.id}"]
        if c.force == "interrogative":
            return UNATTESTED, [*effects, f"environment:interrogative:{c.id}"]
    # Constituent negation with a declared rescue: a rescue
    # re-scopes a carrier only over the constituent the two
    # of them bound — the material between the carrier and
    # the first rescue standing after it. A rescue standing
    # before a carrier bounds no constituent with it: it
    # neither re-scopes nor consumes that carrier, and the
    # carrier remains available to a sentence construction
    # of the same lemma. Where a rescue does bound a
    # constituent with the carrier, the predicate complex
    # is untouched, and the consumed carrier is unavailable
    # to a sentence construction of the same lemma.
    consumed: set[int] = set()
    for c in surface.constructions:
        if c.kind != "negator" or c.construction != "constituent" \
                or not c.rescue_constituent \
                or not _in_configuration(c):
            continue
        rescues = [tok for tok, _z in scope
                   if tok.folded == c.rescue_constituent]
        if not rescues:
            continue
        for carrier in _carrier_tokens(c, scope):
            canc = _cancelled(surface, scope, carrier)
            if canc is not None:
                note = f"negation:cancelled:{canc.id}"
                if note not in effects:
                    effects.append(note)
                continue
            after = [tok for tok in rescues
                     if carrier.index < tok.index]
            if not after:
                continue
            rescue = after[0]
            consumed.add(carrier.index)
            between = [tok for tok, _z in scope
                       if carrier.index < tok.index
                       < rescue.index]
            if obj_tok in between:
                return REFUSED, [*effects, f"negated:constituent:{c.id}"]
    # Determiner negation binding the candidate's object.
    bound = _determiner_binding(surface, inst, scope, obj_tok,
                                boundary_id)
    if bound is not None:
        return REFUSED, [*effects, bound]
    # Determiner negation binding the candidate's subject
    # head: a clause whose subject phrase is negated does
    # not state the affirmative proposition either.
    for st in subj_tokens:
        bound = _determiner_binding(surface, inst, scope, st,
                                    boundary_id)
        if bound is not None:
            return REFUSED, [*effects, bound]
    # Paired constructions over the candidate's endpoints.
    paired = _paired_effect(
        surface, scope, [*subj_tokens, obj_tok])
    if paired is not None:
        return REFUSED, [*effects, paired]
    # Sentence constructions and the concord collapse,
    # evaluated together over the segment: the collapse rule
    # decides how members and a governing negator compose
    # into the complex's one polarity. A copula negator is
    # a member of the sentence family for every in-instance
    # purpose (§3.3): in its own instance it is the clause's
    # sentence negation, exactly as a sentence negator's.
    sentence_fired = False
    partial_carrier = False
    for c in surface.constructions:
        if c.kind != "negator" \
                or c.construction not in ("sentence", "copula") \
                or not _in_configuration(c):
            continue
        carriers = []
        for t in _carrier_tokens(c, scope):
            if t.index in consumed:
                continue
            canc = _cancelled(surface, scope, t)
            if canc is not None:
                note = f"negation:cancelled:{canc.id}"
                if note not in effects:
                    effects.append(note)
                continue
            carriers.append(t)
        if carriers:
            sentence_fired = True
            effects.append(f"negated:sentence:{c.id}")
        elif c.carriers:
            full, partial = _jointly_realised(c, scope)
            if full:
                sentence_fired = True
                effects.append(f"negated:sentence:{c.id}")
            elif partial:
                partial_carrier = True
    members = [tok for tok, zid in scope
               if any(cc.kind == "negator"
                      and cc.construction == "concord-member"
                      and cc.lemma is not None
                      and _in_configuration(cc)
                      and zid in cc.zones
                      and any(r.lemma == cc.lemma
                              and r.satisfies(
                                  {"Polarity": "Neg"})
                              for r in tok.readings)
                      for cc in surface.constructions)]
    hold: str | None = None
    member_negates = False
    if members:
        rule = surface.concord
        if rule == "none" or rule == "doubling":
            member_negates = True
        elif rule == "non-strict":
            preverbal = any(t.index < anchor_tok.index
                            for t in members)
            if preverbal or sentence_fired:
                member_negates = True
            else:
                hold = "hold:concord_ungoverned"
        elif rule == "strict":
            if sentence_fired:
                member_negates = True
            else:
                hold = "hold:concord_strict"
    if partial_carrier and not sentence_fired:
        hold = hold or "hold:partial_carrier"
    if sentence_fired or member_negates:
        return REFUSED, [*effects, "negated:predicate_complex"]
    if hold is not None:
        return REFUSED, [*effects, hold]
    # Negation carried by the predicate complex's own
    # readings (affixal negation, a negative auxiliary in the
    # anchor zone): an affirmative candidate requires the
    # complex's surviving readings to exclude Polarity=Neg;
    # a surviving negative reading leaves the polarity
    # undetermined, and the clause holds.
    if any(r.satisfies({"Polarity": "Neg"})
           for tok in complex_tokens for r in tok.readings):
        return REFUSED, [*effects, "hold:polarity_neg_reading"]
    return ATTESTED, effects


def _agreement_outcome(surface: Format2Surface,
                       candidate: Candidate,
                       anchor_tok: TokenItem) -> str:
    """Agreement recovery for an unnamed subject:
    "bound" when some surviving anchor reading is
    bundle-compatible with some reading of the candidate's
    subject over Person/Number; "incompatible" when readings
    exist on both sides and no pair is compatible — the
    candidate cannot be the dropped subject, and the clause
    holds; "unrecovered" when either side has nothing to
    check."""
    subject_readings = f2.readings_for_token(
        surface, candidate.subject)
    anchor_readings = [r for r in anchor_tok.readings
                       if r.category in _ANCHOR_CATEGORIES]
    if not subject_readings or not anchor_readings:
        return "unrecovered"
    for a in anchor_readings:
        for s in subject_readings:
            if a.compatible(s, _SUBJECT_FEATURES):
                return "bound"
    return "incompatible"


_SUBJECT_AFFIXES: dict[int, tuple[Format2Surface,
                                  frozenset]] = {}


def _subject_affixed(surface: Format2Surface,
                     tok: TokenItem) -> bool:
    """Whether an unread token's form closes with a
    declared affix carrying the subject's own features —
    a Case=Nom or Role=Topic member of a declared affix
    chain. The forms are the pack's declared morphology,
    the same data the naming rule's citation-form path
    reads: a token the paradigm has not read is a subject
    head by that declaration when its form carries the
    subject's own closing affix, and by nothing else."""
    key = id(surface)
    hit = _SUBJECT_AFFIXES.get(key)
    if hit is None or hit[0] is not surface:
        forms = frozenset(
            _fold(m.form)
            for chain in surface.affix_chains
            for slot in chain.slots
            for m in slot.members
            if m.form and any(
                (k == "Case" and v == "Nom")
                or (k == "Role" and v == "Topic")
                for k, v in m.features))
        _SUBJECT_AFFIXES[key] = (surface, forms)
    else:
        forms = hit[1]
    return any(tok.folded.endswith(f)
               and len(tok.folded) > len(f) for f in forms)


_GENITIVE_AFFIXES: dict[int, tuple] = {}


def _genitive_dependent(surface: Format2Surface,
                        tok: TokenItem) -> bool:
    """Whether a head candidate is a genitive dependent
    of what follows rather than a phrase head. The
    genitive is the one nominal feature that makes its
    bearer a dependent of what follows instead of the
    phrase's head (_phrase_closing's doctrine). Read
    off the token's nominal readings where the paradigm
    reads it: every nominal reading is
    genitive-featured and none carries another case or
    a role. For a token the paradigm has not read, off
    the declared affix chains — the _subject_affixed
    data read for the genitive: the form closes with a
    declared genitive affix, and with no declared
    non-genitive case or role affix (a form closing
    with a real case affix is a closing token, not a
    dependent)."""
    if tok.readings:
        nominal = [r for r in tok.readings
                   if r.category in _NP_HEAD]
        if not nominal:
            return False
        return all(
            any(k == "Case" and v == "Gen"
                for k, v in r.features)
            and not any(
                (k == "Case" and v != "Gen")
                or k == "Role" for k, v in r.features)
            for r in nominal)
    key = id(surface)
    hit = _GENITIVE_AFFIXES.get(key)
    if hit is None or hit[0] is not surface:
        gen = frozenset(
            _fold(m.form)
            for chain in surface.affix_chains
            for slot in chain.slots
            for m in slot.members
            if m.form and any(
                k == "Case" and v == "Gen"
                for k, v in m.features))
        other = frozenset(
            _fold(m.form)
            for chain in surface.affix_chains
            for slot in chain.slots
            for m in slot.members
            if m.form and any(
                (k == "Case" and v != "Gen")
                or k == "Role"
                for k, v in m.features))
        _GENITIVE_AFFIXES[key] = (surface, gen, other)
    else:
        _s, gen, other = hit
    if any(tok.folded.endswith(f)
           and len(tok.folded) > len(f) for f in other):
        return False
    return any(tok.folded.endswith(f)
               and len(tok.folded) > len(f) for f in gen)


def _segment_own_subject(surface: Format2Surface,
                         template: Template,
                         segment: ZoneTokens,
                         anchor_tok: TokenItem,
                         candidate: Candidate,
                         inert: frozenset[int] = frozenset()) \
        -> bool:
    """Whether a clause segment's own pre-anchor field
    holds a subject constituent of its own: a determiner-led
    span not governed by an adposition, or a bare nominal
    head not governed by an adposition, naming neither the
    candidate's subject nor its object. A subject named in
    an earlier segment does not carry into such a segment —
    the segment's clause is another subject's, and an
    inheritance that ignored it would attest one subject's
    proposition from another subject's clause.

    The field is the segment's OWN: the material standing
    before the segment's own predicate complex. When the
    instance anchor stands in this segment, it is the
    segment's complex anchor and the field runs to it.
    When the anchor stands in an earlier segment — the
    donor path, where the judged complex is inherited —
    the field runs to the segment's own first
    finite-reading token, the anchor of the complex the
    segment itself carries; and when the segment carries
    no finite reading at all (the gapping shape), the
    whole segment is the field. Reading the field off the
    instance anchor alone left it empty by construction
    on the donor path — every token of the segment
    follows an anchor standing in an earlier segment —
    and the guard never fired there.

    A determiner-led run whose head carries no nominal
    reading — narrowed away, or never declared — forms
    no _np_spans span: that builder's head requirement
    serves binding, where acting on a headless run would
    be wrong. The field question is structural, not
    about the head's readings: a determiner standing
    ungoverned in the field leads a constituent whose
    head is the run's first head candidate that is
    not a genitive dependent — a candidate the
    genitive makes a dependent of what follows
    (_genitive_dependent) is the following head's
    material, not a head; where every candidate is a
    genitive dependent, or none follows, the head is
    the run's last candidate. A head naming neither
    endpoint is another subject's constituent
    whatever its readings. A lone determiner-shaped
    token leads nothing.

    The bare-head path admits the same unread head on
    the guard's own question: a bare token carrying no
    readings whose form closes with a declared
    nominative or topic affix (_subject_affixed) is a
    subject head for the guard, as a token with no
    readings is head material elsewhere in this file.
    The affix restriction is what makes the admission a
    statement about subjects rather than about unread
    tokens — an unrestricted admission misreads bare
    punctuation and adjunct material as subject
    heads."""
    own_anchor = next(
        (tok for tok, _z in segment if tok is anchor_tok),
        None)
    if own_anchor is None:
        own_anchor = next(
            (tok for tok, _z in segment
             if _has_finite_reading(tok.readings)), None)
    if own_anchor is None:
        pre = [tok for tok, _z in segment]
    else:
        pre = [tok for tok, _z in segment
               if tok.index < own_anchor.index]
    # The field is the segment's own material: a token
    # returned into this level by a dissolved span is
    # role-inert (§3.3, amended) — it does not stand as
    # the segment's own subject, so it is no part of the
    # field the guard reads.
    pre = [tok for tok in pre if tok.index not in inert]
    lead = _coordination_hit(
        template.coordination_markers, pre[0]) if pre else None
    if lead is not None and lead.position == "opens":
        pre = pre[1:]
    if not pre:
        return False
    subj_lemmas = endpoint_lemmas(
        surface, candidate.subject, candidate.subject_lemma)
    obj_lemmas = endpoint_lemmas(
        surface, candidate.object_, candidate.object_lemma)

    def _names(pos: int, text: str,
               lemmas: frozenset[str]) -> bool:
        # The naming question at this station is the run
        # question: the run of the field's tokens ending
        # at the head is what names, or fails to.
        return run_names_endpoint(surface, pre, pos, text,
                                  lemmas)

    def _governed(pos: int) -> bool:
        return pos > 0 and any(
            r.category == "ADP" for r in pre[pos - 1].readings)

    spans = _np_spans(pre)
    in_span = {p for s in spans for p in s}
    for s in spans:
        if _governed(s[0]):
            continue
        head_pos = next(
            (p for p in reversed(s)
             if any(r.category in _NP_HEAD
                    for r in pre[p].readings)),
            s[-1])
        if not _names(head_pos, candidate.subject,
                      subj_lemmas) \
                and not _names(head_pos, candidate.object_,
                               obj_lemmas):
            return True
    # Determiner-led runs _np_spans does not return (their
    # head carries no nominal reading): the run continues
    # over noun-phrase material to its head — the first
    # head candidate (a token with a nominal reading, or
    # a token with no readings at all) that is not a
    # genitive dependent of what follows it.
    pos = 0
    while pos < len(pre):
        if pos in in_span or _governed(pos) or not any(
                r.category == "DET" for r in pre[pos].readings):
            pos += 1
            continue
        head_at = None
        last_at = None
        j = pos + 1
        while j < len(pre):
            readings = pre[j].readings
            if any(r.category in _NP_HEAD
                   for r in readings) or not readings:
                last_at = j
                if not _genitive_dependent(surface, pre[j]):
                    head_at = j
                    break
            elif not _continues_np(readings):
                break
            j += 1
        if head_at is None:
            head_at = last_at
        if head_at is None:
            pos += 1
            continue
        in_span.update(range(pos, head_at + 1))
        if not _names(head_at, candidate.subject,
                      subj_lemmas) \
                and not _names(head_at, candidate.object_,
                               obj_lemmas):
            return True
        pos = head_at + 1
    for pos, tok in enumerate(pre):
        if pos in in_span or _governed(pos):
            continue
        if not any(r.category in ("NOUN", "PROPN")
                   for r in tok.readings) and not (
                       not tok.readings
                       and _subject_affixed(surface, tok)):
            continue
        if tok.readings and all(
                _reading_governed(r) for r in tok.readings
                if r.category in _NP_HEAD):
            # The unified governance rule (§3.2, subject
            # availability): a bare head every nominal
            # reading of which is governed — an oblique
            # case, a governed role — is a governed
            # argument of the segment's clause, not its
            # subject. The adposition half of the rule is
            # the _governed check above; this is its
            # feature half, which this loop did not read.
            continue
        if not _names(pos, candidate.subject, subj_lemmas) \
                and not _names(pos, candidate.object_,
                               obj_lemmas):
            return True
    return False


def _reading_governed(reading: Reading) -> bool:
    """A reading governed in the feature realisation of
    governance: it carries an oblique case — a ``Case``
    value other than the subject's own ``Nom`` — or a
    governed role — a ``Role`` value other than the
    subject's own ``Topic``. A reading carrying neither
    feature, or carrying only the subject's own values,
    is ungoverned. The values named are the subject's
    own role data (§2.4); every other value the pack's
    declared vocabulary assigns to those features is a
    governed value."""
    return any(
        (name == "Case" and value != "Nom")
        or (name == "Role" and value != "Topic")
        for name, value in reading.features)


def _bare_run_start(zt: list[TokenItem], pos: int,
                    comma_signals) -> int:
    """The first position of the bare phrase the token at
    ``pos`` heads, for governance reading (§3.2): the
    maximal phrase the chain reading (§3.4) draws for
    that head, read from its head end. The phrase extends
    leftwards over every token that stands inside a
    nominal phrase without closing one — continuation
    material (a determiner, adjective or numeral
    reading), dependent-shaped nominal material (a bare
    form, or a genitive form: a possessor or modifier
    dependent of the head), and material the pack does
    not read, whose closing evidence, where its form
    carries it, is read as the readings are read — and
    it stops at a token that closes a phrase of its own
    (a nominal carrying the phrase's own case or role,
    by reading or by declared form bundle), at material
    that is no phrase material at all, at the comma (the
    boundary signal the constituency reading honours),
    or at the zone's left edge. A phrase's own pre-head
    material is nominal-shaped by nature; a run that
    stopped at it would start inside the phrase, and the
    token read as the phrase's governor would be the
    phrase's own material."""
    start = pos
    j = pos - 1
    while j >= 0:
        tok = zt[j]
        if tok.text in comma_signals \
                or not _phrase_material(tok.readings) \
                or _token_closing_ev(tok):
            break
        start = j
        j -= 1
    return start


def _constituent_start(zt: list[TokenItem],
                       spans: list[list[int]],
                       pos: int,
                       comma_signals) -> int:
    """The first position of the constituent the token at
    ``pos`` stands in, for governance reading: the
    determiner-led run of the noun-phrase span containing
    it that the token itself stands in, or — standing
    bare — the bare run it terminates.

    A span is not necessarily its head's own noun phrase:
    the span construction continues over any
    determiner-shaped material standing before the head,
    so a foreign determiner-led constituent — a relative
    pronoun's phrase, fronted inside the clause the head
    belongs to — can be merged into the head's span. That
    material is not the head's noun phrase, and its
    governor does not govern the head (§3.2, as amended):
    within a span, a determiner-led run begins at each
    token carrying a determiner reading, and the
    constituent a token is read through is the run
    containing it — for the head, the last determiner-led
    run within the span, the one terminating at the head.
    The span construction itself is unchanged:
    protection, narrowing and binding act on the merged
    span; only the availability rule's constituent
    reading is amended."""
    for span in spans:
        if span and span[0] <= pos <= span[-1]:
            start = span[0]
            for p in span:
                if p > pos:
                    break
                if any(r.category == "DET"
                       for r in zt[p].readings):
                    start = p
            return start
    return _bare_run_start(zt, pos, comma_signals)


def _passive_frame(surface: Format2Surface, inst: Instance,
                   anchor_tok: TokenItem) \
        -> f2.Construction | None:
    """The passive frame this instance stands in, if any:
    a declared frame (§2.2) whose auxiliary lemma the
    instance's anchor carries, with a participle
    occurrence standing in the frame's declared remainder
    zone. The distinguishing datum is the auxiliary in
    combination with the participle — the participle
    alone stands in the active perfect too, under a
    different auxiliary. A pack that declares no passive
    frame recognises no passive instance."""
    for frame in surface.constructions:
        if frame.kind != "passive_frame" \
                or len(frame.zones) != 2:
            continue
        anchor_zone_id, remainder_zone_id = frame.zones
        if inst.template.anchor_zone().id != anchor_zone_id:
            continue
        if not any(r.lemma == frame.lemma
                   and r.category in _ANCHOR_CATEGORIES
                   for r in anchor_tok.readings):
            continue
        if any(r.category in _ANCHOR_CATEGORIES
               and r.satisfies({"VerbForm": "Part"})
               for tok in inst.zone_tokens(remainder_zone_id)
               for r in tok.readings):
            return frame
    return None


def _subject_available(frame: f2.Construction | None,
                       toks: ZoneTokens,
                       zt: list[TokenItem],
                       spans: list[list[int]], pos: int,
                       tok: TokenItem,
                       lemmas: frozenset[str],
                       adp_channel: bool = True,
                       *, comma_signals) -> bool:
    """Subject availability (§3.2): whether the naming of
    the candidate's subject by the token at ``pos`` of
    the zone token list ``zt`` may fill the subject
    role. A naming is governed — and so unavailable —
    when it is governed on every path by which it names:

    - feature governance: every reading under which the
      token names the endpoint is governed (an oblique
      case or a governed role on the naming readings
      themselves — the postposition a Korean noun chain
      writes onto its head's readings). A naming by form
      — the citation-form path, under which the token
      carries no naming readings — is governed by the
      declared affixes closing the token's form, carrying
      the features the pack's chain data assigns them:
      the same datum the naming rule itself reads;
    - adposition governance: the token's constituent —
      the determiner-led run of the span it stands in,
      or the bare run it terminates — is immediately
      preceded in the instance by a token carrying an
      adposition reading, whatever the head's own
      features say. For a postpositional pack the
      governor also stands after the constituent, and
      tokenisation sometimes leaves it as its own token
      (after punctuation): a bare declared-affix token
      standing immediately after the naming token, whose
      declared features govern, governs the naming.

    A governed naming still names the endpoint for every
    other purpose: availability constrains role filling,
    not naming. The one declared route back is the
    passive frame: in a passive instance, a naming
    governed by the frame's declared agent governor —
    and by no other governor — is available, the agent
    being the passive proposition's demoted subject.

    The adposition read is completed at the constituent's
    left boundary, at the one position this read consults:
    the token standing immediately before the
    constituent — the governor-candidate position. Where
    that token is a word carrying no evidence the judge
    reads — no readings, and no declared form bundle
    closing its form — the read cannot be completed: an
    evidence-free token in the governor's position is not
    evidence of no governance. The naming is then not
    subject-available — attestation requires the
    attesting configuration forced (§1.2), and
    "ungoverned" is not forced where the deciding token
    carries no evidence. (The completion does not extend
    to an undeciding token absorbed at the constituent's
    own first token; that position is named and
    unimplemented — the residual recorded with this
    premise's pass.) (A token whose
    evidence the pack writes in a form bundle — the
    Korean chain channel — is decided by that bundle,
    as everywhere else in the judge; the bundle is
    read, not unread.) The passive-frame route back is
    unaffected in shape: it rescues a naming governed
    by the frame's declared, read agent governor, and
    an evidence-free boundary token matches no
    declaration. The completion is the adposition
    half's own: it applies where the surface declares
    the adposition channel the half reads
    (``adp_channel``). Where no adposition reading is
    declared, the half is vacuous — there is no
    adposition governance to fail to exclude — and the
    boundary tokens are decided by the halves that do
    read them, as before."""
    if lemmas:
        naming = [r for r in tok.readings
                  if r.lemma in lemmas]
    else:
        # The citation-form path names by form, not by a
        # reading: the token's readings as a whole are
        # what governance can read. A token carrying no
        # readings is evidenced by its form instead —
        # the declared affixes closing it, read below.
        naming = list(tok.readings)
    feature_governed = bool(naming) and all(
        _reading_governed(r) for r in naming)
    if not feature_governed and not naming:
        bundle = _token_form_bundle(tok)
        if bundle is not None and _bundle_governed(bundle):
            feature_governed = True
    start = _constituent_start(zt, spans, pos,
                               comma_signals)
    first = zt[start]
    governor: TokenItem | None = None
    for other, _zid in toks:
        if other.index >= first.index:
            break
        governor = other
    adp_governor = governor if governor is not None and any(
        r.category == "ADP" for r in governor.readings) \
        else None

    def _boundary_undeciding(t: TokenItem | None) -> bool:
        if t is None or t.readings:
            return False
        if not any(ch.isalnum() for ch in t.text):
            return False
        return not _token_form_bundle(t)

    boundary_unread = adp_channel and _boundary_undeciding(
        governor)
    follow_governor = None
    after = min((o for o, _z in toks if o.index > tok.index),
                key=lambda o: o.index, default=None)
    if after is not None and _bare_affix_governed(after):
        follow_governor = after
    if not feature_governed and adp_governor is None \
            and follow_governor is None \
            and not boundary_unread:
        return True
    if frame is None:
        return False
    if adp_governor is not None \
            and isinstance(frame.agent_governor, str) \
            and any(r.category == "ADP"
                    and r.lemma == frame.agent_governor
                    for r in adp_governor.readings):
        return True
    if feature_governed \
            and isinstance(frame.agent_governor, tuple) \
            and naming and all(
                r.satisfies(dict(frame.agent_governor))
                for r in naming):
        return True
    return False


# ------------------------------------------------------------------
# Endpoint headship: an endpoint is the head of the argument
# constituent its zone stands for (§3.4). Acceptance requires
# that the token naming the endpoint head that constituent,
# read by the nominal-phrase reading itself; a constituent
# that opens inside an already-open constituent is a dependent
# of it, not an argument of the clause, and its head names no
# endpoint. The check is an attestation-only downgrade,
# composed after the instance's own judgement — and, at a
# block's composition site, after the block's conversions:
# it removes attestations and never touches a refusal.
# ------------------------------------------------------------------


def _unread_head(cands):
    """Election over material the pack does not read:
    the head is the first full nominal form among the
    phrase's capitalised candidates. An abbreviation
    (an all-capitals candidate) is a naming form, not
    a head over other material: where any other
    candidate stands with it, it is that material's
    modifier or apposition and is passed over, and
    the head is elected from the remaining candidates
    — the first full nominal form among them, or,
    where they carry no capitalised full form, the
    first of them. Uncapitalised material standing
    after an elected capitalised head is the phrase's
    tail and is never elected over it. A phrase whose
    candidates are all abbreviations elects the first
    of them; a phrase with no capitalised candidate
    returns None and the caller keeps the closing-
    token reading."""
    caps = [t for t in cands if t.text[:1].isupper()]
    if not caps:
        return None
    full = [t for t in caps if not t.text.isupper()]
    if full:
        return full[0]
    rest = [t for t in cands if not t.text.isupper()]
    return rest[0] if rest else caps[0]


def _constituent_head(phrase, span=False, close_ev=False):
    """The head of one nominal phrase. A determiner-led
    span's head is its last read candidate (the pack's
    grammar is right-headed over the material it
    reads; an unread candidate is not promoted over a
    read one). A bare phrase's head is its closing
    token (§3.4's chain reading) — except where the
    pack reads no head in the phrase: then the head
    is elected over the unread material by
    _unread_head (the first full nominal form
    among the capitalised candidates)."""
    if not phrase:
        return None
    if (_token_closing_ev(phrase[-1]) if close_ev
            else _phrase_closing(phrase[-1].readings)):
        return phrase[-1]
    cands = [t for t in phrase
             if _is_head_candidate(t.readings)
             and not (t.readings and all(
                 r.category in ("NUM", "DET")
                 for r in t.readings))]
    if not cands:
        return None
    if span:
        read = [t for t in cands if any(
            r.category in _NP_HEAD for r in t.readings)]
        if read:
            return read[-1]
        u = _unread_head(cands)
        return u if u is not None else cands[-1]
    if not any(any(r.category in _NP_HEAD
                   for r in t.readings) for t in cands):
        u = _unread_head(cands)
        if u is not None:
            return u
    return phrase[-1] if _is_head_candidate(
        phrase[-1].readings) and not (
            phrase[-1].readings and all(
                r.category in ("NUM", "DET")
                for r in phrase[-1].readings)) else cands[-1]


def _field_constituents(seq, comma_signals,
                        inert=frozenset(), close_ev=False):
    """The nominal constituents over a field, as dicts
    {tokens, head, dependent, zones, unread, chained,
    det_led, head_unread}. seq is a list of (token,
    zone_id) pairs in sentence order.
    Constituency is §3.4's own reading
    (_nominal_phrases), read per comma-delimited
    stretch (the comma is a declared boundary signal,
    never phrase material); the gate adds only what
    the reading does not carry: whether a phrase is
    governed into a phrase already open in its zone
    (a dependent — the of-phrase inside the object
    phrase, the zu-phrase inside a determiner-led
    phrase whose head has not yet appeared), read off
    the separators before it: an adposition among them
    governs, and the phrase is a dependent when phrase
    material of its zone precedes it with no
    non-adposition separator of that zone between. A
    governed phrase that opens its zone's first phrase
    is the clause's own prepositional argument and is
    no dependent (haften für, erfolgt auf). The open
    state is also read over the whole field: a governed
    phrase carrying no determiner of its own that the
    field leaves open — phrase material precedes it in
    the field with no closing token between — is a
    dependent of that material whatever zone either
    stands in (a name's governed tail the layout split
    across zones is the name's own material, not a free
    constituent). A phrase no token of which the pack
    reads is marked unread: the layer draws no boundary
    inside it. Two constituency clauses at the split's
    own joints: a constituent of determiner material
    only, with no head of its own, bounds no
    constituent — in §3.4's reading a genitive form is
    dependent-shaped, a dependent of what follows, and
    the determiner that trails a phrase in that
    reading determines the material that follows it;
    such a fragment is dropped from the constituency,
    and the constituent standing immediately after it
    carries its case evidence (recorded as
    lead_tokens). And a suspended coordination is read
    over the whole comma-segmented span: a
    determiner-led constituent whose head the pack
    does not read — an unread head carries no closing
    feature, so the phrase does not close — stays open
    through comma-bound members that are themselves
    lone unread nominal tokens, and closes at the
    coordination-joined phrase, whose head heads the
    whole span."""
    zone_of = {t.index: z for t, z in seq}
    toks = [t for t, _z in seq]
    ptoks = [TokenItem(
        t.text, t.index,
        frozenset({Reading("", "VERB", ())})
        if t.index in inert else t.readings,
        t.form_bundle, t.affix_bundle)
        for t in toks]
    # per-position open state of the position's zone,
    # scanned in field order (a comma is neutral); the
    # same scan over the whole field, for the governed
    # bare phrase the layout split across zones
    open_state = {}
    open_zone: dict = {}
    field_open_state = {}
    field_open = False
    for i, tok in enumerate(toks):
        open_state[i] = bool(open_zone.get(zone_of[tok.index]))
        field_open_state[i] = field_open
        if tok.text in comma_signals:
            continue
        if _phrase_material(tok.readings) or any(
                r.category == "PRON" for r in tok.readings):
            open_zone[zone_of[tok.index]] = True
            field_open = True
        elif not any(r.category == "ADP"
                     for r in tok.readings):
            open_zone[zone_of[tok.index]] = False
            field_open = False
    # §3.4 phrases per comma-delimited stretch,
    # positions into seq
    raw = []
    stretch: list = []

    def flush():
        if not stretch:
            return
        sub = [ptoks[p] for p in stretch]
        for positions, _h in _nominal_phrases(
                sub, close_ev=close_ev):
            raw.append([stretch[p] for p in positions])
        stretch.clear()

    for i, tok in enumerate(toks):
        if tok.text in comma_signals:
            flush()
        else:
            stretch.append(i)
    flush()
    # a determiner token inside a phrase opens a new
    # phrase (a determiner-led phrase never continues
    # a bare one)
    split = []
    for positions in raw:
        start = 0
        for j in range(1, len(positions)):
            if any(r.category == "DET"
                   for r in toks[positions[j]].readings):
                split.append(positions[start:j])
                start = j
        split.append(positions[start:])
    raw = split
    span_pos = {tuple(s) for s in _np_spans(ptoks)}
    out = []
    prev_end = -1
    for positions in raw:
        phrase = [toks[p] for p in positions]
        between = toks[prev_end + 1:positions[0]]
        governor = any(
            any(r.category == "ADP" for r in t.readings)
            for t in between)
        joined = any(
            any(r.category == "CCONJ" for r in t.readings)
            for t in between) and not any(
            _has_finite_reading(t.readings)
            for t in between)
        is_span = tuple(positions) in span_pos or (
            positions and tuple(
                p for p in positions) in span_pos)
        head = _constituent_head(phrase, span=is_span,
                                 close_ev=close_ev)
        det_led = bool(phrase) and any(
            r.category == "DET" for r in phrase[0].readings)
        head_unread = head is not None and not head.readings
        if joined and out and not governor                 and ((out[-1]["det_led"]
                      and out[-1]["head_unread"]
                      and not det_led)
                     or out[-1]["dependent"]):
            # a determiner-led phrase whose head the pack
            # does not read does not close where a
            # coordination follows into a bare phrase:
            # the determiner's constituent is read through
            # the coordination, and the closing phrase's
            # head is the constituent's head — the
            # suspended-member reading (the Risiko- member
            # of the class rows). A coordination that
            # continues a dependent phrase is inside that
            # phrase: the governor governs the whole
            # coordination, and the closing phrase does
            # not stand free of the dependence. Any other
            # coordination joins two constituents, each
            # its own: §3.4's chain is a graph of conjunct
            # constituents, never one constituent headed
            # by its closing conjunct.
            prev = out[-1]
            prev["tokens"] += phrase
            prev["zones"] |= {zone_of[t.index]
                              for t in phrase}
            prev["head"] = head
            prev["head_unread"] = head_unread
            prev["joined"] = True
            prev["susp_open"] = False
            prev["unread"] = prev["unread"] and all(
                not t.readings for t in phrase)
            prev_end = positions[-1]
            continue
        if joined and out and not governor:
            # an open conjunct: the phrase a coordination
            # marker follows is read from its first
            # candidate — its head stands before the
            # marker
            prev = out[-1]
            cands = [t for t in prev["tokens"]
                     if _is_head_candidate(t.readings)
                     and not (t.readings and all(
                         r.category in ("NUM", "DET")
                         for r in t.readings))]
            if cands:
                prev["head"] = cands[0]
                prev["head_unread"] = not cands[0].readings
        if not joined and out and not governor \
                and out[-1].get("susp_open") \
                and any(t.text in comma_signals
                        for t in between) \
                and not any(
                    any(r.category == "CCONJ"
                        for r in t.readings)
                    for t in between) \
                and len(phrase) == 1 \
                and not phrase[0].readings \
                and phrase[0].text[:1].isupper():
            # a comma-bound suspended member: a
            # determiner-led constituent whose head the
            # pack does not read does not close at the
            # comma the written form requires — the
            # suspension is read over the whole
            # comma-segmented coordination span, and a
            # lone unread nominal token bound by the
            # commas is a member of the open span, not
            # a constituent of its own; the span closes
            # at the coordination-joined phrase above,
            # whose head heads the whole
            prev = out[-1]
            prev["tokens"] += phrase
            prev["zones"] |= {zone_of[t.index]
                              for t in phrase}
            prev["head"] = head
            prev["head_unread"] = head_unread
            prev["unread"] = prev["unread"] and all(
                not t.readings for t in phrase)
            prev_end = positions[-1]
            continue
        out.append({
            "tokens": phrase,
            "head": head,
            "zones": {zone_of[t.index] for t in phrase},
            "dependent": governor
            and (open_state[positions[0]]
                 or (field_open_state[positions[0]]
                     and not any(
                         any(r.category == "DET"
                             for r in t.readings)
                         for t in phrase))),
            "unread": all(not t.readings for t in phrase),
            "joined": False,
            "chained": bool(joined and out and not governor),
            "det_led": det_led,
            "head_unread": head_unread,
        })
        # a determiner-led constituent whose head the
        # pack does not read does not close: it stands
        # open for the suspended-coordination readings
        # (the coordination-joined closing above, and
        # the comma-bound members of the span)
        out[-1]["susp_open"] = bool(
            det_led and head_unread
            and not out[-1]["dependent"])
        prev_end = positions[-1]
    # a determiner fragment — a constituent of
    # determiner material only, with no head of its
    # own — bounds no constituent: the determiner is
    # dependent-shaped material, a dependent of what
    # follows (§3.4's genitive reading), and the gate's
    # mid-phrase split may not manufacture a free
    # fragment out of it. The fragment is dropped; the
    # constituent standing immediately after it — the
    # material the determiner determines — carries its
    # case evidence as lead_tokens. A fragment nothing
    # follows bounds nothing and evidences nothing.
    bounded = []
    pending: list = []
    for c in out:
        if c["head"] is None and c["tokens"] and all(
                t.readings and all(
                    r.category == "DET"
                    for r in t.readings)
                for t in c["tokens"]):
            pending.extend(c["tokens"])
            continue
        if pending:
            if c["tokens"] and c["tokens"][0].index                     == pending[-1].index + 1:
                c["lead_tokens"] = pending + c.get(
                    "lead_tokens", [])
            pending = []
        bounded.append(c)
    return bounded


def _gk_delimited(c) -> bool:
    """The constituent is bounded by the readings:
    determiner-led (its own determiner, or the
    determiner material the reader folds into it as
    lead_tokens), or governed (a dependent — its
    boundary drawn by the governor that governs it),
    or closed by its head's own case or role, or a
    lone token standing as its own phrase, or drawn
    in full by the readings (see _gk_drawn_in_full).
    The head's closing case or role is read off its
    drawn evidence: its readings, or — where the pack
    does not read the head — the declared affixes
    closing its form, under the discipline stated at
    the clause itself.
    """
    if c.get("det_led") or c.get("lead_tokens"):
        return True
    if c["dependent"]:
        return True
    if len(c["tokens"]) == 1:
        return True
    head = c["head"]
    if head is not None \
            and _phrase_closing(head.readings):
        return True
    if head is not None and _token_closing_ev(head) \
            and any(k == "Case" for k, _v
                    in (_token_form_bundle(head) or ())) \
            and all(not _token_closing_ev(t)
                    for t in c["tokens"] if t is not head):
        # A head's form-evidence closure delimits the
        # constituent only when the closure carries a
        # case — a bare role strip (the quotative
        # adnominal's topic-shaped tail) delimits
        # nothing — and is the constituent's sole
        # closure: a run closed twice is two phrases
        # the reading did not separate, and no boundary
        # inside it is drawn by the head's evidence.
        return True
    return _gk_drawn_in_full(c)


def _gk_drawn_in_full(c) -> bool:
    """The phrase is drawn in full by the readings:
    every token of it is read, and its closing head
    — the phrase's last token, the head §3.4's
    bare-phrase reading elects — carries a nominal
    reading. Such a phrase is bounded by its head
    whether or not the head carries the phrase's
    case or role: where a language's nominal
    readings carry no case or role there is no
    closing feature for the head to carry, and the
    bound the readings draw is the head itself,
    elected exactly as §3.4 elects it. A phrase
    over material the readings do not read in full
    is not drawn in full, however its head reads."""
    head = c["head"]
    return bool(head is not None
                and head is c["tokens"][-1]
                and any(r.category in _NP_HEAD
                        for r in head.readings)
                and all(t.readings for t in c["tokens"]))


def _gk_swallowed(obj_const, obj_tok, subj_tokens=()) -> bool:
    """The object constituent is unread, the object
    token is its own head, and the subject token
    stands inside it — the constituent the anchoring
    assigned wholesale to the subject. It is not
    decomposed for either endpoint. The swallow holds
    only where the layer delimits nothing in the
    constituent: a case-closed unread phrase is
    delimited, and the gate may judge inside it."""
    return bool(obj_const is not None
                and obj_const["unread"]
                and not _gk_delimited(obj_const)
                and obj_const["head"] is obj_tok
                and any(t is s for t in obj_const["tokens"]
                        for s in subj_tokens))


def _subject_headship_shipped(zt, tok, comma_signals,
                              inert=frozenset()) -> bool:
    """The shipped gate (baseline eafab62), kept in the
    SAT prototype as the fallback for fields in which no
    constituent carries the subject's own evidence."""
    if tok.readings and all(r.category == "PRON"
                            for r in tok.readings):
        return True
    for c in _field_constituents(
            [(t, None) for t in zt], comma_signals, inert):
        if any(t is tok for t in c["tokens"]):
            if not _gk_delimited(c):
                return True
            return c["head"] is tok
    return False


def _subject_headship(zt, tok, comma_signals,
                      inert=frozenset()) -> bool:
    """The token saturates the subject role only by
    heading the subject constituent of its field, read
    over the subject zone's tokens (SAT prototype):
    constituents are drawn with the judge's full
    closing evidence (the evidence §3.2's governance
    read closes on); constituents joined by comma or
    coordination gaps alone — the earlier of them
    non-final, its head carrying no closing evidence —
    form one group; and the subject constituent is the
    first non-dependent group whose head constituent
    carries the subject's own evidence — a nominative
    case or a topic role, the two values governance
    exempts as the subject's own (§2.4), in field order: the
    evidence does not rank them, and a later group
    carrying either value is another constituent of
    the field, not the subject's. The evidence is the
    constituent's, read off the constituent as a whole:
    its head, by reading or by the declared affixes
    closing the head's form, and the determiner
    material the constituent is led by — the bearers
    the object gate's case evidence reads, and the
    place a pack's grammar may write a phrase's case
    (a fusional pack writes it on the determiner; an
    agglutinative pack closes it on the head's form).
    The governed exception in the no-evidence fallback
    reads the same constituent evidence.
    The token saturates by heading that group, by
    heading one of its member constituents (a
    chain-mate conjunct), or by heading a comitative
    or coordination-joined constituent standing
    immediately before it. A pronoun heads itself.
    The election is a refusal ground only: a token it
    admits still answers to the shipped gate's verdict
    on the field's other delimited constituents.
    Where no group in the field carries the subject's
    own evidence, the subject constituent is not
    identified by the reading — except that a token
    standing in a group whose head is governed stands
    in another role's constituent, positively read,
    and does not saturate; every other such field is
    decided by the shipped gate's abstention."""
    if tok.readings and all(r.category == "PRON"
                            for r in tok.readings):
        return True
    consts = _field_constituents(
        [(t, None) for t in zt], comma_signals, inert,
        close_ev=True)
    if not consts:
        return False
    pos = {t.index: i for i, t in enumerate(zt)}

    def gap(a, b):
        lo = max(pos[t.index] for t in a["tokens"])
        hi = min(pos[t.index] for t in b["tokens"])
        return zt[lo + 1:hi]

    def joinable(a, b):
        if a["dependent"] or b["dependent"]:
            return False
        if a["head"] is not None \
                and _token_closing_ev(a["head"]):
            return False
        g = gap(a, b)
        if not g:
            return False
        commas = sum(1 for t in g
                     if t.text in comma_signals)
        cconj = sum(1 for t in g if any(
            r.category == "CCONJ" for r in t.readings))
        return commas + cconj == len(g) and cconj <= 1

    groups: list[list] = []
    for c in consts:
        if groups and joinable(groups[-1][-1], c):
            groups[-1].append(c)
        else:
            groups.append([c])

    def constituent_pairs(c):
        """The Case/Role evidence of a constituent,
        read off its head and its own determiner
        material — the bearers the object gate's case
        evidence reads (case_vals): the head's readings
        and the declared affixes closing its form, the
        readings of the determiner tokens the
        constituent is led by, and any lead tokens the
        constituency dropped as a fragment of it. Never
        off a modifier inside the constituent."""
        pairs = set()
        head = c["head"]
        if head is not None:
            for r in head.readings:
                if r.category in _NP_HEAD:
                    pairs.update(
                        (k, v) for k, v in r.features
                        if k in ("Case", "Role"))
            bundle = _token_form_bundle(head)
            if bundle:
                pairs.update(
                    (k, v) for k, v in bundle
                    if k in ("Case", "Role"))
        probe = [t for t in c["tokens"]
                 if any(r.category == "DET"
                        for r in t.readings)]
        probe += c.get("lead_tokens", [])
        head_readings = [r for r in head.readings
                         if r.category in _NP_HEAD] \
            if head is not None else []
        for t in probe:
            if t is None or t is head:
                continue
            for r in t.readings:
                # A determiner reading is the phrase's
                # evidence only under a reading
                # bundle-compatible with the head's
                # nominal readings — §3.3's head-selection
                # discipline, the design's own narrowing
                # (§1.3), tested as _determiner_binding
                # tests it: "der"
                # before a feminine head carries no
                # masculine nominative evidence. An
                # unread head carries no reading the
                # determiner's could fail to match, so
                # every determiner reading contributes.
                if head_readings and not any(
                        _compatible(hr, r)
                        for hr in head_readings):
                    continue
                pairs.update(
                    (k, v) for k, v in r.features
                    if k in ("Case", "Role"))
        return pairs

    def group_pairs(g):
        """The Case/Role evidence of a constituent
        group: the union over its member constituents,
        each read as constituent_pairs reads it. The
        group is the constituent the election judges;
        a chain's members carry the group's case
        jointly, and a member the draw has joined to
        the group does not silence the evidence of the
        members before it."""
        pairs = set()
        for c in g:
            pairs.update(constituent_pairs(c))
        return pairs

    def subject_evidence(g):
        """'nom' / 'topic' / None: the subject's own
        evidence on the group — a nominative case or a
        topic role, carried by a member constituent's
        head (by reading or by the declared affixes
        closing its form) or by a member constituent's
        own determiner material, which is where a
        pack's grammar may write a phrase's case. The
        union is consulted only for a group whose last
        member has a head: a headless-final group
        returns None under either read."""
        if g[-1]["head"] is None:
            return None
        pairs = group_pairs(g)
        if ("Case", "Nom") in pairs:
            return "nom"
        if ("Role", "Topic") in pairs:
            return "topic"
        return None

    def comitative(head) -> bool:
        if head is None:
            return False
        if _comitative_head(head):
            return True
        bundle = _token_form_bundle(head)
        return bundle is not None \
            and ("Case", "Com") in bundle

    elected = None
    for g in groups:
        if g[-1]["dependent"]:
            continue
        if subject_evidence(g) is not None:
            elected = g
            break
    if elected is None:
        # No group carries the subject's own evidence.
        # A token standing in a group whose head is
        # governed stands in another role's constituent,
        # positively read: it does not saturate. Any
        # other field is one the reading does not
        # identify a subject constituent in, and the
        # shipped gate's abstention decides.
        for g in groups:
            if any(t is tok for c in g
                   for t in c["tokens"]):
                head = g[-1]["head"]
                if head is not None:
                    # The governed read is the same
                    # constituent read as the election's:
                    # the group's head constituent as a
                    # whole — its head and its own
                    # determiner material. Governance is
                    # the forced direction (§3.2: a naming
                    # is governed when every path is): the
                    # constituent is governed when its
                    # evidence admits no subject value and
                    # carries governed values — a syncretic
                    # bearer that still admits the
                    # subject's own value does not govern.
                    pairs = group_pairs(g)
                    governing = {
                        (k, v) for k, v in pairs
                        if (k == "Case" and v != "Nom")
                        or (k == "Role" and v != "Topic")}
                    # A group whose head is governed
                    # only comitatively is a coordination
                    # chain, and a member's saturation is
                    # the chain doctrine's question, not
                    # governance's.
                    if governing and governing != {
                            ("Case", "Com")} \
                            and ("Case", "Nom") not in pairs \
                            and ("Role", "Topic") not in pairs:
                        return False
                break
        return _subject_headship_shipped(
            zt, tok, comma_signals, inert)
    head = elected[-1]["head"]
    admitted = tok is head \
        or any(c["head"] is tok for c in elected)
    ei = next(i for i, g in enumerate(groups)
              if g is elected)
    if not admitted and ei > 0:
        prev = groups[ei - 1]
        if comitative(prev[-1]["head"]) \
                and prev[-1]["head"] is tok:
            admitted = True
        else:
            g = gap(prev[-1], elected[0])
            if g and all(
                    t.text in comma_signals or any(
                        r.category == "CCONJ"
                        for r in t.readings) for t in g) \
                    and any(r.category == "CCONJ"
                            for t in g for r in t.readings) \
                    and any(c["head"] is tok for c in prev):
                admitted = True
    if not admitted:
        # The subject constituent is identified and the
        # token does not head it: it does not saturate.
        return False
    # The token heads the subject constituent. The
    # election adds this refusal ground only; every
    # refusal the shipped gate reaches on the field's
    # other delimited constituents stands, so admission
    # is the shipped gate's verdict.
    return _subject_headship_shipped(
        zt, tok, comma_signals, inert)


def _object_headship(inst, toks, home, obj_tok,
                     subj_tokens, inert,
                     complex_zone_ids, comma_signals,
                     seg_ctx=None) -> bool:
    """The object token heads the object argument
    constituent of its segment. Constituency is read
    over the whole instance (a coordination
    constituent spans the segment split its marker
    causes); the subject token anchors its own
    constituent — a phrase containing it whose head
    is not the object token is the subject's
    constituent whole, however the anchoring cut
    would fragment it; a phrase headed by the object
    token closes at the subject token, and the
    material after it is read as the phrases that
    follow. The election: the first headed,
    non-dependent constituent intersecting the home
    segment that is none of the exclusions — not the
    subject's, not an other-clause constituent
    (clause membership reckoned from the anchor's
    own segment), not a role-marked constituent (its
    head or its determiner carrying a case that
    marks a role other than the object's) — fills
    the object role, and the endpoint must head it,
    or head a chain-mate conjunct of it that is
    itself none of the exclusions. A pronoun endpoint
    names itself. An endpoint standing in no nominal
    phrase (a bare adverbial the template itself
    authored) is no headship question."""
    if obj_tok.readings and all(
            r.category == "PRON" for r in obj_tok.readings):
        return True
    seq = [(tok, zid) for tok, zid in toks]
    consts = _field_constituents(seq, comma_signals, inert)
    # anchor the subject's constituent at its token
    anchored = []
    for c in consts:
        hits = [i for i, t in enumerate(c["tokens"])
                for s in subj_tokens if t is s]
        if hits and (c.get("joined") or any(
                any(r.category == "CCONJ" for r in t.readings)
                for t in c["tokens"])):
            anchored.append({**c, "subject": True})
            continue
        if hits and c["unread"] and not _gk_delimited(c):
            # a constituent the pack does not read and
            # the layer does not delimit is not
            # decomposed by the gate: the phrase
            # containing the subject token is the
            # subject's constituent whole
            anchored.append({**c, "subject": True})
            continue
        if hits and c["head"] is not None                 and c["head"] is not obj_tok:
            # the phrase's head is not the object
            # token: the subject token the phrase
            # holds is the subject's own material,
            # and the phrase is the subject's
            # constituent whole, its tail the
            # subject's own material, however the
            # anchoring cut would fragment it — a
            # phrase headed by the object token
            # itself is cut below, its non-subject
            # part still the object's to attest
            anchored.append({**c, "subject": True})
            continue
        if hits:
            cut = max(hits) + 1
            head_part = c["tokens"][:cut]
            anchored.append({**c, "tokens": head_part,
                             "head": _constituent_head(head_part),
                             "subject": True})
            rest = c["tokens"][cut:]
            if rest:
                for c2 in _field_constituents(
                        [(t, next(z for u, z in seq
                                  if u is t))
                         for t in rest], comma_signals,
                        inert):
                    anchored.append({**c2, "subject": False})
        else:
            anchored.append({**c, "subject": False})
    home_idx = {tok.index for tok, _z in home}
    obj_const = next(
        (c for c in anchored
         if any(t is obj_tok for t in c["tokens"])), None)
    if obj_const is None:
        return True
    subj_zone = None
    subj_start = None
    for t, z in seq:
        if any(t is s for s in subj_tokens):
            subj_zone = z
            subj_start = t.index
            break
    comma_idx = {t.index for t, _z in seq
                 if t.text in comma_signals}
    anchor_idx = next(
        (t.index for t, z in seq
         if z == inst.template.anchor_zone().id), None)
    finite_seps = [
        t.index for t, z in seq
        if z not in complex_zone_ids
        and t.index not in inert
        and _has_finite_reading(t.readings)]
    subj_ref = next((t for t, _z in seq
                     if any(t is s for s in subj_tokens)),
                    None)

    if seg_ctx is not None:
        seg_pos, anchor_seg, seg_heads, anchor_pos =             seg_ctx

        def other_clause(c) -> bool:
            # clause membership is reckoned from the
            # anchor's own segment — the instance's own
            # segmentation (§3.3), not the subject's raw
            # position: a constituent no token of which
            # the anchor reaches (every token standing
            # in a segment at or before the anchor's
            # that does not head its own complex, or in
            # a segment beyond the anchor's) is another
            # clause's; inside the anchor's segment, a
            # finite token outside the anchor's complex
            # standing between the anchor and the
            # constituent separates, unless a comma
            # seals it off on either side — a comma
            # sealing the finite token into its own
            # stretch (a relative or parenthetical
            # clause) does not separate
            if not any(
                    seg_pos.get(t.index) is None
                    or seg_pos.get(t.index) <= anchor_seg
                    or not seg_heads[seg_pos[t.index]]
                    for t in c["tokens"]):
                return True
            in_seg = [t for t in c["tokens"]
                      if seg_pos.get(t.index)
                      == anchor_seg]
            if not in_seg:
                return False
            lo = min(anchor_pos, in_seg[0].index)
            hi = max(anchor_pos, in_seg[-1].index)
            for f in finite_seps:
                if seg_pos.get(f) != anchor_seg:
                    continue
                if not (lo < f < hi):
                    continue
                if any(lo < cm < f for cm in comma_idx)                         or any(f < cm < hi
                               for cm in comma_idx):
                    continue
                return True
            return False
    else:

        def other_clause(c) -> bool:
            if subj_ref is None:
                return False
            lo = min(c["tokens"][0].index, subj_ref.index)
            hi = max(c["tokens"][-1].index, subj_ref.index)
            for f in finite_seps:
                if lo < f < hi and not any(
                        lo < cm < f or f < cm < hi
                        for cm in comma_idx
                        if (cm < f) == (subj_ref.index < f)):
                    if any(cm for cm in comma_idx
                           if min(f, c["tokens"][0].index)
                           < cm
                           < max(f, c["tokens"][-1].index)):
                        continue
                    return True
            return False

    def case_vals(c) -> set:
        # the case evidence of a constituent, read off
        # its head and its determiner only — never off
        # a modifier inside it (a constituent holding a
        # locative-marked modifier is not thereby a
        # locative constituent). A headless determiner
        # fragment that trails into the constituent
        # (lead_tokens — the genitive determiner the
        # constituency drops as a fragment) is the
        # constituent's own determiner material: its
        # evidence is the constituent's evidence.
        vals = set()
        probe = [c["head"]] + [
            t for t in c["tokens"]
            if any(r.category == "DET" for r in t.readings)]
        probe += c.get("lead_tokens", [])
        for t in probe:
            if t is None:
                continue
            for r in t.readings:
                for k, v in r.features:
                    if k == "Case":
                        vals.add(v)
        return vals

    acc_rival = any(
        "Acc" in case_vals(c) and not c.get("subject")
        and not c["dependent"]
        for c in anchored)

    def hard_marked(c) -> bool:
        # the case evidence admits only an adjunct's
        # case (place, instrument, accompaniment,
        # source, extent) — a constituent no clause
        # assigns its object role
        vals = case_vals(c)
        return bool(vals) and "Acc" not in vals             and not (vals & {"Nom", "Dat", "Gen"})

    _anchor_pos = seg_ctx[3] if seg_ctx is not None         else anchor_idx

    def rival(c2) -> bool:
        # a constituent standing as the clause's object
        # candidate against a governed-case constituent:
        # electable by the walk's other filters,
        # intersecting the anchor's segment, and
        # ungoverned — no adposition stands between the
        # anchor and it in the field
        if c2.get("subject") or c2["dependent"]:
            return False
        if c2["head"] is None and not c2["unread"]:
            return False
        if other_clause(c2) or hard_marked(c2):
            return False
        if len(c2["tokens"]) == 1 and c2["unread"] \
                and c2["tokens"][0].text[:1].islower():
            return False
        if not any(t.index in home_idx
                   for t in c2["tokens"]):
            return False
        if _anchor_pos is not None and any(
                any(r.category == "ADP" for r in t.readings)
                for t, _z in seq
                if _anchor_pos < t.index
                < c2["tokens"][0].index):
            return False
        return True

    rivals = [c for c in anchored if rival(c)]

    def role_marked(c) -> bool:
        # a constituent whose case evidence marks a
        # role other than the object's is not the
        # object argument. An adjunct's case (place,
        # instrument, accompaniment, source, extent)
        # never fills the object role, and such a
        # constituent is excluded outright. The
        # subject's case and the governed cases
        # (dative, genitive) are argument cases — a
        # clause may assign its object role in a
        # governed case, and an ascription's
        # complement stands in the subject's case —
        # and mark a constituent only where the
        # clause's object role is filled by another
        # constituent: an accusative constituent
        # standing in the field, or an electable
        # ungoverned constituent standing as the
        # object candidate (a bare object the pack
        # gives no case evidence). So read, the
        # subject constituent of a clause the field
        # reaches into is excluded exactly where its
        # clause's own object stands beside it. A
        # case set that still admits the object's
        # own case does not mark.
        vals = case_vals(c)
        if not vals or "Acc" in vals:
            return False
        if hard_marked(c):
            return True
        return acc_rival or any(
            c2 is not c for c2 in rivals)

    chain_groups = []
    _unit = []
    for c in anchored:
        if c.get("chained") and _unit:
            _unit.append(c)
        else:
            _unit = [c]
            chain_groups.append(_unit)
    chain_of = {id(c): g for g in chain_groups for c in g}

    def skips(c) -> bool:
        if c["head"] is None or c["dependent"]:
            return True
        if c.get("subject"):
            return True
        if other_clause(c):
            return True
        if role_marked(c):
            return True
        if c is not obj_const \
                and len(c["tokens"]) == 1 and c["unread"] \
                and c["tokens"][0].text[:1].islower():
            # a lone unread lowercase token is modifier
            # material (an adverb the pack does not
            # read), not an argument constituent
            return True
        if subj_zone is not None \
                and c["zones"] == {subj_zone} \
                and anchor_idx is not None \
                and subj_start is not None \
                and c["tokens"][0].index > subj_start \
                and c["tokens"][-1].index < anchor_idx \
                and any(subj_start < cm < c["tokens"][0].index
                        for cm in comma_idx) \
                and any(c["tokens"][-1].index < cm < anchor_idx
                        for cm in comma_idx):
            # an apposition to the subject, set off by
            # commas on both sides in the subject's own
            # zone before the anchor, is the subject's
            # material, not an argument of the clause
            return True
        if subj_zone is not None \
                and c["zones"] == {subj_zone} \
                and c["tokens"][-1].index < subj_start:
            # material of the subject's own zone standing
            # before the subject's constituent (scene
            # setting, list markers) is not an argument
            return True
        return False

    for c in anchored:
        if skips(c):
            continue
        if not any(t.index in home_idx
                   for t in c["tokens"]):
            continue
        if c is obj_const and c["unread"]:
            # a constituent no token of which the pack
            # reads is not decomposed by the gate
            return True
        if c["head"] is obj_tok:
            return True
        # a chain-mate conjunct of the elected
        # constituent, itself none of the exclusions
        # and headed by the object token, attests
        # through the election: the chain's conjuncts
        # stand or fall together, so a correction's
        # surviving conjunct is elected through the
        # conjunct the election reaches first
        if obj_const is not None \
                and obj_const is not c \
                and any(x is obj_const
                        for x in chain_of.get(id(c), ())) \
                and obj_const["head"] is obj_tok \
                and not skips(obj_const):
            return True
        if _gk_swallowed(obj_const, obj_tok, subj_tokens):
            return True
        if not _gk_delimited(c) \
                and not (obj_const is not None
                         and role_marked(obj_const)):
            return True
        return False
    if obj_const["unread"] and not obj_const["dependent"]:
        return True
    if _gk_swallowed(obj_const, obj_tok, subj_tokens):
        return True
    if not _gk_delimited(obj_const) \
            and not role_marked(obj_const):
        return True
    return False


def _enumeration_member(surface, candidate, toks, obj_tok,
                        subj_tokens, inert) -> bool:
    """Whether the object token stands in one member of an
    enumeration, under a relation the surface declares an
    identity predication. The identity predications are
    the lemmas whose affix chain carries a ``copula``
    slot — the declaration the copula makes for its own
    chain, and the one an equative predication's pack
    entry makes the same way. An enumeration is two or
    more headed, non-dependent constituents, none of them
    the subject's, joined by comma/· gaps only. Under an
    identity predication the complement is the
    enumeration whole: an endpoint standing in one member
    of it names the member, not the complement the
    predication states."""
    copular = {ch.lemma for ch in surface.affix_chains
               if any(s.id == "copula" for s in ch.slots)}
    if candidate.relation not in copular:
        return False
    seq = [(tok, zid) for tok, zid in toks]
    consts = _field_constituents(
        seq, surface.comma_signals, inert)
    pos = {t.index: i for i, (t, _z) in enumerate(seq)}
    elected = None
    for c in consts:
        if any(t is obj_tok for t in c["tokens"]):
            if c["head"] is obj_tok:
                elected = c
                break
            if elected is None:
                elected = c
    if elected is None:
        return False

    def member(c):
        return (c["head"] is not None
                and not c["dependent"]
                and not any(t is s for t in c["tokens"]
                            for s in subj_tokens))

    if not member(elected):
        return False
    ordered = sorted(
        consts,
        key=lambda c: min(pos[t.index] for t in c["tokens"]))
    member_idx = {t.index for c in ordered if member(c)
                  for t in c["tokens"]}

    def gap_ok(c1, c2):
        lo = max(pos[t.index] for t in c1["tokens"])
        hi = min(pos[t.index] for t in c2["tokens"])
        if hi <= lo:
            return False
        for t, _z in seq:
            if lo < pos[t.index] < hi:
                if t.index in member_idx:
                    continue
                if t.text in surface.comma_signals \
                        or t.text == "·":
                    continue
                return False
        return True

    ei = ordered.index(elected)
    count = 1
    j = ei
    while j + 1 < len(ordered) and member(ordered[j + 1]) \
            and gap_ok(ordered[j], ordered[j + 1]):
        count += 1
        j += 1
    j = ei
    while j - 1 >= 0 and member(ordered[j - 1]) \
            and gap_ok(ordered[j - 1], ordered[j]):
        count += 1
        j -= 1
    return count >= 2


_SEAM_LOG: list[dict] = []
_DECISION_COMPLEMENT_LOG: list[dict] = []


def _boundary_decl_for_form(surface: Format2Surface,
                            tok: TokenItem):
    """The boundary declaration whose surface a token's
    form carries, its readings aside. The carve's
    identification (_boundary_at) reads the marker's
    readings through the declaration's gate; a token the
    paradigm has not read carries no reading for the
    gate to read, and the declaration its form carries
    is a fact of the form alone — the identification the
    clause seam's form channel asks."""
    for decl in surface.boundary_declarations:
        if decl.match == "token" and tok.folded == decl.surface:
            return decl
        if decl.match == "suffix" \
                and tok.folded.endswith(decl.surface):
            return decl
    return None


def _decision_complement_shelter(
        candidate: Candidate,
        home_toks: list,
        marker_tok: TokenItem,
        endpoint: TokenItem,
        read_pred, comma_signals) -> bool:
    """The decision-complement clause: whether an
    endpoint stands inside the complement span a
    complementiser-kind marker closes, the span
    estimated as the carve estimates it — argument
    material back from the marker to a comma, a read
    predicate, or the segment's start. Where the
    complement is never carved, that estimate is the
    span there is; it is not the carve's span.

    This clause is a fixture-honouring clause, not a
    consequence of the clause seam's premise. The
    registered decision-complement fixture — 정부 /
    발표했다 / 지원 over "정부는 지원을 확대하기로
    발표했다" — stands attested in the suite, its
    complement transparent to the matrix verb; the
    census adjudication rules the same geometry false
    wherever it appears there. The clause honours the
    fixture: an endpoint standing inside the estimated
    interior of the complement the anchor takes as its
    argument is sheltered from the seam the marker's
    form would otherwise close. Its price is the
    adjudicated-false keeps of the fixture's own shape
    standing under the same shelter, counted from this
    clause's own log (_DECISION_COMPLEMENT_LOG), apart
    from the seam's fires. If the fixture's registration
    is ever revisited, the clause is a one-component
    removal at that already-stated price."""
    interior = set()
    pos = next(i for i, t in enumerate(home_toks)
               if t is marker_tok)
    for t in reversed(home_toks[:pos]):
        if t.text in comma_signals or read_pred(t):
            break
        interior.add(t.index)
    if endpoint.index not in interior:
        return False
    _DECISION_COMPLEMENT_LOG.append({
        "marker": marker_tok.text,
        "endpoint": endpoint.text,
        "subject": candidate.subject,
        "relation": candidate.relation,
        "object": candidate.object_})
    return True


def _clause_seam(surface: Format2Surface,
                 template: Template,
                 candidate: Candidate,
                 home: ZoneTokens,
                 anchor_tok: TokenItem,
                 obj_tok: TokenItem,
                 obj_tokens: list,
                 subj_tokens: list,
                 inert: frozenset,
                 complex_idx: frozenset,
                 bound_head: TokenItem | None) -> str | None:
    """The clause seam inside the home segment. An
    endpoint fills a role of the anchor's clause only if
    no other clause's predicate closes between the
    endpoint and the anchor inside their shared
    segment. A clause closes there when a token
    carrying predicate material outside the anchor's
    own complex stands between them — by its readings,
    or, for a token the paradigm has not read, by a
    declared boundary surface it carries. Material the
    anchor governs is not foreign: the anchor's own
    complex closes no seam.

    Predicate material is the mechanism's own notion
    (_is_predicate_material's doctrine): a token that
    can be a noun is argument material, however verbal
    its other readings are — a noun/verb homograph
    closes no clause.

    The seam is a fact about a naming token's clause
    membership, not about the candidate: it bars the
    role only when every token naming the endpoint in
    the home segment is seamed off — a clean namesake
    token standing in the anchor's own clause fills the
    role instead.

    Object side: a seam between an object token and the
    anchor bars the role. Subject side: a read seam
    bars the lift only when the field after the seam's
    last predicate names no subject of its own — the
    own-subject question, asked of the field inside the
    segment; if the field does name a subject, the
    guard's own refusal is the verdict the composition
    reaches, not the seam's. A boundary-form seam bars
    the subject outright, with one exception from the
    boundary kinds' own semantics: an adnominal form
    does not seam the subject side — an adnominal span
    is unsaturated by construction and its bound head
    saturates the open role, so a subject standing
    before an adnominal clause is routinely that
    clause's head or the matrix subject the clause
    modifies toward; on the object side the same form
    does seam, an object lifted out of an adnominal
    clause's interior into the matrix role being
    exactly the composition the seam exists to bar.
    That the form seam bars the subject outright, with
    no field check of the kind the read seam carries,
    is stipulated, not derived: no live counterexample
    is known, its safety is empirical, and the battery
    carries the adjunct-intervention shapes as
    regression pins against it.

    One declaration is excepted from the form channel:
    the uni-reason declaration's surface is the single
    syllable 니, which fires inside proper nouns — a
    one-syllable suffix surface is not a reliable
    identification. The exception names a data defect
    for the pack-data programme; it is not a rule of
    the mechanism.

    A complementiser-kind form seams only an endpoint
    standing outside the span it closes; an endpoint
    inside the span is the decision-complement
    clause's, a separate fixture-honouring component
    (_decision_complement_shelter), not a consequence
    of this premise.

    Returns the downgrade effect, or None. Every fire
    is recorded in _SEAM_LOG as it fires: at a block's
    composition site, a fire in an instance a
    conversion then refuses is discarded with the sink
    and never appears in the composed effects, so the
    log — not the effects — is the auditable count of
    the seam's fires."""
    home_toks = [tok for tok, _z in home]

    def read_pred(tok: TokenItem) -> bool:
        if any(r.category in _NP_HEAD for r in tok.readings):
            return False
        return any(r.category in _ANCHOR_CATEGORIES
                   for r in tok.readings)

    def seam_kind(tok: TokenItem, side: str,
                  endpoint: TokenItem | None = None):
        if tok.index in complex_idx or tok.index in inert \
                or tok is anchor_tok:
            return None
        if read_pred(tok):
            return "read"
        if not tok.readings:
            decl = _boundary_decl_for_form(surface, tok)
            if decl is not None:
                if decl.id == "uni-reason":
                    return None
                if decl.kind == "adnominal" \
                        and side == "subject":
                    return None
                if decl.kind == "complementiser" \
                        and endpoint is not None \
                        and _decision_complement_shelter(
                            candidate, home_toks, tok,
                            endpoint, read_pred,
                            surface.comma_signals):
                    return None
                return f"form:{decl.id}"
        return None

    def between(a: TokenItem, b: TokenItem):
        lo, hi = (a.index, b.index) if a.index < b.index \
            else (b.index, a.index)
        return [t for t in home_toks if lo < t.index < hi]

    _ROLE_AFFIXES: dict = {}

    def _role_marked(head: TokenItem, side: str) -> bool:
        """Whether a phrase head bears the marking of
        the seam's side's role: for the subject, a
        nominative case or topic role; for the object,
        an accusative case — read off a nominal
        reading where the paradigm reads the head, and
        off the declared affix chains where it does
        not (the _subject_affixed data, generalised to
        the object role's own case)."""
        feats = (("Case", "Nom"), ("Role", "Topic")) \
            if side == "subject" else (("Case", "Acc"),)
        if head.readings:
            return any(r.category in _NP_HEAD
                       and any(f in r.features for f in feats)
                       for r in head.readings)
        key = (id(surface), side)
        forms = _ROLE_AFFIXES.get(key)
        if forms is None:
            forms = frozenset(
                _fold(m.form)
                for chain in surface.affix_chains
                for slot in chain.slots
                for m in slot.members
                if m.form and any(f in m.features
                                  for f in feats))
            _ROLE_AFFIXES[key] = forms
        return any(head.folded.endswith(f)
                   and len(head.folded) > len(f)
                   for f in forms)

    def co_members(endpoint: TokenItem, side: str) -> frozenset:
        """The token indices of the heads of the
        endpoint's own enumeration: the member
        constituents of the enumeration the endpoint's
        constituent belongs to, read by the judge's own
        field constituency (_field_constituents, the
        reading _enumeration_member uses) under that
        reading's gap rule — members are headed,
        non-dependent constituents joined by comma/·
        gaps only. The reading is taken without
        _enumeration_member's identity-predication
        restriction and without its subject exclusion:
        the restriction serves the identity reading
        (the complement is the enumeration whole), and
        the exclusion serves it too (the subject is no
        part of the complement) — the seam's question
        is neither; it is whether the material between
        the endpoint and the anchor is foreign, and a
        fellow member's head is the endpoint's own
        material, as the anchor's own complex is the
        anchor's. Only a member constituent's HEAD is
        the member: a member's internal material — the
        adnominal clause inside the member phrase — is
        another clause's predicate standing inside the
        member, and seams as before."""
        seq = list(home)
        consts = _field_constituents(
            seq, surface.comma_signals, inert)
        pos = {t.index: i for i, (t, _z) in enumerate(seq)}
        elected = None
        for c in consts:
            if any(t is endpoint for t in c["tokens"]):
                if c["head"] is endpoint:
                    elected = c
                    break
                if elected is None:
                    elected = c
        if elected is None:
            return frozenset()

        def member(c):
            return c["head"] is not None \
                and not c["dependent"]

        if not member(elected):
            return frozenset()
        ordered = sorted(
            consts,
            key=lambda c: min(pos[t.index]
                              for t in c["tokens"]))
        member_idx = {t.index for c in ordered if member(c)
                      for t in c["tokens"]}

        def gap_ok(c1, c2):
            lo = max(pos[t.index] for t in c1["tokens"])
            hi = min(pos[t.index] for t in c2["tokens"])
            if hi <= lo:
                return False
            joined = False
            for t, _z in seq:
                if lo < pos[t.index] < hi:
                    if t.index in member_idx:
                        continue
                    if t.text in surface.comma_signals \
                            or t.text == "·":
                        joined = True
                        continue
                    return False
            return joined

        out = {elected["head"].index}
        count = 1
        ei = ordered.index(elected)
        j = ei
        while j + 1 < len(ordered) and member(ordered[j + 1]) \
                and _role_marked(ordered[j + 1]["head"], side) \
                and gap_ok(ordered[j], ordered[j + 1]):
            count += 1
            j += 1
            out.add(ordered[j]["head"].index)
        j = ei
        while j - 1 >= 0 and member(ordered[j - 1]) \
                and _role_marked(ordered[j - 1]["head"], side) \
                and gap_ok(ordered[j - 1], ordered[j]):
            count += 1
            j -= 1
            out.add(ordered[j]["head"].index)
        return frozenset(out) if count >= 2 else frozenset()

    def log(side, kind, seam_tok, endpoint):
        _SEAM_LOG.append({
            "side": side, "kind": kind,
            "seam_tok": seam_tok.text, "seam_idx": seam_tok.index,
            "endpoint": endpoint.text,
            "anchor": anchor_tok.text,
            "subject": candidate.subject,
            "relation": candidate.relation,
            "object": candidate.object_})

    if obj_tok is not bound_head:
        home_objs = [t for t in obj_tokens
                     if any(h is t for h in home_toks)]
        if home_objs:
            fired = []
            for o_tok in home_objs:
                hit = None
                own = co_members(o_tok, "object")
                for t in between(o_tok, anchor_tok):
                    if t.index in own:
                        continue
                    kind = seam_kind(t, "object", o_tok)
                    if kind is not None:
                        hit = (t, kind)
                        break
                if hit is None:
                    fired = []
                    break
                fired.append((o_tok, hit))
            if fired:
                o_tok, (t, kind) = fired[0]
                log("object", kind, t, o_tok)
                return "object:clause_seam"
    anchor_zid = next(z for t, z in home if t is anchor_tok)
    home_subjs = [t for t in subj_tokens
                  if t is not bound_head
                  and any(h is t for h in home_toks)]
    if home_subjs and len(home_subjs) == len(subj_tokens):
        fired = []
        for s_tok in home_subjs:
            own = co_members(s_tok, "subject")
            preds = [(t, seam_kind(t, "subject", s_tok))
                     for t in between(s_tok, anchor_tok)
                     if t.index not in own]
            preds = [(t, k) for t, k in preds
                     if k is not None]
            if not preds:
                fired = []
                break
            t_last, k_last = preds[-1]
            if k_last.startswith("form:"):
                fired.append((s_tok, t_last, k_last,
                              "subject-form"))
                continue
            field = [(t, z) for t, z in home
                     if t_last.index < t.index
                     < anchor_tok.index]
            pseudo = [*field, (anchor_tok, anchor_zid)]
            if _segment_own_subject(
                    surface, template, pseudo, anchor_tok,
                    candidate, inert):
                fired.append((s_tok, t_last, k_last,
                              "subject-read"))
                continue
            fired = []
            break
        if fired:
            s_tok, t_last, k_last, side = fired[0]
            log(side, k_last, t_last, s_tok)
            return "subject:other_subject"
    return None


def _judge_instance(surface: Format2Surface,
                    candidate: Candidate, inst: Instance,
                    boundary_id: str | None,
                    bound_head: TokenItem | None = None,
                    head_chain: frozenset[int] = frozenset(),
                    headship_sink: list | None = None,
                    seam_sink: list | None = None) \
        -> tuple[str, list[str]]:
    """Judge one candidate inside one instance. Returns
    (status, effects). The subject and object are named
    by this instance's own tokens. An adnominal instance
    is unsaturated by construction — it leaves one
    argument role open — and the head the boundary's
    direction names in the parent level saturates that
    role: that saturation is the adnominal kind's own
    semantics, the one naming a boundary kind declares.
    ``bound_head`` is that head token when this instance
    is an adnominal span's; it fills the subject role
    when the instance names no subject of its own, else
    the object role when it names no object.
    ``head_chain`` is the bound head's own chain of token
    indices (§3.4): material of the head's own
    constituent and its coordination, role-inert inside
    this judgement. ``headship_sink`` and ``seam_sink``
    are the composition site's deferred-downgrade sinks:
    the endpoint-headship and clause-seam downgrades are
    appended to them instead of applied, so the block's
    conversions judge the stock attestation first."""
    template = inst.template
    toks: ZoneTokens = sorted(
        ((tok, zid) for zid, items in inst.zones
         for tok in items if isinstance(tok, TokenItem)),
        key=lambda p: p[0].index)
    anchor_zone_id = template.anchor_zone().id
    anchor_tok = next(tok for tok, zid in toks
                      if zid == anchor_zone_id)
    remainder = template.remainder_zone()
    complex_zone_ids = {anchor_zone_id} | (
        {remainder.id} if remainder is not None else set())
    frame = _passive_frame(surface, inst, anchor_tok)
    subj_lemmas = endpoint_lemmas(
        surface, candidate.subject, candidate.subject_lemma)
    obj_lemmas = endpoint_lemmas(
        surface, candidate.object_, candidate.object_lemma)

    def names(tok: TokenItem, text: str,
              lemmas: frozenset[str]) -> bool:
        # A token standing outside the instance's own
        # token sequence — the bound head — is named by
        # the run of one token it heads.
        return run_names_endpoint(surface, (tok,), 0, text,
                                  lemmas)

    # The instance's own token sequence, in text order.
    # The naming question inside the instance is the run
    # question over this sequence: a run is a run of the
    # text's tokens, and the carving of the instance into
    # zones — a topic zone split from a subject zone, say
    # — does not cut it. The positional and governance
    # filters below still read the run's last token, the
    # naming token, exactly as they read the token before.
    seq = [tok for tok, _z in toks]
    seq_pos = {tok.index: i for i, tok in enumerate(seq)}

    def names_at(tok: TokenItem, text: str,
                 lemmas: frozenset[str]) -> bool:
        return run_names_endpoint(
            surface, seq, seq_pos[tok.index], text, lemmas)

    def subject_available(zt, spans, pos: int,
                          tok: TokenItem,
                          lemmas: frozenset[str]) -> bool:
        # The availability read for a lemma-path naming
        # is the standing one, over the zone fragment the
        # naming token stands in. A citation-form naming
        # is a run naming, and the constituent the rule
        # reads is the run's own: read over the instance's
        # token sequence, where the run's first token is
        # the constituent's first token — the zone
        # fragment the naming token happens to stand in
        # is not the constituent, and the run's own first
        # token is no governor of it.
        if lemmas:
            return _subject_available(
                frame, toks, zt, spans, pos, tok, lemmas,
                _surface_reads_adpositions(surface),
                comma_signals=surface.comma_signals)
        return _subject_available(
            frame, toks, seq, _np_spans(seq),
            seq_pos[tok.index], tok, lemmas,
            _surface_reads_adpositions(surface),
            comma_signals=surface.comma_signals)

    # The judgement-local inert set (§3.4): the bound
    # head's own chain material is role-inert inside the
    # adnominal span's instances, and every judgement-side
    # consumer below — headship, subject and object
    # naming, occurrence — reads this set. The carve-time
    # set on the instance itself is untouched: the chain
    # is a fact of the judgement, not of the carve, and
    # the span's admission never sees it.
    inert = inst.inert | head_chain
    segments = _segments(template, toks)
    seg_pos = {tok.index: k
               for k, seg in enumerate(segments)
               for tok, _z in seg}
    anchor_seg = seg_pos[anchor_tok.index]
    seg_heads = [_segment_heads_own_complex(surface, seg,
                                            inert)
                 for seg in segments]

    def reachable(tok: TokenItem) -> bool:
        # Role reach across a segment edge (§3.3, amended):
        # an instance fills its roles from its own segment,
        # from earlier segments, and from later segments
        # that do not head their own predicate complex;
        # material in a later segment that heads its own
        # complex is that segment's own instance's to
        # judge. Standing in this instance's zones is not
        # reach.
        pos = seg_pos[tok.index]
        return pos <= anchor_seg or not seg_heads[pos]

    # The subject is one constituent, named at its head.
    # In each subject zone, the naming tokens are the
    # determiner-led phrases' heads, plus bare tokens
    # standing before the zone's first phrase (a bare
    # subject, or a topicalised phrase of the candidate's
    # own). A token inside a phrase but not at its head,
    # or standing after a phrase, is that phrase's
    # dependent — the prepositional complement of a
    # negated subject phrase does not name the subject.
    # And a naming that stands at such a position fills
    # the role only when it is subject-available (§3.2):
    # a governed naming — an adposition governing its
    # constituent, or an oblique case or governed role on
    # its own naming readings — names the endpoint but
    # does not fill the subject role, save under the
    # declared passive frame, whose agent governor's
    # naming is the demoted subject's own.
    subj_tokens = []
    for zid in template.subject_zone:
        zt = [tok for tok, z in toks if z == zid]
        spans = _np_spans(zt)
        in_span = {p for s in spans for p in s}
        heads: set[int] = set()
        for s in spans:
            head = next(
                (p for p in s
                 if any(r.category in _NP_HEAD
                        for r in zt[p].readings)), None)
            heads.add(head if head is not None else s[-1])
        first_start = spans[0][0] if spans else None
        for pos, tok in enumerate(zt):
            if tok.index in inert or not reachable(tok):
                continue
            if _bound_nominal_at_naming(surface, tok):
                # A declared bound nominal names no
                # endpoint: it fills no role here, at the
                # object naming below, or as the bound
                # head saturating a role.
                continue
            if not names_at(tok, candidate.subject,
                            subj_lemmas):
                continue
            if pos in heads or (
                    pos not in in_span and (
                        first_start is None
                        or pos < first_start)):
                if subject_available(
                        zt, spans, pos, tok, subj_lemmas):
                    subj_tokens.append(tok)
    obj_tokens = [tok for tok, _z in toks
                  if tok.index not in inert
                  and reachable(tok)
                  and not _bound_nominal_at_naming(
                      surface, tok)
                  and names_at(tok, candidate.object_,
                               obj_lemmas)]
    if not obj_tokens and bound_head is not None \
            and not _bound_nominal_at_naming(
                surface, bound_head) \
            and names(bound_head, candidate.object_,
                      obj_lemmas):
        # The adnominal head fills the object gap: the
        # span's clause leaves its object open and the
        # head noun is that object.
        obj_tokens = [bound_head]
    if not obj_tokens:
        return UNATTESTED, ["object:not_named"]

    def segment_of(tok: TokenItem) -> ZoneTokens:
        for seg in segments:
            if any(t is tok for t, _z in seg):
                return seg
        # Reached only for the bound head: every token of
        # the instance stands in one of its segments, and
        # the head the boundary names stands in the parent
        # level, in none of them. The whole instance stands
        # as the sentinel the home rule below reads.
        return toks

    # The home segment: a clause segment states its
    # proposition with its own subject and object together,
    # so the candidate's occurrence is the object token
    # standing in a segment with a token naming the
    # candidate's subject, when the subject is named at all
    # and some object token so stands. An object token in
    # another subject's segment is that segment's object.
    # When no segment joins the two endpoints — the subject
    # recovered across segments, or unnamed — the first
    # object token's segment stands, as it always has.
    obj_tok = obj_tokens[0]
    if subj_tokens:
        for tok in obj_tokens:
            seg = segment_of(tok)
            if any(t is s for s in subj_tokens
                   for t, _z in seg):
                obj_tok = tok
                break
    home = segment_of(obj_tok)
    if home is toks and obj_tok is bound_head:
        # The object role is saturated by the boundary's
        # head, which stands in no segment of this
        # instance: the saturated endpoint contributes no
        # position of its own, and the proposition under
        # judgement is the anchor's clause — the home
        # segment is the anchor's segment. (Where no
        # marker splits the instance the two coincide:
        # the single segment is the anchor's.)
        home = segments[anchor_seg]
    effects: list[str] = []
    if subj_tokens and not any(
            t is h for t in subj_tokens for h, _z in home):
        # The naming stands in an earlier segment: it
        # carries into the home segment only when the home
        # segment's own pre-anchor field names no subject
        # of its own.
        if _segment_own_subject(surface, template, home,
                                anchor_tok, candidate, inert):
            return REFUSED, ["subject:other_subject"]
    if not subj_tokens:
        recovery = template.subject_recovery
        if bound_head is not None \
                and not _bound_nominal_at_naming(
                    surface, bound_head) \
                and names(
                    bound_head, candidate.subject,
                    subj_lemmas):
            # The adnominal head fills the subject gap:
            # the span's clause leaves its subject open
            # and the head noun is that subject.
            subj_tokens = [bound_head]
            effects.append("subject:head_bound")
        elif recovery == "agreement":
            outcome = _agreement_outcome(
                surface, candidate, anchor_tok)
            if outcome == "bound":
                effects.append("subject:agreement")
            elif outcome == "incompatible":
                return REFUSED, ["subject:agreement_"
                                  "incompatible"]
            else:
                return UNATTESTED, ["subject:unrecovered"]
        elif recovery == "inheritance":
            home_at = segments.index(home)
            # The sibling collection: any naming token in
            # an earlier segment's subject zone, with no
            # positional restriction — and the same
            # availability rule (§3.2). A non-head token's
            # governance is read through the constituent
            # that contains it: standing inside a span,
            # the span's; standing bare, its bare run's;
            # the feature half reads the token's own
            # naming readings in both cases. A returned
            # token is role-inert (§3, AMEND-1): it is
            # never inherited, whatever its availability.
            inherited = []
            for seg in segments[:home_at]:
                for tok, zid in seg:
                    if zid not in template.subject_zone \
                            or tok.index in inert \
                            or not names_at(
                                tok, candidate.subject,
                                subj_lemmas):
                        continue
                    zt = [t for t, z in seg if z == zid]
                    spans = _np_spans(zt)
                    pos = next(i for i, t in enumerate(zt)
                               if t is tok)
                    if subject_available(
                            zt, spans, pos, tok,
                            subj_lemmas):
                        inherited.append(tok)
            if inherited:
                if _segment_own_subject(
                        surface, template, home, anchor_tok,
                        candidate, inert):
                    return REFUSED, ["subject:other_subject"]
                effects.append("subject:inheritance")
            else:
                return UNATTESTED, ["subject:unrecovered"]
        else:
            # Discourse-recoverable, or no recovery declared:
            # a subject this instance cannot name is a
            # subject it cannot attest.
            return UNATTESTED, ["subject:not_named"]
    # The predicate complex: the home segment's own anchor
    # — the instance's anchor when it stands in this
    # segment, else the segment's own finite predicate (the
    # anchor a closing coordination ending carries: a
    # verb-final segment is a clause of its own, not a
    # fragment awaiting the sentence's anchor) — or, when
    # the home segment has no finite predicate of its own,
    # under a declared coordination rule the nearest
    # preceding segment's anchor, re-zoned: polarity and
    # binding are evaluated in the inheriting segment, so a
    # negator binding in the donor segment does not leak
    # into the inherited occurrence.
    own_anchor = next(
        (tok for tok, _z in home if tok is anchor_tok), None)
    if own_anchor is None:
        own_anchor = next(
            (tok for tok, _z in home
             if _has_finite_reading(tok.readings)), None)
    effective_anchor = anchor_tok
    if own_anchor is not None:
        if own_anchor is anchor_tok:
            complex_tokens = [tok for tok, zid in home
                              if zid in complex_zone_ids]
        else:
            complex_tokens = [
                tok for tok, zid in home
                if tok is own_anchor
                or zid in complex_zone_ids
                or _is_predicate_material(tok.readings)]
            effective_anchor = own_anchor
        scope = home
    else:
        if template.coordination_markers is None:
            return UNATTESTED, ["occurrence:no_anchor"]
        home_at = segments.index(home)
        donor = next(
            (seg for seg in reversed(segments[:home_at])
             if any(tok is anchor_tok for tok, _z in seg)),
            None)
        if donor is None:
            return UNATTESTED, ["occurrence:no_donor"]
        complex_tokens = [tok for tok, zid in donor
                          if zid in complex_zone_ids]
        scope = home
        effects.append("predicate:inheritance")
    # The clause seam's scope: it judges the home
    # segment's own clause, so it runs only where the
    # segment's own anchor is the instance's anchor —
    # on the donor path the judged complex is another
    # segment's, and the seam has no clause of its own
    # to read there. Its complex is the anchor's
    # predicate complex in this segment: material of
    # that complex closes no seam.
    seam_scope = own_anchor is anchor_tok
    seam_complex = ({tok.index for tok in complex_tokens}
                    if seam_scope else frozenset())
    occ_tok = next(
        (tok for tok in complex_tokens
         if any(r.lemma == candidate.relation
                for r in tok.readings)), None)
    if occ_tok is None:
        return UNATTESTED, [*effects, "occurrence:not_found"]
    if candidate.relation_particle is not None and not any(
            r.category == "PART"
            and r.lemma == candidate.relation_particle
            for tok in complex_tokens for r in tok.readings):
        # A separable complex is stem and particle together,
        # in the same segment's complex: the stem alone —
        # or a particle stranded by another verb — is not
        # the requested occurrence.
        return UNATTESTED, [*effects,
                            "occurrence:particle_not_found"]
    status, pol_effects = _polarity(
        surface, inst, scope, complex_tokens, obj_tok,
        subj_tokens, effective_anchor, boundary_id)
    effects = effects + pol_effects
    status, effects = _compose_requested(
        surface, candidate, status, effects, toks)
    # Denial (§3.4), the complement-slot site: the instance's
    # anchor is a declared denial predicate and the
    # candidate's occurrence is non-anchor predicate
    # material — the infinitive complement standing in the
    # matrix instance's own remainder, where no
    # complementiser token opens a nested instance. The
    # complement's proposition is denied: an attestation is
    # refused as denied, and a refusal by negation — the
    # complement stating the candidate's negation — does not
    # compose through the denial into an attestation of the
    # opposite; it holds.
    denial = _denial_anchor(surface, anchor_tok)
    if denial is not None and occ_tok is not anchor_tok:
        if status == ATTESTED:
            return REFUSED, [*effects, f"denied:{denial.id}"]
        if status == REFUSED and any(
                e.startswith("negated:") for e in pol_effects):
            return REFUSED, [*effects,
                             f"hold:denial_of_negative:"
                             f"{denial.id}"]
    # Modality (§3.2, amended), the conversion: a modal
    # construction whose lemma a finite member of the
    # predicate complex carries modalises the complex —
    # the proposition is the clause's own, stated under
    # the operator — and a candidate attesting the
    # unmodalised proposition is refused by conversion, in
    # the position the environment conversion occupies for
    # a nested instance. The test reads the complex's
    # finite membership, not one token: the complex the
    # candidate's home segment belongs to, whose head the
    # home segment may share with a sibling segment (the
    # shared-operator and finite-homograph shapes). A
    # candidate whose relation side itself requests the
    # modal lemma is judged on the complex's polarity
    # without the conversion: the modalised proposition is
    # the one it asks for.
    if status == ATTESTED:
        modal = _complex_modal(surface, segments, home,
                               inert, occ_tok)
        if modal is not None \
                and candidate.relation != modal.lemma:
            return REFUSED, [*effects, "environment:modal"]
    # Mood (prototype — KONJ-DESIGN), the conversion: an
    # instance whose finite anchor carries the subjunctive
    # mark distinctively presents its proposition under
    # the mood operator — reported, supposed, stipulated —
    # rather than asserting it, and an attestation through
    # the instance is refused by conversion, in the
    # position the modal conversion occupies.
    if status == ATTESTED:
        if _instance_subjunctive(surface, anchor_tok,
                                 effective_anchor):
            return REFUSED, [*effects,
                             "environment:subjunctive"]
    # Report scope, the bare form (the complement-slot
    # site for a complement no boundary marker opens):
    # the judged clause stands in a firing report
    # carrier's complement slot as the bare clause itself
    # — no complementiser span, no quotative span, so no
    # block conversion reads it — and the proposition is
    # the source's, exactly as the span forms' is. The
    # conversion occupies the position the environment
    # conversion occupies for a nested instance.
    if status == ATTESTED:
        bare_material = [occ_tok.index, anchor_tok.index] \
            + [t.index for t in subj_tokens] \
            + ([obj_tok.index] if obj_tok is not None
               else [])
        bare_subj = [t.index for t in subj_tokens]
        bare_report = _bare_report_claim(
            surface, template, toks, segments, seg_pos,
            occ_tok, complex_tokens, bare_material,
            bare_subj, inert)
        if bare_report is not None:
            return REFUSED, [*effects,
                             f"environment:report:"
                             f"{bare_report.id}"]
        # Directive scope, the bare form: the judged
        # clause stands in a firing directive carrier's
        # complement slot as the bare clause itself, and
        # the proposition is the directive's content, not
        # an assertion — the bare sibling of the span
        # claim `_complement_directive`, in the report
        # conversion's position, after it (the span
        # family's precedence: report before directive).
        bare_directive = _bare_directive_claim(
            surface, template, toks, segments, seg_pos,
            occ_tok, complex_tokens, bare_material,
            bare_subj, inert)
        if bare_directive is not None:
            return REFUSED, [*effects,
                             f"environment:directive:"
                             f"{bare_directive.id}"]
    # Endpoint headship (§3.4), composed last: a stated
    # endpoint that does not head its constituent
    # downgrades the attestation to unattested. The
    # tokens that filled the subject role must each head
    # the constituent they stand in, read over their
    # zone's tokens in their segment, cut before the
    # object token when both endpoints share one field;
    # the object token must head the object argument
    # constituent of its segment. A head the boundary's
    # own declaration fills (bound_head) is not re-judged
    # on either side, and an inherited predicate's
    # instance does not re-judge its subject. The check
    # removes attestations only — it never creates,
    # removes, or re-grounds a refusal. At a block's
    # composition site the downgrade is deferred through
    # the headship sink, so the block's conversions judge
    # the instance's stock attestation and the downgrade
    # lands only on an attestation that survives them.
    if status == ATTESTED:
        _headship_ground = None
        for tok in subj_tokens:
            if tok is bound_head:
                continue
            if "predicate:inheritance" in effects:
                continue
            seg_of = next(seg for seg in segments
                          if any(t is tok for t, _z in seg))
            zid_of = next(z for t, z in seg_of if t is tok)
            zt = [t for t, z in seg_of if z == zid_of]
            if obj_tok is not None and any(
                    t is obj_tok for t in zt):
                zi = next(i for i, t in enumerate(zt)
                          if t is tok)
                oi = next(i for i, t in enumerate(zt)
                          if t is obj_tok)
                if oi > zi:
                    zt = zt[:oi]
            if not _subject_headship(
                    zt, tok, surface.comma_signals, inert):
                _headship_ground = "subject:not_head"
                break
        if _headship_ground is None \
                and obj_tok is not bound_head \
                and not _object_headship(
                    inst, toks, home, obj_tok, subj_tokens,
                    inert, complex_zone_ids,
                    surface.comma_signals,
                    (seg_pos, anchor_seg, seg_heads,
                     anchor_tok.index)):
            _headship_ground = "object:not_head"
        if _headship_ground is None \
                and "predicate:inheritance" not in effects \
                and any(
                    tok is not occ_tok
                    and tok.index < occ_tok.index
                    and any(
                        r.category == "VERB"
                        and r.satisfies({"VerbForm": "Inf"})
                        for r in tok.readings)
                    for tok in complex_tokens):
            # The occurrence token is the chain-final
            # auxiliary of a complex whose lexical head
            # — a token carrying an infinitive verb
            # reading — stands before it in the same
            # complex: the anchor does not head the
            # predicate the clause states, and the
            # attestation belongs to the head's
            # proposition, not the auxiliary's.
            _headship_ground = "anchor:not_head"
        if _headship_ground is None \
                and obj_tok is not None \
                and obj_tok is not bound_head \
                and _enumeration_member(
                    surface, candidate, toks, obj_tok,
                    subj_tokens, inert):
            _headship_ground = "object:enumeration_member"
        if _headship_ground is not None:
            if headship_sink is not None:
                # the downgrade is deferred to the
                # composition site: the block's
                # conversions judge the instance's stock
                # attestation first, and the downgrade
                # lands only on an attestation that
                # survives them — a refusal the
                # conversions produce is never lost, and
                # no refusal is created in its place
                headship_sink.append(_headship_ground)
            else:
                return UNATTESTED, [*effects, _headship_ground]
    # The clause seam, composed after headship and
    # exactly as headship composes: an endpoint seamed
    # off from the anchor's clause by another clause's
    # predicate closing inside their shared segment
    # downgrades the attestation. It removes
    # attestations only — it never creates, removes, or
    # re-grounds a refusal — and at a block's
    # composition site its downgrade is deferred through
    # the seam sink on the same terms as headship's.
    if status == ATTESTED and seam_scope:
        _seam_effect = _clause_seam(
            surface, template, candidate, home, anchor_tok,
            obj_tok, obj_tokens, subj_tokens, inert,
            seam_complex, bound_head)
        if _seam_effect is not None:
            if seam_sink is not None:
                seam_sink.append(_seam_effect)
            else:
                return UNATTESTED, [*effects, _seam_effect]
    return status, effects


def _requested_negator_present(
        surface: Format2Surface, candidate: Candidate,
        toks: ZoneTokens) -> bool:
    """Whether a token standing in the instance carries the
    requested negation's carrier reading — anywhere in the
    instance, not only where this instance's zone layout
    lets a construction fire. A clause whose negator the
    layout does not model has not been shown to state the
    affirmative."""
    for tok, _zid in toks:
        for c in surface.constructions:
            if candidate.relation_negation == "determiner":
                if c.kind == "negator" \
                        and c.construction == "determiner" \
                        and any(
                            r.category == "DET"
                            and r.lemma == c.lemma
                            and r.satisfies({"Polarity": "Neg"})
                            for r in tok.readings):
                    return True
            elif c.kind == "negator" and c.lemma is not None \
                    and any(r.lemma == c.lemma
                            for r in tok.readings):
                return True
            elif c.kind == "paired" and tok.folded \
                    in c.carriers:
                return True
    return False


def _compose_requested(surface: Format2Surface,
                       candidate: Candidate, status: str,
                       effects: list[str],
                       toks: ZoneTokens) \
        -> tuple[str, list[str]]:
    """Compose the clause's polarity outcome with the
    polarity the candidate's relation side requests.
    ``_polarity`` judges an affirmative candidate; a
    candidate whose relation text is itself negated is
    attested only by a clause stating that same negation,
    refused by a clause that holds, refused as invented by
    a clause stating the affirmative, refused by a clause
    stating the same kind of negation by another negator
    (a plain negation and an inability negation are
    different propositions, and the clause that states
    the one refuses the pair that requests the other),
    and unattested by a clause stating a negation of
    another declared kind — the request side is judged
    by the same machinery as the text side (§1.5). The invented refusal is a claim
    about the clause: it fires only when no carrier of the
    requested negation stands in the instance at all; a
    carrier standing where this instance's zones do not
    model it leaves the clause unjudged for the request,
    not affirmative."""
    if candidate.relation_negation is None:
        return status, effects
    if status == ATTESTED:
        if _requested_negator_present(surface, candidate,
                                      toks):
            return UNATTESTED, [*effects,
                                "negation:unmodelled"]
        return REFUSED, [*effects, "negation:invented"]
    if status != REFUSED:
        return status, effects
    negated = [e for e in effects if e.startswith("negated:")]
    if not negated:
        return status, effects  # a hold refuses every request
    # The clause's fired negations, as (kind, negator)
    # pairs — every one of them, not only the first: a
    # clause can carry more than one negator (a frame
    # auxiliary beside a short form), and the request is
    # satisfied by the clause stating that negation,
    # whichever of its carriers states it. A bare
    # predicate_complex effect (the concord and affixal
    # collapse) and a paired effect name no single
    # negator: they match any request of their kind.
    fired: list[tuple[str, str | None]] = []
    for e in negated:
        if e.startswith("negated:determiner:"):
            fired.append(("determiner",
                          e[len("negated:determiner:"):]))
        elif e.startswith("negated:constituent:"):
            fired.append(("constituent", None))
        elif e.startswith("negated:sentence:"):
            fired_id = e[len("negated:sentence:"):]
            fired.append(("sentence", next(
                (c.lemma for c in surface.constructions
                 if c.id == fired_id), None)))
    if not any(kind == "sentence" and negator is not None
               for kind, negator in fired):
        # The bare collapse effect (negated:
        # predicate_complex) and a paired effect name no
        # negator of their own: they carry the sentence
        # negation only when no named sentence negator
        # fired beside them — beside one, the collapse is
        # that negator's summary, not a second, anonymous
        # negation that would match any request.
        if any(e == "negated:predicate_complex"
               or e.startswith("negated:paired:")
               for e in negated):
            fired.append(("sentence", None))
    # A fired negator that is itself the candidate's
    # relation satisfies the request only when the
    # relation names a predicate the negator operates on.
    # When no token passed here reads the relation lemma
    # under any category but the auxiliary, the relation
    # is the polarity operator itself: a clause's polarity
    # operator cannot be its own operand, and the pair
    # states no satisfaction. A relation carrying a
    # lexical reading of its own — the negative copula, a
    # verb — is a predicate lexeme the negator operates
    # on, and composes normally.
    operator_only = bool(candidate.relation_negator) and not any(
        r.lemma == candidate.relation and r.category != "AUX"
        for tok, _z in toks for r in tok.readings)
    for kind, negator in fired:
        if kind != candidate.relation_negation:
            continue
        if negator is not None \
                and negator == candidate.relation \
                and operator_only:
            continue
        if negator is None \
                or candidate.relation_negator is None \
                or negator == candidate.relation_negator:
            return ATTESTED, effects
    if any(kind == candidate.relation_negation
           for kind, _n in fired):
        # The clause negates with another negator of the
        # requested kind: it states a different negated
        # proposition (a plain negation is not an
        # inability), and the requested pair is refused —
        # the composition the corpora record for a
        # negator mismatch inside one kind.
        return REFUSED, [*effects, "negation:other_negator"]
    return UNATTESTED, effects


def _denial_anchor(surface: Format2Surface,
                   anchor_tok: TokenItem) \
        -> f2.Construction | None:
    """The lemma-typed denial construction whose predicate
    anchors this instance, if any: the anchor token carries
    a reading with the construction's lemma."""
    for c in surface.constructions:
        if c.kind == "denial" and c.lemma is not None and any(
                r.lemma == c.lemma for r in anchor_tok.readings):
            return c
    return None


def _nominal_constituent_positions(
        surface: Format2Surface,
        segment: ZoneTokens) -> set[int]:
    """The positions of ``segment`` standing inside a
    nominal constituent of the segment (§3.2, AMEND-2's
    headship clause as amended): a token stands inside a
    constituent when it stands in a determiner-led run
    that reaches a head. The runs are read at every
    determiner the segment carries — a determiner
    standing as a preceding constituent's trailing
    material opens its own run all the same (the
    ``_constituent_start`` doctrine: within a span, a
    determiner-led run begins at each token carrying a
    determiner reading) — over the tokens' INITIAL
    reading sets, the same sets the headship test reads,
    so no instance's narrowing can dissolve a constituent
    and resurrect a head. A run's head is its first head
    candidate: a token carrying a nominal reading, or a
    token carrying no readings at all. Between the
    determiner and the head, material that cannot itself
    head a phrase does not break the run — it is the
    constituent's pre-head material, whatever its
    readings. A run is bounded by the segment's boundary
    signal, the comma: a run that reaches it has reached
    a boundary, not a head. After the head, only
    noun-phrase-continuing material continues the run,
    and a second head candidate ends it."""
    toks = [_token_item(surface, tok.text, tok.index,
                        f2.readings_for_token(surface, tok.text))
            for tok, _zid in segment]
    inside: set[int] = set()
    n = len(toks)
    for a in range(n):
        if not any(r.category == "DET"
                   for r in toks[a].readings):
            continue
        head_seen = _is_head_candidate(toks[a].readings)
        j = a + 1
        while j < n:
            tok = toks[j]
            if tok.text in surface.comma_signals:
                break
            readings = tok.readings
            if _is_head_candidate(readings):
                if head_seen:
                    break
                head_seen = True
                j += 1
                continue
            if _continues_np(readings) or not head_seen:
                j += 1
                continue
            break
        if head_seen:
            inside.update(range(a, j))
    return inside


def _segment_heads_own_complex(surface: Format2Surface,
                               segment: ZoneTokens,
                               inert: frozenset[int]) -> bool:
    """Whether a coordination segment heads its own
    predicate complex (§3.2, amended): some token of the
    segment standing as the segment's predicate material
    carries a finite VERB/AUX reading whose lemma
    has no infinitive or participle reading on that token,
    or a token standing as predicate material carries a
    modal construction's lemma in a finite anchor-category
    reading — a modal is an operator, and an operator
    standing in a segment as its predicate material is
    that segment's own, so the plural modal forms whose
    finite and infinitive shapes coincide (de *können*)
    head their segments as their clauses require. A token
    stands as the segment's predicate material when it
    does not stand inside a nominal constituent of the
    segment (``_nominal_constituent_positions``): a finite
    form standing inside a determiner-led run — as
    pre-head material, as an attributive modifier, as the
    run's head carrying a verbal homograph reading — is
    that constituent's material, and heads nothing; a
    modal lemma carried inside a nominal constituent (the
    nominalised modal, de *das Können*) is the
    constituent's material and heads nothing. The station
    is a fact of the token's constituent, not of its
    form: the word-form test is then applied, as before,
    to the tokens that stand as predicate material. The
    test reads the token's INITIAL reading set — the
    word-form's own ambiguity, prior to any instance's
    narrowing: the auxiliary's finite homograph (de
    *werden*, finite and infinitive in one form), the bare
    verb form that is also the infinitive (en *give*), and
    the participle that is also a finite form (de
    *verlängert*) leave their segment a member of another
    segment's complex; an unambiguous finite form (de
    *kann*, es *paga*) heads its own. The test reads the
    segment's own material: a token returned into the
    level by a dissolved span (§3.3, amended) heads
    nothing there."""
    modal_lemmas = {c.lemma for c in surface.constructions
                    if c.kind == "modal" and c.lemma is not None}
    inside = _nominal_constituent_positions(surface, segment)
    for pos, (tok, _zid) in enumerate(segment):
        if tok.index in inert or pos in inside:
            continue
        readings = f2.readings_for_token(surface, tok.text)
        for r in readings:
            if r.category not in _ANCHOR_CATEGORIES \
                    or not r.satisfies(_FINITE):
                continue
            if r.lemma in modal_lemmas:
                return True
            if not any(r2.lemma == r.lemma
                       and (r2.satisfies({"VerbForm": "Inf"})
                            or r2.satisfies(
                                {"VerbForm": "Part"}))
                       for r2 in readings):
                return True
    return False


def _complex_modal(surface: Format2Surface,
                   segments: list[ZoneTokens],
                   home: ZoneTokens,
                   inert: frozenset[int],
                   occ_tok: TokenItem) -> f2.Construction | None:
    """The modal construction modalising the predicate
    complex the candidate's home segment belongs to, if
    any (§3.2, amended). The segments partition into
    complexes: a complex is one heading segment (per
    `_segment_heads_own_complex`) together with the member
    segments adjoining it — the member run following a
    head belongs to that head's complex, the member run
    standing before the first head belongs to that head's
    complex, and a level with no heading segment is one
    complex of members only. The conversion reads the
    whole complex's finite membership: a modal lemma
    carried by any finite member of it, in a finite
    anchor-category reading, modalises the complex. The
    membership test is the theory's own — lemma, anchor
    category, finite reading, read off the instance's
    narrowed readings — with no zone condition: a member's
    standing zone is the instance's geometry, and a finite
    modal standing in a verb-final clause's middle field
    is its clause's operator whatever zone the template
    assigns it. The scan reads the station condition
    `_segment_heads_own_complex` reads: a token standing
    inside a nominal constituent of its segment
    (``_nominal_constituent_positions``) is that
    constituent's material, not a finite member of the
    segment's predicate complex — the nominalised modal
    inside a determiner-led constituent modalises
    nothing. A returned token (§3.3, amended) is no
    member of the level's complex and is not read. The
    membership is read within the occurrence's own
    comma-delimited run of the complex: the comma is the
    tokeniser's one boundary signal — the same signal the
    conditional kind reads its antecedent and consequent
    runs from — and a complex's membership does not span
    it."""
    head_idx = [k for k, seg in enumerate(segments)
                if _segment_heads_own_complex(surface, seg,
                                              inert)]
    home_at = segments.index(home)
    if not head_idx:
        lo, hi = 0, len(segments) - 1
    else:
        # The complex's head: the nearest heading segment
        # at or before the home segment — or, for a home
        # standing in the member run before the first head
        # (the verb-final shape), the first head itself.
        head_at = max(
            (h for h in head_idx if h <= home_at),
            default=head_idx[0])
        # The first head's complex reaches back over the
        # member run before it; a later head's complex
        # starts at the head — the member run between two
        # heads belongs to the preceding head's complex.
        lo = 0 if head_at == head_idx[0] else head_at
        following = next(
            (h for h in head_idx if h > head_at), None)
        hi = following - 1 if following is not None \
            else len(segments) - 1
    members = [pair for seg in segments[lo:hi + 1]
               for pair in seg]
    occ_at = next((k for k, (tok, _zid) in enumerate(members)
                   if tok is occ_tok), None)
    if occ_at is None:
        # The occurrence stands outside the complex the
        # partition assigns to the home segment (a donor
        # segment the partition bounds off): read the
        # whole complex rather than none of it.
        run = members
    else:
        run_lo = occ_at
        while run_lo > 0 \
                and members[run_lo - 1][0].text not in surface.comma_signals:
            run_lo -= 1
        run_hi = occ_at
        while run_hi < len(members) - 1 \
                and members[run_hi + 1][0].text not in surface.comma_signals:
            run_hi += 1
        run = members[run_lo:run_hi + 1]
    inside_idx = {seg[p][0].index
                  for seg in segments[lo:hi + 1]
                  for p in _nominal_constituent_positions(
                      surface, seg)}
    for tok, _zid in run:
        if tok.index in inert or tok.index in inside_idx:
            continue
        modal = _modal_membership(surface, tok)
        if modal is not None:
            return modal
    return None


def _modal_membership(surface: Format2Surface,
                      tok: TokenItem) -> f2.Construction | None:
    """The modal construction a token is a finite member
    of a predicate complex for, if any (§3.2, amended): a
    construction of kind modal whose lemma the token
    carries in a finite anchor-category reading, read off
    the token's (instance-narrowed) readings."""
    for c in surface.constructions:
        if c.kind == "modal" and c.lemma is not None and any(
                r.lemma == c.lemma
                and r.category in _ANCHOR_CATEGORIES
                and r.satisfies(_FINITE)
                for r in tok.readings):
            return c
    return None


def _subjunctive_membership(surface: Format2Surface,
                            tok: TokenItem) -> bool:
    """Whether a token carries its clause's mood mark
    distinctively (prototype — KONJ-DESIGN): a finite
    anchor-category reading satisfying Mood=Subj, and no
    finite anchor-category reading satisfying Mood=Ind —
    the surface itself distinguishes the mood, so the
    clause's proposition stands presented under the mood
    operator rather than asserted. A form the surface
    also reads as indicative carries no distinctive mark.
    A modal carrier is not read here: the modal
    conversion is a modal complex's disposition, and the
    mood read does not override it."""
    finite = [r for r in tok.readings
              if r.category in _ANCHOR_CATEGORIES
              and r.satisfies(_FINITE)]
    if not finite:
        return False
    if not any(r.satisfies(_SUBJ) for r in finite):
        return False
    if any(r.satisfies(_IND) for r in finite):
        return False
    if _modal_membership(surface, tok) is not None:
        return False
    return True


def _instance_subjunctive(surface: Format2Surface,
                          anchor_tok: TokenItem,
                          effective_anchor: TokenItem) -> bool:
    """Whether the instance's own clause is mood-marked
    (prototype — KONJ-DESIGN): the instance's finite
    anchor — the token the instance composes through —
    carries the mood mark distinctively. The mood is a
    property of the clause, not of the occurrence's
    comma-run: a candidate attesting through this
    instance attests a proposition of this clause,
    however far its occurrence stands from the anchor."""
    return _subjunctive_membership(surface, anchor_tok) \
        or _subjunctive_membership(surface, effective_anchor)


# ------------------------------------------------------------------
# The verdict: a quote judged in its containing instance
# ------------------------------------------------------------------


def candidate_for_relation(surface: Format2Surface,
                           subject: str, relation_text: str,
                           object_: str) -> Candidate:
    """Build the candidate for one stated relation text,
    reading the request side with the same declared data as
    the text side (§1.5): the predicate lemma is the
    lexical verb's — a periphrastic relation (auxiliary +
    participle or infinitive) is requested by its content
    verb, and a bare auxiliary relation by the auxiliary; a
    negated determiner in the relation text requests the
    determiner proposition, a sentence negator the
    predicate-complex negation, and a concord member the
    same whole-proposition negation its clause-side
    composition states; a stranded particle names
    its separable complex. A relation text carrying no
    verb reading names no proposition and is refused."""
    if " ".join(_fold(relation_text).split()) \
            in surface.garbled_relations:
        raise ValueError(
            f"relation text {relation_text!r} is one of the "
            f"surface's declared garbled relations; it names "
            f"no proposition")
    tokens = [_token_item(surface, text, i,
                          f2.readings_for_token(surface, text))
              for i, text in enumerate(
                  _sentence_tokens(surface, relation_text))]
    negation: str | None = None
    negator: str | None = None
    for tok in tokens:
        for c in surface.constructions:
            if c.kind == "negator" \
                    and c.construction == "determiner" and any(
                        r.category == "DET"
                        and r.lemma == c.lemma
                        and r.satisfies({"Polarity": "Neg"})
                        for r in tok.readings):
                negation = "determiner"
                negator = c.lemma
    if negation is None:
        for tok in tokens:
            for c in surface.constructions:
                if c.kind == "negator" \
                        and c.construction in ("sentence",
                                               "copula") \
                        and c.lemma is not None and any(
                            r.lemma == c.lemma
                            for r in tok.readings):
                    negation = "sentence"
                    negator = c.lemma
                    break
            if negation is not None:
                break
    if negation is None:
        # A concord member in the relation text requests
        # the member-negated proposition. The member's
        # clause-side composition negates the whole
        # proposition — the composition _compose_requested
        # names "sentence" — so the request is typed by
        # that name: a member-negated clause and a
        # negator-negated clause state the same requested
        # proposition, and neither satisfies a determiner
        # or constituent request.
        for tok in tokens:
            if any(c.kind == "negator"
                   and c.construction == "concord-member"
                   and c.lemma is not None
                   and any(r.lemma == c.lemma
                           and r.satisfies(
                               {"Polarity": "Neg"})
                           for r in tok.readings)
                   for c in surface.constructions):
                negation = "sentence"
    particle: str | None = None
    for tok in tokens:
        for r in tok.readings:
            if r.category == "PART" and r.lemma != tok.folded:
                particle = r.lemma
    lemma: str | None = None
    for tok in tokens:
        verbs = sorted({r.lemma for r in tok.readings
                        if r.category == "VERB"})
        if verbs:
            lemma = verbs[0]
            break
    if lemma is None:
        for tok in tokens:
            aux = sorted({r.lemma for r in tok.readings
                          if r.category == "AUX"})
            if aux:
                lemma = aux[0]
                break
    if lemma is None:
        raise ValueError(
            f"relation text {relation_text!r} carries no "
            f"verb reading under this surface; it names no "
            f"proposition")
    return Candidate(subject, lemma, object_,
                     relation_negation=negation,
                     relation_particle=particle,
                     relation_negator=negator)


def _find_span(folded: list[str],
               quote_folded: list[str]) -> tuple[int, int] | None:
    n = len(quote_folded)
    for i in range(len(folded) - n + 1):
        if folded[i:i + n] == quote_folded:
            return i, i + n - 1
    # A quote whose last token is word-cut against the
    # excerpt — the excerpt's token continues past the
    # quote's end (an ending fused onto the quoted form in
    # the sentence that contains it) — still narrows to
    # its containing sentence: the span is the quote's
    # tokens, with the final excerpt token carrying the
    # quote's final token as a proper prefix.
    for i in range(len(folded) - n + 1):
        if folded[i:i + n - 1] == quote_folded[:-1] \
                and folded[i + n - 1] != quote_folded[-1] \
                and folded[i + n - 1].startswith(
                    quote_folded[-1]):
            return i, i + n - 1
    return None


def _blocks_with_context(
        items: list[Item], level_tokens: list[TokenItem],
        level_inert: frozenset[int] = frozenset(),
) -> list[tuple[NestedSpan, list[NestedSpan],
                list[tuple[int, TokenItem]],
                frozenset[int]]]:
    """Every nested span, with the context of the level it
    stands in: the level's own spans (in order), the
    level's direct tokens — its tokens not inside any of
    its spans (boundary markers included; a marker belongs
    to the level, not to the instance it opens) — and the
    level's inert set, the indices of the tokens returned
    into it by dissolved spans (§3.3, amended): a head
    named for a span standing in this level is one of the
    level's own tokens, never a returned one. Matrix-side
    constructions (denial, §3.4) are read off this context:
    their carriers stand among the direct tokens, and their
    complement slot is one of the level's spans. A span's
    blocks are enumerated from two levels: the span's own
    carved items — where a block stands whether or not an
    instance absorbed it, with the span's whole level as
    its context — and the zones of the span's instances,
    where a block absorbed into an instantiated clause
    stands with that clause's items as its context."""
    blocks = [it.span for it in items
              if isinstance(it, BlockItem)]
    interior = {t.index for b in blocks for t in b.tokens}
    direct = [(t.index, t) for t in level_tokens
              if t.index not in interior]
    out: list[tuple[NestedSpan, list[NestedSpan],
                    list[tuple[int, TokenItem]],
                    frozenset[int]]] = []
    for b in blocks:
        out.append((b, blocks, direct, level_inert))
    for b in blocks:
        out.extend(_blocks_with_context(
            list(b.items), list(b.tokens), b.inert))
        for inst in b.instances:
            sub_items = [it for _zid, zone_items in inst.zones
                         for it in zone_items]
            out.extend(_blocks_with_context(
                sub_items, list(b.tokens), inst.inert))
    return out


def _firing_denials(
        surface: Format2Surface,
        direct: list[tuple[int, TokenItem]],
) -> list[tuple[f2.Construction, int]]:
    """The denial constructions firing over one level's
    direct tokens, as (construction, carrier index) pairs:
    a lemma-typed denial fires on a direct token carrying
    its lemma; a frame-typed denial fires when its carrier
    forms stand as a contiguous run of direct tokens."""
    out: list[tuple[f2.Construction, int]] = []
    folded = [t.folded for _i, t in direct]
    negator_lemmas = {
        c.lemma for c in surface.constructions
        if c.kind == "negator"
        and c.construction in ("sentence", "copula")
        and c.lemma is not None}
    for c in surface.constructions:
        if c.kind != "denial":
            continue
        if c.lemma is not None:
            hit = next(
                (i for i, t in direct
                 if any(r.lemma == c.lemma
                        for r in t.readings)), None)
            if hit is not None:
                out.append((c, hit))
        elif c.carriers:
            n = len(c.carriers)
            for k in range(len(direct) - n + 1):
                if tuple(folded[k:k + n]) != c.carriers:
                    continue
                # A frame whose carrier run is immediately
                # preceded by the sentence negator is itself
                # negated: a negated doubt frame does not
                # deny its complement (no dudo que … asserts,
                # in the reading the pack's stage record E-5
                # fixed). Lemma-typed denials are not
                # governed this way: a negated denial verb
                # still fires on its surface, and its
                # complement holds.
                if k > 0 and any(
                        r.lemma in negator_lemmas
                        and r.satisfies({"Polarity": "Neg"})
                        for r in direct[k - 1][1].readings):
                    continue
                out.append((c, direct[k][0]))
                break
    return out


def _complement_denial(
        surface: Format2Surface, blocks: list[NestedSpan],
        direct: list[tuple[int, TokenItem]],
        block: NestedSpan) -> f2.Construction | None:
    """The denial construction whose complement slot
    ``block`` fills, if any: the block is the first
    complementiser span standing after the denial's carrier
    in the same level — or, when no complementiser span
    follows the carrier and the carrier is the level's last
    direct token, the last argument-shaped span (adnominal
    or quotative) standing before it: a verb-final denial
    predicate closes its level, and the proposition it
    denies is the nominalised clause standing as its
    subject, which precedes it. A denial's complement is
    identified by the matrix construction and the slot,
    never by the complement's own content."""
    for c, carrier_index in sorted(
            _firing_denials(surface, direct),
            key=lambda pair: pair[1]):
        complement = next(
            (b for b in blocks
             if b.boundary.kind == "complementiser"
             and b.start > carrier_index), None)
        if complement is None and direct \
                and carrier_index == direct[-1][0]:
            complement = next(
                (b for b in reversed(blocks)
                 if b.boundary.kind in ("adnominal",
                                        "quotative")
                 and b.end < carrier_index), None)
        if complement is block:
            return c
    return None


def _complement_report(
        surface: Format2Surface, blocks: list[NestedSpan],
        direct: list[tuple[int, TokenItem]],
        block: NestedSpan) -> f2.Construction | None:
    """The report construction whose complement slot
    ``block`` fills, if any. A reported proposition is
    its source's, not the author's: the report predicate,
    not the complementiser, is what excludes it (the
    legacy mechanism's governor shape). The slot is the
    span the predicate governs in its level, in any of
    the complement's structural forms: a complementiser
    or quotative span standing after the carrier — the
    first such span, together with every further such
    span standing in the same uninterrupted run of spans
    after it (a coordination of complements is one slot
    under one governor; the run is broken by any direct
    token but the comma, the boundary signal) — and the
    complementiser or quotative span standing before the
    carrier, with only the comma between the span and the
    carrier, or only the comma and the reporting clause's
    own subject: the quote-first order, in which the
    governed span precedes its speech predicate, and the
    reporting clause reads in either of its orders —
    the carrier immediately after the comma (the inverted
    order), or its subject standing between the comma and
    the carrier (the subject-first order). The comma is
    the boundary signal, and stands wherever the surface
    places it — in the gap, or inside the span's closing
    mark, where the gap holds the subject alone. The
    subject is the one nominal constituent the gap
    consists of, standing adjacent to the carrier. A
    quotation split by its carrier stands on both sides
    of it and is one complement in two parts; each part
    standing in the arrangement is claimed. The nearest
    such governor claims the slot."""
    claims: list[tuple[int, f2.Construction]] = []
    for c in surface.constructions:
        if c.kind != "report" or c.lemma is None:
            continue
        hit = next(
            (i for i, t in direct
             if any(r.lemma == c.lemma for r in t.readings)),
            None)
        if hit is not None:
            claims.append((hit, c))

    def _gap_is_signal(lo: int, hi: int) -> bool:
        return all(t.text in surface.comma_signals
                   for i, t in direct if lo < i < hi)

    def _gap_is_subject(lo: int, hi: int) -> bool:
        # The gap between the span and the carrier is the
        # comma and the reporting clause's own subject.
        # The comma — the boundary signal — may stand in
        # the gap (the German order, after the closing
        # mark) or inside the span's closing mark (the
        # English order), where the gap holds the subject
        # alone. The subject is the one nominal
        # constituent the rest of the gap consists of, by
        # the level's own constituency reading: a pronoun
        # heads itself; any other subject is one headed
        # constituent covering the run, and no token of
        # the run carries a finite reading — the carrier
        # is the reporting clause's only finite verb.
        gap = [t for i, t in direct if lo < i < hi]
        while gap and gap[0].text in surface.comma_signals:
            gap = gap[1:]
        if not gap or any(t.text in surface.comma_signals
                          for t in gap):
            return False
        if any(_has_finite_reading(t.readings)
               for t in gap):
            return False
        if len(gap) == 1 and gap[0].readings and all(
                r.category == "PRON"
                for r in gap[0].readings):
            return True
        spans = _field_constituents(
            [(t, None) for t in gap],
            surface.comma_signals)
        if len(spans) != 1 \
                or len(spans[0]["tokens"]) != len(gap):
            return False
        head = spans[0]["head"]
        return head is not None and _is_head_candidate(
            head.readings)

    for carrier_index, c in sorted(
            claims, key=lambda pair: pair[0], reverse=True):
        following = sorted(
            (b for b in blocks
             if b.boundary.kind in ("complementiser",
                                    "quotative")
             and b.start > carrier_index),
            key=lambda b: b.start)
        if following:
            run = [following[0]]
            for b in following[1:]:
                if _gap_is_signal(run[-1].end, b.start):
                    run.append(b)
                else:
                    break
            if any(b is block for b in run):
                return c
        before = [b for b in blocks
                  if b.boundary.kind in ("complementiser",
                                         "quotative")
                  and b.end < carrier_index]
        if before:
            last = max(before, key=lambda b: b.end)
            if last is block and (
                    _gap_is_signal(last.end, carrier_index)
                    or _gap_is_subject(
                        last.end, carrier_index)):
                return c
    return None


def _infinitival_instance(
        toks: list, occ_tok: TokenItem,
        subj_idx: list[int]) -> bool:
    """Whether the judged instance is an infinitival
    embedding: the infinitive particle stands between the
    judged clause's subject (or the instance's start,
    where no subject token precedes) and the candidate's
    occurrence, presenting the occurrence as an infinitive
    — "the company to supply screws", against the
    mandative's bare finite form, "the company supply
    screws", whose verb the same particle does not
    present. The particle is read by its category: a token
    carrying a particle reading in that stretch."""
    before = [i for i in subj_idx if i < occ_tok.index]
    lo = max(before) if before else -1
    return any(
        lo < t.index < occ_tok.index
        and any(r.category == "PART" for r in t.readings)
        for t, _z in toks)


def _bare_gap_clean(
        surface: Format2Surface,
        toks: list, idx: int, run_start: int) -> bool:
    """Whether nothing separates a carrier at ``idx`` from
    the clause whose run starts at ``run_start``: no comma
    (the boundary signal), no boundary marker (a marked
    clause is a span, and the span claims read it), and no
    finite token (a finite token between the carrier and
    the clause heads an intervening clause) stands between
    them."""
    gap = [t for t, _z in toks if idx < t.index < run_start]
    return not (
        any(t.text in surface.comma_signals for t in gap)
        or any(_boundary_at(surface, t) is not None
               for t in gap)
        or any(_has_finite_reading(t.readings) for t in gap))


def _subject_stretch(
        segments: list, seg_pos: dict[int, int],
        idx: int, comma_signals) -> list[TokenItem]:
    """The stretch of the carrier's segment that ends at
    the carrier at ``idx``: its tokens back to the last
    comma, the boundary signal."""
    cseg = segments[seg_pos[idx]]
    stretch: list[TokenItem] = []
    for t, _z in reversed(
            [p for p in cseg if p[0].index < idx]):
        if t.text in comma_signals:
            break
        stretch.insert(0, t)
    return stretch


def _stretch_presented(
        surface: Format2Surface,
        stretch: list[TokenItem]) -> bool:
    """Whether a stretch presents a subject: a headed
    nominal constituent stands in it, or the pronoun that
    closes it."""
    if not stretch:
        return False
    return any(
        r.category == "PRON"
        for r in stretch[-1].readings) or any(
        cn["head"] is not None
        for cn in _field_constituents(
            [(t, None) for t in stretch],
            surface.comma_signals))


def _carrier_subject_presented(
        surface: Format2Surface,
        segments: list, seg_pos: dict[int, int],
        idx: int) -> bool:
    """Whether the carrier at ``idx`` heads a clause of its
    own whose subject its clause presents: the stretch of
    the carrier's segment that ends at the carrier — back
    to the last comma, the boundary signal — presents it
    (`_stretch_presented`). A token carrying the carrier's
    lemma only as a homograph inside a noun phrase (the
    "State" of "State Department told …") has no subject
    of its own before it: the stretch that ends at it is
    empty, or is the phrase's own determiner fragment,
    headless."""
    return _stretch_presented(
        surface, _subject_stretch(
            segments, seg_pos, idx, surface.comma_signals))


def _conjunct_subject_presented(
        surface: Format2Surface,
        stretch: list[TokenItem]) -> bool:
    """Whether a stretch standing in a coordination-opened
    segment readably presents a subject: a determiner-led
    constituent stands in it, or a pronoun stands in it.
    Those are the presentations this pack's data makes
    readable. A bare nominal head is not one: common
    nouns and possessives carry no readings in the pack,
    so their headedness is structural only, and a lone
    structurally headed constituent is the same shape
    for a subject, a bare name, and an adjunct (a
    fronted adverb) — across a junction the claim does
    not guess among them. The subject a conjunct's
    claim rests on must be read, not supposed; the
    configurations this leaves unclaimed are the named
    unread-subject residual (P10-PASS §3)."""
    if not stretch:
        return False
    if any(r.category == "PRON"
           for t in stretch for r in t.readings):
        # A pronoun standing in a pre-anchor stretch is
        # the clause's subject (or its phrase's
        # determiner): pronouns stand in no adjunct in
        # that position.
        return True
    return any(
        cn["det_led"]
        for cn in _field_constituents(
            [(t, None) for t in stretch],
            surface.comma_signals))


def _segment_opens_coordination(
        template: Template,
        segments: list, seg_pos: dict[int, int],
        idx: int) -> bool:
    """Whether the segment containing ``idx`` opens with
    a coordination marker — the segment is a conjunct."""
    cseg = segments[seg_pos[idx]]
    if not cseg:
        return False
    hit = _coordination_hit(
        template.coordination_markers, cseg[0][0])
    return hit is not None and hit.position == "opens"


def _inherited_subject_presented(
        surface: Format2Surface,
        template: Template,
        segments: list, seg_pos: dict[int, int],
        idx: int, inert: frozenset[int]) -> bool:
    """Whether the carrier at ``idx`` presents its subject
    by inheritance: it heads a coordination-opened
    segment's clause with nothing but the opening marker
    before it, and the preceding segment's last finite
    anchor heads a clause readably presenting its
    subject (`_conjunct_subject_presented`) — the
    coordination carries that subject over to the
    carrier's clause, the template's own read of a
    subjectless conjunct applied to the carrier's side.
    A carrier presenting no subject of its own and
    inheriting none heads no clause the claim can read."""
    cpos = seg_pos[idx]
    if cpos == 0:
        return False
    cseg = segments[cpos]
    if not cseg:
        return False
    hit = _coordination_hit(
        template.coordination_markers, cseg[0][0])
    if hit is None or hit.position != "opens":
        return False
    stretch = _subject_stretch(
        segments, seg_pos, idx, surface.comma_signals)
    if [t.index for t in stretch] != [cseg[0][0].index]:
        return False
    prev = segments[cpos - 1]
    anchors = [t.index for t, _z in prev
               if _has_finite_reading(t.readings)
               and t.index not in inert]
    if not anchors:
        return False
    # The preceding segment's last finite anchor heads the
    # clause the conjunct continues; that clause's subject
    # presentation — read with the conjunct read, so an
    # unread stretch (a fronted adverb on a subjectless
    # clause) supplies nothing — is what the coordination
    # carries over.
    return _conjunct_subject_presented(
        surface, _subject_stretch(
            segments, seg_pos, anchors[-1],
            surface.comma_signals))


def _carrier_stationed(
        surface: Format2Surface,
        segments: list, seg_pos: dict[int, int],
        idx: int) -> bool:
    """Whether the carrier at ``idx`` stands as its
    segment's predicate material, not inside a nominal
    constituent of the segment (the station condition
    ``_complex_modal`` reads)."""
    cseg = segments[seg_pos[idx]]
    inside = {cseg[p][0].index
              for p in _nominal_constituent_positions(
                  surface, cseg)}
    return idx not in inside


def _continuation_claimed(
        surface: Format2Surface,
        segments: list,
        occ_seg: int, idx: int,
        subj_idx: list[int],
        inert: frozenset[int],
        toks: list) -> bool:
    """Whether the coordination-opened segment at
    ``occ_seg`` continues the clause the carrier at
    ``idx`` claims as its bare complement in the segment
    immediately before it: the junction carries no comma
    (the preceding segment does not end with one, and no
    comma follows the marker), the judged clause's subject
    stands in the preceding segment — the inheritance the
    template itself reads for a subjectless conjunct — the
    preceding segment heads a clause of its own, and the
    carrier stands before that clause's own material —
    its inherited subject and its predicate anchor — with
    nothing separating them (the direct test's geometry,
    read over the preceding segment)."""
    if occ_seg == 0:
        return False
    prev = segments[occ_seg - 1]
    if not prev or prev[-1][0].text in surface.comma_signals:
        return False
    seg = segments[occ_seg]
    if len(seg) > 1 and seg[1][0].text in surface.comma_signals:
        return False
    prev_idx = {t.index for t, _z in prev}
    inherited = [i for i in subj_idx if i in prev_idx]
    if not inherited:
        return False
    if not _segment_heads_own_complex(surface, prev, inert):
        return False
    anchors = [t.index for t, _z in prev
               if _has_finite_reading(t.readings)
               and t.index not in inert
               and t.index != idx]
    if not anchors:
        return False
    start = min(inherited + anchors)
    if idx >= start:
        return False
    if not _bare_gap_clean(surface, toks, idx, start):
        return False
    return True


def _bare_report_claim(
        surface: Format2Surface,
        template: Template,
        toks: list, segments: list,
        seg_pos: dict[int, int],
        occ_tok: TokenItem,
        complex_tokens: list,
        material: list[int],
        subj_idx: list[int],
        inert: frozenset[int]) -> f2.Construction | None:
    """The report construction whose bare complement the
    judged clause stands in, if any. A report predicate's
    complement stands in its slot in three structural
    forms: a complementiser span and a quotative span —
    both claimed as spans (`_complement_report`) — and
    the bare clause, which no boundary marker opens, so
    no span is carved for the claim to take: the clause
    itself is the slot's filler. The bare form is read
    off the judging instance's own structure: a finite
    report carrier stands before the judged clause's own
    material — its predicate complex and the candidate's
    named endpoints — and between the carrier and that
    material stands nothing that separates the clause
    from the carrier's slot: no comma (the boundary
    signal — a clause a comma separates from its carrier
    stands as the level's next clause, attributed or
    adjoined, not as the carrier's complement), no
    boundary marker (a marked clause is a span, and the
    span claim reads it), and no finite token (a finite
    token between the carrier and the clause heads an
    intervening clause, and the judged clause stands in
    that clause's slot or beyond it, not in the
    carrier's). The judged clause's own material is read
    per carrier: an endpoint occurrence standing before
    the carrier is the carrier's own clause's material —
    the subject the carrier's clause presents, when the
    same endpoint names it — not the framed clause's, and
    the framed clause's run starts at its complex and at
    the endpoint occurrences that stand after the
    carrier. A coordination-opened segment is read two
    ways: as the claimed clause's own continuation, when
    its judged clause inherits the claimed clause's
    subject across a comma-less junction
    (`_continuation_claimed`) — the coordination then
    stands inside the complement, and both conjuncts fill
    the slot — and on its own material, when a carrier
    the segment itself presents stands before the judged
    clause in the direct geometry above: the marker opens
    the segment, it does not exempt the clause the
    segment presents. A conjunct presenting its own
    subject under no carrier of its own is claimed by
    neither read: an earlier segment's carrier reaches it
    only through the continuation read, and the direct
    read's gap — the earlier clause's own finite
    predicate — bars the rest. The carrier is no part of
    the judged clause's own predicate complex, and does not stand
    inside a nominal constituent of its segment (the
    station condition), and heads a clause of its own:
    the stretch of its segment that ends at the carrier
    presents its subject (`_carrier_subject_presented`).
    The nearest such carrier claims the clause."""
    if _infinitival_instance(toks, occ_tok, subj_idx):
        # The bare form frames a finite clause: a judged
        # instance whose occurrence the infinitive
        # particle presents is an infinitival embedding,
        # another form's material.
        return None
    occ_seg = seg_pos[occ_tok.index]
    seg = segments[occ_seg]
    continuation = False
    if seg:
        hit = _coordination_hit(
            template.coordination_markers, seg[0][0])
        if hit is not None and hit.position == "opens":
            continuation = True
    complex_idx = {t.index for t in complex_tokens}
    complex_start = min(t.index for t in complex_tokens)
    claims: list[tuple[int, TokenItem, f2.Construction]] \
        = []
    for c in surface.constructions:
        if c.kind != "report" or c.lemma is None:
            continue
        for tok, _z in toks:
            if tok.index >= complex_start \
                    or tok.index in inert \
                    or tok.index in complex_idx:
                continue
            if any(r.lemma == c.lemma
                   and r.satisfies(_FINITE)
                   for r in tok.readings):
                claims.append((tok.index, tok, c))
    for idx, _carrier, c in sorted(
            claims, key=lambda p: p[0], reverse=True):
        if not _carrier_stationed(surface, segments,
                                  seg_pos, idx):
            continue
        presented = _carrier_subject_presented(
            surface, segments, seg_pos, idx)
        if presented and _segment_opens_coordination(
                template, segments, seg_pos, idx):
            # In a conjunct, the carrier's own subject
            # presentation takes the conjunct read: an
            # unread stretch presents nothing across a
            # junction.
            presented = _conjunct_subject_presented(
                surface, _subject_stretch(
                    segments, seg_pos, idx,
                    surface.comma_signals))
        if not presented \
                and not _inherited_subject_presented(
                    surface, template, segments, seg_pos,
                    idx, inert):
            continue
        if continuation:
            if _continuation_claimed(
                    surface, segments, occ_seg, idx,
                    subj_idx, inert, toks):
                return c
            if seg_pos[idx] != occ_seg:
                # Across the junction, the continuation
                # read is the only reach: the direct read
                # is a within-stretch read, and the marker
                # separates the earlier segment's material
                # from the judged clause for it.
                continue
        after = [i for i in material if i > idx]
        run_start = min(
            [t.index for t in complex_tokens] + after) \
            if after else complex_start
        if not _bare_gap_clean(surface, toks, idx,
                               run_start):
            continue
        return c
    return None


def _bare_directive_claim(
        surface: Format2Surface,
        template: Template,
        toks: list, segments: list,
        seg_pos: dict[int, int],
        occ_tok: TokenItem,
        complex_tokens: list,
        material: list[int],
        subj_idx: list[int],
        inert: frozenset[int]) -> f2.Construction | None:
    """The directive construction whose bare complement
    the judged clause stands in, if any: the bare form of
    the directive claim, the sibling of `_bare_report_claim`
    for the governor family `_complement_directive` serves
    in span form. A directive's complement is presented as
    content to be realised, not asserted, in the bare form
    exactly as in the complementiser form; the bare form
    is read with the bare report claim's geometry — the
    carrier before the framed clause's own material (read
    per carrier, as there), nothing separating them, the
    station condition, and the continuation read for a
    coordination-opened segment. Two conditions are the
    directive family's own. The accomplishment exception
    is read as `_firing_directives` reads it: a carrier
    standing in the construction's declared accomplishment
    form (a finite past carrier) does not fire, in the
    bare form as in the span form — the complement stands
    as realised fact. And the carrier's subject condition
    is the directive clause's own: a directive carrier
    heads its clause in the forms the directive
    presentation takes — finite, with its subject
    presented as the report claim reads a subject; or
    subjectless, the imperative and infinitive forms,
    whose clause presents no subject to read. The
    subject condition reads the stretch behind the
    carrier's own presentation material: the infinitive
    particle presenting an infinitive carrier is the
    carrier's clause material, not a subject the clause
    fails to present. The
    homograph separation the subject condition performs
    for report carriers is performed here by the station
    condition and the carrier inventory itself: a
    directive lemma's readings are verbal only, so no
    token carrying one stands as a noun phrase's member
    by reading, and a participial carrier — the one form
    that stands inside other constituents — is no carrier
    here, as it is none for report."""
    if _infinitival_instance(toks, occ_tok, subj_idx):
        # As the bare report claim: an infinitival judged
        # instance is another embedding's material.
        return None
    occ_seg = seg_pos[occ_tok.index]
    seg = segments[occ_seg]
    continuation = False
    if seg:
        hit = _coordination_hit(
            template.coordination_markers, seg[0][0])
        if hit is not None and hit.position == "opens":
            continuation = True
    complex_idx = {t.index for t in complex_tokens}
    complex_start = min(t.index for t in complex_tokens)
    claims: list[tuple[int, TokenItem, f2.Construction]] \
        = []
    for c in surface.constructions:
        if c.kind != "directive" or c.lemma is None:
            continue
        for tok, _z in toks:
            if tok.index >= complex_start \
                    or tok.index in inert \
                    or tok.index in complex_idx:
                continue
            if not any(r.lemma == c.lemma
                       and r.category in _ANCHOR_CATEGORIES
                       and (r.satisfies(_FINITE)
                            or r.satisfies({"VerbForm": "Inf"}))
                       for r in tok.readings):
                continue
            if c.accomplishment_form == "finite_past" and any(
                    r.lemma == c.lemma
                    and r.satisfies(_FINITE)
                    and r.satisfies({"Tense": "Past"})
                    for r in tok.readings):
                continue
            claims.append((tok.index, tok, c))
    for idx, _carrier, c in sorted(
            claims, key=lambda p: p[0], reverse=True):
        if not _carrier_stationed(surface, segments,
                                  seg_pos, idx):
            continue
        stretch = _subject_stretch(
            segments, seg_pos, idx, surface.comma_signals)
        while stretch and any(
                r.category == "PART"
                for r in stretch[-1].readings):
            # The carrier's own presentation material —
            # the infinitive particle presenting it — is
            # not subject material; the subject condition
            # reads the stretch behind it.
            stretch.pop()
        if stretch and not _stretch_presented(
                surface, stretch) \
                and not _inherited_subject_presented(
                    surface, template, segments, seg_pos,
                    idx, inert):
            continue
        if stretch and _segment_opens_coordination(
                template, segments, seg_pos, idx) \
                and not _conjunct_subject_presented(
                    surface, stretch) \
                and not _inherited_subject_presented(
                    surface, template, segments, seg_pos,
                    idx, inert):
            # In a conjunct, an unread stretch presents
            # no subject for the carrier's own read
            # either; only the inheritance read remains.
            continue
        if continuation:
            if _continuation_claimed(
                    surface, segments, occ_seg, idx,
                    subj_idx, inert, toks):
                return c
            if seg_pos[idx] != occ_seg:
                continue
        after = [i for i in material if i > idx]
        run_start = min(
            [t.index for t in complex_tokens] + after) \
            if after else complex_start
        if not _bare_gap_clean(surface, toks, idx,
                               run_start):
            continue
        return c
    return None


def _firing_directives(
        surface: Format2Surface,
        direct: list[tuple[int, TokenItem]],
) -> list[tuple[f2.Construction, int]]:
    """The directive constructions firing over one
    level's direct tokens, as (construction, carrier
    index) pairs: a directive fires on a direct token
    carrying its lemma — except on the carrier form the
    construction declares as its accomplishment form:
    where the lemma stands in the finite past form, it
    carries the accomplishment reading (the complement
    stands as realised fact, and the author asserts it),
    and the claim does not fire."""
    out: list[tuple[f2.Construction, int]] = []
    for c in surface.constructions:
        if c.kind != "directive" or c.lemma is None:
            continue
        hit = next(
            (i for i, t in direct
             if any(r.lemma == c.lemma
                    for r in t.readings)), None)
        if hit is None:
            continue
        if c.accomplishment_form == "finite_past":
            carrier = next(t for i, t in direct
                           if i == hit)
            if any(r.lemma == c.lemma
                   and r.satisfies(_FINITE)
                   and r.satisfies({"Tense": "Past"})
                   for r in carrier.readings):
                continue
        out.append((c, hit))
    return out


def _complement_directive(
        surface: Format2Surface, blocks: list[NestedSpan],
        direct: list[tuple[int, TokenItem]],
        block: NestedSpan) -> f2.Construction | None:
    """The directive construction whose complement slot
    ``block`` fills, if any: the block is the first
    complementiser span standing after the directive's
    carrier in the same level. A directive's complement
    is presented as content to be realised — an
    instruction's, a requirement's, a demand's matter —
    not asserted by the author: the directive member of
    the same premise family the report and denial claims
    serve, identified, like theirs, by the matrix
    construction and the slot, never by the complement's
    own content."""
    for c, carrier_index in sorted(
            _firing_directives(surface, direct),
            key=lambda pair: pair[1]):
        complement = next(
            (b for b in blocks
             if b.boundary.kind == "complementiser"
             and b.start > carrier_index), None)
        if complement is block:
            return c
    return None


def _copula_argument(
        surface: Format2Surface, blocks: list[NestedSpan],
        direct: list[tuple[int, TokenItem]],
        block: NestedSpan,
        bound_head: TokenItem | None) -> f2.Construction | None:
    """The copula negator whose nominalised argument
    ``block`` is, if any (§3.3, the copula shape, matrix
    side): a direct token of the level carries the
    copula's lemma in a finite reading — the construction
    fires — and the block, an adnominal span, has as its
    bound head the direct token immediately preceding the
    carrier among the level's direct tokens, boundary
    markers and boundary signals skipped, as the head
    selection itself skips them. The copula's argument is
    identified by the matrix construction and the slot —
    the head's adjacency to the carrier — never by the
    nominalisation's own content, and the rule keys on
    the head's adjacency, not on the argument's
    grammatical role: a subject nominalisation and a
    predicate nominalisation alike present their head
    immediately before the copula. No fallback branch is
    declared: a firing shape whose argument's head does
    not stand immediately before the carrier is not this
    configuration."""
    if block.boundary.kind != "adnominal" \
            or bound_head is None:
        return None
    markers = {b.marker.index for b in blocks}
    for c in surface.constructions:
        if c.kind != "negator" or c.construction != "copula" \
                or c.lemma is None:
            continue
        carrier = next(
            (i for i, t in direct
             if any(r.lemma == c.lemma
                    and r.satisfies(_FINITE)
                    for r in t.readings)), None)
        if carrier is None:
            continue
        before = [t for i, t in direct
                  if i < carrier and i not in markers
                  and t.text not in surface.comma_signals]
        if before and before[-1] is bound_head:
            return c
    return None


def _all_extents(items: list[Item],
                 level_extents: tuple[Extent, ...]) \
        -> list[Extent]:
    """Every extent recorded in a level and in the spans
    standing in it, at any depth: the level's own extents,
    each standing block's extents, and — walking the same
    two sources `_blocks_with_context` walks, the block's
    own level and the zones of its instances — the extents
    of the blocks standing inside them. Identification is
    a verdict-level act over extents (§3.4): the verdict
    enumerates an extent wherever its material stands,
    whether or not any itemisation enumerates the block
    that carried it."""
    out = list(level_extents)
    blocks = [it.span for it in items
              if isinstance(it, BlockItem)]
    for b in blocks:
        out.extend(b.extents)
        out.extend(_all_extents(list(b.items), ()))
        for inst in b.instances:
            sub_items = [it for _zid, zone_items in inst.zones
                         for it in zone_items]
            out.extend(_all_extents(sub_items, ()))
    return out


def _candidate_material(surface: Format2Surface,
                        candidate: Candidate,
                        tokens: tuple[TokenItem, ...]) -> bool:
    """Whether the candidate's own material stands inside
    a span or an extent: a token at the end of a run
    naming an endpoint, or a token carrying the relation's
    lemma or its separable particle. §3.4's
    identification-failure rule is scoped to the affected
    span's candidate — a span the mechanism cannot
    identify refuses the candidate judged from it, and
    no other."""
    subj_lemmas = endpoint_lemmas(
        surface, candidate.subject, candidate.subject_lemma)
    obj_lemmas = endpoint_lemmas(
        surface, candidate.object_, candidate.object_lemma)
    for pos, tok in enumerate(tokens):
        if run_names_endpoint(
                surface, tokens, pos, candidate.subject,
                subj_lemmas):
            return True
        if run_names_endpoint(
                surface, tokens, pos, candidate.object_,
                obj_lemmas):
            return True
        if any(r.lemma == candidate.relation
               for r in tok.readings):
            return True
        if candidate.relation_particle is not None and any(
                r.category == "PART"
                and r.lemma == candidate.relation_particle
                for r in tok.readings):
            return True
    return False


def template_verdict(surface: Format2Surface,
                     candidate: Candidate, quote: str,
                     excerpt: str) -> TemplateVerdict:
    """Judge ``candidate`` for ``quote`` inside ``excerpt``.

    The re-check unit is the instance containing the quote:
    every instance whose span the quote touches — root
    instances, and nested instances at any depth — judges the
    candidate on its own tokens, and a nested instance whose
    boundary environment excludes its propositions refuses a
    candidate it would otherwise attest. Whether the
    proposer included the frame in the quote no longer
    matters: the frame's instance is identified from the
    boundary markers in the sentence, not from the quote's
    extent. An embedding marker whose span yields no
    instance leaves its extent unjudged: the extent refuses
    the candidate whose own material stands in it, whether
    or not any itemisation enumerates the span as a block
    (identification failure never skips an exclusion).
    A nested instance standing in a denial construction's
    complement slot is denied instead: an attestation is
    refused as denied, and a refusal by negation holds —
    denial composed with a negated complement is not an
    attestation of the opposite. A nested instance standing
    in a report construction's complement slot is excluded
    as reported. A nested instance standing in a directive
    construction's complement slot is excluded as directed:
    its proposition is presented as content to be realised,
    not asserted. An adnominal instance whose span stands
    as the nominalised argument of a firing copula
    negator is judged under the copula's polarity
    instead: an attestation is refused as negated by the
    copula, and a refusal by negation inside the span
    holds — the copula negating an already-negated
    nominalisation does not compose into an attestation
    of the opposite. Composition: an attestation stands only
    when no judging instance refuses. When no instance
    attests or refuses, the first instance's verdict is
    surfaced, with the headship ground of any instance whose
    attestation the headship check downgraded recorded
    alongside it — the movement carries its cause."""
    quote_folded = [_fold(t)
                    for t in _sentence_tokens(surface, quote)]
    if not quote_folded:
        return TemplateVerdict(UNATTESTED, None,
                               ("quote:empty",), ())
    for sentence in _sentences(excerpt,
                               surface.sentence_boundaries):
        tokens = [_token_item(surface, text, i,
                              f2.readings_for_token(surface, text))
                  for i, text in enumerate(
                      _sentence_tokens(surface, sentence))]
        span = _find_span([t.folded for t in tokens],
                          quote_folded)
        if span is None:
            continue
        verdicts: list[tuple[str, str | None, list[str],
                             tuple[NarrowingStep, ...]]] = []
        for items, level_extents, level_inert in \
                _itemisations(surface, tokens):
            for template in surface.templates:
                for inst in _instantiate(surface, template,
                                         items, level_inert):
                    status, effects = _judge_instance(
                        surface, candidate, inst, None)
                    verdicts.append((status, template.id,
                                     effects, inst.steps))
            _extents_here = list(
                _all_extents(items, level_extents))
            governed_quote_extents: set[int] = set()
            if any(e.boundary.kind == "quotative"
                   and e.boundary.effect is None
                   and e.boundary.match == "token"
                   for e in _extents_here):
                # A quotative extent refuses identification
                # only where it stands in a governor's
                # complement arrangement in this level (the
                # claim geometry of _complement_report /
                # _complement_denial, read over the level's
                # spans and extents together). Ungoverned
                # quotative material is wording, not speech:
                # the marks alone present nothing, and its
                # material stays identifiable.
                from types import SimpleNamespace
                _direct_root = [(t.index, t) for t in items
                                if not isinstance(t, BlockItem)]
                _spans: list = [it.span for it in items
                                if isinstance(it, BlockItem)]
                _shims = []
                for e in _extents_here:
                    _idxs = [e.marker.index] + [
                        t.index for t in e.tokens]
                    _shim = SimpleNamespace(
                        boundary=e.boundary,
                        start=min(_idxs), end=max(_idxs))
                    _shims.append((e, _shim))
                    _spans.append(_shim)
                for e, _shim in _shims:
                    if e.boundary.kind != "quotative" \
                            or e.boundary.effect is not None \
                            or e.boundary.match != "token":
                        continue
                    if _complement_denial(
                            surface, _spans, _direct_root,
                            _shim) is not None or \
                            _complement_report(
                                surface, _spans, _direct_root,
                                _shim) is not None:
                        governed_quote_extents.add(id(e))
            for extent in _extents_here:
                extent_indices = [extent.marker.index] + [
                    t.index for t in extent.tokens]
                if max(extent_indices) < span[0] \
                        or min(extent_indices) > span[1]:
                    continue
                if extent.boundary.kind == "quotative" \
                        and extent.boundary.effect is None \
                        and extent.boundary.match == "token" \
                        and id(extent) not in \
                        governed_quote_extents:
                    continue
                if _candidate_material(
                        surface, candidate, extent.tokens):
                    verdicts.append((
                        REFUSED, None,
                        [f"identification_failure:"
                         f"{extent.boundary.id}"], ()))
            for block, level_blocks, direct, block_inert in \
                    _blocks_with_context(items, tokens,
                                         level_inert):
                extent = [block.start, block.end] + [
                    t.index for t in block.tokens]
                if max(extent) < span[0] \
                        or min(extent) > span[1]:
                    continue
                denial = _complement_denial(
                    surface, level_blocks, direct, block)
                report = _complement_report(
                    surface, level_blocks, direct, block) \
                    if denial is None else None
                directive = _complement_directive(
                    surface, level_blocks, direct, block) \
                    if denial is None and report is None \
                    else None
                if not block.instances:
                    if _candidate_material(
                            surface, candidate, block.tokens) \
                            and not (
                                block.boundary.kind
                                == "quotative"
                                and block.boundary.effect
                                is None
                                and block.boundary.match
                                == "token"
                                and denial is None
                                and report is None):
                        verdicts.append((
                            REFUSED, None,
                            [f"identification_failure:"
                             f"{block.boundary.id}"], ()))
                    continue
                bound_head: TokenItem | None = None
                if block.boundary.kind == "adnominal":
                    # The head the span modifies: the
                    # nearest direct token on the side the
                    # span's direction names — after the
                    # span when the span precedes its
                    # marker, before it when it follows —
                    # skipping the level's own boundary
                    # markers and boundary signals (the
                    # comma the tokeniser emits as a token),
                    # which are not heads (§3.4 as amended).
                    markers = {b.marker.index
                               for b in level_blocks}
                    if block.boundary.span == "follows":
                        before = [t for i, t in direct
                                  if i < block.start
                                  and i not in markers
                                  and t.text not in surface.comma_signals]
                        bound_head = before[-1] if before \
                            else None
                    else:
                        after = [t for i, t in direct
                                 if i > block.end
                                 and i not in markers
                                 and t.text not in surface.comma_signals]
                        bound_head = after[0] if after \
                            else None
                    if bound_head is not None \
                            and bound_head.index in block_inert:
                        # A returned token is not the level's
                        # own material (§3.3, amended): it
                        # names no head for the span standing
                        # in this level.
                        bound_head = None
                # The copula claim (§3.3): an adnominal span
                # standing as the nominalised argument of a
                # firing copula negator is judged under the
                # copula's polarity. Claim precedence on a
                # single block: denial, then report, then
                # copula — the claims are disjoint by span
                # kind in all measured material, and the
                # order is the stated tie-break.
                copula = _copula_argument(
                    surface, level_blocks, direct, block,
                    bound_head) \
                    if denial is None and report is None \
                    and directive is None \
                    else None
                # The head's own chain (§3.4), read over
                # this level's token sequence for the
                # span's instances to judge under.
                head_chain: frozenset[int] = frozenset()
                if block.boundary.kind == "adnominal" \
                        and bound_head is not None:
                    level_tokens = sorted(
                        {t.index: t for t in
                         [t for _i, t in direct]
                         + [t for b in level_blocks
                            for t in b.tokens]}.values(),
                        key=lambda t: t.index)
                    head_chain = _head_chain(
                        level_tokens, bound_head)
                for inst in block.instances:
                    _headship_sink: list = []
                    _seam_sink: list = []
                    status, effects = _judge_instance(
                        surface, candidate, inst,
                        block.boundary.id, bound_head,
                        head_chain, headship_sink=_headship_sink,
                        seam_sink=_seam_sink)
                    if denial is not None \
                            and status == ATTESTED:
                        status = REFUSED
                        effects = [*effects,
                                   f"denied:{denial.id}"]
                    elif denial is not None \
                            and status == REFUSED and any(
                                e.startswith("negated:")
                                for e in effects):
                        effects = [*effects,
                                   f"hold:denial_of_negative:"
                                   f"{denial.id}"]
                    elif report is not None \
                            and status == ATTESTED:
                        status = REFUSED
                        effects = [*effects,
                                   f"environment:report:"
                                   f"{report.id}"]
                    elif directive is not None \
                            and status == ATTESTED:
                        status = REFUSED
                        effects = [*effects,
                                   f"environment:directive:"
                                   f"{directive.id}"]
                    elif directive is not None \
                            and status == REFUSED and any(
                                e.startswith("negated:")
                                for e in effects):
                        effects = [*effects,
                                   f"hold:directive_of_negative:"
                                   f"{directive.id}"]
                    elif copula is not None \
                            and status == ATTESTED:
                        status = REFUSED
                        effects = [*effects,
                                   f"negated:copula:"
                                   f"{copula.id}"]
                    elif copula is not None \
                            and status == REFUSED and any(
                                e.startswith("negated:")
                                for e in effects):
                        effects = [*effects,
                                   f"hold:copula_of_negative:"
                                   f"{copula.id}"]
                    elif status == ATTESTED \
                            and block.boundary.effect \
                            == "excluded":
                        status = REFUSED
                        effects = [*effects,
                                   f"environment:"
                                   f"{block.boundary.kind}"]
                    if status == ATTESTED and _headship_sink:
                        # the deferred headship downgrade
                        # composes after the block
                        # conversions: a refusal the
                        # conversions produced stands, and
                        # the downgrade removes only an
                        # attestation that survives them
                        status = UNATTESTED
                        effects = [*effects, *_headship_sink]
                    if status == ATTESTED and _seam_sink:
                        # the deferred clause-seam
                        # downgrade, composed after
                        # headship's on the same terms
                        status = UNATTESTED
                        effects = [*effects, *_seam_sink]
                    verdicts.append((status, inst.template.id,
                                     effects, inst.steps))
        for status, tid, effects, steps in verdicts:
            if status == ATTESTED and not any(
                    v[0] == REFUSED for v in verdicts):
                return TemplateVerdict(
                    ATTESTED, tid, tuple(effects), steps)
        for status, tid, effects, steps in verdicts:
            if status == REFUSED:
                return TemplateVerdict(
                    REFUSED, tid, tuple(effects), steps)
        if verdicts:
            status, tid, effects, steps = verdicts[0]
            # Attribution: the surfaced verdict is the
            # first judging instance's, but a movement
            # that produced it may be another instance's —
            # an attestation the headship check downgraded
            # in an instance whose own verdict is not the
            # one surfaced. The gating instance's not_head
            # effects are recorded alongside the surfaced
            # verdict's, so the movement a re-audit reads
            # here carries the ground that caused it.
            effects = list(effects)
            for _s, _t, other, _steps in verdicts[1:]:
                for e in other:
                    if e.endswith(":not_head") \
                            and e not in effects:
                        effects.append(e)
            return TemplateVerdict(
                status, tid, tuple(effects), steps)
        return TemplateVerdict(UNATTESTED, None,
                               ("no_instance",), ())
    return TemplateVerdict(UNATTESTED, None,
                           ("quote:not_in_excerpt",), ())
