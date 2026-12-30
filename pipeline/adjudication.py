"""Pass D adjudication and the ship-gate audit (0.2.1).

The two-pass build separates proposal from judgment about the
proposal. Pass C (pipeline/proposer.py, driven by
stage_candidates) proposes candidates; this module is Pass D:
an adjudicator that did NOT write the candidates decides each
one under the eight proposal-discipline clauses, in the order
keep -> retype -> veto, against the full excerpt the candidate
was drawn from (R2), with quote completeness (R5) as a shipping
condition and mandatory retype logging on every veto (R4).

Two consumers:

- stage_adjudicate (between CANDIDATES and GATES) calls
  adjudicate_candidates() over the whole candidate set and
  persists every decision — vetoes included — as the batch's
  adjudication.jsonl.
- stage_ship_gate (between ROUTE and WRITE) calls
  audit_store_row() on every store-bound triple: an
  INDEPENDENT audit (a differently-worded prompt, no Pass D
  context) of quote completeness only. A failure gets one
  retype and one re-audit; a second failure excludes the row.

The judge is reached only through a chat transport callable,
``chat_fn(prompt, model) -> (text, cost_usd | None)`` — the same
abstraction shape the gates use for decide_fn — so tests drive
both stages with fake transports and no live model is needed
to exercise any of the deterministic machinery here.

The deterministic layer enforces the R4/R5 invariants on judge
output before anything ships: a kept or retyped decision must
carry a quote that is a verbatim substring of the excerpt,
names both endpoints (the document-subject exception for
clause-slot candidates, whose subject is the document itself),
and attests the relation. Since O-44 stage 3 the layer is the
format-2 judgement (pipeline/template_core.py): the candidate
is built by candidate_for_relation and judged by
template_verdict under the pair's format-2 surface, with the
verbatim check kept as a core pre-check and the judge's own
R5 remedies (the prompt contract) as the only quote repair —
the deterministic layer no longer extends quotes itself, and
an unrepairable decision becomes a veto with the full R4
record. The judge decides semantics; the gate is deterministic
about the invariant. The legacy format-1 checks below
(quote_failure_class and its mechanism) remain in the module
until the format-1 retirement (O-44 stage 4); no production
path calls them.
"""
from __future__ import annotations

import bisect
import itertools
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

from . import format2_surface as _f2
from . import template_core as _tc
from .format2_surface import Format2Surface
from .language_surface import ENGLISH, Surface
from .language_surface import comparison_norm as _comparison_norm
from .language_surface import form_matches as _form_matches
from .language_surface import tokenize as _surface_tokens
from .language_surface import unprovable_chars as _unprovable
from .proposer import quote_window

# The adjudication excerpt: the candidate's quote with a wide
# window of the document around it. R2 makes the excerpt the
# truth boundary; the proposer's own judge context is ±500
# chars (proposer.WINDOW) — adjudication reads wider, ±2000,
# because retype decisions legitimately draw on the statement
# around the quote (the Phase-1B compliance lesson: never veto
# from a truncated tail alone).
EXCERPT_HALF = 2000

ADJUDICATION_INSTRUCTIONS = """\
You are Pass D. You adjudicate extraction candidates you did NOT write.
For each candidate you are given its id, subject, relation, object,
evidence quote, and the FULL excerpt text the candidate was extracted
from. The excerpt as a whole is the truth boundary (R2): judge against
all of it, never from the quote alone.

Decision order — keep, then RETYPE, then veto (R1):
1. keep — the claim as typed is true against the full excerpt AND its
   quote passes R5 below (if the claim is true but the quote alone
   does not state it fully, apply remedy extend_quote and still keep).
2. retype — the candidate is loosely or wrongly typed, BUT a truthful
   typing exists using what the excerpt states. Retype to the truthful
   form: use the verb phrase the text itself uses, re-attach a dropped
   qualifier into the claim, resolve an endpoint to the entity the text
   points to, correct a demonym inference to the stated form. A
   loosely-typed-but-true candidate MUST be retyped, never vetoed.
   R5 narrowing (retype_to_quote) is also a retype.
3. veto — LAST RESORT, only when NO truthful typing of the candidate
   exists: the stated fact itself is fabricated, an endpoint is
   manufactured from content the excerpt does not state, a truncated
   word was completed by invention. If you can write any truthful
   version of the candidate from the excerpt, it is a retype.

R5 — quote completeness. A candidate may be kept or retyped only if
its evidence quote, read alone, states the FULL typed claim —
subject, relation, and object complete, including the object's bounds
and qualifiers. The two failure patterns: a truncated quote (it cuts
off before the typed claim's object completes) and object overreach
(the object or subject carries bounds, qualifiers, values, or
endpoints the quote does not state — truth elsewhere in the excerpt
does not count). When a candidate fails R5, apply remedies in order:
1. extend_quote — extend the quote to the complete statement span in
   the excerpt, so the quote alone states the claim. The extended
   quote must be verbatim excerpt text (an exact contiguous
   substring). Record the extended text as final_quote.
2. retype_to_quote — narrow the claim down to exactly what the
   (original or extended) quote states, no more. Decision = retype.
3. veto — only when neither extension nor narrowing yields a
   truthful, quote-complete claim.
Record the R5 remedy for EVERY decision as r5_remedy: "none" (the
original quote already states the full claim), "extend_quote",
"retype_to_quote", or "veto" (decision is veto). If a candidate is
retyped for clause reasons AND its quote needed extension, decision =
retype and r5_remedy = "extend_quote". final_quote is REQUIRED for
every keep/retype: the original quote when r5_remedy is "none" or
"retype_to_quote" (unless you also extended), the extended verbatim
text when r5_remedy is "extend_quote". For veto, final_quote = the
original quote.

R4 — mandatory log fields. Every veto MUST include:
- retype_attempt: the best truthful typing you could construct from
  the excerpt, as {"subject", "relation", "object"} — OR, if no
  typing can be constructed at all, {"unconstructible": "<the
  endpoint or relation that cannot be formed, and from what>"}.
- retype_failure: {"clause": <1-8>, "missing": "<what the text lacks
  that makes even the attempted typing untruthful>"}.
A veto without both fields is procedurally invalid and will be
converted to the recorded retype — so if your recorded attempt is in
fact truthful, decide retype instead. For an R5-driven veto, the
failure records why neither quote extension nor narrowing could
produce a quote-complete truthful claim; use clause 1 unless another
clause is the real driver.
A keep with a garbled relation is invalid: if the relation string is
a fragment that states no connection — "is the", "is a", "is an", or
a bare "is" where the text states a fuller verb phrase ("is titled",
"is defined as", "is known as", "is headquartered in") — you may NOT
keep it; retype to the relational phrase the text states, or veto.

The 8 clauses (adjudication standards):
1. No relation upgrade. A relation is supported only when the excerpt
   states that relation between these endpoints. A neighbouring verb,
   role, or association is not the relation it resembles. BUT (R2):
   loose relation phrasing over a connection the excerpt genuinely
   states = retype to the stated verb phrase, not veto.
2. No transfer across entities. A fact stated about one entity never
   transfers to a related one. Origin/base phrases state origin or
   base only.
3. No inference from a demonym. Never derive an entity or value from
   a nationality adjective. But where the text itself expresses a
   value in demonym form, the stated value IS the adjective — report
   it in that form.
4. Containment needs its own statement. Emit located in / contains /
   part of / country / continent only when the excerpt states that
   containment itself. Co-occurrence, proximity, topic never states
   it. Direction as stated.
5. Keep the full name form. Endpoints keep distinguishing parts
   (Jr./Sr., regnal numerals, fuller name forms). Never a bare
   surname or cut fragment when the text carries the fuller form.
6. Same name is not same entity. Attach the fact only to the referent
   the statement is about; if the text does not resolve which, the
   candidate cannot stand as typed (retype to the resolved referent
   if the excerpt resolves it elsewhere; veto only if no truthful
   typing exists).
7. Keep the qualifier — a bounded fact is a different fact. If the
   text states a fact only within a scope (formerly, originally, ex-,
   visiting, a period, one edition, one market/territory), the claim
   must carry that bound; if the typed form drops it, retype to
   attach the bound. The qualifier sitting in the quote does not
   count — the bound belongs in the claim.
8. Fill each slot from its own statement. Never fill a slot by
   copying another slot's filler. Where the text reaches a slot's
   filler through a reference (pronoun, appositive, by-phrase,
   relative clause, attribution), resolve the reference and fill the
   slot with the entity the text points to. Where the sentence states
   no second participant, do not manufacture one. Reflexive criterion
   (R3): where the text's statement is itself reflexive — a term
   defined by its own name, a title naming the document, a naming
   statement — the repetition IS the content of the statement, not an
   echo error. Such candidates are keep (or retype to normalise an
   endpoint), never veto for echo alone.

Output: a JSON array with one object per candidate, deciding EVERY
candidate — no skips:
{"candidate_id": "<id>", "decision": "keep"|"retype"|"veto",
 "final_subject": "...", "final_relation": "...",
 "final_object": "...", "final_quote": "...",
 "r5_remedy": "none"|"extend_quote"|"retype_to_quote"|"veto",
 "clause": <1-8 or null>, "reason": "<one line>",
 "retype_attempt": <object or null>,
 "retype_failure": <object or null>}
For keep, the finals are the candidate as typed. For retype, the
finals are your truthful retyping. For veto, the finals are the
candidate as typed, r5_remedy = "veto", and retype_attempt +
retype_failure are MANDATORY. "clause" is the primary clause that
drove a retype/veto, else null. Respond with the JSON array only."""

AUDIT_INSTRUCTIONS = """\
You are an independent verifier. You did not extract this triple and
you have no stake in it shipping. You are given one triple, its
evidence quote, and the excerpt the quote was drawn from.

The triple may ship only if its evidence quote, read alone, states
the FULL typed claim — subject, relation, and object complete,
including the object's bounds and qualifiers. Check exactly three
things:
1. The quote is a verbatim substring of the excerpt (not cut
   mid-phrase, not paraphrased). A quote that ends before the
   claim's object completes is a truncated quote.
2. The quote names the subject and the object, completely — no
   bounds, qualifiers, values, or endpoints in the typed claim
   that the quote does not state (they may be true elsewhere in
   the excerpt; that does not count).
3. The quote states the relation between the endpoints as typed —
   not a neighbouring association, not the reverse direction.

Respond with one JSON object only:
{"verdict": "pass"|"fail",
 "failure_class": null | "truncated_quote" | "subject_not_named" |
   "object_overreach" | "relation_unattested" | "other",
 "reason": "<one line>",
 "corrected": null | {"subject": "...", "relation": "...",
   "object": "...", "quote": "<verbatim excerpt text that states
   the corrected claim completely>"}}
Propose a corrected triple only when a truthful, quote-complete
typing of the same fact exists in the excerpt; otherwise null."""


# ------------------------------------------------------------------
# Evidence machinery (deterministic)
# ------------------------------------------------------------------

def excerpt_for(text: str, quote: str) -> str:
    """The adjudication excerpt for a candidate: its quote with
    a wide window of the document around it (R2's truth
    boundary for the decision)."""
    if not quote:
        return text[: 2 * EXCERPT_HALF]
    return quote_window(text, quote, half=EXCERPT_HALF)


def _span_of(text: str, quote: str) -> tuple[int, int] | None:
    """The (start, end) char span of quote in text, or None.

    Raw find first; then a whitespace-normalized find (the
    quote may differ from the text only in whitespace runs —
    the same tolerance quote_window applies)."""
    if not quote:
        return None
    pos = text.find(quote)
    if pos >= 0:
        return pos, pos + len(quote)
    norm_chars: list[str] = []
    idx: list[int] = []
    prev_ws = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_ws:
                norm_chars.append(" ")
                idx.append(i)
            prev_ws = True
        else:
            norm_chars.append(ch)
            idx.append(i)
            prev_ws = False
    norm_text = "".join(norm_chars)
    norm_quote = re.sub(r"\s+", " ", quote)
    pos = norm_text.find(norm_quote)
    if pos < 0:
        return None
    end = pos + len(norm_quote)
    return idx[pos], idx[end - 1] + 1


def quote_is_verbatim(excerpt: str, quote: str) -> bool:
    """True when the quote is an exact substring of the excerpt
    (up to whitespace-run differences)."""
    return _span_of(excerpt, quote) is not None


def _sentence_expand(text: str, start: int, end: int,
                     boundaries: str) -> tuple[int, int]:
    """Expand a char span to the boundaries of the sentence(s)
    it touches: left to just after the previous sentence-ending
    punctuation, right to the next sentence-ending punctuation
    (inclusive). The boundary characters are the surface's."""
    left = start
    while left > 0 and text[left - 1] not in boundaries:
        left -= 1
    while left < start and text[left] in " \t":
        left += 1
    right = end
    while right < len(text) and text[right] not in boundaries:
        right += 1
    if right < len(text):
        right += 1
    return left, right


def relation_garbled(relation: str, *,
                     surface: Surface = ENGLISH) -> bool:
    """R4's garbled-relation test: the surface states no
    connection — a bare auxiliary/article fragment (the
    surface's garbled set), nothing left once the surface's
    stopwords are stripped, or content the surface's token
    strategy cannot read (unprovable, never silently
    dropped). The sets are language-pack data
    (pipeline/language_surface.py); the rule is core's."""
    norm = _comparison_norm(relation, surface)
    if norm in surface.garbled_relations:
        return True
    if _unprovable(norm, surface):
        return True
    content = [t for t in _surface_tokens(norm, surface)
               if t not in surface.stopwords]
    return not content


def relation_attested(relation: str, quote: str, *,
                      surface: Surface = ENGLISH,
                      subject: str = "", object_: str = "") -> bool:
    """True when the relation's content words all appear in the
    quote — the surface the quote actually states. A declared
    slot category (a label, not a verb phrase) is attested by
    construction and checked by the caller's method test, not
    here.

    The endpoint parameters scope the check for surfaces that
    declare scoped polarity (the clause that names the
    endpoints is the clause whose polarity counts); a
    containment surface — English — ignores them. A scoped
    surface runs the §1.3 mechanism instead of containment:
    attestation is a kept clause stating the relation's
    predicate with the requested polarity (see
    _scoped_verdict). Called without endpoints, the scoped
    mechanism has nothing to scope by and judges polarity
    over the quote as a whole."""
    if relation_garbled(relation, surface=surface):
        return False
    if surface.scoped_polarity:
        return _scoped_verdict(
            subject, relation, object_, quote,
            surface) == _ATTESTED
    quote_tokens = set(_surface_tokens(
        _comparison_norm(quote, surface), surface))
    content = [t for t in _surface_tokens(
        _comparison_norm(relation, surface), surface)
        if t not in surface.stopwords]
    return all(t in quote_tokens for t in content)


def _endpoint_named(endpoint: str, quote: str,
                    surface: Surface = ENGLISH) -> bool:
    """The endpoint test compares normalized forms only:
    the normalized endpoint as a substring of the normalized
    quote. The stored quote itself stays verbatim."""
    return bool(endpoint) and _comparison_norm(endpoint, surface) \
        in _comparison_norm(quote, surface)


def quote_failure_class(quote: str, subject: str, relation: str,
                        object_: str, excerpt: str,
                        *, doc_subject: bool = False,
                        surface: Surface = ENGLISH) -> str | None:
    """The deterministic R5 audit of one (triple, quote) pair
    against its excerpt. Returns None when the quote is
    complete, else the failure class:

    - "truncated_quote": the quote is not a verbatim substring
      of the excerpt (cut or paraphrased — it cannot be read
      against the text at all);
    - "subject_not_named": the quote does not name the subject
      (waived when doc_subject — a clause-slot candidate whose
      subject is the document itself, attested by the document
      rather than the quote);
    - "object_overreach": the quote does not state the object
      completely;
    - "relation_unattested": the relation surface is garbled
      or its content words are absent from the quote (waived
      for clause-slot candidates, whose relation is a declared
      category label, not a stated verb phrase).

    Two further checks ride on declared surface data. A
    surface declaring the word-cut check (mechanism 7) reads
    a verbatim quote whose span boundary falls inside a word
    as truncated — the characters match, the word does not.
    And for a scoped-polarity surface, the excerpt-level
    re-check (§1.3 step 8) runs the mechanism over the
    quote's containing sentence: a denial or polarity failure
    there is relation_unattested even when the quote alone
    attests.
    """
    if not quote or not quote_is_verbatim(excerpt, quote):
        return "truncated_quote"
    if surface.word_cut_check:
        span = _span_of(excerpt, quote)
        if span is not None and _word_cut(excerpt, span):
            return "truncated_quote"
    if not doc_subject and not _endpoint_named(
            subject, quote, surface):
        return "subject_not_named"
    if not _endpoint_named(object_, quote, surface):
        return "object_overreach"
    if not doc_subject and not relation_attested(
            relation, quote, surface=surface, subject=subject,
            object_=object_):
        return "relation_unattested"
    if not doc_subject and surface.scoped_polarity:
        span = _span_of(excerpt, quote)
        if span is not None:
            sentence = _containing_sentence(
                excerpt, span, surface.sentence_boundaries)
            if _scoped_verdict(
                    subject, relation, object_, sentence,
                    surface) == _REFUSED:
                return "relation_unattested"
    return None


def _containing_sentence(excerpt: str, span: tuple[int, int],
                         boundaries: str) -> str:
    """The sentence containing a span (§1.3 step 8's unit):
    left to just after the previous boundary, right to the
    next boundary — except that a span already closing on a
    boundary character ends its sentence there. The
    narrowing is the design's: the re-check reaches the
    containing sentence only, never a sibling sentence,
    however the quote is punctuated."""
    start, end = span
    left = start
    while left > 0 and excerpt[left - 1] not in boundaries:
        left -= 1
    while left < start and excerpt[left] in " \t":
        left += 1
    right = end
    if not (end > start and excerpt[end - 1] in boundaries):
        while right < len(excerpt) \
                and excerpt[right] not in boundaries:
            right += 1
        if right < len(excerpt):
            right += 1
    return excerpt[left:right]


def _word_cut(excerpt: str, span: tuple[int, int]) -> bool:
    """Mechanism 7's truncated-quote test: a span boundary
    with a word character on both sides falls inside a word.
    Word characters are read with str.isalnum — letters and
    digits of any script the surface tokenises."""
    start, end = span
    left = 0 < start < len(excerpt) \
        and excerpt[start - 1].isalnum() \
        and excerpt[start].isalnum()
    right = 0 < end < len(excerpt) \
        and excerpt[end - 1].isalnum() \
        and excerpt[end].isalnum()
    return bool(left or right)


def find_extending_span(excerpt: str, quote: str, subject: str,
                        object_: str,
                        *, doc_subject: bool = False,
                        surface: Surface = ENGLISH) -> str | None:
    """The extend_quote remedy, mechanically: widen the quote
    within the excerpt — sentence by sentence — until the span
    states the full claim (both endpoints named), and return
    the verbatim span. None when no span in the excerpt states
    it. The widened span is always an exact substring of the
    excerpt."""
    span = _span_of(excerpt, quote)
    if span is None:
        return None
    boundaries = surface.sentence_boundaries
    start, end = _sentence_expand(excerpt, span[0], span[1],
                                  boundaries)
    for _ in range(8):
        text_span = excerpt[start:end]
        if (doc_subject or _endpoint_named(
                subject, text_span, surface)) \
                and _endpoint_named(object_, text_span, surface):
            return text_span
        grew = False
        # Grow one sentence to the left.
        if start > 0:
            new_start, _ = _sentence_expand(
                excerpt, max(0, start - 2), start, boundaries)
            if new_start < start:
                start = new_start
                grew = True
        # Grow one sentence to the right.
        if end < len(excerpt):
            _, new_end = _sentence_expand(
                excerpt, end, min(len(excerpt), end + 2),
                boundaries)
            if new_end > end:
                end = new_end
                grew = True
        if not grew:
            break
    text_span = excerpt[start:end]
    if (doc_subject or _endpoint_named(subject, text_span,
                                       surface)) \
            and _endpoint_named(object_, text_span, surface):
        return text_span
    return None


# ------------------------------------------------------------------
# The scoped-polarity mechanism (design §1.3)
# ------------------------------------------------------------------
#
# Surfaces that declare scoped polarity judge attestation by
# the eight operations of the design's §1.3, in order: split;
# denial at the declared unit; clause keeping per the
# declared subject profile; predicate inheritance; observed
# polarity from the declared inventories; requested polarity
# computed by the same operations; the attest rule; and — in
# quote_failure_class — the excerpt-level re-check over the
# containing sentence. Every operation is core machinery over
# declared data; a surface that declares none of it (English)
# never enters this path.
#
# The verdict is three-valued: "attested"; "unattested" (no
# kept clause attests — the ordinary failure); and "refused"
# (a denial, a hold, or a polarity failure positively bars
# the candidate). The distinction matters only to step 8: an
# excerpt-level refusal vetoes a quote that attests alone,
# while mere non-attestation at excerpt level does not.
#
# The embedding exclusion of step 3 is implemented over
# the schema amendments' declared classes: a conditional
# marker taints its whole sentence (the first amendment's
# scope ruling — a conditional asserts neither antecedent
# nor consequent categorically); a modal surface excludes
# its clause; a report complement — the quoted span of a
# sentence carrying a declared report surface, or the
# complement clause a report predicate introduces,
# quote-delimited or not — does not count as evidence,
# its occurrences excluded; and a span between a declared
# inverted punctuation pair (the second amendment's
# interrogative pairs) is excluded the same way. Step 3's
# keeping also reads the pro-drop profile's different-
# subject exclusion: under a profile that neither
# inherits nor requires the subject, a clause naming
# another subject before its predicate is not kept.
#
# Step 5's declared operations are implemented in full:
# the concord collapse (a group's members count once, by
# the candidate occurrence's position class, with the
# plain negator excluded or governing as the class
# dictates, and an ungoverned postverbal member
# unresolved); n-word licensing (a member inside a
# declared licenser frame — the second amendment's field —
# carries its any-reading); determiner-paradigm binding
# (a paradigm form negates the noun phrase it heads, or
# the subject argument when it stands for it);
# paired-frame coordination (a negating pair negates
# each conjunct); constituent negation (a plain negator
# with a declared rescue negates its constituent, not
# the predicate); and the lookalike readings (a
# multi-token negator frame cancels the negators it
# covers — the expletive frames and the affirmative
# pairs — while a hold-reading entry refuses its clause,
# the ambiguous frames being unresolvable from surfaces).
#
# What remains unimplemented is named here in full: no
# operation of §1.3 remains. What remains are the limits
# the design itself states — denial-as-event is a §6
# measurement, not an operation; a separated German
# compound whose parts no declared operation reads is a
# fail-closed blind spot the design names; and the
# negator inventory's direction class is a typing the
# design declares no operation reads. Corpus cases that
# turn on an inexpressible shape are recorded as known
# holds in the affected pack's conformance record, per
# the design's §6 rule that an inexpressible case is
# reported, never coded around.

_ATTESTED = "attested"
_UNATTESTED = "unattested"
_REFUSED = "refused"


class _Occurrence(NamedTuple):
    """One predicate realization in a token list."""
    stem: str
    entry: int        # index into surface.predicate_forms
    polarity: str     # "positive" | "negative" | "unable"
    stem_idx: int     # token index of the stem-bearing token
    start: int        # first token index of the realization
    end: int          # last token index of the realization
    kind: str         # "form" | "token" | "frame" | "copula"


def _denial_patterns(surface: Surface) -> tuple[list[str], list[str]]:
    """The denial check's two pattern sets (§1.3 step 2): the
    text patterns — surface frames plus template frames
    expanded over their declared alternation lists, the
    expansion core performs — and the verb-frame surfaces,
    which match on their own surface only, at sentence unit,
    when the proposition stands in their complement."""
    patterns: list[str] = []
    verbs: list[str] = []
    for frame in surface.denial_frames:
        if frame.kind == "surface":
            if frame.surface:
                patterns.append(frame.surface)
        elif frame.kind == "verb":
            if frame.surface:
                verbs.append(frame.surface)
        elif frame.kind == "template" and frame.template:
            alts = dict(frame.alternatives)
            order = re.findall(r"\{(\w+)\}", frame.template)
            for combo in itertools.product(
                    *(alts[name] for name in order)):
                text = frame.template
                for name, value in zip(order, combo, strict=True):
                    text = text.replace("{" + name + "}", value, 1)
                patterns.append(text)
    return patterns, verbs


def _denial_frame_fires(tokens: list[str],
                        patterns: list[str],
                        surface: Surface) -> bool:
    """Whether any declared denial frame fires over one
    token list — a sentence, or a kept clause at clause
    unit (§1.3 step 2). A frame whose head is governed by
    a plain negator standing outside the frame does not
    fire: *no dudo que p* asserts, because the negator
    negates the frame's own head — the frame counterpart
    of step 2's guard keeping a negated report verb from
    firing as a denial. A frame that itself begins with
    the negator (*no creo que*) is untouched: its match
    starts at the negator, and the token before the match
    is not the frame's governor. The plain negators are
    the declared token negators outside any concord
    group — a concord member before a frame head is the
    group's own syntax, not a governor."""
    if not patterns or not tokens:
        return False
    plain = {n.surface for n in surface.negators
             if n.form == "token" and n.surface
             and not n.concord_group}
    text = " ".join(tokens)
    starts: list[int] = []
    pos = 0
    for tok in tokens:
        starts.append(pos)
        pos += len(tok) + 1
    for pattern in patterns:
        at = text.find(pattern)
        while at >= 0:
            head = bisect.bisect_right(starts, at) - 1
            if head == 0 or tokens[head - 1] not in plain:
                return True
            at = text.find(pattern, at + 1)
    return False


def _sentences(text: str, surface: Surface) -> list[str]:
    """Split raw text into sentences on the surface's boundary
    characters (§1.3 step 1, first half). The split runs on
    the raw text, before normalisation, so boundary
    characters the comparison pipeline would fold (newlines)
    still split."""
    if not text:
        return []
    boundary = re.compile(
        "[" + re.escape(surface.sentence_boundaries) + "]")
    return [part for part in
            (p.strip() for p in boundary.split(text)) if part]


def _sentence_tokens(sentence: str, surface: Surface) \
        -> tuple[list[str], list[tuple[int, int]]]:
    """One sentence's tokens and its clause ranges (§1.3
    step 1, second half): split on commas, on free clause
    connectors (the connector token belongs to no clause),
    and after any token ending in a declared suffix
    connector. Token indices are sentence-wide, so
    occurrences computed over the token list attribute to
    clauses by index; ranges are (start, end), end
    exclusive."""
    norm = _comparison_norm(sentence, surface)
    tokens: list[str] = []
    comma_breaks: set[int] = set()
    for fragment in norm.split(","):
        tokens.extend(_surface_tokens(fragment, surface))
        if tokens:
            comma_breaks.add(len(tokens) - 1)
    ranges: list[tuple[int, int]] = []
    free = set(surface.clause_connectors)
    start = 0
    i = 0
    while i < len(tokens):
        if tokens[i] in free:
            if start < i:
                ranges.append((start, i))
            i += 1
            start = i
            continue
        boundary = i in comma_breaks or any(
            tokens[i].endswith(sc)
            for sc in surface.suffix_connectors)
        i += 1
        if boundary and i < len(tokens):
            ranges.append((start, i))
            start = i
    if start < len(tokens):
        ranges.append((start, len(tokens)))
    return tokens, ranges


def _stem_candidates(token: str, surface: Surface) \
        -> set[tuple[str, int]]:
    """The (stem, entry index) pairs under which ``token``
    is a form of the stem: strip each declared ending the
    token carries and keep the stem when the core stem
    machinery recognises the token as that stem's form
    (derivation for stem_rewrite entries, strip-back for
    suffix_strip). This is the §1.2 recognition the gate
    consumes for the first time."""
    out: set[tuple[str, int]] = set()
    for idx, entry in enumerate(surface.predicate_forms):
        if entry.form == "copula":
            continue
        for ending in entry.affirmative_endings:
            if ending and len(token) > len(ending) \
                    and token.endswith(ending):
                stem = token[:len(token) - len(ending)]
                if _form_matches(stem, token, entry, surface):
                    out.add((stem, idx))
    return out


def _frame_polarity(negator: str, surface: Surface) -> str:
    """The polarity kind a frame negator carries: the kind
    declared for a token negator of the same surface when
    one is declared (the inability negator carries its kind
    in both shapes); every other frame negator is the
    frame's plain negative. The schema types token negators
    only, so this is as far as the declared data
    discriminates — the gate consumes the value by equality
    (requested against observed, both computed here), never
    as an absolute."""
    for neg in surface.negators:
        if neg.form == "token" and neg.surface == negator:
            return neg.polarity or "negative"
    return "negative"


def _is_suffix_head(head: str, surface: Surface) -> bool:
    """Whether a frame template's head part is a bound ending
    (it rides inside the stem's eojeol) rather than a
    standalone token (the stem stands in the preceding
    token). Read off the declared data: a head that appears
    among the entries' affirmative endings, or as an
    entry's own negated-frame head, is bound; a head that
    appears nowhere in the paradigm data (the bound noun of
    the inability frame) stands alone."""
    for entry in surface.predicate_forms:
        if head in entry.affirmative_endings:
            return True
        if entry.negated_frame:
            frame_head = entry.negated_frame.split("{neg}")[0]
            if frame_head.strip() == head:
                return True
    return False


def _stem_pairs_for(token: str, surface: Surface,
                    stems: frozenset | None) \
        -> set[tuple[str, int]]:
    """The (stem, entry index) pairs ``token`` is a form of.
    With ``stems`` given (the relation's pairs), recognition
    runs forward from those stems through the stem
    machinery — the only direction that reaches forms whose
    stem an alternation class rewrote (도와요 is a form of
    돕, and no stripping of 도와요 recovers 돕). Without
    them, the pairs are enumerated by stripping the token
    (the relation's own citation form strips cleanly, which
    is where enumeration is used)."""
    if stems is None:
        return _stem_candidates(token, surface)
    return {(s, e) for (s, e) in stems
            if token != s and _form_matches(
                s, token, surface.predicate_forms[e], surface)}


def _frame_occurrences(tokens: list[str], surface: Surface,
                       stems: frozenset | None = None) \
        -> list[_Occurrence]:
    """Frame-negator realizations over a token list: the
    stem-bearing token carries the frame's head (or, for a
    standalone head, stands immediately before it), the
    declared head parts follow in order, and a token opening
    with one of the frame's declared negators closes the
    realization. The occurrence belongs to the stems the
    stem-bearing token is a form of — frame binding (§1.3
    step 5): a frame negator counts only where the stem is
    attested in that frame."""
    out: list[_Occurrence] = []
    for neg in surface.negators:
        if neg.form != "frame" or not neg.template:
            continue
        head_parts = neg.template.split("{neg}")[0].strip().split()
        if not head_parts:
            continue
        suffix_head = _is_suffix_head(head_parts[0], surface)
        for i, tok in enumerate(tokens):
            if len(head_parts) > 1:
                if not tok.endswith(head_parts[0]):
                    continue
                if tokens[i + 1:i + len(head_parts)] \
                        != head_parts[1:]:
                    continue
                stem_idx = i
                neg_idx = i + len(head_parts)
            elif suffix_head:
                if len(tok) <= len(head_parts[0]) \
                        or not tok.endswith(head_parts[0]):
                    continue
                stem_idx = i
                neg_idx = i + 1
            else:
                if tok != head_parts[0] or i == 0:
                    continue
                stem_idx = i - 1
                neg_idx = i + 1
            if neg_idx >= len(tokens):
                continue
            matched = next(
                (n for n in neg.negators
                 if tokens[neg_idx].startswith(n)), None)
            if matched is None:
                continue
            for stem, eidx in _stem_pairs_for(
                    tokens[stem_idx], surface, stems):
                out.append(_Occurrence(
                    stem, eidx, _frame_polarity(matched, surface),
                    stem_idx, min(i, stem_idx), neg_idx, "frame"))
    return out


def _constituent_consumed(tokens: list[str],
                          surface: Surface, idx: int) -> bool:
    """Whether the plain negator at ``idx`` is consumed by
    the constituent reading: a declared lookalike entry
    names it as a single-token negator (the constituent
    shape _endpoint_effects scopes to its constituent) and
    the entry's rescue stands later in the sentence. A
    negator so consumed negates its constituent, not the
    clause's predicate, so it forms no widened occurrence
    either."""
    plain = {n.surface for n in surface.negators
             if n.form == "token" and n.surface
             and not n.concord_group}
    if tokens[idx] not in plain:
        return False
    for entry in surface.lookalikes:
        neg_seq = tuple(entry.negator.split())
        if entry.reading == "hold" or len(neg_seq) != 1 \
                or neg_seq[0] != tokens[idx]:
            continue
        res_seq = tuple(entry.rescue.split())
        if res_seq and _rescue_after(
                tokens, surface, res_seq, idx) is not None:
            return True
    return False


def _token_negator_occurrences(tokens: list[str],
                               surface: Surface,
                               stems: frozenset | None = None,
                               ranges: tuple = (),
                               subj_n: str = "") \
        -> list[_Occurrence]:
    """Standalone token negators attached to a predicate
    token. Adjacency — the negator immediately before a
    token that is a form of the stem — is the canonical
    attachment, but it is a special case, not the rule:
    §1.3 states no adjacency requirement, and clause-final
    *nicht* is its sentence-negation signature. A declared
    token negator that forms no adjacent occurrence, and
    is not cancelled, licensed, or consumed by a
    determiner, paired-frame, frame, or constituent
    reading, therefore contributes its polarity to the
    predicate occurrences of its own clause, standing
    before the clause's finite verb or after it (the
    design's preverbal / postverbal position classes).
    Two boundaries keep the contribution the clause's
    own: a negator whose neighbour is a recognized form
    of another stem is that predicate's negator, bound,
    never loose; and the contribution does not cross the
    candidate's subject — the subject opens its clause's
    argument structure, so a negator on the far side of
    the subject's tokens belongs to another clause's
    predicate. The callers' cancelled and licensed
    filters apply unchanged: a widened occurrence keeps
    the negator's index as its start, exactly as an
    adjacent one does. The declared noun rescue applies
    first — a negator token followed by a token ending
    in a declared locative suffix is the noun the
    particle data names, not a negator (§2.2).

    ``ranges`` are the sentence's clause ranges (step 1):
    a negator widens only onto stem tokens inside its own
    range. Without them the whole token list is one
    clause (the relation's own analysis, §1.3 step 6)."""
    out: list[_Occurrence] = []
    by_surface = {n.surface: n for n in surface.negators
                  if n.form == "token" and n.surface}
    if not by_surface:
        return out
    locative = surface.particles.locative_suffixes \
        if surface.particles else ()
    bounds = ranges or ((0, len(tokens)),)
    loose: list[tuple[int, object]] = []
    for i, tok in enumerate(tokens):
        neg = by_surface.get(tok)
        if neg is None:
            continue
        if locative and i + 1 < len(tokens) and any(
                tokens[i + 1].endswith(s) for s in locative):
            continue
        formed = False
        if i + 1 < len(tokens):
            for stem, eidx in _stem_pairs_for(
                    tokens[i + 1], surface, stems):
                out.append(_Occurrence(
                    stem, eidx, neg.polarity or "negative",
                    i + 1, i, i + 1, "token"))
                formed = True
        if not formed and i + 1 < len(tokens) \
                and _stem_pairs_for(tokens[i + 1], surface,
                                    None):
            # The neighbour is a recognized form of some
            # other stem: the negator is that predicate's,
            # bound — it is not loose, and contributes
            # nothing here.
            formed = True
        if not formed:
            loose.append((i, neg))
    for i, neg in loose:
        if _constituent_consumed(tokens, surface, i):
            continue
        lo, hi = next(
            (r for r in bounds if r[0] <= i < r[1]),
            (0, len(tokens)))
        for j in range(lo, hi):
            if j == i:
                continue
            if subj_n and any(
                    _token_names(tokens[k], subj_n, surface)
                    for k in range(min(i, j) + 1,
                                   max(i, j))):
                # The subject's own tokens stand between
                # the negator and this stem token: the
                # subject opens its clause's argument
                # structure, and a negator on the far side
                # of it belongs to another clause's
                # predicate, not to this one.
                continue
            for stem, eidx in _stem_pairs_for(
                    tokens[j], surface, stems):
                out.append(_Occurrence(
                    stem, eidx, neg.polarity or "negative",
                    j, i, j, "token"))
    return out


def _copula_occurrences(tokens: list[str], surface: Surface) \
        -> list[_Occurrence]:
    """The declared copula frame's realizations (§1.3
    step 6): a token carrying the affirmative (noun +
    affirmative), or the negative standing after its noun
    (the noun carrying a declared nominative particle, then
    the negative). The occurrence's stem is the noun."""
    out: list[_Occurrence] = []
    nominative = surface.particles.nominative \
        if surface.particles else ()
    for eidx, entry in enumerate(surface.predicate_forms):
        if entry.form != "copula" or not entry.affirmative \
                or not entry.negative:
            continue
        for i, tok in enumerate(tokens):
            if tok == entry.negative and i > 0:
                noun = tokens[i - 1]
                for particle in nominative:
                    if len(noun) > len(particle) \
                            and noun.endswith(particle):
                        noun = noun[:len(noun) - len(particle)]
                        break
                out.append(_Occurrence(
                    noun, eidx, "negative", i - 1, i - 1, i,
                    "copula"))
            elif len(tok) > len(entry.affirmative) \
                    and tok.endswith(entry.affirmative):
                out.append(_Occurrence(
                    tok[:len(tok) - len(entry.affirmative)],
                    eidx, "positive", i, i, i, "copula"))
    return out


def _occurrences(tokens: list[str], surface: Surface,
                 stems: frozenset,
                 cancelled: frozenset = frozenset(),
                 licensed: frozenset = frozenset(),
                 ranges: tuple = (),
                 subj_n: str = "") \
        -> list[_Occurrence]:
    """The relation's predicate realizations over a token
    list, for the relation's own (stem, entry) pairs: frame
    realizations, attached token negators, and affirmative
    forms, recognised forward from the relation's stems.
    One occurrence is kept per (stem, stem token): a frame
    realization outranks a token negator on the same stem
    token, which outranks the bare affirmative form — the
    negated form of a stem is not also its affirmative form.
    A bare stem token (the stem itself, carrying no ending)
    is a noun use, not a predicate realization, and yields
    no occurrence. A token negator a declared lookalike
    cancels, or a concord member a declared licenser frame
    licenses (``cancelled`` / ``licensed`` carry their
    sentence token indices), forms no occurrence, so the
    stem token falls back to its affirmative form."""
    best: dict[tuple[str, int], _Occurrence] = {}
    rank = {"form": 0, "token": 1, "frame": 2}
    for occ in _frame_occurrences(tokens, surface, stems) \
            + [o for o in _token_negator_occurrences(
                tokens, surface, stems, ranges, subj_n)
               if o.start not in cancelled
               and o.start not in licensed]:
        key = (occ.stem, occ.entry, occ.stem_idx)
        if key not in best or rank[occ.kind] > rank[best[key].kind]:
            best[key] = occ
    for j, tok in enumerate(tokens):
        for stem, eidx in stems:
            if tok == stem:
                continue
            if _form_matches(stem, tok,
                             surface.predicate_forms[eidx],
                             surface):
                key = (stem, eidx, j)
                if key not in best:
                    best[key] = _Occurrence(
                        stem, eidx, "positive", j, j, j, "form")
    return list(best.values())


def _any_occurrences(tokens: list[str], surface: Surface,
                     cancelled: frozenset = frozenset(),
                     licensed: frozenset = frozenset(),
                     ranges: tuple = (),
                     subj_n: str = "") \
        -> list[_Occurrence]:
    """Every verbal predicate realization over a token list,
    stems enumerated from the tokens themselves. This is
    the clause-level scan the hold triggers and the bare
    shape read (a recognised negator anywhere in the
    clause), and the relation's own analysis, whose
    citation form strips cleanly; attestation itself is
    judged with _occurrences, forward from the relation's
    stems. Cancelled and licensed token negators form no
    occurrence here either."""
    best: dict[tuple[str, int], _Occurrence] = {}
    rank = {"form": 0, "token": 1, "frame": 2}
    for occ in _frame_occurrences(tokens, surface) \
            + [o for o in _token_negator_occurrences(
                tokens, surface, None, ranges, subj_n)
               if o.start not in cancelled
               and o.start not in licensed]:
        key = (occ.stem, occ.entry, occ.stem_idx)
        if key not in best or rank[occ.kind] > rank[best[key].kind]:
            best[key] = occ
    for j, tok in enumerate(tokens):
        for stem, eidx in _stem_candidates(tok, surface):
            if tok == stem:
                continue
            key = (stem, eidx, j)
            if key not in best:
                best[key] = _Occurrence(
                    stem, eidx, "positive", j, j, j, "form")
    return list(best.values())


class _Shape(NamedTuple):
    """A relation's predicate shape (§1.3 step 6): the
    stems its predicate token is a form of, the polarity it
    requests, and the content tokens outside the predicate
    realization that a clause must also contain."""
    kind: str                  # "verbal" | "copula" | "bare"
    stems: frozenset           # verbal: {(stem, entry index)}
    noun: str                  # copula: the nominal stem
    polarity: str | None       # requested; None for "bare"
    extra: tuple               # content tokens outside the span
    obj_neg: bool = False      # the relation carries its own
                               # determiner, negating the object
                               # argument it requests


def _relation_shape(relation: str, surface: Surface) -> _Shape:
    """Requested polarity and predicate identity, computed
    from the relation surface by the same operations that
    read quotes: the relation is its own smallest clause.
    The copula frame, where the surface declares one,
    governs a relation whose final content token is a
    copula realization. A relation with no readable
    predicate realization is "bare": containment over its
    content tokens, with no polarity to compare."""
    tokens = _surface_tokens(
        _comparison_norm(relation, surface), surface)
    content = [(i, t) for i, t in enumerate(tokens)
               if t not in surface.stopwords]
    if not content:
        return _Shape("bare", frozenset(), "", None, ())
    last = content[-1][0]
    for occ in _copula_occurrences(tokens, surface):
        if occ.start <= last <= occ.end:
            extra = tuple(t for i, t in content
                          if not occ.start <= i <= occ.end)
            return _Shape("copula", frozenset(), occ.stem,
                          occ.polarity, extra)
    occs = _any_occurrences(tokens, surface)
    scoped = [o for o in occs if o.kind != "form"] or occs
    if scoped:
        winner = max(scoped,
                     key=lambda o: (o.end, o.end - o.start))
        group = [o for o in scoped
                 if o.start == winner.start and o.end == winner.end]
        polarities = {o.polarity for o in group}
        if len(polarities) == 1:
            # The realization's span, read in either
            # direction: a postverbal negator's occurrence
            # runs from its stem token to the negator, a
            # preverbal one's from the negator to the stem.
            lo = min(winner.start, winner.end)
            hi = max(winner.start, winner.end)
            # Determiner composition: step 6 computes the
            # requested polarity "by the same operations",
            # and determiner binding is one of step 5's —
            # a paradigm form standing after the predicate
            # realization is the relation's own determiner,
            # negating the object argument the candidate
            # requests. It is consumed by the shape, not
            # left as a content token a clause must contain.
            paradigms: set[str] = set()
            for n in surface.negators:
                if n.form == "determiner" \
                        and not n.concord_group:
                    paradigms |= set(n.paradigm)
            det = {i for i, t in content
                   if i > hi and t in paradigms}
            extra = tuple(t for i, t in content
                          if not lo <= i <= hi
                          and i not in det)
            return _Shape(
                "verbal",
                frozenset((o.stem, o.entry) for o in group),
                "", winner.polarity, extra, bool(det))
    return _Shape("bare", frozenset(), "", None,
                  tuple(t for _, t in content))


def _named_in(endpoint_norm: str, clause_tokens: list[str],
              surface: Surface) -> bool:
    """Endpoint naming inside a clause, read off its tokens:
    every token of the normalized endpoint is covered by a
    clause token — equal to it, or carrying it under an
    attached particle (the agglutinative naming the clause
    actually performs)."""
    etoks = _surface_tokens(endpoint_norm, surface)
    if not etoks:
        return False
    return all(any(ct == et or ct.startswith(et)
                   for ct in clause_tokens)
               for et in etoks)


def _topic_break(clause_tokens: list[str], subj_n: str,
                 obj_n: str, surface: Surface) -> bool:
    """A clause naming a different topic breaks subject
    inheritance (§1.3 step 3, ko profile): a token carrying
    a declared topic or nominative particle whose stem is
    neither endpoint. The rule reads clause tokens and the
    declared particles — not a topic regex over raw text,
    the shape whose spurious rate on adnominal-dense text
    the stage-4 measurement recorded."""
    if not surface.particles:
        return False
    marks = set(surface.particles.topic) \
        | set(surface.particles.nominative)
    for tok in clause_tokens:
        if len(tok) >= 2 and tok[-1] in marks:
            stem = tok[:-1]
            if stem != subj_n and stem != obj_n:
                return True
    return False


def _bound_to_other(tokens: list[str],
                    rng: tuple[int, int], occ: _Occurrence,
                    subj_n: str, obj_n: str,
                    surface: Surface) -> bool:
    """Local-argument binding: an occurrence counts for the
    candidate unless the nearest argument-marked token
    before it in its clause (topic, nominative, or
    accusative particle, per the declared particle sets)
    names an argument that is neither endpoint — that
    negation scopes to the other argument's predicate, not
    to this candidate's (the per-object polarity §1.3
    step 4 requires of inherited predicates, applied to
    every kept clause at step 7). An occurrence with no
    marked argument before it, or one bound to an endpoint,
    counts."""
    if not surface.particles or not (subj_n or obj_n):
        return False
    marks = set(surface.particles.topic) \
        | set(surface.particles.nominative) \
        | set(surface.particles.accusative)
    for j in range(occ.stem_idx - 1, rng[0] - 1, -1):
        tok = tokens[j]
        if len(tok) >= 2 and tok[-1] in marks:
            stem = tok[:-1]
            return stem != subj_n and stem != obj_n
    return False


def _donor_names_other_object(tokens: list[str],
                              rng: tuple[int, int],
                              surface: Surface, subj_n: str,
                              obj_n: str) -> bool:
    """Whether a donor clause names an object of its own:
    a content token in the clause naming neither
    endpoint — not a stopword, not a declared negator
    form, and not a form of any stem (predicate material,
    not an argument). The reading is the content-token
    reading _names_different_subject uses for the subject
    position, applied to the clause as a whole: the
    donor's object may stand before its predicate
    (verb-final order) or after it. It settles what a
    widened plain negator in the donor negates for step
    4's per-object polarity: the proposition the donor
    states, whose object is the donor's own."""
    negator_forms: set[str] = set()
    for n in surface.negators:
        if n.surface:
            negator_forms.add(n.surface)
        negator_forms |= set(n.paradigm)
    for i in range(rng[0], rng[1]):
        tok = tokens[i]
        if tok in surface.stopwords or tok in negator_forms:
            continue
        if _token_names(tok, subj_n, surface) \
                or _token_names(tok, obj_n, surface):
            continue
        if _stem_pairs_for(tok, surface, None):
            continue
        return True
    return False


def _marker_matches(token: str, marker) -> bool:
    """One declared embedding marker against one token:
    token mode matches the whole token; suffix mode matches
    a longer token ending in the marker (the marker rides
    inside the token — a predicate eojeol, for the suffix
    languages)."""
    if marker.match == "token":
        return token == marker.surface
    return len(token) > len(marker.surface) \
        and token.endswith(marker.surface)


def _conditional_taints(tokens: list[str],
                        surface: Surface) -> bool:
    """Step 3's conditional exclusion, at the unit the
    schema amendment's scope ruling declares: a conditional
    marker anywhere in the sentence puts the whole sentence
    — antecedent and consequent alike — inside the
    conditional environment. A conditional asserts neither
    part categorically, so the sentence is evidence for no
    step, the denial check included."""
    return any(_marker_matches(tok, m)
               for tok in tokens
               for m in surface.conditional_markers)


#: Quotation mark pairs the report-complement rule reads.
#: Core-owned punctuation, like the sentence boundaries'
#: handling: a quoted span is a textual fact, not a
#: language fact — what makes a span a report complement
#: is the declared report surface beside it.
_QUOTE_PAIRS = {'"': '"', "'": "'", "“": "”",
                "\u2018": "\u2019", "「": "」"}


def _indices_in_spans(sentence: str, tokens: list[str],
                      surface: Surface,
                      spans: list[tuple[int, int]]) \
        -> set[int] | None:
    """The token indices overlapping any of the character
    spans of the normalized sentence, or None when a token
    cannot be placed (the tokens are segments of this same
    normalized text by construction; if one cannot be
    placed, no exclusion is located and none is applied)."""
    norm = _comparison_norm(sentence, surface)
    out: set[int] = set()
    cursor = 0
    for idx, tok in enumerate(tokens):
        pos = norm.find(tok, cursor)
        if pos < 0:
            return None
        end = pos + len(tok)
        cursor = end
        if any(pos < b and a < end for a, b in spans):
            out.add(idx)
    return out


def _report_excluded_tokens(sentence: str,
                            tokens: list[str],
                            ranges: list[tuple[int, int]],
                            surface: Surface) -> frozenset:
    """The token indices of one sentence that stand inside
    a report complement (§1.3 step 3). The proposition
    inside the complement is the report's content,
    attributed to its source, not asserted by the author;
    the same proposition asserted outside the complement
    remains attestable from there. Two shapes:

    - the quoted span of a sentence that also carries a
      declared report surface outside the span — the
      complement delimited by quotation marks;
    - the complement clause a declared report predicate
      introduces, quote-delimited or not: a report surface
      standing as its own token opens a complement that
      runs from the following token to the end of the
      stretch it opens. Following clause ranges join the
      stretch while no free connector token intervenes —
      a clause after a connector is a coordinated matrix
      clause, not part of the complement, so the exclusion
      stays scoped to the predicate's own complement.

    A report surface carried inside a larger token (the
    quotative shapes, whose complements arrive quoted or
    wearing quotative morphology the form machinery
    already refuses) opens no clause complement here. With
    no declared report surface in the sentence, a quotation
    stands as direct evidence and nothing is excluded."""
    if not surface.report_verbs or not tokens:
        return frozenset()
    excluded: set[int] = set()
    norm = _comparison_norm(sentence, surface)
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(norm):
        closer = _QUOTE_PAIRS.get(norm[i])
        if closer is None:
            i += 1
            continue
        j = norm.find(closer, i + 1)
        if j < 0:
            break
        spans.append((i, j + 1))
        i = j + 1
    if spans:
        quoted = _indices_in_spans(sentence, tokens, surface,
                                    spans)
        if quoted and any(
                idx not in quoted
                and any(rv in tok for rv in surface.report_verbs)
                for idx, tok in enumerate(tokens)):
            excluded |= quoted
    report_tokens = set(surface.report_verbs)
    for idx, tok in enumerate(tokens):
        if tok not in report_tokens:
            continue
        start = idx + 1
        home = next((k for k, rng in enumerate(ranges)
                     if rng[0] <= start < rng[1]), None)
        if home is None:
            continue
        end = ranges[home][1]
        for nxt in range(home + 1, len(ranges)):
            if ranges[nxt][0] > end:
                # Tokens standing between the two ranges are
                # the free connectors step 1 set aside: a
                # coordinated clause follows, and the
                # complement stretch ends before it. An empty
                # gap is a comma or suffix boundary inside
                # the subordinate stretch, which continues.
                break
            end = ranges[nxt][1]
        excluded.update(range(start, end))
    return frozenset(excluded)


def _interrogative_excluded_tokens(sentence: str,
                                   tokens: list[str],
                                   surface: Surface) \
        -> frozenset:
    """The token indices of one sentence that stand inside
    an interrogative span (§1.3 step 3): from a declared
    inverted opening mark to its closing mark — or to the
    sentence's end, when the closing mark was itself the
    boundary character that split the sentence off. A
    question asserts nothing, whatever relation surface it
    contains, so the span is not evidence. Surfaces that
    declare no pairs exclude nothing."""
    if not surface.interrogative_pairs or not tokens:
        return frozenset()
    norm = _comparison_norm(sentence, surface)
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(norm):
        hit = next(((o, c) for o, c
                    in surface.interrogative_pairs
                    if norm.startswith(o, i)), None)
        if hit is None:
            i += 1
            continue
        open_, close = hit
        j = norm.find(close, i + len(open_))
        end = j + len(close) if j >= 0 else len(norm)
        spans.append((i, end))
        i = end
    if not spans:
        return frozenset()
    found = _indices_in_spans(sentence, tokens, surface,
                              spans)
    return frozenset(found) if found is not None \
        else frozenset()


def _token_names(token: str, endpoint_norm: str,
                 surface: Surface) -> bool:
    """One token naming an endpoint: equal to one of the
    endpoint's tokens, or carrying it under an attached
    particle — the per-token half of _named_in, for the
    operations that bind a negator to the noun phrase it
    stands in."""
    if not endpoint_norm:
        return False
    return any(token == et or token.startswith(et)
               for et in _surface_tokens(endpoint_norm,
                                         surface))


def _seq_at(tokens: list[str], start: int,
            seq: tuple[str, ...]) -> bool:
    """A declared multi-token surface (a lookalike's
    negator or rescue, a licenser frame) standing at a
    token position."""
    return 0 <= start and tuple(
        tokens[start:start + len(seq)]) == seq


def _seq_positions(tokens: list[str], seq: tuple[str, ...],
                   lo: int = 0) -> list[int]:
    """Every start position of a token sequence in a token
    list, at or after ``lo``."""
    if not seq:
        return []
    return [i for i in range(lo, len(tokens) - len(seq) + 1)
            if _seq_at(tokens, i, seq)]


def _rescue_after(tokens: list[str], surface: Surface,
                  rescue: tuple[str, ...], after: int) \
        -> int | None:
    """The start of a lookalike's rescue sequence after a
    token position, or None: the search runs to the next
    free clause connector or the sentence's end — a
    connector token that itself opens the rescue sequence
    is the rescue, not a boundary. The comma is not a
    boundary here: the canonical rescue shapes (nicht X,
    sondern Y; no solo … sino) stand across one."""
    free = set(surface.clause_connectors)
    j = after + 1
    while j < len(tokens):
        if _seq_at(tokens, j, rescue):
            return j
        if tokens[j] in free:
            return None
        j += 1
    return None


def _lookalike_effects(tokens: list[str],
                       surface: Surface) \
        -> tuple[frozenset, frozenset]:
    """Step 5's lookalike readings over one sentence:
    (cancelled, held) — the sentence token indices of
    token negators a declared lookalike cancels, and of
    negators whose clause a hold-reading lookalike puts on
    hold.

    An entry fires when its negator sequence and its
    rescue sequence stand in the same connector-bounded
    stretch of the sentence (the rescue may precede the
    negator — the frame heads, hasta que no — or follow
    it — the reassertions, sino / sondern; a connector
    that itself opens a rescue sequence is that rescue,
    not a boundary). The negator tokens an entry covers
    are the sequence tokens that are themselves declared
    token negators. Two readings by entry shape:

    - a negator sequence of more than one token cancels
      the negators it covers: the expletive frames (hasta
      que no, comparative que no) and the affirmative
      pairs (no solo …) — the covered negator forms no
      occurrence, so its stem token falls back to its
      affirmative form;
    - an entry whose negator is a single declared token
      negator never cancels: it is the constituent shape,
      and _endpoint_effects scopes it to its constituent
      instead;
    - an entry with reading "hold" cancels nothing: its
      clause holds — the genuinely ambiguous frames
      (negator after a fear verb) are not resolvable from
      surfaces, so they refuse rather than resolve."""
    if not surface.lookalikes:
        return frozenset(), frozenset()
    free = set(surface.clause_connectors)
    rescue_seqs = [tuple(e.rescue.split())
                   for e in surface.lookalikes if e.rescue]
    boundaries = {
        i for i, tok in enumerate(tokens)
        if tok in free and not any(
            _seq_at(tokens, i, rs) for rs in rescue_seqs)}
    token_negators = {n.surface for n in surface.negators
                      if n.form == "token" and n.surface}

    def same_stretch(a: int, b: int) -> bool:
        lo, hi = min(a, b), max(a, b)
        return not any(lo < x < hi for x in boundaries)

    cancelled: set[int] = set()
    held: set[int] = set()
    for entry in surface.lookalikes:
        neg_seq = tuple(entry.negator.split())
        res_seq = tuple(entry.rescue.split())
        if not neg_seq or not res_seq:
            continue
        for s in _seq_positions(tokens, neg_seq):
            covered = {s + k for k, tok in enumerate(neg_seq)
                       if tok in token_negators}
            if not covered:
                continue
            if not any(same_stretch(s, r)
                       for r in _seq_positions(tokens,
                                               res_seq)):
                continue
            if entry.reading == "hold":
                held |= covered
            elif len(neg_seq) == 1 \
                    and neg_seq[0] in token_negators:
                continue
            else:
                cancelled |= covered
    return frozenset(cancelled), frozenset(held)


def _member_polarities(surface: Surface) -> dict[str, str]:
    """The concord groups' member surfaces and the
    polarity each carries: token members by their surface,
    determiner-shaped members by every paradigm form. A
    member's polarity is its entry's declared polarity;
    a determiner entry declares none, and its group's
    negation is the plain negative."""
    out: dict[str, str] = {}
    for n in surface.negators:
        if not n.concord_group:
            continue
        pol = n.polarity or "negative"
        if n.form == "token" and n.surface:
            out[n.surface] = pol
        for form in n.paradigm:
            out[form] = pol
    return out


def _licensed_member_positions(
        clause_tokens: list[str], surface: Surface,
        member_surfaces: set[str]) -> frozenset:
    """Clause-relative positions of concord members
    standing inside a declared licenser frame (§1.3
    step 5's n-word licensing): a licenser sequence
    occurring earlier in the clause opens a frame whose
    complement runs to the clause's end, and a member
    inside it carries its any-reading — it negates
    nothing and orphans nothing."""
    if not surface.licenser_frames or not member_surfaces:
        return frozenset()
    openings: list[tuple[int, int]] = []
    for frame in surface.licenser_frames:
        seq = tuple(frame.split())
        if seq:
            openings.extend(
                (s, len(seq))
                for s in _seq_positions(clause_tokens, seq))
    if not openings:
        return frozenset()
    return frozenset(
        i for i, tok in enumerate(clause_tokens)
        if tok in member_surfaces
        and any(i >= s + length for s, length in openings))


def _concord_reading(tokens: list[str],
                     rng: tuple[int, int],
                     rel_occs: list[_Occurrence],
                     surface: Surface) \
        -> tuple[str | None, bool, frozenset]:
    """Step 5's concord collapse for one clause range.
    Returns (polarity, unresolved, excluded_starts): the
    single negation the clause's concord group collapses
    to (None when no member is in play), whether a
    member's reading is unresolved (the clause refuses),
    and the sentence indices of negator tokens the
    collapse excludes from the double-negation count.

    Position class is a property of the occurrence, read
    against the candidate's own predicate occurrence —
    the finite verb whose polarity is being judged. A
    member before it, with no plain negator before the
    member, negates alone and excludes the plain negator;
    a member after it counts only with the clause's
    governing negator (a plain negator token standing
    before the predicate); a member after it with no
    governing negator negates nothing, and polarity
    resting on it is unresolved. A member inside a
    declared licenser frame is not in play at all."""
    clause_tokens = tokens[rng[0]:rng[1]]
    members_by_surface = _member_polarities(surface)
    if not members_by_surface or not rel_occs:
        return None, False, frozenset()
    licensed = _licensed_member_positions(
        clause_tokens, surface, set(members_by_surface))
    members = [(i, members_by_surface[tok])
               for i, tok in enumerate(clause_tokens)
               if tok in members_by_surface
               and i not in licensed]
    if not members:
        return None, False, frozenset()
    ref = min(o.stem_idx for o in rel_occs) - rng[0]
    plain: dict[str, str] = {}
    for n in surface.negators:
        if n.form == "token" and n.surface \
                and not n.concord_group:
            plain[n.surface] = n.polarity or "negative"
    plain_pos = [i for i, tok in enumerate(clause_tokens)
                 if tok in plain]
    preverbal = [(i, p) for i, p in members
                 if i < ref
                 and not any(pp < i for pp in plain_pos)]
    if preverbal:
        first, pol = preverbal[0]
        excluded = {rng[0] + pp for pp in plain_pos} | {
            rng[0] + i for i, _ in members if i != first}
        return pol, False, frozenset(excluded)
    governors = [pp for pp in plain_pos if pp < ref]
    if governors:
        excluded = {rng[0] + i for i, _ in members}
        return plain[clause_tokens[governors[0]]], False, \
            frozenset(excluded)
    return None, True, frozenset()


def _paradigm_profile(forms: tuple) \
        -> tuple[str, frozenset, frozenset]:
    """A determiner paradigm's agreement profile, read
    off its declared forms: their shared stem (the
    longest common prefix), the endings the forms carry
    over it, and the weak endings — the endings of the
    forms on the paradigm's extension chain, where each
    form's ending extends the previous form's (kein /
    keine / keinen: ∅, e, en). The profile is the
    tendency the determiner scan's crossing rule reads:
    agreement inside the headed phrase weakens along the
    chain — a modifier carries a strong ending (a
    paradigm ending outside the chain) when the
    determiner is the bare form, and a weak ending (a
    chain ending) when the determiner carries one."""
    stem = forms[0]
    for f in forms[1:]:
        k = 0
        while k < min(len(stem), len(f)) \
                and stem[k] == f[k]:
            k += 1
        stem = stem[:k]
    endings = frozenset(f[len(stem):] for f in forms)
    weak: set[str] = set()
    prev: str | None = None
    for f in forms:
        e = f[len(stem):]
        if prev is not None and not (
                e.startswith(prev) and len(e) > len(prev)):
            break
        if e:
            weak.add(e)
        prev = e
    return stem, endings, frozenset(weak)


def _modifier_reading(token: str, det_ending: str,
                      endings: frozenset,
                      weak: frozenset) -> bool:
    """Whether a content token crossed by the determiner
    scan reads as a modifier inside the headed phrase
    rather than as its head noun, by the paradigm's
    agreement profile: the token carries one of the
    paradigm's endings, and the ending agrees with the
    determiner's own — a strong ending when the
    determiner is the bare form, a weak ending when the
    determiner carries an ending. A token carrying no
    paradigm ending, or the wrong class of ending, is
    the head noun. The tendency's collisions (a weak
    noun in -en after an inflected determiner) read as
    modifiers and over-refuse; a modifier is never
    misread as a head, so the error direction is
    refusal, never attestation."""
    carried = None
    for e in endings:
        if e and len(token) > len(e) \
                and token.endswith(e):
            if carried is None or len(e) > len(carried):
                carried = e
    if carried is None:
        return False
    if det_ending:
        return carried in weak
    return carried not in weak


def _endpoint_effects(tokens: list[str],
                      rng: tuple[int, int],
                      any_occs: list[_Occurrence],
                      rel_positions: set[int],
                      surface: Surface, subj_n: str,
                      obj_n: str) -> tuple[bool, bool]:
    """(object_negated, subject_negated) for one clause
    range, from the step-5 operations that negate an
    endpoint rather than the predicate:

    - determiner-paradigm binding: a paradigm form heads
      a noun phrase, and the scan is bounded by the
      phrase it heads. A modifier may intervene between
      the determiner and the head noun (kein frisches
      Mehl) — a crossed token reads as a modifier by the
      paradigm's agreement profile (_modifier_reading).
      The first crossed token that is not a modifier is
      the head noun; the phrase closes there, and only
      the head's own PP material (a stopword's complement)
      still belongs to it — an endpoint named inside the
      phrase is negated, and an endpoint opening the
      next argument is not the determiner's to bind
      (keinem Händler Mehl: the dative phrase scopes
      Händler, not Mehl). A phrase naming neither
      endpoint, standing before the clause's first verb
      form, stands for the subject argument itself (the
      pronominal case — Keiner liefert Mehl — and
      common-noun subject phrases alike); after the verb
      it negates some other argument and does not touch
      this candidate. Concord-grouped determiner entries
      are the concord rule's, not this one's.
    - paired frames: a negating pair negates each
      conjunct it coordinates — the span after its open
      to its close, and the span after its close; an
      endpoint named in a conjunct span is negated. A
      lone open or close (the pair split across ranges)
      negates the span it opens in this range.
    - constituent negation: a plain token negator whose
      next token is not the relation's predicate token,
      with a declared lookalike rescue standing later in
      the sentence, negates the constituent between it
      and the rescue only — an endpoint named there is
      negated; the predicate and the rest of the clause
      are untouched. A negator standing immediately
      before the predicate is the predicate's own
      negator, never a constituent negator."""
    obj_neg = subj_neg = False
    verb_positions = {o.stem_idx for o in any_occs
                      if rng[0] <= o.stem_idx < rng[1]}
    first_verb = min(verb_positions) if verb_positions \
        else rng[1]
    paradigms: dict[str, tuple[str, frozenset, frozenset]] \
        = {}
    for n in surface.negators:
        if n.form == "determiner" and not n.concord_group:
            profile = _paradigm_profile(n.paradigm)
            for form in n.paradigm:
                paradigms[form] = profile
    for i in range(rng[0], rng[1]):
        det = paradigms.get(tokens[i])
        if det is None:
            continue
        stem, endings, weak = det
        det_ending = tokens[i][len(stem):]
        bound = None
        head_seen = False
        pp_open = False
        for j in range(i + 1, rng[1]):
            if j in verb_positions:
                break
            tok = tokens[j]
            if tok in surface.stopwords:
                if head_seen:
                    pp_open = True
                continue
            if head_seen and not pp_open:
                # The phrase closed at its head noun; this
                # token opens the next argument, and is not
                # the determiner's to bind even when it
                # names an endpoint.
                break
            if _token_names(tok, obj_n, surface):
                bound = "object"
                break
            if _token_names(tok, subj_n, surface):
                bound = "subject"
                break
            if head_seen:
                # The PP complement's head names neither
                # endpoint: the determiner's phrase ends
                # with it.
                break
            if _modifier_reading(tok, det_ending, endings,
                                 weak):
                continue
            head_seen = True
        if bound == "object":
            obj_neg = True
        elif bound == "subject":
            subj_neg = True
        elif i < first_verb:
            subj_neg = True
    for frame in surface.paired_frames:
        if frame.polarity != "negative":
            continue
        opens = [i for i in range(rng[0], rng[1])
                 if tokens[i] == frame.open]
        closes = [i for i in range(rng[0], rng[1])
                  if tokens[i] == frame.close]
        spans: list[tuple[int, int]] = []
        paired: set[int] = set()
        for oi in opens:
            ci = next((c for c in closes if c > oi), None)
            if ci is None:
                spans.append((oi + 1, rng[1]))
            else:
                spans.append((oi + 1, ci))
                spans.append((ci + 1, rng[1]))
                paired.add(ci)
        for ci in closes:
            if ci not in paired:
                spans.append((ci + 1, rng[1]))
        for a, b in spans:
            seg = tokens[a:b]
            if any(_token_names(t, obj_n, surface)
                   for t in seg):
                obj_neg = True
            if any(_token_names(t, subj_n, surface)
                   for t in seg):
                subj_neg = True
    plain_negators = {n.surface for n in surface.negators
                      if n.form == "token" and n.surface
                      and not n.concord_group}
    for entry in surface.lookalikes:
        neg_seq = tuple(entry.negator.split())
        if entry.reading == "hold" or len(neg_seq) != 1 \
                or neg_seq[0] not in plain_negators:
            continue
        res_seq = tuple(entry.rescue.split())
        if not res_seq:
            continue
        for p in range(rng[0], rng[1]):
            if tokens[p] != neg_seq[0] \
                    or p + 1 >= rng[1] \
                    or p + 1 in rel_positions:
                continue
            r = _rescue_after(tokens, surface, res_seq, p)
            if r is None:
                continue
            seg = tokens[p + 1:r]
            if any(_token_names(t, obj_n, surface)
                   for t in seg):
                obj_neg = True
            if any(_token_names(t, subj_n, surface)
                   for t in seg):
                subj_neg = True
    return obj_neg, subj_neg


def _names_different_subject(
        clause_tokens: list[str],
        any_occs: list[_Occurrence],
        rng: tuple[int, int], subj_n: str, obj_n: str,
        surface: Surface) -> bool:
    """The pro-drop profile's different-subject reading
    (§1.3 step 3): a content token standing before the
    clause's first predicate occurrence, naming neither
    endpoint and no declared negator form, reads as
    another subject named in the clause. Subject naming
    is not required under this profile — Spanish drops
    its subjects — but a clause that names a different
    one is not this candidate's clause. The reading is
    positional, a tendency the mechanism exploits like
    constituent negation's; its failure direction is
    exclusion, never attestation."""
    if not subj_n:
        return False
    first = min((o.stem_idx for o in any_occs
                 if rng[0] <= o.stem_idx < rng[1]),
                default=None)
    if first is None:
        return False
    negator_forms: set[str] = set()
    for n in surface.negators:
        if n.surface:
            negator_forms.add(n.surface)
        negator_forms |= set(n.paradigm)
    for tok in clause_tokens[:first - rng[0]]:
        if tok in surface.stopwords \
                or tok in negator_forms:
            continue
        if _token_names(tok, obj_n, surface) \
                or _token_names(tok, subj_n, surface):
            continue
        return True
    return False


def _hold_fires(clause_tokens: list[str],
                clause_occs: list[_Occurrence],
                surface: Surface, obj_n: str,
                extra_negator: bool = False) -> bool:
    """§1.3 step 5's hold triggers on one kept clause. A
    hold is unresolved polarity: it refuses, it never
    attests. ``extra_negator`` records a negation in force
    that formed no occurrence of its own (a concord
    collapse onto a separated member)."""
    any_negator = extra_negator or any(
        o.polarity != "positive" for o in clause_occs)
    # A declared quantifier surface combined with a negator
    # in the clause: genuinely ambiguous between partial
    # and total readings.
    if any_negator and any(
            tok == q or tok.startswith(q)
            for tok in clause_tokens
            for q in surface.quantifier_holds):
        return True
    # A declared only-particle attached to the candidate's
    # object noun phrase with a negator present: the "only"
    # reading, a polarity inverter on that endpoint — never
    # plain negation of the object. The particle is declared
    # data (only_particles), so any language's only-particle
    # reuses the rule.
    if obj_n and any_negator and any(
            tok.startswith(obj_n)
            and any(p in tok for p in surface.only_particles)
            for tok in clause_tokens):
        return True
    # An NPI surface with no recognised negator: the clause
    # is negative in some form the pack does not recognise,
    # which is unresolved polarity, not a pass.
    if not any_negator and any(
            tok == n or tok.startswith(n)
            for tok in clause_tokens
            for n in surface.npi_surfaces):
        return True
    return False


def _clause_verdict(shape: _Shape, tokens: list[str],
                    rng: tuple[int, int],
                    occs: list[_Occurrence],
                    any_occs: list[_Occurrence],
                    cop_occs: list[_Occurrence],
                    donors: list[tuple[int, int]],
                    surface: Surface, subj_n: str,
                    obj_n: str,
                    excluded: frozenset = frozenset(),
                    cancelled: frozenset = frozenset(),
                    held: frozenset = frozenset(),
                    ranges: tuple = ()) \
        -> tuple[bool, bool]:
    """Steps 4, 5 and 7 for one kept clause: returns
    (attests, refuses). ``occs`` are the relation's own
    realizations; ``any_occs`` are the clause-level scan the
    hold triggers read. ``excluded`` carries the sentence's
    step-3 excluded token indices (report complements and
    interrogative spans): an occurrence whose stem token
    stands inside one does not count, for attestation,
    refusal, or the hold triggers alike. ``cancelled`` and
    ``held`` carry the sentence's lookalike outcomes
    (step 5): a cancelled negator formed no occurrence at
    all, and a held negator refuses its clause outright."""
    clause_tokens = tokens[rng[0]:rng[1]]
    clause_occs = [o for o in any_occs
                   if rng[0] <= o.stem_idx < rng[1]
                   and o.stem_idx not in excluded]
    if shape.kind == "copula":
        counting = [
            o for o in cop_occs
            if rng[0] <= o.stem_idx < rng[1]
            and o.stem_idx not in excluded
            and o.stem == shape.noun
            and not _bound_to_other(tokens, rng, o,
                                    subj_n, obj_n, surface)]
        refuses = any(o.polarity != shape.polarity
                      for o in counting)
        attests = any(o.polarity == shape.polarity
                      for o in counting) and all(
            t in clause_tokens for t in shape.extra)
        return attests, refuses
    if shape.kind == "bare":
        attests = all(t in clause_tokens for t in shape.extra)
        refuses = attests and any(
            o.polarity != "positive" for o in clause_occs)
        return attests, refuses
    mine = [o for o in occs
            if rng[0] <= o.stem_idx < rng[1]
            and o.stem_idx not in excluded]
    counting = [o for o in mine
                if not _bound_to_other(tokens, rng, o,
                                       subj_n, obj_n, surface)]
    polarity, unresolved, concord_excluded = _concord_reading(
        tokens, rng, mine, surface)
    obs = list(counting)
    if polarity is not None and any(
            o.polarity == "positive" for o in counting):
        anchor = min(counting, key=lambda o: o.stem_idx)
        obs = [o for o in counting
               if o.polarity != "positive"] + [
            _Occurrence(anchor.stem, anchor.entry, polarity,
                        anchor.stem_idx, anchor.start,
                        anchor.end, "concord")]
    refuses = any(o.polarity != shape.polarity for o in obs)
    attests = any(o.polarity == shape.polarity for o in obs)
    if unresolved:
        attests = False
        refuses = True
    donors_applied = False
    if not mine:
        # Step 4: predicate inheritance. A kept clause that
        # names the object but carries no predicate token
        # inherits the predicate of a coordinated sibling
        # clause in the same sentence that stands under the
        # same subject (named or inherited) — polarity
        # computed per object, as for the clause's own
        # occurrences.
        for donor in donors:
            if donor == rng:
                continue
            donor_occs = [
                o for o in occs
                if donor[0] <= o.stem_idx < donor[1]
                and o.stem_idx not in excluded
                and (o.stem, o.entry) in shape.stems
                and not _bound_to_other(tokens, donor, o,
                                        subj_n, obj_n, surface)]
            if not donor_occs:
                continue
            donors_applied = True
            if obj_n and _donor_names_other_object(
                    tokens, donor, surface, subj_n, obj_n):
                # Per-object polarity (step 4): a widened
                # plain negator in the donor clause negates
                # the donor's own named object, not the
                # inherited candidate's — read for this
                # candidate, the donor's stem token falls
                # back to its affirmative form, the fallback
                # _occurrences applies when a negator forms
                # no occurrence for a reading. A bound
                # realization (a frame, or a token negator
                # standing immediately before its stem) is
                # the predicate's own negation and transfers
                # unchanged, as the determiner route's
                # accounting in _endpoint_effects already
                # scopes its negation to the endpoint it
                # binds.
                donor_occs = [
                    _Occurrence(o.stem, o.entry, "positive",
                                o.stem_idx, o.stem_idx,
                                o.stem_idx, "form")
                    if o.kind == "token"
                    and o.start != o.stem_idx - 1
                    else o
                    for o in donor_occs]
            d_polarity, d_unresolved, _ = _concord_reading(
                tokens, donor, donor_occs, surface)
            d_obs = list(donor_occs)
            if d_polarity is not None and any(
                    o.polarity == "positive"
                    for o in donor_occs):
                anchor = min(donor_occs,
                             key=lambda o: o.stem_idx)
                d_obs = [o for o in donor_occs
                         if o.polarity != "positive"] + [
                    _Occurrence(anchor.stem, anchor.entry,
                                d_polarity, anchor.stem_idx,
                                anchor.start, anchor.end,
                                "concord")]
            d_obj_neg, d_subj_neg = _endpoint_effects(
                tokens, donor, any_occs,
                {o.stem_idx for o in occs}, surface,
                subj_n, obj_n)
            if d_unresolved:
                attests = False
                refuses = True
            if any(o.polarity != shape.polarity
                   for o in d_obs):
                refuses = True
            if any(o.polarity == shape.polarity
                   for o in d_obs) \
                    and d_obj_neg == shape.obj_neg:
                attests = True
            if d_subj_neg and shape.polarity == "positive":
                refuses = True
    rel_positions = {o.stem_idx for o in occs}
    obj_neg, subj_neg = _endpoint_effects(
        tokens, rng, any_occs, rel_positions, surface,
        subj_n, obj_n)
    if shape.obj_neg:
        # The relation carries its own determiner: the
        # negated object is the proposition the candidate
        # requests. A clause that negates the object
        # attests it (the predicate polarity compared
        # above already matched); a clause that leaves
        # the object affirmative states the plainer
        # proposition the candidate's determiner denies,
        # so it refuses the candidate.
        if not obj_neg:
            if attests and not refuses:
                refuses = True
            attests = False
    elif obj_neg and obs:
        # A negated object argument is not the candidate's
        # object: a positive observation does not attest
        # it, and an already-negative observation now
        # testifies against a different triple — so it
        # refuses the positive candidate too, exactly as
        # _bound_to_other's object binding does.
        if attests and not refuses:
            refuses = True
        attests = False
    if donors_applied and obj_neg and not shape.obj_neg:
        # An endpoint negated in the inheriting clause
        # itself is not this candidate's argument either.
        attests = False
    if subj_neg and shape.polarity == "positive":
        refuses = True
    if attests:
        attests = all(t in clause_tokens for t in shape.extra)
    if _hold_fires(clause_tokens, clause_occs, surface,
                   obj_n,
                   extra_negator=polarity is not None):
        refuses = True
    if any(rng[0] <= h < rng[1] for h in held):
        # A hold-reading lookalike's clause: genuinely
        # ambiguous polarity is a hold, never resolved.
        refuses = True
    # Unrelated double negation is a hold: two independent
    # negator realizations of the candidate's predicate in
    # one clause are never logically resolved. Realizations
    # a declared operation accounts for do not count: a
    # cancelled negator formed none, and a concord member's
    # own negator token is the concord rule's realization,
    # not an independent one.
    member_surfaces = set(_member_polarities(surface))
    neg_occs = _frame_occurrences(tokens, surface,
                                  shape.stems)
    neg_occs += [x for x in _token_negator_occurrences(
        tokens, surface, shape.stems, ranges, subj_n)
        if x.start not in cancelled
        and tokens[x.start] not in member_surfaces]
    # The count is over independent realizations. A
    # widened token occurrence — one whose negator stands
    # away from the stem token — contributes its polarity
    # TO the predicate occurrence it lands on; where that
    # stem token already carries a bound realization (a
    # frame, or an adjacent token negator), the widened
    # occurrence is the same realization, not a second
    # one, exactly as the occurrence ranking elsewhere
    # keeps one realization per stem token.
    bound_stems = {o.stem_idx for o in neg_occs
                   if o.kind == "frame"
                   or abs(o.stem_idx - o.start) == 1}
    neg_spans = {(o.start, o.end) for o in neg_occs
                 if rng[0] <= o.stem_idx < rng[1]
                 and o.stem_idx not in excluded
                 and o.start not in concord_excluded
                 and (o.kind == "frame"
                      or abs(o.stem_idx - o.start) == 1
                      or o.stem_idx not in bound_stems)}
    if len(neg_spans) >= 2:
        refuses = True
    return attests, refuses


def _scoped_verdict(subject: str, relation: str, object_: str,
                    text: str, surface: Surface) -> str:
    """Steps 2–7 of §1.3 over one text — a quote, or (for
    step 8) an excerpt's containing sentence. Returns
    _ATTESTED, _UNATTESTED, or _REFUSED.

    With no endpoints to scope by (object_ empty), clause
    keeping is vacuous: every clause is kept, and the
    mechanism judges polarity over the text as a whole."""
    shape = _relation_shape(relation, surface)
    subj_n = _comparison_norm(subject, surface)
    obj_n = _comparison_norm(object_, surface)
    scoped = bool(object_)
    patterns, verbs = _denial_patterns(surface)
    refused = False
    attested = False
    for sentence in _sentences(text, surface):
        tokens, ranges = _sentence_tokens(sentence, surface)
        if not tokens:
            continue
        # Step 3's conditional exclusion: a sentence inside
        # a conditional environment is not evidence, for any
        # step — it is skipped whole.
        if _conditional_taints(tokens, surface):
            continue
        # Step 3's report and interrogative exclusions:
        # the token indices standing inside a report
        # complement or an interrogative span in this
        # sentence. Clauses opening inside an excluded span
        # are excluded below; occurrences inside one are
        # filtered in _clause_verdict.
        excluded = _report_excluded_tokens(
            sentence, tokens, ranges, surface) | \
            _interrogative_excluded_tokens(sentence, tokens,
                                           surface)
        # Step 5's lookalike outcomes for this sentence:
        # cancelled negators form no occurrences, held
        # negators refuse their clause.
        cancelled, held = _lookalike_effects(tokens, surface)
        sentence_text = " ".join(tokens)
        # Step 2 at sentence unit, before clause scoping:
        # verb-headed denials fire on their own surface when
        # the proposition (both endpoints named) stands in
        # the sentence; a surface whose declared unit is the
        # sentence refuses on any denial pattern in it.
        if scoped and verbs \
                and any(v in sentence_text for v in verbs) \
                and _named_in(subj_n, tokens, surface) \
                and _named_in(obj_n, tokens, surface):
            refused = True
        if surface.denial_match_unit == "sentence" \
                and _denial_frame_fires(tokens, patterns,
                                        surface):
            refused = True
        # Step 5's licensed members, clause-scoped: a
        # member inside a licenser frame of its own clause
        # forms no negator occurrence.
        member_surfaces = set(_member_polarities(surface))
        licensed: set[int] = set()
        for rng in ranges:
            licensed |= {
                rng[0] + i
                for i in _licensed_member_positions(
                    tokens[rng[0]:rng[1]], surface,
                    member_surfaces)}
        occs = _occurrences(tokens, surface, shape.stems,
                            cancelled, frozenset(licensed),
                            tuple(ranges), subj_n)
        any_occs = _any_occurrences(tokens, surface,
                                    cancelled,
                                    frozenset(licensed),
                                    tuple(ranges), subj_n)
        cop_occs = _copula_occurrences(tokens, surface)
        # Clause keeping (step 3), per the declared subject
        # profile, in one pass that also settles each
        # clause's inheritance state for step 4's donors.
        # Each clause records two verdicts: kept (it names
        # the object and passes the subject profile — the
        # attesting clauses) and donor-eligible (step 4's
        # pool: a coordinated sibling that is not step-3-
        # excluded and satisfies the subject condition —
        # object naming is not among the donor's conditions
        # in the design's text, whose own example donates
        # from the clause naming the *other* object).
        infos: list[tuple[tuple[int, int], bool, bool]] = []
        inherited = False
        for rng in ranges:
            clause_tokens = tokens[rng[0]:rng[1]]
            # Step 3's remaining exclusions: a clause that
            # opens inside an excluded span, or carries
            # a declared modal surface, is not an attesting
            # clause. An excluded clause can neither donate
            # nor receive an inherited subject or predicate,
            # so it leaves the inheritance bookkeeping below
            # untouched as well.
            if rng[0] in excluded or any(
                    _marker_matches(tok, m)
                    for tok in clause_tokens
                    for m in surface.modal_surfaces):
                infos.append((rng, False, False))
                continue
            names_object = _named_in(obj_n, clause_tokens,
                                     surface) if scoped else True
            names_subject = bool(subj_n) and _named_in(
                subj_n, clause_tokens, surface)
            if names_subject:
                inherited = True
            elif _topic_break(clause_tokens, subj_n, obj_n,
                              surface):
                inherited = False
            if not scoped or names_subject:
                subject_ok = True
            elif surface.subject_inheritance:
                subject_ok = inherited
            elif surface.subject_required:
                subject_ok = False
            elif _names_different_subject(
                    clause_tokens, any_occs, rng, subj_n,
                    obj_n, surface):
                subject_ok = False
            else:
                subject_ok = True
            infos.append((rng, names_object and subject_ok,
                          subject_ok))
        donors = [rng for rng, kept, donor_ok in infos
                  if donor_ok]
        for rng, kept, _donor_ok in infos:
            if not kept:
                continue
            clause_tokens = tokens[rng[0]:rng[1]]
            # Step 2 at clause unit runs inside clause
            # keeping, after the subject/object filters.
            if surface.denial_match_unit == "clause" \
                    and _denial_frame_fires(
                        clause_tokens, patterns, surface):
                refused = True
                continue
            attests, refuses = _clause_verdict(
                shape, tokens, rng, occs, any_occs, cop_occs,
                donors, surface, subj_n, obj_n, excluded,
                cancelled, held, tuple(ranges))
            attested = attested or attests
            refused = refused or refuses
    if refused:
        return _REFUSED
    return _ATTESTED if attested else _UNATTESTED


# ------------------------------------------------------------------
# Pass D: prompt, parsing, enforcement
# ------------------------------------------------------------------

def build_adjudication_prompt(items: list[dict]) -> str:
    """One adjudication call's prompt: the procedure, then one
    block per candidate (id, triple, quote, full excerpt).
    ``items`` are dicts with candidate_id / subject / relation /
    object / quote / excerpt."""
    blocks = []
    for it in items:
        blocks.append(
            f"Candidate {it['candidate_id']}:\n"
            f"Triple: ({it['subject']} | {it['relation']} | "
            f"{it['object']})\n"
            f"Evidence quote: {it['quote']}\n"
            f"Excerpt:\n{it['excerpt']}")
    return (ADJUDICATION_INSTRUCTIONS + "\n\n"
            + "\n\n".join(blocks))


def parse_decision_array(text: str) -> list[dict]:
    """Parse the adjudicator's JSON array. Strict: a response
    that does not parse is a stage failure (raised), never a
    silent pass — an unjudged candidate must not slip through
    as if decided."""
    try:
        items = json.loads(text)
    except Exception as e:
        raise RuntimeError(
            f"adjudication response is not valid JSON: {e}") from e
    if not isinstance(items, list) or not all(
            isinstance(x, dict) for x in items):
        raise RuntimeError(
            "adjudication response is not a JSON array of objects")
    return items


def add_cost(total, cost):
    """None-aware cost accumulation (any unmetered call makes
    the total unknown), mirroring the connection layer's rule."""
    if total is None or cost is None:
        return None
    return total + cost


# ------------------------------------------------------------------
# The format-2 deterministic layer (O-44 stage 3)
# ------------------------------------------------------------------
#
# The three entry points (enforce_decision, _audit_once,
# _validated_correction) judge a (triple, quote) pair by one
# composed check, _pair_failure_class, whose translation of
# the format-2 verdict into the recorded failure classes is
# stage-1 decision 2:
#
# - the verbatim pre-check is core's, kept verbatim:
#   a quote that is not a substring of the excerpt cannot be
#   read against the text at all ("truncated_quote");
# - the candidate is built by candidate_for_relation (the
#   request side read with the same declared data as the
#   text side) with the endpoints' head lemmas filled from
#   their own readings — the packs' own conformance
#   composition. A relation text that builds no candidate
#   (the surface's declared garbled set, or no verb reading)
#   raises ValueError there; the check translates it to
#   "relation_unattested" (decision 3 — in the audit path
#   that is exactly what the legacy layer recorded for a
#   garbled relation, through relation_attested's False);
# - the quote is the judging unit, judged sentence by
#   sentence (template_verdict(surface, cand, sentence,
#   sentence) for each sentence of the quote — the packs'
#   own verdict composition): an instance lives inside one
#   sentence, so a quote spanning several sentences is
#   located by no single sentence's instances and must be
#   judged per sentence; the endpoints must be named and
#   the relation attested by the quote's own tokens, and a
#   refusal in any of its sentences refuses the pair.
#   UNATTESTED translates to "relation_unattested",
#   REFUSED to the new class "relation_refused"
#   (decision 2: a refusal carries effects — denial, hold,
#   polarity — and is recorded distinctly from mere
#   non-attestation; the outcome is the same
#   veto/exclusion the legacy classes produced);
# - the containing-context re-check: a quote sentence that
#   attests alone is still refused when the excerpt
#   sentence containing it refuses the candidate
#   (template_verdict(surface, cand, sentence,
#   containing sentence) == REFUSED ->
#   "relation_refused"). Mere non-attestation at excerpt
#   level does not veto — the legacy step-8 re-check had
#   the same shape.
#
# The legacy failure classes "subject_not_named" and
# "object_overreach" are gone from this layer: endpoint
# naming is judged inside the verdict, and a pair that
# fails it falls to UNATTESTED (decision 2). The legacy
# word-cut check has no format-2 declaration to read (the
# field is format-1 surface data); for the surfaces that
# declared it, its effect is subsumed here — a word-cut
# quote's cut token carries no reading, so the quote-unit
# verdict falls to UNATTESTED.
#
# Clause-slot (doc-subject) candidates keep their waiver
# (decision 2): the relation is a declared category label,
# not a verb phrase, so no candidate is built from it; the
# check is the verbatim pre-check plus the object named in
# the quote, read with the surface's own naming machinery.

_DEFAULT_SURFACE: Format2Surface | None = None


def _default_surface() -> Format2Surface:
    """The surface a caller who names none is judged under:
    the installed English format-2 surface, resolved through
    the pack machinery (the package tree is a resolution
    candidate, so this resolves from any run root)."""
    global _DEFAULT_SURFACE
    if _DEFAULT_SURFACE is None:
        from . import profile_config as _pc
        surfaces = _pc.resolved_language_surfaces_format2(
            Path(__file__).resolve().parent)
        _DEFAULT_SURFACE = surfaces["en"]
    return _DEFAULT_SURFACE


def _resolve_surface(surface: Format2Surface | None) \
        -> Format2Surface:
    return surface if surface is not None \
        else _default_surface()


def _head_lemma(surface: Format2Surface, text: str) \
        -> str | None:
    """The lemma of an endpoint text's head: the first token
    of the text carrying a nominal reading under the
    surface."""
    for tok in _tc._sentence_tokens(surface, text):
        for r in _f2.readings_for_token(surface, tok):
            if r.category in ("NOUN", "PROPN"):
                return r.lemma
    return None


def _build_candidate(surface: Format2Surface, subject: str,
                      relation: str, object_):
    """The format-2 Candidate for one stated triple:
    candidate_for_relation, with the endpoints' head lemmas
    filled from their own readings (an endpoint with no
    lemma path is named by the citation-form path alone).
    Propagates candidate_for_relation's ValueError."""
    cand = _tc.candidate_for_relation(surface, subject,
                                      relation, object_)
    return replace(
        cand,
        subject_lemma=_head_lemma(surface, subject),
        object_lemma=_head_lemma(surface, object_))


def _relation_unbuildable(surface: Format2Surface,
                          relation: str) -> bool:
    """True when the relation text builds no candidate under
    the surface — the garbled translation (decision 3): the
    declared garbled set, or a relation carrying no verb
    reading (the legacy relation_garbled's other two arms —
    stopword-only and unprovable content — are absorbed by
    the same construction refusal)."""
    try:
        _tc.candidate_for_relation(surface, "", relation, "")
    except ValueError:
        return True
    return False


def _object_named_in_quote(surface: Format2Surface,
                           object_: str, quote: str) -> bool:
    """The doc-subject object test: some run of the quote's
    tokens names the object, read with the surface's own
    naming machinery (endpoint lemmas + the one naming
    rule, in the run form the verdict stations use — a
    multi-token object is named by the run that ends at a
    token, exactly as everywhere else)."""
    lemmas = _tc.endpoint_lemmas(
        surface, object_, _head_lemma(surface, object_))
    for sentence in _tc._sentences(quote,
                                   surface.sentence_boundaries):
        tokens = tuple(
            _tc._token_item(
                surface, text, i,
                _f2.readings_for_token(surface, text))
            for i, text in enumerate(
                _tc._sentence_tokens(surface, sentence)))
        for end in range(len(tokens)):
            if _tc.run_names_endpoint(surface, tokens, end,
                                      object_, lemmas):
                return True
    return False


def _pair_failure_class(quote: str, subject: str, relation: str,
                        object_: str, excerpt: str,
                        *, doc_subject: bool = False,
                        surface: Format2Surface) -> str | None:
    """The format-2 deterministic audit of one (triple,
    quote) pair against its excerpt. Returns None when the
    quote is complete, else the failure class:
    "truncated_quote" (not a verbatim substring of the
    excerpt), "relation_unattested" (the quote does not
    attest the relation — including a relation that builds
    no candidate), or "relation_refused" (a kept instance
    positively refuses the candidate — denial, hold, or
    polarity)."""
    if not quote or not quote_is_verbatim(excerpt, quote):
        return "truncated_quote"
    if doc_subject:
        # Clause-slot waiver: the subject is the document
        # and the relation is a declared category label;
        # the quote must name the object (the slot value).
        if not _object_named_in_quote(surface, object_, quote):
            return "relation_unattested"
        return None
    try:
        cand = _build_candidate(surface, subject, relation,
                                object_)
    except ValueError:
        return "relation_unattested"
    sentences = _tc._sentences(quote, surface.sentence_boundaries)
    attested = False
    for sentence in sentences:
        verdict = _tc.template_verdict(surface, cand, sentence,
                                        sentence)
        if verdict.status == _tc.REFUSED:
            return "relation_refused"
        if verdict.status == _tc.ATTESTED:
            attested = True
    if not attested:
        return "relation_unattested"
    if excerpt != quote:
        for sentence in sentences:
            container = _containing_sentence_of(
                surface, excerpt, sentence)
            if container is None or container == sentence:
                continue
            context = _tc.template_verdict(surface, cand,
                                            sentence, container)
            if context.status == _tc.REFUSED:
                return "relation_refused"
    return None


def _containing_sentence_of(surface: Format2Surface,
                            excerpt: str,
                            sentence: str) -> str | None:
    """The excerpt sentence whose tokens contain the given
    sentence as a span — the containing context the step-8
    re-check judges — located with the verdict machinery's
    own folded-token span search, or None when no excerpt
    sentence contains it."""
    folded = [_tc._fold(t) for t in
              _tc._sentence_tokens(surface, sentence)]
    if not folded:
        return None
    for container in _tc._sentences(excerpt,
                                    surface.sentence_boundaries):
        tokens = [_tc._fold(t) for t in
                  _tc._sentence_tokens(surface, container)]
        if _tc._find_span(tokens, folded) is not None:
            return container
    return None


def _is_doc_subject(candidate: dict) -> bool:
    """Clause-slot candidates carry the document itself as
    subject (stage_candidates fills subject = document name):
    the quote attests the slot VALUE, and the relation is the
    declared category label. Their R5 form is therefore the
    doc-subject form."""
    return candidate.get("method") == "clause-llm"


def _veto_record(candidate: dict, candidate_id: str, *,
                 clause, reason: str,
                 retype_attempt, retype_failure,
                 enforcement: str | None) -> dict:
    return {
        "candidate_id": candidate_id,
        "doc_id": candidate.get("doc_id"),
        "method": candidate.get("method"),
        "decision": "veto",
        "final_subject": candidate.get("subject"),
        "final_relation": candidate.get("relation"),
        "final_object": candidate.get("object"),
        "final_quote": candidate.get("quote"),
        "r5_remedy": "veto",
        "clause": clause,
        "reason": reason,
        "retype_attempt": retype_attempt,
        "retype_failure": retype_failure,
        "enforcement": enforcement,
        "original": {
            "subject": candidate.get("subject"),
            "relation": candidate.get("relation"),
            "object": candidate.get("object"),
            "quote": candidate.get("quote")},
    }


def enforce_decision(raw: dict, candidate: dict, candidate_id: str,
                     excerpt: str, *,
                     surface: Format2Surface | None = None) -> dict:
    """Validate one raw adjudicator decision against the
    deterministic R4/R5 invariants and produce the recorded
    decision row. The invariants are the format-2 layer's
    (_pair_failure_class, under the pair's format-2 surface —
    the installed English surface when none is named).

    The judge's semantics stand unless an invariant fails:
    - keep/retype: the final quote must be verbatim in the
      excerpt, name both endpoints, and attest the relation
      under the format-2 verdict. The judge's own R5 remedy
      (its recorded final_quote) is the only repair; a
      decision whose quote fails completeness becomes a veto
      with the full R4 record.
    - a garbled-relation keep is invalid (R4): a relation
      that builds no format-2 candidate is treated as an
      unrepairable decision unless the same output retyped
      it — a keep never ships a garbled relation.
    - veto: R4's mandatory fields are enforced. A veto whose
      recorded retype attempt is itself truthful and
      quote-complete — over the candidate's quote as recorded,
      with no mechanical extension (stage-1 decision 4) — is
      converted to that retype (the procedure's own rule); a
      veto missing the fields stands, with the layer recording
      the attempt as unconstructible and the failure naming
      the procedural defect — the record is complete and the
      defect is visible, never silently filled with an
      invented typing.
    """
    surface = _resolve_surface(surface)
    doc_subject = _is_doc_subject(candidate)
    decision = str(raw.get("decision") or "").strip().lower()
    clause = raw.get("clause")
    if clause is not None and not (isinstance(clause, int)
                                   and 1 <= clause <= 8):
        clause = None
    reason = str(raw.get("reason") or "")

    if decision == "veto":
        attempt = raw.get("retype_attempt")
        failure = raw.get("retype_failure")
        # R4 conversion: a recorded attempt that is itself a
        # truthful, quote-complete typing converts the veto to
        # that retype.
        if isinstance(attempt, dict) and attempt.get("subject") \
                and attempt.get("relation") and attempt.get("object"):
            a_quote = candidate.get("quote") or ""
            cls = _pair_failure_class(
                a_quote, attempt["subject"], attempt["relation"],
                attempt["object"], excerpt, doc_subject=doc_subject,
                surface=surface)
            if cls is None and not _relation_unbuildable(
                    surface, attempt["relation"]):
                return {
                    "candidate_id": candidate_id,
                    "doc_id": candidate.get("doc_id"),
                    "method": candidate.get("method"),
                    "decision": "retype",
                    "final_subject": attempt["subject"],
                    "final_relation": attempt["relation"],
                    "final_object": attempt["object"],
                    "final_quote": a_quote,
                    "r5_remedy": "none",
                    "clause": clause,
                    "reason": (reason + " [R4: veto converted to "
                               "its recorded retype — the attempt "
                               "is truthful and quote-complete]"
                               ).strip(),
                    "retype_attempt": attempt,
                    "retype_failure": failure,
                    "enforcement": "veto_converted_to_retype",
                    "original": {
                        "subject": candidate.get("subject"),
                        "relation": candidate.get("relation"),
                        "object": candidate.get("object"),
                        "quote": candidate.get("quote")},
                }
        if not isinstance(attempt, dict) or not attempt:
            attempt = {"unconstructible":
                       "the adjudicator recorded no retype attempt"}
            failure = {"clause": clause or 1,
                       "missing": "veto returned without the "
                                  "mandatory R4 retype record"}
            reason = (reason + " [R4: veto lacked the mandatory "
                      "retype_attempt/retype_failure record]"
                      ).strip()
        elif not isinstance(failure, dict) or not failure:
            failure = {"clause": clause or 1,
                       "missing": "veto returned without a "
                                  "recorded retype_failure"}
            reason = (reason + " [R4: veto lacked a recorded "
                      "retype_failure]").strip()
        return _veto_record(
            candidate, candidate_id, clause=clause, reason=reason,
            retype_attempt=attempt, retype_failure=failure,
            enforcement=None)

    if decision not in ("keep", "retype"):
        return _veto_record(
            candidate, candidate_id, clause=clause,
            reason=(f"adjudicator returned an unrecognised "
                    f"decision {decision!r} (fail closed)"
                    + (f": {reason}" if reason else "")),
            retype_attempt={"unconstructible":
                            "no usable decision was returned"},
            retype_failure={"clause": clause or 1,
                            "missing": "no keep/retype/veto "
                                       "decision was recorded"},
            enforcement="unrecognised_decision")

    final_subject = raw.get("final_subject") or candidate.get("subject")
    final_relation = raw.get("final_relation") \
        or candidate.get("relation")
    final_object = raw.get("final_object") or candidate.get("object")
    final_quote = raw.get("final_quote") or candidate.get("quote") or ""
    remedy = str(raw.get("r5_remedy") or "none").strip().lower()
    if remedy not in ("none", "extend_quote", "retype_to_quote"):
        remedy = "none"
    enforcement = None

    if decision == "keep" and _relation_unbuildable(
            surface, final_relation):
        return _veto_record(
            candidate, candidate_id, clause=clause,
            reason=("keep with a garbled relation "
                    f"({final_relation!r}) is invalid (R4); no "
                    "retype was offered" + (f": {reason}"
                                             if reason else "")),
            retype_attempt={"subject": final_subject,
                            "relation": final_relation,
                            "object": final_object},
            retype_failure={"clause": clause or 1,
                            "missing": "the relation surface "
                                       "states no connection and "
                                       "no truthful retyping was "
                                       "recorded"},
            enforcement="garbled_relation_keep")

    cls = _pair_failure_class(
        final_quote, final_subject, final_relation, final_object,
        excerpt, doc_subject=doc_subject, surface=surface)
    if cls is not None:
        return _veto_record(
            candidate, candidate_id, clause=clause or 1,
            reason=(f"decision {decision} failed quote "
                    f"completeness ({cls}) and no attesting span "
                    f"exists in the excerpt"
                    + (f": {reason}" if reason else "")),
            retype_attempt={"subject": final_subject,
                            "relation": final_relation,
                            "object": final_object},
            retype_failure={"clause": clause or 1,
                            "missing": f"quote completeness: {cls}"},
            enforcement="quote_incomplete")
    if decision == "retype" and clause is None \
            and enforcement is None:
        # A retype with no driving clause recorded: the record
        # stays complete and the gap is named in the census.
        enforcement = "retype_without_clause"
    return {
        "candidate_id": candidate_id,
        "doc_id": candidate.get("doc_id"),
        "method": candidate.get("method"),
        "decision": decision,
        "final_subject": final_subject,
        "final_relation": final_relation,
        "final_object": final_object,
        "final_quote": final_quote,
        "r5_remedy": remedy,
        "clause": clause,
        "reason": reason,
        "retype_attempt": raw.get("retype_attempt"),
        "retype_failure": raw.get("retype_failure"),
        "enforcement": enforcement,
        "original": {
            "subject": candidate.get("subject"),
            "relation": candidate.get("relation"),
            "object": candidate.get("object"),
            "quote": candidate.get("quote")},
    }


def _abstain_record(candidate: dict, candidate_id: str,
                    outcome) -> dict:
    """The ADJUDICATE decision row for a pair the format-2
    router abstained on (O-44 stage 1, decision 1): the
    abstention is a fourth decision value in its own column
    — never a veto. The proposed values are recorded
    unjudged (the decision value says so), no R4 retype
    record is fabricated (that contract belongs to veto),
    and the routing field carries the router's own reason
    vocabulary."""
    return {
        "candidate_id": candidate_id,
        "doc_id": candidate.get("doc_id"),
        "method": candidate.get("method"),
        "decision": "abstain",
        "final_subject": candidate.get("subject"),
        "final_relation": candidate.get("relation"),
        "final_object": candidate.get("object"),
        "final_quote": candidate.get("quote"),
        "r5_remedy": "none",
        "clause": None,
        "reason": (f"the format-2 router abstained on this "
                   f"pair ({outcome.reason}); no surface "
                   f"judged it"),
        "retype_attempt": None,
        "retype_failure": None,
        "enforcement": None,
        "surface_lang": None,
        "routing": {"status": "abstained",
                    "reason": outcome.reason},
        "original": {
            "subject": candidate.get("subject"),
            "relation": candidate.get("relation"),
            "object": candidate.get("object"),
            "quote": candidate.get("quote")},
    }


def adjudicate_candidates(chat_fn, candidates: list[dict],
                          texts: dict[str, str], model=None, *,
                          surface: Format2Surface | None = None,
                          surface_resolver=None):
    """Adjudicate every candidate, one chat call per document.

    Returns (decision_rows, survivors, total_cost): the full
    decision record (one row per candidate, vetoes and
    abstentions included), the surviving candidates with
    their final fields applied (input order preserved), and
    the summed chat cost (None when any call was unmetered).
    A candidate the adjudicator did not decide is recorded
    as a veto (fail closed, named) — never silently passed.

    ``surface_resolver`` (optional) routes each candidate's
    pair before any judging — called with (candidate, quote),
    returning (Format2Surface | None, RoutingOutcome | None)
    — for a run whose documents carry different languages;
    each judged decision row then records the language it
    was judged under as ``surface_lang``. A pair the
    resolver's router abstains on (surface None) is never
    judged and takes no chat call: its row is the abstain
    record (stage-1 decision 1), written here. Without a
    resolver every candidate is judged under ``surface``
    (the installed English format-2 surface when unnamed)."""
    surface = _resolve_surface(surface)
    decisions: dict[int, dict] = {}
    judged: list[tuple[int, dict, Format2Surface]] = []
    for i, c in enumerate(candidates):
        cand_surface = surface
        outcome = None
        if surface_resolver is not None:
            cand_surface, outcome = surface_resolver(
                c, c.get("quote") or "")
        if cand_surface is None:
            decisions[i] = _abstain_record(c, f"cand-{i}",
                                           outcome)
        else:
            judged.append((i, c, cand_surface))
    by_doc: dict[str, list[tuple[int, dict,
                                  Format2Surface]]] = {}
    for i, c, cand_surface in judged:
        by_doc.setdefault(c.get("doc_id"), []).append(
            (i, c, cand_surface))
    total_cost: float | None = 0.0
    for doc_id, rows in by_doc.items():
        text = texts.get(doc_id) or ""
        items = []
        for i, c, _s in rows:
            items.append({
                "candidate_id": f"cand-{i}",
                "subject": c.get("subject"),
                "relation": c.get("relation"),
                "object": c.get("object"),
                "quote": c.get("quote"),
                "excerpt": excerpt_for(text, c.get("quote") or ""),
            })
        prompt = build_adjudication_prompt(items)
        text_out, cost = chat_fn(prompt, model)
        total_cost = add_cost(total_cost, cost)
        raw_by_id = {}
        for raw in parse_decision_array(text_out):
            cid = raw.get("candidate_id")
            if cid is not None and cid not in raw_by_id:
                raw_by_id[cid] = raw
        for (i, c, cand_surface), item in zip(rows, items,
                                              strict=True):
            cid = f"cand-{i}"
            raw = raw_by_id.get(cid)
            if raw is None:
                decisions[i] = _veto_record(
                    c, cid, clause=None,
                    reason="adjudicator returned no decision "
                           "for this candidate (fail closed)",
                    retype_attempt={"unconstructible":
                                    "no decision returned"},
                    retype_failure={"clause": 1,
                                    "missing": "no adjudication "
                                               "decision was "
                                               "returned"},
                    enforcement="no_decision")
            else:
                decisions[i] = enforce_decision(
                    raw, c, cid, item["excerpt"],
                    surface=cand_surface)
            if surface_resolver is not None:
                decisions[i]["surface_lang"] = cand_surface.lang
    decision_rows = [decisions[i] for i in range(len(candidates))]
    survivors = []
    for i, c in enumerate(candidates):
        d = decisions[i]
        if d["decision"] not in ("keep", "retype"):
            # Vetoes and abstentions are not survivors: a
            # veto was judged and failed; an abstention was
            # never judged at all.
            continue
        row = dict(c)
        row["subject"] = d["final_subject"]
        row["relation"] = d["final_relation"]
        row["object"] = d["final_object"]
        row["quote"] = d["final_quote"]
        if d["final_object"] != c.get("object"):
            # A retyped object is a new value: any canonical
            # key recorded for the original value no longer
            # applies (the canonical pass re-derives it).
            row.pop("canonical_object", None)
        row["adjudication"] = {
            "candidate_id": d["candidate_id"],
            "decision": d["decision"],
            "clause": d["clause"],
            "r5_remedy": d["r5_remedy"],
        }
        survivors.append(row)
    return decision_rows, survivors, total_cost


# ------------------------------------------------------------------
# Ship-gate audit: independent R5 verification of store-bound rows
# ------------------------------------------------------------------

def build_audit_prompt(row: dict, excerpt: str) -> str:
    return (
        AUDIT_INSTRUCTIONS + "\n\n"
        f"Triple: ({row.get('subject')} | {row.get('relation')} | "
        f"{row.get('object')})\n"
        f"Evidence quote: {row.get('quote')}\n"
        f"Excerpt:\n{excerpt}")


def parse_audit(text: str) -> dict:
    """Parse the auditor's single JSON object. Strict, like
    the adjudication parse: an unparseable audit is a stage
    failure, never a silent pass."""
    try:
        obj = json.loads(text)
    except Exception as e:
        raise RuntimeError(
            f"audit response is not valid JSON: {e}") from e
    if not isinstance(obj, dict) or obj.get("verdict") not in (
            "pass", "fail"):
        raise RuntimeError(
            "audit response is not an object with verdict "
            "pass/fail")
    return obj


def _audit_once(chat_fn, row: dict, excerpt: str,
                model=None, *,
                surface: Format2Surface | None = None):
    """One audit round over one row: the deterministic
    format-2 checks first (verbatim / naming / attestation
    — classified mechanically), then the independent judge
    audit for the semantic residue. Returns (ok,
    failure_class, verdict, cost); verdict is None when the
    deterministic checks already failed the row."""
    surface = _resolve_surface(surface)
    doc_subject = _is_doc_subject(row)
    cls = _pair_failure_class(
        row.get("quote") or "", row.get("subject") or "",
        row.get("relation") or "", row.get("object") or "",
        excerpt, doc_subject=doc_subject, surface=surface)
    if cls is not None:
        return False, cls, None, 0.0
    text_out, cost = chat_fn(build_audit_prompt(row, excerpt), model)
    verdict = parse_audit(text_out)
    if verdict["verdict"] == "pass":
        return True, None, verdict, cost
    return False, verdict.get("failure_class") or "other", \
        verdict, cost


def _validated_correction(verdict: dict | None, row: dict,
                          excerpt: str, *,
                          surface: Format2Surface | None = None) \
        -> dict | None:
    """The auditor's proposed correction, validated against
    the deterministic invariants before it may be re-audited:
    a correction that is itself quote-incomplete — including
    one whose relation builds no format-2 candidate
    (decision 3) — is not a retype, it is a second failure
    waiting to happen."""
    surface = _resolve_surface(surface)
    if not verdict:
        return None
    corr = verdict.get("corrected")
    if not isinstance(corr, dict):
        return None
    if not (corr.get("subject") and corr.get("relation")
            and corr.get("object") and corr.get("quote")):
        return None
    cls = _pair_failure_class(
        corr["quote"], corr["subject"], corr["relation"],
        corr["object"], excerpt,
        doc_subject=_is_doc_subject(row), surface=surface)
    if cls is not None:
        return None
    out = dict(row)
    out["subject"] = corr["subject"]
    out["relation"] = corr["relation"]
    out["object"] = corr["object"]
    out["quote"] = corr["quote"]
    if corr["object"] != row.get("object"):
        out.pop("canonical_object", None)
    return out


def audit_store_row(chat_fn, row: dict, text: str,
                    model=None, *,
                    surface: Format2Surface | None = None):
    """The ship gate for one store-bound row: audit, one
    retype on failure, one re-audit; a second failure
    excludes.

    The retype is the auditor's validated correction — the
    deterministic layer no longer extends quotes itself
    (stage-1 decision 4), so a row no correction repairs is
    excluded. Returns (outcome, shipped_row | None, record,
    total_cost): outcome is "shipped" (as audited),
    "shipped_retyped" (the retype passed re-audit), or
    "excluded". The record carries the full trail — both
    rounds' failure classes and the remedy applied — so the
    batch's accounting is reconstructible from
    verification_gate.jsonl alone."""
    surface = _resolve_surface(surface)
    excerpt = excerpt_for(text, row.get("quote") or "")
    record = {
        "doc_id": row.get("doc_id"),
        "subject": row.get("subject"),
        "relation": row.get("relation"),
        "object": row.get("object"),
        "quote": row.get("quote"),
        "surface_lang": surface.lang,
        "rounds": [],
    }
    ok, cls, verdict, cost = _audit_once(
        chat_fn, row, excerpt, model, surface=surface)
    total_cost: float | None = cost
    record["rounds"].append(
        {"round": 1, "result": "pass" if ok else "fail",
         "failure_class": cls})
    if ok:
        record["outcome"] = "shipped"
        return "shipped", row, record, total_cost
    # One retype: the auditor's validated correction. There
    # is no deterministic fallback remedy (decision 4).
    repaired = _validated_correction(verdict, row, excerpt,
                                     surface=surface)
    remedy = "retype_to_quote" if repaired is not None else None
    if repaired is None and verdict is None:
        # The deterministic check failed the row before the
        # auditor was consulted: the failure still earns its
        # one retype attempt, so ask the auditor for a
        # correction now. (If the auditor passes a row the
        # deterministic check failed, the invariant governs —
        # the pass is ignored and named in the record; only a
        # validated correction counts.)
        text_out, cost = chat_fn(build_audit_prompt(row, excerpt),
                                 model)
        total_cost = add_cost(total_cost, cost)
        verdict = parse_audit(text_out)
        if verdict["verdict"] == "pass":
            record["judge_pass_overridden"] = True
        repaired = _validated_correction(verdict, row, excerpt,
                                         surface=surface)
        if repaired is not None:
            remedy = "retype_to_quote"
    record["remedy"] = remedy
    if repaired is None:
        record["outcome"] = "excluded"
        record["excluded_class"] = cls
        return "excluded", None, record, total_cost
    ok2, cls2, _verdict2, cost2 = _audit_once(
        chat_fn, repaired, excerpt, model, surface=surface)
    total_cost = add_cost(total_cost, cost2)
    record["rounds"].append(
        {"round": 2, "result": "pass" if ok2 else "fail",
         "failure_class": cls2})
    if ok2:
        record["outcome"] = "shipped_retyped"
        record["shipped"] = {
            "subject": repaired.get("subject"),
            "relation": repaired.get("relation"),
            "object": repaired.get("object"),
            "quote": repaired.get("quote")}
        return "shipped_retyped", repaired, record, total_cost
    record["outcome"] = "excluded"
    record["excluded_class"] = cls2 or cls
    return "excluded", None, record, total_cost
