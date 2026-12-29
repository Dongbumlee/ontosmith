"""Language surfaces, format 2: declared readings and routing.

Format 2 is the redesigned pack surface. Where format 1 typed a
token by the single class the legacy mechanism would consume,
a format-2 surface declares the data the reading model
(``pipeline/reading_model.py``) operates on:

- paradigm triples — (lemma, category, form, feature-bundle)
  rows; a form maps to *every* row declared for it, so a token's
  reading set holds all of its declared readings at once;
- affix-chain declarations for high-synthesis packs, expanded
  deterministically at load into the same reading sets;
- narrowing constraints, instances of the reading model's two
  admitted shapes and no other;
- construction and boundary declarations (typed data,
  consumed by the template core,
  ``pipeline/template_core.py``);
- clause templates: declared zone structures — families,
  zones with roles, subject zones and recovery modes,
  coordination markers — that the template core instantiates
  generically, plus the pack's concord collapse rule;
- quote pairs as declared pack data; and
- the ``routing`` declaration: whether a capitalized,
  non-quote-initial token counts as discriminator evidence for
  this pack (``capitalized_tokens: evidence``) or is excluded
  as proper-noun-shaped (``capitalized_tokens: excluded``).
  Every format-2 surface declares it — the validator refuses
  its absence — and the format-2 per-pair router below consumes
  it in place of any core-owned capitalization premise.

The router's failure direction is the adopted abstention: a
pair whose discriminator evidence is empty under the declared
rules, or that stays below the detection floors, abstains
(``RoutingOutcome.status == "abstained"``, no surface) instead
of falling back to the document language or the English
default. Format-1 surfaces are untouched by this module: they
load and route exactly as shipped, through
``pipeline/language_surface.py``.
"""
from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field

from . import language_surface as _ls
from .language_surface import DetectionData, DetectionOutcome
from .reading_model import (
    CATEGORIES,
    BundleIncompatibilityConstraint,
    Constraint,
    Reading,
    ZoneMembershipConstraint,
)

# ------------------------------------------------------------------
# Value types (the artefact's resolved form)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureVocabulary:
    """The pack's pinned feature vocabulary: a named source and
    version, and the feature -> declared values map its bundles
    may draw on. A bundle naming a feature or value outside
    this map is refused at load."""

    source: str
    version: str
    features: tuple[tuple[str, tuple[str, ...]], ...]

    def values(self, feature: str) -> tuple[str, ...] | None:
        for name, values in self.features:
            if name == feature:
                return values
        return None


@dataclass(frozen=True)
class ParadigmForm:
    form: str
    features: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Paradigm:
    lemma: str
    category: str
    forms: tuple[ParadigmForm, ...]


@dataclass(frozen=True)
class ChainMember:
    form: str
    features: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ChainSlot:
    id: str
    members: tuple[ChainMember, ...]


@dataclass(frozen=True)
class AffixChain:
    lemma: str
    category: str
    stem: str
    slots: tuple[ChainSlot, ...]


@dataclass(frozen=True)
class RoutingDeclaration:
    capitalized_tokens: str  # "evidence" | "excluded"


@dataclass(frozen=True)
class Construction:
    kind: str                      # "negator" | "paired" |
    # "denial" | "report" | "cancellation" | "modal" |
    # "passive_frame" | "directive"
    id: str
    construction: str | None = None  # negator entries
    zones: tuple[str, ...] = ()
    scope: str | None = None
    rescue_constituent: str | None = None
    hold_effect: bool | None = None
    carriers: tuple[str, ...] = ()   # paired entries; also a
    # negator entry realised by carrier forms jointly, a
    # denial entry realised by a carrier frame, and a
    # cancellation entry's cancelling frame (whose first
    # form is the negator form it cancels)
    scope_zones: tuple[str, ...] = ()
    lone_member: str | None = None
    lemma: str | None = None       # negator entries: the
    # carrier readings' lemma (the link from the declaration
    # to the tokens that carry it); denial and report
    # entries: the matrix predicate's lemma
    force: str | None = None       # negator entries:
    # "declarative" | "interrogative" — the construction's
    # force is declared, never inferred
    fires_after: str | None = None  # negator entries: the id
    # of the boundary declaration whose instance is this
    # construction's declared configuration
    unit: str | None = None        # denial entries: the unit
    # the denial is declared at ("sentence" — the only unit
    # the template core consumes)
    agent_governor: str | tuple[tuple[str, str], ...] \
        | None = None              # passive_frame entries:
    # the agent governor — the agent adposition's lemma
    # (adposition realisation, a string) or the agent
    # case/role bundle (feature realisation, a feature
    # bundle in the artefact, resolved to sorted pairs)
    accomplishment_form: str | None = None
    # directive entries: the carrier form in which the
    # lemma carries its accomplishment reading, on which
    # the claim does not fire ("finite_past" — the finite
    # past form asserts the complement was realised, so
    # the complement is the author's assertion after all);
    # absent, the claim fires on every carrier form


@dataclass(frozen=True)
class TemplateZone:
    id: str
    role: str
    position: int | None = None


@dataclass(frozen=True)
class CoordinationMarker:
    """One coordination marker of a template: the form that
    joins two clause segments, how it matches (a whole token
    or a suffix of one), and where it stands — opening the
    segment it introduces (a conjunction before its clause)
    or closing the segment it terminates (a connective
    ending on a verb-final clause's own predicate). A plain
    string in the artefact is the token-matched,
    segment-opening marker."""

    form: str
    match: str = "token"        # "token" | "suffix"
    position: str = "opens"     # "opens" | "closes"


@dataclass(frozen=True)
class Template:
    """One declared clause template: a named zone structure.
    The family groups templates for the audit sheet; the
    template core reads templates one by one and never
    branches on the family. Exactly one zone carries the
    ``predicate-anchor`` role; a ``predicate-remainder`` zone,
    when declared, collects the instance's non-finite
    predicate material on its side of the anchor."""

    id: str
    family: str
    zones: tuple[TemplateZone, ...]
    subject_zone: tuple[str, ...]
    subject_recovery: str | None = None
    coordination_markers: tuple[CoordinationMarker, ...] \
        | None = None

    def zone(self, zone_id: str) -> TemplateZone | None:
        for z in self.zones:
            if z.id == zone_id:
                return z
        return None

    def anchor_zone(self) -> TemplateZone:
        for z in self.zones:
            if z.role == "predicate-anchor":
                return z
        raise ValueError("template has no predicate-anchor "
                         "zone")  # the validator refuses it

    def remainder_zone(self) -> TemplateZone | None:
        for z in self.zones:
            if z.role == "predicate-remainder":
                return z
        return None


@dataclass(frozen=True)
class BoundaryDeclaration:
    id: str
    kind: str
    surface: str
    match: str                     # "token" | "suffix"
    effect: str | None = None      # "excluded", or None: the
    # span is a plain nested instance whose environment, if
    # any, is applied by a matrix-side construction (a
    # complementiser under a denial or report predicate)
    span: str = "follows"          # "follows" | "precedes":
    # where the span's material stands relative to the
    # marker — after it (a complementiser's clause) or
    # before it (an adnominal ending's clause, whose
    # material precedes the ending that closes it)
    marker_membership: str = "outside"  # "outside" |
    # "inside": whether the marker token belongs to the
    # nested instance it opens (inside: it is the span's own
    # first or last token — an adnominal ending IS its
    # clause's predicate) or to neither instance (outside:
    # the boundary signal only, the standing rule)
    requires: tuple[tuple[str, str], ...] = ()
    # A feature bundle the marker token must carry a
    # satisfying reading for, for the boundary to fire at
    # all: a suffix-matched ending is identified by the
    # reading that carries it, not by the string alone — a
    # noun token that merely ends in the ending's syllables
    # (a topic-marked subject ending in the adnominal
    # syllable) is not a clause boundary.


@dataclass(frozen=True)
class Format2Surface:
    lang: str
    pack_id: str
    pack_version: str
    artefact_sha256: str
    token_strategy: str
    feature_vocabulary: FeatureVocabulary
    paradigms: tuple[Paradigm, ...]
    affix_chains: tuple[AffixChain, ...]
    constraints: tuple[Constraint, ...]
    routing: RoutingDeclaration
    detection: DetectionData
    quote_pairs: tuple[tuple[str, str], ...]
    constructions: tuple[Construction, ...]
    boundary_declarations: tuple[BoundaryDeclaration, ...]
    readings_by_form: Mapping[str, frozenset[Reading]]
    templates: tuple[Template, ...] = ()
    concord: str = "none"
    closed_expansions: tuple[tuple[str, str], ...] = ()
    garbled_relations: tuple[str, ...] = ()
    token_material: tuple[str, ...] = ()
    bound_nominals: tuple[str, ...] = ()
    # Lemmas the pack declares bound nominals: nominals
    # that stand only inside a predicate complex and head
    # no argument. Whether a nominal is bound is a
    # lexical fact of the language, declared like every
    # other; a pack that declares none has no bound
    # nominals at naming.
    # Non-word segments the tokeniser keeps as tokens for
    # this pack (a question mark, where the pack declares
    # it: the carrier of interrogative force). Undeclared
    # punctuation is not token material.
    compat_jamo_map: tuple[_ls.JamoForms, ...] = ()
    # The compatibility-jamo patch (§1.5, kept): declared
    # source characters with their conjoining forms per
    # syllable role, composed positionally into real
    # syllables before comparison — a closed expansion
    # cannot express it, because one source character's
    # conjoining form depends on its position in the run.
    sentence_boundaries: str = ""
    # The sentence terminators this surface declares, as a
    # string of characters (the field name is borrowed from
    # the format-1 surface; the meaning is format 2's own,
    # stated at template_core._sentences). An undeclaring
    # surface gets the standing split rule unchanged.
    comma_signals: frozenset = frozenset({","})
    # The characters the clause machinery reads as boundary
    # signals (the comma's role), as data: the artefact's
    # declaration is the whole set. An undeclaring surface
    # gets the standing comma alone, so every signal site
    # reads exactly what it read before.
    substring_by_first: Mapping[str, tuple[str, ...]] = \
        field(default_factory=dict)
    substring_singletons: frozenset = frozenset()
    # The substring strategy's segmentation index, resolved
    # at load like the reading index: the declared form
    # inventory (reading-index forms, token material, the
    # comma signals) grouped by first character, longest
    # first, and
    # the one-character forms among them. Empty for word-run
    # surfaces, which never segment. Derived from
    # readings_by_form and token_material: a replace() that
    # changes either must rebuild this index (the loader is
    # the seat that builds it).


def apply_expansions_single_pass(
        expansions: tuple[tuple[str, str], ...],
        text: str) -> str:
    """The closed-expansion table applied in one pass:
    scanning left to right, the longest source matching at
    each position is replaced by its expansion and the
    replaced span is never rescanned; a character no source
    covers passes through unchanged. The table arrives in
    canonical order (longest source first, codepoint ties),
    so the first source in table order matching at a
    position is the longest one there. An identity entry
    therefore protects the span it covers — the sequential
    ``replace`` the word-run strategies use cannot promise
    that, because a later one-character entry rewrites
    inside an earlier replacement."""
    if not expansions:
        return text
    by_first: dict[str, list[tuple[str, str]]] = {}
    for source, expansion in expansions:
        by_first.setdefault(source[0], []).append(
            (source, expansion))
    out: list[str] = []
    i = 0
    while i < len(text):
        for source, expansion in by_first.get(text[i], ()):
            if text.startswith(source, i):
                out.append(expansion)
                i += len(source)
                break
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def readings_for_token(surface: Format2Surface,
                       token: str) -> frozenset[Reading]:
    """The reading set one token carries under this surface:
    every declared reading of its folded form. A token with no
    declared source has an empty set — it is unknown, not a
    wildcard."""
    folded = unicodedata.normalize("NFC", token).lower()
    if surface.token_strategy == _ls.SUBSTRING:
        # The substring strategy's folding is single-pass at
        # both application points (here and the token stream),
        # so an identity entry protects its span at lookup
        # exactly as it does in the stream.
        folded = apply_expansions_single_pass(
            surface.closed_expansions, folded)
    else:
        for source, expansion in surface.closed_expansions:
            folded = folded.replace(source, expansion)
    if surface.compat_jamo_map:
        folded = unicodedata.normalize(
            "NFC", _ls._jamo_compose(folded,
                                     surface.compat_jamo_map))
    return surface.readings_by_form.get(folded, frozenset())


# ------------------------------------------------------------------
# Artefact validation (fail-closed, structural)
# ------------------------------------------------------------------

_ARTEFACT_FIELDS = {
    "format", "lang", "token_strategy", "feature_vocabulary",
    "paradigms", "affix_chains", "constraints", "routing",
    "detection", "quote_pairs", "constructions",
    "boundary_declarations", "templates", "concord",
    "closed_expansions", "garbled_relations", "token_material",
    "bound_nominals",
    "compat_jamo_map",
    "sentence_boundaries",
    "comma_signals",
}

_REQUIRED_FIELDS = {
    "format", "lang", "token_strategy", "feature_vocabulary",
    "paradigms", "routing", "detection",
}

_ROUTING_VALUES = ("evidence", "excluded")
_CONSTRUCTION_TYPES = (
    "sentence", "constituent", "determiner", "affixal",
    "concord-member", "copula")
_CONSTRUCTION_SCOPES = ("predicate_complex", "constituent",
                        "head")
_CONSTRUCTION_FORCES = ("declarative", "interrogative")
_ZONE_ROLES = (
    "predicate-anchor", "predicate-remainder",
    "negator-carrier", "subject", "any-constituent",
    "arguments-and-scope", "extraposed")
_SUBJECT_RECOVERIES = ("agreement", "inheritance",
                       "discourse")
_CONCORD_RULES = ("none", "strict", "non-strict", "doubling")
_BOUNDARY_KINDS = (
    "conditional", "report", "interrogative",
    "complementiser", "quotative", "adnominal", "adverbial",
    "purpose")
_MARK_MODES = ("token", "suffix")
_SPAN_DIRECTIONS = ("follows", "precedes")
_MARKER_MEMBERSHIPS = ("outside", "inside")
_MARKER_POSITIONS = ("opens", "closes")


def _name(value, field: str, defects: list[str]) -> str | None:
    """A declared identifier (a lemma, a zone, a feature name):
    a non-empty string. Identifiers are not match surfaces, so
    no folded-form rule applies to them."""
    if not isinstance(value, str) or not value:
        defects.append(f"{field} must be a non-empty string")
        return None
    return value


def _folded_form(value, field: str, defects: list[str],
                 *, allow_empty: bool = False) -> str | None:
    """A declared surface form: stored folded, as the loader
    folds declared forms at load and lookup is by folded form —
    a form that is not folded would silently never be found."""
    if not isinstance(value, str) or (not value
                                      and not allow_empty):
        defects.append(f"{field} must be a non-empty string")
        return None
    if not _ls._folded(value):
        defects.append(
            f"{field} {value!r} is not in folded form "
            f"(NFC-composed, lower-folded); declared forms are "
            f"written folded, as lookup is by folded form")
        return None
    return value


def _vocabulary(data: dict, defects: list[str]) \
        -> dict[str, tuple[str, ...]] | None:
    raw = data.get("feature_vocabulary")
    if not isinstance(raw, dict):
        defects.append("feature_vocabulary must be an object")
        return None
    if not _ls._check_keys(
            raw, {"source", "version", "features"},
            {"source", "version", "features"},
            "feature_vocabulary", defects):
        return None
    _name(raw["source"], "feature_vocabulary.source", defects)
    _name(raw["version"], "feature_vocabulary.version", defects)
    features = raw["features"]
    if not isinstance(features, dict) or not features:
        defects.append(
            "feature_vocabulary.features must be a non-empty "
            "object of feature -> declared values")
        return None
    out: dict[str, tuple[str, ...]] = {}
    for name, values in features.items():
        if not isinstance(name, str) or not name:
            defects.append(
                "feature_vocabulary.features keys must be "
                "non-empty strings")
            continue
        if not isinstance(values, list) or not values or not all(
                isinstance(v, str) and v for v in values):
            defects.append(
                f"feature_vocabulary.features[{name!r}] must "
                f"be a non-empty list of value strings")
            continue
        if len(set(values)) != len(values):
            defects.append(
                f"feature_vocabulary.features[{name!r}] "
                f"declares a value twice")
            continue
        out[name] = tuple(values)
    return out


def _features(value, field: str, defects: list[str],
              vocab: dict[str, tuple[str, ...]] | None) \
        -> tuple[tuple[str, str], ...] | None:
    """One feature bundle: a partial map over the pack's
    declared vocabulary, single values only — a value that is
    not a single member of the feature's declared value set
    (a list, a disjunction) is refused."""
    if not isinstance(value, dict):
        defects.append(f"{field} must be an object")
        return None
    out = []
    for name, v in value.items():
        if not isinstance(name, str) or not name:
            defects.append(
                f"{field} keys must be non-empty strings")
            return None
        if not isinstance(v, str) or not v:
            defects.append(
                f"{field}[{name!r}] {v!r} is not a single "
                f"declared value (bundles carry single values "
                f"only; syncretism is multiple readings)")
            return None
        if vocab is not None:
            declared = vocab.get(name)
            if declared is None:
                defects.append(
                    f"{field} names feature {name!r}, which "
                    f"the pack's feature_vocabulary does not "
                    f"declare")
                return None
            if v not in declared:
                defects.append(
                    f"{field}[{name!r}] {v!r} is not a value "
                    f"the pack's feature_vocabulary declares "
                    f"for {name!r} {list(declared)}")
                return None
        out.append((name, v))
    return tuple(sorted(out))


def _validate_paradigms(value, defects: list[str],
                        vocab) -> None:
    entries = _ls._obj_list(value, "paradigms", defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"paradigms[{i}]"
        if not _ls._check_keys(e, {"lemma", "category", "forms"},
                               {"lemma", "category", "forms"},
                               f, defects):
            continue
        _name(e["lemma"], f"{f}.lemma", defects)
        if e["category"] not in CATEGORIES:
            defects.append(
                f"{f}.category {e['category']!r} is not a "
                f"category of the reading model "
                f"{list(CATEGORIES)}")
        forms = _ls._obj_list(e["forms"], f"{f}.forms", defects)
        if forms is None:
            continue
        if not forms:
            defects.append(f"{f}.forms must be non-empty")
        seen: set = set()
        for j, row in enumerate(forms):
            rf = f"{f}.forms[{j}]"
            if not _ls._check_keys(row, {"form", "features"},
                                   {"form", "features"},
                                   rf, defects):
                continue
            form = _folded_form(row["form"], f"{rf}.form",
                                defects)
            feats = _features(row["features"],
                              f"{rf}.features", defects, vocab)
            if form is not None and feats is not None:
                key = (form, feats)
                if key in seen:
                    defects.append(
                        f"{rf} duplicates an earlier row of "
                        f"this paradigm (same form and bundle)")
                seen.add(key)


def _validate_chains(value, defects: list[str], vocab) -> None:
    entries = _ls._obj_list(value, "affix_chains", defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"affix_chains[{i}]"
        if not _ls._check_keys(
                e, {"lemma", "category", "stem", "slots"},
                {"lemma", "category", "stem", "slots"},
                f, defects):
            continue
        _name(e["lemma"], f"{f}.lemma", defects)
        if e["category"] not in CATEGORIES:
            defects.append(
                f"{f}.category {e['category']!r} is not a "
                f"category of the reading model "
                f"{list(CATEGORIES)}")
        _folded_form(e["stem"], f"{f}.stem", defects)
        slots = _ls._obj_list(e["slots"], f"{f}.slots", defects)
        if slots is None:
            continue
        if not slots:
            defects.append(f"{f}.slots must be non-empty")
        slot_ids: set[str] = set()
        owned_features: set[str] = set()
        for j, slot in enumerate(slots):
            slot_features: set[str] = set()
            sf = f"{f}.slots[{j}]"
            if not _ls._check_keys(slot, {"id", "members"},
                                   {"id", "members"}, sf,
                                   defects):
                continue
            sid = _name(slot["id"], f"{sf}.id", defects)
            if sid is not None:
                if sid in slot_ids:
                    defects.append(
                        f"{sf}.id {sid!r} is declared twice "
                        f"in this chain")
                slot_ids.add(sid)
            members = _ls._obj_list(slot["members"],
                                    f"{sf}.members", defects)
            if members is None:
                continue
            if not members:
                defects.append(f"{sf}.members must be non-empty")
            for k, member in enumerate(members):
                mf = f"{sf}.members[{k}]"
                if not _ls._check_keys(
                        member, {"form", "features"},
                        {"form", "features"}, mf, defects):
                    continue
                # A chain member's form may be empty: that is
                # how a slot declares itself optional.
                _folded_form(member["form"], f"{mf}.form",
                             defects, allow_empty=True)
                feats = _features(member["features"],
                                  f"{mf}.features", defects,
                                  vocab)
                if feats is not None:
                    for name, _v in feats:
                        if name in owned_features:
                            defects.append(
                                f"{mf}.features names {name!r}, "
                                f"already contributed by an "
                                f"earlier slot of this chain; "
                                f"a chain feature is owned by "
                                f"exactly one slot")
                        slot_features.add(name)
            owned_features |= slot_features


def _validate_polarity_fields(e: dict, f: str,
                              defects: list[str]) -> None:
    relevant = e.get("polarity_relevant", False)
    if not isinstance(relevant, bool):
        defects.append(f"{f}.polarity_relevant must be a boolean")
        return
    for key in ("audit_ref", "minimal_pair"):
        if key in e:
            _name(e[key], f"{f}.{key}", defects)
    if relevant:
        # A polarity-relevant narrowing constraint ships only
        # with its provenance and its check: the audit-sheet
        # trace and the minimal pair the gate executes.
        for key in ("audit_ref", "minimal_pair"):
            if key not in e:
                defects.append(
                    f"{f} is polarity-relevant but declares "
                    f"no {key!r}: a polarity-relevant "
                    f"constraint traces to the pack's audit "
                    f"sheet and is covered by a minimal pair")


def _validate_constraints(value, defects: list[str],
                          vocab) -> None:
    entries = _ls._obj_list(value, "constraints", defects)
    if entries is None:
        return
    seen_ids: set[str] = set()
    for i, e in enumerate(entries):
        f = f"constraints[{i}]"
        shape = e.get("shape")
        if shape not in ("bundle_incompatibility",
                         "zone_membership"):
            defects.append(
                f"{f}.shape {shape!r} is not a constraint "
                f"shape the core admits "
                f"['bundle_incompatibility', 'zone_membership'] "
                f"— the shape inventory is closed")
            continue
        cid = _name(e.get("id"), f"{f}.id", defects)
        if cid is not None:
            if cid in seen_ids:
                defects.append(
                    f"{f}.id {cid!r} is declared twice")
            seen_ids.add(cid)
        _validate_polarity_fields(e, f, defects)
        if shape == "bundle_incompatibility":
            if not _ls._check_keys(
                    e, {"id", "shape", "zone", "mate_zone",
                        "features", "polarity_relevant",
                        "audit_ref", "minimal_pair"},
                    {"id", "shape", "zone", "mate_zone",
                     "features"}, f, defects):
                continue
            _name(e["zone"], f"{f}.zone", defects)
            _name(e["mate_zone"], f"{f}.mate_zone", defects)
            feats = e["features"]
            if not isinstance(feats, list) or not feats or not all(
                    isinstance(x, str) and x for x in feats):
                defects.append(
                    f"{f}.features must be a non-empty list "
                    f"of feature names")
            elif vocab is not None:
                for name in feats:
                    if name not in vocab:
                        defects.append(
                            f"{f}.features names {name!r}, "
                            f"which the pack's "
                            f"feature_vocabulary does not "
                            f"declare")
        else:  # zone_membership
            if not _ls._check_keys(
                    e, {"id", "shape", "zone", "categories",
                        "features", "polarity_relevant",
                        "audit_ref", "minimal_pair"},
                    {"id", "shape", "zone", "categories"},
                    f, defects):
                continue
            _name(e["zone"], f"{f}.zone", defects)
            cats = e["categories"]
            if not isinstance(cats, list) or not cats:
                defects.append(
                    f"{f}.categories must be a non-empty list")
            else:
                for c in cats:
                    if c not in CATEGORIES:
                        defects.append(
                            f"{f}.categories names {c!r}, "
                            f"not a category of the reading "
                            f"model {list(CATEGORIES)}")
            if "features" in e:
                _features(e["features"], f"{f}.features",
                          defects, vocab)


def _validate_routing(data: dict, defects: list[str]) -> None:
    if "routing" not in data:
        defects.append(
            "missing field 'routing': every format-2 surface "
            "declares its routing evidence — what counts as "
            "discriminator evidence is a pack fact, and the "
            "router owns no capitalization premise of its own")
        return
    raw = data["routing"]
    if not isinstance(raw, dict):
        defects.append("routing must be an object")
        return
    if not _ls._check_keys(raw, {"capitalized_tokens"},
                           {"capitalized_tokens"}, "routing",
                           defects):
        return
    if raw["capitalized_tokens"] not in _ROUTING_VALUES:
        defects.append(
            f"routing.capitalized_tokens "
            f"{raw['capitalized_tokens']!r} must be one of "
            f"{list(_ROUTING_VALUES)}")


def _validate_quote_pairs(value, defects: list[str]) -> None:
    entries = _ls._obj_list(value, "quote_pairs", defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"quote_pairs[{i}]"
        if not _ls._check_keys(e, {"open", "close"},
                               {"open", "close"}, f, defects):
            continue
        _folded_form(e["open"], f"{f}.open", defects)
        _folded_form(e["close"], f"{f}.close", defects)


def _validate_constructions(value, defects: list[str],
                            vocab) -> None:
    entries = _ls._obj_list(value, "constructions", defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"constructions[{i}]"
        kind = e.get("kind")
        if kind == "negator":
            if not _ls._check_keys(
                    e, {"kind", "id", "construction", "zones",
                        "scope", "rescue_constituent",
                        "hold_effect", "lemma", "carriers",
                        "force", "fires_after"},
                    {"kind", "id", "construction", "zones",
                     "scope"}, f, defects):
                continue
            _name(e["id"], f"{f}.id", defects)
            if e["construction"] not in _CONSTRUCTION_TYPES:
                defects.append(
                    f"{f}.construction "
                    f"{e['construction']!r} is not a negator "
                    f"construction type "
                    f"{list(_CONSTRUCTION_TYPES)}")
            zones = e["zones"]
            if not isinstance(zones, list) or not zones or not all(
                    isinstance(z, str) and z for z in zones):
                defects.append(
                    f"{f}.zones must be a non-empty list of "
                    f"zone names")
            if e["scope"] not in _CONSTRUCTION_SCOPES:
                defects.append(
                    f"{f}.scope {e['scope']!r} is not a scope "
                    f"the template core consumes "
                    f"{list(_CONSTRUCTION_SCOPES)} — scope is "
                    f"stated over zones in the core's own "
                    f"vocabulary, not in prose the mechanism "
                    f"cannot read")
            # The declaration must name its carrier: the
            # lemma of the readings that carry it, or the
            # carrier forms that jointly realise it. A
            # construction no token can carry is inert data.
            if "lemma" not in e and "carriers" not in e:
                defects.append(
                    f"{f} names no carrier: a negator "
                    f"construction declares 'lemma' (the "
                    f"carrier readings' lemma) or 'carriers' "
                    f"(the forms that jointly realise it)")
            if "lemma" in e:
                _name(e["lemma"], f"{f}.lemma", defects)
            if "carriers" in e:
                carriers = e["carriers"]
                if not isinstance(carriers, list) \
                        or not carriers:
                    defects.append(
                        f"{f}.carriers must be a non-empty "
                        f"list of carrier forms")
                else:
                    for c in carriers:
                        _folded_form(c, f"{f}.carriers",
                                     defects)
            if "force" in e and e["force"] \
                    not in _CONSTRUCTION_FORCES:
                defects.append(
                    f"{f}.force {e['force']!r} is not a "
                    f"construction force "
                    f"{list(_CONSTRUCTION_FORCES)}")
            if "fires_after" in e:
                _name(e["fires_after"], f"{f}.fires_after",
                      defects)
            if "rescue_constituent" in e:
                _folded_form(e["rescue_constituent"],
                             f"{f}.rescue_constituent", defects)
            if "hold_effect" in e and not isinstance(
                    e["hold_effect"], bool):
                defects.append(
                    f"{f}.hold_effect must be a boolean")
        elif kind == "paired":
            if not _ls._check_keys(
                    e, {"kind", "id", "carriers", "scope_zones",
                        "lone_member"},
                    {"kind", "id", "carriers", "scope_zones",
                     "lone_member"}, f, defects):
                continue
            _name(e["id"], f"{f}.id", defects)
            carriers = e["carriers"]
            if not isinstance(carriers, list) \
                    or len(carriers) != 2:
                defects.append(
                    f"{f}.carriers must be a pair of carrier "
                    f"forms (a paired construction has two "
                    f"carrier slots)")
            else:
                for c in carriers:
                    _folded_form(c, f"{f}.carriers", defects)
            zones = e["scope_zones"]
            if not isinstance(zones, list) or len(zones) != 2 \
                    or not all(isinstance(z, str) and z
                               for z in zones):
                defects.append(
                    f"{f}.scope_zones must be a pair of zone "
                    f"names (a paired construction negates two "
                    f"zones)")
            if e["lone_member"] != "possible":
                defects.append(
                    f"{f}.lone_member {e['lone_member']!r} "
                    f"must be 'possible': a lone carrier is a "
                    f"possible negation, never a fact")
        elif kind == "denial":
            if not _ls._check_keys(
                    e, {"kind", "id", "lemma", "carriers",
                        "unit"},
                    {"kind", "id", "unit"}, f, defects):
                continue
            _name(e["id"], f"{f}.id", defects)
            # A denial construction is a matrix template with
            # a complement slot (§3.4): its carrier is the
            # denial predicate's lemma, or a carrier frame
            # jointly realised in the matrix instance — one
            # of the two, never both, never neither.
            if ("lemma" in e) == ("carriers" in e):
                defects.append(
                    f"{f} names exactly one carrier: a "
                    f"denial construction declares 'lemma' "
                    f"(the denial predicate's lemma) or "
                    f"'carriers' (the frame forms that "
                    f"jointly realise it), not both and not "
                    f"neither")
            if "lemma" in e:
                _name(e["lemma"], f"{f}.lemma", defects)
            if "carriers" in e:
                carriers = e["carriers"]
                if not isinstance(carriers, list) \
                        or not carriers:
                    defects.append(
                        f"{f}.carriers must be a non-empty "
                        f"list of carrier forms")
                else:
                    for c in carriers:
                        _folded_form(c, f"{f}.carriers",
                                     defects)
            if e["unit"] != "sentence":
                defects.append(
                    f"{f}.unit {e['unit']!r} is not a unit "
                    f"the template core consumes "
                    f"['sentence'] — a denial is declared at "
                    f"the unit its complement is identified "
                    f"at")
        elif kind == "report":
            if not _ls._check_keys(
                    e, {"kind", "id", "lemma"},
                    {"kind", "id", "lemma"}, f, defects):
                continue
            _name(e["id"], f"{f}.id", defects)
            _name(e["lemma"], f"{f}.lemma", defects)
        elif kind == "directive":
            if not _ls._check_keys(
                    e, {"kind", "id", "lemma",
                        "accomplishment_form"},
                    {"kind", "id", "lemma"}, f, defects):
                continue
            _name(e["id"], f"{f}.id", defects)
            _name(e["lemma"], f"{f}.lemma", defects)
            # A directive construction (the directive
            # member of the §1.3 step-3 family) claims its
            # complementiser complement as report and
            # denial claims claim theirs: the complement is
            # presented as content to be realised, not
            # asserted. A lemma that also carries an
            # accomplishment reading declares the form
            # that carries it; on that form the claim does
            # not fire, because there the complement stands
            # as realised fact the author asserts.
            if "accomplishment_form" in e and e[
                    "accomplishment_form"] != "finite_past":
                defects.append(
                    f"{f}.accomplishment_form "
                    f"{e['accomplishment_form']!r} is not a "
                    f"form the template core reads "
                    f"['finite_past']")
        elif kind == "modal":
            if not _ls._check_keys(
                    e, {"kind", "id", "lemma", "zones"},
                    {"kind", "id", "lemma", "zones"},
                    f, defects):
                continue
            _name(e["id"], f"{f}.id", defects)
            _name(e["lemma"], f"{f}.lemma", defects)
            # A modal construction (§3.3) modalises the
            # predicate complex whose anchor carries its
            # lemma in one of its named zones: the zones
            # are the anchor zones the construction reads,
            # in the template vocabulary.
            zones = e["zones"]
            if not isinstance(zones, list) or not zones \
                    or not all(isinstance(z, str) and z
                               for z in zones):
                defects.append(
                    f"{f}.zones must be a non-empty list "
                    f"of zone names")
        elif kind == "cancellation":
            if not _ls._check_keys(
                    e, {"kind", "id", "carriers"},
                    {"kind", "id", "carriers"}, f, defects):
                continue
            _name(e["id"], f"{f}.id", defects)
            # A cancellation construction (§3.3) declares
            # the frame that cancels a negation: the carrier
            # forms stand contiguously in the scope, and the
            # first form is the negator form the frame
            # cancels.
            carriers = e["carriers"]
            if not isinstance(carriers, list) \
                    or len(carriers) < 2:
                defects.append(
                    f"{f}.carriers must be a list of at "
                    f"least two carrier forms: the negator "
                    f"form the frame cancels, then the forms "
                    f"that complete the frame")
            else:
                for c in carriers:
                    _folded_form(c, f"{f}.carriers", defects)
        elif kind == "passive_frame":
            if not _ls._check_keys(
                    e, {"kind", "id", "lemma", "agent_governor",
                        "zones"},
                    {"kind", "id", "lemma", "agent_governor",
                     "zones"}, f, defects):
                continue
            _name(e["id"], f"{f}.id", defects)
            _name(e["lemma"], f"{f}.lemma", defects)
            # A passive frame (§2.2) declares a voice
            # configuration of the predicate complex: the
            # passive auxiliary's lemma, the agent governor,
            # and the zones the configuration occupies. The
            # governor is the agent adposition's lemma in an
            # adposition-realising pack (a name), or the
            # agent case/role bundle in a feature-realising
            # pack (a feature bundle) — one of the two.
            governor = e["agent_governor"]
            if isinstance(governor, str):
                _name(governor, f"{f}.agent_governor",
                      defects)
            elif isinstance(governor, dict):
                _features(governor, f"{f}.agent_governor",
                          defects, vocab)
            else:
                defects.append(
                    f"{f}.agent_governor must be the agent "
                    f"adposition's lemma (a string) or the "
                    f"agent case/role bundle (an object)")
            zones = e["zones"]
            if not isinstance(zones, list) or len(zones) != 2 \
                    or not all(isinstance(z, str) and z
                               for z in zones):
                defects.append(
                    f"{f}.zones must be a pair of zone "
                    f"names: the anchor zone the auxiliary "
                    f"stands in, and the remainder zone the "
                    f"participle stands in")
        else:
            defects.append(
                f"{f}.kind {kind!r} is not a construction "
                f"kind the schema types "
                f"['negator', 'paired', 'denial', 'report', "
                f"'cancellation', 'modal', 'passive_frame']")


def _validate_boundaries(value, defects: list[str],
                         vocab) -> None:
    entries = _ls._obj_list(value, "boundary_declarations",
                            defects)
    if entries is None:
        return
    for i, e in enumerate(entries):
        f = f"boundary_declarations[{i}]"
        if not _ls._check_keys(
                e, {"id", "kind", "surface", "match", "effect",
                    "span", "marker_membership", "requires"},
                {"id", "kind", "surface", "match"},
                f, defects):
            continue
        _name(e["id"], f"{f}.id", defects)
        if e["kind"] not in _BOUNDARY_KINDS:
            defects.append(
                f"{f}.kind {e['kind']!r} is not a boundary "
                f"kind {list(_BOUNDARY_KINDS)}")
        _folded_form(e["surface"], f"{f}.surface", defects)
        if e["match"] not in _MARK_MODES:
            defects.append(
                f"{f}.match {e['match']!r} is not a match "
                f"mode {list(_MARK_MODES)}")
        if "effect" in e and e["effect"] != "excluded":
            defects.append(
                f"{f}.effect {e['effect']!r} must be "
                f"'excluded': an embedding environment "
                f"excludes its proposition from attestation. "
                f"A boundary with no environment of its own "
                f"declares no effect — its environment, if "
                f"any, is applied by a matrix-side "
                f"construction")
        if "span" in e and e["span"] not in _SPAN_DIRECTIONS:
            defects.append(
                f"{f}.span {e['span']!r} is not a span "
                f"direction {list(_SPAN_DIRECTIONS)}")
        if "marker_membership" in e \
                and e["marker_membership"] \
                not in _MARKER_MEMBERSHIPS:
            defects.append(
                f"{f}.marker_membership "
                f"{e['marker_membership']!r} is not a "
                f"membership {list(_MARKER_MEMBERSHIPS)}")
        if e["kind"] == "conditional" and (
                e.get("span", "follows") != "follows"
                or e.get("marker_membership", "outside")
                != "outside"):
            defects.append(
                f"{f} declares a span direction or marker "
                f"membership on a conditional boundary: the "
                f"amendment-1 ruling fixes the conditional's "
                f"span as the whole level and its marker as "
                f"the level's own token, so a direction or "
                f"membership declaration on it is "
                f"contradictory data")
        if "requires" in e:
            _features(e["requires"], f"{f}.requires",
                      defects, vocab)


def _validate_templates(value, defects: list[str]) -> None:
    entries = _ls._obj_list(value, "templates", defects)
    if entries is None:
        return
    seen_ids: set[str] = set()
    for i, e in enumerate(entries):
        f = f"templates[{i}]"
        if not _ls._check_keys(
                e, {"id", "family", "zones", "subject_zone",
                    "subject_recovery", "coordination"},
                {"id", "family", "zones", "subject_zone"},
                f, defects):
            continue
        tid = _name(e["id"], f"{f}.id", defects)
        if tid is not None:
            if tid in seen_ids:
                defects.append(
                    f"{f}.id {tid!r} is declared twice")
            seen_ids.add(tid)
        _name(e["family"], f"{f}.family", defects)
        zones = _ls._obj_list(e["zones"], f"{f}.zones",
                              defects)
        if zones is None:
            continue
        if not zones:
            defects.append(f"{f}.zones must be non-empty")
            continue
        zone_ids: list[str] = []
        anchors = 0
        remainders = 0
        for j, z in enumerate(zones):
            zf = f"{f}.zones[{j}]"
            if not _ls._check_keys(z, {"id", "role",
                                       "position"},
                                   {"id", "role"}, zf,
                                   defects):
                continue
            zid = _name(z["id"], f"{zf}.id", defects)
            if zid is not None:
                if zid in zone_ids:
                    defects.append(
                        f"{zf}.id {zid!r} is declared twice "
                        f"in this template")
                zone_ids.append(zid)
            if z["role"] not in _ZONE_ROLES:
                defects.append(
                    f"{zf}.role {z['role']!r} is not a zone "
                    f"role the template core consumes "
                    f"{list(_ZONE_ROLES)}")
            if z["role"] == "predicate-anchor":
                anchors += 1
            if z["role"] == "predicate-remainder":
                remainders += 1
            if "position" in z:
                if z["role"] != "predicate-anchor":
                    defects.append(
                        f"{zf}.position is declared on a "
                        f"zone that is not the predicate "
                        f"anchor; position is the anchor "
                        f"zone's constituent position")
                elif not isinstance(z["position"], int) \
                        or isinstance(z["position"], bool) \
                        or z["position"] < 1:
                    defects.append(
                        f"{zf}.position must be a positive "
                        f"integer (the anchor's constituent "
                        f"position, 1-based)")
        if anchors != 1:
            defects.append(
                f"{f} declares {anchors} predicate-anchor "
                f"zones; a template has exactly one")
        if remainders > 1:
            defects.append(
                f"{f} declares {remainders} "
                f"predicate-remainder zones; a template has "
                f"at most one")
        subject_zone = e["subject_zone"]
        if not isinstance(subject_zone, list) or not all(
                isinstance(z, str) and z for z in subject_zone):
            defects.append(
                f"{f}.subject_zone must be a list of zone "
                f"names")
        else:
            for zid in subject_zone:
                if zid not in zone_ids:
                    defects.append(
                        f"{f}.subject_zone names {zid!r}, "
                        f"which is not a zone of this "
                        f"template")
        if "subject_recovery" in e and e["subject_recovery"] \
                not in _SUBJECT_RECOVERIES:
            defects.append(
                f"{f}.subject_recovery "
                f"{e['subject_recovery']!r} is not a "
                f"recovery mode {list(_SUBJECT_RECOVERIES)}")
        if "coordination" in e:
            coord = e["coordination"]
            cf = f"{f}.coordination"
            if not isinstance(coord, dict) or not _ls._check_keys(
                    coord, {"markers"}, {"markers"}, cf,
                    defects):
                continue
            markers = coord["markers"]
            if not isinstance(markers, list):
                defects.append(
                    f"{cf}.markers must be a list of "
                    f"coordination markers (empty = "
                    f"asyndetic coordination)")
            else:
                for j, m in enumerate(markers):
                    mf = f"{cf}.markers[{j}]"
                    if isinstance(m, str):
                        if not m:
                            defects.append(
                                f"{mf} must be a non-empty "
                                f"marker form or a marker "
                                f"object")
                        else:
                            _folded_form(m, mf, defects)
                        continue
                    if not isinstance(m, dict) \
                            or not _ls._check_keys(
                                m, {"form", "match",
                                    "position"},
                                {"form"}, mf, defects):
                        continue
                    _folded_form(m["form"], f"{mf}.form",
                                 defects)
                    if "match" in m \
                            and m["match"] not in _MARK_MODES:
                        defects.append(
                            f"{mf}.match {m['match']!r} is "
                            f"not a match mode "
                            f"{list(_MARK_MODES)}")
                    if "position" in m and m["position"] \
                            not in _MARKER_POSITIONS:
                        defects.append(
                            f"{mf}.position "
                            f"{m['position']!r} is not a "
                            f"marker position "
                            f"{list(_MARKER_POSITIONS)}")


def validate_format2_surface(data) -> list[str]:
    """Structural validation of one format-2 surface artefact
    (the parsed JSON). Returns the defect list (empty = valid).

    Fail-closed, as the format-1 validator is: unknown fields
    are refused, required fields must be present and
    well-typed, declared forms are stored folded, bundles draw
    only on the pack's declared feature vocabulary with single
    values, constraint instances name only the two admitted
    shapes, and the ``routing`` declaration is required."""
    defects: list[str] = []
    if not isinstance(data, dict):
        return ["surface artefact is not a JSON object"]
    for k in data:
        if k not in _ARTEFACT_FIELDS:
            defects.append(f"unknown field {k!r}")
    for k in sorted(_REQUIRED_FIELDS):
        if k not in data:
            defects.append(f"missing field {k!r}")
    if any(d.startswith(("unknown field", "missing field"))
           for d in defects):
        return defects
    if data["format"] != 2:
        defects.append(
            f"format {data['format']!r} is not 2 (this loader "
            f"reads surface format 2)")
    _name(data["lang"], "lang", defects)
    strategy = data["token_strategy"]
    # ``substring`` is implemented for format 2 (the
    # segmentation contract in template_core); the format-1
    # loader keeps its own refusal, and no format-1 surface
    # is authorised by this acceptance.
    if strategy != _ls.SUBSTRING \
            and strategy not in _ls._KNOWN_STRATEGIES:
        defects.append(
            f"token_strategy {strategy!r} is not a strategy "
            f"the core implements "
            f"{[*list(_ls._KNOWN_STRATEGIES), _ls.SUBSTRING]}")
    vocab = _vocabulary(data, defects)
    _validate_routing(data, defects)
    _validate_paradigms(data["paradigms"], defects, vocab)
    if "affix_chains" in data:
        _validate_chains(data["affix_chains"], defects, vocab)
    if "constraints" in data:
        _validate_constraints(data["constraints"], defects,
                              vocab)
    if "detection" in data:
        _ls._validate_detection(data["detection"], defects)
    if "quote_pairs" in data:
        _validate_quote_pairs(data["quote_pairs"], defects)
    if "constructions" in data:
        _validate_constructions(data["constructions"], defects,
                                vocab)
    if "boundary_declarations" in data:
        _validate_boundaries(data["boundary_declarations"],
                             defects, vocab)
    if "templates" in data:
        _validate_templates(data["templates"], defects)
    if "concord" in data and data["concord"] not in _CONCORD_RULES:
        defects.append(
            f"concord {data['concord']!r} is not a collapse "
            f"rule {list(_CONCORD_RULES)}")
    if "sentence_boundaries" in data:
        sb = data["sentence_boundaries"]
        if not isinstance(sb, str) or not sb \
                or any(ch.isspace() for ch in sb):
            defects.append(
                "sentence_boundaries is not a non-empty "
                "string of terminator characters")
    if "comma_signals" in data:
        cs = data["comma_signals"]
        if not isinstance(cs, str) or not cs \
                or any(ch.isspace() for ch in cs):
            defects.append(
                "comma_signals is not a non-empty string "
                "of signal characters")
    for i, e in enumerate(data.get("closed_expansions") or []):
        if not isinstance(e, dict) \
                or set(e) != {"source", "expansion"} \
                or not isinstance(e.get("source"), str) \
                or not isinstance(e.get("expansion"), str) \
                or not e["source"] or not e["expansion"]:
            defects.append(
                f"closed_expansions[{i}] is not a "
                f"source/expansion pair")
    if "compat_jamo_map" in data:
        _ls._validate_jamo_map(data["compat_jamo_map"],
                               defects)
    if "garbled_relations" in data and (
            not isinstance(data["garbled_relations"], list)
            or not all(isinstance(g, str) and g
                       for g in data["garbled_relations"])):
        defects.append(
            "garbled_relations is not a list of forms")
    if "bound_nominals" in data and (
            not isinstance(data["bound_nominals"], list)
            or not all(isinstance(m, str) and m
                       for m in data["bound_nominals"])):
        defects.append(
            "bound_nominals is not a list of lemmas")
    if "token_material" in data and (
            not isinstance(data["token_material"], list)
            or not all(isinstance(m, str) and m
                       and not any(ch.isalnum() for ch in m)
                       for m in data["token_material"])):
        defects.append(
            "token_material is not a list of non-word "
            "segments (punctuation the tokeniser keeps as "
            "tokens); a word segment is already token "
            "material by the word rule")
    # A construction's declared configuration names the
    # boundary declaration that opens its instance; the id
    # must resolve.
    boundary_ids = {
        e.get("id") for e in data.get("boundary_declarations")
        or [] if isinstance(e, dict)}
    for i, e in enumerate(data.get("constructions") or []):
        if isinstance(e, dict) and "fires_after" in e \
                and e["fires_after"] not in boundary_ids:
            defects.append(
                f"constructions[{i}].fires_after "
                f"{e['fires_after']!r} names no declared "
                f"boundary declaration")
    return defects


# ------------------------------------------------------------------
# Resolution: artefact -> Format2Surface
# ------------------------------------------------------------------


def _constraint(e: dict) -> Constraint:
    common = {
        "id": e["id"],
        "polarity_relevant": e.get("polarity_relevant", False),
        "audit_ref": e.get("audit_ref"),
        "minimal_pair": e.get("minimal_pair"),
    }
    if e["shape"] == "bundle_incompatibility":
        return BundleIncompatibilityConstraint(
            zone=e["zone"], mate_zone=e["mate_zone"],
            features=tuple(e["features"]), **common)
    return ZoneMembershipConstraint(
        zone=e["zone"], categories=tuple(e["categories"]),
        features=tuple(sorted(
            (e.get("features") or {}).items())), **common)


def _reading_index(
        paradigms: tuple[Paradigm, ...],
        chains: tuple[AffixChain, ...]) \
        -> dict[str, frozenset[Reading]]:
    index: dict[str, set[Reading]] = {}

    def add(form: str, reading: Reading) -> None:
        index.setdefault(form, set()).add(reading)

    for paradigm in paradigms:
        for row in paradigm.forms:
            add(row.form, Reading(paradigm.lemma,
                                  paradigm.category, row.features))
    for chain in chains:
        # Load-time expansion: the stem joined to one member
        # of each slot, in slot order — every generated form
        # traces to declared chain members, and the resolved
        # index is the artefact the gate audits.
        partials: list[tuple[str, dict[str, str]]] = [
            (chain.stem, {})]
        for slot in chain.slots:
            expanded = []
            for form, feats in partials:
                for member in slot.members:
                    merged = dict(feats)
                    merged.update(dict(member.features))
                    expanded.append(
                        (form + member.form, merged))
            partials = expanded
        for form, feats in partials:
            add(form, Reading(chain.lemma, chain.category,
                              tuple(sorted(feats.items()))))
    return {form: frozenset(readings)
            for form, readings in index.items()}


def _substring_index(
        readings_by_form: Mapping[str, frozenset],
        token_material: tuple[str, ...],
        comma_signals: frozenset):
    """The substring strategy's segmentation index over the
    resolved form inventory: paradigm and affix-chain forms
    (the reading index's keys), the declared token material,
    and the declared comma signals — the boundary signals
    the token stream carries — grouped by first character,
    longest first with codepoint ties, plus the one-character
    forms (declared token characters are never droppable
    punctuation)."""
    forms = set(readings_by_form)
    forms.update(token_material)
    forms.update(comma_signals)
    by_first: dict[str, list[str]] = {}
    for form in forms:
        if form:
            by_first.setdefault(form[0], []).append(form)
    for first in by_first:
        by_first[first].sort(key=lambda f: (-len(f), f))
    return ({first: tuple(group)
             for first, group in by_first.items()},
            frozenset(f for f in forms if len(f) == 1))


def format2_surface_from_artefact(
        data, *, pack_id: str, pack_version: str,
        artefact_sha256: str) -> Format2Surface:
    """Resolve one parsed format-2 artefact to a
    ``Format2Surface``. Raises ValueError naming every defect
    when the artefact fails validation."""
    defects = validate_format2_surface(data)
    if defects:
        raise ValueError(
            "format-2 surface artefact fails validation: "
            + "; ".join(defects))
    vocab_raw = data["feature_vocabulary"]
    paradigms = tuple(
        Paradigm(
            lemma=e["lemma"], category=e["category"],
            forms=tuple(
                ParadigmForm(
                    form=row["form"],
                    features=tuple(sorted(
                        row["features"].items())))
                for row in e["forms"]))
        for e in data["paradigms"])
    chains = tuple(
        AffixChain(
            lemma=e["lemma"], category=e["category"],
            stem=e["stem"],
            slots=tuple(
                ChainSlot(
                    id=slot["id"],
                    members=tuple(
                        ChainMember(
                            form=m["form"],
                            features=tuple(sorted(
                                m["features"].items())))
                        for m in slot["members"]))
                for slot in e["slots"]))
        for e in data.get("affix_chains") or ())
    det = data["detection"]
    readings = _reading_index(paradigms, chains)
    token_material = tuple(data.get("token_material") or ())
    sub_by_first, sub_singletons = _substring_index(
        readings, token_material,
        frozenset(data.get("comma_signals") or ","))
    return Format2Surface(
        lang=data["lang"],
        pack_id=pack_id,
        pack_version=pack_version,
        artefact_sha256=artefact_sha256,
        token_strategy=data["token_strategy"],
        feature_vocabulary=FeatureVocabulary(
            source=vocab_raw["source"],
            version=vocab_raw["version"],
            features=tuple(
                (name, tuple(values)) for name, values
                in vocab_raw["features"].items())),
        paradigms=paradigms,
        affix_chains=chains,
        constraints=tuple(
            _constraint(e) for e in data.get("constraints")
            or ()),
        routing=RoutingDeclaration(
            capitalized_tokens=data["routing"]
            ["capitalized_tokens"]),
        detection=DetectionData(
            scripts=tuple(
                (s["range"][0], s["range"][1],
                 float(s["weight"]))
                for s in det["scripts"]),
            hint_words=tuple(det["hint_words"]),
            profiles=tuple(det["profiles"])),
        quote_pairs=tuple(
            (e["open"], e["close"])
            for e in data.get("quote_pairs") or ()),
        constructions=tuple(
            Construction(
                kind=e["kind"], id=e["id"],
                construction=e.get("construction"),
                zones=tuple(e.get("zones") or ()),
                scope=e.get("scope"),
                rescue_constituent=e.get("rescue_constituent"),
                hold_effect=e.get("hold_effect"),
                carriers=tuple(e.get("carriers") or ()),
                scope_zones=tuple(e.get("scope_zones") or ()),
                lone_member=e.get("lone_member"),
                lemma=e.get("lemma"),
                force=e.get("force"),
                fires_after=e.get("fires_after"),
                unit=e.get("unit"),
                agent_governor=(
                    tuple(sorted(
                        e["agent_governor"].items()))
                    if isinstance(e.get("agent_governor"),
                                  dict)
                    else e.get("agent_governor")),
                accomplishment_form=e.get(
                    "accomplishment_form"))
            for e in data.get("constructions") or ()),
        boundary_declarations=tuple(
            BoundaryDeclaration(
                id=e["id"], kind=e["kind"],
                surface=e["surface"], match=e["match"],
                effect=e.get("effect"),
                span=e.get("span", "follows"),
                marker_membership=e.get(
                    "marker_membership", "outside"),
                requires=tuple(sorted(
                    (e.get("requires") or {}).items())))
            for e in data.get("boundary_declarations") or ()),
        readings_by_form=readings,
        templates=tuple(
            Template(
                id=e["id"], family=e["family"],
                zones=tuple(
                    TemplateZone(
                        id=z["id"], role=z["role"],
                        position=z.get("position"))
                    for z in e["zones"]),
                subject_zone=tuple(e["subject_zone"]),
                subject_recovery=e.get("subject_recovery"),
                coordination_markers=(
                    tuple(
                        CoordinationMarker(form=m)
                        if isinstance(m, str) else
                        CoordinationMarker(
                            form=m["form"],
                            match=m.get("match", "token"),
                            position=m.get("position",
                                           "opens"))
                        for m in e["coordination"]["markers"])
                    if "coordination" in e else None))
            for e in data.get("templates") or ()),
        concord=data.get("concord", "none"),
        # Closed expansions apply in canonical order —
        # longest source first, ties broken by codepoint
        # order — so the declared order of the pairs in
        # the artefact carries no semantics.
        closed_expansions=tuple(sorted(
            ((e["source"], e["expansion"])
             for e in data.get("closed_expansions") or ()),
            key=lambda pair: (-len(pair[0]), pair[0]))),
        garbled_relations=tuple(
            data.get("garbled_relations") or ()),
        token_material=token_material,
        bound_nominals=tuple(
            data.get("bound_nominals") or ()),
        compat_jamo_map=tuple(
            _ls.JamoForms(source=e["source"],
                          choseong=e["choseong"],
                          jungseong=e["jungseong"],
                          jongseong=e["jongseong"])
            for e in data.get("compat_jamo_map") or ()),
        substring_by_first=sub_by_first,
        substring_singletons=sub_singletons,
        sentence_boundaries=data.get(
            "sentence_boundaries") or "",
        comma_signals=frozenset(
            data.get("comma_signals") or ","))


# ------------------------------------------------------------------
# The format-2 per-pair router (declared evidence + abstention)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class RoutingOutcome:
    """One format-2 routing decision. ``status`` is "routed"
    (``surface`` set) or "abstained" (``surface`` is None: the
    pair is not judged under any surface — the unknown verdict,
    never a fallback surface's verdict)."""

    status: str
    surface: Format2Surface | None
    reason: str
    evidence_languages: tuple[str, ...] = ()
    detection: DetectionOutcome | None = None


def _unique_chars_format2(
        surfaces: list[Format2Surface]) -> dict[str, frozenset[str]]:
    """The discriminator inventory of a format-2 candidate
    set: for each language, the characters attested for it
    alone — present in its script ranges, its profile
    trigrams, or its hint words, and in no other candidate's.
    Computed from the surfaces, never declared (the legacy
    scan's inventory, recomputed for format-2 surfaces)."""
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


def _discriminator_languages_format2(
        quote: str,
        surfaces: list[Format2Surface]) -> set[str]:
    """The discriminator evidence of one quote, under each
    candidate's declared routing rule. A token singles out a
    language when it is exactly one candidate's hint word or
    carries a character attested for exactly one candidate —
    the inventory computed from the surfaces, as in the legacy
    scan — but a capitalized, non-quote-initial token that is
    no candidate's hint word is evidence only for a candidate
    whose routing declaration counts capitalized tokens as
    evidence; for a candidate declaring them excluded, the
    token is proper-noun-shaped and carries no evidence for
    it. The core owns no capitalization rule of its own: the
    same token is evidence, or not, per pack declaration."""
    if len(surfaces) < 2:
        return set()
    hint_sets = {s.lang: set(s.detection.hint_words)
                 for s in surfaces}
    all_hints: set[str] = set()
    for hs in hint_sets.values():
        all_hints |= hs
    by_lang = {s.lang: s for s in surfaces}
    unique_chars = _unique_chars_format2(surfaces)
    folded = unicodedata.normalize("NFC", quote)
    found: set[str] = set()
    first = True
    for seg in _ls._uax29_segments(folded):
        if not _ls._is_word_segment(seg):
            continue
        if not any(ch.isalpha() for ch in seg):
            continue  # numerals/units single out nobody
        is_first = first
        first = False
        low = seg.lower()
        proper_shaped = not is_first and seg[:1].isupper() \
            and low not in all_hints
        singled: set[str] = set()
        for lang, hs in hint_sets.items():
            if low in hs and all(
                    low not in hint_sets[o]
                    for o in hint_sets if o != lang):
                singled.add(lang)
        for ch in seg:
            if not ch.isalpha():
                continue
            for lang, chars in unique_chars.items():
                if ch in chars:
                    singled.add(lang)
        for lang in singled:
            if proper_shaped and by_lang[lang].routing \
                    .capitalized_tokens == "excluded":
                continue
            found.add(lang)
    return found


def route_pair_format2(
        quote: str, doc_lang: str,
        surfaces: dict[str, Format2Surface]) -> RoutingOutcome:
    """The format-2 surface one (relation, quote) pair is
    judged under — or the abstention. In order:

    1. the quote's own script, when it is dominant and
       disjoint (the script class of detection);
    2. the discriminator evidence, consumed under each
       candidate's declared routing rule: exactly one singled
       language decides;
    3. the quote's own detection, when it clears the floors;

    and otherwise the pair **abstains**: a below-floor pair,
    and a quote whose discriminator evidence is empty under
    its candidates' declared rules, returns the unknown
    verdict instead of falling back to the document language
    or the English default. ``doc_lang`` is accepted for
    signature parity with the legacy router and is
    deliberately not a fallback here."""
    if not surfaces:
        return RoutingOutcome("abstained", None, "no_surfaces")
    if len(surfaces) == 1:
        only = next(iter(surfaces.values()))
        return RoutingOutcome("routed", only, "single_surface")
    candidates = list(surfaces.values())
    folded = unicodedata.normalize("NFC", quote)
    scores, svol = _ls._script_scores(folded, candidates)
    top = max(scores.values()) if scores else 0.0
    if top > 0:
        leaders = [s for s in candidates
                   if scores[s.lang] == top]
        if len(leaders) == 1:
            lead = leaders[0]
            others = [s for s in candidates if s is not lead]
            if any(o.detection.scripts for o in others) \
                    and all(not _ls._ranges_overlap(lead, o)
                            for o in others) \
                    and svol >= _ls._MIN_SCRIPT_VOLUME \
                    and top / svol >= _ls._SCRIPT_SHARE_FLOOR:
                return RoutingOutcome("routed", lead, "script")
    singled = _discriminator_languages_format2(quote, candidates)
    if len(singled) == 1:
        lang = next(iter(singled))
        return RoutingOutcome("routed", surfaces[lang],
                              "discriminator", (lang,))
    outcome = _ls.detect_language(quote, candidates)
    if not outcome.defaulted and outcome.lang in surfaces:
        return RoutingOutcome(
            "routed", surfaces[outcome.lang], "detection",
            tuple(sorted(singled)), outcome)
    reason = "empty_evidence" if not singled else "below_floor"
    return RoutingOutcome("abstained", None, reason,
                          tuple(sorted(singled)), outcome)
