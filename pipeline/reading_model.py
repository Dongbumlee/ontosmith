"""The format-2 reading model: ambiguity sets of readings.

A token in the redesigned mechanism carries a *reading set* —
every (lemma, category, feature-bundle) reading the declared
pack data yields for its surface form — instead of the single
grammatical class the legacy mechanism consumed. Rules consume
reading sets through exactly three test forms (REQUIRED,
EXCLUDED, EXHAUSTED), and readings are removed only by licensed
narrowing: subtractive steps, each licensed by a declared
constraint instance of one of the two mechanically checkable
shapes the design admits —

1. feature-bundle incompatibility between readings co-present
   in one zone (a reading is removed when no reading of a
   stated zone-mate is bundle-compatible with it), and
2. template zone-membership (a reading is removed when it is
   incompatible with the zone's declared membership).

There is no third shape. A language fact neither shape can
express licenses no narrowing; the ambiguity stands and the
verdict layer maps it to refusal.

Narrowing is a single closure, not a procedure whose order an
implementation may choose: every admitted constraint's firing
condition is absence-based or constant, both preserved under
further removal, so iterating the constraints to a fixed point
reaches the same final sets in any application order.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

#: The closed category set a reading may carry, aligned to UD
#: UPOS where the mapping is honest. A pack declares only the
#: categories its data supports; the set itself is core-owned.
CATEGORIES = (
    "VERB", "AUX", "NOUN", "PROPN", "ADJ", "DET", "ADV", "ADP",
    "CCONJ", "SCONJ", "PART", "PRON", "NUM",
)

#: The two mechanically checkable constraint shapes. A declared
#: constraint naming any other shape is refused at load.
CONSTRAINT_SHAPES = ("bundle_incompatibility", "zone_membership")


@dataclass(frozen=True)
class Reading:
    """One reading of a token: a lemma, a category, and a
    partial feature bundle. The bundle asserts only the
    features the declared data knows; a feature it does not
    mention is unasserted, not false. Bundle values are single
    values only — syncretism is multiple readings, never a
    disjunctive value inside one bundle."""

    lemma: str
    category: str
    features: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "features", tuple(sorted(self.features)))

    @property
    def bundle(self) -> Mapping[str, str]:
        return MappingProxyType(dict(self.features))

    def satisfies(self, constraint: Mapping[str, str]) -> bool:
        """True when this reading asserts every feature of the
        constraint with the same value. An unasserted feature
        does not satisfy a constraint that names it."""
        bundle = self.bundle
        return all(bundle.get(name) == value
                   for name, value in constraint.items())

    def compatible(self, other: Reading,
                     features: tuple[str, ...]) -> bool:
        """Bundle compatibility over the named features: two
        readings conflict only where both assert the feature
        with different values. An unasserted feature on either
        side is compatible with anything."""
        mine, theirs = self.bundle, other.bundle
        return all(
            mine.get(name) is None or theirs.get(name) is None
            or mine[name] == theirs[name]
            for name in features)


# ------------------------------------------------------------------
# The three test forms — the mechanism's only set primitives
# ------------------------------------------------------------------


def required(readings: frozenset[Reading],
             constraint: Mapping[str, str]) -> bool:
    """REQUIRED(F): the set contains at least one reading
    satisfying F."""
    return any(r.satisfies(constraint) for r in readings)


def excluded(readings: frozenset[Reading],
             constraint: Mapping[str, str]) -> bool:
    """EXCLUDED(F): the set contains no reading satisfying F."""
    return not any(r.satisfies(constraint) for r in readings)


def exhausted(readings: frozenset[Reading],
              constraint: Mapping[str, str]) -> bool:
    """EXHAUSTED(F): every reading in the (non-empty) set
    satisfies F. The empty set satisfies nothing — an unknown
    token forces no conclusion."""
    return bool(readings) and all(
        r.satisfies(constraint) for r in readings)


def forced(readings: frozenset[Reading],
           constraint: Mapping[str, str]) -> bool:
    """Attestation-grade forcing: the conclusion the constraint
    states holds under every surviving reading. This is the
    EXHAUSTED form under its verdict-layer name — a conclusion
    that holds only for some surviving reading is ambiguity,
    not attestation."""
    return exhausted(readings, constraint)


# ------------------------------------------------------------------
# Declared narrowing constraints (the closed shape set)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class BundleIncompatibilityConstraint:
    """Shape 1: a reading of a token in ``zone`` is removed
    when no reading of a zone-mate (a token of ``mate_zone``;
    when the zones coincide, of another token of the same
    zone) is bundle-compatible with it over ``features``."""

    id: str
    zone: str
    mate_zone: str
    features: tuple[str, ...]
    polarity_relevant: bool = False
    audit_ref: str | None = None
    minimal_pair: str | None = None
    shape: str = field(default="bundle_incompatibility",
                       init=False)


@dataclass(frozen=True)
class ZoneMembershipConstraint:
    """Shape 2: a reading of a token in ``zone`` is removed
    when it is incompatible with the zone's declared
    membership — its category outside ``categories``, or its
    bundle failing the membership ``features``."""

    id: str
    zone: str
    categories: tuple[str, ...]
    features: tuple[tuple[str, str], ...] = ()
    polarity_relevant: bool = False
    audit_ref: str | None = None
    minimal_pair: str | None = None
    shape: str = field(default="zone_membership", init=False)

    def admits(self, reading: Reading) -> bool:
        if reading.category not in self.categories:
            return False
        return reading.satisfies(dict(self.features))


Constraint = BundleIncompatibilityConstraint | ZoneMembershipConstraint

#: A zone is a list of tokens; each token carries its reading
#: set. Zones are the unit narrowing operates over.
Zone = list[frozenset[Reading]]


@dataclass(frozen=True)
class NarrowingStep:
    """One licensed removal, cited in the derivation exactly
    as the legacy mechanism's verdicts cite their operations:
    the constraint instance that licensed it, and the reading
    it removed."""

    constraint_id: str
    zone: str
    token_index: int
    reading: Reading


@dataclass(frozen=True)
class NarrowingResult:
    zones: dict[str, Zone]
    steps: tuple[NarrowingStep, ...]


def _apply_membership(
        constraint: ZoneMembershipConstraint,
        zones: dict[str, list[set[Reading]]],
        steps: list[NarrowingStep]) -> bool:
    tokens = zones.get(constraint.zone)
    if tokens is None:
        return False
    changed = False
    for index, readings in enumerate(tokens):
        removed = {r for r in readings if not constraint.admits(r)}
        if removed:
            readings -= removed
            changed = True
            steps.extend(
                NarrowingStep(constraint.id, constraint.zone,
                              index, r)
                for r in sorted(removed, key=repr))
    return changed


def _apply_incompatibility(
        constraint: BundleIncompatibilityConstraint,
        zones: dict[str, list[set[Reading]]],
        steps: list[NarrowingStep]) -> bool:
    tokens = zones.get(constraint.zone)
    mates = zones.get(constraint.mate_zone)
    if tokens is None or mates is None:
        return False
    # Snapshot semantics: this constraint's removals are all
    # judged against the sets as they stood when it fired, so
    # no removal inside one application can license another.
    snapshot = [frozenset(t) for t in tokens]
    mate_snapshot = [frozenset(t) for t in mates]
    changed = False
    for index, readings in enumerate(snapshot):
        if not any(
                constraint.mate_zone != constraint.zone
                or mate_index != index
                for mate_index in range(len(mate_snapshot))):
            # A token is not its own zone-mate: with no
            # other token to be a mate, there is nothing
            # for a reading to be incompatible with, and
            # incompatibility with nothing removes nothing.
            continue
        removed = set()
        for reading in readings:
            supported = False
            for mate_index, mate_readings in enumerate(
                    mate_snapshot):
                if constraint.mate_zone == constraint.zone \
                        and mate_index == index:
                    continue  # a token is not its own zone-mate
                if any(reading.compatible(m, constraint.features)
                       for m in mate_readings):
                    supported = True
                    break
            if not supported:
                removed.add(reading)
        if removed:
            tokens[index] -= removed
            changed = True
            steps.extend(
                NarrowingStep(constraint.id, constraint.zone,
                              index, r)
                for r in sorted(removed, key=repr))
    return changed


def narrow_reading_zones(
        zones: dict[str, Zone],
        constraints: tuple[Constraint, ...]) -> NarrowingResult:
    """The unique closure of the initial reading sets under
    the admitted constraints. Constraints are applied in
    passes until a full pass removes nothing; because every
    firing condition is absence-based or constant, the fixed
    point reached is the same for any constraint order — the
    closure-conformance fixtures pin exactly that."""
    work: dict[str, list[set[Reading]]] = {
        name: [set(readings) for readings in tokens]
        for name, tokens in zones.items()}
    steps: list[NarrowingStep] = []
    while True:
        changed = False
        for constraint in constraints:
            if isinstance(constraint, ZoneMembershipConstraint):
                changed |= _apply_membership(constraint, work, steps)
            elif isinstance(constraint,
                            BundleIncompatibilityConstraint):
                changed |= _apply_incompatibility(
                    constraint, work, steps)
            else:  # pragma: no cover - the validator refuses
                # any other shape before a surface resolves.
                raise TypeError(
                    f"unadmitted constraint shape "
                    f"{constraint.shape!r}")
        if not changed:
            break
    return NarrowingResult(
        zones={name: [frozenset(t) for t in tokens]
               for name, tokens in work.items()},
        steps=tuple(steps))
