#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batch 26, Track 87. Synthetic planner measurements and exact boundary tests."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations
from math import factorial
from random import Random
from typing import Optional, Tuple, Union


Number = Union[float, Fraction]
SEED = 2687
TRIALS = 100_000
ETA = Fraction(1, 200)
DELTA = 2 * ETA / (1 - ETA)


@dataclass(frozen=True)
class Plan:
    name: str  # Stable ID in ascending lexical order.
    truth: Number
    estimate: Number
    quality: int  # Ascending rank of ObservedPeerGroupQuality.
    interval: Optional[Tuple[Number, Number]] = None
    hints: int = 0
    endpoints: int = 2
    identities: int = 0
    config: int = 0

    @property
    def key(self):
        return (self.hints, -self.endpoints, self.quality, -self.identities, -self.config)

    @property
    def bounds(self):
        return self.interval if self.interval is not None else (self.estimate, self.estimate)


def measured(name, truth, estimate, quality, eta):
    """Invert the two relative error inequalities to get a covering interval."""
    bounds = (estimate / (1 + eta), estimate / (1 - eta))
    assert bounds[0] <= truth <= bounds[1]
    return Plan(name, truth, estimate, quality, bounds)


def better_finalist(a, b):
    if a.key != b.key:
        return a.key > b.key
    if a.estimate != b.estimate:
        return a.estimate < b.estimate
    return a.name < b.name


def select_exact(plans):
    """Original fold, retaining the first incumbent on a complete tie."""
    best = None
    for c in plans:
        if best is None or c.estimate < best.estimate or (
            c.estimate == best.estimate and c.key > best.key
        ):
            best = c
    return best


def prefer_eps(eps, a, b):
    if a.estimate + eps < b.estimate:
        return a
    if b.estimate + eps < a.estimate:
        return b
    return a if a.key > b.key else b


def select_eps(plans, eps):
    best = None
    for c in plans:
        best = c if best is None else prefer_eps(eps, c, best)
    return best


def select_frontier(plans, delta=None):
    """Two passes over a reusable sequence. None selects the interval rule."""
    if not plans:
        return None
    if delta is None:
        limit = min(c.bounds[1] for c in plans)
        finalists = (c for c in plans if c.bounds[0] <= limit)
    else:
        if delta < 0:
            raise ValueError("negative tolerance")
        limit = (1 + delta) * min(c.estimate for c in plans)
        finalists = (c for c in plans if c.estimate <= limit)
    best = None
    for c in finalists:
        if best is None or better_finalist(c, best):
            best = c
    assert best is not None
    return best


def monte_carlo():
    rng = Random(SEED)
    eta, delta = float(ETA), float(DELTA)
    ties = 0
    inversions = Counter()
    for _ in range(TRIALS):
        same = measured("same-switch", 1.0, 1 + rng.uniform(-eta, eta), 2, eta)
        cross = measured("cross-switch", 1.0, 1 + rng.uniform(-eta, eta), 1, eta)
        plans = (same, cross)
        ties += same.estimate == cross.estimate
        exact = select_exact(plans)
        assert select_frontier(plans, 0) is exact
        inversions["exact"] += exact is cross
        inversions["relative"] += select_frontier(plans, delta) is cross
        inversions["interval"] += select_frontier(plans) is cross
    print(f"TP2 uniform +/-{eta:.2%}, seed {SEED}, {TRIALS} trials, {ties} exact ties")
    for rule in ("exact", "relative", "interval"):
        n = inversions[rule]
        print(f"  {rule:8} inversions {n:6d}/{TRIALS} ({n / TRIALS:.3%})")
    assert 0.49 < inversions["exact"] / TRIALS < 0.51
    assert inversions["relative"] == inversions["interval"] == 0


def permutation_test():
    # With eta = 1/3 the recovery budget is 1. Both frontiers include the
    # closed boundary at estimate 8. X exceeds it despite its stronger key.
    eta = Fraction(1, 3)
    triple = [measured(name, 6, t, q, eta) for name, t, q in
              (("A", 8, 3), ("B", 6, 2), ("C", 4, 1))]
    a, b, c = triple
    assert prefer_eps(3, a, b) is a
    assert prefer_eps(3, b, c) is b
    assert prefer_eps(3, c, a) is c
    five = [measured(name, 6, t, q, eta) for name, t, q in
            (("P", 7, 3), ("Q", 7, 3), ("R", 8, 3), ("S", 4, 1))]
    five.append(measured("X", 9, 9, 4, eta))

    print("\norder  exact  eps=3  relative  interval")
    for plans, target in ((triple, "A"), (five, "P")):
        counts = [Counter() for _ in range(4)]
        for order in permutations(plans):
            exact = select_exact(order)
            assert select_frontier(order, 0) is exact
            winners = (exact, select_eps(order, 3),
                       select_frontier(order, 1), select_frontier(order))
            for counter, winner in zip(counts, winners):
                counter[winner.name] += 1
            if plans is triple:
                print("".join(p.name for p in order), *(f"{w.name:>7}" for w in winners))
        total = factorial(len(plans))
        assert counts[2] == counts[3] == {target: total}
        if plans is triple:
            assert counts[1] == {"A": 2, "B": 2, "C": 2}
        for label, result in zip(("exact", "eps", "relative", "interval"), counts):
            print(f"  {total:3} orders  {label:8} {dict(sorted(result.items()))}")
        print(f"  Both frontiers return {target} in {total}/{total} orders (100%).")


def boundary_test():
    # The original fold has no final canonical ID comparison.
    a, b = Plan("A", 1, 1, 1), Plan("B", 1, 1, 1)
    assert select_exact((b, a)) is b
    for order in permutations((a, b)):
        assert select_frontier(order, 0) is a
        assert select_frontier(order) is a

    # Same truth, worst opposite errors. Even a tiny cut below delta fails.
    good = measured("clique", 1, 1 + ETA, 2, ETA)
    bad = measured("split", 1, 1 - ETA, 1, ETA)
    for order in permutations((good, bad)):
        assert select_frontier(order, DELTA) is good
        assert select_frontier(order, DELTA - Fraction(1, 10**9)) is bad
        assert select_frontier(order) is good
    print(f"\nRecovery threshold {DELTA} ({float(DELTA):.8%}), inversion at delta - 1e-9")

    # Worst legal readings at the optimum and the last eligible estimate.
    fast = measured("fast", 1, 1 + ETA, 1, ETA)
    cutoff = (1 + DELTA) * fast.estimate
    slow = measured("slow", cutoff / (1 - ETA), cutoff, 2, ETA)
    factor = (1 + DELTA) * (1 + ETA) / (1 - ETA)
    for order in permutations((fast, slow)):
        winner = select_frontier(order, DELTA)
        ratio = winner.truth / min(c.truth for c in order)
        assert winner is slow and ratio == factor
    print(f"Relative worst ratio {ratio} = bound {factor} ({float(ratio):.9f}x)")

    # Touching intervals put the winner at the top of the second interval.
    d = Fraction(1, 100)
    fast = Plan("fast", 1, 1, 1, (1, 1 + d))
    slow = Plan("slow", 1 + 2 * d, 1 + 2 * d, 2, (1 + d, 1 + 2 * d))
    for order in permutations((fast, slow)):
        winner = select_frontier(order)
        min_upper = min(c.bounds[1] for c in order)
        max_width = max(c.bounds[1] - c.bounds[0] for c in order)
        gap = winner.truth - min(c.truth for c in order)
        assert winner is slow and winner.truth == min_upper + max_width
        assert gap == 2 * max_width
    print(f"Interval worst time {winner.truth} = min U {min_upper} + width {max_width}")
    print(f"Interval additive regret {gap} = 2 * max width")


if __name__ == "__main__":
    monte_carlo()
    permutation_test()
    boundary_test()
