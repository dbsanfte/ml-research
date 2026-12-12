#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Directed switch-routing experiments. Sizes are bytes and rates are decimal GB/s.

These are synthetic concurrent phase bounds. No hardware or third-party modules
are needed. All demand and time checks use integers and rational arithmetic.
"""

from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import permutations
from typing import Iterable

GB = 10**9
Edge = tuple[int, int]
Flow = tuple[int, int, int]


@dataclass(frozen=True)
class Fabric:
    sw: tuple[str, ...]
    peer: frozenset[Edge]
    up: dict[str, int]  # per direction
    bar: dict[str, int]  # aggregate per switch
    rc: int = 96
    ddr: int = 80
    endpoint: int = 28  # per GPU, full duplex

    def __post_init__(self) -> None:
        if set(self.sw) != self.up.keys() or self.up.keys() != self.bar.keys():
            raise ValueError("each switch needs uplink and crossbar rates")
        if min(self.rc, self.ddr, self.endpoint, *self.up.values(), *self.bar.values()) <= 0:
            raise ValueError("rates must be positive")


@dataclass
class Phase:
    load: Counter[str]
    times: dict[str, Fraction]
    endpoint: Fraction

    @property
    def fabric(self) -> Fraction:
        return max(self.times.values())

    @property
    def seconds(self) -> Fraction:
        return max(self.fabric, self.endpoint)


def phase(f: Fabric, flows: Iterable[Flow]) -> Phase:
    """Sum live bytes on each cut before dividing by that cut's own capacity."""
    load: Counter[str] = Counter()
    endpoints: Counter[tuple[str, int]] = Counter()
    for u, v, size in flows:
        if u == v or not (0 <= u < len(f.sw) and 0 <= v < len(f.sw)) or size <= 0:
            raise ValueError("a flow needs distinct valid endpoints and positive bytes")
        a, b = f.sw[u], f.sw[v]
        direct = (u, v) in f.peer
        endpoints["tx", u] += size
        endpoints["rx", v] += size
        load["bar " + a] += size
        if direct and a == b:
            continue
        load["bar " + b] += size
        load["out " + a] += size
        load["in " + b] += size
        if direct:
            load["root"] += size
        else:
            load["root"] += 2 * size
            load["DDR"] += 2 * size

    rates = {"root": f.rc, "DDR": f.ddr}
    for s in f.up:
        rates["bar " + s] = f.bar[s]
        rates["out " + s] = rates["in " + s] = f.up[s]
    times = {cut: Fraction(load[cut], rate * GB) for cut, rate in rates.items()}
    endpoint = Fraction(max(endpoints.values(), default=0), f.endpoint * GB)
    return Phase(load, times, endpoint)


def ring(order: tuple[int, ...]) -> list[Edge]:
    return list(zip(order, order[1:] + order[:1]))


def show(label: str, f: Fabric, edges: Iterable[Edge]) -> Phase:
    result = phase(f, ((u, v, GB) for u, v in edges))
    d = result.load

    def ports(s: str) -> str:
        if s not in f.up:
            return "-"
        return "/".join(str(d[k + " " + s] // GB) for k in ("out", "in"))

    up = max(t for c, t in result.times.items() if c.startswith(("out ", "in ")))
    times = (up, result.times["root"], result.times["DDR"], result.fabric, result.seconds)
    print(f"{label:29} {ports('A'):>5} {ports('B'):>5} {d['root']//GB:5} {d['DDR']//GB:6}",
          *(f"{float(1000 * t):8.3f}" for t in times))
    return result


def check_enablement() -> None:
    """Check all single-edge additions to every directed matrix on a 2+1 fabric."""
    edges = list(permutations(range(3), 2))
    flows = [(u, v, (i + 1) * 1024) for i, (u, v) in enumerate(edges)]
    flows.append((0, 1, 4096))  # repeated edge with a different size
    results = {}
    for mask in range(1 << len(edges)):
        peer = frozenset(e for i, e in enumerate(edges) if mask & (1 << i))
        f = Fabric(("A", "A", "B"), peer, {"A": 28, "B": 14}, {"A": 112, "B": 80})
        results[peer] = phase(f, flows)
    for peer, before in results.items():
        for edge in set(edges) - peer:
            after = results[peer | {edge}]
            assert all(after.load[c] <= before.load[c] for c in before.times)
            assert after.fabric <= before.fabric


def check_split_schedules() -> None:
    """Compare the closed form with every directed schedule on a 2+2 clique."""
    edges = list(permutations(range(4), 2))
    f = Fabric(("A", "A", "B", "B"), frozenset(edges), {"A": 28, "B": 14},
               {"A": 112, "B": 80}, rc=20)
    for mask in range(1 << len(edges)):
        flows = [(u, v, GB) for i, (u, v) in enumerate(edges) if mask & (1 << i)]
        counts = Counter((f.sw[u], f.sw[v]) for u, v, _ in flows)
        p, q = counts["A", "B"], counts["B", "A"]
        expected = max(
            Fraction(counts["A", "A"] + p + q, f.bar["A"]),
            Fraction(counts["B", "B"] + p + q, f.bar["B"]),
            Fraction(max(p, q), min(f.up.values())),
            Fraction(p + q, f.rc),
        )
        assert phase(f, flows).fabric == expected


def main() -> None:
    all_pairs = frozenset(permutations(range(4), 2))
    local = Fabric(("A",) * 4, all_pairs, {"A": 28}, {"A": 112})
    split = Fabric(("A", "A", "B", "B"), all_pairs, {"A": 28, "B": 28},
                   {"A": 112, "B": 112})
    narrow = replace(split, up={"A": 14, "B": 14})
    grouped = ring((0, 1, 2, 3))
    alternating = ring((0, 2, 1, 3))
    print("1 GB per edge. A and B show outbound/inbound GB. Last five columns in ms.")
    print(f"{'Case':29} {'A':>5} {'B':>5} {'RC GB':>5} {'DDR GB':>6}",
          *(f"{k:>8}" for k in ("uplink", "root", "DDR", "fabric", "phase")))

    # (a) The descendant-only prediction for the only switch is zero either way.
    on = show("Gen4 x16 ring, P2P on", local, grouped)
    off = show("Gen4 x16 ring, ACS P2P off", replace(local, peer=frozenset()), grouped)
    assert on.load == {"bar A": 4 * GB}
    assert off.load["out A"] == off.load["in A"] == 4 * GB
    assert off.load["DDR"] == off.load["root"] == off.load["bar A"] == 8 * GB
    assert off.seconds == 4 * on.seconds == Fraction(4, 28)

    # (b) The same fully accessible graph under different placements and wire rates.
    clique = show("All-to-all local", local, all_pairs)
    dual = show("All-to-all split x16", split, all_pairs)
    x8 = show("All-to-all split x8", narrow, all_pairs)
    socket = show("All-to-all split UPI/xGMI", replace(split, rc=20), all_pairs)
    assert clique.seconds == Fraction(12, 112)
    assert dual.seconds == Fraction(4, 28) and x8.seconds == 2 * dual.seconds
    assert socket.seconds == Fraction(8, 20)
    for case in (dual, x8, socket):
        assert case.load["root"] == 8 * GB and case.load["DDR"] == 0
        for s in split.up:
            assert case.load["out " + s] == case.load["in " + s] == 4 * GB
            assert case.load["bar " + s] == 10 * GB
    grouped_ring = show("Ring AABB x16", split, grouped)
    alt_ring = show("Ring ABAB x16", split, alternating)
    paired = show("Two A to B pairs x8", narrow, [(0, 2), (1, 3)])
    assert alt_ring.seconds == 2 * grouped_ring.seconds == Fraction(2, 28)
    assert paired.seconds == Fraction(2, 14) and paired.load["in A"] == 0

    # (c) Only the four ordered within-vendor edges have direct peer access.
    vendor = ("CUDA", "CUDA", "ROCm", "ROCm")
    peers = frozenset((u, v) for u, v in all_pairs if vendor[u] == vendor[v])
    mixed = replace(local, peer=peers)
    mix = show("CUDA + ROCm all-to-all", mixed, all_pairs)
    slow_ddr = show("CUDA + ROCm DDR 40", replace(mixed, ddr=40), all_pairs)
    assert mix.load["out A"] == mix.load["in A"] == 8 * GB
    assert mix.load["DDR"] == mix.load["root"] == 16 * GB
    assert mix.load["bar A"] == 20 * GB
    assert mix.seconds == Fraction(8, 28) and slow_ddr.seconds == Fraction(16, 40)

    # (d) The reverse edge is direct. Both alternatives share a live 3 -> 0 bounce.
    partial = replace(local, peer=all_pairs - {(0, 2), (3, 0)})
    assert phase(partial, [(2, 0, GB)]).load["DDR"] == 0
    background = [(3, 0)]
    staged = show("Partial 0->2 + background", partial, background + [(0, 2)])
    via = show("Relay 0->1->2 + background", partial, background + [(0, 1), (1, 2)])
    assert staged.load["bar A"] == via.load["bar A"] == 4 * GB
    assert staged.load["DDR"] == 2 * via.load["DDR"] == 4 * GB
    assert via.load["out A"] == via.load["in A"] == GB
    assert staged.seconds == 2 * via.seconds == Fraction(2, 28)

    # Same payload, different switches. Sweep one uplink through the exact crossover.
    fast_host = replace(split, peer=all_pairs - {(0, 1)}, ddr=48)
    host = show("Host 0->1 DDR 48", fast_host, [(0, 1)])
    for rate in (14, 24, 28):
        f = replace(fast_host, up={"A": 28, "B": rate})
        peer = show(f"Peer 0->2 B uplink {rate}", f, [(0, 2)])
        detour = phase(replace(f, peer=frozenset()), [(0, 2, GB)])
        assert peer.load["out A"] == detour.load["out A"] == GB
        assert peer.load["in B"] == detour.load["in B"] == GB
        assert peer.load["DDR"] == 0 and detour.load["DDR"] == 2 * GB
        assert host.seconds == Fraction(1, 24) and peer.seconds == Fraction(1, rate)
        assert (peer.seconds > host.seconds) == (rate < 24)
        assert (peer.seconds < host.seconds) == (rate > 24)

    check_enablement()
    check_split_schedules()
    print("All checks passed, including 192 directed P2P enablements and 4096 split schedules.")


if __name__ == "__main__":
    main()
