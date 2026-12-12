"""Batch 26, Track 84. Exact PCIe cut bounds on synthetic fabrics, in bytes and seconds."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations, product

B = Q(64 * 2**20)  # 64 MiB
GTS = {1: Q(5, 2), 2: Q(5), 3: Q(8), 4: Q(16), 5: Q(32)}


def wire(gen, lanes):
    """One direction, in bytes/s before packet overhead."""
    assert lanes > 0
    encoding = Q(8, 10) if gen <= 2 else Q(128, 130)
    return lanes * GTS[gen] * 10**9 * encoding / 8


def check_encoding():
    rates = [wire(g, 16) / 10**9 for g in GTS]
    assert rates == [4, 8, Q(1024, 65), Q(2048, 65), Q(4096, 65)]
    assert Q(8, 10) < Q(128, 130) < 1
    widths = (1, 2, 4, 8, 16)
    for g, h in product(GTS, repeat=2):
        for w in widths:
            assert (wire(g, w) < wire(h, w)) == (GTS[g] < GTS[h])
    for g in GTS:
        for m, n in product(widths, repeat=2):
            assert (wire(g, m) < wire(g, n)) == (m < n)
    print("Gen1-5 x16 (GB/s per direction)  " + "  ".join(f"{float(r):.6f}" for r in rates))


def prefixes(path):
    return [path[:i] for i in range(1, len(path) + 1)]


def reverse(flows):
    return [(dst, src, size) for src, dst, size in reversed(flows)]


def crossing(flows, inside):
    """Direct evaluation of the membership definition, independent of route traversal."""
    out = sum(size for src, dst, size in flows if src in inside and dst not in inside)
    inc = sum(size for src, dst, size in flows if src not in inside and dst in inside)
    return out, inc


@dataclass
class Fabric:
    # Each path lists child ports from the host root. A prefix identifies a unique link.
    paths: dict[str, tuple[str, ...]]
    rates: dict[tuple[str, ...], Q]

    def __post_init__(self):
        assert set(self.rates) == {b for path in self.paths.values() for b in prefixes(path)}
        assert all(rate > 0 for rate in self.rates.values())

    def bottlenecks(self, devices):
        """Walk from the GPU up and replace the retained link only on a strict drop."""
        selected = set()
        for gpu in devices:
            path = self.paths[gpu]
            best = path
            for bridge in reversed(prefixes(path)[:-1]):
                if self.rates[bridge] < self.rates[best]:
                    best = bridge
            selected.add(best)
        return selected

    def loads(self, flows):
        # Walk only the links below the lowest common ancestor.
        result = {b: [Q(0), Q(0)] for b in self.rates}
        for src, dst, size in flows:
            assert size >= 0
            up, down = prefixes(self.paths[src]), prefixes(self.paths[dst])
            common = 0
            for a, b in zip(up, down):
                if a != b:
                    break
                common += 1
            for b in up[common:]:
                result[b][0] += size
            for b in down[common:]:
                result[b][1] += size
        return {b: tuple(pair) for b, pair in result.items()}

    def time(self, loads, cuts=None):
        if cuts is None:
            cuts = self.rates
        return max((max(loads[b]) / self.rates[b] for b in cuts), default=Q(0))

    def worst_pair(self, flows):
        return max(self.time(self.loads([edge])) for edge in flows)


def uniform(paths, rate):
    return Fabric(paths, {b: rate for path in paths.values() for b in prefixes(path)})


def check_bounds(fabric, first, second):
    """Check capacity feasibility, dominance, scaling and parallel composition."""
    flows = first + second
    loads = fabric.loads(flows)
    left, right = fabric.loads(first), fabric.loads(second)
    for b, pair in loads.items():
        inside = {e for e, path in fabric.paths.items() if path[:len(b)] == b}
        assert pair == crossing(flows, inside)
        assert pair == tuple(x + y for x, y in zip(left[b], right[b]))
        if all((x in inside) == (y in inside) for x, y, _ in flows):
            assert pair == (0, 0)
    t = fabric.time(loads)
    for trial in (0, t / 2, t, t + 1):
        feasible = all(d <= trial * fabric.rates[b] for b, pair in loads.items() for d in pair)
        assert feasible == (t <= trial)
    for n in range(len(loads) + 1):
        for subset in combinations(loads, n):
            assert fabric.time(loads, subset) <= t
    for a in (0, Q(1, 3), 1, Q(7, 2)):
        assert fabric.time(fabric.loads([(x, y, a * z) for x, y, z in flows])) == a * t
    larger = [(x, y, z + i) for i, (x, y, z) in enumerate(flows, 1)]
    assert t <= fabric.time(fabric.loads(larger))
    t1, t2 = fabric.time(left), fabric.time(right)
    assert max(t1, t2) <= t <= t1 + t2
    duplex = fabric.loads(first + reverse(first))
    assert all(duplex[b] == (sum(pair),) * 2 for b, pair in left.items())


def report(label, isolated, full):
    print(f"{label:31} {float(1000*isolated):9.6f} -> {float(1000*full):9.6f} ms"
          f"  ({float(full/isolated):g}x)")


def check_sleds():
    c = wire(4, 16)
    for p in range(1, 9):
        gpus = [f"cuda{i}" for i in range(p)]
        sled = uniform({"cpu0": (), **{g: ("sw", g) for g in gpus}}, c)
        uploads = [(g, "cpu0", B) for g in gpus]
        loads = sled.loads(uploads)
        selected = sled.bottlenecks(gpus)
        assert selected == {sled.paths[g] for g in gpus} and ("sw",) not in selected
        assert loads[("sw",)] == (p * B, 0)
        old, full = sled.time(loads, selected), sled.time(loads)
        assert old == B / c and full == p * old
        assert sled.time(sled.loads(uploads + reverse(uploads))) == full
        if p == 4:
            check_bounds(sled, [], [])
            check_bounds(sled, uploads[:2], uploads[2:])
            check_bounds(sled, uploads, reverse(uploads))
            local = [(gpus[i], gpus[(i + 1) % p], B) for i in range(p)]
            assert sled.loads(local)[("sw",)] == (0, 0)
            assert sled.time(sled.loads(local)) == B / c
            report("4 GPUs to host / endpoint cuts", old, full)


def check_dual_switch():
    c = wire(4, 16)
    a, b = [f"a{i}" for i in range(2)], [f"b{i}" for i in range(2)]
    box = uniform({g: (g[0], g) for g in a + b}, c)
    flows = [(x, y, B) for x, y in zip(a, b)]
    check_bounds(box, flows[:1], flows[1:])
    loads = box.loads(flows)
    old, full = box.worst_pair(flows), box.time(loads)
    assert loads[("a",)] == (2 * B, 0) and loads[("b",)] == (0, 2 * B)
    assert box.time(loads, box.bottlenecks(a + b)) == old == B / c
    assert full == 2 * old == box.time(box.loads(flows + reverse(flows)))
    local = [(a[0], a[1], B), (b[0], b[1], B)]
    check_bounds(box, local[:1], local[1:])
    assert box.loads(local)[("a",)] == box.loads(local)[("b",)] == (0, 0)
    report("2+2 switches / worst pair", old, full)


def check_staging():
    c = wire(4, 16)
    for p, q in product(range(1, 5), repeat=2):
        cuda = [f"cuda{i}" for i in range(p)]
        rocm = [f"rocm{i}" for i in range(q)]
        sled = uniform({"cpu0": (), **{g: ("sw", g) for g in cuda + rocm}}, c)
        uploads = [(g, "cpu0", B) for g in cuda + rocm]
        staged = uploads + reverse(uploads)
        loads = sled.loads(staged)
        leg, full = sled.worst_pair(uploads), sled.time(loads)
        assert loads[("sw",)] == ((p + q) * B,) * 2
        assert leg == B / c and leg < full == (p + q) * leg
        assert (full > 2 * leg) == (p + q > 2)
        if p == q == 2:
            # One-way CUDA -> RAM -> ROCm, then include the reciprocal exchange.
            outgoing = uploads[:p] + reverse(uploads[p:])
            check_bounds(sled, outgoing, reverse(outgoing))
            assert sled.time(sled.loads(outgoing)) == 2 * leg
            assert sled.loads(outgoing + reverse(outgoing)) == loads
            report("2 CUDA + 2 ROCm / staged pair", 2 * leg, full)


def check_mi50_chain():
    wide, narrow = wire(3, 16), wire(3, 8)
    mid = ("rc0", "x8")
    switch = mid + ("sw",)
    gpus = ["mi50a", "mi50b"]
    paths = {"cpu0": (), "cpu1": ("numa1",), **{g: switch + (g,) for g in gpus}}
    rates = {b: wide for path in paths.values() for b in prefixes(path)}
    rates[mid] = narrow
    rates[("numa1",)] = Q(32 * 10**9)  # separate modeled host link
    fabric = Fabric(paths, rates)
    selected = fabric.bottlenecks(gpus)
    assert selected == {mid}
    uploads = [(gpus[0], "cpu0", B), (gpus[1], "cpu1", B)]
    check_bounds(fabric, uploads, [("cpu1", gpus[0], 3 * B)])
    loads = fabric.loads(uploads)
    assert loads[("numa1",)] == (0, B)
    assert loads[mid] == loads[switch] == loads[("rc0",)] == (2 * B, 0)
    assert fabric.time(loads) == fabric.time(loads, selected) == 2 * B / narrow
    local = fabric.loads([(gpus[0], gpus[1], B)])
    assert fabric.time(local, selected) == 0 and fabric.time(local) == B / wide
    report("MI50 Gen3 x16 -> x8 / one GPU", B / wide, fabric.worst_pair(uploads))


def check_collectives():
    cuts = 0
    for p in range(2, 9):
        ranks = range(p)
        ring = [(i, (i + 1) % p, B / p) for _ in range(2 * (p - 1)) for i in ranks]
        sweep = [(i, j, B / p) for i, j in product(ranks, repeat=2)]
        tree = [(i, (i - 1) // 2, B) for i in range(1, p)]
        for k in range(1, p):
            for members in combinations(ranks, k):
                inside = set(members)
                cuts += 1
                one = crossing(sweep, inside)
                push = crossing(sweep + reverse(sweep), inside)
                assert one == (k * (p - k) * B / p,) * 2
                assert push == (sum(one),) * 2
                assert (one[0] > B) == (p < k * (p - k))
                assert (push[0] > B) == (p < 2 * k * (p - k))

                # A noncontiguous placement has one directed exit per run.
                runs = sum((i + 1) % p not in inside for i in inside)
                around = crossing(ring, inside)
                assert around == (runs * 2 * (p - 1) * B / p,) * 2
                if members == tuple(range(k)):
                    assert runs == 1 and (around[0] > B) == (p > 2)

                edges = sum((x in inside) != (y in inside) for x, y, _ in tree)
                reduce_broadcast = crossing(tree + reverse(tree), inside)
                assert reduce_broadcast == (edges * B,) * 2
                assert (reduce_broadcast[0] > B) == (edges > 1)
                if p == 4 and members == (0, 1):
                    factors = [around[0], reduce_broadcast[0], one[0], push[0]]
                    print("2+2 cut (B each way)  ring / tree / one sweep / PeerPush  "
                          + " / ".join(f"{float(v/B):g}" for v in factors))

    bit_cuts = 0
    for n in range(1, 6):
        p = 2**n
        halving = [(i, i ^ (1 << r), B / 2**(r + 1)) for r in range(n) for i in range(p)]
        for r in range(n):
            inside = {i for i in range(p) if i & (1 << r)}
            assert len(inside) == p // 2
            volume = crossing(halving + reverse(halving), inside)
            assert volume == (p * B / 2**(r + 1),) * 2
            assert (volume[0] > B) == (r + 1 < n)
            bit_cuts += 1
    print(f"PASS  Fabric bounds, {cuts} rank cuts and {bit_cuts} halving-doubling bit cuts")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the exact arithmetic checks")
    check_encoding()
    print("64 MiB per transfer              baseline -> tree floor")
    check_sleds()
    check_dual_switch()
    check_staging()
    check_mi50_chain()
    check_collectives()


if __name__ == "__main__":
    main()
