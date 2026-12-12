#!/usr/bin/env python3
"""Batch 26, Track 85. Exact heterogeneous pipeline search and transfer checks.

Run with Python 3.10+ and the standard library. All planner times are integer
microseconds. Inputs are scenarios, not measurements. The pinned heuristic is
reconstructed from the supplied description, with rounding specified below.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, permutations, product
from random import Random


@dataclass(frozen=True)
class Device:
    name: str
    backend: str
    memory: int  # observed MiB
    reserved: int  # other resident buffers including KV and scratch, MiB
    prefill: int  # per layer and full chunk
    decode: int  # per layer and token
    fixed_pf: int = 0
    fixed_dec: int = 0


@dataclass(frozen=True)
class Request:
    layers: int
    chunks: int
    gen: int
    layer_mib: int
    tail_mib: int = 0  # MTP and output weights on the last device
    tail_pf: int = 0
    tail_dec: int = 0
    hop_us: int = 0  # per boundary per chunk or token

    def __post_init__(self):
        if min(self.layers, self.chunks, self.layer_mib) < 1 or min(
            self.gen, self.tail_mib, self.tail_pf, self.tail_dec, self.hop_us
        ) < 0:
            raise ValueError("invalid workload")

    def overhead(self, k):
        return self.hop_us * (k - 1) * (self.chunks + self.gen)


@dataclass(frozen=True)
class Stage:
    device: Device
    cap: int
    fixed_pf: int
    fixed_dec: int

    def times(self, count):
        return (self.device.prefill * count + self.fixed_pf,
                self.device.decode * count + self.fixed_dec)


def stages(order, q):
    """Bind fixed memory and time to the actual tail after choosing the order."""
    if len(order) < 2 or len({d.name for d in order}) != len(order):
        raise ValueError("expected at least two distinct devices")
    result = []
    for i, d in enumerate(order):
        if min(d.memory, d.prefill, d.decode) < 1 or min(d.reserved, d.fixed_pf, d.fixed_dec) < 0:
            raise ValueError("invalid device")
        last = i == len(order) - 1
        available = d.memory - d.reserved - (q.tail_mib if last else 0)
        result.append(Stage(d, available // q.layer_mib,
                            d.fixed_pf + (q.tail_pf if last else 0),
                            d.fixed_dec + (q.tail_dec if last else 0)))
    return tuple(result)


def feasible(chain, q, counts):
    return (len(chain) == len(counts) and sum(counts) == q.layers
            and all(1 <= x <= s.cap for s, x in zip(chain, counts)))


@dataclass(frozen=True, order=True)
class Plan:
    us: int
    counts: tuple[int, ...]


def score(chain, q, counts):
    if not feasible(chain, q, counts):
        raise ValueError("inadmissible split")
    pf, dec = zip(*(s.times(x) for s, x in zip(chain, counts)))
    return Plan(sum(pf) + (q.chunks - 1) * max(pf) + q.gen * sum(dec)
                + q.overhead(len(chain)), counts)


def optimal_partition(chain, q):
    """Exact DP for one ordered topology. Return None on failed admission.

    For each assigned layer total and current prefill peak, store the least
    additive cost and its lexicographically first split. A smaller peak with
    no worse (cost, split) dominates for every possible suffix.
    """
    if q.layers < len(chain) or any(s.cap < 1 for s in chain):
        return None
    remaining = sum(s.cap for s in chain)
    if remaining < q.layers:
        return None
    states = {0: {0: (0, ())}}
    for i, s in enumerate(chain):
        remaining -= s.cap
        rest = len(chain) - i - 1
        next_states = {}
        for used, row in states.items():
            lo = max(1, q.layers - used - remaining)
            hi = min(s.cap, q.layers - used - rest)
            for x in range(lo, hi + 1):
                pf, dec = s.times(x)
                price = pf + q.gen * dec
                dest = next_states.setdefault(used + x, {})
                for peak, (cost, split) in row.items():
                    new_peak = max(peak, pf)
                    candidate = (cost + price, split + (x,))
                    if new_peak not in dest or candidate < dest[new_peak]:
                        dest[new_peak] = candidate
        for row in next_states.values():
            best = None
            for peak in sorted(row):
                if best is None or row[peak] < best:
                    best = row[peak]
                else:
                    del row[peak]
        states = next_states
    result = min(Plan(cost + (q.chunks - 1) * peak + q.overhead(len(chain)), split)
                 for peak, (cost, split) in states[q.layers].items())
    assert result == score(chain, q, result.counts)
    return result


def weighted(layers, weights):
    """Positive quotas. Correct the largest exact deficit/excess, ties by index."""
    if layers < len(weights) or min(weights) <= 0:
        raise ValueError("invalid quota")
    total = sum(weights)
    numerators = [layers * w for w in weights]
    counts = [max(1, a // total) for a in numerators]
    while sum(counts) != layers:
        step = 1 if sum(counts) < layers else -1
        choices = (i for i, x in enumerate(counts) if x + step >= 1)
        pick = max(choices, key=lambda i: step * (numerators[i] - counts[i] * total))
        counts[pick] += step
    return tuple(counts)


def automatic_pipeline_layer_partitions(chain, q):
    """Model automaticPipelineLayerPartitions at ff587b6073.

    Keep raw and tail-adjusted memory proposals. Model the adjustment by
    subtracting fixed tail MiB from its weight. Only mixed two-stage orders
    get the seven eighths. Apply hard caps after generating candidates.
    """
    if q.layers < len(chain) or any(s.cap < 1 for s in chain):
        return set()
    memory = [s.device.memory for s in chain]
    proposals = {weighted(q.layers, memory)}
    memory[-1] -= q.tail_mib
    proposals.add(weighted(q.layers, memory))
    if len(chain) == 2 and chain[0].device.backend != chain[1].device.backend:
        proposals.update(weighted(q.layers, (i, 8 - i)) for i in range(1, 8))
    return {x for x in proposals if feasible(chain, q, x)}


def heuristic(chain, q):
    return min((score(chain, q, x) for x in automatic_pipeline_layer_partitions(chain, q)),
               default=None)


def best_order(rig, q, k, partitioner):
    """One device per stage. Unconstrained baseline calls this with k=2 only."""
    plans = []
    for order in permutations(rig, k):
        plan = partitioner(stages(order, q), q)
        if plan is not None:
            plans.append((plan.us, tuple(d.name for d in order), plan.counts))
    return min(plans, default=None)


def completion(times, chunks):
    """Independent event recurrence, usable for both full chunks and stripes."""
    free = [0] * len(times)
    for _ in range(chunks):
        ready = 0
        for i, t in enumerate(times):
            ready = max(ready, free[i]) + t
            free[i] = ready
    return free[-1]


def exhaustive(chain, q):
    """Independent oracle over positive compositions on small instances."""
    best = None
    for cuts in combinations(range(1, q.layers), len(chain) - 1):
        points = (0,) + cuts + (q.layers,)
        counts = tuple(b - a for a, b in zip(points, points[1:]))
        if not feasible(chain, q, counts):
            continue
        pf, dec = zip(*(s.times(x) for s, x in zip(chain, counts)))
        plan = Plan(completion(pf, q.chunks) + q.gen * sum(dec) + q.overhead(len(chain)), counts)
        if best is None or plan < best:
            best = plan
    return best


def check_dp():
    rng = Random(8526)
    checked = admitted = 0
    for k in (2, 3, 4):
        for _ in range(120):
            rig = tuple(Device(str(i), str(i), rng.randint(2, 9), rng.randint(0, 1),
                               rng.randint(1, 5), rng.randint(1, 5),
                               rng.randrange(4), rng.randrange(4)) for i in range(k))
            q = Request(rng.randint(k - 1, 14), rng.randint(1, 9), rng.randrange(12),
                        1, rng.randrange(3), rng.randrange(7), rng.randrange(7), rng.randrange(5))
            chain = stages(rig, q)
            exact = optimal_partition(chain, q)
            assert exact == exhaustive(chain, q), (chain, q, exact)
            baseline = heuristic(chain, q)
            if baseline:
                assert exact and exact.us <= baseline.us
            checked += 1
            admitted += exact is not None
    # Equal slopes, one chunk and no generation make all splits tie.
    twins = (Device("a", "CUDA", 8, 0, 1, 1), Device("b", "CUDA", 8, 0, 1, 1))
    q = Request(8, 1, 0, 1)
    assert optimal_partition(stages(twins, q), q) == Plan(8, (1, 7))
    assert automatic_pipeline_layer_partitions(stages(twins, q), q) == {(4, 4)}
    # Tail consumes 3 layers of capacity and 2 extra time units per chunk.
    q = Request(8, 5, 3, 1, 3, 2, 4)
    chain = stages(twins, q)
    assert chain[-1].cap == 5 and optimal_partition(chain, q) == Plan(66, (5, 3))
    print(f"DP vs exhaustive recurrence: {checked} random cases "
          f"({admitted} feasible, {checked - admitted} rejected), tie and MTP checks passed")


def counterexamples():
    # Identical slopes for the first chunk and one decode step. Divide by two
    # to isolate decode latency. 512 MiB per layer for the two memory examples.
    q = Request(48, 1, 1, 512)
    for cap, slow, exact, opt in ((40, 10, 120, (40, 8)), (46, 12, 70, (46, 2))):
        gpu = Device("G", "CUDA", 24576, 24576 - cap * 512, 1, 1)
        cpu = Device("H", "CPU", 131072, 0, slow, slow)
        chain = stages((gpu, cpu), q)
        assert optimal_partition(chain, q) == Plan(2 * exact, opt)
        if cap == 40:
            baseline = score(chain, q, weighted(48, [gpu.memory, cpu.memory]))
            assert baseline == Plan(816, (8, 40))
            assert F(baseline.us, 2 * exact) == F(17, 5)
            # The eighth ladder partially rescues this memory-only failure.
            assert heuristic(chain, q) == Plan(312, (36, 12))
        else:
            baseline = heuristic(chain, q)
            assert baseline == Plan(228, (42, 6))
            assert F(baseline.us, 2 * exact) > F(8, 5)
        print(f"cap {cap}: {baseline.counts} -> {opt}, "
              f"decode {baseline.us // 2} -> {exact} ({baseline.us / (2 * exact):.3f}x)")
    tiers = (Device("G", "CUDA", 24, 0, 1, 1), Device("R", "ROCm", 20, 0, 2, 2),
             Device("H", "CPU", 64, 0, 12, 12))
    q = Request(48, 1, 1, 1)
    pair = best_order(tiers, q, 2, optimal_partition)
    triple = optimal_partition(stages(tiers, q), q)
    assert optimal_partition(stages(tiers[:2], q), q) is None
    assert pair == (624, ("G", "H"), (24, 24)) and triple == Plan(224, (24, 20, 4))
    assert F(pair[0], triple.us) > F(27, 10)
    print(f"best pair -> triple, decode 312 -> 112 ({pair[0] / triple.us:.3f}x)")


def check_tradeoff():
    rig = tuple(Device(str(a), str(a), cap, 0, a, a, b, b)
                for a, cap, b in [(1, 32, 0), (2, 20, 1), (5, 18, 2)])
    layers = 48
    level = (layers + sum(F(d.fixed_pf, d.prefill) for d in rig)) / sum(F(1, d.prefill) for d in rig)
    quotas = [(level - d.fixed_pf) / d.prefill for d in rig]
    rounded = [int(x) for x in quotas]
    for i in sorted(range(len(rig)), key=lambda j: rounded[j] - quotas[j])[:layers - sum(rounded)]:
        rounded[i] += 1
    assert sum(quotas) == sum(rounded) == layers
    assert all(1 <= x <= d.memory for x, d in zip(quotas, rig))
    peak = max(d.prefill * x + d.fixed_pf for x, d in zip(rounded, rig))
    assert level <= peak <= level + max(d.prefill for d in rig)

    def solve(c, n):
        q = Request(layers, c, n, 1)
        chain = stages(rig, q)
        return optimal_partition(chain, q).counts

    def before(x, y):
        return all(sum(x[:i]) <= sum(y[:i]) for i in range(1, len(x)))

    sweep = (0, 1, 2, 4, 8, 16, 32, 128, 1024)
    decode = [solve(24, n) for n in sweep]
    prefill = [solve(r + 1, 4) for r in sweep]
    assert all(before(x, y) for x, y in zip(decode, decode[1:]))
    assert all(before(y, x) for x, y in zip(prefill, prefill[1:]))
    assert decode[-1] == (32, 15, 1)
    assert max(d.prefill * x + d.fixed_pf for d, x in zip(rig, prefill[-1])) <= peak
    print(f"water level {level}, rounded {tuple(rounded)}, peak {peak}")
    print("C=24, increasing generation:", list(dict.fromkeys(decode)))
    print("N=4, increasing prefill:", list(dict.fromkeys(prefill)))


def striped(d, u, stripes):
    if min(d, u) < 0 or stripes < 1:
        raise ValueError("invalid stripe inputs")
    return max(d, u) + F(min(d, u), stripes)


def coupled(cpu, pcie, reads, dma, bandwidth):
    if bandwidth <= 0 or min(cpu, pcie, reads, dma) < 0:
        raise ValueError("invalid resource inputs")
    return max(cpu, pcie, F(reads + dma, bandwidth))


def check_transfers():
    for d, u, s in product((0, 3, 7, 11), (0, 4, 7, 12), (1, 2, 3, 8, 64)):
        elapsed = completion((F(d, s), F(u, s)), s)
        assert striped(d, u, s) == elapsed <= (1 + F(1, s)) * max(d, u)
        assert (elapsed < d + u) == (s >= 2 and min(d, u) > 0)
        if d == u > 0:
            assert (d + u) / elapsed == 2 - F(2, s + 1)
    for cpu, pcie, reads, dma, w in product((2, 5), (3, 6), (0, 40, 240),
                                             (0, 60, 200), (20, 40, 80)):
        t = coupled(cpu, pcie, reads, dma, w)
        assert t >= cpu and t >= pcie and t * w >= reads + dma
        assert (t > max(cpu, pcie)) == (F(reads, w) + F(dma, w) > max(cpu, pcie))
    # Each direction has two 60 MB legs. MB / (GB/s) gives ms in decimal units.
    fwd, rev = (3, 5), (6, 4)
    pcie = striped(*fwd, 8) + striped(*rev, 8)
    bound = coupled(12, pcie, 880, 240, 80)
    assert pcie == F(95, 8) and bound == 14
    print(f"8 stripes, four legs: {sum(fwd + rev)} -> {float(pcie):.3f} ms, "
          f"uncoupled {max(12, pcie)} ms, shared DDR >= {bound} ms")


# Illustrative rates for sparse layers with all weights resident. G is a
# 24 GiB RTX 3090, A and B are 16 GiB MI50s, H is a 128 GiB CPU socket.
G = Device("G", "CUDA", 24576, 4096, 1180, 150, 360, 40)
A = Device("A", "ROCm", 16384, 2048, 1850, 235, 450, 65)
B = Device("B", "ROCm", 16384, 2048, 1850, 235, 450, 65)
H = Device("H", "CPU", 131072, 16384, 10400, 1700, 850, 140)


def describe(plan):
    if plan is None:
        return "infeasible"
    us, order, counts = plan
    split = "+".join(map(str, counts))
    return f"{''.join(order)} {split} {us / 1000:.3f} ms"


def benchmark():
    print("Modeled request times, best over device orders")
    for rig, layers, mib, chunks, gen in (
        ((G, H), 48, 512, 4, 256),
        ((G, A, H), 48, 512, 4, 256),
        ((G, A, H), 48, 512, 64, 4),
        ((G, A, H), 48, 768, 4, 256),
        ((G, A, H), 48, 768, 64, 4),
        ((G, A, B, H), 80, 768, 4, 256),
        ((G, A, B, H), 80, 768, 64, 4),
    ):
        q = Request(layers, chunks, gen, mib, tail_mib=1536,
                    tail_pf=2500, tail_dec=420, hop_us=35)
        print(f"{''.join(d.name for d in rig)} L={layers} MiB={mib} C={chunks} N={gen}")
        exact = []
        for k in range(2, len(rig) + 1):
            baseline = best_order(rig, q, k, heuristic)
            optimum = best_order(rig, q, k, optimal_partition)
            assert optimum and (baseline is None or optimum[0] <= baseline[0])
            if k == 2:
                auto = baseline
            exact.append(optimum)
            mode = "auto" if k == 2 else "forced"
            print(f"  K={k} {mode} {describe(baseline)} | DP {describe(optimum)}")
        best = min(exact)
        assert auto and best[0] <= auto[0]
        print(f"  auto / best DP = {auto[0] / best[0]:.3f}x")


if __name__ == "__main__":
    check_dp()
    counterexamples()
    check_tradeoff()
    check_transfers()
    benchmark()
