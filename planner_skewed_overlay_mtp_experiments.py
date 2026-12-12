"""Batch 26, Track 86. Deterministic QFN planner checks using only the standard library."""

from bisect import bisect_right
from fractions import Fraction as F
from itertools import accumulate, combinations, pairwise
import json
from math import fsum, isclose
from pathlib import Path

DOCS = Path(__file__).resolve().parent / "docs"
E, K, C, M = 512, 10, 128, 4
HOT, COLD, PCIE, PP = 120, 150, 10, 180  # illustrative microseconds per layer
EPS = 1e-12


def zipf(s, cap=1.0):
    """Finite power law. Saturate leading ranks and redistribute the rest proportionally."""
    weights = [r ** (-s) for r in range(1, E + 1)]
    assert s >= 0 and 1 / E <= cap <= 1
    for n, weight in enumerate(weights):
        scale = (1 - n * cap) / fsum(weights[n:])
        if weight * scale <= cap:
            p = [cap] * n + [scale * w for w in weights[n:]]
            assert abs(fsum(p) - 1) < EPS
            assert all(cap >= a >= b >= 0 for a, b in pairwise(p))
            return p
    raise AssertionError("infeasible cap")


def overlay(hit):
    return HOT + (1 - hit) * (COLD + PCIE)


def prices(c, hit):
    """Spill ratio and strict PP selection error. Full hits have no finite ratio."""
    u = c / E
    rho = (1 - u) / (1 - hit) if hit < 1 else None
    if rho is not None:
        for unit in (COLD, PCIE):
            assert isclose(rho * ((1 - hit) * unit), (1 - u) * unit)
    flip = overlay(hit) < PP < overlay(u)
    assert flip == (u < 1 - (PP - HOT) / (COLD + PCIE) < hit)
    assert isclose(overlay(u) - overlay(hit), (hit - u) * (COLD + PCIE), abs_tol=EPS)
    return rho, flip


def placements(weights):
    """Map each expert ID to its participant in the two placements."""
    width, remainder = divmod(len(weights), M)
    assert width and not remainder
    owner = [0] * len(weights)
    loads = [0.0] * M
    for e in sorted(range(len(weights)), key=weights.__getitem__, reverse=True):
        i = min(range(M), key=loads.__getitem__)
        owner[e] = i
        loads[i] += weights[e]
    return [e // width for e in range(len(weights))], owner


def masses(weights, owner):
    return [fsum(w for w, j in zip(weights, owner) if i == j) for i in range(M)]


def barriers(weights):
    """Return peak/mean for contiguous ID blocks and whole-expert greedy assignment."""
    blocks, loads = (masses(weights, owner) for owner in placements(weights))
    total = fsum(weights)
    mean = total / M
    bound = mean + (1 - 1 / M) * max(weights)
    for q in (blocks, loads):
        assert isclose(fsum(q), total)
        assert max(q) + EPS >= mean
    assert max(loads) <= bound + EPS
    certified = blocks[0] > bound + EPS
    if certified:
        assert max(loads) < max(blocks)
    return max(blocks) / mean, max(loads) / mean, certified


def one_row_barriers():
    """Integrate one systematic top-k sample over every interval of its random offset."""
    p = zipf(0.9, 1 / K)
    # Each interval has length K*p_i <= 1. Absorb decimal rounding in the final ID.
    ends = list(accumulate(K * F(str(w)) for w in p))
    assert abs(ends[-1] - K) < EPS
    ends[-1] = F(K)
    cuts = sorted({F(0), F(1), *(b % 1 for b in ends)})
    outcomes = []
    for left, right in pairwise(cuts):
        u = (left + right) / 2
        chosen = [bisect_right(ends, u + j) for j in range(K)]
        assert len(set(chosen)) == K
        outcomes.append((right - left, chosen))

    print("\nOne systematic top-10 row, s=0.9, peak mean vs expected peak in slots")
    for tier, start, weights in (("hot", 0, p[:C]), ("cold", C, p[C:])):
        peaks = []
        for mode, owner in zip(("ID", "LPT"), placements(weights)):
            expected = F(0)
            means = [F(0)] * M
            for prob, chosen in outcomes:
                q = [0] * M
                for e in chosen:
                    if start <= e < start + len(weights):
                        q[owner[e - start]] += 1
                expected += prob * max(q)
                means = [a + prob * b for a, b in zip(means, q)]
            assert max(means) <= expected
            for avg, mass in zip(means, masses(weights, owner)):
                assert abs(float(avg) - K * mass) < EPS
            print(f"{tier:4} {mode:3}  {float(max(means)):.4f}  {float(expected):.4f}")
            peaks.append(expected)
        if tier == "hot":
            assert peaks[1] < peaks[0]
        else:
            assert peaks[1] > peaks[0]


def routing_sweep():
    print("Zipf, C=128. Raw and top-10 feasible, overlay in us/layer")
    print("    s    Hraw  rhoRaw    Hcap  rhoCap   Tcap  flip   hot ID/LPT    cold ID/LPT")
    for s in (0, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1):
        raw = zipf(s)
        p = zipf(s, 1 / K)
        for law in (raw, p):
            for c in (0, 16, 50, 64, 128, 192, 256, E):
                h = fsum(law[:c])
                assert c / E - EPS <= h <= 1 + EPS
                if 0 < c < E:
                    ratio, _ = prices(c, h)
                    assert ratio >= 1 - EPS
                    if law[c - 1] > law[c]:
                        assert ratio > 1
            # Enumerate all placements on an eight-expert subproblem, including ties.
            for c in range(9):
                assert fsum(law[:c]) == max(map(fsum, combinations(law[:8], c)))
        hr, h = fsum(raw[:C]), fsum(p[:C])
        rr, _ = prices(C, hr)
        rho, flip = prices(C, h)
        hot_id, hot_lpt, hot_cert = barriers(p[:C])
        cold_id, cold_lpt, cold_cert = barriers(p[C:])
        if s:
            assert hot_cert and cold_cert
        else:
            assert hot_id == hot_lpt == cold_id == cold_lpt == 1
        print(f"{s:5.2f}  {hr:.4f}   {rr:.3f}  {h:.4f}   {rho:.3f}  {overlay(h):6.2f}"
              f"  {str(flip):5}  {hot_id:.3f}/{hot_lpt:.3f}  {cold_id:.3f}/{cold_lpt:.3f}")
    assert prices(C, 0.75) == (3, True)
    assert prices(C, 1)[0] is None and prices(E, 1)[0] is None
    assert not prices(C, 0.625)[1]  # tie with PP


def archived_hits():
    profile = json.loads((DOCS / "qfn_live_numerical_profile_q4kxl.json").read_text())
    arch = profile["architecture"]
    assert (arch["moe_routed_experts"], arch["moe_top_k"]) == (E, K)
    skew = profile["package_b_moe_router_experts_lmhead"]["router_decode"]["expert_skew"]
    steps = profile["capture"]["decode_steps"]
    print(f"\nLive {steps}-step decode, mean top-50 share {skew['top50_expert_share']['mean']:.6f},"
          f" mean Gini {skew['gini']['mean']:.6f}")
    data = json.loads((DOCS / "qfn_batch20_outofsample_validation.json").read_text())
    by_c = data["track63b_cross_prompt_residency_and_rescues"]["by_C"]
    row = by_c[str(C)]
    cases = {
        "595 prefill -> held-out decode": row["oos_u_p5pf_to_hodec"]["hit_rate"],
        "pooled -> held-out decode": row["pool_u_to_hodec"],
        "595 prefill -> own decode": row["phase_p5_pf_to_dec"],
        "held-out prefill -> own decode": row["phase_ho_pf_to_dec"],
        "warm LRU -> held-out decode": row["lru_warm595_ho_dec"]["hit_rate"],
    }
    print("Archived hits at C=128 with modeled spill and overlay cost")
    for label, h in cases.items():
        rho, flip = prices(C, h)
        print(f"{label:31} H={h:.6f}  rho={rho:.3f}  T={overlay(h):6.2f}  flip={flip}")

    # Fit the effective capacity curve at ONE point. Other capacities test its shape.
    target = row["phase_ho_pf_to_dec"]
    lo, hi = 0.0, 2.0
    for _ in range(48):
        s = (lo + hi) / 2
        if fsum(zipf(s, 1 / K)[:C]) < target:
            lo = s
        else:
            hi = s
    fitted = zipf(s, 1 / K)
    assert abs(fsum(fitted[:C]) - target) < EPS
    print(f"Capped s={s:.6f} fitted at C={C}, held-out prefill -> own decode")
    for c in (16, 32, 50, 64, 128, 192):
        h = by_c[str(c)]["phase_ho_pf_to_dec"]
        print(f"C={c:3}  archive={h:.6f}  fit={fsum(fitted[:c]):.6f}")


def verify(rows):
    """Linear interpolation of QFN TP2 roofline anchors at M=1, 8, 16 in ms."""
    assert 1 <= rows <= 16
    if rows <= 8:
        return F("7.25") + (rows - 1) * F("7.53") / 7
    return F("14.78") + (rows - 8) * F("7.03") / 8


def decode_cost(verifier, draft, survival):
    """Use unconditional prefix survival. All MTP comparisons use exact fractions."""
    d = len(survival)
    tail = (F(1), *survival, F(0))
    assert all(a >= b for a, b in pairwise(tail))
    emitted = sum(tail)
    assert emitted == sum((j + 1) * (a - b) for j, (a, b) in enumerate(pairwise(tail)))
    tx = verifier(d + 1) + d * draft
    effective, blind = tx / emitted, verifier(1) + d * draft
    assert (effective < verifier(1)) == (emitted > tx / verifier(1))
    return emitted, effective, blind


def mtp_sweep():
    draft = F("0.50")
    rates = (F("0.40"), F("0.60"), F("0.80"), F("0.95"))
    print("\nMTP, ms/token, constant conditional acceptance r and alpha_j = r^j")
    print(" D   V(D+1)   blind  E(.80)   r=.40   r=.60   r=.80   r=.95")
    curves = {r: [] for r in rates}
    for d in range(16):
        emissions = {}
        for r in rates:
            survival = [r**j for j in range(1, d + 1)]
            emissions[r], effective, blind = decode_cost(verify, draft, survival)
            curves[r].append(effective)
        e80 = emissions[F("0.80")]
        costs = [curves[r][-1] for r in rates]
        assert all(a > b or d == 0 for a, b in pairwise(costs))
        assert decode_cost(verify, draft, [F(0)] * d)[1] >= verify(1)
        print(f"{d:2}  {float(verify(d + 1)):7.3f} {float(blind):7.3f} {float(e80):7.3f}"
              + "".join(f" {float(t):7.3f}" for t in costs))
    print("Best D by rate", [(float(r), times.index(min(times))) for r, times in curves.items()])

    # A has the faster batched verifier but a more expensive draft tail than B.
    def other(rows):
        return F("7.75") + 2 * (rows - 1)

    d = 3
    survival = [F("0.80")**j for j in range(1, d + 1)]
    other_draft = F("0.20")
    ea, ta, ba = decode_cost(verify, draft, survival)
    print(f"A D={d} blind={float(ba):.3f} effective={float(ta):.3f}")
    for depth in (0, d):
        eb, tb, bb = decode_cost(other, other_draft, survival[:depth])
        assert bb < ba and ta < tb
        assert bb - verify(1) < d * draft < tb * ea - verify(d + 1)
        if depth == d:
            assert ea == eb
            assert other(1) - verify(1) < d * (draft - other_draft) < other(d + 1) - verify(d + 1)
        print(f"B D={depth} blind={float(bb):.3f} effective={float(tb):.3f}  flip=True")


if __name__ == "__main__":
    routing_sweep()
    one_row_barriers()
    archived_hits()
    mtp_sweep()
    print("All planner checks passed.")
