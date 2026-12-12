"""Track 89. Replay the QFN summaries and test 16 → 32 → 64 tile skipping."""

import json
import math
import operator
import random
from fractions import Fraction
from itertools import accumulate, combinations
from pathlib import Path

DOCS = Path(__file__).resolve().parent / "docs"
C, B = 64, 16
TILES = tuple((r, c) for r in range(4) for c in range(r))
REGIMES = ("fast_lt_0p5", "mid_0p5_to_0p99", "slow_ge_0p99")
DENSE = 84640
TOL = 2e-13  # Absolute row-sum allowance for binary64 identity checks.


def check_archives():
    """Separate prompt head medians, layer token quantiles and full head-chunks."""
    live = json.loads((DOCS / "qfn_live_numerical_profile_q4kxl.json").read_text())
    package = live["package_c_gdn_state_svd_and_qsa_12L"]
    meta, layers = package["meta"], package["gdn_per_layer"]
    assert len(layers) == meta["gdn_layers_count"] == 36
    assert meta["total_gdn_state_matrices"] == 1728 and meta["prefill_tokens"] == 595
    counts = [0, 0, 0]
    for layer_id, layer in layers.items():
        assert int(layer_id) == layer["layer"]
        heads = layer["head_regime_counts_pf_med_lam"]
        assert sum(heads.values()) == 48 and layer["lam_pf"]["count"] == 595 * 48
        for i, name in enumerate(REGIMES):
            counts[i] += heads[name]
    assert counts == [266, 758, 704]
    assert [round(100 * n / 1728, 1) for n in counts] == [15.4, 43.9, 40.7]
    svd = package["gdn_state_svd"]["end_of_prefill_by_head_med_lam"]
    assert [svd[k]["count"] for k in ("fast_lam_lt_0p5", "mid_lam_0p5_to_0p99",
                                       "slow_lam_ge_0p99")] == counts
    pf = package["gdn_dynamics"]["prefill"]
    assert pf["all"]["count"] == 1728 * 594 and pf["corr_lam_beta"] == -0.676899
    assert sum(x["lam_pf"]["p05"] < 0.05 for x in layers.values()) == 20
    assert sum(x["lam_pf"]["p01"] < 0.01 for x in layers.values()) == 31
    assert layers["0"]["lam_pf"]["p10"] == 2.4409e-9
    assert layers["46"]["lam_pf"]["p10"] == 0.100696
    assert [layers[k]["head_regime_counts_pf_med_lam"][REGIMES[0]]
            for k in ("0", "46")] == [26, 23]
    print(f"PASS · 36 layers, {sum(counts):,} heads, "
          f"fast/mid/slow {counts}, corr(λ, β) = {pf['corr_lam_beta']:.3f}")
    print("PASS · 20 layers p05 < .05, 31 p01 < .01, L0/L46 fast 26/23 of 48\n")

    data = json.loads((DOCS / "qfn_batch20_outofsample_validation.json").read_text())
    wy = data["track65_live_wy_head_stability_and_track62_qsa_wo_stretch"]
    print("| Capture | Full C=64 | Max ‖N‖∞ | Max κ∞ |")
    print("|---|---:|---:|---:|")
    total = 0
    for name, tokens, peak, cond in (("prompt595", 595, 9.05971, 260.662),
                                     ("heldout", 554, 7.67001, 232.172)):
        group = wy[f"track65a_{name}_C64"]
        assert group["T"] == tokens and group["chunk_size"] == C
        assert group["full_chunks"] == tokens // C
        heads = [group["head_counts_by_med_lam"][r] for r in REGIMES]
        assert heads == (counts if name == "prompt595" else [239, 762, 727])
        full = group["full_C_chunks_by_head_regime"]
        n = 1728 * (tokens // C)
        for metric, expected, cap in (("norm_Linv_inf", peak, 9.06), ("kappa_inf", cond, 260.7)):
            assert full["all"][metric]["count"] == n
            assert [full[r][metric]["count"] for r in REGIMES] == [h * (tokens // C) for h in heads]
            assert full["all"][metric]["max"] == max(full[r][metric]["max"] for r in REGIMES)
            assert full[REGIMES[-1]][metric]["max"] == full["all"][metric]["max"] == expected <= cap
        total += n
        print(f"| {name} | {n:,} | {peak:.5f} | {cond:.3f} |")
    assert total == 29376
    assert wy["mi50_gpu1_measured"]["wy_tri_inv_64_in_lds_36L_ms"]["TP4_PF595_4320inv"]["ALL"] == 0.668


def identity(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def sub(a, b):
    return [list(map(operator.sub, x, y)) for x, y in zip(a, b, strict=True)]


def norm(a):
    return max(math.fsum(map(abs, row)) for row in a)


def lower_product(a, b):
    """Independent lower-triangular product for diagnostics and the correction."""
    out = [[0] * len(a) for _ in a]
    for i, row in enumerate(a):
        dst = out[i]
        for k, x in enumerate(row[:i + 1]):
            if x:
                for j in range(k + 1):
                    dst[j] += x * b[k][j]
    return out


def forward(a):
    """Unit-lower inverse by scalar substitution, counting the actual dot lengths."""
    x = identity(len(a))
    macs = 0
    for i, row in enumerate(a):
        assert row[i] == 1 and not any(row[i + 1:])
        for j in range(i):
            x[i][j] = -sum(row[k] * x[k][j] for k in range(j, i))
            macs += i - j
    return x, macs


def tree_inverse(a, mask):
    """Skip input tiles of B in −Y B X. Accumulate all output tiles, including fill-in."""
    zero = [[0] * B for _ in range(B)]
    blocks, work = {}, 0

    def block(i, j):
        return [row[j*B:(j+1)*B] for row in a[i*B:(i+1)*B]]

    def madd(dst, x, y):
        nonlocal work
        cols = list(zip(*y))
        work += B**3
        return [[old + sum(map(operator.mul, row, col)) for old, col in zip(drow, cols)]
                for drow, row in zip(dst, x)]

    for i in range(4):
        blocks[i, i], cost = forward(block(i, i))
        work += cost
    for lo, mid, hi in ((0, 1, 2), (2, 3, 4), (0, 2, 4)):
        top, bottom = range(lo, mid), range(mid, hi)
        for c in top:
            sources = [r for r in bottom if (r, c) not in mask]
            if not sources:
                continue
            for i in bottom:
                tmp = zero
                for r in sources:
                    tmp = madd(tmp, blocks.get((i, r), zero), block(r, c))
                neg = [[-x for x in row] for row in tmp]
                for j in top:
                    blocks[i, j] = madd(blocks.get((i, j), zero), neg, blocks.get((c, j), zero))
    result = [sum((blocks.get((r, c), zero)[i] for c in range(4)), [])
              for r in range(4) for i in range(B)]
    return result, work


def removed(a, mask):
    return [[x if (i // B, j // B) in mask else 0 for j, x in enumerate(row)]
            for i, row in enumerate(a)]


def closed(mask):
    return all((i, j) in mask for r, c in mask for i, j in TILES if i >= r and j <= c)


def check_schedule():
    """Execute all 64 masks, including the 14 downward-left closed masks."""
    a = [[(-1)**(i+j) / 64 if j < i else float(j == i) for j in range(C)] for i in range(C)]
    assert forward(identity(B))[1] == 680
    assert DENSE == 4 * 680 + 4 * B**3 + 2 * (2*B)**3
    assert Fraction(DENSE, 2720) == Fraction(529, 17) > 8
    print("\n| Skips | Live root columns | Inverse MACs | Dense / retained |")
    print("|---:|---:|---:|---:|")
    closed_count = 0
    for s in range(7):
        costs = set()
        for choice in combinations(TILES, s):
            mask = set(choice)
            x, work = tree_inverse(a, mask)
            ref, _ = forward(sub(a, removed(a, mask)))
            assert norm(sub(x, ref)) < TOL
            h = len({c for r, c in TILES if r >= 2 and c < 2 and (r, c) not in mask})
            assert work == 2720 + (2 * (6 - s) + 4 * h) * B**3
            assert Fraction(DENSE, work) == Fraction(2645, 85 + 256 * (6 - s) + 512 * h)
            if mask == {(3, 0)}:
                assert x[48][0] != 0  # A missing input block can have a nonzero inverse.
            if closed(mask):
                closed_count += 1
                costs.add((h, work))
        for h, work in sorted(costs, reverse=True):
            print(f"| {s} | {h} | {work:,} | {DENSE/work:.4f}× |")
    assert closed_count == 14
    print("\nPASS · 64 masks, 14 closed, all scalar solves and MAC counts agree.")


def build_chunk(lam, beta, keys):
    """Construct A by direct gate products, independently of the potential test."""
    assert len(lam) == len(beta) == len(keys) == C
    assert all(0 <= x <= 1 for x in lam + beta)
    dt = [-math.log(x) if x else 0.0 for x in lam]
    t = list(accumulate(dt))
    segment = list(accumulate(int(x == 0) for x in lam))
    assert all(x <= y for x, y in zip(t, t[1:]))

    def gap(i, j):
        return t[i] - t[j] if segment[i] == segment[j] else math.inf

    a, gram = identity(C), identity(C)
    for i, key in enumerate(keys):
        assert math.isclose(math.hypot(*key), 1, rel_tol=1e-14)
        decay = 1.0
        for j in reversed(range(i)):
            decay *= lam[j+1]
            d = gap(i, j)
            if math.isfinite(d):
                assert d >= 0 and abs(d - math.fsum(dt[j+1:i+1])) < TOL
            assert math.isclose(decay, math.exp(-d), rel_tol=TOL)
            gram[i][j] = math.fsum(map(operator.mul, key, keys[j]))
            assert abs(gram[i][j]) <= 1 and abs(beta[i] * gram[i][j]) <= 1
            a[i][j] = beta[i] * gram[i][j] * decay
    return a, gram, gap


def certified_mask(lam, beta, a, gram, gap, v):
    """Use six endpoints for selection. Exhaustively audit the 256 pairs afterwards."""
    mask = {(r, c) for r, c in TILES if gap(B*r, B*c+B-1) >= v}
    eps, bmax = math.exp(-v), max(beta)
    assert closed(mask)
    for r, c in TILES:
        corner = gap(B*r, B*c+B-1)
        for i in range(B*r, B*r+B):
            for j in range(B*c, B*c+B):
                assert gap(i, j) >= corner
                if (r, c) in mask:
                    assert math.exp(-gap(i, j)) <= eps
                    bound = bmax * abs(gram[i][j]) * eps
                    assert abs(a[i][j]) <= bound * (1 + TOL) <= eps * (1 + TOL)
    for m in (1, 2, 3):
        if lam[B*m] <= eps:
            assert {(r, c) for r, c in TILES if c < m <= r} <= mask
    return mask


def check_hard_breaks(a, n, lam):
    """Test exact crossing zeros and both diagonal inverses, including unaligned cuts."""
    for m in range(1, C):
        if lam[m] == 0:
            assert all(not any(row[:m]) for row in a[m:] + n[m:])
            for start, end in ((0, m), (m, C)):
                part = [row[start:end] for row in a[start:end]]
                assert forward(part)[0] == [row[start:end] for row in n[start:end]]


def check_exact():
    """A dyadic 64-row solve with one internal break and two finite boundary jumps."""
    lam = [1] * C
    lam[7], lam[16], lam[48] = 0, Fraction(1, 2**24), Fraction(1, 2**24)
    a = identity(C)
    for i in range(C):
        decay = 1
        for j in reversed(range(i)):
            decay *= lam[j+1]
            a[i][j] = (-1)**(i+j) * Fraction(i % 5 + 1, 8) * decay
    mask = set(TILES) - {(2, 1)}
    assert closed(mask) and 24 * math.log(2) > 16
    e = removed(a, mask)
    n, _ = forward(a)
    x, _ = tree_inverse(a, mask)
    assert n == tree_inverse(a, set())[0] and x == forward(sub(a, e))[0]
    assert lower_product(a, n) == lower_product(n, a) == identity(C)
    check_hard_breaks(a, n, lam)
    p = lower_product(x, e)
    step = sub(x, lower_product(p, x))
    assert sub(x, n) == lower_product(p, n)
    assert sub(n, step) == lower_product(lower_product(p, p), n)
    assert any(any(row) for row in sub(n, step))
    print("PASS · exact rational inversion, interior break and nonzero quadratic remainder.")


def check_errors(a, n, x, e, v):
    """Compare both residual identities, the generic bounds and the sharper path count."""
    eps = math.exp(-v)
    ne, nx, nn = norm(e), norm(x), norm(n)
    assert ne <= 48 * eps * (1 + TOL)
    p = lower_product(x, e)
    pp = lower_product(p, p)
    corrected = sub(x, lower_product(p, x))
    pure, step = sub(n, x), sub(n, corrected)
    assert norm(sub(sub(x, n), lower_product(p, n))) < TOL
    assert norm(sub(step, lower_product(pp, n))) < TOL
    assert sum(B * (k // B) for k in range(C-B)) == 768
    assert norm(pp) <= 768 * (nx * eps)**2 * (1 + TOL)
    assert norm(pure) <= nx * nn * ne + TOL
    assert norm(step) <= (nx * ne)**2 * nn + TOL
    assert norm(step) <= 768 * (nx * eps)**2 * nn + TOL
    assert nn <= 9.06
    if v == 16:
        assert nx <= 9.07 and norm(pure) < 5e-4 and norm(step) < 1e-8
    assert norm(sub(lower_product(a, n), identity(C))) < TOL
    assert norm(sub(lower_product(n, a), identity(C))) < TOL
    return nn, ne, norm(pure), norm(step)


def check_chunk(chunk, thresholds):
    lam, beta, keys = chunk
    a, gram, gap = build_chunk(lam, beta, keys)
    n, _ = forward(a)
    dense, work = tree_inverse(a, set())
    assert work == DENSE and norm(sub(n, dense)) < TOL
    check_hard_breaks(a, n, lam)
    for v in thresholds:
        mask = certified_mask(lam, beta, a, gram, gap, v)
        x, macs = tree_inverse(a, mask)
        e = removed(a, mask)
        assert norm(sub(x, forward(sub(a, e))[0])) < TOL
        if not mask:
            assert x == dense and macs == DENSE and norm(e) == 0
        # Compare identical arithmetic on the fallback path. The independent
        # scalar reference above checks the dense root and every retained solve.
        yield (v, len(mask), macs, *check_errors(a, dense, x, e, v))


def reset_population(rng, fast, reset):
    """Sample exactly 10% or 5% of 640 positions without replacement."""
    rate = 10 if fast else 5
    picks = set(rng.sample(range(10*C), rate * 10*C // 100))
    for chunk in range(10):
        lo, hi = (0.20, 0.48) if fast else (0.74, 0.985)
        lam = [reset if chunk*C+i in picks else rng.uniform(lo, hi) for i in range(C)]
        beta = [0.96 - 0.6*x for x in lam]
        keys = []
        for _ in range(C):
            raw = [rng.gauss(0, 1) for _ in range(8)]
            length = math.hypot(*raw)
            keys.append([x / length for x in raw])
        yield lam, beta, keys


def signed_stress(jump):
    """Alternating scalar unit keys and a large gate on the last row of each block."""
    lam = [math.exp(-jump) if i in (16, 32, 48) else 1.0 for i in range(C)]
    beta = [0.896 if i % B == B-1 else 0.08 for i in range(C)]
    return lam, beta, [[(-1.0)**i] for i in range(C)]


def check_thresholds():
    eps = math.exp(-16)
    assert eps < 1.13e-7 and 82 * 48 * math.exp(-4) > 70
    assert 9.06 / (1 - 9.06 * 48 * eps) < 9.07
    pure = 9.07 * 9.06 * 48 * 1.13e-7
    step = 768 * (9.07 * 1.13e-7)**2 * 9.06
    assert pure < 5e-4 and step < 1e-8 < (9.06 * 48 * eps)**2 * 9.06
    # The only nonzero coupling is a pair of opposite unit keys at 15 and 16.
    keys = identity(C)
    keys[16] = [-z for z in keys[15]]
    lam = [1.0] * C
    lam[16] = math.exp(-4)
    one, = check_chunk((lam, [1.0] * C, keys), [4])
    assert one[3] <= 2 and math.isclose(one[5], math.exp(-4)) and one[5] > 5e-4
    assert one[6] == 0
    print(f"PASS · v=16 certificates {pure:.6g} / {step:.6g}, "
          f"v=4 proxy {82*48*math.exp(-4):.6g}, isolated error {one[5]:.6g}")


def check_decode_and_banding(slow):
    """A singleton triangular solve leaves the recurrent correction unchanged."""
    k, v, state = [0.6, -0.8], [0.7, 0.2], [[1.0, 0.3], [-0.2, 0.1]]
    d, gate, beta = len(k), 0.998, 0.25
    singleton, solve_macs = forward([[1.0]])
    delta = [beta * (v[j] - sum(gate * state[i][j] * k[i] for i in range(d))) for j in range(d)]
    direct = [[gate * state[i][j] + k[i] * delta[j] for j in range(d)] for i in range(d)]
    wy = [[gate * state[i][j] + k[i] * singleton[0][0] * delta[j]
           for j in range(d)] for i in range(d)]
    assert direct == wy and solve_macs == 0 and sum(2 for _ in k for _ in v) == 2 * d**2
    a, _, _ = build_chunk(*slow)
    band = [[x if i-j < B else 0.0 for j, x in enumerate(row)] for i, row in enumerate(a)]
    error = norm(sub(forward(a)[0], forward(band)[0]))
    assert 0.998**63 > 0.88 and error > 0.1
    print(f"PASS · singleton recurrence unchanged, slow lag < 16 band error {error:.6g}")


def experiments():
    rng = random.Random(89027)
    slow = ([0.998] * C, [0.25] * C, [[1.0] for _ in range(C)])
    check_decode_and_banding(slow)
    print("\n| Synthetic group | n | v | Mean skips | MAC ratio | Max ‖N‖∞ | Max ‖E‖∞ "
          "| Max drop | Max corrected |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, chunks in (
        ("Fast, 10% zeros", reset_population(rng, True, 0.0)),
        ("Mid, 5% zeros", reset_population(rng, False, 0.0)),
        ("Fast, 10% L0 p10", reset_population(rng, True, 2.4409e-9)),
        ("Slow coherent", [slow]),
        ("Signed jump 4", [signed_stress(4)]),
        ("Signed jump 16", [signed_stress(16)]),
    ):
        rows = [row for chunk in chunks for row in check_chunk(chunk, (4, 16))]
        for v in (4, 16):
            sample = [row for row in rows if row[0] == v]
            count = len(sample)
            skips = sum(row[1] for row in sample) / count
            ratio = DENSE * count / sum(row[2] for row in sample)
            nn, ne, drop, step = (max(row[j] for row in sample) for j in range(3, 7))
            if name.startswith("Slow"):
                assert skips == ne == drop == step == 0 and ratio == 1
            elif name.startswith("Signed"):
                assert 8.99 < nn <= 9.06
                if name == "Signed jump 4" and v == 4:
                    assert skips == 6 and drop > 5e-4 and 1e-8 < step < drop
                if name == "Signed jump 16":
                    assert skips == 6 and 0 < step < drop < 5e-4
            else:
                assert skips > 0 and ratio > 1
            print(f"| {name} | {count} | {v} | {skips:.2f} | {ratio:.3f}× | {nn:.5f} "
                  f"| {ne:.3e} | {drop:.3e} | {step:.3e} |")
    print("\nPASS · potential, closure, hard breaks, dense parity, both identities and all error bounds.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Verification requires Python assertions enabled.")
    check_archives()
    check_schedule()
    check_exact()
    check_thresholds()
    experiments()
