#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batch 27, Track 91. Deterministic integer lifting and cache relocation tests."""

from math import cos, exp, pi, sin, sqrt, tan
from random import Random

BITS = (4, 8, 12, 16)
TRIALS = 100_000
STEPS = (1, 5, 10, 50)
DIM, TOKENS, BASE = 128, 32, 1_000_000
OMEGA = tuple(BASE ** (-2 * j / DIM) for j in range(DIM // 2))
SQRT2 = sqrt(2)
X_LIMIT = (1 + SQRT2) / 2
HALF_PI = pi / 2
SEED = 910027


def program(phi):
    """Apply the nearest quarter-turn FIRST, so x and y keep their own bounds."""
    n = round(phi / HALF_PI)
    theta = phi - n * HALF_PI
    return n % 4, -tan(theta / 2), sin(theta)


def quadrant(k, x, y):
    if k == 0:
        return x, y
    if k == 1:
        return -y, x
    if k == 2:
        return -x, -y
    return y, -x


def rotate(phi, x, y):
    c, s = cos(phi), sin(phi)
    return x * c - y * s, x * s + y * c


def lift(t, x, y):
    """Return both output lanes and the first write for the overflow check."""
    k, a, b = t
    x, y = quadrant(k, x, y)
    x1 = x + round(a * y)
    y += round(b * x1)
    return x1 + round(a * y), y, x1


def inverse(t, x, y):
    k, a, b = t
    x -= round(a * y)
    y -= round(b * x)
    x -= round(a * y)
    return quadrant((-k) % 4, x, y)


def q15_table(t):
    k, a, b = t
    return k, round(a * 32768), round(b * 32768)


def q15_lift(t, x, y):
    """Integer multiply, biased arithmetic shift, then add. Ties go toward +∞."""
    k, a, b = t
    x, y = quadrant(k, x, y)
    x1 = x + ((a * y + 16384) >> 15)
    y += (b * x1 + 16384) >> 15
    return x1 + ((a * y + 16384) >> 15), y, x1


def q15_inverse(t, x, y):
    k, a, b = t
    x -= (a * y + 16384) >> 15
    y -= (b * x + 16384) >> 15
    x -= (a * y + 16384) >> 15
    return quadrant((-k) % 4, x, y)


def check_factorization():
    """Sweep the wider interval directly and test reduction across many turns."""
    peak = 0.0
    for i in range(-4096, 4097):
        theta = i * HALF_PI / 4096
        a, b = -tan(theta / 2), sin(theta)
        assert abs(a) <= 1
        assert abs(1 + a * b - cos(theta)) < 5e-16
        if abs(theta) <= pi / 4:
            assert abs(a) <= SQRT2 - 1
        for phi, t in ((theta, (0, a, b)), (theta * 31, program(theta * 31))):
            k, u, v = t
            if phi != theta:
                assert abs(u) <= SQRT2 - 1 + 1e-14
            for x, y in ((1, 0), (0, 1)):
                r, s = quadrant(k, x, y)
                r += u * s
                s += v * r
                r += u * s
                tx, ty = rotate(phi, x, y)
                peak = max(peak, abs(r - tx), abs(s - ty))
    assert peak < 2e-14
    assert abs(tan(pi / 4) - 1) < 2e-16 and tan(pi / 4) > SQRT2 - 1
    print(f"PASS  shear matrices and half-angle identities, max discrepancy {peak:.2e}")
    print("PASS  |tan(theta/2)| <= 1 at |theta| <= pi/2, <= sqrt(2)-1 after reduction")


def check_inverses():
    """Uniform full-width pairs use wide temporaries. Guarded tests follow separately."""
    rng = Random(SEED)
    for bits in BITS:
        hi = 1 << (bits - 1)
        for _ in range(TRIALS):
            x, y = rng.randrange(-hi, hi), rng.randrange(-hi, hi)
            t = program(rng.uniform(-4096, 4096))
            fixed = q15_table(t)
            u, v, _ = lift(t, x, y)
            assert inverse(t, u, v) == (x, y)
            assert lift(t, *inverse(t, x, y))[:2] == (x, y)
            u, v, _ = q15_lift(fixed, x, y)
            assert q15_inverse(fixed, u, v) == (x, y)
            assert q15_lift(fixed, *q15_inverse(fixed, x, y))[:2] == (x, y)
        print(f"PASS  INT{bits:<2} {TRIALS:,} random triples, both directions, round and Q15, 0 ULP")


def check_guard():
    """Stress the corners and axes, including the half-LSB of input quantization."""
    for bits in BITS:
        qmax = (1 << (bits - 1)) - 1
        m = round((qmax - 2) / SQRT2)
        worst = [0.0, 0.0]
        overflows = 0
        for j in range(2049):
            theta = (j - 1024) * pi / 4096
            t = program(theta)
            k, a, b = t
            fixed = q15_table(t)
            for x, y in ((m, m), (m, -m), (-m, m), (-m, -m), (m, 0), (0, m)):
                tx, ty = rotate(theta, x, y)
                u, v, x1 = lift(t, x, y)
                assert abs(x1) <= SQRT2 * m + 0.5
                assert abs(v) <= SQRT2 * m + 1
                assert abs(u) <= SQRT2 * m + X_LIMIT
                assert abs(u - tx) <= X_LIMIT and abs(v - ty) <= 1
                overflows += max(abs(x1), abs(u), abs(v)) > qmax
                u, v, x1 = q15_lift(fixed, x, y)
                overflows += max(abs(x1), abs(u), abs(v)) > qmax
                # Quantizing the coefficients changes all three local budgets.
                source_y = quadrant(k, x, y)[1]
                d1, d2, d3 = (0.5 + abs(z) / 65536 for z in (source_y, x1, v))
                assert abs(u - tx) <= abs(cos(theta)) * d1 + abs(a) * d2 + d3 + 1e-10
                assert abs(v - ty) <= abs(b) * d1 + d2 + 1e-10
                worst[0] = max(worst[0], abs(u - tx))
                worst[1] = max(worst[1], abs(v - ty))
        assert overflows == 0
        print(f"PASS  INT{bits:<2} guard corners, M={m:5}, overflow 0.000%, "
              f"Q15 max |dx,dy| {worst[0]:.4f}, {worst[1]:.4f} LSB")


def attention(query, keys, values):
    dots = [sum(q * k for q, k in zip(query, key)) for key in keys]
    top = max(dots)
    weights = [exp((d - top) / sqrt(DIM)) for d in dots]
    total = sum(weights)
    probs = [w / total for w in weights]
    result = [sum(p * v for p, v in zip(probs, col)) for col in zip(*values)]
    return dots, probs, result


def rms(xs):
    return sqrt(sum(x * x for x in xs) / len(xs))


def differences(out, ref):
    """RMS of unscaled dots, softmax L1 distance and RMS of the context error."""
    dots, probs, result = out
    d, p, y = ref
    return (rms([x - z for x, z in zip(dots, d)]),
            sum(abs(x - z) for x, z in zip(probs, p)),
            rms([x - z for x, z in zip(result, y)]))


def rotate_head(row, position):
    return [z for i, w in enumerate(OMEGA)
            for z in rotate(position * w, row[2 * i], row[2 * i + 1])]


def check_attention(bits, offset, query, values, scales, base, moved, fixed, naive):
    """Independent fresh encodings, including the actual q·k, softmax and PV."""
    q = rotate_head(query, offset + TOKENS)
    direct, direct_q15, ideal = [], [], []
    for j, row in enumerate(base):
        direct.append([z for i, (x, y) in enumerate(row)
                       for z in lift(program((offset + j) * OMEGA[i]), x, y)[:2]])
        direct_q15.append([z for i, (x, y) in enumerate(row)
                           for z in q15_lift(q15_table(program((offset + j) * OMEGA[i])), x, y)[:2]])
        ideal.append(rotate_head([z for pair in row for z in pair], offset + j))
    assert moved == direct and fixed == direct_q15

    def evaluate(rows):
        keys = [[s * z for z in row] for s, row in zip(scales, rows)]
        return attention(q, keys, values)

    cached, cached_q15, oracle, baseline = map(evaluate, (moved, fixed, ideal, naive))
    assert cached == evaluate(direct) and cached_q15 == evaluate(direct_q15)
    assert abs(sum(cached[1]) - 1) < 1e-14
    # An independent weighted L1 bound on every raw dot.
    budget = sum(abs(z) * (X_LIMIT if i % 2 == 0 else 1) for i, z in enumerate(q))
    assert all(abs(a - b) <= s * budget for a, b, s in zip(cached[0], oracle[0], scales))
    # A fixture comparison, independent of the exact fresh-encoding identity.
    naive_errors = differences(baseline, oracle)
    for out in (cached, cached_q15):
        assert all(a < b for a, b in zip(differences(out, oracle), naive_errors))
    print(f"PASS  INT{bits:<2} K=10 fresh dots, probabilities and PV exactly equal for both lifts")
    for name, out in (("lift ", cached), ("Q15  ", cached_q15), ("naive", baseline)):
        d, p, y = differences(out, oracle)
        print(f"  {name} vs real rotation of integer K: dot RMS {d:.6g}, "
              f"softmax L1 {p:.6g}, PV RMS {y:.6g}")


def check_relocations(bits):
    """Relocate one block, always reading the previous post-RoPE cache entry."""
    rng = Random(SEED + 1)
    qmax = (1 << (bits - 1)) - 1
    offsets = rng.sample(range(262144 - TOKENS), STEPS[-1] + 1)
    keys = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(TOKENS)]
    values = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(TOKENS)]
    query = [rng.gauss(0, 1) for _ in range(DIM)]
    scales = [max(map(abs, row)) / ((qmax - 2) / SQRT2) for row in keys]
    base = [[(round(row[i] / s), round(row[i + 1] / s)) for i in range(0, DIM, 2)]
            for row, s in zip(keys, scales)]
    cache, fixed, naive = [], [], []
    clips = overflows = 0
    max_x = max_y = 0.0
    samples = {}
    for step, offset in enumerate(offsets):
        moved, moved_q15, rerotated = [], [], []
        lift_sse = q15_sse = naive_sse = 0.0
        for j, row in enumerate(base):
            current, current_q15, plain = [], [], []
            for i, (x, y) in enumerate(row):
                w = OMEGA[i]
                phi = (offset + j) * w
                t = program(phi)
                table = q15_table(t)
                if step:
                    old = program((offsets[step - 1] + j) * w)
                    x, y = inverse(old, cache[j][2 * i], cache[j][2 * i + 1])
                    fx, fy = q15_inverse(q15_table(old), fixed[j][2 * i], fixed[j][2 * i + 1])
                    assert (x, y) == (fx, fy) == row[i]
                    rx, ry = rotate((offset - offsets[step - 1]) * w,
                                    naive[j][2 * i], naive[j][2 * i + 1])
                else:
                    fx, fy = x, y
                    rx, ry = rotate(phi, x, y)
                u, v, x1 = lift(t, x, y)
                fu, fv, fx1 = q15_lift(table, fx, fy)
                current.extend((u, v))
                current_q15.extend((fu, fv))
                overflows += max(abs(u), abs(v), abs(x1)) > qmax
                overflows += max(abs(fu), abs(fv), abs(fx1)) > qmax
                if step == STEPS[-1]:
                    assert inverse(t, u, v) == q15_inverse(table, fu, fv) == row[i]
                a, b = round(rx), round(ry)
                if max(abs(a), abs(b)) > qmax:
                    clips += 1
                    a, b = max(-qmax, min(qmax, a)), max(-qmax, min(qmax, b))
                plain.extend((a, b))
                tx, ty = rotate(phi, x, y)
                max_x = max(max_x, abs(u - tx))
                max_y = max(max_y, abs(v - ty))
                lift_sse += (u - tx) ** 2 + (v - ty) ** 2
                q15_sse += (fu - tx) ** 2 + (fv - ty) ** 2
                naive_sse += (a - tx) ** 2 + (b - ty) ** 2
            moved.append(current)
            moved_q15.append(current_q15)
            rerotated.append(plain)
        cache, fixed, naive = moved, moved_q15, rerotated
        if step in STEPS:
            samples[step] = tuple(sqrt(z / (DIM * TOKENS)) for z in (lift_sse, q15_sse, naive_sse))
        if step == 10:
            check_attention(bits, offset, query, values, scales, base, cache, fixed, naive)
    assert overflows == 0 and max_x <= X_LIMIT and max_y <= 1
    print(f"PASS  INT{bits:<2} both lifts 0.000% overflow, round peak |dx,dy| {max_x:.5f}, {max_y:.5f}, "
          f"{clips} naive clipped pair writes")
    print("   K     lift RMS    Q15 RMS    naive RMS   naive/lift  (LSB)")
    for k, (lr, qr, nr) in samples.items():
        print(f"  {k:2}     {lr:.5f}     {qr:.5f}     {nr:.5f}      {nr/lr:.2f}x")
    for col in (0, 1):
        lift_rms = [s[col] for s in samples.values()]
        assert max(lift_rms) < 1.2 * min(lift_rms)
        assert 3 < samples[50][2] / samples[50][col] < 7


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions.")
    check_factorization()
    check_inverses()
    check_guard()
    print(f"Synthetic RoPE, d={DIM}, pairs={len(OMEGA)}, base={BASE}, tokens={TOKENS}")
    for bits in BITS:
        check_relocations(bits)
    print("PASS  all Track 91 checks")


if __name__ == "__main__":
    main()
