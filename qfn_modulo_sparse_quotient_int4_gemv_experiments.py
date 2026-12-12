"""Track 90. Exact integer tests and synthetic GEMV at measured QFN crest factors."""

import json
import math
import random
import struct
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import fmean

PROFILE = Path(__file__).resolve().parent / "docs" / "qfn_live_numerical_profile_q4kxl.json"
SEED = 9027
TOKENS, ROWS = 8, 8
METHODS = ("INT4", "INT8", "Q8_0", "Modulo4")


def check_profile():
    """Read the measured statistics separately from the synthetic activation models."""
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    assert profile["schema"] == "qfn.live_numerical_profile.v1"
    arch = profile["architecture"]
    assert (arch["n_layers"], arch["hidden_dim_d"], arch["hc_flattened_dim"]) == (48, 2560, 10240)
    a = profile["package_a_hyperconnections_residuals_ple"]
    b = profile["package_b_moe_router_experts_lmhead"]
    c = profile["package_c_gdn_state_svd_and_qsa_12L"]
    layer = b["swiglu_and_inter_expert_cancellation_8L"][0]
    routed = layer["prefill"]["swiglu_routed"]
    assert (layer["layer"], routed["n_vectors"], routed["crest"]["mean"]) == (0, 480, 12.6681)
    freq = "most_frequent_top16_channels"
    gdn = dict(c["gdn_oproj_cross_layer_outliers"][freq])
    qsa = dict(c["qsa_cross_layer_outliers"][freq])
    assert [gdn[i] for i in (951, 482, 728, 199)] == [25, 14, 13, 13]
    assert [qsa[i] for i in (951, 482, 728)] == [7, 8, 7]
    ple = []
    for phase, tokens, crest, count, energy in (
        ("prefill", 595, 38.752, 35, 0.10291),
        ("decode", 63, 48.498, 36, 0.12111),
    ):
        geom = a["ple_layer1"][phase]["ple_total_geom"]
        assert (geom["T"], geom["crest"]["mean"]) == (tokens, crest)
        ids = geom["top8_channels"]
        assert len(set(ids)) == 8 and all(0 <= i < arch["hc_flattened_dim"] for i in ids)
        ple.append(geom)
        persist = a["layer_persistence"][phase]
        trunk = persist["Trunk_mean4"]
        assert (trunk["n_layers"], dict(trunk[freq])[951]) == (48, count)
        if phase == "prefill":
            for family, table in (("GDN_o_proj", gdn), ("QSA_o_proj", qsa)):
                assert all(table[i] == k for i, k in persist[family][freq])
        final = a["final_norm"][phase + "_geom"]
        assert (final["top8_channels"][0], final["top8_channel_energy_fracs"][0]) == (2187, energy)
        print(f"  {phase} PLE crest {crest:.3f}, trunk 951 {count}/48, FINAL_NORM 2187 {energy:.3%}")
    print(f"PASS profile, L00 PF SwiGLU crest {routed['crest']['mean']:.4f}, "
          "PF top-16 counts GDN 951/482/728/199 = 25/14/13/13, QSA 951/482/728 = 7/8/7")
    return routed["crest"]["mean"], ple


def split(q, n):
    radix = 1 << q
    g = (n + radix // 2) // radix
    return n - radix * g, g


def encode(q, a):
    z, sparse = [], []
    for i, n in enumerate(a):
        low, high = split(q, n)
        z.append(low)
        if high:
            sparse.append((i, high))
    return z, sparse


def dot(w, x):
    return sum(u * v for u, v in zip(w, x, strict=True))


def integer_row(q, w, a, z, sparse):
    """Return exact GEMV and maximum prefix magnitudes for the two reductions and merge."""
    body = correction = body_peak = corr_peak = 0
    for u, low in zip(w, z, strict=True):
        body += u * low
        body_peak = max(body_peak, abs(body))
    for i, g in sparse:
        correction += w[i] * g
        corr_peak = max(corr_peak, abs(correction))
    result = body + (correction << q)
    assert result == dot(w, a)
    return result, (body_peak, corr_peak << q, abs(result))


def check_integers():
    """Every INT16 activation by every INT4 weight, plus a complete signed digit table."""
    inputs = range(-32768, 32768)
    for q in (2, 3, 4, 8):
        radix, half = 1 << q, 1 << (q - 1)
        # Each congruence class has exactly one signed representative.
        representatives = {z % radix: z for z in range(-half, half)}
        assert len(representatives) == radix
        for n in inputs:
            z, g = split(q, n)
            assert z + radix * g == n and -half <= z < half
            assert z == representatives[n % radix] and g == (n - z) // radix
            assert abs(z) == min(n % radix, -n % radix)
            assert abs(g) <= (abs(n) + half) // radix
            assert (g == 0) == (-half <= n < half)
            if q == 4 and abs(n) <= 119:
                assert -7 <= g <= 7
            for w in range(-8, 8):
                assert w * n == w * z + ((w * g) << q)
        # Exhaust all candidate pairs capable of representing an INT16 input.
        for g in range(split(q, inputs[0])[1], split(q, inputs[-1])[1] + 1):
            for z in range(-half, half):
                assert split(q, z + radix * g) == (z, g)
        for start in range(0, len(inputs), 256):
            a = inputs[start:start + 256]
            z, sparse = encode(q, a)
            integer_row(q, [i % 16 - 8 for i in a], a, z, sparse)
        print(f"PASS q={q}, all INT16 x INT4 products, unique signed pairs and 256 sparse rows")
    assert split(4, 120) == (-8, 8) and split(4, -120) == (-8, -7)
    w = [-8] * 16384
    peaks = []
    for n in (-127, -8, 120, 127):
        a = [n] * len(w)
        peaks.append(integer_row(4, w, a, *encode(4, a))[1])
    limits = tuple(map(max, zip(*peaks)))
    assert limits == (1048576, 16777216, 16646144)
    assert sum(limits[:2]) == 17825792 < (1 << 31) - 1
    print("PASS K=16384 INT32 extremizers, dense / shifted / combined", limits)


def check_cut_rank():
    """For a 2 x 2 identity block, the determinant remains odd for every tested G."""
    for q in (2, 3, 4, 8):
        radix = 1 << q
        for a, b, c, d in product(range(-8, 8), repeat=4):
            determinant = (1 - radix * a) * (1 - radix * d) - radix**2 * b * c
            assert determinant % radix == 1
    print("PASS identity minor with every signed INT4 correction matrix of size 2 x 2")


def nearest(x):
    """Match Mathlib round, including negative half-integers."""
    lo = math.floor(x)
    return lo + (x - lo >= 0.5)


def effective_bits(q, k, d, b_idx, b_g):
    return q + Fraction(k * (b_idx + b_g), d)


def check_packing(z, sparse, index_bits):
    """Round-trip packed signed nibbles and fixed-width records with known entry count."""
    assert len(z) % 2 == 0
    dense = bytes((lo & 15) | ((hi & 15) << 4) for lo, hi in zip(z[::2], z[1::2]))
    width = index_bits + 4
    records = sum(((i << 4) | (g & 15)) << (j * width) for j, (i, g) in enumerate(sparse))
    used = width * len(sparse)
    side = records.to_bytes((used + 7) // 8, "little")

    def signed(x):
        return ((x + 8) & 15) - 8

    assert [signed(b >> offset) for b in dense for offset in (0, 4)] == z
    bits = int.from_bytes(side, "little")
    for i, g in sparse:
        assert ((bits >> 4) & ((1 << index_bits) - 1), signed(bits)) == (i, g)
        bits >>= width
    assert bits == 0
    payload = effective_bits(4, len(sparse), len(z), index_bits, 4) * len(z)
    assert 0 <= 8 * (len(dense) + len(side)) - payload < 8


def check_budgets():
    for q in (2, 3, 4, 8):
        endpoint = (1 << (q - 1)) - 1
        for m in (Fraction(1), Fraction(3, 5)):
            step = m / endpoint
            for i in range(-300, 301):
                y = Fraction(i, 2)
                z, g = split(q, nearest(y))
                e = y - z - (1 << q) * g
                assert -Fraction(1, 2) <= e < Fraction(1, 2)
                assert abs(step * e) <= step / 2
                if abs(step * y) <= m:
                    assert g == 0
            tie = Fraction(1, 2)
            assert 32 * (step * (nearest(tie) - tie))**2 == 32 * (step / 2)**2
        for k in range(101):
            assert (effective_bits(q, k, 100, 12, 4) < 8) == (k * 16 < 100 * (8 - q))
    assert [effective_bits(4, k, 1000, 12, 4) for k in (10, 15, 250)] == [
        Fraction("4.16"), Fraction("4.24"), 8]
    # Peak 7 is exact on the uniform grid, while a cap of 2 puts it on a half-step.
    s = Fraction(2, 7)
    assert nearest(Fraction(7)) == 7 and abs(7 - s * nearest(7 / s)) == s / 2
    assert split(4, nearest(Fraction(71, 10))) == (7, 0)  # above cap 7, no carry
    print("PASS exact half-step, SSE, non-monotone realized error and payload crossovers")


def check_roofline():
    # A 2560 x 2560 nibble matrix costs 1280 byte-vector reads. Normalize X to one.
    w, old, new = 1280, 1, Fraction("4.16") / 8
    gamma = Fraction(11, 10)
    threshold = (gamma - 1) * w / (old - gamma * new)
    for batch in (1, 299, 300, 595, 1280, 4096):
        for compute in (0, w + batch - 1, w + batch, 2 * (w + batch)):
            base = w + batch * old
            packed = max(w + batch * new, compute)
            assert (packed < base) == (compute < base)
            assert (gamma * packed < base) == (batch > threshold and gamma * compute < base)
            assert (max(w, batch * new, compute) < max(w, batch * old)) == (max(w, compute) < batch)
            if batch == 1:
                assert base / packed <= 1 + Fraction(1, w)
    print(f"PASS modeled shared-link speedup >1.1x requires B > {float(threshold):.3f} "
          "and compute headroom")


def power(x):
    return math.fsum(v * v for v in x)


def synthetic(rng, d, token, crest=None, ple=None):
    """Use unit RMS and explicit spikes for heavy tails. Leave Gaussian draws untouched."""
    if crest is None:
        return [rng.gauss(0, 1) for _ in range(d)]
    if ple is None:
        # Two independent projections through SiLU and multiplication, plus one peak.
        x = []
        for _ in range(d):
            u, v = rng.gauss(0, 1), rng.gauss(0, 1)
            x.append(u * v / (1 + math.exp(-u)))
        ids = [rng.randrange(d)]
        amplitudes = [crest]
    else:
        ids = ple["top8_channels"]
        x = [rng.gauss(0, 1) for _ in range(d)]
        remainder = d * ple["top8_energy_mean"] - crest**2
        amplitudes = [crest] + [math.sqrt(remainder / 7)] * 7
    for i in ids:
        x[i] = 0
    scale = math.sqrt((d - power(amplitudes)) / power(x))
    x = [v * scale for v in x]
    for j, (i, magnitude) in enumerate(zip(ids, amplitudes, strict=True)):
        x[i] = magnitude * ((-1)**token if j == 0 else rng.choice((-1, 1)))
    assert math.isclose(power(x), d) and max(map(abs, x)) == crest
    if ple is not None:
        assert math.isclose(sum(sorted((v * v for v in x))[-8:]) / d, ple["top8_energy_mean"])
    return x


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def q8_blocks(x):
    """Model Q8_0 with binary32 scaling, ties away from zero and a binary16 step."""
    assert len(x) % 32 == 0
    blocks, decoded = [], []
    for start in range(0, len(x), 32):
        block = list(map(fp32, x[start:start + 32]))
        s = fp32(max(map(abs, block)) / 127)
        inv = fp32(1 / s) if s else 0.0
        codes = [math.floor(abs(fp32(v * inv)) + 0.5) * (-1 if v < 0 else 1) for v in block]
        assert max(map(abs, codes)) <= 127
        stored = struct.unpack("<e", struct.pack("<e", s))[0]
        blocks.append((start, stored, codes))
        decoded.extend(stored * a for a in codes)
    return blocks, decoded


def check_q8():
    block = [127.0, 0.5, -0.5] + [0.0] * 29
    blocks, decoded = q8_blocks(block + [0.0] * 32 + [1.0] * 32)
    assert decoded[:3] == [127.0, 1.0, -1.0] and decoded[32:64] == [0.0] * 32
    assert blocks[2][1] != 1 / 127 and decoded[-1] == 127 * blocks[2][1]
    print("PASS Q8_0 signed ties, zero block and binary16 scale rounding")


def benchmark(name, rng, d, target=None, ple=None):
    """Aggregate squared errors over the same eight tokens and same eight weight rows."""
    weights = [[rng.randrange(-8, 8) for _ in range(d)] for _ in range(ROWS)]
    norms = [math.sqrt(power(row)) for row in weights]
    act_sse, row_sse = [0.0] * 4, [0.0] * 4
    act_power = row_power = 0.0
    crests, rates, ratios, counts = [], [], [], []
    index_bits = (d - 1).bit_length()
    peaks = (0, 0, 0)
    max_g = stress_g = stress_a = 0
    for token in range(TOKENS):
        x = synthetic(rng, d, token, target, ple)
        rms = math.sqrt(power(x) / d)
        peak = max(map(abs, x))
        crests.append(peak / rms)
        # Explicit no-split control. Otherwise use at least two RMS and cap contrast at 17.
        body = peak if target is None else max(2 * rms, peak / 17)
        assert 0 < body <= peak
        ratios.append(peak / body)
        s4, s8, s = peak / 7, peak / 127, body / 7
        a4, a8, a = ([nearest(v / step) for v in x] for step in (s4, s8, s))
        assert max(map(abs, a4)) == 7 and max(map(abs, a8)) == 127 and max(map(abs, a)) <= 119
        z, sparse = encode(4, a)
        assert all(-8 <= low <= 7 for low in z)
        assert all(abs(x[i]) > body and -7 <= g <= 7 and g != 0 for i, g in sparse)
        check_packing(z, sparse, index_bits)
        assert len(sparse) * (body / rms)**2 < d
        if target is None:
            assert not sparse and z == a4
        else:
            assert sparse
        max_g = max(max_g, max((abs(g) for _, g in sparse), default=0))
        counts.append(len(sparse))
        rate = effective_bits(4, len(sparse), d, index_bits, 4)
        assert rate < 8 and rate * d == 4 * d + len(sparse) * (index_bits + 4)
        rates.append(rate)
        if ple is not None:
            # A policy with no 17x guard cannot promise an INT4 carry, even on these crests.
            high = nearest(peak * 7 / (2 * rms))
            stress_a = max(stress_a, high)
            stress_g = max(stress_g, split(4, high)[1])
            assert high > 127 and split(4, high)[1] > 7

        recovered = z.copy()
        for i, g in sparse:
            recovered[i] += 16 * g
        assert recovered == a
        blocks, q8 = q8_blocks(x)
        decoded = ([u * s4 for u in a4], [u * s8 for u in a8], q8, [u * s for u in recovered])
        act_power += power(x)
        for j, (values, step) in enumerate(zip(decoded, (s4, s8, None, s), strict=True)):
            errors = [u - v for u, v in zip(values, x, strict=True)]
            sse = power(errors)
            act_sse[j] += sse
            if step is not None:
                assert max(map(abs, errors)) <= step / 2 + 1e-12
                assert sse <= d * (step / 2)**2 + 1e-12
        assert math.isclose((s4 / s)**2, (peak / body)**2)
        for row, norm in zip(weights, norms, strict=True):
            reference = math.fsum(u * v for u, v in zip(row, x, strict=True))
            row_power += reference**2
            result, lane_peaks = integer_row(4, row, a, z, sparse)
            peaks = tuple(map(max, zip(peaks, lane_peaks)))
            block_dot = math.fsum(scale * dot(row[i:i + 32], codes) for i, scale, codes in blocks)
            outputs = (s4 * dot(row, a4), s8 * dot(row, a8), block_dot, s * result)
            for j, (output, step) in enumerate(zip(outputs, (s4, s8, None, s), strict=True)):
                assert math.isclose(output, dot(row, decoded[j]), rel_tol=1e-10, abs_tol=1e-9)
                err = output - reference
                row_sse[j] += err**2
                if step is not None:
                    assert abs(err) <= norm * math.sqrt(d) * step / 2 + 1e-10

    assert all(p <= limit < 2**31 - 1 for p, limit in zip(peaks, (1048576, 16777216, 16646144)))
    if target is None:
        assert 3 < fmean(crests) < 4
        assert (act_sse[0], row_sse[0], max_g) == (act_sse[3], row_sse[3], 0)
    else:
        assert act_sse[3] < act_sse[0] and row_sse[3] < row_sse[0]
    print(f"{name}  d={d}, crest={fmean(crests):.3f}, peak/body={fmean(ratios):.3f}, "
          f"mean K={fmean(counts):.3f}, index={index_bits}, max |g|={max_g}, peaks={peaks}")
    if ple is not None:
        print(f"  Unguarded 2 RMS positive peak needs a={stress_a}, g={stress_g}")
    for j, bits in enumerate((4, 8, 8.5, fmean(rates))):
        print(f"  {METHODS[j]:8} {bits:.4f} b/el"
              f"   activation rel-L2 {math.sqrt(act_sse[j] / act_power):7.3%}"
              f"   GEMV rel-L2 {math.sqrt(row_sse[j] / row_power):7.3%}")
    print(f"PASS {name}, realized INT4/modulo activation SSE ratio {act_sse[0]/act_sse[3]:.3f}x")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep verification assertions enabled")
    routed, phases = check_profile()
    check_integers()
    check_cut_rank()
    check_budgets()
    check_roofline()
    check_q8()
    rng = random.Random(SEED)
    print(f"Synthetic GEMV, seed {SEED}, {TOKENS} tokens x {ROWS} rows per regime")
    benchmark("SwiGLU PF", rng, 640, routed)
    for phase, geom in zip(("PF", "DEC"), phases, strict=True):
        benchmark(f"PLE {phase}", rng, 10240, geom["crest"]["mean"], geom)
    benchmark("Gaussian", rng, 1024)
    print("PASS all Track 90 checks")


if __name__ == "__main__":
    main()
