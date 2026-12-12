# Batch 27 · Track 91 · Bijective three-shear RoPE for relocatable quantized keys

**After 50 relocations, repeated rotation and requantization had 4.35–5.79× the RMS error of lifting.** Both lifting implementations recovered every original integer key, with zero register overflows under the guard scale. At ten moves the cached keys reproduced the dots, softmax weights and context of a fresh encoding exactly. The initial quantization and final rotation still cost accuracy, especially at INT4. [Relocation replay](../qfn_bijective_lifting_rope_kv_experiments.py#L221) · [Attention check](../qfn_bijective_lifting_rope_kv_experiments.py#L188)

**Targeted GO for re-indexable INT8 and INT4 caches.** Keep keys post-RoPE during ordinary decode. For prefix reuse across prompts or StreamingLLM-style window re-anchoring, undo the old transform and apply the new one once. Retain the shared pair scale and enough metadata to reproduce the old quadrant, coefficients and rounding rule. The guarantee concerns position changes of the same underlying key. Changes in hidden state or attention history can invalidate prefix reuse.

**NO-GO for plain single-pass FP16/BF16 RoPE.** With coefficients ready, two parallel MULs feed two parallel FMAs at depth two. Three shear FMAs have depth three plus quadrant selection. Integer updates also need rounding. For $D$ scans of $T$ historical keys with $P>0$ pairs, pre-RoPE storage requires $TP$ pair rotations per scan. Post-RoPE storage requires zero on historical reads. With $B$ individual key moves, the latter wins on modeled rotation work exactly when $2B c_{\rm lift}<DT c_{\rm rot}$. Query and new-key work, traffic and measured GPU latency are outside this comparison. [Arithmetic schedule](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L595) · [Decode break-even](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L609)

## Rotation and inversion

[Paeth (1986), p. 78](https://graphicsinterface.org/wp-content/uploads/gi1986-15.pdf#page=2) gives the three-shear rotation. [Hao and Shi (2001)](https://doi.org/10.1109/78.950787) develop reversible integer matrix factorizations. The Track 91 brief credits *Adelic* (OpenAI, 11 December 2026) §E.3b for the binary-register shear framing and §E.8, `lem:smithsqueeze`, for the Smith guard-bit framing. The proofs below are self-contained.

For $\cos(\theta/2)\ne0$, let $\alpha=-\tan(\theta/2)$ and $\beta=\sin\theta$. With column vectors,

$$
X(\alpha)Y(\beta)X(\alpha)=
\begin{pmatrix}1&\alpha\\0&1\end{pmatrix}
\begin{pmatrix}1&0\\\beta&1\end{pmatrix}
\begin{pmatrix}1&\alpha\\0&1\end{pmatrix}
=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}.
$$

Each determinant is one. The diagonal identity $1-\tan(\theta/2)\sin\theta=\cos\theta$ also controls the first rounding error. [Identity](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L43) · [Coefficients](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L52) · [Pair](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L64) · [Matrix](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L80) · [Determinants](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L90) · [Numerical sweep](../qfn_bijective_lifting_rope_kv_experiments.py#L81)

**The angle interval matters.** At $\theta=\pi/2$, the half-angle tangent equals **1**. For phase $\phi$, take $n$ nearest to $2\phi/\pi$, $k=n\bmod4$ and $\theta=\phi-n\pi/2$. Then $|\theta|\le\pi/4$ and $|\alpha|\le\tan(\pi/8)=\sqrt2-1$. Apply $Q_k$ **first** so the tighter vertical bound always belongs to stored lane two. The four cases $(x,y),(-y,x),(-x,-y),(y,-x)$ preserve both $\ell_\infty$ and squared $\ell_2$ over integers and reals. [Monotonicity](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L95) · [Wide endpoint](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L106) · [Nonzero denominator](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L112) · [Reduced bound](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L117) · [Inverse](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L135) · [Norms](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L141) · [Quarter-turn action](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L147) · [Reduction](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L161) · [Integer reference](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L243) · [Phase table](../qfn_bijective_lifting_rope_kv_experiments.py#L20) · [Signed permutations](../qfn_bijective_lifting_rope_kv_experiments.py#L27)

Let $(x,y)$ now denote the turned pair. Write $x_1=x+f_1(y)$, $y_1=y+f_2(x_1)$, $x_2=x_1+f_3(y_1)$. Subtract the **same** updates in reverse order, then apply $Q_{-k}$. This works for any deterministic integer functions, including unequal lookup tables. Rounding a negated product can get ties wrong. The same inverse works for integer approximations of Givens rotations and, with a sign flip, a two-point normalized Hadamard. Generic rounded transforms need not preserve norms or dots. [Lattice identities](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L198) · [Full inverse](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L223) · [Forward](../qfn_bijective_lifting_rope_kv_experiments.py#L42) · [Reverse](../qfn_bijective_lifting_rope_kv_experiments.py#L51) · [Two-sided random tests](../qfn_bijective_lifting_rope_kv_experiments.py#L108)

## Single-pass error and Smith headroom

Let $e_i$ be each integer increment minus its ideal coefficient times its **actual** source register. Against real rotation of the integer key, in LSBs,

$$
\Delta y=\beta e_1+e_2,\qquad
\Delta x=\cos\theta\,e_1+\alpha e_2+e_3.
$$

For $|e_i|\le\varepsilon$, the two absolute errors are bounded by $(|\beta|+1)\varepsilon$ and $(|\cos\theta|+|\alpha|+1)\varepsilon$. Nearest-integer rounding of exact products gives $\varepsilon=1/2$. Thus $|\Delta y|\le1$ and $|\Delta x|\le(1+\sqrt2)/2\approx1.20711$. [Exact errors](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L305) · [Propagation](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L319) · [Nearest rounding](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L272) · [Uniform bounds](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L338)

For $\max(|x|,|y|)\le M$, the first real shear has magnitude at most $(1+|\alpha|)M$ in its changed lane. The real outputs have Euclidean length at most $\sqrt2 M$. Hence the three integer writes obey

$$
|x_1|\le\sqrt2 M+\tfrac12,\qquad
|y_1|\le\sqrt2 M+1,\qquad
|x_2|\le\sqrt2 M+\tfrac{1+\sqrt2}{2}.
$$

Use $q=2^{b-1}-1$ and scale $s=\mathrm{peak}/((q-2)/\sqrt2)$ for a nonzero block, with a zero block encoded as zeros. Initial rounding permits $M=(q-2)/\sqrt2+1/2$. The largest envelope is $q-2+\sqrt2+1/2<q$. This costs half a range bit plus two output LSBs. At INT4 the peak maps to just four input steps. The inverse retraces these same registers. Bijectivity holds on the lattice and between guarded inputs and their images. A saturating write on arbitrary full-range inputs can destroy it. [Rotated square](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L347) · [Error addition](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L364) · [First write](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L367) · [Smith bounds](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L392) · [Scale](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L404) · [No overflow](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L421)

**Q15 has a different accuracy contract.** Store the nearest coefficient $z$ to $32768c$. Use the signed arithmetic shift `(z*u + 16384) >> 15` with a widened product and bias. The table must satisfy $|z-32768c|\le1/2$ against the ideal coefficient. The local error is at most $1/2+|u|/65536$. The same scale works through INT16. The first error is at most $6/7$ and the next two are at most one each. Even the last envelope is strictly below $q+1$, so the integer result fits. INT16 corner tests reached **1.6197, 1.1648 LSB** in $x,y$, exceeding the exact-coefficient bounds. [Shift proof](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L282) · [Q15 guard](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L437) · [Table](../qfn_bijective_lifting_rope_kv_experiments.py#L59) · [Integer forward](../qfn_bijective_lifting_rope_kv_experiments.py#L64) · [Integer inverse](../qfn_bijective_lifting_rope_kv_experiments.py#L73) · [Corner and axis sweep](../qfn_bijective_lifting_rope_kv_experiments.py#L126)

## What accumulates

Write $F_i$ for the integer encoding at stop $i$. If $C_0=F_0(p)$ and $C_{i+1}=F_{i+1}(F_i^{-1}(C_i))$, then **$C_K=F_K(p)$ for every $K$**. Only the final encoding contributes rotation error. For naive delta rotation, project each additive error back onto a fixed pre-RoPE axis. The resulting errors sum. A bound $\delta$ on each projection gives a sharp $K\delta$ worst case in that additive model. A diagonal second-moment matrix $\sigma^2 I$ gives $\sqrt K\,\sigma$ RMS. Deterministic requantization need not have these moments. [Exact relocation](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L497) · [Uniform error](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L504) · [Rotation composition](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L522) · [Projected sum](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L527) · [Worst case](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L542) · [RMS law](../MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean#L565)

## Deterministic replay

The synthetic Qwen3-style fixture uses 32 Gaussian keys, one scale per key, `head_dim = 128` and 64 frequencies $\omega_j=(10^6)^{-j/64}$. The block moves among 51 offsets in a 262,144-token range. The [QFN main-head fixture](qfn_kv_cache_moonshots.md#geometry-and-ownership) uses 256 lanes, 32 rotary pairs and 192 untouched lanes, with [base $10^7$](qfn_gqa_peel_rope_and_whitney_fmm.md#45--which-rotary-pairs-can-be-frozen). [Reference rotation](../qfn_bijective_lifting_rope_kv_experiments.py#L37) · [Head layout](../qfn_bijective_lifting_rope_kv_experiments.py#L183) · [Seeded run](../qfn_bijective_lifting_rope_kv_experiments.py#L295)

Each width passed 100,000 random full-range triples in **both directions** for both rounding rules using wide temporaries. The maximum matrix discrepancy was $5.39\times10^{-15}$. On guarded keys both lifts had **0.000% overflow**. Across all 51 block positions the nearest-product path peaked at 1.05881 LSB in $x$ and 0.84727 in $y$. The naive baseline starts with rounded absolute rotation, then rotates by the position delta, rounds and clips to the same symmetric range. It clipped 12 pair writes at INT4 and zero elsewhere.

Each cell gives **nearest lifting / Q15 lifting / naive** coordinate RMS in LSBs against real absolute rotation of the same integer keys before RoPE. The last column divides naive RMS by nearest lifting RMS at 50 moves. [RMS](../qfn_bijective_lifting_rope_kv_experiments.py#L170) · [Relocations](../qfn_bijective_lifting_rope_kv_experiments.py#L221)

| Width | 1 move | 5 moves | 10 moves | 50 moves | Ratio |
|---|---|---|---|---|---:|
| INT4 | .320 / .320 / .350 | .304 / .304 / .556 | .311 / .311 / .709 | .310 / .310 / 1.349 | 4.35× |
| INT8 | .365 / .364 / .411 | .361 / .361 / .698 | .366 / .366 / .950 | .363 / .363 / 1.997 | 5.50× |
| INT12 | .357 / .357 / .406 | .362 / .362 / .709 | .357 / .356 / .962 | .359 / .360 / 2.048 | 5.71× |
| INT16 | .354 / .369 / .413 | .357 / .377 / .720 | .362 / .374 / .972 | .359 / .375 / 2.078 | 5.79× |

At ten moves the query is at the next position. Both encodings exactly match their respective fresh runs. The table measures **nearest lifting / naive** against real rotation after restoring scale. Dots are unscaled, probabilities use $\operatorname{softmax}(q^\top k/\sqrt{128})$ and the context is $PV$ with fixed real values. These errors exclude the initial key quantization. [Attention](../qfn_bijective_lifting_rope_kv_experiments.py#L160) · [Metrics](../qfn_bijective_lifting_rope_kv_experiments.py#L174) · [Fresh equality and oracle comparison](../qfn_bijective_lifting_rope_kv_experiments.py#L188)

| Width | Dot RMS | Softmax L1 | Context RMS |
|---|---:|---:|---:|
| INT4 | 3.335 / 4.448 | .1496 / .4445 | .04170 / .1694 |
| INT8 | .1277 / .3215 | .00960 / .02176 | .00361 / .00627 |
| INT12 | .00838 / .02219 | .000580 / .001727 | .000135 / .000608 |
| INT16 | .000468 / .001180 | .0000361 / .0000792 | .0000116 / .0000251 |

## Reproduction

All 26 public theorems were checked directly with Lean 4.34.1 at trust zero. Their combined dependencies are `propext`, `Classical.choice` and `Quot.sound`. The [repository audit](../scripts/Audit.lean) additionally requires umbrella imports. This standalone check leaves the umbrella unchanged.

```sh
lake env lean -DwarningAsError=true MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean
lake env lean --trust=0 -DwarningAsError=true MLResearch/QFNBijectiveLiftingRoPEQuantKV.lean
python3 qfn_bijective_lifting_rope_kv_experiments.py
```
