# Decay-potential tile skipping in QFN chunk-WY prefill

Batch 27 · Track 89 · [Lean proofs](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean) · [Reproducible experiments](../qfn_decay_potential_chunk_wy_experiments.py)

**Test the nearest corner of each off-diagonal tile.** At $v_0=16$, the [Track 68](qfn_signed_key_wy_and_tf32_stability.md) sample ceiling $\lVert A^{-1}\rVert_\infty\le9.06$ and unit coupling cap give absolute inverse errors below **4.458e-4** for pure dropping and **7.310e-9** after one correction. The seeded fast and mid reset cases reduce inverse MACs by **2.138×** and **1.713×**. The coherent slow case retains the dense solve. These are synthetic prefill work ratios. The archive contains no measured tile masks.

## What the captures establish

The [live profile](qfn_live_numerical_profile_q4kxl.json) groups 1,728 GDN heads across 36 layers by each head's prefill median $\lambda$. The layer quantiles pool 48 heads × 595 tokens. The separate dynamics summary covers 1,728 × 594 observations and reports $\operatorname{corr}(\lambda,\beta)=-0.676899$. [`check_archives`](../qfn_decay_potential_chunk_wy_experiments.py#L19) reconciles the layer totals with the state SVD groups and the prompt595 partition in the [Batch 20 validation archive](qfn_batch20_outofsample_validation.json).

| Prompt595 group | Head median λ | Heads | Share |
|---|---|---:|---:|
| Fast | < 0.5 | 266 | 15.4% |
| Mid | [0.5, 0.99) | 758 | 43.9% |
| Slow | ≥ 0.99 | 704 | 40.7% |

Twenty layers have $p_{05}(\lambda)<0.05$ and 31 have $p_{01}(\lambda)<0.01$. L0 has 26/48 fast heads and $p_{10}=2.4409\times10^{-9}$, a single log increment of 19.83. L46 has 23/48 fast heads and $p_{10}=0.100696$. A layer quantile gives neither a per-head reset probability nor the locations of resets relative to tile boundaries.

| Full C=64 head-chunks | Count | Max ‖A⁻¹‖∞ | Max κ∞ |
|---|---:|---:|---:|
| prompt595 | 15,552 | 9.05971 | 260.662 |
| held-out | 13,824 | 7.67001 | 232.172 |

The maxima round outward to 9.06 and 260.7 across 29,376 observations. Only the first enters the absolute inverse bound. A deployment needs an applicable inverse cap for the new chunk population. These summaries cannot certify unseen signs, skip rates, downstream readout error or router stability.

## From token distance to log decay

The factorization follows **ERH §19 Lemma a:factor (OpenAI, Dec 11, 2026)**. For $0<\lambda_\tau\le1$ set $dt_\tau=-\log\lambda_\tau$ and $t_i=\sum_{\tau\le i}dt_\tau$. Then

$$
t_i-t_j=\sum_{j<\tau\le i}dt_\tau\ge0,\qquad
\prod_{j<\tau\le i}\lambda_\tau=\exp(-(t_i-t_j)).
$$

The open left endpoint matters. A reset at $j$ preserves the update written at $j$. A reset at $j+1$ erases its contribution. Widening the interval to the left or right can only increase its potential gap. [`potential_gap`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L31) · [`decay_factor`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L37) · [`potential_mono`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L45) · [`nested_gap`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L53) · [`build_chunk`](../qfn_decay_potential_chunk_wy_experiments.py#L186)

**Why a fixed token band fails.** At $\lambda=0.998$, even 63 steps preserve $0.998^{63}=0.88150$ of the decay factor. Keeping only lags below 16 on the coherent $\beta=0.25$ example produces **1.44868** absolute inverse error. A single L0-sized gate can suppress an adjacent contribution by over eight orders of magnitude. The potential distinguishes these cases at any lag. [`check_decode_and_banding`](../qfn_decay_potential_chunk_wy_experiments.py#L355)

For $0\le c<r<4$, tile $(r,c)$ spans rows $16r$ through $16r+15$ and columns $16c$ through $16c+15$. Its attained minimum is

$$
d_{rc}=t_{16r}-t_{16c+15}.
$$

Form one branchless scalar predicate $d_{rc}\ge v_0$ per tile. With $\epsilon=e^{-v_0}$, $|\beta_i|\le\beta_{\max}$ and $\beta_{\max}|k_i^\top k_j|\le1$, every one of its 256 pairs satisfies

$$
e^{-(t_i-t_j)}\le\epsilon,\qquad
|L_{ij}|=|\beta_i k_i^\top k_j|e^{-(t_i-t_j)}
\le\beta_{\max}|k_i^\top k_j|\epsilon\le\epsilon.
$$

A warp assigned one tile can broadcast the result and use uniform predication with zero lane divergence from this decision. Floating-point implementations should round the gap conservatively near threshold. [`tile_minimum`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L79) · [`tile_certificate`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L94) · [`certified_mask`](../qfn_decay_potential_chunk_wy_experiments.py#L214)

If $(r,c)$ passes, so does every $(r',c')$ with $r'\ge r$ and $c'\le c$. One increment $dt_{16m}\ge v_0$ therefore certifies the entire quadrant $c<m\le r$. A literal zero gate starts a new segment. Compare segment IDs first to avoid subtracting infinities. With an exact break at any token $m$, all $i\ge m>j$ have $L_{ij}=0$. The upper-right block already vanishes by causality. Both diagonal blocks invert independently and the inverse has the same crossing zeros. [`endpoints`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L74) · [`skip_closure`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L113) · [`boundary_reset`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L121) · [`lower_system`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L132) · [`unit_lower_inverse`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L139) · [`independent`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L149) · [`hard_break`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L160) · [`check_hard_breaks`](../qfn_decay_potential_chunk_wy_experiments.py#L234)

## Signed-key error budget

Let $E=L_{\rm fast}$ contain exactly the skipped input tiles, $S=I+(L-E)$, $A=S+E$, $X=S^{-1}$, $N=A^{-1}$ and $P=XE$. Use the maximum absolute row sum throughout. For invertible $A,S$, the resolvent identity gives the pure-drop error. Substituting it once gives the quadratic remainder for the one-step Atkinson/Schur correction.

| Approximation | Exact error | Generic norm bound | Proofs |
|---|---|---|---|
| $X$ | $N-X=-XEN$ | $\lVert X\rVert_\infty\lVert N\rVert_\infty\lVert E\rVert_\infty$ | [`drop_identity`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L246) · [`drop_bound`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L264) |
| $X-XEX$ | $N-(X-XEX)=P^2N$ | $(\lVert X\rVert_\infty\lVert E\rVert_\infty)^2\lVert N\rVert_\infty$ | [`correction_identity`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L254) · [`correction_bound`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L271) |

At most $C-B=48$ columns per row can be dropped. Hence $\lVert E\rVert_\infty\le48\epsilon$. At $v_0=16$, $\epsilon<1.13\times10^{-7}$. The triangle inequality and the first bound give $\lVert X\rVert_\infty\le9.06/(1-9.06\cdot48\epsilon)<9.07$. This derives the retained inverse cap from the dense one. [`mask_envelope`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L196) · [`dropped_norm`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L235) · [`signed_safety`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L346)

**Why the correction needs a sharper count.** Even substituting 9.06 for both norms in the generic quadratic bound gives $2.17\times10^{-8}$. Left multiplication by lower-triangular $X$ preserves the strict block support of $E$, with $|P_{ij}|\le\lVert X\rVert_\infty\epsilon$. For a final-block row of $P^2$, the intermediate token can lie in blocks 0, 1 or 2. Those blocks have 0, 16 or 32 possible earlier columns per intermediate token. Thus each row has at most $16(0+16+32)=768$ ordered contributions. Rows in earlier blocks have fewer. [`row_le`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L212) · [`of_rows`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L217) · [`tile_row`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L226) · [`left_cover`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L280) · [`path_count`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L299) · [`two_jump_bound`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L306)

| At v₀ = 16 | Outward-rounded upper bound | Budget |
|---|---:|---:|
| $9.07\cdot9.06\cdot48\epsilon$ | 4.458e-4 | 5e-4 |
| $768(9.07\epsilon)^2\cdot9.06$ | 7.310e-9 | 1e-8 |

At $v_0=4$, even the rounded proxy $82\cdot48e^{-4}=72.0904$ exceeds 70. A large upper bound alone cannot establish failure. A single signed boundary coefficient $L_{16,15}=-e^{-4}$ gives actual drop error $e^{-4}=0.0183156$ with inverse norm below 2. The stress test below also exceeds the corrected budget. [`threshold_constants`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L331) · [`four_failure`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L393) · [`tile_skip_safety`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L378) · [`check_thresholds`](../qfn_decay_potential_chunk_wy_experiments.py#L336) · [`check_errors`](../qfn_decay_potential_chunk_wy_experiments.py#L270) · [`lower_product`](../qfn_decay_potential_chunk_wy_experiments.py#L87)

## Three-level inverse work

Use the [Track 68 tree](qfn_signed_key_wy_and_tf32_stability.md#b-comparison-and-the-shipped-block-solve) of four 16-row solves, two 32-row joins and one 64-row join. A leaf charges $\sum_{i=0}^{15}\sum_{j<i}(i-j)=680$ MACs using inclusive forward substitution. Each join computes $(-YB)X$ for the lower-left block $B$ and solved diagonal blocks $X,Y$. Dense work is $4(680)+4(16^3)+2(32^3)=84{,}640$ MACs. This counts the specified arithmetic schedule. The [shipped ROCm audit](qfn_empirical_trained_qfn_mi50_audit.md#L914) reports 0.668 ms for the PF595 inverse stage, about 0.3% of prefill. It supplies no hardware instruction count for a skipped kernel.

Let $s$ count skipped inputs among the six strict lower tiles. Let $h$ count the root input columns with at least one retained tile in rows 2 and 3. Each retained sibling costs two tile products. Each retained root input feeds two products in $-YB$, and each live intermediate column feeds four in $(-YB)X$. The exact count and dense ratio are

$$
M=2720+[2(6-s)+4h]4096,\qquad
\frac{84640}{M}=\frac{2645}{85+256(6-s)+512h}.
$$

| s | h | Inverse MACs | Dense / retained |
|---:|---:|---:|---:|
| 0 | 2 | 84,640 | 1.0000× |
| 1 | 2 | 76,448 | 1.1072× |
| 2 | 2 / 1 | 68,256 / 51,872 | 1.2400× / 1.6317× |
| 3 | 2 / 1 | 60,064 / 43,680 | 1.4092× / 1.9377× |
| 4 | 1 / 0 | 35,488 / 19,104 | 2.3850× / 4.4305× |
| 5 | 1 / 0 | 27,296 / 10,912 | 3.1008× / 7.7566× |
| 6 | 0 | 2,720 | 31.1176× |

The rows cover all 14 closed masks. Paths through retained tiles can create inverse fill-in. Deleting only $(3,0)$ can leave a nonzero inverse there. The implementation preserves those paths and checks all 64 input masks against a fresh scalar inverse. [`schedule_exact`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L453) · [`speedup_ratio`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L464) · [`mac_endpoints`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L473) · [`forward`](../qfn_decay_potential_chunk_wy_experiments.py#L99) · [`tree_inverse`](../qfn_decay_potential_chunk_wy_experiments.py#L111) · [`removed`](../qfn_decay_potential_chunk_wy_experiments.py#L147) · [`closed`](../qfn_decay_potential_chunk_wy_experiments.py#L152) · [`check_schedule`](../qfn_decay_potential_chunk_wy_experiments.py#L156)

The ratios exclude detection, memory traffic and the optional correction. A preselected dense path adds zero solve FLOPs and gives identical results. Dynamically testing six corners still costs work. For single-token decode the strict triangle is empty, the inverse is the identity and the key projection and outer update still require $2d^2$ MACs in the recurrence model. [`slow_fallback`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L483) · [`decode_unchanged`](../MLResearch/QFNDecayPotentialChunkWYTileSkip.lean#L494)

## Reproducible checks

Seed 89027 selects exactly 64 or 32 positions without replacement across ten 64-token chunks. Fast and mid gates elsewhere are uniform on $[0.20,0.48]$ and $[0.74,0.985]$, with $\beta=0.96-0.6\lambda$ and normalized eight-dimensional keys. The finite-reset variant uses L0's measured p10. The signed stress uses alternating scalar unit keys, $\beta=0.08$ except 0.896 at each tile's last token, and $\lambda=1$ except $e^{-a}$ at 16, 32 and 48. [`reset_population`](../qfn_decay_potential_chunk_wy_experiments.py#L313) · [`signed_stress`](../qfn_decay_potential_chunk_wy_experiments.py#L329)

| Synthetic case | n | v₀ | Mean skips | Inverse MAC ratio | Max ‖N‖∞ | Max drop | Max corrected |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fast, 10% zeros | 10 | 16 | 3.30 | 2.138× | 1.29762 | 3.546e-9 | 7.154e-26 |
| Mid, 5% zeros | 10 | 16 | 2.90 | 1.713× | 1.97936 | 0 | 0 |
| Fast, 10% L0 p10 | 10 | 16 | 3.20 | 2.095× | 1.28399 | 6.841e-9 | 5.400e-26 |
| Slow coherent | 1 | 16 | 0 | 1.000× | 1.99205 | 0 | 0 |
| Signed, a = 4 | 1 | 4 | 6 | 31.118× | 9.00253 | 9.063e-3 | 1.640e-4 |
| Signed, a = 4 | 1 | 16 | 0 | 1.000× | 9.00253 | 0 | 0 |
| Signed, a = 16 | 1 | 16 | 6 | 31.118× | 8.99347 | 5.565e-8 | 6.076e-15 |

Errors compare binary64 tree outputs with the dense tree on identical inputs. Every solve also agrees with independent scalar substitution to within 2e-13 in absolute row sum. Tiny differences measure agreement between these computations. The inverse MAC ratio divides total dense work by total retained work for each group. A separate rational 64-row case checks both identities exactly with an interior zero at 7 and finite jumps at 16 and 48. [`identity`](../qfn_decay_potential_chunk_wy_experiments.py#L75) · [`sub`](../qfn_decay_potential_chunk_wy_experiments.py#L79) · [`norm`](../qfn_decay_potential_chunk_wy_experiments.py#L83) · [`check_exact`](../qfn_decay_potential_chunk_wy_experiments.py#L244) · [`check_chunk`](../qfn_decay_potential_chunk_wy_experiments.py#L294) · [`experiments`](../qfn_decay_potential_chunk_wy_experiments.py#L372)

The following commands check all 26 public theorems, their documentation and the stdlib suite from the repository root.

```bash
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNDecayPotentialChunkWYTileSkip.lean
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; printf '\n#lint only docBlame\n#lint only docBlameThm\n'; } |
  lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_decay_potential_chunk_wy_experiments.py
```
