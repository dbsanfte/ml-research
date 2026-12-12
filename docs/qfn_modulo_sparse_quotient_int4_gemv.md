# Track 90 · Two-error centered-modulo INT4 GEMV for QFN superchannels

**Batch 27.** Quantize once at the body scale, store a signed INT4 digit for every lane and send only nonzero carries. Both paths read the same quantized weights. Recombining their integer dot products gives **zero ULP difference from the wide integer reference**. On synthetic rows calibrated to the QFN crests, the activation payload was 4.014–4.514 bits per lane and activation SSE fell by 10.55–46.74× relative to uniform INT4. INT8 and block-32 Q8_0 retained higher accuracy. [Lean module](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean) · [Verification suite](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py)

## What the capture establishes

The [Q4_K_XL profile](./qfn_live_numerical_profile_q4kxl.json) summarizes one CPU FP32 reference run with 595 prefill (PF) and 63 decode (DEC) tokens. Package B reports **12.6681** mean crest across 480 routed SwiGLU vectors sampled at L00 PF. This is a layer-specific measurement. Packages A and C give the following anchors. [Profile checks](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L18) · [Identity trunk and superchannels](./qfn_identity_hc_and_superchannel_quant.md#ple-seeding-and-persistence)

| Statistic | PF | DEC |
|---|---:|---:|
| PLE mean peak/RMS | 38.752 | 48.498 |
| PLE mean energy fraction in token top eight | .59158 | .85918 |
| Trunk layers with channel 951 in top 16 | 35/48 | 36/48 |
| FINAL_NORM energy fraction at channel 2187 | .10291 | .12111 |

In PF, GDN output channels 951, 482, 728 and 199 occur in the top 16 at 25, 14, 13 and 13 of 36 layers. QSA output channels 951, 482 and 728 occur at 7, 8 and 7 of 12 layers. These counts motivate a sparse path. They do not determine the number of nonzero carries on a token. The profile contains summaries, so all codec comparisons below use constructed activations.

## From two errors to one rounding step

[Arithmetic tensor geometry, Theorem 1.1](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L220-L253) bounds a planar spectral quantity for a product of shared indices with a dyadic approximation, a divisible term and a small norm error. [Theorem 2.1](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L402-L441) lower-bounds the **matrix rank across a cut**. With integral approximation and zero norm error, removing the divisible term preserves at least the target cut rank $r$. Lean proves this case given the paper's $I_r$ block. Subtracting $2^qG$ leaves that block equal to the identity modulo two, so its determinant is odd. General real activations need no shared-index hypothesis. The GEMV saving comes from sparse support of $G$ and makes no low-rank assumption. [Cut-rank proof](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L108) · [Exhaustive two-by-two minors](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L133)

In grid units write $Y=x/s$, $a=\lfloor Y+1/2\rfloor$ and $E=Y-a$. The paper's divisible term is $2^qG$ in our notation. For $q\ge2$, $M=2^q$, $H=2^{q-1}$, set

$$
G=g(a)=\left\lfloor\frac{a+H}{M}\right\rfloor,\qquad
Z=z(a)=a-Mg(a),\qquad
Y=Z+2^qG+E,\quad |E|\le\tfrac12.
$$

Euclidean division puts $Z$ in $[-H,H)$ for both signs. This interval picks one representative per congruence class, minimizing absolute value with ties at $-H$. For $-H\le a<H$ the carry vanishes and $Z=a$. [Reconstruction](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L46) · [Signed range](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L50) · [Uniqueness](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L58) · [Body](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L67) · [Minimality](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L77) · [Two-error identity](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L213)

If $|a|\le B$, then $|g(a)|\le\lfloor(B+H)/M\rfloor$. At $q=4$, $|a|\le119$ gives $-8\le z\le7$ and $|g|\le7$. $120=-8+16\cdot8$ needs a wider carry, while $-120=-8+16(-7)$ fits. With $s=m/7$, a peak at most $17m$ suffices for two signed nibbles. [Carry bound](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L88) · [INT4 endpoints](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L98) · [Real cap](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L257) · [Digit encoder](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L59)

## One weight row, two integer reductions

Let $S=\{i:g(a_i)\ne0\}$. For $q=4$ and every integer weight row,

$$
w\cdot a=\sum_i w_i z(a_i)+16\sum_{i\in S}w_i g(a_i).
$$

Apply the body scale **once after the integer merge**. Identical final conversion gives identical bits. The reference uses the same wide codes and weight row. The identity does not recover floating input or weight precision. For affine block weights such as Q4_K, apply the identity within each scale group and also to the all-ones row for the offset term. Group scales, offsets and floating reduction order still matter. [Sparse factorization](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L136) · [Shared scale](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L147) · [Integer row test](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L79)

[LLM.int8()](https://arxiv.org/abs/2208.07339) routes outlier feature dimensions through a 16-bit matrix multiplication. Here the dense term includes every lane, and the sparse term reuses integer weight codes without dequantizing outlier columns to FP16. [Block-32 Q8_0](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c#L254-L275) assigns a separate binary16 scale to each 32 signed bytes, costing 8.5 bits per lane. Its dot product must respect those block scales. [Q8_0 model](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L256) · [Scale, tie and zero-block tests](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L272)

For $K\le16384$, $|w_i|\le8$, $|a_i|\le127$, the absolute bounds are **1,048,576** dense, **16,777,216** shifted and **16,646,144** fully merged. Independent prefixes sum to at most 17,825,792 in magnitude, below $2^{31}-1$. The proof allows $|g|=8$ for accumulator safety. A positive 8 still needs a wider storage format. Python exhausts all INT16 inputs and signed INT4 weights at $q=2,3,4,8$, enumerates candidate signed pairs, checks filtered dots and attains the three row bounds. [INT32 proof](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L169) · [Exhaustive tests](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L93)

## Precision budgets and crest

Write $P=\max_i|x_i|$, choose $0<m\le P$, and use $\Delta_{\rm uni}=P/(H-1)$ or $\Delta_{\rm body}=m/(H-1)$. Each in-cap coordinate rounds to $|a_i|\le H-1$. Thus $S\subseteq\{i:|x_i|>m\}$, possibly strictly, and the uniform grid needs no correction. [Calibration](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L207) · [Support inclusion](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L241)

For either positive step $\Delta$ and $d>0$, let $e_i=\hat x_i-x_i$. Exact reconstruction of the wide code leaves just rounding error, including at every outlier. Cauchy–Schwarz gives

$$
|e_i|\le\Delta/2,\qquad
\mathrm{SSE}\le d(\Delta/2)^2,\qquad
\mathrm{MSE}\le(\Delta/2)^2,\qquad
|w\cdot e|\le\lVert w\rVert_2\sqrt d\,\Delta/2.
$$

The coordinate and row **bounds** improve by $P/m$ and the power bounds by $(P/m)^2$. Half-step inputs attain the fixed-grid SSE bound. Calibrating from the same token pins a maximum on the uniform grid. For example, with $P=7$, $m=2$ and INT4, the peak has zero uniform error and body-grid error $1/7$. A deterministic SSE ratio need not equal the bound ratio. [Row and power bounds](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L273) · [Attainment](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L294) · [Grid comparison](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L306) · [Rational checks and counterexample](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L175)

At $m=\beta\,\mathrm{RMS}(x)$, $P/m=\mathrm{crest}/\beta$. Two RMS gives factors 6.334, 19.376 and 24.249 at the three reported mean crests. A positive PLE peak then needs $(a,g)=(136,9)$ PF or $(170,11)$ DEC. The benchmark takes $m=\max(2\,\mathrm{RMS},P/17)$ on heavy tails. This limits the factor to 17 and keeps both digits in INT4. For a nonzero vector, charging each stored carry more than $m^2$ energy gives $|S|\beta^2<d$. [Crest and density](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L335)

## Payload and speed crossover

For $K_{\rm out}=|S|$ and positive record width, the ideal packed rate obeys

$$
b_{\rm eff}=q+\frac{K_{\rm out}}d(b_{\rm idx}+b_g),\qquad
b_{\rm eff}<8\quad\Longleftrightarrow\quad
\frac{K_{\rm out}}d<\frac{8-q}{b_{\rm idx}+b_g}.
$$

With 12-bit indices and 4-bit carries the INT4 crossover is exactly 25%. A cap of at least two RMS guarantees the strict inequality for this record width if both fields fit. At assumed occupancies of 1% and 1.5% the rates are 4.16 and 4.24 bits per lane, saving 48% and 47% of INT8 payload. The capture does not establish these occupancies. Absolute indices need 10 bits for width 640, 12 for 2,560 and 14 for flat PLE at 10,240. Token scale, count, padding, packing and any repeat weight reads are extra. The suite round-trips bytes with a known count and checks the last byte's padding. [General crossover](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L365) · [Concrete rates](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L380) · [Energy criterion](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L389) · [Packing test](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L153)

For one memory link, write $T=\max(W+BX,C)$ where $W$ is one weight read in time units, $X$ the activation transfer per token and $C$ total compute for batch $B$. With $B>0$, $X'<X$ and $C'\ge C$, compression wins exactly when $C'<W+BX$. When the original run is memory bound and $X>\gamma X'$, speedup exceeds $\gamma>1$ exactly when

$$
B>\frac{(\gamma-1)W}{X-\gamma X'},\qquad \gamma C'<W+BX.
$$

For a square 2,560-wide INT4 matrix, $W=1280X$ against an INT8 input. At 4.16 bits per lane a speedup over 1.1× needs at least 300 tokens and enough compute headroom. Prefill or batched decode can amortize weights if the same rows are reused. In memory-bound batch-one decode even free activations give at most $1+1/1280$ times the original speed. With fully independent streams, $\max(W,BX,C)$ stays exactly $W$ when weights strictly dominate both runs. These are resource models. Sparse gathers, index generation, repacking, output traffic and contention require measurement. [Shared link](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L409) · [Batch threshold](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L419) · [Decode bound](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L433) · [Independent streams](../MLResearch/QFNModuloSparseQuotientINT4GEMV.lean#L447) · [Model checks](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L201)

## Synthetic verification

The seed is 9027. Each regime uses eight tokens and one shared matrix of eight random signed INT4 rows. The [640-wide routed expert](./qfn_moe_prefetch_sampling_and_serving.md#L11) uses a SiLU-times-Gaussian body with one injected peak. PLE uses the recorded top-eight positions, one peak and seven equal-magnitude spikes sharing the remaining mean top-eight energy, over a Gaussian background. Both constructions set unit RMS. The Gaussian control uses unmodified draws and deliberately sets $m=P$. This tests the zero-carry case. [Input construction](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L223) · [Four-codec benchmark](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L280)

Each cell gives **activation / GEMV relative L2 error in percent**, pooling squared errors and reference powers before taking the square root. Token grids use Python floating-point scales. Q8_0 uses binary32 encoding arithmetic and the stored binary16 scale for decoding.

| Regime | Crest | Uniform INT4 | Uniform INT8 | Block-32 Q8_0 | Modulo INT4 |
|---|---:|---:|---:|---:|---:|
| SwiGLU PF | 12.668 | 37.414 / 44.074 | 2.853 / 2.917 | .972 / 1.048 | 8.061 / 7.827 |
| PLE PF | 38.752 | 64.159 / 67.123 | 8.794 / 8.252 | 1.042 / .927 | 9.385 / 9.077 |
| PLE DEC | 48.498 | 38.152 / 38.173 | 10.995 / 10.576 | 1.193 / 1.235 | 11.744 / 11.836 |
| Gaussian | 3.550 | 14.727 / 17.258 | .806 / .912 | .532 / .630 | 14.727 / 17.258 |

| Regime | Mean carries | Bits/lane | Max abs carry | Dense / shifted / merged peaks | INT4 / modulo activation SSE |
|---|---:|---:|---:|---:|---:|
| SwiGLU PF | 23.50 | 4.5141 | 3 | 666 / 928 / 918 | 21.542× |
| PLE PF | 8.75 | 4.0154 | 7 | 3,072 / 2,560 / 3,068 | 46.736× |
| PLE DEC | 8.00 | 4.0141 | 7 | 1,176 / 2,576 / 2,361 | 10.554× |
| Gaussian | 0 | 4.0000 | 0 | 791 / 0 / 772 | 1.000× |

The first two peaks include all reduction prefixes. The last is the largest absolute final result. The measured PLE crests alone cannot predict either the SSE gain or the storage cost on held-out tokens.

## Reproduction

Run from the repository root with Lean 4.34.1 and Python 3.10 or later. The [suite entry point](../qfn_modulo_sparse_quotient_int4_gemv_experiments.py#L369) uses only the standard library. The 26 public theorems are checked directly because the aggregate import list is unchanged.

```bash
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNModuloSparseQuotientINT4GEMV.lean
lake env lean -DwarningAsError=true "$module"
{ cat "$module"; echo '#lint only docBlame'; } | lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 qfn_modulo_sparse_quotient_int4_gemv_experiments.py
```
