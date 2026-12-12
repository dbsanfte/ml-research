# Batch 26 · Track 86 · Pricing skewed ExpertOverlay and MTP decode

At **128 of 512 experts**, the held-out request's prefill placement served **73.4207%** of its decode slots. Uniform routing prices **2.822×** the resulting linear spill cost. In the layer example below that changes the preferred strategy. Pricing accepted tokens also changes the preferred draft depth and pipeline topology.

## Planner at the pinned revision

The reference is [llaminar/llaminar, qfn-megakernels at ff587b6073](https://github.com/llaminar/llaminar/commit/ff587b6073). These are pairwise comparisons between feasible candidates with other costs held fixed. All times below are model inputs or calculations.

| C++ site | Quantity to revisit |
|---|---|
| `PlanningWeightServiceModel.cpp:372`, `PlanningRequestCostModel.cpp:954` | `expert->uniformExpectation(rows)` supplies uniform routed work and overlay dispatch/return traffic. |
| `PlanningRequestCostModel.cpp:834–861` | The apportioned whole-expert barrier uses the Dubhashi–Ranjan negative-association argument under uniform routing to price the expected maximum. |
| `PlanningRequestCostModel.cpp:1409–1419` | `decode += draft_hops * mtp_hop` charges draft work on top of single-row decode with no acceptance credit. |

## Hot placement and the overlay decision

Let $p_i$ be the probability that a random routed **slot** selects expert $i$. For ten distinct routes per token this is the inclusion probability divided by ten. Sort in decreasing order, normalize to one, and let $H=\sum_{i<C}p_i$ and $u=C/E$. For equal-size experts, replacing a selected expert outside the prefix with an omitted prefix expert can only increase or preserve hit mass. The exact surplus is

$$
EH-C=\sum_{i<C}\sum_{j\ge C}(p_i-p_j)\ge0.
$$

One strict cross pair suffices, in particular $p_{C-1}>p_C$ at an interior cut. Both endpoints give equality. For $H<1$, uniform cold compute and PCIe payload each cost $\rho=(1-u)/(1-H)\ge1$ times their actual linear charges. At $H=3/4$ and $u=1/4$, **$\rho=3$**. At full hits the true spill is zero and the ratio is undefined. Fixed launch costs, unique weight fetches and migration need separate terms.

With $L=t_{cold}+t_{pcie}>0$ the incremental all-spill penalty, $T_{ov}(h)=t_{hot}+(1-h)L$. Uniform pricing selects slower PipelineParallel (PP) exactly when

$$
T_{ov}(H)<T_{pp}<T_{ov}(u)
\quad\Longleftrightarrow\quad
u<1-\frac{T_{pp}-t_{hot}}{L}<H.
$$

The interval has width $(H-u)L$. The experiment uses $(t_{hot},t_{cold},t_{pcie},T_{pp})=(120,150,10,180)$ µs/layer. Uniform overlay costs 240 µs. **Hits above 62.5% flip the decision**. Ties are excluded.

The [live profile](qfn_live_numerical_profile_q4kxl.json) reports mean decode Gini 0.875923 and top-50 share 0.770668 over 48 layers and 63 steps. The following realized hits come from [Batch 20](qfn_batch20_outofsample_validation.json), `track63b_cross_prompt_residency_and_rescues.by_C.128`. A placement learned on other traffic has no top-C guarantee on this request.

| Placement → decode | Hit | $\rho$ | Overlay µs | Preferred strategy |
|---|---:|---:|---:|---|
| prompt595 prefill → held-out | 0.501008 | 1.503 | 199.84 | PP |
| Pooled base → held-out | 0.606788 | 1.907 | 182.91 | PP |
| prompt595 prefill → own | 0.742272 | 2.910 | 161.24 | Overlay |
| Held-out prefill → own | 0.734207 | 2.822 | 162.53 | Overlay |
| Warm LRU → held-out | 0.786895 | 3.519 | 154.10 | Overlay before migration |

## Zipf sensitivity and apportioned barriers

The [Python suite](../planner_skewed_overlay_mtp_experiments.py) sums all 512 weights $r^{-s}$ directly. It also caps slot mass at $1/10$ and redistributes excess proportionally to unsaturated ranks. The last four columns use the capped law. Each tier has four identical participants. IDs follow rank order to stress contiguous slices. Ratios are rounded.

| $s$ | Raw $H$ | Raw $\rho$ | Capped $H$ | Capped $\rho$ | Hot peak/mean ID → LPT | Cold peak/mean ID → LPT |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .2500 | 1.000 | .2500 | 1.000 | 1.000 → 1.000 | 1.000 → 1.000 |
| .50 | .4841 | 1.454 | .4841 | 1.454 | 1.875 → 1.012 | 1.291 → 1.000 |
| .70 | .6104 | 1.925 | .6104 | 1.925 | 2.322 → 1.003 | 1.417 → 1.000 |
| .80 | .6757 | 2.312 | .6757 | 2.312 | 2.552 → 1.000 | 1.482 → 1.000 |
| .90 | .7388 | 2.872 | .7364 | 2.845 | 2.761 → 1.006 | 1.547 → 1.000 |
| 1.00 | .7971 | 3.696 | .7859 | 3.504 | 2.917 → 1.002 | 1.613 → 1.000 |
| 1.10 | .8479 | 4.930 | .8307 | 4.430 | 3.070 → 1.004 | 1.680 → 1.000 |

Fitting the capped curve only at the held-out prefill-to-decode $H(128)$ gives $s=0.895725$. It predicts .404195 at 16 and .807938 at 192, versus .288844 and .828495 observed. This is a capacity prior. One hit rate cannot identify a routing law.

For participant masses $q_i$ totaling $Q>0$, imbalance is $\max_i q_i/(Q/m)\ge1$, with equality exactly at equal loads. Longest processing time first (LPT) assigns each expert in descending mass order to a lightest participant. The load spread stays below or equal to the largest tier expert $p_{max}$. Summing over the other $m-1$ participants gives

$$
\max_i q_i^{LPT}\le Q/m+(1-1/m)p_{max}\le Q/m+p_{max}.
$$

If the first ID block exceeds the sharper bound, LPT strictly lowers the peak mean. **The stochastic barrier can move differently.** For $N$ slots and counts $X_i$, $N\max_i q_i\le\mathbb E[\max_i X_i]$. To test this, partition $[0,10)$ into lengths $10p_i$ at capped $s=.9$. One shared uniform offset $U\in[0,1)$ selects the ten distinct intervals containing $U+j$ for $j=0,\ldots,9$. Integrating every offset interval gives the following synthetic one-row example in slots.

| Tier | Peak mean ID → LPT | Expected peak ID → LPT |
|---|---:|---:|
| Hot | 5.0822 → 1.8513 | 5.0822 → 3.0789 |
| Cold | 1.0195 → 0.6590 | 1.0195 → 1.4626 |

## Acceptance and tail-stage ranking

For accepted prefix length $A\le D$, let $\alpha_j=\Pr(A\ge j)$, so $1\ge\alpha_1\ge\cdots\ge\alpha_D\ge0$. Summing the prefix indicators gives $E_D=1+\sum_{j=1}^D\alpha_j$ expected emissions including the correction or bonus. With unclipped transactions, verifier time $V(M)$ and exposed draft time $d$ per hop, the blind price, transaction time and time per token are

$$
B_D=V(1)+Dd,\quad W_D=V(D+1)+Dd,\quad T_D=W_D/E_D.
$$

Higher survival reduces $T_D$ at fixed positive work. For $V(1)>0$, MTP beats single-row decode exactly when $E_D>W_D/V(1)$. For topologies a and b with their own depths, blind pricing prefers b while a wins per token exactly when

$$
B_b-V_a(1)<D_a d_a<W_b E_a/E_b-V_a(D_a+1).
$$

At equal depth and survival, $D(d_a-d_b)$ must lie strictly between the one-row and batched verifier savings of a over b.

The suite interpolates the [QFN TP2 roofline](qfn_mtp_branching_strategy.md#cuda-on-rtx-3090-sm86) at widths 1/8/16 (7.25/14.78/21.81 ms). It assumes $d_a=0.50$ ms and constant conditional acceptance $r$, hence $\alpha_j=r^j$. Selected costs in ms/token follow. The best depths over 0–15 are **1, 2, 4, 12** respectively. Blind pricing always favors depth zero here.

| $D$ | Blind | $r=.40$ | $r=.60$ | $r=.80$ | $r=.95$ |
|---:|---:|---:|---:|---:|---:|
| 0 | 7.250 | 7.250 | 7.250 | 7.250 | 7.250 |
| 1 | 7.750 | 6.304 | 5.516 | 4.903 | 4.526 |
| 2 | 8.250 | 6.668 | 5.307 | 4.263 | 3.646 |
| 3 | 8.750 | 7.375 | 5.504 | 4.057 | 3.228 |
| 4 | 9.250 | 8.216 | 5.878 | 4.032 | 2.996 |
| 7 | 10.750 | 10.975 | 7.437 | 4.393 | 2.716 |
| 12 | 13.250 | 15.104 | 10.083 | 5.328 | 2.586 |
| 15 | 14.750 | 17.586 | 11.727 | 6.032 | 2.618 |

At $D=3,r=.8$, a emits 2.952 tokens on average. Give b a cheaper tail ($d_b=.20$ ms) and $V_b(M)=7.75+2(M-1)$ ms. Blind pricing ranks a's 8.750 behind b at depth zero (7.750) and three (8.350). Effective pricing puts **a at 4.057** ahead of both (7.750 and 4.861).

## C++ changes to evaluate

1. **Share one per-layer route estimate across both cost models.** Count inclusion slots by phase and expert ID. Smooth sparse observations toward a capped Zipf prior with known rank order, or uniform with unknown order. Sum mass on the candidate's actual IDs. Price $k\cdot rows\cdot(1-H)$ spill slots and separate dispatch, return, migration and distinct weight reads.
2. **Compare feasible placements.** Try LPT alongside current slicing, respecting memory limits. Replay grouped top-k traces by width to estimate the expected maximum and exposed link time. Retain the uniform negative-association calculation only where its assumptions hold.
3. **Rank by committed progress.** For each topology and depth, measure physical verifier width, tail hops and state publication. Estimate survival from eligible accepted-prefix histograms by workload. Include depth zero, account for EOS and budget clipping, and validate predicted winners on held-out total wall time divided by total emitted tokens.

## Lean theorem map and reproduction

[Lean module](../MLResearch/PlannerSkewedOverlayAndMTPCost.lean) · `MLResearch.PlannerSkewedOverlayAndMTPCost`

| Result | Public theorems |
|---|---|
| Placement and dominance | `topC_optimal`, `hit_bounds`, `hit_surplus`, `chebyshev_hit`, `strict_hit_iff`, `strict_hit_of_drop` |
| Spill and PP | `cold_overcharge`, `qfn_overcharge`, `overlay_gap`, `overlay_inversion_iff` |
| Participant loads | `mean_le_peak`, `imbalance_exact`, `peak_mean_le_expected_peak` |
| Greedy assignment | `lpt_mass`, `lpt_balance`, `lpt_mean_add_max`, `lpt_beats_contiguous` |
| Prefix law | `tails_valid`, `emitted_eq_expectation`, `emitted_bounds` |
| Decode pricing | `effective_antitone`, `effective_strict`, `mtp_breakeven_iff`, `heterogeneous_inversion_iff`, `tail_distortion_iff` |

```bash
lake env lean --trust=0 -DwarningAsError=true MLResearch/PlannerSkewedOverlayAndMTPCost.lean
python3 planner_skewed_overlay_mtp_experiments.py
```
