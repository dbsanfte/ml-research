# Heterogeneous pipeline placement and shared host bandwidth

Batch 26 · Track 85 · [Lean proofs](../MLResearch/PlannerHeterogeneousTopologyAndContention.lean) · [Reproducible experiments](../planner_heterogeneous_topology_contention_experiments.py)

**Search the stage count and the split together.** With 48 layers of 512 MiB each, the modeled CUDA + ROCm + CPU rig favors two GPUs for 256 generated tokens. At 64 prefill chunks and four generated tokens, putting just two layers on the CPU wins. With 768 MiB layers the two GPUs cannot hold the model together, and adding the second GPU to a GPU + CPU pipeline removes 18 CPU layers.

## Planner baseline

The supplied pin is `llaminar/llaminar@qfn-megakernels`, commit `ff587b6073`.

- [AutomaticOrchestrationCandidates.cpp, lines 1013–1014](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/AutomaticOrchestrationCandidates.cpp#L1013-L1014) takes the width count when constrained and otherwise chooses two stages. [Lines 293–354](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/AutomaticOrchestrationCandidates.cpp#L293-L354) use `automaticPipelineLayerCountsWeighted`, adjust for fixed tail weights and add seven eighths only for a heterogeneous pair.
- [PlanningRequestCostModel.cpp, lines 135–175](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningRequestCostModel.cpp#L135-L175) and [1378–1405](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningRequestCostModel.cpp#L1378-L1405) price chunk-pipelined prefill with `pipelinedPrefillSeconds` and sum the stages for serial decode. [Lines 634–663](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningRequestCostModel.cpp#L634-L663) add four host-staging legs.

The pinned source was unavailable locally. The Python comparison reconstructs the supplied `automaticPipelineLayerPartitions` behavior. It keeps raw quotas and an alternative subtracting fixed tail MiB from the last memory weight. Positive floors are corrected by largest quota deficit or excess, breaking ties by index. Mixed backends qualify for eighths. Both searches reject candidates exceeding net caps and score survivors identically. These rounding and tail conventions are modeling choices. All timings below are synthetic.

## What the proofs establish

For $K\ge2$, assign integer counts $1\le x_i\le U_i$ with $\sum_i x_i=L$. Require each $U_i\ge1$ and $K\le L\le\sum_i U_i$. Set $T_i=a_ix_i+b_i$ with $a_i>0$, $b_i\ge0$, $D=\sum_i T_i$ and $B=\max_i T_i$. Fixed stage work includes embeddings, the output head or MTP. For $C\ge1$ identical chunks and $N\ge0$ serial decode passes the shared-time model gives

$$
M=D+(C-1)B+H,\qquad J=M+ND.
$$

Each stage waits for its preceding stage on the same chunk and its own preceding chunk. Induction on this recurrence gives one fill plus $C-1$ bottleneck intervals. Request overhead $H$ is split-independent for a fixed topology.

| Lean theorem map | Result |
|---|---|
| `exchange`, `two_stage_optimal` | A feasible move from $j$ to faster $i$ saves $a_j-a_i$. For two stages the fast count is $\min(U_0,L-1)$. |
| `greedy_exists`, `greedy_optimal` | Give each stage one layer, then saturate by ascending $a_i$. Subtracting the price at the first deficit from all slopes proves global optimality, including ties. |
| `pipelined_prefill`, `joint_exact`, `optimal_exists` | Exact completion recurrence, joint cost and existence of a discrete optimum. |
| `harmonic_lower`, `harmonic_attained` | Summing $x_i+b_i/a_i\le B/a_i$ gives $B\ge h=(L+\sum_i b_i/a_i)/\sum_i(1/a_i)$. Equal times at $x_i^*=(h-b_i)/a_i$ attain the relaxation. |
| `round_feasible`, `round_balanced` | Floors and ceilings bracket the target sum. Filling between them preserves positivity, caps and $L$, raising the peak by at most $\max_i a_i$ from any feasible continuous point. |
| `generation_tradeoff`, `prefill_tradeoff` | For strictly increasing slopes and every $k$, the total on the $k$ fastest stages weakly increases with $N$ and weakly decreases with $C$, holding the other fixed. Increasing $N$ reduces or preserves $D$. Increasing $C$ reduces or preserves $B$. |
| `generation_saturates`, `prefill_balances` | Beyond finite pairwise cost crossovers, all optimizers are greedy for large $N$ with strict slopes, or exact integer min-max solutions for large $C$. |

The harmonic split is feasible only if all quotas lie in $[1,U_i]$. With binding bounds a trial peak $t$ is feasible exactly when $t\ge\max_i(a_i+b_i)$ and $\sum_i\min(U_i,(t-b_i)/a_i)\ge L$. Floor each quotient for integer feasibility. Rounding a constrained continuous optimum still gives the additive bound relative to **that** optimum. These monotonicity results assume fixed stages and common timing coefficients. An intermediate stage's own count can move either way.

## Three independent 48-layer witnesses

Decode units have zero fixed overhead. The Lean statements include universal bounds over competing splits.

| Theorem | Slopes and limiting caps | Restricted choice | Optimum | Cost ratio |
|---|---|---|---|---|
| `memory_only_failure` | $(1,10)$, GPU cap 40 | 24∶128 GB weights give 8+40, cost 408 | 40+8, cost 120 | exactly 3.400× |
| `eighth_ladder_failure` | $(1,12)$, GPU cap 46 | best eighth 42+6, cost 114 | 46+2, cost 70 | 1.629× |
| `two_stage_limit_failure` | $(1,2,12)$, caps $(24,20,64)$ | best pair 24+0+24, cost 312 | 24+20+4, cost 112 | 2.786× |

The first row isolates memory weighting. Adding eighths improves it to 36+12 at cost 156. In the last row the two GPUs fit only 44 layers, so every admitted pair needs at least 24 CPU layers even with an exact partitioner.

## Exact search and benchmark

The Python DP allows separate prefill and decode times $p_i(x),d_i(x)$. For each ordered device subset, a state records assigned layers and current prefill peak. Adding $x$ layers to stage $i$ adds $p_i(x)+Nd_i(x)$ and updates the peak by maximum. At equal assigned count a lower peak with no worse additive cost and tie-break wins for every suffix. Finish with $(C-1)$ times the peak plus $H$. At most $KL$ distinct peaks give $O(K^2L^3)$ candidate transitions per order before pruning. A seeded exhaustive composition search using the event recurrence matched the DP on 360 small cases, including 99 rejections.

Each ordered subset uses one device per stage. The last device also pays 1536 MiB and 2500/420 µs for tail work. Each boundary costs 35 µs per chunk or token.

| Device | Memory / reserved (GiB) | Per layer, prefill / decode (µs) | Fixed, prefill / decode (µs) |
|---|---:|---:|---:|
| G · RTX 3090 | 24 / 4 | 1180 / 150 | 360 / 40 |
| A, B · MI50 each | 16 / 2 | 1850 / 235 | 450 / 65 |
| H · CPU socket | 128 / 16 | 10400 / 1700 | 850 / 140 |

Request times are in milliseconds. The ratio compares the automatic pair with the best DP order across $K=2,3,4$ as available.

| Rig | Layers × MiB | $C,N$ | Automatic pair | Exact pair | Best DP order and counts | Best ms | Auto / best |
|---|---|---|---:|---:|---|---:|---:|
| GH | 48 × 512 | 4, 256 | 7315.440 | 5574.060 | GH 40+8 | 5574.060 | 1.312× |
| GAH | 48 × 512 | 4, 256 | 2444.330 | 2368.770 | GA 40+8 | 2368.770 | 1.032× |
| GAH | 48 × 512 | 64, 4 | 2395.160 | 2395.160 | AGH 18+28+2 | 2272.290 | 1.054× |
| GAH | 48 × 768 | 4, 256 | 12562.080 | 11695.140 | AGH 18+26+4 | 4255.110 | 2.952× |
| GAH | 48 × 768 | 64, 4 | 16242.360 | 15058.620 | AGH 18+26+4 | 3008.730 | 5.398× |
| GABH | 80 × 768 | 4, 256 | 29568.560 | 26952.740 | ABGH 18+18+26+18 | 12072.680 | 2.449× |
| GABH | 80 × 768 | 64, 4 | 40441.640 | 36575.420 | ABGH 18+18+26+18 | 12475.640 | 3.242× |

The script also compares forced widths. For GAH at 48 × 768 MiB and $(4,256)$, forcing three stages with memory proposals alone costs 17947.060 ms. Increasing the stage limit without improving the split can miss the gain.

## Transfer overlap and shared DDR

`striped_exact` and `striped_bound` apply the same recurrence to $S\ge1$ equal stripes on independent D2H and H2D engines. Each H2D waits for its own D2H. For full-message leg times $d,u$,

$$
T_S=\max(d,u)+\min(d,u)/S\le(1+1/S)\max(d,u).
$$

With both legs positive and $S\ge2$ this strictly beats $d+u$. `symmetric_speedup` and `symmetric_limit` give $2-2/(S+1)\to2$ for equal legs. `staged_round_trip` stripes the two directions separately and serializes their totals. This ideal schedule assumes sufficient buffering and negligible per-stripe overhead.

`shared_ddr_bound` and `shared_ddr_strict` combine the CPU and PCIe time floors with conservation of bytes at one memory controller of bandwidth $W>0$.

$$
T\ge\max\left(T_{\rm cpu},T_{\rm pcie},(B_{\rm cpu}+B_{\rm dma})/W\right).
$$

The bound tightens strictly iff the combined DDR time exceeds both other terms. It is a necessary resource floor. In the separate transfer test, 8 stripes reduce the four-leg link estimate from 18 to 11.875 ms. With CPU time 12 ms, 880 MB of CPU reads and four 60 MB host legs at 80 GB/s, the floor rises from 12 to **14 ms**.

## C++ recommendations

1. Preserve explicit widths. For automatic PP, enumerate admissible ordered groups through at least four stages. Subtract KV, scratch and fixed tail bytes before testing caps. Seed with greedy decode and rounded water filling, then run the exact DP using measured per-stage rates.
2. In `PlanningRequestCostModel.cpp`, gate striping on independent paths, copy engines and pinned buffers. Measure startup cost and supported stripe sizes. Keep the serial fallback and simulate partial final chunks separately.
3. Group CPU expert reads, mapped traffic and host DMA by socket and overlap interval. Charge actual controller traffic once per read or write. Compare the shared floor with the link schedule, then validate end-to-end predictions against held-out traces before enabling the change.

Run from the repository root.

```sh
lake env lean --trust=0 -DwarningAsError=true MLResearch/PlannerHeterogeneousTopologyAndContention.lean
python3 planner_heterogeneous_topology_contention_experiments.py
```
