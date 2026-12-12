# Noise-robust orchestration selection and dominance

**Batch 26 · Track 87** · [Lean proofs](../MLResearch/PlannerNoiseRobustSelectionAndDominance.lean) · [Reproducible experiments](../planner_noise_robust_selection_experiments.py)

The target is `llaminar/llaminar@qfn-megakernels`, commit `ff587b6073`, [AutomaticOrchestrationPlanner.cpp, lines 295–327](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/AutomaticOrchestrationPlanner.cpp#L295-L327). The available checkout at `b175b9e` has the same comparison at those lines. The revision pin comes from the supplied planner excerpt.

## What changes the winner

The planner first compares estimated request seconds $\hat T$. For positive finite binary64 values, `==` requires identical bits. Only then does it maximize the secondary key $K$, reading the table from left to right.

| Hint matches | Distinct compute endpoints | [ObservedPeerGroupQuality](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/ObservedPeerGrouping.h) | Peer identities | Serialized config |
|---|---|---|---|---|
| More | Fewer | Higher, rewarding mutual cliques and shorter observed PCIe paths | Smaller | Smaller |

If two plans have true time $T^*$ and $\hat T_i=T^*+e_i$, then $e_{\rm split}<e_{\rm clique}$ selects the split in either order, even with a strictly worse key. Independent, identically distributed continuous errors give each strict ordering probability $1/2$. Small timing errors in `PlanningWeightServiceModel` or `PlanningInterconnectCostMatrix` can therefore decide the result before topology enters. These are synthetic error models, with no hardware jitter estimate inferred here.

A local absolute tolerance $\epsilon$ also fails. For times $(8,6,4)$, descending keys $A>B>C$ and $\epsilon=3$, the adjacent gaps defer to the key, while the outer gap forces the cheaper plan. Thus $A$ beats $B$, $B$ beats $C$ and $C$ beats $A$. The fold in `consider(slot)` can return any of them.

## Freeze the cutoff, then maximize the key

Use one fixed catalog of admitted, priced plans $S$ with stable IDs. Compute one of

$$
F_\delta=\{i\in S:\hat T_i\le(1+\delta)\min_{j\in S}\hat T_j\},\quad
F_{\rm int}=\{i\in S:L_i\le\min_{j\in S}U_j\}.
$$

Within the chosen frontier maximize $(K_i,-\hat T_i,-\mathrm{id}_i)$ lexicographically. The minimizer of the first pass qualifies because $\hat T>0$, $\delta\ge0$ and $L\le U$. The fixed rank is transitive and injective on IDs. Its unique maximum is invariant under list permutations, including reordered batches. Empty input yields no winner. At $\delta=0$ the finalists are exactly the estimated minimizers. For identical costs and keys, both Lean selectors use canonical ID. The original C++ retains the first such row, so literal equality with that behavior requires those rows to denote the same plan or to arrive in canonical order.

**Relative noise.** Assume $(1-\eta)T_i^*\le\hat T_i\le(1+\eta)T_i^*$ for all plans, $0\le\eta<1$. Let $t=\min T^*$ and let $i$ attain it. For $\delta\ge2\eta/(1-\eta)$,

$$
\hat T_i\le(1+\eta)t\le(1+\delta)(1-\eta)t\le(1+\delta)\min\hat T.
$$

Every true optimum qualifies. Opposite extreme errors at equal truth show that the threshold is necessary. For **any** $\delta\ge0$ the winner $w$ satisfies

$$
(1-\eta)T_w^*\le\hat T_w\le(1+\delta)\min\hat T\le(1+\delta)(1+\eta)t.
$$

**Interval coverage.** If every $T_i^*\in[L_i,U_i]$, then $L_i\le t\le\min U$ at every optimum. With $d_i=U_i-L_i$ and $D=\max d_i$,

$$
T_w^*\le U_w=L_w+d_w\le\min U+d_w\le\min U+D\le t+2D.
$$

The last step uses the optimum's upper endpoint. Missing intervals default to $[\hat T,\hat T]$, requiring exactness for coverage. Statistical intervals give the theorem on the event of simultaneous coverage.

**Scope of recovery.** In either case $K_w\ge K_i$ for every true optimum $i$. A unique best key wins when all true times tie, or when it beats every other finalist. A slower finalist with a higher key can win in a mixed pool. The tight regret witnesses below do exactly this. A topology improvement increases $K$ when hints and footprint tie.

**Pruning.** For fixed prefill $p$, per-token decode $d$ and $n>0$, compare $p+nd$. If $p_a\le p_b$, $d_a\le d_b$, $K_a\ge K_b$, with one strict, then $a$ has strictly smaller time or wins an exact tie by key. Whenever $b$ reaches a relative frontier, $a$ also qualifies and outranks it. Removing $b$ preserves the minimum and the winner. Before admission or evaluation this requires a certificate that $a$ remains feasible and the phase and key inequalities hold for the actual workload. If decode depends on the horizon, certify each horizon. For interval pruning also check $L_a\le L_b$ and $U_a\le U_b$. A failed admission or a noisy proxy alone cannot justify pruning.

## Reproduction

Run `python3 planner_noise_robust_selection_experiments.py`. Seed 2687 gives 100,000 independent TP2 pairs with true time 1, equal hints and footprint, and independent uniform relative errors in $[-0.005,0.005]$. There were zero exact ties. Inverting the error inequalities gives $[L,U]=[\hat T/(1+\eta),\hat T/(1-\eta)]$.

| Policy | Cross-switch wins | Inversions |
|---|---:|---:|
| Exact equality | 49,984 | 49.984% |
| Relative, $\delta=2/199$ | 0 | 0% |
| Covering intervals | 0 | 0% |

For the permutation tests $\eta=1/3$, $\delta=1$ and $\epsilon=3$. These deliberately large gaps make the cycle visible. The three true costs are 6. The five-plan test uses $(\hat T,K_{\rm quality})$ equal to $P(7,3),Q(7,3),R(8,3),S(4,1),X(9,4)$. The first four true costs are 6 and $X$ has true cost 9. Both frontiers exclude $X$, then time eliminates $R$ and ID resolves $P,Q$.

| Input order | Exact | Pairwise | Relative | Interval |
|---|---|---|---|---|
| ABC | C | C | A | A |
| ACB | C | B | A | A |
| BAC | C | C | A | A |
| BCA | C | A | A | A |
| CAB | C | B | A | A |
| CBA | C | A | A | A |
| All 120 orders of PQRSX | S × 120 | P × 21, Q × 21, S × 32, X × 46 | P × 120 | P × 120 |

Both frontiers were invariant in 6/6 and 120/120 orders. The suite also checks $\delta=0$ against the exact fold. The following boundary tests use rational arithmetic and both encounter orders.

| Construction | Measured | Sharp bound |
|---|---|---|
| True times 1, estimates $1\pm1/200$, better key reads high | Recovers at $2/199$, fails $10^{-9}$ below | $\delta_{\min}=2/199$ |
| Optimum reads $1+\eta$, stronger key reads $(1+\delta)(1+\eta)$ at its lower error endpoint | $T_w^*/t=40401/39601\approx1.020201510$ | $(1+\delta)(1+\eta)/(1-\eta)$ |
| $[1,1.01]$, $[1.01,1.02]$, truths 1 and 1.02, stronger second key | $T_w^*=1.02$, additive regret 0.02 | $\min U+D=1.02$, $2D=0.02$ |

## C++20 integration

Keep the caller's evaluation, capacity handling, diagnostics and counts. Add `<limits>`, `<utility>` and `<vector>`. Beside `std::optional<PricedCandidate> best;`, before `consider`, add the following request-local state. The default uses the **illustrative** $\eta=1/200$, hence $199\hat T_i\le201\min\hat T$. Cross multiplication keeps the closed boundary exact for binary64 input with the indicated wider type and strict floating-point semantics.

```cpp
using Wide = long double;
using Limits = std::numeric_limits<Wide>;
static_assert(std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53 &&
              Limits::radix == 2 && Limits::digits >= 61 &&
              Limits::max_exponent >= 1032 && Limits::min_exponent <= -1021);
struct Row { PricedCandidate priced; Wide test; };
std::vector<Row> rows;
Wide cutoff = Limits::max();
const auto band = [](const PricedCandidate& x) {
    const Wide t = x.cost.requestSeconds();
    return std::pair{199 * t, 201 * t};
};
```

For a different rational $\delta=p/q$, return `{q*t, (q+p)*t}` with positive $q$ and enough precision for the integer factors. Use `{t,t}` for zero. For the interval policy return the actual frozen `std::pair<Wide,Wide>{L,U}` from the evaluator's evidence. The default products also represent the inverted uniform intervals up to a common positive scale. On platforms without the required precision use exact rational comparisons.

Replace **only lines 295–327** inside `consider` with this first pass. The cutoff can only decrease, so a row failing now can be dropped immediately.

```cpp
PricedCandidate priced{std::move(*candidate), std::move(cost)};
const auto [lo, hi] = band(priced);
if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi)
    throw std::invalid_argument("Invalid planner bounds");
cutoff = std::min(cutoff, hi);
if (lo <= cutoff) rows.push_back({std::move(priced), lo});
```

After all flushes, the failure rethrow and the no-proposals check, insert the second pass immediately before `if (!best)`. The last two comparisons complete the canonical ID after config and physical identities. This assumes strategy, discovery mapping and preceding fields identify a unique plan. If the catalog distinguishes further records, append its immutable ID there.

```cpp
const auto better = [&](const PricedCandidate& x, const PricedCandidate& y) {
    const auto& a = x.candidate;
    const auto& b = y.candidate;
    const auto& options = automatic->options();
    const auto ha = hintMatches(a, options), hb = hintMatches(b, options);
    if (ha != hb) return ha > hb;
    const auto na = computeEndpoints(a), nb = computeEndpoints(b);
    if (na != nb) return na < nb;
    const auto qa = peerQuality(a), qb = peerQuality(b);
    if (qa != qb) return qa > qb;
    const auto ia = peerIdentities(a), ib = peerIdentities(b);
    if (ia != ib) return ia < ib;
    const auto ca = serializeOrchestrationConfig(a.config());
    const auto cb = serializeOrchestrationConfig(b.config());
    if (ca != cb) return ca < cb;
    const auto ta = x.cost.requestSeconds(), tb = y.cost.requestSeconds();
    if (ta != tb) return ta < tb;
    if (a.strategy() != b.strategy()) return a.strategy() < b.strategy();
    return a.membership().discoveryRanks() < b.membership().discoveryRanks();
};
for (auto& row : rows)
    if (row.test <= cutoff && (!best || better(row.priced, *best)))
        best.emplace(std::move(row.priced));
```

The algorithm evaluates each plan once and scans at most $|S|$ stored rows. Worst-case storage is $O(|S|)$ admitted records. A single winner per batch loses information when a later minimum excludes the batch winner but leaves another batch member eligible. Keep the cutoff and rows across `flush()` calls. Preserve the existing empty-admission error and final reporting. A positive budget explicitly allows hints and endpoint count as well as topology to override small measured differences.

## Lean theorem map

All names are in `MLResearch.PlannerNoiseRobustSelectionAndDominance`. `Catalog` maps canonical natural-number IDs to records. `plannerKey` uses order-preserving ranks for the observed quality, identities and configuration.

| Result | Public theorems |
|---|---|
| Two failures | `jitter_inversion`, `preferEps_cycle` |
| Existence and unique maximal rank | `rank_injective`, `rank_strict_total_order`, `mem_frontier`, `frontier_nonempty`, `selectFrontier_exists`, `selectFrontier_iff` |
| Invariance and exact fold | `selectFrontier_perm`, `selectFrontier_zero`, `selectFrontier_zero_original` |
| Recovery | `frontier_key_le`, `select_of_best_key`, `relative_recovery`, `interval_recovery`, `relative_no_inversion`, `interval_no_inversion` |
| Sharp threshold and regret | `recovery_threshold_tight`, `relative_regret`, `relative_regret_tight`, `interval_regret`, `interval_regret_tight` |
| Pruning | `prune_dominated`, `pareto_dominance`, `pareto_prune` |

```sh
lake env lean --trust=0 -DwarningAsError=true MLResearch/PlannerNoiseRobustSelectionAndDominance.lean
```
