# PCIe fabric cuts for concurrent planner traffic

Batch 26, Track 84 · [Lean proofs](../MLResearch/PlannerPCIeFabricCutModel.lean) · [Exact Python experiments](../planner_pcie_fabric_cut_model_experiments.py)

Four GPUs on four Gen4 x16 endpoint links can share **one Gen4 x16 uplink**.
For concurrent 64 MiB uploads, the endpoint cuts give 2.129920 ms. The shared
cut requires at least 8.519680 ms. The same switch can carry local peer traffic
with **zero** bytes on that uplink. The distinction depends on both the route
and the simultaneous traffic.

## Model and source map

The target is `Llaminar/llaminar`, branch `qfn-megakernels`, commit
[`ff587b6073`](https://github.com/Llaminar/llaminar/commit/ff587b6073).
The source map uses the supplied line ranges for this revision. Supplementary
line references for encoding, traversal and evaluation were checked against
`b175b9e5d2`. The pinned revision was unavailable for independent verification.

In `MLResearch.PlannerPCIeFabricCutModel`, a path lists child ports from the
host root. Every nonempty prefix is a link, including intermediate bridges,
root ports and any modeled NUMA links. The empty path can hold host RAM.
A CPU, CUDA or ROCm endpoint lies inside a cut exactly when its path starts
with that prefix. For a finite family of directed legs $(u_i,v_i,B_i)$,
let $s_b(u)$ be the membership indicator. With $C_b>0$ bytes/s per direction,

$$
O_b=\sum_{s_b(u_i)=1,\ s_b(v_i)=0} B_i,\qquad
I_b=\sum_{s_b(u_i)=0,\ s_b(v_i)=1} B_i,\qquad
T(F)=\max_b\frac{\max(O_b,I_b)}{C_b}.
$$

The empty maximum is zero. This is the least time satisfying every directional
capacity inequality. Protocol overhead, dependencies and compute can increase
elapsed time. The model assumes routing along the tree. Host staging requires
two explicit legs even if both GPUs share a switch. The comparisons below
assume ideal single-link service $B/C$ for an isolated transfer.

| Planner location at the target revision | Lean results and consequence |
|---|---|
| [PCIeEnumeration.cpp:240–264](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/backends/PCIeEnumeration.cpp#L240-L264) and [PlanningPCIeCommunicationCost.cpp:45–53](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L45-L53) | [`mem_links`](../MLResearch/PlannerPCIeFabricCutModel.lean#L56) includes all prefixes. [`cut_completeness`](../MLResearch/PlannerPCIeFabricCutModel.lean#L112) gives $T_S\le T$ for every subset of the same rated cuts. Strictly slower replacement and registration by bottleneck BDF omit equal-speed uplinks. [`equal_speed_oversubscription`](../MLResearch/PlannerPCIeFabricCutModel.lean#L413) proves $B/C$ versus $PB/C$ for $P>0$. [`four_gpu_sled`](../MLResearch/PlannerPCIeFabricCutModel.lean#L434) proves the strict Gen4 x16 factor of four for $B>0$. |
| [PlanningPCIeCommunicationCost.cpp:67–70](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L67-L70), [82–103](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L82-L103) and [134–149](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L134-L149) | [`subtree_locality`](../MLResearch/PlannerPCIeFabricCutModel.lean#L88) gives $O_b=I_b=0$ when each leg stays on one side. [`treeTime_le_iff`](../MLResearch/PlannerPCIeFabricCutModel.lean#L106) characterizes the floor. [`treeTime_mono`](../MLResearch/PlannerPCIeFabricCutModel.lean#L116) and [`treeTime_homogeneous`](../MLResearch/PlannerPCIeFabricCutModel.lean#L129) cover payload increases on fixed routes and scaling by $a\ge0$. [`treeTime_composition`](../MLResearch/PlannerPCIeFabricCutModel.lean#L144) bounds a combined batch between $\max(T(F),T(G))$ and $T(F)+T(G)$. |
| [PlanningCommunicationCost.cpp:217–249](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningCommunicationCost.cpp#L217-L249) and [432–469](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningCommunicationCost.cpp#L432-L469) | [`common_uplink`](../MLResearch/PlannerPCIeFabricCutModel.lean#L356) proves exact attainment when all commodities leave the same subtree on an equal-rate fabric. [`dual_switch_bisection`](../MLResearch/PlannerPCIeFabricCutModel.lean#L456) gives $2B/C$ for two simultaneous A-to-B pairs, even with reverse traffic. Taking the worst isolated pair gives $B/C$. |
| [PlanningPCIeCommunicationCost.cpp:57](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L57) and [75](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L75), [PlanningRequestCostModel.cpp:610–690](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningRequestCostModel.cpp#L610-L690) and [950–966](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningRequestCostModel.cpp#L950-L966) | The cut API rejects CPU and mixed-backend demands. [`load_bothWays`](../MLResearch/PlannerPCIeFabricCutModel.lean#L167) counts each crossing leg plus its reverse once per direction. [`mixed_vendor_staging`](../MLResearch/PlannerPCIeFabricCutModel.lean#L472) gives $(p+q)B/C$ for $p$ CUDA and $q$ ROCm GPUs each uploading **and** downloading $B$. It exceeds one isolated leg for $p,q>0$ and two serial legs exactly when $p+q>2$. |
| [PlanningPCIeCommunicationCost.cpp:28–32](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L28-L32) and [89–95](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L89-L95) | [`wire_encoding`](../MLResearch/PlannerPCIeFabricCutModel.lean#L319), [`wire_width_strict`](../MLResearch/PlannerPCIeFabricCutModel.lean#L324) and [`wire_speed_strict`](../MLResearch/PlannerPCIeFabricCutModel.lean#L330) give $C=w\,g\,10^9\eta/8$ for width $w$ and rate $g$ GT/s. Efficiency is $8/10$ for Gen1–2 and $128/130$ for Gen3–5. At positive width, a faster generation strictly increases capacity. At every generation, more lanes strictly increase capacity. |

## Collective crossing multiplicities

[PlanningPCIeCommunicationCost.cpp:110–114](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L110-L114)
charges one live payload $B$ each way on a split allreduce. For $B>0$ and
$0<k<P$, the following schedules give exact directional volumes. The
threshold compares **one direction** with $B$.

| Schedule and Lean theorems | Bytes each way | Strictly above $B$ iff |
|---|---:|---|
| Contiguous ring block, [`ring_crossing`](../MLResearch/PlannerPCIeFabricCutModel.lean#L263), [`ring_threshold`](../MLResearch/PlannerPCIeFabricCutModel.lean#L274) | $2(P-1)B/P$ | $P>2$ |
| Reduce/broadcast tree with $m$ crossing edges, [`tree_crossing`](../MLResearch/PlannerPCIeFabricCutModel.lean#L242), [`tree_threshold`](../MLResearch/PlannerPCIeFabricCutModel.lean#L247) | $mB$ | $m>1$ |
| Halving then doubling, $P=2^n$, split by bit $r$, [`halving_doubling_crossing`](../MLResearch/PlannerPCIeFabricCutModel.lean#L286), [`halving_doubling_threshold`](../MLResearch/PlannerPCIeFabricCutModel.lean#L293) | $PB/2^{r+1}$ | $r+1<n$ |
| One balanced sweep, [`allToAll_crossing`](../MLResearch/PlannerPCIeFabricCutModel.lean#L194), [`peerPush_threshold`](../MLResearch/PlannerPCIeFabricCutModel.lean#L227) | $k(P-k)B/P$ | $k(P-k)>P$ |
| PeerPush reduce-scatter and reverse allgather, [`peerPush_crossing`](../MLResearch/PlannerPCIeFabricCutModel.lean#L220), [`peerPush_threshold`](../MLResearch/PlannerPCIeFabricCutModel.lean#L227) | $2k(P-k)B/P$ | $2k(P-k)>P$ |

The ring sends $B/P$ per rank for $P-1$ steps in each of two phases.
Each contiguous run contributes one exit and one entry per step.
Halving visits bits from zero upwards and reverses for doubling. A single
all-to-all sweep sends $B/P$ per ordered pair including the local shard.
Its **sum** across directions equals the two-sweep **directional** volume.
Use the actual schedule and shard sizes when known. These multipliers depend
on placement and algorithm.

## Exact numerical checks

Run `python3 planner_pcie_fabric_cut_model_experiments.py`. The suite walks
routes to their common ancestor and checks the resulting loads against
subtree sums using rational arithmetic. The figures are synthetic wire floors.
The CPU comparisons extend the retained-cut rule to host traffic for analysis.
The rejecting API itself returns no such estimate.

| 64 MiB case | Comparison (ms) | Tree floor (ms) |
|---|---:|---:|
| Four Gen4 x16 GPUs to host, endpoint cuts only | 2.129920 | 8.519680 |
| Two GPUs per switch, worst isolated pair | 2.129920 | 4.259840 |
| Two CUDA and two ROCm, reciprocal staging, one serial pair | 4.259840 | 8.519680 |
| MI50 single upload, Gen3 x16 endpoint versus x8 ancestor | 4.259840 | 8.519680 |

The one-way CUDA-to-ROCm case alone puts $2B$ in each direction on the
shared link. Adding reciprocal sends raises both directions to $4B$.
The x8 ancestor in the MI50 chain is correctly selected for uploads. Local traffic below it
uses the x16 leaves and consumes zero x8 bytes. Gen1–5 x16 capacities are
4, 8, 15.753846, 31.507692 and 63.015385 decimal GB/s. The suite checks
494 nontrivial rank subsets for $P=2\ldots8$ and 15 bit cuts through
32 ranks. For ranks 0 and 1 versus 2 and 3, the ring, binary tree, single
sweep and two-sweep PeerPush carry 1.5, 2, 1 and 2 payloads each way.

## C++ integration

1. In `PCIeEnumeration.cpp`, preserve the endpoint's negotiated width and
   speed before updating legacy bottleneck fields. Export each ordered
   segment as `{domain_bdf, parent, lanes, speed_gts}`. Retain ties and faster
   ancestors. Deduplicate observations by physical link within the host.
2. In `PlanningPCIeCommunicationCost.cpp`, build the rate map from those
   segments. Resolve typed GPU and CPU/NUMA paths with ownership checks.
   Keep native-backend eligibility separate from cut evaluation. For each
   directed leg, skip the common root prefix, then checked-add the live byte
   count to outbound on the source suffix and inbound on the destination
   suffix. The following loop assumes root-first paths, validated link IDs,
   zeroed counters per group and the existing overflow-checked `add` helper.

   ```cpp
   for (const auto& edge : legs) {
       const auto& src = paths.at(edge.source);
       const auto& dst = paths.at(edge.destination);
       auto [u, v] = std::mismatch(src.begin(), src.end(), dst.begin(), dst.end());
       for (; u != src.end(); ++u) out[*u] = add(out[*u], edge.live_bytes);
       for (; v != dst.end(); ++v) in[*v] = add(in[*v], edge.live_bytes);
   }
   ```

   Reuse the existing directional maximum for each qualified link. Preserve missing or conflicting observations as unknown cuts and
   report partial coverage. Require independent capacity evidence for host links.
3. In `PlanningCommunicationCost.cpp`, evaluate reference and candidate
   placements with their known schedules. Feed `max(worst_pair, tree_floor)`
   into the existing pressure ratio and retain the candidate floor. When the
   schedule is unknown, keep the generic allreduce bound and label the uncertainty.
4. In `PlanningRequestCostModel.cpp`, expand a staged copy into GPU-to-RAM
   and RAM-to-GPU legs at the chosen NUMA node. Group all legs that can overlap
   across devices. Price each group with `max(service_estimate, tree_floor)`
   and sum strictly ordered phases. Preserve dependencies and calibrated
   `hostTransfer()` costs. A sum over every serialized leg can already exceed
   the cut floor, so the ratios above apply only to the stated proxies.

Verify the proofs with
`lake env lean --trust=0 -DwarningAsError=true MLResearch/PlannerPCIeFabricCutModel.lean`.
