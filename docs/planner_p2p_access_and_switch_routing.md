# Directed P2P access and shared switch cuts

Batch 26 · Track 88 · [Lean proofs](../MLResearch/PlannerP2PAccessAndSwitchRouting.lean) · [Python experiments](../planner_p2p_access_switch_routing_experiments.py)

**Choose a physical route before testing cut membership.** Four 1 GB transfers on one switch can require either zero or 4 GB in each uplink direction. Even a fully connected peer clique can saturate two uplinks at once.

The target is `llaminar/llaminar@qfn-megakernels`, [`ff587b6073`](https://github.com/llaminar/llaminar/commit/ff587b6073). The revision and line references come from the supplied planner context. The available checkout at [`b175b9e5d2`](https://github.com/llaminar/llaminar/commit/b175b9e5d2) has the same relevant branches.

- [`PlanningPCIeCommunicationCost.cpp`, lines 6–7](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L6-L7) exempts descendants sharing a link. The [transfer loop](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningPCIeCommunicationCost.cpp#L134-L149) skips equal membership. A host round trip crosses that link twice.
- [`PlanningCommunicationCost.cpp`, lines 364–397](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/PlanningCommunicationCost.cpp#L364-L397) selects an isolated direct service or D2H followed by H2D using `hasDirectPeer`. Neither estimate accounts for *other* live flows on the same cut.
- [`ObservedPeerGrouping.h`](https://github.com/llaminar/llaminar/blob/ff587b6073/src/v2/planning/ObservedPeerGrouping.h#L81-L145) checks mutual access and uses hop count late in the ranking. Two eligible all-peer groups can tie on every access test and have very different shared bandwidth.

## Route accounting

Write $a=sw(u)$, $b=sw(v)$ and $B>0$ for payload bytes. Access is directional. Each row gives increments to the shared counters. If $a=b$, add both crossbar visits to that switch.

| Route for $u\to v$ | Crossbar visits | Out at $a$ | In at $b$ | Root | Host DDR |
|---|---|---:|---:|---:|---:|
| Direct, $a=b$ | $B$ once | 0 | 0 | 0 | 0 |
| Direct, $a\ne b$ | $B$ at each | $B$ | $B$ | $B$ | 0 |
| Host staged, either placement | $B$ at each | $B$ | $B$ | $2B$ | $2B$ |

The model assumes local direct traffic stays on the switch. A disabled edge takes the host path unless a relay is scheduled explicitly. One aggregate root resource carries both host legs. DDR accounts for one write and one read. All capacities are positive. Sum the phase demands $X_s,O_s,I_s,R,D$ first, then compute the exact bandwidth lower bound

$$
T_{\rm fabric}=\max\left\{\max_s\frac{X_s}{C_{\rm sw}(s)},
\max_s\frac{\max(O_s,I_s)}{C_{\rm up}(s)},
\frac{R}{C_{\rm rc}},\frac{D}{C_{\rm ddr}}\right\}.
$$

Full duplex permits simultaneous opposite directions. For $k$ same-switch host detours the uplink term is $kB/C_{\rm up}(s)$ and the DDR term is $2kB/C_{\rm ddr}$. The descendant-only rule gives zero uplink time. With fixed traffic and capacities, enabling a directed edge weakly reduces every counter, hence also the maximum.

## When placement changes the winner

**Two fully accessible groups.** Compare $n$ equal-size directed transfers with a common endpoint time floor $e>0$. Local time is $L=\max(e,nB/C_{\rm sw}(s))$. In a split group let $x,y$ be internal bytes at $a,b$, $p,q$ crossing bytes in the two directions, $m=\max(p,q)$ and $r=p+q$. The exact split time and speedup from choosing the local group are

$$
S=\max\left\{e,\frac{x+r}{C_{\rm sw}(a)},\frac{y+r}{C_{\rm sw}(b)},
\frac{m}{C_{\rm up}(a)},\frac{m}{C_{\rm up}(b)},\frac{r}{C_{\rm rc}}\right\},
\qquad \text{speedup}=S/L.
$$

Locality wins strictly if $\min(C_{\rm up}(a),C_{\rm up}(b))L<m$. For all-to-all with $k_a,k_b\ge1$ and $k_a+k_b=k$, $n=k(k-1)$, $p=q=k_a k_b B$, $x=k_a(k_a-1)B$ and $y=k_b(k_b-1)B$. A ring counts actual switch changes in each direction. A matching of $j$ one-way pairs from $a$ to $b$ has $p=jB,q=0$.

**Crossover.** For the same remote endpoints, direct P2P preserves uplink bytes, removes $2B$ DDR bytes and avoids the nonnegative host staging delay $\tau$. For *different* endpoints compare a direct remote transfer of rate $P=\min(C_{\rm sw}(a),C_{\rm sw}(b),C_{\rm up}(a),C_{\rm up}(b),C_{\rm rc})$ with a local bounce costing

$$
H=\tau+\max\left\{\frac{2B}{C_{\rm sw}(s)},\frac{B}{C_{\rm up}(s)},
\frac{2B}{C_{\rm rc}},\frac{2B}{C_{\rm ddr}}\right\}.
$$

Remote P2P is slower exactly when $P<B/H$, faster when $P>B/H$, and tied at equality. This comparison uses isolated fabric costs with an additive staging delay.

**One relay.** If $u\to v$ is blocked but $u\to w\to v$ has both directed edges on $s$, the relay adds only $2B$ to the crossbar. For background demand $F$ with crossbar and directional bytes $X_s,O_s,I_s$, relay time is $T_w=\max(T_{\rm fabric}(F),(X_s+2B)/C_{\rm sw}(s))$. It strictly improves the fabric bound whenever $\max(O_s,I_s)+B>C_{\rm up}(s)T_w$. A separate bottleneck can otherwise mask the savings.

## Reproducible experiments

Run `python3 planner_p2p_access_switch_routing_experiments.py`. Each directed transfer carries 1 decimal GB. Synthetic capacities in GB/s are 112 per crossbar, 28 per GPU direction, 28 per Gen4 x16 uplink direction (14 for x8), 96 aggregate root and 80 DDR unless indicated. The phase column takes the maximum of fabric time and the busiest endpoint direction. Times are lower bounds in ms, rounded to three decimal places. Actual staging dependencies, relay synchronization and copy-engine limits can increase elapsed time.

| Phase | A out/in GB | B out/in GB | Root GB | DDR GB | Uplink ms | Phase ms |
|---|---:|---:|---:|---:|---:|---:|
| Four-GPU ring, local P2P | 0/0 | — | 0 | 0 | 0 | 35.714 |
| Same ring, ACS blocks P2P | 4/4 | — | 8 | 8 | 142.857 | 142.857 |
| All-to-all, local | 0/0 | — | 0 | 0 | 0 | 107.143 |
| All-to-all, 2+2 x16 | 4/4 | 4/4 | 8 | 0 | 142.857 | 142.857 |
| All-to-all, 2+2 x8 | 4/4 | 4/4 | 8 | 0 | 285.714 | 285.714 |
| All-to-all, 2+2 x16, UPI/xGMI model at 20 | 4/4 | 4/4 | 8 | 0 | 142.857 | 400.000 |
| Ring AABB, x16 | 1/1 | 1/1 | 2 | 0 | 35.714 | 35.714 |
| Ring ABAB, x16 | 2/2 | 2/2 | 4 | 0 | 71.429 | 71.429 |
| Two A → B pairs, x8 | 2/0 | 0/2 | 2 | 0 | 142.857 | 142.857 |
| Two CUDA + two ROCm, all-to-all | 8/8 | — | 16 | 16 | 285.714 | 285.714 |
| Same mixed group, DDR at 40 | 8/8 | — | 16 | 16 | 285.714 | 400.000 |
| Blocked 0 → 2 plus staged 3 → 0 | 2/2 | — | 4 | 4 | 71.429 | 71.429 |
| Relay 0 → 1 → 2 plus staged 3 → 0 | 1/1 | — | 2 | 2 | 35.714 | 35.714 |

The blocked ring takes four times the single-flow uplink service and writes plus reads twice the payload. The local all-to-all speedups over the three split cases are $4/3$, $8/3$ and $56/15$. In the mixed group, four ordered within-vendor transfers stay local and eight cross-vendor transfers stage. The relay row retains only the background host traffic. The reverse 2 → 0 edge remains direct.

With DDR at 48 GB/s and $\tau=0$, the 0 → 1 local bounce takes 41.667 ms. Varying only the destination uplink of the remote 0 → 2 edge gives the predicted crossover.

| Destination GB/s | Remote ms | Relative to bounce |
|---:|---:|---|
| 14 | 71.429 | Slower |
| 24 | 41.667 | Equal |
| 28 | 35.714 | Faster |

The script also checks every single-edge enablement across all 64 directed access matrices on a 2+1 fabric, including repeated transfers and unequal sizes. It verifies the split formula on all 4,096 subsets of the directed 2+2 clique with unequal uplinks and crossbars.

## C++ changes to test

1. Resolve the directed UUID pair once using `basis.matrix.hasDirectPeer` and pass the selected route with live bytes to `PlanningPCIeCommunicationCost::transfers`. For direct PCIe, charge outbound on source-only cuts and inbound on destination-only cuts. For staging, independently charge *every* source ancestor outbound and *every* destination ancestor inbound, even for a shared BDF. Count one DDR write and one read per staged edge using checked arithmetic. Track the actual NUMA and root paths and keep unobserved routes or rates explicitly unknown.
2. In `PlanningCommunicationCost`, aggregate the scheduled edges per overlapping phase. Compare the shared cut maximum with the measured service critical path, retaining D2H-before-H2D ordering. Take their maximum to avoid billing the same transfer twice. Add sequential phase durations. Use explicit collective schedules when available.
3. In `ObservedPeerGrouping`, preserve backend, ownership and domain eligibility. Rank feasible placements by the workload’s predicted phase cost before hop tie-breaks. Test alternative ring orders and legal relays, including relay buffers and completion dependencies. The mixed-vendor and cross-socket simulations exercise physical routes beyond the homogeneous, same-domain grouping contract.

## Lean theorem map

All names are in `MLResearch.PlannerP2PAccessAndSwitchRouting`.

| Claim | Theorems |
|---|---|
| Cut bound and ordering | `cut_lower_bound`, `uplink_lower_bound`, `fabricTime_le_iff`, `fabricTime_mono` |
| Three paths and descendant counterexample | `intra_direct`, `cross_direct`, `host_detour`, `descendant_exemption_fails`, `p2p_off_amplification` |
| Clique sizes and traffic | `split_card`, `all_to_all_crossings`, `all_to_all_internal`, `local_clique_load`, `split_clique_load`, `split_uplinks` |
| Time and speedup | `local_clique_time`, `split_clique_time`, `locality_speedup`, `all_to_all_separation` |
| Staging and relay | `direct_vs_staged`, `crossover`, `relay_avoids_host`, `relay_time`, `relay_strict` |
| Directed enablement | `route_enable_le`, `enablement_monotone` |
