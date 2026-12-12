/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Basic.NNReal.Basic

/-!
# Directed PCIe traffic on a rooted switch fabric

An address is a path of child ports from the host root. Every nonempty prefix names
one physical link. A finite family of flows retains parallel commodities, including
distinct legs of staged transfers. Bytes, capacities and times are nonnegative reals.
-/

namespace MLResearch.PlannerPCIeFabricCutModel

open Finset
open scoped NNReal

noncomputable section

/-- Root-to-bridge path identifying a physical PCIe link in the fabric tree. -/
abbrev Link := List ℕ

/-- Physical endpoint class participating in the PCIe and host fabric. -/
inductive Device
  | cpu (numa : ℕ)
  | cuda
  | rocm
  deriving DecidableEq

/-- A CPU can attach at the root or below a modeled NUMA link. Multiple root
complexes are represented by distinct first ports. -/
structure Fabric (E : Type) where
  /-- Hardware device class of each endpoint. -/
  device : E → Device
  /-- Root-first list of PCIe bridge links from the host root to each endpoint. -/
  path : E → Link
  /-- Negotiated directional wire capacity (bytes/s) of each link. -/
  capacity : Link → ℝ≥0
  positive : ∀ b, 0 < capacity b

/-- Directed multi-commodity byte transfer from `src` to `dst`. -/
structure Flow (E : Type) where
  /-- Source endpoint of the transfer. -/
  src : E
  /-- Destination endpoint of the transfer. -/
  dst : E
  /-- Live payload volume in bytes. -/
  bytes : ℝ≥0

variable {E I J : Type} {P : ℕ}

/-- The prefix closure prevents an intermediate link from disappearing on a tie. -/
def Fabric.links [Fintype E] (f : Fabric E) : Finset Link :=
  univ.biUnion fun e => (f.path e).inits.toFinset.erase []

/-- Whether endpoint `e` lies inside the subtree rooted at link `b`. -/
def Fabric.inside (f : Fabric E) (b : Link) (e : E) : Bool :=
  decide (b <+: f.path e)

theorem mem_links [Fintype E] (f : Fabric E) (b : Link) :
    b ∈ f.links ↔ b ≠ [] ∧ ∃ e, f.inside b e = true := by
  simp [Fabric.links, Fabric.inside, List.mem_inits, ← exists_and_left]

/-- True selects outbound traffic, false selects inbound traffic. A side function
also allows collective schedules to be analyzed before placement. -/
def load [Fintype I] (s : E → Bool) (F : I → Flow E) (d : Bool) : ℝ≥0 :=
  ∑ i, if s (F i).src = d ∧ s (F i).dst ≠ d then (F i).bytes else 0

/-- Peak directional byte demand across cut `s` under full-duplex transmission. -/
def peak [Fintype I] (s : E → Bool) (F : I → Flow E) : ℝ≥0 :=
  max (load s F true) (load s F false)

/-- Full-duplex cut transfer time lower bound on link `b`. -/
def cutTime [Fintype I] (f : Fabric E) (F : I → Flow E) (b : Link) : ℝ≥0 :=
  peak (f.inside b) F / f.capacity b

/-- Full-duplex lower bound restricted to a subset `S` of monitored bridge links. -/
def restricted [Fintype I] (f : Fabric E) (F : I → Flow E) (S : Finset Link) : ℝ≥0 :=
  S.sup (cutTime f F)

/-- Complete rooted-tree full-duplex cut lower bound across all links in `f.links`. -/
def treeTime [Fintype E] [Fintype I] (f : Fabric E) (F : I → Flow E) : ℝ≥0 :=
  restricted f F f.links

/-- Parallel composition keeps both flows even when their endpoints coincide. -/
def compose (F : I → Flow E) (G : J → Flow E) : I ⊕ J → Flow E := Sum.elim F G

/-- Uniformly scale every commodity payload in `F` by a nonnegative factor `a`. -/
def scale (a : ℝ≥0) (F : I → Flow E) (i : I) : Flow E :=
  { F i with bytes := a * (F i).bytes }

section Bounds

variable [Fintype I] (f : Fabric E) (F : I → Flow E)

/-- Each commodity can be on either side, independently of all others. -/
theorem subtree_locality (b : Link)
    (h : ∀ i, f.inside b (F i).src = f.inside b (F i).dst) :
    load (f.inside b) F true = 0 ∧ load (f.inside b) F false = 0 := by
  simp [load, h]

private theorem load_scale (s : E → Bool) (a : ℝ≥0) (d : Bool) :
    load s (scale a F) d = a * load s F d := by
  simp [load, scale, mul_sum, mul_ite]
  rfl

private theorem load_compose [Fintype J] (G : J → Flow E) (s : E → Bool) (d : Bool) :
    load s (compose F G) d = load s F d + load s G d := by
  simp [load, compose, Fintype.sum_sum_type]
  rfl

variable [Fintype E]

/-- The bound is the least time satisfying *all* directional capacity inequalities. -/
theorem treeTime_le_iff (t : ℝ≥0) :
    treeTime f F ≤ t ↔ ∀ b ∈ f.links, ∀ d, load (f.inside b) F d ≤ t * f.capacity b := by
  simp only [treeTime, restricted, Finset.sup_le_iff, cutTime, div_le_iff₀ (f.positive _), peak,
    max_le_iff, Bool.forall_bool]
  exact forall_congr' fun _ => forall_congr' fun _ => and_comm

theorem cut_completeness {S : Finset Link} (h : S ⊆ f.links) :
    restricted f F S ≤ treeTime f F :=
  Finset.sup_le fun _ hb => le_sup (f := cutTime f F) (h hb)

theorem treeTime_mono (G : I → Flow E)
    (h : ∀ i, (F i).src = (G i).src ∧ (F i).dst = (G i).dst ∧ (F i).bytes ≤ (G i).bytes) :
    treeTime f F ≤ treeTime f G := by
  apply (treeTime_le_iff f F _).mpr
  intro b hb d
  apply le_trans _ ((treeTime_le_iff f G _).mp le_rfl b hb d)
  apply sum_le_sum
  intro i _
  rw [(h i).1, (h i).2.1]
  split
  · exact (h i).2.2
  · exact le_rfl

theorem treeTime_homogeneous (a : ℝ≥0) :
    treeTime f (scale a F) = a * treeTime f F := by
  have point (b : Link) : cutTime f (scale a F) b = a * cutTime f F b := by
    simp only [cutTime, peak, load_scale, ← mul_max_of_nonneg _ _ (show 0 ≤ a from zero_le),
      mul_div_assoc]
  unfold treeTime restricted
  rw [show cutTime f (scale a F) = fun b => a * cutTime f F b from funext point]
  generalize f.links = S
  induction S using Finset.induction_on with
  | empty => simp
  | @insert b S _ ih =>
    rw [sup_insert, sup_insert, ih]
    exact (mul_max_of_nonneg _ _ (show 0 ≤ a from zero_le)).symm

/-- A simultaneous batch is bounded below by its slower part and above by serialization. -/
theorem treeTime_composition [Fintype J] (G : J → Flow E) :
    max (treeTime f F) (treeTime f G) ≤ treeTime f (compose F G) ∧
    treeTime f (compose F G) ≤ treeTime f F + treeTime f G := by
  have both := (treeTime_le_iff f (compose F G) _).mp le_rfl
  simp only [load_compose] at both
  refine ⟨max_le ((treeTime_le_iff f F _).mpr ?_) ((treeTime_le_iff f G _).mpr ?_),
    (treeTime_le_iff f _ _).mpr ?_⟩
  · exact fun b hb d => le_trans le_self_add (both b hb d)
  · exact fun b hb d => le_trans le_add_self (both b hb d)
  · intro b hb d
    rw [load_compose, add_mul]
    exact add_le_add ((treeTime_le_iff f F _).mp le_rfl b hb d)
      ((treeTime_le_iff f G _).mp le_rfl b hb d)

end Bounds

/-! ## Collective schedules -/

/-- Pair every directed transfer with its reverse. The cut bound ignores phase order. -/
def bothWays (F : I → Flow E) (i : I × Bool) : Flow E :=
  let x := F i.1
  if i.2 then x else ⟨x.dst, x.src, x.bytes⟩

theorem load_bothWays [Fintype I] (s : E → Bool) (F : I → Flow E) (d : Bool) :
    load s (bothWays F) d = ∑ i, if s (F i).src ≠ s (F i).dst then (F i).bytes else 0 := by
  unfold load
  rw [Fintype.sum_prod_type]
  apply sum_congr rfl
  intro i _
  rw [Fintype.sum_bool]
  cases d <;> cases ha : s (F i).src <;> cases hb : s (F i).dst <;> simp [bothWays, ha, hb]

private theorem load_bothWays_add [Fintype I] (s : E → Bool) (F : I → Flow E) (d : Bool) :
    load s (bothWays F) d = load s F true + load s F false := by
  rw [load_bothWays, load, load, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  cases ha : s (F i).src <;> cases hb : s (F i).dst <;> simp

private theorem exceeds_iff {x y B : ℝ≥0} (hy : 0 < y) (hB : 0 < B) :
    B < x * (B / y) ↔ y < x := by
  rw [← mul_div_assoc, lt_div_iff₀ hy, mul_comm B, mul_lt_mul_iff_left₀ hB]

/-- Each rank pushes one shard per destination. Local shards cost no link bytes. -/
def allToAll (P : ℕ) (B : ℝ≥0) (ij : Fin P × Fin P) : Flow (Fin P) :=
  ⟨ij.1, ij.2, B / P⟩

/-- Number of ranks located on the `true` side of cut `s`. -/
def insideCount (s : Fin P → Bool) : ℕ := #{i | s i = true}

/-- One sweep carries k(P−k) shards in *each* direction. -/
theorem allToAll_crossing (s : Fin P → Bool) (B : ℝ≥0) (d : Bool) :
    load s (allToAll P B) d = ↑(insideCount s * (P - insideCount s)) * (B / P) := by
  have outside : #{i | s i ≠ true} = P - insideCount s := by
    have h := card_filter_add_card_filter_not (s := univ) (fun i => s i = true)
    rw [card_univ, Fintype.card_fin] at h
    exact Nat.eq_sub_of_add_eq' h
  have count : load s (allToAll P B) d =
      ↑(#{i | s i = d}) * (↑(#{j | s j ≠ d}) * (B / P)) := by
    unfold load
    rw [Fintype.sum_prod_type, ← nsmul_eq_mul, ← sum_const]
    rw [sum_filter]
    apply sum_congr rfl
    intro i _
    by_cases hi : s i = d
    · simp only [allToAll, hi, true_and, ite_true, ← sum_filter, sum_const, nsmul_eq_mul]
    · simp [allToAll, hi]
  rw [count, Nat.cast_mul]
  cases d
  · have c : #{i | s i = false} = P - insideCount s := by simpa using outside
    have a : #{i | s i ≠ false} = insideCount s := by simp [insideCount]
    rw [c, a]
    ring
  · rw [outside, ← mul_assoc]
    rfl

/-- The balanced reduce-scatter and reverse allgather give two sweeps. -/
theorem peerPush_crossing (s : Fin P → Bool) (B : ℝ≥0) (d : Bool) :
    load s (bothWays (allToAll P B)) d =
      ↑(2 * insideCount s * (P - insideCount s)) * (B / P) := by
  rw [load_bothWays_add, allToAll_crossing, allToAll_crossing]
  push_cast
  ring

theorem peerPush_threshold (s : Fin P → Bool) (hP : 0 < P) {B : ℝ≥0} (hB : 0 < B) (d : Bool) :
    (B < load s (allToAll P B) d ↔ P < insideCount s * (P - insideCount s)) ∧
    (B < load s (bothWays (allToAll P B)) d ↔ P < 2 * insideCount s * (P - insideCount s)) := by
  rw [allToAll_crossing, peerPush_crossing, exceeds_iff (by positivity) hB,
    exceeds_iff (by positivity) hB, Nat.cast_lt, Nat.cast_lt]
  exact ⟨Iff.rfl, Iff.rfl⟩

/-- On a reduce/broadcast tree, each edge carries a full payload up and back.
The edge-count result holds for any edge list, including a tree in any placement. -/
def treeCollective (edges : I → E × E) (B : ℝ≥0) : I × Bool → Flow E :=
  bothWays fun i => ⟨(edges i).1, (edges i).2, B⟩

/-- Number of tree edges whose endpoints lie on opposite sides of cut `s`. -/
def crossingEdges [Fintype I] (s : E → Bool) (edges : I → E × E) : ℕ :=
  #{i | s (edges i).1 ≠ s (edges i).2}

theorem tree_crossing [Fintype I] (s : E → Bool) (edges : I → E × E) (B : ℝ≥0) (d : Bool) :
    load s (treeCollective edges B) d = ↑(crossingEdges s edges) * B := by
  rw [treeCollective, load_bothWays]
  simp only [← sum_filter, sum_const, crossingEdges, nsmul_eq_mul]

theorem tree_threshold [Fintype I] (s : E → Bool) (edges : I → E × E)
    {B : ℝ≥0} (hB : 0 < B) (d : Bool) :
    B < load s (treeCollective edges B) d ↔ 1 < crossingEdges s edges := by
  rw [tree_crossing, ← one_mul B, ← mul_assoc, mul_one, mul_lt_mul_iff_left₀ hB]
  exact_mod_cast Iff.rfl

/-- A contiguous cut after rank k−1. Rotate rank numbering to start the block at zero. -/
def block (k : ℕ) (i : Fin P) : Bool := decide (i.val < k)

/-- Next rank in cyclic ring order modulo `P`. -/
def successor (i : Fin P) : Fin P :=
  ⟨if i.val + 1 < P then i.val + 1 else 0, by split <;> omega⟩

/-- Two phases of P−1 steps, one shard per rank per step, directed around the ring. -/
def ringAllreduce (P : ℕ) (B : ℝ≥0) (x : Fin P × Fin (2 * (P - 1))) : Flow (Fin P) :=
  ⟨x.1, successor x.1, B / P⟩

theorem ring_crossing {k : ℕ} (hk : 0 < k) (hkP : k < P) (B : ℝ≥0) (d : Bool) :
    load (block k) (ringAllreduce P B) d = ↑(2 * (P - 1)) * (B / P) := by
  let exitRank : Fin P := ⟨if d then k - 1 else P - 1, by split <;> omega⟩
  have boundary (i : Fin P) :
      (block k i = d ∧ block k (successor i) ≠ d) ↔ i = exitRank := by
    cases d <;> simp [block, successor, exitRank, Fin.ext_iff] <;> split <;> simp <;> omega
  unfold load
  rw [Fintype.sum_prod_type]
  simp only [ringAllreduce, boundary, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_ite, mul_zero, Fintype.sum_ite_eq']

theorem ring_threshold {k : ℕ} (hk : 0 < k) (hkP : k < P) {B : ℝ≥0} (hB : 0 < B) (d : Bool) :
    B < load (block k) (ringAllreduce P B) d ↔ 2 < P := by
  have hP : 0 < P := hk.trans hkP
  rw [ring_crossing hk hkP, exceeds_iff (by positivity) hB, Nat.cast_lt]
  omega

/-- Halving in increasing bit order, followed by doubling in reverse order.
There are 2^n ranks. A reverse leg restores exactly the corresponding shard size. -/
def halving (n : ℕ) (B : ℝ≥0) (x : Fin n × (Fin n → Bool)) : Flow (Fin n → Bool) :=
  ⟨x.2, fun r => if r = x.1 then !(x.2 r) else x.2 r, B / 2 ^ (x.1.val + 1)⟩

/-- Only round r and its reverse cross the bisection by bit r. -/
theorem halving_doubling_crossing {n : ℕ} (r : Fin n) (B : ℝ≥0) (d : Bool) :
    load (fun i => i r) (bothWays (halving n B)) d = 2 ^ n * (B / 2 ^ (r.val + 1)) := by
  rw [load_bothWays, Fintype.sum_prod_type, sum_eq_single_of_mem r (mem_univ r)]
  · simp [halving, nsmul_eq_mul]
  · intro j _ hj
    simp [halving, Ne.symm hj]

theorem halving_doubling_threshold {n : ℕ} (r : Fin n) {B : ℝ≥0} (hB : 0 < B) (d : Bool) :
    B < load (fun i => i r) (bothWays (halving n B)) d ↔ r.val + 1 < n := by
  rw [halving_doubling_crossing, exceeds_iff (by positivity) hB,
    pow_lt_pow_iff_right₀ (by norm_num : (1 : ℝ≥0) < 2)]

/-! ## Negotiated wire capacity -/

/-- PCIe link generation (Gen1 through Gen5). -/
inductive Generation
  | gen1 | gen2 | gen3 | gen4 | gen5
  deriving DecidableEq

/-- Per-lane line signaling rate in GT/s for each PCIe generation. -/
def gts : Generation → ℝ≥0
  | .gen1 => 5 / 2
  | .gen2 => 5
  | .gen3 => 8
  | .gen4 => 16
  | .gen5 => 32

/-- Line-code payload efficiency (`8/10` for Gen1–2, `128/130` for Gen3–5). -/
def efficiency : Generation → ℝ≥0
  | .gen1 | .gen2 => 8 / 10
  | .gen3 | .gen4 | .gen5 => 128 / 130

/-- Encoding-adjusted bytes per second in one direction, before packet overhead. -/
def wireCapacity (g : Generation) (lanes : ℕ) : ℝ≥0 :=
  lanes * (gts g * 10 ^ 9 * efficiency g / 8)

theorem wire_encoding (g : Generation) :
    efficiency g = (if gts g ≤ 5 then 8 / 10 else 128 / 130) ∧
    (8 / 10 : ℝ≥0) < 128 / 130 ∧ (128 / 130 : ℝ≥0) < 1 := by
  cases g <;> norm_num [gts, efficiency]

theorem wire_width_strict (g : Generation) {m n : ℕ} :
    wireCapacity g m < wireCapacity g n ↔ m < n := by
  have h : 0 < gts g * 10 ^ 9 * efficiency g / 8 := by
    cases g <;> norm_num [gts, efficiency]
  rw [wireCapacity, wireCapacity, mul_lt_mul_iff_left₀ h, Nat.cast_lt]

theorem wire_speed_strict (g h : Generation) {w : ℕ} (hw : 0 < w) :
    wireCapacity g w < wireCapacity h w ↔ gts g < gts h := by
  rw [wireCapacity, wireCapacity, mul_lt_mul_iff_right₀ (by positivity : (0 : ℝ≥0) < w)]
  cases g <;> cases h <;> norm_num [gts, efficiency]

/-! ## Equal-rate counterexamples -/

/-- Evaluate each commodity in isolation and retain only the worst time. -/
def worstPair [Fintype E] [Fintype I] (f : Fabric E) (F : I → Flow E) : ℝ≥0 :=
  univ.sup fun i => treeTime f (fun _ : Unit => F i)

private theorem exact_cut [Fintype E] [Fintype I] (f : Fabric E) (F : I → Flow E)
    {C V : ℝ≥0} (rate : ∀ b, f.capacity b = C) {b : Link} (hb : b ∈ f.links)
    (bound : ∀ s d, load s F d ≤ V) (witness : load (f.inside b) F true = V) :
    treeTime f F = V / C := by
  apply le_antisymm
  · apply Finset.sup_le
    intro c _
    rw [cutTime, rate]
    exact div_le_div_of_nonneg_right (max_le (bound _ _) (bound _ _)) zero_le
  · apply le_trans _ (le_sup (f := cutTime f F) hb)
    rw [cutTime, rate, peak, witness]
    exact div_le_div_of_nonneg_right (le_max_left _ _) zero_le

/-- If every flow leaves one common subtree, its uplink attains the volume upper
bound. Adding the reverse traffic leaves this equal-rate example unchanged. -/
theorem common_uplink [Fintype E] [Fintype I] (f : Fabric E) (F : I → Flow E)
    {C : ℝ≥0} (rate : ∀ b, f.capacity b = C) {b : Link} (hb : b ∈ f.links)
    (cross : ∀ i, f.inside b (F i).src = true ∧ f.inside b (F i).dst = false) :
    treeTime f F = (∑ i, (F i).bytes) / C ∧
    treeTime f (bothWays F) = (∑ i, (F i).bytes) / C := by
  constructor
  · apply exact_cut f F rate hb
    · intro s d
      apply sum_le_sum
      intro i _
      split
      · exact le_rfl
      · exact zero_le
    · simp [load, fun i => (cross i).1, fun i => (cross i).2]
  · apply exact_cut f _ rate hb
    · intro s d
      rw [load_bothWays]
      apply sum_le_sum
      intro i _
      split
      · exact le_rfl
      · exact zero_le
    · simp [load_bothWays, fun i => (cross i).1, fun i => (cross i).2]

private theorem isolated_time [Fintype E] [Fintype I] [Nonempty I] (f : Fabric E) (F : I → Flow E)
    {B C : ℝ≥0} (rate : ∀ b, f.capacity b = C) {b : Link} (hb : b ∈ f.links)
    (cross : ∀ i, f.inside b (F i).src = true ∧ f.inside b (F i).dst = false)
    (size : ∀ i, (F i).bytes = B) : worstPair f F = B / C := by
  have each (i : I) : treeTime f (fun _ : Unit => F i) = B / C := by
    simpa [size] using (common_uplink f (fun _ : Unit => F i) rate hb (fun _ => cross i)).1
  unfold worstPair
  rw [funext each, Finset.sup_const univ_nonempty]

/-- Port zero feeds the switch. The first p GPUs run CUDA and the rest run ROCm.
The host RAM endpoint at the root is outside every GPU link. -/
def sled (P p : ℕ) (C : ℝ≥0) (hC : 0 < C) : Fabric (Option (Fin P)) where
  device
    | none => .cpu 0
    | some i => if i.val < p then .cuda else .rocm
  path
    | none => []
    | some i => [0, i.val]
  capacity _ := C
  positive _ := hC

/-- Simultaneous upload of `B` bytes from each of `P` GPUs to the host CPU endpoint. -/
def uploads (P : ℕ) (B : ℝ≥0) (i : Fin P) : Flow (Option (Fin P)) :=
  ⟨some i, none, B⟩

/-- The one-switch specialization of the strict upstream rate comparison. -/
def bottleneckBdfs (P : ℕ) (endpoint upstream : ℝ≥0) : Finset Link :=
  univ.image fun i : Fin P => if upstream < endpoint then [0] else [0, i.val]

private theorem sled_link (p : ℕ) (hP : 0 < P) {C : ℝ≥0} (hC : 0 < C) :
    [0] ∈ (sled P p C hC).links :=
  (mem_links _ _).mpr ⟨by decide, some ⟨0, hP⟩, rfl⟩

/-- The retained endpoint cuts see one upload apiece. The omitted cut sees all P. -/
theorem equal_speed_oversubscription (hP : 0 < P) (B : ℝ≥0) {C : ℝ≥0} (hC : 0 < C) :
    let f := sled P P C hC
    let S := bottleneckBdfs P C C
    [0] ∉ S ∧ S ⊆ f.links ∧ restricted f (uploads P B) S = B / C ∧
    treeTime f (uploads P B) = P * (B / C) := by
  dsimp only
  have leaf (i : Fin P) : cutTime (sled P P C hC) (uploads P B) [0, i.val] = B / C := by
    simp [cutTime, peak, load, Fabric.inside, sled, uploads, ← Fin.ext_iff]
  refine ⟨by simp [bottleneckBdfs], ?_, ?_, ?_⟩
  · intro b hb
    obtain ⟨i, _, rfl⟩ := mem_image.mp hb
    simp only [lt_self_iff_false, ite_false]
    exact (mem_links _ _).mpr ⟨by simp, some i, by simp [Fabric.inside, sled]⟩
  · unfold restricted bottleneckBdfs
    rw [sup_image]
    simp only [lt_self_iff_false, ite_false, Function.comp_def, leaf]
    exact Finset.sup_const ⟨⟨0, hP⟩, mem_univ _⟩ _
  · rw [(common_uplink _ _ (fun _ => rfl) (sled_link P hP hC) (fun _ => ⟨rfl, rfl⟩)).1]
    simp [uploads, nsmul_eq_mul, mul_div_assoc]

/-- A four-card Gen4 x16 sled loses a factor of four for every positive payload. -/
theorem four_gpu_sled {B : ℝ≥0} (hB : 0 < B) :
    let C := wireCapacity .gen4 16
    let f := sled 4 4 C (by norm_num [C, wireCapacity, gts, efficiency])
    let old := restricted f (uploads 4 B) (bottleneckBdfs 4 C C)
    old < treeTime f (uploads 4 B) ∧ treeTime f (uploads 4 B) = 4 * old := by
  have hC : 0 < wireCapacity .gen4 16 := by norm_num [wireCapacity, gts, efficiency]
  obtain ⟨_, _, old, full⟩ := equal_speed_oversubscription (P := 4) (by decide) B hC
  dsimp only
  rw [full, old]
  push_cast
  exact ⟨lt_mul_of_one_lt_left (div_pos hB hC) (by norm_num), rfl⟩

/-- Sibling switches on separate ports of the same root complex. -/
def dualSwitch (C : ℝ≥0) (hC : 0 < C) : Fabric (Bool × Fin 2) where
  device _ := .cuda
  path e := [if e.1 then 0 else 1, e.2.val]
  capacity _ := C
  positive _ := hC

/-- Two simultaneous paired flows crossing from Switch A (`true`) to Switch B (`false`). -/
def crossSwitch (B : ℝ≥0) (i : Fin 2) : Flow (Bool × Fin 2) :=
  ⟨(true, i), (false, i), B⟩

theorem dual_switch_bisection (B : ℝ≥0) {C : ℝ≥0} (hC : 0 < C) :
    let f := dualSwitch C hC
    worstPair f (crossSwitch B) = B / C ∧
    treeTime f (crossSwitch B) = 2 * (B / C) ∧
    treeTime f (bothWays (crossSwitch B)) = 2 * (B / C) := by
  have hb : [0] ∈ (dualSwitch C hC).links :=
    (mem_links _ _).mpr ⟨by decide, (true, 0), rfl⟩
  have cross (i : Fin 2) :
      (dualSwitch C hC).inside [0] (crossSwitch B i).src = true ∧
      (dualSwitch C hC).inside [0] (crossSwitch B i).dst = false := ⟨rfl, rfl⟩
  refine ⟨isolated_time _ _ (fun _ => rfl) hb cross (fun _ => rfl), ?_⟩
  simpa [crossSwitch, nsmul_eq_mul, mul_div_assoc] using
    common_uplink _ _ (fun _ => rfl) hb cross

/-- Each GPU uploads B and downloads B through host RAM. The peak exceeds
one isolated leg, and exceeds two serial isolated legs exactly for P > 2. -/
theorem mixed_vendor_staging {p q : ℕ} (hp : 0 < p) (hq : 0 < q)
    {B C : ℝ≥0} (hB : 0 < B) (hC : 0 < C) :
    let f := sled (p + q) p C hC
    let U := uploads (p + q) B
    (∀ d, load (f.inside [0]) (bothWays U) d = ↑(p + q) * B) ∧
    treeTime f (bothWays U) = ↑(p + q) * (B / C) ∧
    worstPair f U = B / C ∧ worstPair f U < treeTime f (bothWays U) ∧
    (2 * worstPair f U < treeTime f (bothWays U) ↔ 2 < p + q) := by
  have hP : 0 < p + q := by omega
  have : Nonempty (Fin (p + q)) := ⟨⟨0, hP⟩⟩
  have hb := sled_link p hP hC
  have cross (i : Fin (p + q)) :
      (sled (p + q) p C hC).inside [0] (uploads (p + q) B i).src = true ∧
      (sled (p + q) p C hC).inside [0] (uploads (p + q) B i).dst = false := ⟨rfl, rfl⟩
  have full := (common_uplink _ _ (fun _ => rfl) hb cross).2
  have old := isolated_time _ _ (fun _ => rfl) hb cross (fun _ => rfl)
  have total : (∑ i, (uploads (p + q) B i).bytes) / C = ↑(p + q) * (B / C) := by
    simp [uploads, nsmul_eq_mul, mul_div_assoc]
  dsimp only
  rw [full, total, old]
  refine ⟨?_, rfl, rfl, ?_, ?_⟩
  · intro d
    simp [load_bothWays, Fabric.inside, sled, uploads, nsmul_eq_mul]
  · exact lt_mul_of_one_lt_left (div_pos hB hC) (by exact_mod_cast show 1 < p + q by omega)
  · rw [mul_lt_mul_iff_left₀ (div_pos hB hC)]
    exact_mod_cast Iff.rfl

end

end MLResearch.PlannerPCIeFabricCutModel
