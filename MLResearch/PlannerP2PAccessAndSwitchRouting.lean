/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common

/-! # Directed peer access and shared switch cuts

A demand is a vector of bytes indexed by physical resources. We add vectors within a
concurrent phase before taking the maximum service time. The root is one aggregate
transit resource, used once by remote peers and twice by a host round trip.
-/

namespace MLResearch.PlannerP2PAccessAndSwitchRouting

open Finset

/-- Multi-switch PCIe fabric with per-pair directed P2P accessibility and cut capacities. -/
structure Fabric (GPU SwitchId : Type) where
  /-- Switch hosting each GPU. -/
  sw : GPU → SwitchId
  /-- Directed peer-to-peer accessibility matrix between GPUs. -/
  p2p : GPU → GPU → Bool
  /-- Internal crossbar bandwidth of each switch. -/
  bar : SwitchId → ℝ
  /-- Directional host-uplink bandwidth of each switch. -/
  up : SwitchId → ℝ
  /-- Root-complex / inter-switch fabric bandwidth. -/
  rc : ℝ
  /-- Host DDR memory bandwidth for non-P2P bounce traffic. -/
  ddr : ℝ
  bar_pos : ∀ s, 0 < bar s
  up_pos : ∀ s, 0 < up s
  rc_pos : 0 < rc
  ddr_pos : 0 < ddr

/-- The two directions of each full-duplex uplink have separate budgets. -/
inductive Cut (S : Type) where
  | bar (s : S)
  | out (s : S)
  | inn (s : S)
  | root
  | ddr
  deriving Fintype

variable {G S : Type}

instance : Nonempty (Cut S) := ⟨.root⟩

/-- Byte load vector indexed by physical fabric cuts. -/
abbrev Demand (S : Type) := Cut S → ℝ

/-- Positive bandwidth capacity of each fabric cut. -/
def capacity (f : Fabric G S) : Cut S → ℝ
  | .bar s => f.bar s
  | .out s | .inn s => f.up s
  | .root => f.rc
  | .ddr => f.ddr

private theorem capacity_pos (f : Fabric G S) (c : Cut S) : 0 < capacity f c := by
  cases c with
  | bar s => exact f.bar_pos s
  | out s | inn s => exact f.up_pos s
  | root => exact f.rc_pos
  | ddr => exact f.ddr_pos

section Clock

variable [Fintype S]

/-- A simultaneous cut lower bound on phase duration. -/
noncomputable def fabricTime (f : Fabric G S) (d : Demand S) : ℝ :=
  univ.sup' univ_nonempty fun c => d c / capacity f c

theorem cut_lower_bound (f : Fabric G S) (d : Demand S) (c : Cut S) :
    d c / capacity f c ≤ fabricTime f d :=
  le_sup' (fun i => d i / capacity f i) (mem_univ c)

theorem fabricTime_le_iff (f : Fabric G S) (d : Demand S) (t : ℝ) :
    fabricTime f d ≤ t ↔ ∀ c, d c / capacity f c ≤ t := by
  simp [fabricTime, sup'_le_iff]

theorem fabricTime_mono (f : Fabric G S) {d e : Demand S} (h : d ≤ e) :
    fabricTime f d ≤ fabricTime f e := by
  apply (fabricTime_le_iff ..).mpr
  exact fun c => (div_le_div_of_nonneg_right (h c) (capacity_pos f c).le).trans
    (cut_lower_bound f e c)

/-- Full-duplex uplink time lower bound on switch `s`. -/
noncomputable def uplinkTime (f : Fabric G S) (s : S) (d : Demand S) : ℝ :=
  max (d (.out s)) (d (.inn s)) / f.up s

theorem uplink_lower_bound (f : Fabric G S) (d : Demand S) (s : S) :
    uplinkTime f s d ≤ fabricTime f d := by
  rw [uplinkTime, ← max_div_div_right (f.up_pos s).le]
  exact max_le (cut_lower_bound f d (.out s)) (cut_lower_bound f d (.inn s))

end Clock

variable [DecidableEq S]

/-- Crossbar bytes x,y at a,b, directional bytes p (a → b), q (b → a),
and aggregate root and memory bytes r,d. Coincident ports add their loads. -/
def profile (a b : S) (x y p q r d : ℝ) : Demand S
  | .bar s => (if s = a then x else 0) + (if s = b then y else 0)
  | .out s => (if s = a then p else 0) + (if s = b then q else 0)
  | .inn s => (if s = b then p else 0) + (if s = a then q else 0)
  | .root => r
  | .ddr => d

/-- Regime 1 demand profile: intra-switch direct P2P consuming zero uplink, root, or DDR bytes. -/
def inside (s : S) (B : ℝ) : Demand S := profile s s B 0 0 0 0 0

/-- Regime 2 demand profile: cross-switch direct P2P traversing both switch uplinks and root fabric. -/
def across (a b : S) (B : ℝ) : Demand S := profile a b B B B 0 B 0

/-- Regime 3 demand profile: P2P-disabled host-bounce traversing uplinks, root fabric, and `2*B` host DDR. -/
def bounce (a b : S) (B : ℝ) : Demand S := profile a b B B B 0 (2 * B) (2 * B)

/-- The accessibility decision is directed. It precedes the switch locality test. -/
def route (f : Fabric G S) (u v : G) (B : ℝ) : Demand S :=
  if f.p2p u v then
    if f.sw u = f.sw v then inside (f.sw u) B else across (f.sw u) (f.sw v) B
  else bounce (f.sw u) (f.sw v) B

variable {f : Fabric G S} {u v w : G} {a b s : S} {B : ℝ}

theorem intra_direct (h : f.p2p u v = true) (hs : f.sw u = f.sw v) (B : ℝ) :
    route f u v B = inside (f.sw u) B := by
  simp [route, h, hs]

theorem cross_direct (h : f.p2p u v = true) (hs : f.sw u ≠ f.sw v) (B : ℝ) :
    route f u v B = across (f.sw u) (f.sw v) B := by
  simp [route, h, hs]

theorem host_detour (h : f.p2p u v = false) (B : ℝ) :
    route f u v B = bounce (f.sw u) (f.sw v) B := by
  simp [route, h]

/-- The outbound prediction obtained by testing descendant membership alone. -/
def subtreeOut (f : Fabric G S) (s : S) (u v : G) (B : ℝ) : ℝ :=
  if f.sw u = s ∧ f.sw v ≠ s then B else 0

theorem descendant_exemption_fails (hu : f.sw u = s) (hv : f.sw v = s)
    (h : f.p2p u v = false) (hB : 0 < B) :
    route f u v B (.out s) = B ∧ route f u v B (.inn s) = B ∧
    route f u v B .ddr = 2 * B ∧ subtreeOut f s u v B < route f u v B (.out s) := by
  simp [host_detour h, hu, hv, bounce, profile, subtreeOut, hB]

/-- Arbitrary indexed transfers allow repeats, distinct payloads and asymmetric access. -/
def traffic {ι : Type} (f : Fabric G S) (I : Finset ι) (src dst : ι → G)
    (bytes : ι → ℝ) : Demand S :=
  ∑ i ∈ I, route f (src i) (dst i) (bytes i)

/-- A phase with uniform payload per directed edge. -/
def batch (f : Fabric G S) (E : Finset (G × G)) (B : ℝ) : Demand S :=
  ∑ e ∈ E, route f e.1 e.2 B

/-- Evaluate both directions of the membership-only rule for comparison. -/
noncomputable def subtreeTime {ι : Type} (f : Fabric G S) (s : S) (I : Finset ι)
    (src dst : ι → G) (B : ℝ) : ℝ :=
  max (∑ i ∈ I, subtreeOut f s (src i) (dst i) B)
    (∑ i ∈ I, subtreeOut f s (dst i) (src i) B) / f.up s

theorem p2p_off_amplification {ι : Type} {I : Finset ι} {src dst : ι → G}
    (h : ∀ i ∈ I, f.sw (src i) = s ∧ f.sw (dst i) = s ∧ f.p2p (src i) (dst i) = false)
    (B : ℝ) :
    uplinkTime f s (traffic f I src dst (fun _ => B)) = I.card * B / f.up s ∧
    traffic f I src dst (fun _ => B) .ddr / f.ddr = 2 * I.card * B / f.ddr ∧
    subtreeTime f s I src dst B = 0 := by
  have he : traffic f I src dst (fun _ => B) = ∑ _i ∈ I, bounce s s B := by
    refine sum_congr rfl fun i hi => ?_
    obtain ⟨hu, hv, hp⟩ := h i hi
    rw [host_detour hp, hu, hv]
  have hz (u v : ι → G) (hv : ∀ i ∈ I, f.sw (v i) = s) :
      (∑ i ∈ I, subtreeOut f s (u i) (v i) B) = 0 := by
    refine sum_eq_zero fun i hi => ?_
    simp [subtreeOut, hv i hi]
  rw [he, subtreeTime, hz src dst (fun i hi => (h i hi).2.1), hz dst src (fun i hi => (h i hi).1)]
  simp [uplinkTime, Finset.sum_apply, bounce, profile]
  ring

/-- Enabling edges cannot make any resource busier, including the two crossbars. -/
theorem route_enable_le {p : G → G → Bool} (hp : f.p2p ≤ p) (u v : G) (hB : 0 ≤ B) :
    route { f with p2p := p } u v B ≤ route f u v B := by
  by_cases h : f.p2p u v = true
  · have hh := Bool.le_iff_imp.mp (hp u v) h
    simp [route, h, hh]
  by_cases h' : p u v = true
  · intro c
    by_cases hs : f.sw u = f.sw v
    · cases c <;> simp [route, h, h', hs, inside, bounce, profile] <;>
        first | exact hB | (split_ifs <;> linarith)
    · cases c <;> simp [route, h, h', hs, across, bounce, profile] <;> linarith
  · simp [route, h, h']

theorem enablement_monotone [Fintype S] {ι : Type} {p : G → G → Bool} (hp : f.p2p ≤ p)
    (I : Finset ι) (src dst : ι → G) (bytes : ι → ℝ) (h : ∀ i ∈ I, 0 ≤ bytes i) :
    traffic { f with p2p := p } I src dst bytes ≤ traffic f I src dst bytes ∧
    fabricTime { f with p2p := p } (traffic { f with p2p := p } I src dst bytes) ≤
      fabricTime f (traffic f I src dst bytes) := by
  have hle : traffic { f with p2p := p } I src dst bytes ≤ traffic f I src dst bytes :=
    sum_le_sum fun i hi => route_enable_le hp (src i) (dst i) (h i hi)
  exact ⟨hle, fabricTime_mono f hle⟩

section ExactTimes

variable [Fintype S]

private theorem same_time (f : Fabric G S) (s : S) (x y p r d : ℝ) (hd : 0 ≤ d) :
    fabricTime f (profile s s x y p 0 r d) =
      max ((x + y) / f.bar s) (max (p / f.up s) (max (r / f.rc) (d / f.ddr))) := by
  apply eq_of_forall_ge_iff
  intro t
  rw [fabricTime_le_iff]
  simp only [max_le_iff]
  constructor
  · intro h
    exact ⟨by simpa [profile, capacity] using h (.bar s),
      by simpa [profile, capacity] using h (.out s), h .root, h .ddr⟩
  · rintro ⟨hx, hp, hr, hd'⟩ c
    have ht := (div_nonneg hd f.ddr_pos.le).trans hd'
    cases c with
    | bar i | out i | inn i =>
      by_cases hi : i = s <;> simp [profile, capacity, hi, hx, hp, ht]
    | root => exact hr
    | ddr => exact hd'

/-- Explicit maximum for a pair of switches carrying peer traffic only. -/
noncomputable def pairTime (f : Fabric G S) (a b : S) (x y p q r : ℝ) : ℝ :=
  max (max (x / f.bar a) (y / f.bar b))
    (max (max (max p q / f.up a) (max p q / f.up b)) (r / f.rc))

private theorem pair_time (hab : a ≠ b) (f : Fabric G S) (x y p q r : ℝ) (hr : 0 ≤ r) :
    fabricTime f (profile a b x y p q r 0) = pairTime f a b x y p q r := by
  apply eq_of_forall_ge_iff
  intro t
  rw [fabricTime_le_iff]
  simp only [pairTime, ← max_div_div_right (f.up_pos a).le,
    ← max_div_div_right (f.up_pos b).le, max_le_iff]
  constructor
  · intro h
    exact ⟨⟨by simpa [profile, capacity, hab] using h (.bar a),
      by simpa [profile, capacity, hab.symm] using h (.bar b)⟩,
      ⟨⟨by simpa [profile, capacity, hab] using h (.out a),
        by simpa [profile, capacity, hab] using h (.inn a)⟩,
      ⟨by simpa [profile, capacity, hab.symm] using h (.inn b),
        by simpa [profile, capacity, hab.symm] using h (.out b)⟩⟩, h .root⟩
  · rintro ⟨⟨hx, hy⟩, ⟨⟨hpa, hqa⟩, ⟨hpb, hqb⟩⟩, ht⟩ c
    have h0 := (div_nonneg hr f.rc_pos.le).trans ht
    cases c with
    | bar i | out i | inn i =>
      by_cases ha : i = a
      · subst i
        simp [profile, capacity, *]
      by_cases hb : i = b
      · subst i
        simp [profile, capacity, *]
      simp [profile, capacity, ha, hb, h0]
    | root => exact ht
    | ddr => simpa [profile, capacity] using h0

end ExactTimes

/-- A clique test over every ordered pair of distinct members. -/
def Mutual (f : Fabric G S) (g : Finset G) : Prop :=
  ∀ e ∈ g.offDiag, f.p2p e.1 e.2 = true

/-- Subgroup members hosted on switch `s`. -/
def members (f : Fabric G S) (g : Finset G) (s : S) : Finset G :=
  g.filter fun u => f.sw u = s

/-- Directed edges in `E` running from switch `a` to switch `b`. -/
def edges (f : Fabric G S) (E : Finset (G × G)) (a b : S) : Finset (G × G) :=
  E.filter fun e => f.sw e.1 = a ∧ f.sw e.2 = b

/-- Total directed byte volume in `E` from switch `a` to switch `b`. -/
def volume (f : Fabric G S) (E : Finset (G × G)) (a b : S) (B : ℝ) : ℝ :=
  (edges f E a b).card * B

variable {g : Finset G} {E : Finset (G × G)}

theorem split_card (hab : a ≠ b) (hs : ∀ u ∈ g, f.sw u = a ∨ f.sw u = b) :
    (members f g a).card + (members f g b).card = g.card := by
  have he : members f g b = g.filter fun u => ¬f.sw u = a := by
    ext u
    simp only [members, mem_filter]
    exact and_congr_right fun hu => ⟨fun hb => hb ▸ hab.symm, (hs u hu).resolve_left⟩
  rw [he]
  exact card_filter_add_card_filter_not _

/-- Directed all-to-all has k_A k_B edges in each crossing direction. -/
theorem all_to_all_crossings (hab : a ≠ b) (f : Fabric G S) (g : Finset G) :
    (edges f g.offDiag a b).card = (members f g a).card * (members f g b).card := by
  have he : edges f g.offDiag a b = members f g a ×ˢ members f g b := by
    ext e
    simp only [edges, members, mem_filter, mem_offDiag, mem_product]
    constructor
    · rintro ⟨⟨hu, hv, _⟩, ha, hb⟩
      exact ⟨⟨hu, ha⟩, hv, hb⟩
    · rintro ⟨⟨hu, ha⟩, hv, hb⟩
      exact ⟨⟨hu, hv, fun h => hab (ha.symm.trans ((congrArg f.sw h).trans hb))⟩, ha, hb⟩
  rw [he, card_product]

theorem all_to_all_internal (f : Fabric G S) (g : Finset G) (s : S) :
    (edges f g.offDiag s s).card = (members f g s).card ^ 2 - (members f g s).card := by
  have he : edges f g.offDiag s s = (members f g s).offDiag := by
    ext e
    simp only [edges, members, mem_filter, mem_offDiag]
    tauto
  rw [he, offDiag_card, sq]

theorem local_clique_load (hm : Mutual f g) (hs : ∀ u ∈ g, f.sw u = s)
    (hE : E ⊆ g.offDiag) (B : ℝ) :
    batch f E B = inside s (E.card * B) := by
  have he : batch f E B = ∑ _e ∈ E, inside s B := by
    refine sum_congr rfl fun e he => ?_
    obtain ⟨hu, hv, _⟩ := mem_offDiag.mp (hE he)
    rw [intra_direct (hm e (hE he)) ((hs _ hu).trans (hs _ hv).symm), hs _ hu]
  rw [he]
  funext c
  cases c <;> simp [Finset.sum_apply, inside, profile]

/-- A schedule may contain arbitrary local and crossing edges. The all-to-all,
a ring in any ordering and a matching are all subsets of the directed clique. -/
theorem split_clique_load (hm : Mutual f g) (hab : a ≠ b)
    (hs : ∀ u ∈ g, f.sw u = a ∨ f.sw u = b) (hE : E ⊆ g.offDiag) (B : ℝ) :
    let p := volume f E a b B
    let q := volume f E b a B
    batch f E B = profile a b (volume f E a a B + (p + q))
      (volume f E b b B + (p + q)) p q (p + q) 0 := by
  have he : batch f E B =
      (∑ _e ∈ edges f E a a, inside a B) + (∑ _e ∈ edges f E b b, inside b B) +
      (∑ _e ∈ edges f E a b, across a b B) + (∑ _e ∈ edges f E b a, across b a B) := by
    simp only [edges, sum_filter, ← sum_add_distrib]
    refine sum_congr rfl fun e he => ?_
    obtain ⟨hu, hv, _⟩ := mem_offDiag.mp (hE he)
    rcases hs _ hu with hu' | hu' <;> rcases hs _ hv with hv' | hv' <;>
      simp [route, hm e (hE he), hu', hv', hab, hab.symm]
  rw [he]
  funext c
  cases c with
  | bar i | out i | inn i =>
    by_cases ha : i = a
    · subst i
      simp [inside, across, profile, volume, hab] <;> ring
    by_cases hb : i = b
    · subst i
      simp [inside, across, profile, volume, hab.symm] <;> ring
    simp [inside, across, profile, ha, hb]
  | root | ddr => simp [inside, across, profile, volume]

/-- Exact counts also apply to a directed ring with multiple changes of switch,
or to simultaneous one-way pairs where the reverse volume can be zero. -/
theorem split_uplinks (hm : Mutual f g) (hab : a ≠ b)
    (hs : ∀ u ∈ g, f.sw u = a ∨ f.sw u = b) (hE : E ⊆ g.offDiag) (B : ℝ) :
    let m := max (volume f E a b B) (volume f E b a B)
    uplinkTime f a (batch f E B) = m / f.up a ∧
    uplinkTime f b (batch f E B) = m / f.up b ∧
    batch f E B .root = volume f E a b B + volume f E b a B := by
  simp [split_clique_load hm hab hs hE, uplinkTime, profile, hab, hab.symm, max_comm]

section Cliques

variable [Fintype S]

theorem local_clique_time (hm : Mutual f g) (hs : ∀ u ∈ g, f.sw u = s)
    (hE : E ⊆ g.offDiag) (hB : 0 < B) :
    fabricTime f (batch f E B) = E.card * B / f.bar s := by
  rw [local_clique_load hm hs hE, inside, same_time _ _ _ _ _ _ _ le_rfl]
  have h := div_nonneg (mul_nonneg (Nat.cast_nonneg (α := ℝ) E.card) hB.le) (f.bar_pos s).le
  simp [max_eq_left h]

/-- Exact fabric cut time of a mutual-P2P schedule `E` split across two switches `a` and `b`. -/
noncomputable def splitTime (f : Fabric G S) (E : Finset (G × G)) (a b : S) (B : ℝ) : ℝ :=
  let p := volume f E a b B
  let q := volume f E b a B
  pairTime f a b (volume f E a a B + (p + q)) (volume f E b b B + (p + q)) p q (p + q)

theorem split_clique_time (hm : Mutual f g) (hab : a ≠ b)
    (hs : ∀ u ∈ g, f.sw u = a ∨ f.sw u = b) (hE : E ⊆ g.offDiag) (hB : 0 < B) :
    fabricTime f (batch f E B) = splitTime f E a b B := by
  rw [split_clique_load hm hab hs hE]
  exact pair_time hab f _ _ _ _ _ (by unfold volume; positivity)

/-- Compare cliques under equal edge counts. The common endpoint
floor e can include the busiest GPU's aggregate send or receive time. -/
theorem locality_speedup {g₀ : Finset G} {E₀ : Finset (G × G)} {e : ℝ}
    (hm₀ : Mutual f g₀) (hs₀ : ∀ u ∈ g₀, f.sw u = s) (hE₀ : E₀ ⊆ g₀.offDiag)
    (hm : Mutual f g) (hab : a ≠ b) (hs : ∀ u ∈ g, f.sw u = a ∨ f.sw u = b)
    (hE : E ⊆ g.offDiag) (hcount : E₀.card = E.card) (hB : 0 < B) (he : 0 < e)
    (hslow : min (f.up a) (f.up b) * max e (E.card * B / f.bar s) <
      max (volume f E a b B) (volume f E b a B)) :
    let L := max e (fabricTime f (batch f E₀ B))
    let D := max e (fabricTime f (batch f E B))
    L < D ∧ D / L = splitTime f E a b B / max e (E.card * B / f.bar s) ∧ 1 < D / L := by
  rw [local_clique_time hm₀ hs₀ hE₀ hB, hcount, split_clique_time hm hab hs hE hB]
  let L := max e (E.card * B / f.bar s)
  let m := max (volume f E a b B) (volume f E b a B)
  have hlt : L < m / min (f.up a) (f.up b) := by
    rw [lt_div_iff₀ (lt_min (f.up_pos a) (f.up_pos b)), mul_comm]
    exact hslow
  have hl : L < splitTime f E a b B := by
    apply lt_of_lt_of_le hlt
    apply le_max_of_le_right
    apply le_max_of_le_left
    rcases le_total (f.up a) (f.up b) with ha | hb
    · rw [min_eq_left ha]
      exact le_max_left _ _
    · rw [min_eq_right hb]
      exact le_max_right _ _
  have heL : e ≤ L := le_max_left _ _
  rw [max_eq_right (heL.trans hl.le)]
  exact ⟨hl, rfl, (one_lt_div (he.trans_le heL)).mpr hl⟩

/-- For equal k and a nontrivial split, the critical directional byte count is
k_A k_B B. The reverse direction does not double the uplink time. -/
theorem all_to_all_separation {g₀ : Finset G} {e : ℝ}
    (hm₀ : Mutual f g₀) (hs₀ : ∀ u ∈ g₀, f.sw u = s) (hk : g₀.card = g.card)
    (hm : Mutual f g) (hab : a ≠ b) (hs : ∀ u ∈ g, f.sw u = a ∨ f.sw u = b)
    (hB : 0 < B) (he : 0 < e)
    (hslow : min (f.up a) (f.up b) * max e ((g.card * g.card - g.card : ℕ) * B / f.bar s) <
      ((members f g a).card * (members f g b).card : ℕ) * B) :
    let L := max e (fabricTime f (batch f g₀.offDiag B))
    let D := max e (fabricTime f (batch f g.offDiag B))
    L < D ∧ D / L = splitTime f g.offDiag a b B /
      max e ((g.card * g.card - g.card : ℕ) * B / f.bar s) ∧ 1 < D / L := by
  have hc : g₀.offDiag.card = g.offDiag.card := by rw [offDiag_card, offDiag_card, hk]
  have hvol : volume f g.offDiag b a B = volume f g.offDiag a b B := by
    rw [volume, volume, all_to_all_crossings hab, all_to_all_crossings hab.symm, Nat.mul_comm]
  have h := locality_speedup hm₀ hs₀ (Subset.refl _) hm hab hs (Subset.refl _) hc hB he
  rw [hvol, max_self, volume, all_to_all_crossings hab, offDiag_card] at h
  exact h hslow

end Cliques

/-- An additive, nonnegative host staging delay, separate from bandwidth floors. -/
def staging (f : Fabric G S) (u v : G) (τ : ℝ) : ℝ :=
  if f.p2p u v then 0 else τ

theorem direct_vs_staged (hs : f.sw u ≠ f.sw v) (hp : f.p2p u v = true) (hB : 0 < B)
    {τ : ℝ} (hτ : 0 ≤ τ) :
    let off := { f with p2p := fun _ _ => false }
    let d := route f u v B
    let h := route off u v B
    (∀ i, route f u v B (.out i) = h (.out i) ∧ route f u v B (.inn i) = h (.inn i)) ∧
    d (.out (f.sw u)) = B ∧ d (.inn (f.sw v)) = B ∧
    d .ddr = 0 ∧ h .ddr = 2 * B ∧ d .ddr < h .ddr ∧
    staging f u v τ ≤ staging off u v τ := by
  simp [route, hp, across, bounce, profile, staging, hB, hτ, hs]

section Crossover

variable [Fintype S]

/-- Total single-edge transfer time combining fabric bandwidth floor and host staging delay. -/
noncomputable def edgeTime (f : Fabric G S) (u v : G) (B τ : ℝ) : ℝ :=
  fabricTime f (route f u v B) + staging f u v τ

/-- Effective bottleneck bandwidth along a cross-switch direct P2P path between switches `a` and `b`. -/
noncomputable def peerRate (f : Fabric G S) (a b : S) : ℝ :=
  min (min (f.bar a) (f.bar b)) (min (min (f.up a) (f.up b)) f.rc)

/-- Total time of an intra-switch P2P-disabled host-bounce on switch `s`. -/
noncomputable def hostTime (f : Fabric G S) (s : S) (B τ : ℝ) : ℝ :=
  max (2 * B / f.bar s) (max (B / f.up s) (max (2 * B / f.rc) (2 * B / f.ddr))) + τ

private theorem div_min_pos {x y : ℝ} (hB : 0 < B) (hx : 0 < x) (hy : 0 < y) :
    B / min x y = max (B / x) (B / y) := by
  rcases le_total x y with h | h
  · rw [min_eq_left h, max_eq_left (div_le_div_of_nonneg_left hB.le hx h)]
  · rw [min_eq_right h, max_eq_right (div_le_div_of_nonneg_left hB.le hy h)]

private theorem remote_time (hs : f.sw u ≠ f.sw v) (hp : f.p2p u v = true) (hB : 0 < B)
    (τ : ℝ) : edgeTime f u v B τ = B / peerRate f (f.sw u) (f.sw v) := by
  rw [edgeTime, cross_direct hp hs, across, pair_time hs f _ _ _ _ _ hB.le]
  have bar := lt_min (f.bar_pos (f.sw u)) (f.bar_pos (f.sw v))
  have up := lt_min (f.up_pos (f.sw u)) (f.up_pos (f.sw v))
  rw [peerRate, div_min_pos hB bar (lt_min up f.rc_pos), div_min_pos hB up f.rc_pos,
    div_min_pos hB (f.bar_pos _) (f.bar_pos _), div_min_pos hB (f.up_pos _) (f.up_pos _)]
  simp [pairTime, staging, hp, max_eq_left hB.le]

/-- A direct edge u → v and a same-switch host detour x → y.
The comparison changes sign exactly at B divided by the full host cost. -/
theorem crossover {x y : G} (hs : f.sw u ≠ f.sw v) (hp : f.p2p u v = true)
    (hx : f.sw x = s) (hy : f.sw y = s) (hoff : f.p2p x y = false) (hB : 0 < B)
    {τ : ℝ} (hτ : 0 ≤ τ) :
    (edgeTime f x y B τ < edgeTime f u v B τ ↔
      peerRate f (f.sw u) (f.sw v) < B / hostTime f s B τ) ∧
    (edgeTime f u v B τ < edgeTime f x y B τ ↔
      B / hostTime f s B τ < peerRate f (f.sw u) (f.sw v)) := by
  have hh : edgeTime f x y B τ = hostTime f s B τ := by
    rw [edgeTime, host_detour hoff, hx, hy, bounce, same_time _ _ _ _ _ _ _ (by positivity)]
    simp [hostTime, staging, hoff, two_mul]
  have ht : 0 < hostTime f s B τ :=
    add_pos_of_pos_of_nonneg
      (lt_max_of_lt_left (div_pos (by positivity) (f.bar_pos s))) hτ
  have hr : 0 < peerRate f (f.sw u) (f.sw v) :=
    lt_min (lt_min (f.bar_pos _) (f.bar_pos _))
      (lt_min (lt_min (f.up_pos _) (f.up_pos _)) f.rc_pos)
  rw [hh, remote_time hs hp hB]
  exact ⟨lt_div_comm₀ ht hr, div_lt_comm₀ hr ht⟩

end Crossover

/-- A relay is an alternative schedule consisting of two directed peer transfers. -/
def relay (f : Fabric G S) (u w v : G) (B : ℝ) : Demand S :=
  route f u w B + route f w v B

theorem relay_avoids_host (hu : f.sw u = s) (hw : f.sw w = s) (hv : f.sw v = s)
    (h₁ : f.p2p u w = true) (h₂ : f.p2p w v = true) (B : ℝ) :
    let d := relay f u w v B
    d = inside s (2 * B) ∧ (∀ i, d (.out i) = 0 ∧ d (.inn i) = 0) ∧
    d .root = 0 ∧ d .ddr = 0 := by
  rw [relay, intra_direct h₁ (hu.trans hw.symm), intra_direct h₂ (hw.trans hv.symm), hu, hw]
  refine ⟨?_, ?_, by simp [inside, profile], by simp [inside, profile]⟩
  · funext c
    cases c <;> simp [inside, profile, two_mul]
    split <;> simp
  · intro i
    simp [inside, profile]

section Relay

variable [Fintype S]

/-- An exact formula even in the presence of unrelated simultaneous traffic L. -/
theorem relay_time (hu : f.sw u = s) (hw : f.sw w = s) (hv : f.sw v = s)
    (h₁ : f.p2p u w = true) (h₂ : f.p2p w v = true) (hB : 0 < B) (L : Demand S) :
    fabricTime f (L + relay f u w v B) =
      max (fabricTime f L) ((L (.bar s) + 2 * B) / f.bar s) := by
  rw [(relay_avoids_host hu hw hv h₁ h₂ B).1]
  apply le_antisymm
  · apply (fabricTime_le_iff ..).mpr
    intro c
    by_cases hc : c = .bar s
    · subst c
      apply le_max_of_le_right
      simp [inside, profile, capacity]
    have hz : inside s (2 * B) c = 0 := by
      cases c <;> simp_all [inside, profile]
    rw [Pi.add_apply, hz, add_zero]
    exact le_max_of_le_left (cut_lower_bound f L c)
  · refine max_le (fabricTime_mono f ?_) ?_
    · intro c
      apply le_add_of_nonneg_right
      cases c <;> simp [inside, profile]
      split <;> positivity
    · simpa [capacity, inside, profile] using
        cut_lower_bound f (L + inside s (2 * B)) (.bar s)

/-- The threshold compares the busier uplink direction after staging against
both the old bottleneck and the crossbar with two additional traversals. -/
theorem relay_strict (hu : f.sw u = s) (hw : f.sw w = s) (hv : f.sw v = s)
    (hoff : f.p2p u v = false) (h₁ : f.p2p u w = true) (h₂ : f.p2p w v = true)
    (hB : 0 < B) (L : Demand S)
    (hload : max (fabricTime f L) ((L (.bar s) + 2 * B) / f.bar s) * f.up s <
      max (L (.out s)) (L (.inn s)) + B) :
    fabricTime f (L + relay f u w v B) < fabricTime f (L + route f u v B) := by
  rw [relay_time hu hw hv h₁ h₂ hB, host_detour hoff, hu, hv]
  apply lt_of_lt_of_le ((lt_div_iff₀ (f.up_pos s)).mpr hload)
  simpa [uplinkTime, bounce, profile, max_add_add_right] using
    uplink_lower_bound f (L + bounce s s B) s

end Relay

end MLResearch.PlannerP2PAccessAndSwitchRouting
