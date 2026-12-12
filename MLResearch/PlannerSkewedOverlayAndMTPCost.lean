/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import MLResearch.MoEPrefetchAndExactSuperaccumulators
import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Data.List.Sort

/-! # Route-mass placement, whole-expert barriers and speculative decode pricing -/

namespace MLResearch.PlannerSkewedOverlayAndMTPCost

open Finset

noncomputable section

section Routing

variable {E C : ℕ} {p : Fin E → ℝ}

/-- Marginals of one uniformly sampled routed slot, in order of decreasing popularity. -/
structure Popularity (p : Fin E → ℝ) : Prop where
  sorted : Antitone p
  nonneg : ∀ i, 0 ≤ p i
  total : ∑ i, p i = 1

/-- The first C ranks, starting with rank zero. -/
def residents (E C : ℕ) : Finset (Fin E) := univ.filter fun i => i.val < C

/-- Hit probability of the resident prefix. -/
def hit (p : Fin E → ℝ) (C : ℕ) : ℝ := ∑ i ∈ residents E C, p i

private theorem mem_residents {i : Fin E} : i ∈ residents E C ↔ i.val < C := by
  simp [residents]

private theorem card_residents (hc : C ≤ E) : (residents E C).card = C := by
  rcases hc.eq_or_lt with rfl | h
  · have he : residents C C = univ := by ext i; simp [mem_residents]
    rw [he, card_univ, Fintype.card_fin]
  · have he : residents E C = Iio (⟨C, h⟩ : Fin E) := by
      ext i
      rw [mem_residents, mem_Iio]
      rfl
    rw [he, Fin.card_Iio]

private theorem cross_order {i j : Fin E} (hi : i ∈ residents E C)
    (hj : j ∉ residents E C) : i ≤ j :=
  Fin.le_def.mpr ((mem_residents.mp hi).le.trans (le_of_not_gt (mt mem_residents.mpr hj)))

/-- The popularity prefix wins against every placement using the same number of slots. -/
theorem topC_optimal (hp : Popularity p) (s : Finset (Fin E)) (hs : s.card = C) :
    ∑ i ∈ s, p i ≤ hit p C := by
  have hc : C ≤ E := by simpa [hs] using card_le_univ s
  apply MoEPrefetchAndExactSuperaccumulators.static_cache_exchange p _ s
    ((card_residents hc).trans hs.symm)
  intro i hi j hj
  exact hp.sorted (cross_order (mem_sdiff.mp hi).1 (mem_sdiff.mp hj).2)

/-- Normalization and nonnegative mass include both empty and full residency. -/
theorem hit_bounds (hp : Popularity p) (C : ℕ) : hit p C ∈ Set.Icc (0 : ℝ) 1 := by
  refine ⟨sum_nonneg fun i _ => hp.nonneg i, ?_⟩
  rw [← hp.total]
  exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun i _ _ => hp.nonneg i)

/-- Exact Chebyshev surplus as a sum over all hot/cold pairs. -/
theorem hit_surplus (hp : Popularity p) (hc : C ≤ E) :
    hit p C * E - C = ∑ i ∈ residents E C, ∑ j ∈ (residents E C)ᶜ, (p i - p j) := by
  have tail : ∑ j ∈ (residents E C)ᶜ, p j = 1 - hit p C :=
    eq_sub_of_add_eq ((sum_compl_add_sum _ _).trans hp.total)
  simp_rw [sum_sub_distrib, sum_const, nsmul_eq_mul, tail]
  rw [← mul_sum, card_compl, Fintype.card_fin, card_residents hc, Nat.cast_sub hc]
  unfold hit
  ring

private theorem size_pos (hp : Popularity p) : (0 : ℝ) < E := by
  have he : E ≠ 0 := by
    rintro rfl
    simpa using hp.total
  positivity

private theorem cross_nonneg (hp : Popularity p) {i j : Fin E}
    (hi : i ∈ residents E C) (hj : j ∈ (residents E C)ᶜ) : 0 ≤ p i - p j :=
  sub_nonneg.mpr (hp.sorted (cross_order hi (mem_compl.mp hj)))

/-- Even with ties the optimal hot mass dominates the uniform capacity fraction. -/
theorem chebyshev_hit (hp : Popularity p) (hc : C ≤ E) :
    (C : ℝ) / E ≤ hit p C := by
  rw [div_le_iff₀ (size_pos hp), ← sub_nonneg, hit_surplus hp hc]
  exact sum_nonneg fun _ hi => sum_nonneg fun _ hj => cross_nonneg hp hi hj

/-- Strict dominance needs only one unequal cross pair, even if the cut itself is tied. -/
theorem strict_hit_iff (hp : Popularity p) (hc : C ≤ E) :
    (C : ℝ) / E < hit p C ↔
      ∃ i ∈ residents E C, ∃ j ∈ (residents E C)ᶜ, p j < p i := by
  rw [div_lt_iff₀ (size_pos hp), ← sub_pos, hit_surplus hp hc,
    sum_pos_iff_of_nonneg (fun _ hi => sum_nonneg fun _ hj => cross_nonneg hp hi hj)]
  refine exists_congr fun i => and_congr_right fun hi => ?_
  rw [sum_pos_iff_of_nonneg (fun _ hj => cross_nonneg hp hi hj)]
  simp only [sub_pos]

/-- A strict drop between the last resident and first spill implies a strict gain. -/
theorem strict_hit_of_drop (hp : Popularity p) (h₀ : 0 < C) (hc : C < E)
    (drop : p ⟨C, hc⟩ < p ⟨C - 1, by omega⟩) : (C : ℝ) / E < hit p C := by
  apply (strict_hit_iff hp hc.le).mpr
  exact ⟨⟨C - 1, by omega⟩, mem_residents.mpr (Nat.sub_lt h₀ Nat.one_pos),
    ⟨C, hc⟩, mem_compl.mpr (mt mem_residents.mp (lt_irrefl C)), drop⟩

/-- Ratio of uniform to actual cold route mass, used only when some mass spills. -/
def spillFactor (u h : ℝ) : ℝ := (1 - u) / (1 - h)

/-- Every linear spill charge (including service and round-trip bytes) has the same factor. -/
theorem cold_overcharge (hp : Popularity p) (hc : C ≤ E) (spill : hit p C < 1) :
    let u := (C : ℝ) / E
    let h := hit p C
    1 ≤ spillFactor u h ∧ (1 < spillFactor u h ↔ u < h) ∧
      ∀ w : ℝ, (1 - u) * w = spillFactor u h * ((1 - h) * w) := by
  dsimp only [spillFactor]
  have hs := sub_pos.mpr spill
  rw [le_div_iff₀ hs, lt_div_iff₀ hs, one_mul]
  refine ⟨sub_le_sub_left (chebyshev_hit hp hc) _, by constructor <;> intro h <;> linarith, ?_⟩
  intro w
  rw [← mul_assoc, div_mul_cancel₀ _ hs.ne']

/-- At quarter capacity a three-quarter hit rate gives exactly triple the spill charge. -/
theorem qfn_overcharge :
    spillFactor (128 / 512) (3 / 4) = 3 ∧
    ∀ h, 3 / 4 ≤ h → h < 1 → 3 ≤ spillFactor (128 / 512) h := by
  constructor
  · norm_num [spillFactor]
  · intro h hh hs
    rw [spillFactor, le_div_iff₀ (sub_pos.mpr hs)]
    linarith

end Routing

/-- Serial per-layer cost with an incremental cold penalty and both PCIe directions. -/
def overlay (hot cold pcie h : ℝ) : ℝ := hot + (1 - h) * (cold + pcie)

/-- Width of the open interval of PP costs that change the planner's strict choice. -/
theorem overlay_gap (hot cold pcie u h : ℝ) :
    overlay hot cold pcie u - overlay hot cold pcie h = (h - u) * (cold + pcie) := by
  unfold overlay
  ring

/-- The PP price lies strictly between the actual and priced overlay costs exactly when
the break-even hit rate lies strictly between the uniform and actual hit rates. -/
theorem overlay_inversion_iff (hot cold pcie u h pp : ℝ) (penalty : 0 < cold + pcie) :
    (overlay hot cold pcie h < pp ∧ pp < overlay hot cold pcie u) ↔
      1 - (pp - hot) / (cold + pcie) ∈ Set.Ioo u h := by
  rw [Set.mem_Ioo, lt_sub_comm, sub_lt_comm, div_lt_iff₀ penalty, lt_div_iff₀ penalty]
  unfold overlay
  constructor <;> rintro ⟨a, b⟩ <;> constructor <;> linarith

section Barriers

variable {m : ℕ} [NeZero m]

/-- Deterministic bottleneck mass on a nonempty participant set. -/
def peak (q : Fin m → ℝ) : ℝ := univ.sup' univ_nonempty q

private theorem le_peak (q : Fin m → ℝ) (i : Fin m) : q i ≤ peak q :=
  le_sup' q (mem_univ i)

/-- Uniform average pricing is a lower bound on the largest participant mean. -/
theorem mean_le_peak (q : Fin m → ℝ) : (∑ i, q i) / m ≤ peak q := by
  rw [div_le_iff₀ (Nat.cast_pos.mpr (NeZero.pos m))]
  simpa [mul_comm] using sum_le_card_nsmul univ q (peak q) (fun i _ => le_peak q i)

/-- Ratio to the equal-share cost, for a tier with positive total mass. -/
def imbalance (q : Fin m → ℝ) : ℝ := peak q / ((∑ i, q i) / m)

/-- Exact multiplier and its equality case, including participants of zero mass. -/
theorem imbalance_exact (q : Fin m → ℝ) (hq : 0 < ∑ i, q i) :
    let avg := (∑ i, q i) / m
    peak q = imbalance q * avg ∧ 1 ≤ imbalance q ∧
      (imbalance q = 1 ↔ ∀ i, q i = avg) := by
  have hm : (0 : ℝ) < m := Nat.cast_pos.mpr (NeZero.pos m)
  have ha := div_pos hq hm
  dsimp only [imbalance]
  rw [div_mul_cancel₀ _ ha.ne', le_div_iff₀ ha, div_eq_iff ha.ne', one_mul]
  refine ⟨rfl, mean_le_peak q, ?_⟩
  constructor
  · intro he i
    rw [← he]
    refine le_antisymm (le_peak q i) (le_of_not_gt fun h => ?_)
    have hlt : (∑ j, q j) < ∑ _j : Fin m, peak q :=
      sum_lt_sum (fun j _ => le_peak q j) ⟨i, mem_univ i, h⟩
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, he,
      mul_div_cancel₀ _ hm.ne'] at hlt
    exact lt_irrefl _ hlt
  · intro he
    exact le_antisymm (sup'_le _ _ fun i _ => (he i).le) (mean_le_peak q)

/-- On any finite trace distribution the expected maximum dominates the maximum
of the expected loads. This step needs no independence or negative association. -/
theorem peak_mean_le_expected_peak {n : ℕ} (w : Fin n → ℝ) (hw : ∀ t, 0 ≤ w t)
    (x : Fin n → Fin m → ℝ) :
    peak (fun i => ∑ t, w t * x t i) ≤ ∑ t, w t * peak (x t) := by
  apply sup'_le
  intro i _
  exact sum_le_sum fun t _ => mul_le_mul_of_nonneg_left (le_peak (x t) i) (hw t)

private def lightest (q : Fin m → ℝ) : Fin m :=
  (exists_min_image univ q univ_nonempty).choose

private theorem lightest_le (q : Fin m → ℝ) (j : Fin m) : q (lightest q) ≤ q j :=
  (exists_min_image univ q univ_nonempty).choose_spec.2 j (mem_univ j)

private def assign (q : Fin m → ℝ) (w : ℝ) (i : Fin m) : ℝ :=
  q i + if lightest q = i then w else 0

/-- Longest processing time first. Sort by decreasing mass and place each expert
whole on a currently least-loaded participant, breaking ties arbitrarily. -/
def lpt (m : ℕ) [NeZero m] {E : ℕ} (p : Fin E → ℝ) : Fin m → ℝ :=
  ((List.ofFn p).mergeSort fun a b => decide (a ≥ b)).foldl assign (fun _ => 0)

private theorem fold_mass (ws : List ℝ) (q : Fin m → ℝ) :
    ∑ i, ws.foldl assign q i = (∑ i, q i) + ws.sum := by
  induction ws generalizing q with
  | nil => simp
  | cons w ws ih =>
    rw [List.foldl_cons, ih, List.sum_cons]
    simp [assign, sum_add_distrib, add_assoc]

/-- Every unit of tier mass is assigned exactly once. -/
theorem lpt_mass (m : ℕ) [NeZero m] {E : ℕ} (p : Fin E → ℝ) :
    ∑ i, lpt m p i = ∑ e, p e := by
  unfold lpt
  rw [fold_mass, (List.mergeSort_perm _ _).sum_eq, List.sum_ofFn, sum_const_zero, zero_add]

private theorem fold_spread (ws : List ℝ) (q : Fin m → ℝ) (P : ℝ)
    (hw : ∀ w ∈ ws, w ∈ Set.Icc (0 : ℝ) P) (hq : ∀ i j, q i ≤ q j + P) :
    ∀ i j, ws.foldl assign q i ≤ ws.foldl assign q j + P := by
  induction ws generalizing q with
  | nil => exact hq
  | cons w ws ih =>
    rw [List.foldl_cons]
    apply ih _ (fun v hv => hw v (List.mem_cons_of_mem _ hv))
    intro i j
    obtain ⟨h₀, hP⟩ := hw w List.mem_cons_self
    have hj : q j ≤ assign q w j := by
      unfold assign
      split <;> linarith
    apply le_trans _ (add_le_add_left hj P)
    unfold assign
    split
    · next hi => exact add_le_add (hi ▸ lightest_le q j) hP
    · rw [add_zero]
      exact hq i j

variable {E : ℕ} [NeZero E]

/-- Summing the greedy load spread over the other participants gives the sharper
Graham bound with coefficient (m - 1) / m on the largest expert. -/
theorem lpt_balance (m : ℕ) [NeZero m] (p : Fin E → ℝ) (hp : ∀ e, 0 ≤ p e) :
    peak (lpt m p) ≤ ((∑ e, p e) + (m - 1 : ℝ) * peak p) / m := by
  have hP := (hp 0).trans (le_peak p 0)
  have spread : ∀ i j, lpt m p i ≤ lpt m p j + peak p := by
    apply fold_spread
    · intro w hw
      obtain ⟨e, rfl⟩ := List.mem_ofFn.mp (List.mem_mergeSort.mp hw)
      exact ⟨hp e, le_peak p e⟩
    · intro _ _
      exact le_add_of_nonneg_right hP
  apply sup'_le
  intro i _
  have hs : (∑ _j : Fin m, lpt m p i) ≤
      ∑ j, (lpt m p j + peak p - if i = j then peak p else 0) := by
    apply sum_le_sum
    intro j _
    by_cases hij : i = j
    · subst j
      simp
    · simpa [hij] using spread i j
  rw [sum_sub_distrib, sum_add_distrib, Fintype.sum_ite_eq, lpt_mass, sum_const,
    sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, nsmul_eq_mul] at hs
  rw [le_div_iff₀ (Nat.cast_pos.mpr (NeZero.pos m))]
  linarith

/-- In particular greedy assignment overshoots the mean by at most one expert. -/
theorem lpt_mean_add_max (m : ℕ) [NeZero m] (p : Fin E → ℝ) (hp : ∀ e, 0 ≤ p e) :
    peak (lpt m p) ≤ (∑ e, p e) / m + peak p := by
  have hm : (0 : ℝ) < m := Nat.cast_pos.mpr (NeZero.pos m)
  apply (lpt_balance m p hp).trans
  rw [div_le_iff₀ hm, add_mul, div_mul_cancel₀ _ hm.ne']
  linarith [(hp 0).trans (le_peak p 0)]

/-- Equal-length contiguous ID blocks for a tier of m times b experts. -/
def contiguous (m b : ℕ) (p : Fin (m * b) → ℝ) (j : Fin m) : ℝ :=
  ∑ i with j.val * b ≤ i.val ∧ i.val < (j.val + 1) * b, p i

/-- When the first ID block alone exceeds the Graham bound, LPT strictly improves
the barrier. The test uses only input masses and permits arbitrary ID order. -/
theorem lpt_beats_contiguous {b : ℕ} [NeZero b] (p : Fin (m * b) → ℝ)
    (hp : ∀ e, 0 ≤ p e)
    (skew : ((∑ e, p e) + (m - 1 : ℝ) * peak p) / m < hit p b) :
    peak (lpt m p) < peak (contiguous m b p) := by
  have first : contiguous m b p 0 = hit p b := by simp [contiguous, hit, residents]
  exact (lpt_balance m p hp).trans_lt (skew.trans_le (first ▸ le_peak (contiguous m b p) 0))

end Barriers

section MTP

variable {D : ℕ}

/-- Entry j is the unconditional probability of accepting at least j+1 drafts. -/
structure Survival (α : Fin D → ℝ) : Prop where
  decreasing : Antitone α
  bounds : ∀ j, α j ∈ Set.Icc (0 : ℝ) 1

/-- Tail probabilities of the accepted prefix length, supported on 0 through D. -/
def tails (law : Fin (D + 1) → ℝ) (j : Fin D) : ℝ :=
  ∑ k, if j.val < k.val then law k else 0

/-- The prefix events are nested for any law of the accepted length. -/
theorem tails_valid (law : Fin (D + 1) → ℝ) (hn : ∀ k, 0 ≤ law k)
    (ht : ∑ k, law k = 1) : Survival (tails law) := by
  constructor
  · intro i j hij
    apply sum_le_sum
    intro k _
    split_ifs with hj hi
    · exact le_rfl
    · exact (hi (lt_of_le_of_lt (Fin.le_def.mp hij) hj)).elim
    · exact hn k
    · exact le_rfl
  · intro j
    constructor
    · exact sum_nonneg fun k _ => ite_nonneg (hn k) le_rfl
    · rw [tails, ← sum_filter, ← ht]
      exact sum_le_univ_sum_of_nonneg hn

/-- Mean emitted tokens per transaction, including one correction or bonus token. -/
def emitted (α : Fin D → ℝ) : ℝ := 1 + ∑ j, α j

/-- Tail-sum identity, with no independence assumption on successive acceptances. -/
theorem emitted_eq_expectation (law : Fin (D + 1) → ℝ) (ht : ∑ k, law k = 1) :
    emitted (tails law) = ∑ k, (1 + (k.val : ℝ)) * law k := by
  unfold emitted tails
  rw [sum_comm]
  simp_rw [add_mul, one_mul]
  rw [sum_add_distrib, ht]
  congr 1
  apply sum_congr rfl
  intro k _
  rw [← sum_filter, sum_const, nsmul_eq_mul, ← residents,
    card_residents (Nat.le_of_lt_succ k.isLt)]

/-- The amortization denominator is positive even at depth zero or with no accepts. -/
theorem emitted_bounds {α : Fin D → ℝ} (hα : Survival α) :
    emitted α ∈ Set.Icc (1 : ℝ) (1 + D) := by
  constructor
  · exact le_add_of_nonneg_right (sum_nonneg fun j _ => (hα.bounds j).1)
  · unfold emitted
    apply add_le_add_right
    simpa using sum_le_card_nsmul univ α 1 (fun j _ => (hα.bounds j).2)

private theorem emitted_pos {α : Fin D → ℝ} (hα : Survival α) : 0 < emitted α :=
  zero_lt_one.trans_le (emitted_bounds hα).1

/-- A PP topology's verifier latency by physical width and exposed draft time per hop. -/
structure Topology where
  /-- Time to run one verifier batch of the given physical width. -/
  verify : ℕ → ℝ
  /-- Incremental time exposed by each tail-stage draft hop. -/
  draft : ℝ

/-- Full transaction time, including the width D+1 verification. -/
def transaction (a : Topology) (D : ℕ) : ℝ := a.verify (D + 1) + D * a.draft

/-- Width-one decode plus a tail-stage charge for each draft. -/
def blind (a : Topology) (D : ℕ) : ℝ := a.verify 1 + D * a.draft

/-- Long-run time per emitted token under fixed-depth pricing. -/
def effective (a : Topology) (α : Fin D → ℝ) : ℝ := transaction a D / emitted α

/-- Better prefix survival can only reduce the amortized price at fixed transaction cost. -/
theorem effective_antitone (a : Topology) {α β : Fin D → ℝ} (hα : Survival α)
    (cost : 0 ≤ transaction a D) (hab : ∀ j, α j ≤ β j) :
    effective a β ≤ effective a α := by
  apply div_le_div_of_nonneg_left cost (emitted_pos hα)
  exact add_le_add_right (sum_le_sum fun j _ => hab j) _

/-- One strict improvement suffices when a transaction takes positive time. -/
theorem effective_strict (a : Topology) {α β : Fin D → ℝ} (hα : Survival α)
    (cost : 0 < transaction a D) (hab : ∀ j, α j ≤ β j) (gain : ∃ j, α j < β j) :
    effective a β < effective a α := by
  obtain ⟨j, hj⟩ := gain
  apply div_lt_div_of_pos_left cost (emitted_pos hα)
  exact add_lt_add_right (sum_lt_sum (fun i _ => hab i) ⟨j, mem_univ j, hj⟩) _

/-- Exact acceptance threshold for speedup over ordinary one-row decode. -/
theorem mtp_breakeven_iff (a : Topology) {α : Fin D → ℝ} (hα : Survival α)
    (base : 0 < a.verify 1) :
    effective a α < a.verify 1 ↔ transaction a D / a.verify 1 < emitted α := by
  rw [effective, div_lt_iff₀ (emitted_pos hα), div_lt_iff₀ base, mul_comm]

/-- A loses on blind pricing and wins per emitted token precisely in this open
interval of exposed draft costs. B may have a different acceptance law or depth zero. -/
theorem heterogeneous_inversion_iff {K : ℕ} (a b : Topology)
    {α : Fin D → ℝ} {β : Fin K → ℝ} (hα : Survival α) (hβ : Survival β) :
    (blind b K < blind a D ∧ effective a α < effective b β) ↔
      (D : ℝ) * a.draft ∈ Set.Ioo (blind b K - a.verify 1)
        (transaction b K * emitted α / emitted β - a.verify (D + 1)) := by
  rw [Set.mem_Ioo, effective, effective, div_lt_div_iff₀ (emitted_pos hα) (emitted_pos hβ),
    lt_sub_iff_add_lt, lt_div_iff₀ (emitted_pos hβ)]
  unfold blind transaction
  constructor <;> rintro ⟨h, g⟩ <;> constructor <;> linarith

/-- For the same drafts, the tail penalty must fall strictly between the one-row
verifier saving and the batched saving. Acceptance cancels only in this comparison. -/
theorem tail_distortion_iff (a b : Topology) {α : Fin D → ℝ} (hα : Survival α) :
    (blind b D < blind a D ∧ effective a α < effective b α) ↔
      (D : ℝ) * (a.draft - b.draft) ∈ Set.Ioo (b.verify 1 - a.verify 1)
        (b.verify (D + 1) - a.verify (D + 1)) := by
  rw [Set.mem_Ioo, effective, effective, div_lt_div_iff_of_pos_right (emitted_pos hα)]
  unfold transaction blind
  constructor <;> rintro ⟨h, g⟩ <;> constructor <;> linarith

end MTP

end

end MLResearch.PlannerSkewedOverlayAndMTPCost
