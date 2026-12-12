/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNSignedKeyChunkWYAndTF32Stability
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.LinearAlgebra.Matrix.Block

/-! # Track 89 · Decay-potential tile skipping in the GDN prefill inverse

We use the inclusive time coordinate of ERH §19 Lemma a:factor. Zero gates
are handled separately by the exact hard-break theorem. All norms on
matrices are induced maximum absolute row sums.
-/

namespace MLResearch.QFNDecayPotentialChunkWYTileSkip

noncomputable section
open Finset
open scoped Matrix Matrix.Norms.Operator NNReal

variable {n : ℕ}

/-- Cumulative negative log decay, including the gate at the destination. -/
def potential (dt : Fin n → ℝ) (i : Fin n) : ℝ := ∑ k ∈ Iic i, dt k

/-- Only the gates strictly after the source and through the destination contribute. -/
theorem potential_gap (dt : Fin n → ℝ) {j i : Fin n} (h : j ≤ i) :
    potential dt i - potential dt j = ∑ k ∈ Ioc j i, dt k := by
  unfold potential
  rw [← Iic_union_Ioc_eq_Iic h, sum_union (Iic_disjoint_Ioc le_rfl), add_sub_cancel_left]

/-- A product of positive step decays factors through two scalar potentials. -/
theorem decay_factor (lam : Fin n → ℝ) (hp : ∀ k, 0 < lam k) {j i : Fin n} (h : j ≤ i) :
    let t := potential fun k => -Real.log (lam k)
    ∏ k ∈ Ioc j i, lam k = Real.exp (-(t i - t j)) := by
  dsimp only
  rw [potential_gap _ h, sum_neg_distrib, neg_neg, Real.exp_sum]
  exact prod_congr rfl fun k _ => (Real.exp_log (hp k)).symm

/-- Nonnegative log increments make the inclusive potential monotone. -/
theorem potential_mono {dt : Fin n → ℝ} (hd : ∀ k, 0 ≤ dt k) :
    Monotone (potential dt) := by
  intro j i h
  apply sub_nonneg.mp
  rw [potential_gap _ h]
  exact sum_nonneg fun k _ => hd k

/-- Widening either endpoint can only increase a causal displacement. -/
theorem nested_gap {t : Fin n → ℝ} (ht : Monotone t) {j₁ j₂ i₁ i₂ : Fin n}
    (hj : j₁ ≤ j₂) (h : j₂ ≤ i₁) (hi : i₁ ≤ i₂) :
    0 ≤ t i₁ - t j₂ ∧ t i₁ - t j₂ ≤ t i₂ - t j₁ :=
  ⟨sub_nonneg.mpr (ht h), sub_le_sub (ht hi) (ht hj)⟩

/-- Real square matrices on the token indices of a chunk. -/
abbrev Mat (C : ℕ) := Matrix (Fin C) (Fin C) ℝ

/-- The 16-row tile containing a token. -/
def tile (i : Fin 64) : Fin 4 := ⟨i.val / 16, by omega⟩

/-- Top row of a tile. -/
def first (r : Fin 4) : Fin 64 := ⟨16 * r.val, by omega⟩

/-- Rightmost column of a tile. -/
def last (c : Fin 4) : Fin 64 := ⟨16 * c.val + 15, by omega⟩

/-- A single comparison at the closest corner, shared by every lane in the tile. -/
def Passes (t : Fin 64 → ℝ) (v : ℝ) (r c : Fin 4) : Prop :=
  v ≤ t (first r) - t (last c)

private lemma endpoints {r c : Fin 4} (hrc : c < r) : last c < first r := by
  simp only [Fin.lt_def, first, last] at *
  omega

/-- The top-right corner is an attained minimum among all 256 displacements. -/
theorem tile_minimum {t : Fin 64 → ℝ} (ht : Monotone t) {r c : Fin 4} (hrc : c < r) :
    IsLeast {d | ∃ i j, tile i = r ∧ tile j = c ∧ d = t i - t j}
      (t (first r) - t (last c)) := by
  constructor
  · refine ⟨first r, last c, ?_, ?_, rfl⟩ <;> apply Fin.ext <;>
      simp only [tile, first, last] <;> omega
  · rintro _ ⟨i, j, rfl, rfl, rfl⟩
    refine (nested_gap ht ?_ (endpoints hrc).le ?_).2 <;>
      simp only [Fin.le_def, first, last, tile] <;> omega

/-- Strict lower WY coefficient for a gate and a signed key dot product. -/
def coupling (t β : Fin 64 → ℝ) (gram : Mat 64) : Mat 64 :=
  fun i j => if j < i then β i * gram i j * Real.exp (-(t i - t j)) else 0

/-- Every entry of a passing tile obeys both the signed-key and the uniform cap. -/
theorem tile_certificate {t β : Fin 64 → ℝ} {gram : Mat 64} {b v : ℝ}
    (ht : Monotone t) {r c : Fin 4} (hrc : c < r) (hp : Passes t v r c)
    {i j : Fin 64} (hi : tile i = r) (hj : tile j = c)
    (hb : |β i| ≤ b) (hbk : b * |gram i j| ≤ 1) :
    Real.exp (-(t i - t j)) ≤ Real.exp (-v) ∧
    |coupling t β gram i j| ≤ b * |gram i j| * Real.exp (-v) ∧
    b * |gram i j| * Real.exp (-v) ≤ Real.exp (-v) := by
  have hgap := (tile_minimum ht hrc).2 (show t i - t j ∈ _ from ⟨i, j, hi, hj, rfl⟩)
  have he := Real.exp_le_exp.mpr (neg_le_neg (le_trans hp hgap))
  have hji : j < i := by
    subst r c
    simp only [Fin.lt_def, tile] at *
    omega
  refine ⟨he, ?_, mul_le_of_le_one_left (Real.exp_pos _).le hbk⟩
  rw [coupling, ite_eq_left hji, abs_mul, abs_mul, abs_of_pos (Real.exp_pos _)]
  exact mul_le_mul (mul_le_mul_of_nonneg_right hb (abs_nonneg _)) he
    (Real.exp_pos _).le (mul_nonneg ((abs_nonneg _).trans hb) (abs_nonneg _))

/-- Passing tiles form a downward-left closed subset of the strict block triangle. -/
theorem skip_closure {t : Fin 64 → ℝ} (ht : Monotone t) {v : ℝ} {r c a b : Fin 4}
    (hrc : c < r) (hp : Passes t v r c) (ha : r ≤ a) (hb : b ≤ c) :
    b < a ∧ Passes t v a b := by
  refine ⟨lt_of_le_of_lt hb (hrc.trans_le ha), le_trans hp ?_⟩
  refine (nested_gap ht ?_ (endpoints hrc).le ?_).2 <;>
    simp only [Fin.le_def, first, last] at * <;> omega

/-- A single sufficiently large boundary step certifies the entire crossing quadrant. -/
theorem boundary_reset {dt : Fin 64 → ℝ} (hd : ∀ i, 0 ≤ dt i) {v : ℝ} {m : Fin 4}
    (hm : v ≤ dt (first m)) {r c : Fin 4} (hr : m ≤ r) (hc : c < m) :
    Passes (potential dt) v r c := by
  unfold Passes
  rw [potential_gap _ (endpoints (hc.trans_le hr)).le]
  refine hm.trans (single_le_sum (f := dt) (fun i _ => hd i) (mem_Ioc.mpr ⟨endpoints hc, ?_⟩))
  simp only [Fin.le_def, first] at *
  omega

/-! ## Exact inversion across a hard break -/

private lemma lower_system {L : Mat n} (hl : ∀ i j, i ≤ j → L i j = 0) :
    (1 + L).IsLowerTriangular := by
  intro i j h
  change i < j at h
  simp [h.ne, hl i j h.le]

/-- Strict lower coefficients give a two-sided unit lower solve at every chunk size. -/
theorem unit_lower_inverse {L : Mat n} (hl : ∀ i j, i ≤ j → L i j = 0) :
    IsUnit (1 + L) ∧ (1 + L)⁻¹.IsLowerTriangular ∧
    (1 + L) * (1 + L)⁻¹ = 1 ∧ (1 + L)⁻¹ * (1 + L) = 1 := by
  have h : IsUnit (1 + L) := by
    rw [Matrix.isUnit_iff_isUnit_det, Matrix.det_of_isLowerTriangular _ (lower_system hl)]
    simp [hl]
  let _ := h.invertible
  exact ⟨h, Matrix.blockTriangular_inv_of_blockTriangular (lower_system hl),
    Matrix.mul_inv_of_invertible _, Matrix.inv_mul_of_invertible _⟩

private lemma independent {A : Mat n} (hA : A * A⁻¹ = 1) (p : Fin n → Prop)
    [DecidablePred p] (hz : ∀ i j, p i → ¬p j → A i j = 0) :
    (A.toBlock p p)⁻¹ = A⁻¹.toBlock p p := by
  have h : A.toBlock p (fun j => ¬p j) = 0 := by
    ext i j
    exact hz i j i.property j.property
  apply Matrix.inv_eq_right_inv
  simpa only [Matrix.toBlock_mul_eq_add p p p, h, Matrix.zero_mul, add_zero, Matrix.toBlock_one_self]
    using congrArg (fun M : Mat n => M.toBlock p p) hA

/-- A hard break preserves crossing zeros and permits two independent principal solves. -/
theorem hard_break {L : Mat n} (hl : ∀ i j, i ≤ j → L i j = 0) (m : ℕ)
    (hz : ∀ i j : Fin n, m ≤ i.val → j.val < m → L i j = 0) :
    let A := 1 + L
    let p := fun i : Fin n => i.val < m
    let q := fun i : Fin n => m ≤ i.val
    (∀ i j, q i → p j → A⁻¹ i j = 0) ∧
      (A.toBlock p p)⁻¹ = A⁻¹.toBlock p p ∧ (A.toBlock q q)⁻¹ = A⁻¹.toBlock q q := by
  obtain ⟨hu, _, hr, _⟩ := unit_lower_inverse hl
  let _ := hu.invertible
  have hcross (i j : Fin n) (hi : m ≤ i.val) (hj : j.val < m) : (1 + L) i j = 0 := by
    simp [show i ≠ j by omega, hz i j hi hj]
  let b := fun i : Fin n => if i.val < m then 0 else 1
  have htri : (1 + L).BlockTriangular b := by
    intro i j hij
    unfold b at hij
    split_ifs at hij <;> first | omega | exact hcross i j (by omega) (by omega)
  refine ⟨fun i j hi hj => Matrix.blockTriangular_inv_of_blockTriangular htri ?_,
    independent hr _ ?_, independent hr _ ?_⟩
  · change m ≤ i.val at hi
    change j.val < m at hj
    simp [b, hj, not_lt.mpr hi]
  · intro i j hi hj
    exact lower_system hl (show i < j from Fin.lt_def.mpr (lt_of_lt_of_le hi (le_of_not_gt hj)))
  · exact fun i j hi hj => hcross i j hi (lt_of_not_ge hj)

/-! ## Perturbation identities and row sums -/

/-- Input tiles removed from L. A nonzero inverse tile may still be generated by fill-in. -/
def dropped (L : Mat 64) (mask : Finset (Fin 4 × Fin 4)) : Mat 64 :=
  fun i j => if (tile i, tile j) ∈ mask then L i j else 0

/-- Entrywise envelope with support strictly below the block diagonal. -/
def Covered (E : Mat 64) (e : ℝ) : Prop :=
  ∀ i j, |E i j| ≤ e ∧ (tile i ≤ tile j → E i j = 0)

/-- Any subset of certified tiles inherits the exponential cap, even for signed keys. -/
theorem mask_envelope {t β : Fin 64 → ℝ} {gram : Mat 64} {v : ℝ}
    (ht : Monotone t) (hk : ∀ i j, |β i * gram i j| ≤ 1)
    {mask : Finset (Fin 4 × Fin 4)}
    (hm : ∀ r c, (r, c) ∈ mask → c < r ∧ Passes t v r c) :
    Covered (dropped (coupling t β gram) mask) (Real.exp (-v)) := by
  intro i j
  unfold dropped
  split
  · rename_i h
    obtain ⟨hrc, hp⟩ := hm _ _ h
    have hbk := hk i j
    rw [abs_mul] at hbk
    obtain ⟨_, hu, hv⟩ := tile_certificate ht hrc hp rfl rfl le_rfl hbk
    exact ⟨hu.trans hv, fun hle => (hrc.not_ge hle).elim⟩
  · exact ⟨by rw [abs_zero]; positivity, fun _ => rfl⟩

private lemma row_le (M : Mat n) (i : Fin n) : ∑ j, |M i j| ≤ ‖M‖ := by
  rw [Matrix.linfty_opNorm_def]
  simpa only [NNReal.coe_sum, coe_nnnorm, Real.norm_eq_abs] using
    (NNReal.coe_le_coe.mpr (le_sup (f := fun k : Fin n => ∑ j, ‖M k j‖₊) (mem_univ i)))

private lemma of_rows (M : Mat n) {b : ℝ} (hb : 0 ≤ b)
    (h : ∀ i, ∑ j, |M i j| ≤ b) : ‖M‖ ≤ b := by
  rw [Matrix.linfty_opNorm_def]
  apply (NNReal.coe_le_coe (r₂ := ⟨b, hb⟩)).mpr (Finset.sup_le ?_)
  intro i _
  apply NNReal.coe_le_coe.mp
  change (↑(∑ j, ‖M i j‖₊) : ℝ) ≤ b
  simpa only [NNReal.coe_sum, coe_nnnorm, Real.norm_eq_abs] using h i

private lemma tile_row {E : Mat 64} {e : ℝ} (he : Covered E e) (i : Fin 64) :
    ∑ j, |E i j| ≤ (↑(first (tile i)).val : ℝ) * e := by
  rw [← sum_subset (subset_univ (Iio (first (tile i)))) (fun j _ hj => by
    rw [(he i j).2 (by simp only [mem_Iio, Fin.lt_def, Fin.le_def, tile, first] at *; omega),
      abs_zero])]
  simpa only [Fin.card_Iio, nsmul_eq_mul] using
    sum_le_card_nsmul (Iio (first (tile i))) (fun j => |E i j|) e (fun j _ => (he i j).1)

/-- At least the row's own 16 columns are excluded, giving the C − B factor 48. -/
theorem dropped_norm {E : Mat 64} {e : ℝ} (he : Covered E e) : ‖E‖ ≤ 48 * e := by
  have he0 := (abs_nonneg _).trans (he 0 0).1
  apply of_rows _ (by positivity)
  intro i
  refine (tile_row he i).trans (mul_le_mul_of_nonneg_right ?_ he0)
  exact_mod_cast (show (first (tile i)).val ≤ 48 by simp only [first, tile]; omega)

/-- The inverse after one residual correction with the retained system S. -/
def oneStep (S E : Mat n) : Mat n := S⁻¹ - S⁻¹ * E * S⁻¹

/-- Exact resolvent identity for the pure tile drop, in multiplication order. -/
theorem drop_identity {A S E : Mat n} (h : A = S + E) (ha : IsUnit A) (hs : IsUnit S) :
    A⁻¹ - S⁻¹ = -S⁻¹ * E * A⁻¹ := by
  have he : E = A - S := by rw [h, add_sub_cancel_left]
  rw [he, neg_mul, neg_mul, mul_sub, sub_mul, mul_assoc,
    Matrix.mul_nonsing_inv _ (A.isUnit_iff_isUnit_det.mp ha),
    Matrix.nonsing_inv_mul _ (S.isUnit_iff_isUnit_det.mp hs), one_mul, mul_one, neg_sub]

/-- The Atkinson correction removes the linear term without commuting any factors. -/
theorem correction_identity {A S E : Mat n} (h : A = S + E) (ha : IsUnit A) (hs : IsUnit S) :
    A⁻¹ - oneStep S E = (S⁻¹ * E) * (S⁻¹ * E) * A⁻¹ := by
  have hd := drop_identity h ha hs
  calc
    _ = -(S⁻¹ * E) * (A⁻¹ - S⁻¹) := by
      rw [oneStep, sub_sub_eq_add_sub, add_sub_right_comm, mul_sub, hd]
      noncomm_ring
    _ = _ := by rw [hd]; noncomm_ring

/-- Maximum absolute row-sum error for dropping a matrix of tiles. -/
theorem drop_bound {A S E : Mat n} (h : A = S + E) (ha : IsUnit A) (hs : IsUnit S) :
    ‖A⁻¹ - S⁻¹‖ ≤ ‖S⁻¹‖ * ‖A⁻¹‖ * ‖E‖ := by
  rw [drop_identity h ha hs, neg_mul, neg_mul, norm_neg, mul_right_comm]
  exact (Matrix.linfty_opNorm_mul _ _).trans
    (mul_le_mul_of_nonneg_right (Matrix.linfty_opNorm_mul _ _) (norm_nonneg _))

/-- Submultiplicativity gives a quadratic bound for one residual correction. -/
theorem correction_bound {A S E : Mat n} (h : A = S + E) (ha : IsUnit A) (hs : IsUnit S) :
    ‖A⁻¹ - oneStep S E‖ ≤ (‖S⁻¹‖ * ‖E‖)^2 * ‖A⁻¹‖ := by
  rw [correction_identity h ha hs, sq]
  refine (Matrix.linfty_opNorm_mul _ _).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
  exact (Matrix.linfty_opNorm_mul _ _).trans
    (mul_self_le_mul_self (norm_nonneg _) (Matrix.linfty_opNorm_mul _ _))

/-! ## Sharpening the quadratic estimate for four block rows -/

private lemma left_cover {X E : Mat 64} {e : ℝ} (hx : X.IsLowerTriangular)
    (he : Covered E e) : Covered (X * E) (‖X‖ * e) := by
  have he0 := (abs_nonneg _).trans (he 0 0).1
  intro i j
  rw [Matrix.mul_apply]
  constructor
  · refine (abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ k, |X i k| * e := sum_le_sum fun k _ => by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (he k j).1 (abs_nonneg _)
      _ ≤ _ := by rw [← sum_mul]; exact mul_le_mul_of_nonneg_right (row_le X i) he0
  · intro hij
    apply sum_eq_zero
    intro k _
    by_cases h : i < k
    · rw [hx h, zero_mul]
    · rw [(he k j).2 (by simp only [Fin.le_def, Fin.lt_def, tile] at *; omega), mul_zero]

private lemma path_count :
    ∑ k : Fin 64, (if k.val < 48 then (first (tile k)).val else 0) = 768 := by
  simp only [first, tile]
  rw [Fin.sum_univ_eq_sum_range (fun k => if k < 48 then 16 * (k / 16) else 0)]
  decide

/-- Two strict block jumps allow at most 16² × (0 + 1 + 2) ordered pairs per row. -/
theorem two_jump_bound {P : Mat 64} {d : ℝ} (hp : Covered P d) :
    ‖P * P‖ ≤ 768 * d^2 := by
  apply of_rows _ (by positivity)
  intro i
  let count (k : Fin 64) := if k.val < 48 then (first (tile k)).val else 0
  calc
    _ ≤ ∑ j, ∑ k, |P i k * P k j| := sum_le_sum fun j _ => by
      rw [Matrix.mul_apply]
      exact abs_sum_le_sum_abs _ _
    _ = ∑ k, |P i k| * ∑ j, |P k j| := by simp_rw [abs_mul, mul_sum]; rw [sum_comm]
    _ ≤ ∑ k, (count k : ℝ) * d^2 := by
      apply sum_le_sum
      intro k _
      unfold count
      split
      · refine (mul_le_mul (hp i k).1 (tile_row hp k)
          (sum_nonneg fun _ _ => abs_nonneg _) ((abs_nonneg _).trans (hp i k).1)).trans_eq ?_
        ring
      · rw [(hp i k).2 (by simp only [Fin.le_def, tile] at *; omega)]
        simp
    _ = _ := by
      rw [← sum_mul, ← Nat.cast_sum, show ∑ k, count k = 768 from path_count]
      norm_num

/-- Track 68 calibration. The v = 4 expression is a budget bound, not an attained error. -/
theorem threshold_constants :
    Real.exp (-16) < 0.000000113 ∧ 70 < 82 * 48 * Real.exp (-4) := by
  have h16 := Real.exp_nat_mul 1 16
  have h4 := Real.exp_nat_mul 1 4
  norm_num only [Nat.cast_ofNat, mul_one] at h16 h4
  rw [Real.exp_neg, Real.exp_neg, h16, h4, inv_lt_comm₀ (by positivity) (by norm_num),
    ← div_eq_mul_inv, lt_div_iff₀ (by positivity)]
  constructor
  · exact lt_trans (by norm_num : (0.000000113 : ℝ)⁻¹ < 2.718^16)
      (pow_lt_pow_left₀ (by linarith [Real.exp_one_gt_d9]) (by norm_num) (by decide))
  · exact lt_trans (mul_lt_mul_of_pos_left
      (pow_lt_pow_left₀ (show Real.exp 1 < 2.719 by linarith [Real.exp_one_lt_d9])
        (by positivity) (by decide)) (by norm_num)) (by norm_num)

/-- A cap on the dense inverse alone implies both absolute error budgets at v = 16. -/
theorem signed_safety {L E : Mat 64} (hl : ∀ i j, i ≤ j → L i j = 0)
    (he : Covered E (Real.exp (-16))) (hn : ‖(1 + L)⁻¹‖ ≤ 9.06) :
    let S := 1 + (L - E)
    ‖S⁻¹‖ ≤ 9.07 ∧ ‖(1 + L)⁻¹ - S⁻¹‖ < 0.0005 ∧
      ‖(1 + L)⁻¹ - oneStep S E‖ < 0.00000001 := by
  let S := 1 + (L - E)
  have h : 1 + L = S + E := by unfold S; abel
  have ha := (unit_lower_inverse hl).1
  have hslow (i j : Fin 64) (hij : i ≤ j) : (L - E) i j = 0 := by
    rw [Matrix.sub_apply, hl i j hij, (he i j).2 (by
      simp only [tile, Fin.le_def] at *
      omega), sub_zero]
  obtain ⟨hs, hx, _, _⟩ := unit_lower_inverse hslow
  have hd := drop_bound h ha hs
  have small : ‖E‖ ≤ 48 * 0.000000113 :=
    (dropped_norm he).trans (by gcongr; exact threshold_constants.1.le)
  have linear : ‖(1 + L)⁻¹ - S⁻¹‖ ≤ ‖S⁻¹‖ * 9.06 * (48 * 0.000000113) :=
    hd.trans (by gcongr)
  have cap : ‖S⁻¹‖ ≤ 9.07 := by
    have hrev := norm_sub_norm_le S⁻¹ (1 + L)⁻¹
    rw [norm_sub_rev] at hrev
    linarith only [linear, hn, hrev]
  refine ⟨cap, by linarith only [linear, cap], ?_⟩
  rw [correction_identity h ha hs]
  calc
    _ ≤ 768 * (‖S⁻¹‖ * Real.exp (-16))^2 * ‖(1 + L)⁻¹‖ :=
      (Matrix.linfty_opNorm_mul _ _).trans
        (mul_le_mul_of_nonneg_right (two_jump_bound (left_cover hx he)) (norm_nonneg _))
    _ ≤ 768 * (9.07 * 0.000000113)^2 * 9.06 := by gcongr; exact threshold_constants.1.le
    _ < _ := by norm_num

/-- Compose the scalar test, entry envelope and signed inverse bound for the actual mask. -/
theorem tile_skip_safety {t β : Fin 64 → ℝ} {gram : Mat 64}
    (ht : Monotone t) (hk : ∀ i j, |β i * gram i j| ≤ 1)
    {mask : Finset (Fin 4 × Fin 4)}
    (hm : ∀ r c, (r, c) ∈ mask → c < r ∧ Passes t 16 r c)
    (hn : ‖(1 + coupling t β gram)⁻¹‖ ≤ 9.06) :
    let L := coupling t β gram
    let E := dropped L mask
    let S := 1 + (L - E)
    ‖E‖ ≤ 48 * Real.exp (-16) ∧ ‖(1 + L)⁻¹ - S⁻¹‖ < 0.0005 ∧
      ‖(1 + L)⁻¹ - oneStep S E‖ < 0.00000001 := by
  have he := mask_envelope ht hk hm
  exact ⟨dropped_norm he, (signed_safety
    (fun i j hij => by simp [coupling, not_lt.mpr hij]) he hn).2⟩

/-- An isolated negative boundary coefficient at v = 4 violates the pure-drop budget. -/
theorem four_failure :
    let t := fun i : Fin 64 => if i.val < 16 then (0 : ℝ) else 4
    let L : Mat 64 := Matrix.single 16 15 (-Real.exp (-4))
    Monotone t ∧ Passes t 4 1 0 ∧ dropped L {(1, 0)} = L ∧
      ‖(1 + L)⁻¹‖ ≤ 2 ∧ 0.0005 < ‖(1 + L)⁻¹ - 1‖ := by
  let L : Mat 64 := Matrix.single 16 15 (-Real.exp (-4))
  have hsq : L * L = 0 := Matrix.single_mul_single_of_ne _ _ _ _ (by decide) _
  have hinv : (1 + L)⁻¹ = 1 - L := Matrix.inv_eq_right_inv (by
    rw [mul_sub, mul_one, add_mul, one_mul, hsq]; abel)
  have hl : ‖L‖ = Real.exp (-4) := by
    apply le_antisymm
    · apply of_rows _ (Real.exp_pos _).le
      intro i
      by_cases h : 16 = i
      · simp [L, Matrix.single_apply, h, apply_ite abs, abs_of_pos (Real.exp_pos _)]
      · simpa [L, Matrix.single_apply, h] using (Real.exp_pos (-4)).le
    · simpa [L, Matrix.single_apply, apply_ite abs, abs_of_pos (Real.exp_pos _)] using row_le L 16
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro i j hij
    dsimp only
    split_ifs <;> norm_num
    omega
  · norm_num [Passes, first, last]
  · ext i j
    simp only [dropped, Matrix.single_apply]
    by_cases h : 16 = i ∧ 15 = j
    · obtain ⟨rfl, rfl⟩ := h
      simp [show tile 16 = 1 by decide, show tile 15 = 0 by decide]
    · simp [h]
  · rw [hinv]
    refine (norm_sub_le _ _).trans ?_
    rw [hl, norm_one]
    linarith [Real.exp_le_one_iff.mpr (show (-4 : ℝ) ≤ 0 by norm_num)]
  · rw [hinv, sub_right_comm, sub_self, zero_sub, norm_neg, hl]
    linarith [threshold_constants.2]

/-! ## Work for the 16 → 32 → 64 tree

Each leaf uses the inclusive lower-column recurrence of Track 68. Each join
forms −Y B and then (−Y B) X. Dense 16-square products are charged even
when an operand has triangular structure. Skip only absent inputs to the
first product and empty intermediate columns in the second.
-/

/-- Lower-left inputs to the two 32-row joins. -/
def siblings : Finset (Fin 4 × Fin 4) := {(1, 0), (3, 2)}

/-- Four input tiles to the final 64-row join. -/
def rootTiles : Finset (Fin 4 × Fin 4) := {(2, 0), (2, 1), (3, 0), (3, 1)}

/-- A live root column feeds both block rows and both output columns of the second GEMM. -/
def liveCols (mask : Finset (Fin 4 × Fin 4)) : ℕ :=
  ((rootTiles \ mask).image Prod.snd).card

/-- MACs in the leaf solves, sibling products, root left product and root right product. -/
def inverseMACs (mask : Finset (Fin 4 × Fin 4)) : ℕ :=
  4 * (∑ i ∈ range 16, ∑ j ∈ range i, (i - j)) +
    (2 * (siblings \ mask).card + 2 * (rootTiles \ mask).card + 4 * liveCols mask) * 16^3

/-- Exact count for any of the six-tile masks, including masks that produce fill-in. -/
theorem schedule_exact {mask : Finset (Fin 4 × Fin 4)} (hm : mask ⊆ siblings ∪ rootTiles) :
    inverseMACs mask = 2720 + (2 * (6 - mask.card) + 4 * liveCols mask) * 4096 := by
  have hd : Disjoint siblings rootTiles := by decide
  have hc := card_sdiff_of_subset hm
  rw [union_sdiff_distrib, card_union_of_disjoint (hd.mono sdiff_subset sdiff_subset),
    show (siblings ∪ rootTiles).card = 6 by decide] at hc
  unfold inverseMACs
  rw [show (∑ i ∈ range 16, ∑ j ∈ range i, (i - j)) = 680 by decide]
  omega

/-- Exact inverse work ratio for every skip count s and remaining column count h. -/
theorem speedup_ratio {mask : Finset (Fin 4 × Fin 4)} (hm : mask ⊆ siblings ∪ rootTiles) :
    (inverseMACs ∅ : ℚ) / inverseMACs mask =
      2645 / (85 + 256 * (↑(6 - mask.card : ℕ) : ℚ) + 512 * liveCols mask) := by
  rw [show inverseMACs ∅ = 84640 by decide, schedule_exact hm]
  push_cast
  rw [div_eq_div_iff (by positivity) (by positivity)]
  ring

/-- Dense and fully separated schedules, including the exact endpoint reduction. -/
theorem mac_endpoints :
    inverseMACs ∅ = 4 * 680 + 4 * 16^3 + 2 * 32^3 ∧
    inverseMACs (siblings ∪ rootTiles) = 2720 ∧
    (inverseMACs ∅ : ℚ) / inverseMACs (siblings ∪ rootTiles) = 529 / 17 ∧
    8 * inverseMACs (siblings ∪ rootTiles) < inverseMACs ∅ := by
  rw [show inverseMACs ∅ = 84640 by decide,
    show inverseMACs (siblings ∪ rootTiles) = 2720 by decide]
  norm_num

/-- Zero skips allow an unchanged dense dispatch with zero error and zero added solve FLOPs. -/
theorem slow_fallback (L : Mat 64) {mask : Finset (Fin 4 × Fin 4)} (h : mask.card = 0) :
    let S := 1 + (L - dropped L mask)
    ‖(1 + L)⁻¹ - S⁻¹‖ = 0 ∧ inverseMACs mask = 84640 ∧
      2 * inverseMACs mask - 2 * inverseMACs ∅ = 0 := by
  have hempty := card_eq_zero.mp h
  have he : dropped L mask = 0 := by ext i j; simp [dropped, hempty]
  simp only [he]
  simp [hempty, show inverseMACs ∅ = 84640 by decide]

open GDNTreeWYAndBlockInverse in
/-- A singleton WY solve is the identity. The key projection and outer update remain in decode. -/
theorem decode_unchanged {d : ℕ} (lam beta : ℝ) (k v : Fin d → ℝ) (state : State d)
    (L : Mat 1) (hl : ∀ i j, i ≤ j → L i j = 0) (mask : Finset (Fin 4 × Fin 4)) :
    (fun i j => lam * state i j + k i *
      ((1 + L)⁻¹ *ᵥ (fun _ => correction lam beta k v state j)) 0) =
      stepGDN lam beta k v state ∧
    (1 / 64) * inverseMACs mask + (∑ _ : Fin d, ∑ _ : Fin d, 2) = 2 * d^2 := by
  have hz : L = 0 := by ext i j; exact hl i j (by omega)
  constructor
  · simp [hz]
    rfl
  · simp [sq]
    ring

end
end MLResearch.QFNDecayPotentialChunkWYTileSkip
