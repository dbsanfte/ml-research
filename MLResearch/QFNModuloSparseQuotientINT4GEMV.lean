/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Algebra.Order.Round
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Matrix.Rank

/-! # Track 90 · Centered INT4 activations and sparse integer corrections

Round once on an unclipped grid. Split the resulting integer into a signed residue
and a radix multiple. Only rounding contributes error. The rate counts actual nonzero
quotients and the performance claims are conditional on explicit resource models.
-/

namespace MLResearch.QFNModuloSparseQuotientINT4GEMV

open Finset

variable {q d : ℕ}

/-- Integer radix of the dense code. -/
def radix (q : ℕ) : ℤ := 2 ^ q

/-- Magnitude of the negative endpoint of the signed range. -/
def half (q : ℕ) : ℤ := 2 ^ (q - 1)

/-- Euclidean division after translating the signed interval to start at zero. -/
def quotient (q : ℕ) (n : ℤ) : ℤ := (n + half q) / radix q

/-- Centered low digit. The half-radix tie goes to the negative endpoint. -/
def residue (q : ℕ) (n : ℤ) : ℤ := n - radix q * quotient q n

private lemma radix_pos (q : ℕ) : 0 < radix q := by unfold radix; positivity

private lemma twice_half (hq : 2 ≤ q) : radix q = 2 * half q := by
  unfold radix half
  rw [← pow_succ', Nat.sub_add_cancel (by omega : 1 ≤ q)]

/-- No information is lost in the two integer digits, even for negative inputs. -/
theorem reconstruct (q : ℕ) (n : ℤ) : residue q n + radix q * quotient q n = n :=
  sub_add_cancel ..

/-- The dense digit always lies in the half-open signed interval. -/
theorem signed_range (hq : 2 ≤ q) (n : ℤ) :
    -half q ≤ residue q n ∧ residue q n < half q := by
  have h := (Int.ediv_eq_iff_of_pos (radix_pos q)).mp
    (show (n + half q) / radix q = quotient q n from rfl)
  unfold residue
  constructor <;> linarith only [h.1, h.2, twice_half hq]

/-- A signed digit fixes the carry uniquely, even at a half-radix tie. -/
theorem centered_unique (hq : 2 ≤ q) {z g n : ℤ} (eqn : z + radix q * g = n)
    (hz : -half q ≤ z ∧ z < half q) : z = residue q n ∧ g = quotient q n := by
  have hg : quotient q n = g := by
    apply (Int.ediv_eq_iff_of_pos (radix_pos q)).mpr
    constructor <;> linarith only [eqn, hz.1, hz.2, twice_half hq]
  rw [residue, hg]
  exact ⟨by linarith only [eqn], rfl⟩

/-- The zero-quotient set is precisely the body, and the low digit there is unchanged. -/
theorem body_preserved (hq : 2 ≤ q) (n : ℤ) :
    (-half q ≤ n ∧ n < half q) ↔ quotient q n = 0 ∧ residue q n = n := by
  constructor
  · intro hn
    obtain ⟨hz, hg⟩ := centered_unique hq (g := 0) (n := n) (by simp) hn
    exact ⟨hg.symm, hz.symm⟩
  · rintro ⟨_, hz⟩
    simpa only [hz] using signed_range hq n

/-- The centered digit has minimum absolute value among all congruent integers. -/
theorem residue_minimal (hq : 2 ≤ q) (n : ℤ) :
    |residue q n| ≤ half q ∧ ∀ g : ℤ, |residue q n| ≤ |n - radix q * g| := by
  obtain ⟨hl, hu⟩ := signed_range hq n
  have cap := abs_le.mpr ⟨hl, hu.le⟩
  refine ⟨cap, fun g => ?_⟩
  by_contra! h
  obtain ⟨l, u⟩ := abs_lt.mp (h.trans_le cap)
  have hz := (centered_unique hq (sub_add_cancel n (radix q * g)) ⟨l.le, u⟩).1
  exact h.ne (congrArg abs hz)

/-- Integer floor bound on either sign of the carry, with no sign assumption on the input. -/
theorem quotient_bound (hq : 2 ≤ q) {n B : ℤ} (hn : |n| ≤ B) :
    |quotient q n| ≤ (B + half q) / radix q := by
  apply (Int.le_ediv_iff_mul_le (radix_pos q)).mpr
  calc
    _ = |n - residue q n| := by
      rw [residue, sub_sub_cancel, abs_mul, abs_of_pos (radix_pos q), mul_comm]
    _ ≤ |n| + |residue q n| := abs_sub ..
    _ ≤ _ := add_le_add hn (residue_minimal hq n).1

/-- The symmetric 119 cap fits two signed nibbles. At positive 120 the high digit needs 8. -/
theorem int4_pair {n : ℤ} (h : |n| ≤ 119) :
    (-8 ≤ residue 4 n ∧ residue 4 n ≤ 7) ∧ |quotient 4 n| ≤ 7 ∧ quotient 4 120 = 8 := by
  have hz := signed_range (q := 4) (by decide) n
  have hg := quotient_bound (q := 4) (by decide) h
  norm_num [half, radix] at hz hg
  exact ⟨by omega, hg, by decide⟩

/-- Exact integer case of the cut-rank obstruction in Arithmetic tensor geometry,
Theorem 2.1. If the target flattening contains an identity block of size r, removing
any radix multiple leaves a real minor of odd determinant and hence rank at least r. -/
theorem modular_rank_obstruction {m n r : ℕ} (hq : 1 ≤ q)
    (Z G : Matrix (Fin m) (Fin n) ℤ) (rows : Fin r → Fin m) (cols : Fin r → Fin n)
    (block : ∀ i j, Z (rows i) (cols j) + radix q * G (rows i) (cols j) =
      (1 : Matrix (Fin r) (Fin r) ℤ) i j) :
    r ≤ (Z.map fun z => (z : ℝ)).rank := by
  let A := Z.submatrix rows cols
  have even : (radix q : ZMod 2) = 0 := by
    rw [radix, Int.cast_pow, show ((2 : ℤ) : ZMod 2) = 0 by decide, zero_pow (by omega)]
  have odd : (A.det : ZMod 2) = 1 := by
    have reduced : (A.map fun z => (z : ZMod 2)) = 1 := by
      ext i j
      have h := congrArg (fun z : ℤ => (z : ZMod 2)) (block i j)
      simpa [A, even, Matrix.one_apply] using h
    rw [Int.cast_det, reduced, Matrix.det_one]
  have hn : A.det ≠ 0 := fun h => by simp [h] at odd
  have hreal : (A.map fun z => (z : ℝ)).det ≠ 0 := by
    rw [← Int.cast_det]
    exact_mod_cast hn
  have full := Matrix.rank_of_det_ne_zero hreal
  rw [Fintype.card_fin] at full
  exact full.ge.trans (Matrix.rank_submatrix_le (Z.map fun z => (z : ℝ)) rows cols)

/-! ## One integer row, reused on both paths -/

/-- Indices requiring a nonzero high digit. -/
def support (q : ℕ) (a : Fin d → ℤ) := univ.filter fun i => quotient q (a i) ≠ 0

/-- Rowwise GEMV with the very same integer coefficients on the dense and sparse paths. -/
theorem sparse_gemv (q : ℕ) (w a : Fin d → ℤ) :
    ∑ i, w i * a i = (∑ i, w i * residue q (a i)) +
      radix q * ∑ i ∈ support q a, w i * quotient q (a i) := by
  unfold support
  rw [sum_filter_of_ne (fun i _ h => right_ne_zero_of_mul h), mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rw [mul_left_comm (radix q), ← mul_add, reconstruct]

/-- Applying a single scale after integer accumulation gives exactly the decoded real dot.
Any deterministic final conversion of the equal integer accumulators also agrees. -/
theorem scaled_gemv (q : ℕ) (s : ℝ) (w a : Fin d → ℤ) :
    s * (((∑ i, w i * residue q (a i)) +
      radix q * ∑ i ∈ support q a, w i * quotient q (a i) : ℤ) : ℝ) =
      ∑ i, (w i : ℝ) * (s * a i) := by
  rw [← sparse_gemv, Int.cast_sum, mul_sum]
  exact sum_congr rfl fun i _ => by rw [Int.cast_mul, mul_left_comm]

private lemma dot_cap {w a : Fin d → ℤ} {A : ℤ} (hd : d ≤ 16384) (hw : ∀ i, |w i| ≤ 8)
    (ha : ∀ i, |a i| ≤ A) (hA : 0 ≤ A) (s : Finset (Fin d)) :
    |∑ i ∈ s, w i * a i| ≤ 16384 * (8 * A) := by
  have hs : (s.card : ℤ) ≤ 16384 := by
    exact_mod_cast (show s.card ≤ d by simpa using s.card_le_univ).trans hd
  calc
    _ ≤ ∑ i ∈ s, |w i * a i| := abs_sum_le_sum_abs ..
    _ ≤ ∑ _i ∈ s, 8 * A := sum_le_sum fun i _ => by
      rw [abs_mul]
      exact mul_le_mul (hw i) (ha i) (abs_nonneg _) (by decide)
    _ = (s.card : ℤ) * (8 * A) := by simp
    _ ≤ _ := mul_le_mul_of_nonneg_right hs (by positivity)

/-- All reduction prefixes, even with independent dense and correction index sets,
fit INT32. Recombining the complete row gives the tighter wide-input bound. -/
theorem int32_safety (w a : Fin d → ℤ) (hd : d ≤ 16384)
    (hw : ∀ i, |w i| ≤ 8) (ha : ∀ i, |a i| ≤ 127) (s t : Finset (Fin d)) :
    let body := ∑ i ∈ s, w i * residue 4 (a i)
    let correction := 16 * ∑ i ∈ t, w i * quotient 4 (a i)
    |body| ≤ 1048576 ∧ |correction| ≤ 16777216 ∧
    |body + correction| ≤ 17825792 ∧
    |(∑ i, w i * residue 4 (a i)) + 16 * ∑ i ∈ support 4 a, w i * quotient 4 (a i)| ≤
      16646144 ∧ (17825792 : ℤ) < 2 ^ 31 - 1 := by
  intro body correction
  have hz (i) : |residue 4 (a i)| ≤ 8 := (residue_minimal (by decide) (a i)).1
  have hg (i) : |quotient 4 (a i)| ≤ 8 := quotient_bound (by decide) (ha i)
  have hb : |body| ≤ 1048576 := dot_cap hd hw hz (by decide) s
  have hc : |correction| ≤ 16777216 := by
    rw [show correction = 16 * ∑ i ∈ t, w i * quotient 4 (a i) from rfl, abs_mul]
    exact mul_le_mul_of_nonneg_left (dot_cap hd hw hg (by decide) t) (abs_nonneg _)
  refine ⟨hb, hc, (abs_add_le ..).trans (add_le_add hb hc), ?_, by decide⟩
  rw [show (16 : ℤ) = radix 4 from rfl, ← sparse_gemv]
  exact dot_cap hd hw ha (by decide) univ

noncomputable section

/-! ## Fixed grids, actual nearest rounding, and worst-case budgets -/

/-- Grid step pinned at a positive cap, using the positive signed endpoint. -/
def step (q : ℕ) (cap : ℝ) : ℝ := cap / ((half q : ℝ) - 1)

/-- Wide, unclipped nearest integer. Half-integer ties round toward positive infinity. -/
def code (s x : ℝ) : ℤ := round (x / s)

/-- Reassemble in integers before applying the shared step. -/
def decode (q : ℕ) (s x : ℝ) : ℝ :=
  s * ((residue q (code s x) + radix q * quotient q (code s x) : ℤ) : ℝ)

private lemma endpoint_pos (hq : 2 ≤ q) : 0 < (half q : ℝ) - 1 := by
  have h : 1 < half q := one_lt_pow₀ (by decide : 1 < (2 : ℤ)) (by omega)
  exact sub_pos.mpr (by exact_mod_cast h)

/-- At any positive cap the grid has positive spacing and reaches the cap exactly. -/
theorem step_calibration (hq : 2 ≤ q) {m : ℝ} (hm : 0 < m) :
    0 < step q m ∧ ((half q : ℝ) - 1) * step q m = m :=
  ⟨div_pos hm (endpoint_pos hq), mul_div_cancel₀ _ (endpoint_pos hq).ne'⟩

/-- In grid units, Y = Z + M G + E with |E| at most one half. In input units
all coordinates, including the corrected ones, have error at most half a step. -/
theorem two_error (q : ℕ) {s : ℝ} (hs : 0 < s) (x : ℝ) :
    let a := code s x
    let E := x / s - a
    x / s = (residue q a : ℝ) + (radix q : ℝ) * quotient q a + E ∧
      |E| ≤ 1 / 2 ∧ |decode q s x - x| ≤ s / 2 := by
  intro a E
  have he : |E| ≤ 1 / 2 := abs_sub_round (x / s)
  have h := congrArg Int.cast (α := ℤ) (β := ℝ) (reconstruct q a)
  simp only [Int.cast_add, Int.cast_mul] at h
  refine ⟨by rw [h]; unfold E; ring, he, ?_⟩
  rw [abs_sub_comm, decode, reconstruct]
  change |x - s * (a : ℝ)| ≤ _
  rw [show x - s * (a : ℝ) = s * E by unfold E; field_simp, abs_mul, abs_of_pos hs]
  linarith only [mul_le_mul_of_nonneg_left he hs.le]

private lemma code_cap {s x : ℝ} {B : ℤ} (hs : 0 < s) (hx : |x| ≤ B * s) :
    |code s x| ≤ B := by
  have hy : |x / s| ≤ B := by rwa [abs_div, abs_of_pos hs, div_le_iff₀ hs]
  have h : |((code s x : ℤ) : ℝ)| < B + 1 := by
    have he : |x / s - (code s x : ℝ)| ≤ 1 / 2 := abs_sub_round _
    rw [abs_lt]
    obtain ⟨l, u⟩ := abs_le.mp hy
    obtain ⟨l', u'⟩ := abs_le.mp he
    constructor <;> linarith only [l, u, l', u']
  exact Int.lt_add_one_iff.mp (by exact_mod_cast h)

/-- Every in-cap coordinate fits the symmetric grid. Real outliers can round back
into the signed interval, so counting threshold crossings gives an upper bound. -/
theorem body_support (hq : 2 ≤ q) {m : ℝ} (hm : 0 < m) (x : Fin d → ℝ) :
    let a := fun i => code (step q m) (x i)
    (∀ i, |x i| ≤ m → |a i| ≤ half q - 1 ∧ quotient q (a i) = 0 ∧ residue q (a i) = a i) ∧
      support q a ⊆ univ.filter (fun i => m < |x i|) := by
  intro a
  obtain ⟨hs, hcal⟩ := step_calibration hq hm
  have body (i) (hi : |x i| ≤ m) :
      |a i| ≤ half q - 1 ∧ quotient q (a i) = 0 ∧ residue q (a i) = a i := by
    have h : |a i| ≤ half q - 1 := code_cap hs (by
      rw [Int.cast_sub, Int.cast_one, hcal]
      exact hi)
    exact ⟨h, (body_preserved hq _).mp (by have hh := abs_le.mp h; omega)⟩
  refine ⟨body, fun i hi => mem_filter.mpr ⟨mem_univ _, ?_⟩⟩
  exact lt_of_not_ge fun h => (mem_filter.mp hi).2 (body i h).2.1

/-- A peak at most seventeen times the real body cap suffices for two signed nibbles. -/
theorem int4_contrast {m x : ℝ} (hm : 0 < m) (hx : |x| ≤ 17 * m) :
    let a := code (step 4 m) x
    |a| ≤ 119 ∧ |quotient 4 a| ≤ 7 := by
  intro a
  obtain ⟨hs, h⟩ := step_calibration (q := 4) (by decide) hm
  norm_num [half] at h
  have ha : |a| ≤ 119 := code_cap hs (by norm_num; linarith only [hx, h])
  exact ⟨ha, (int4_pair ha).2.1⟩

/-- Coordinate, SSE, MSE and row error budgets at a prescribed half-step h. -/
def Within (w e : Fin d → ℝ) (h : ℝ) : Prop :=
  (∀ i, |e i| ≤ h) ∧ (∑ i, e i ^ 2) ≤ d * h ^ 2 ∧
  (∑ i, e i ^ 2) / d ≤ h ^ 2 ∧
  |∑ i, w i * e i| ≤ √(∑ i, w i ^ 2) * √(d : ℝ) * h

/-- Deterministic SSE and Cauchy–Schwarz row bounds without a distribution assumption. -/
theorem gemv_error (q : ℕ) {s : ℝ} (hs : 0 < s) (hd : 0 < d) (w x : Fin d → ℝ) :
    Within w (fun i => decode q s (x i) - x i) (s / 2) := by
  let e (i) := decode q s (x i) - x i
  have point (i) : |e i| ≤ s / 2 := (two_error q hs (x i)).2.2
  have power : ∑ i, e i ^ 2 ≤ d * (s / 2) ^ 2 := calc
    _ ≤ ∑ _i : Fin d, (s / 2) ^ 2 := sum_le_sum fun i _ =>
      sq_le_sq' (abs_le.mp (point i)).1 (abs_le.mp (point i)).2
    _ = _ := by simp
  refine ⟨point, power, (div_le_iff₀ (by positivity : 0 < (d : ℝ))).mpr ?_, ?_⟩
  · rwa [mul_comm]
  calc
    |∑ i, w i * e i| ≤ ∑ i, |w i * e i| := abs_sum_le_sum_abs ..
    _ ≤ √(∑ i, w i ^ 2) * √(∑ i, e i ^ 2) := by
      simpa only [abs_mul, sq_abs] using
        Real.sum_mul_le_sqrt_mul_sqrt univ (fun i => |w i|) (fun i => |e i|)
    _ ≤ √(∑ i, w i ^ 2) * √((d : ℝ) * (s / 2) ^ 2) :=
      mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt power) (Real.sqrt_nonneg _)
    _ = _ := by rw [Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity), mul_assoc]

/-- Half-step inputs attain the SSE budget for every fixed positive grid. Requiring
a maximum coordinate to calibrate the same grid can constrain this extremizer. -/
theorem sharp_fixed_grid (q : ℕ) {s : ℝ} (hs : 0 < s) (hd : 0 < d) :
    IsGreatest {p : ℝ | ∃ x : Fin d → ℝ, p = ∑ i, (decode q s (x i) - x i) ^ 2}
      (d * (s / 2) ^ 2 : ℝ) := by
  refine ⟨⟨fun _ => s / 2, ?_⟩, ?_⟩
  · have hc : code s (s / 2) = 1 := by
      rw [code, show s / 2 / s = 2⁻¹ by field_simp, round_two_inv]
    simp [decode, reconstruct, hc, show s - s / 2 = s / 2 by ring]
  · rintro _ ⟨x, rfl⟩
    exact (gemv_error q hs hd 0 x).2.1

/-- The uniform grid needs no high digits. At the body grid the same half-step
bounds hold with an exact peak/body factor on the uniform side, squared for power. -/
theorem compare_grids (hq : 2 ≤ q) (hd : 0 < d) (w x : Fin d → ℝ)
    {m peak : ℝ} (hm : 0 < m) (hp : m ≤ peak) (hx : ∀ i, |x i| ≤ peak) :
    let h := step q m / 2
    let r := peak / m
    Within w (fun i => decode q (step q m) (x i) - x i) h ∧
    Within w (fun i => step q peak * code (step q peak) (x i) - x i) (r * h) ∧
    support q (fun i => code (step q peak) (x i)) = ∅ ∧
    (step q peak / 2) ^ 2 = r ^ 2 * h ^ 2 ∧
    (d : ℝ) * (step q peak / 2) ^ 2 = r ^ 2 * (d * h ^ 2) := by
  intro h r
  have pos := hm.trans_le hp
  have scale : step q peak / 2 = r * h := by unfold r h step; field_simp
  have u := gemv_error q (step_calibration hq pos).1 hd w x
  simp only [decode, reconstruct, scale] at u
  refine ⟨gemv_error q (step_calibration hq hm).1 hd w x, u, ?_, by rw [scale, mul_pow], ?_⟩
  · apply eq_empty_of_forall_notMem
    intro i hi
    exact (mem_filter.mp hi).2 ((body_support hq pos x).1 i (hx i)).2.1
  · rw [scale]; ring

/-- Root mean square amplitude of one token. -/
def rms (x : Fin d → ℝ) : ℝ := √((∑ i, x i ^ 2) / d)

/-- Absolute maximum used by the token-wide uniform quantizer. -/
def peak (x : Fin d → ℝ) (hd : 0 < d) : ℝ :=
  univ.sup' ⟨⟨0, hd⟩, mem_univ _⟩ (fun i => |x i|)

/-- For a cap of β RMS, peak/body is crest divided by β. The quotient density
is strictly below 1/β² by charging every nonzero carry to above-cap energy. -/
theorem crest_density (hq : 2 ≤ q) (hd : 0 < d) (x : Fin d → ℝ) (hr : 0 < rms x)
    {β : ℝ} (hb : 0 < β) :
    let m := β * rms x
    let S := support q (fun i => code (step q m) (x i))
    (∀ i, |x i| ≤ peak x hd) ∧
      peak x hd / m = (peak x hd / rms x) / β ∧ (S.card : ℝ) * β ^ 2 < d := by
  intro m S
  refine ⟨fun i => le_sup' (fun j => |x j|) (mem_univ i), by unfold m; field_simp, ?_⟩
  have hd' : 0 < (d : ℝ) := by exact_mod_cast hd
  have full : (d : ℝ) * rms x ^ 2 = ∑ i, x i ^ 2 := by
    rw [rms, Real.sq_sqrt (by positivity), mul_div_cancel₀ _ hd'.ne']
  by_cases hS : S.Nonempty
  · have sub := (body_support hq (mul_pos hb hr) x).2
    apply lt_of_mul_lt_mul_right _ (sq_nonneg (rms x))
    calc
      _ = ∑ _i ∈ S, m ^ 2 := by simp [m, mul_pow, mul_assoc]
      _ < ∑ i ∈ S, x i ^ 2 := sum_lt_sum_of_nonempty hS fun i hi => by
        have hi' : m < |x i| := (mem_filter.mp (sub hi)).2
        simpa only [sq_abs] using pow_lt_pow_left₀ hi' (mul_pos hb hr).le (by decide : 2 ≠ 0)
      _ ≤ ∑ i, x i ^ 2 := sum_le_sum_of_subset_of_nonneg (subset_univ S) fun _ _ _ => sq_nonneg _
      _ = _ := full.symm
  · simpa [not_nonempty_iff_eq_empty.mp hS] using hd'

/-! ## Indexed bit cost and batch dependence -/

/-- Ideal packed bits per activation. K counts stored entries, excluding shared scales. -/
def effectiveBits (q K d bIdx bG : ℕ) : ℝ :=
  q + (K : ℝ) / d * (bIdx + (bG : ℝ))

/-- Strict INT8 crossover, both as a density test and an integral payload comparison. -/
theorem rate_crossover (q K bIdx bG : ℕ) (hd : 0 < d) (hb : 0 < bIdx + bG) :
    (effectiveBits q K d bIdx bG < 8 ↔
      (K : ℝ) / d < (8 - (q : ℝ)) / (bIdx + (bG : ℝ))) ∧
    (effectiveBits q K d bIdx bG < 8 ↔ q * d + K * (bIdx + bG) < 8 * d) := by
  have h : 0 < (bIdx : ℝ) + bG := by exact_mod_cast hb
  unfold effectiveBits
  constructor
  · rw [lt_div_iff₀ h]
    constructor <;> intro he <;> linarith
  · rw [div_mul_eq_mul_div, add_div' _ _ _ (by positivity : (d : ℝ) ≠ 0),
      div_lt_iff₀ (by positivity : (0 : ℝ) < d)]
    norm_cast

/-- A 12-bit index and a 4-bit carry give the quarter-density crossover.
The two concrete rates use one and one-and-a-half percent occupancy. -/
theorem int4_rates (K : ℕ) (hd : 0 < d) :
    (effectiveBits 4 K d 12 4 < 8 ↔ 4 * K < d) ∧
    effectiveBits 4 10 1000 12 4 = 4.16 ∧ effectiveBits 4 15 1000 12 4 = 4.24 := by
  rw [(rate_crossover 4 K 12 4 hd (by decide)).2]
  refine ⟨by omega, ?_⟩
  norm_num [effectiveBits]

/-- At two RMS or higher, even the distribution-free energy test beats eight payload
bits whenever the chosen index and carry widths sum to sixteen bits. -/
theorem rms_rate (hd : 0 < d) (x : Fin d → ℝ) (hr : 0 < rms x)
    {β : ℝ} (hb : 2 ≤ β) {bIdx bG : ℕ} (bits : bIdx + bG = 16) :
    let S := support 4 (fun i => code (step 4 (β * rms x)) (x i))
    effectiveBits 4 S.card d bIdx bG < 8 := by
  intro S
  have h : (S.card : ℝ) * β ^ 2 < d :=
    (crest_density (q := 4) (by decide) hd x hr (by linarith : 0 < β)).2.2
  have h' : 4 * (S.card : ℝ) < d := by
    nlinarith only [h, mul_nonneg (Nat.cast_nonneg (α := ℝ) S.card)
      (show 0 ≤ β ^ 2 - 4 by nlinarith)]
  have hn : 4 * S.card < d := by exact_mod_cast h'
  rw [(rate_crossover 4 S.card bIdx bG hd (by omega)).2, bits]
  omega

/-- One shared memory link. W is time to stream the weights once, X is per-token
activation transfer time, B the batch size, and C the total compute time. -/
def roofline (W X B C : ℝ) : ℝ := max (W + B * X) C

/-- With extra compute, the compressed run is faster precisely when its compute
still fits below the old transfer time. X' includes any extra per-token traffic. -/
theorem roofline_faster_iff {W X X' B C C' : ℝ} (hb : 0 < B) (hx : X' < X) (hc : C ≤ C') :
    roofline W X' B C' < roofline W X B C ↔ C' < W + B * X := by
  have mem := add_lt_add_right (mul_lt_mul_of_pos_left hx hb) W
  unfold roofline
  rw [lt_max_iff, max_lt_iff, max_lt_iff]
  exact ⟨fun h => h.elim And.right (fun bad => (not_lt_of_ge hc bad.2).elim),
    fun h => Or.inl ⟨mem, h⟩⟩

/-- For a memory-bound baseline, exceeding a target speed factor requires both a
batch large enough to amortize weights and enough compute headroom after packing. -/
theorem batch_crossover {W X X' B C C' γ : ℝ} (hγ : 0 < γ) (hx : γ * X' < X)
    (hc : C ≤ W + B * X) :
    γ * roofline W X' B C' < roofline W X B C ↔
      (γ - 1) * W / (X - γ * X') < B ∧ γ * C' < W + B * X := by
  unfold roofline
  rw [max_eq_left hc, mul_max_of_nonneg _ _ hγ.le, max_lt_iff, div_lt_iff₀ (sub_pos.mpr hx)]
  constructor
  · rintro ⟨h, h'⟩
    exact ⟨by linarith only [h], h'⟩
  · rintro ⟨h, h'⟩
    exact ⟨by linarith only [h], h'⟩

/-- If weights cost at least R activation reads, batch-one speedup is at most
1 + 1/R even if the new activation transfer and compute both disappear. -/
theorem decode_speed_limit {W X X' C R : ℝ} (hw : 0 < W) (hr : 0 < R)
    (hx : 0 ≤ X') (dom : R * X ≤ W) (hc : C ≤ W + X) (C' : ℝ) :
    roofline W X 1 C / roofline W X' 1 C' ≤ 1 + 1 / R := by
  have h : W ≤ roofline W X' 1 C' :=
    le_trans (by simpa using hx : W ≤ W + 1 * X') (le_max_left _ _)
  rw [div_le_iff₀ (hw.trans_le h)]
  apply le_trans _ (mul_le_mul_of_nonneg_left h (by positivity : 0 ≤ 1 + 1 / R))
  rw [roofline, one_mul, max_eq_left hc]
  field_simp
  linarith only [dom]

/-- With independent, fully overlapping streams, a strictly dominant weight read
fixes batch-one time. Compression helps at larger batches once activations dominate
both weights and the new compute time, assuming compute has not decreased. -/
theorem independent_streams {W X X' B C C' : ℝ} (hx : X' < X) (hc : C ≤ C') (hb : 0 < B) :
    (X < W → C' < W → max W (max X C) = W ∧ max W (max X' C') = W) ∧
    (max W (max (B * X') C') < max W (max (B * X) C) ↔ max W C' < B * X) := by
  constructor
  · intro hX hC
    exact ⟨max_eq_left (max_le hX.le (hc.trans hC.le)),
      max_eq_left (max_le (hx.trans hX).le hC.le)⟩
  · have h := mul_lt_mul_of_pos_left hx hb
    simp [lt_max_iff, max_lt_iff, h, not_lt_of_ge hc]

end
end MLResearch.QFNModuloSparseQuotientINT4GEMV
