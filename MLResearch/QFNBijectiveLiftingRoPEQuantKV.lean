/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

/-!
# Reversible integer RoPE for relocatable keys

Paeth's real factorization and Hao–Shi integer lifting have different contracts.
Cancellation uses only deterministic updates. The Smith register bounds also
need a nearest quarter-turn and a bound on each local rounding error.
-/

namespace MLResearch.QFNBijectiveLiftingRoPEQuantKV

noncomputable section

open scoped Real Matrix

/-- Horizontal coefficient of both outer shears. -/
def α (θ : ℝ) := -Real.tan (θ / 2)

/-- Vertical coefficient of the middle shear. -/
def β (θ : ℝ) := Real.sin θ

/-- Add a multiple of the second coordinate to the first. -/
def shearX (a : ℝ) (p : ℝ × ℝ) := (p.1 + a * p.2, p.2)

/-- Add a multiple of the first coordinate to the second. -/
def shearY (b : ℝ) (p : ℝ × ℝ) := (p.1, p.2 + b * p.1)

/-- Counterclockwise real rotation of a rotary pair. -/
def rotate (θ : ℝ) (p : ℝ × ℝ) :=
  (p.1 * Real.cos θ - p.2 * Real.sin θ, p.1 * Real.sin θ + p.2 * Real.cos θ)

/-- The first rounding error reaches the last register with coefficient exactly cos θ. -/
theorem one_sub_tan_mul_sin (θ : ℝ) (h : Real.cos (θ / 2) ≠ 0) :
    1 - Real.tan (θ / 2) * Real.sin θ = Real.cos θ := by
  have hs := Real.sin_two_mul (θ / 2)
  have hc := Real.cos_two_mul (θ / 2)
  rw [mul_div_cancel₀ _ two_ne_zero] at hs hc
  rw [Real.tan_eq_sin_div_cos, hs, hc]
  field_simp
  nlinarith [Real.sin_sq_add_cos_sq (θ / 2)]

private theorem coefficients (θ : ℝ) (h : Real.cos (θ / 2) ≠ 0) :
    1 + α θ * β θ = Real.cos θ ∧ α θ * (1 + Real.cos θ) = -Real.sin θ := by
  constructor
  · simpa [α, β, sub_eq_add_neg] using one_sub_tan_mul_sin θ h
  · have hs := Real.sin_two_mul (θ / 2)
    have hc := Real.cos_two_mul (θ / 2)
    rw [mul_div_cancel₀ _ two_ne_zero] at hs hc
    rw [α, Real.tan_eq_sin_div_cos, hc, hs]
    field_simp
    ring

/-- The three real updates implement the exact rotation, including at angle zero. -/
theorem three_shear_rotation (θ : ℝ) (h : Real.cos (θ / 2) ≠ 0) (p : ℝ × ℝ) :
    shearX (α θ) (shearY (β θ) (shearX (α θ) p)) = rotate θ p := by
  obtain ⟨hc, hs⟩ := coefficients θ h
  unfold β at hc
  simp only [shearX, shearY, rotate, β, Prod.mk.injEq]
  constructor
  · linear_combination (p.1 + α θ * p.2) * hc + p.2 * hs
  · linear_combination p.2 * hc

/-- Horizontal shear matrix in the column-vector convention. -/
def X (a : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := !![1, a; 0, 1]

/-- Vertical shear matrix in the column-vector convention. -/
def Y (b : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; b, 1]

/-- Paeth factorization as an equality of 2 × 2 matrices. -/
theorem three_shear_matrix (θ : ℝ) (h : Real.cos (θ / 2) ≠ 0) :
    X (α θ) * Y (β θ) * X (α θ) =
      !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ] := by
  obtain ⟨hc, hs⟩ := coefficients θ h
  rw [X, Y, Matrix.mul_fin_two, Matrix.mul_fin_two]
  simp only [one_mul, mul_one, mul_zero, zero_add, add_zero, hc]
  rw [show Real.cos θ * α θ + α θ = -Real.sin θ by linear_combination hs,
      mul_comm (β θ), add_comm _ (1 : ℝ), hc, β]

/-- Area preservation holds even for three unrelated real coefficients. -/
theorem shear_determinants (a b c : ℝ) :
    (X a).det = 1 ∧ (Y b).det = 1 ∧ (X c * Y b * X a).det = 1 := by
  rw [Matrix.det_mul, Matrix.det_mul]
  simp [Matrix.det_fin_two, X, Y]

private theorem tan_bound {θ u : ℝ} (ht : |θ| ≤ u) (hu : u < π) :
    |Real.tan (θ / 2)| ≤ Real.tan (u / 2) := by
  obtain ⟨hl, hr⟩ := abs_le.mp ht
  have hm : θ / 2 ∈ Set.Ioo (-(π / 2)) (π / 2) := by constructor <;> linarith
  apply abs_le.mpr
  constructor
  · rw [← Real.tan_neg]
    exact Real.strictMonoOn_tan.monotoneOn (by constructor <;> linarith) hm (by linarith)
  · exact Real.strictMonoOn_tan.monotoneOn hm (by constructor <;> linarith) (by linarith)

/-- The wide interval has sharp endpoint one at θ = π/2. -/
theorem wide_tan_bound {θ : ℝ} (h : |θ| ≤ π / 2) :
    |Real.tan (θ / 2)| ≤ 1 ∧ Real.tan (π / 2 / 2) = 1 := by
  have he : Real.tan (π / 2 / 2) = 1 := by
    rw [show π / 2 / 2 = π / 4 by ring, Real.tan_pi_div_four]
  exact ⟨(tan_bound h (by linarith [Real.pi_pos])).trans_eq he, he⟩

private theorem half_cos_ne {θ : ℝ} (h : |θ| ≤ π / 4) : Real.cos (θ / 2) ≠ 0 := by
  obtain ⟨hl, hr⟩ := abs_le.mp h
  exact (Real.cos_pos_of_mem_Ioo (by constructor <;> linarith [Real.pi_pos])).ne'

/-- Nearest-quarter reduction gives the sharp smaller coefficient at π/8. -/
theorem reduced_tan_bound {θ : ℝ} (h : |θ| ≤ π / 4) :
    |Real.tan (θ / 2)| ≤ √2 - 1 := by
  have hp : |π / 4| ≤ π / 4 := le_of_eq (abs_of_pos (by positivity))
  have he := one_sub_tan_mul_sin _ (half_cos_ne hp)
  rw [Real.sin_pi_div_four, Real.cos_pi_div_four] at he
  refine (tan_bound h (by linarith [Real.pi_pos])).trans_eq ?_
  linear_combination -√2 * he - Real.tan (π / 4 / 2) / 2 * Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
    - 1 / 2 * Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)

/-- Exact quarter-turns, shared by integer registers and the real reference. -/
def quadrant {R : Type*} [Neg R] (k : Fin 4) (p : R × R) : R × R :=
  match k with
  | 0 => p
  | 1 => (-p.2, p.1)
  | 2 => (-p.1, -p.2)
  | 3 => (p.2, -p.1)

/-- Negating the turn index in Fin 4 gives both inverses. -/
theorem quadrant_inverse {R : Type*} [InvolutiveNeg R] (k : Fin 4) (p : R × R) :
    quadrant (-k) (quadrant k p) = p ∧ quadrant k (quadrant (-k) p) = p := by
  fin_cases k <;> simp [quadrant, Fin.neg_def]

/-- A signed permutation preserves the maximum magnitude and squared Euclidean norm
over both the integers and the reals. -/
theorem quadrant_norms {R : Type*} [CommRing R] [LinearOrder R]
    (k : Fin 4) (p : R × R) :
    max |(quadrant k p).1| |(quadrant k p).2| = max |p.1| |p.2| ∧
    (quadrant k p).1 ^ 2 + (quadrant k p).2 ^ 2 = p.1 ^ 2 + p.2 ^ 2 := by
  fin_cases k <;> simp [quadrant, max_comm, add_comm]

private theorem quarter_action (k : Fin 4) (θ : ℝ) (p : ℝ × ℝ) :
    rotate θ (quadrant k p) = rotate (θ + k.val * (π / 2)) p := by
  fin_cases k
  · simp [quadrant]
  · simp [quadrant, rotate, Real.cos_add_pi_div_two, Real.sin_add_pi_div_two]
    constructor <;> ring
  · norm_num [quadrant, rotate, show (2 : ℝ) * (π / 2) = π by ring,
      Real.cos_add_pi, Real.sin_add_pi]
  · norm_num [quadrant, rotate, show (3 : ℝ) * (π / 2) = π + π / 2 by ring,
      ← add_assoc, Real.cos_add_pi_div_two, Real.sin_add_pi_div_two,
      Real.cos_add_pi, Real.sin_add_pi]
    constructor <;> ring

/-- Every absolute phase has a common signed permutation and a short residual for all keys. -/
private theorem nearest_quadrant (φ : ℝ) :
    ∃ (k : Fin 4) (θ : ℝ), |θ| ≤ π / 4 ∧
      ∀ p, rotate θ (quadrant k p) = rotate φ p := by
  let n := round (φ / (π / 2))
  let k : Fin 4 := ⟨(n % 4).toNat, by omega⟩
  have hk : n = (k.val : ℤ) + n / 4 * 4 := by dsimp [k]; omega
  have hn : (n : ℝ) = k.val + ((n / 4 : ℤ) : ℝ) * 4 := by exact_mod_cast hk
  refine ⟨k, φ - n * (π / 2), ?_, fun p => ?_⟩
  · have hp : 0 < π / 2 := by positivity
    have ht := mul_le_mul_of_nonneg_right (abs_sub_round (φ / (π / 2))) hp.le
    rw [← abs_of_pos hp, ← abs_mul, abs_of_pos hp, sub_mul, div_mul_cancel₀ _ hp.ne'] at ht
    exact ht.trans_eq (by ring)
  · rw [quarter_action, show φ - n * (π / 2) + k.val * (π / 2) =
        φ + (-(n / 4 : ℤ) : ℤ) * (2 * π) by push_cast; rw [hn]; ring]
    simp only [rotate, Real.cos_add_int_mul_two_pi, Real.sin_add_int_mul_two_pi]

/-- Horizontal integer lifting with an arbitrary deterministic update. -/
def intShearX (f : ℤ → ℤ) (p : ℤ × ℤ) := (p.1 + f p.2, p.2)

/-- Vertical integer lifting with an arbitrary deterministic update. -/
def intShearY (g : ℤ → ℤ) (p : ℤ × ℤ) := (p.1, p.2 + g p.1)

/-- Subtract the same horizontal update, including its original tie rule. -/
def intShearXInv (f : ℤ → ℤ) (p : ℤ × ℤ) := (p.1 - f p.2, p.2)

/-- Subtract the same vertical update. -/
def intShearYInv (g : ℤ → ℤ) (p : ℤ × ℤ) := (p.1, p.2 - g p.1)

/-- The three updates can use different tables or different rounding conventions. -/
def liftFwd (f₁ f₂ f₃ : ℤ → ℤ) (p : ℤ × ℤ) :=
  intShearX f₃ (intShearY f₂ (intShearX f₁ p))

/-- Unwind the three updates in reverse dependency order. -/
def liftInv (f₁ f₂ f₃ : ℤ → ℤ) (p : ℤ × ℤ) :=
  intShearXInv f₁ (intShearYInv f₂ (intShearXInv f₃ p))

/-- Every integer triple gives a two-sided inverse on the entire lattice. -/
theorem lift_inverse (f₁ f₂ f₃ : ℤ → ℤ) (p : ℤ × ℤ) :
    liftInv f₁ f₂ f₃ (liftFwd f₁ f₂ f₃ p) = p ∧
    liftFwd f₁ f₂ f₃ (liftInv f₁ f₂ f₃ p) = p := by
  simp [liftInv, liftFwd, intShearXInv, intShearYInv, intShearX, intShearY]

/-- Per-position metadata. The containing block must also retain its scale. -/
structure Program where
  /-- Nearest signed quarter-turn, stored modulo four. -/
  k : Fin 4
  /-- First horizontal update. -/
  f₁ : ℤ → ℤ
  /-- Vertical update. -/
  f₂ : ℤ → ℤ
  /-- Last horizontal update. -/
  f₃ : ℤ → ℤ

/-- Apply the signed permutation first so the error bounds use the stored axes. -/
def ropeLiftFwd (t : Program) (p : ℤ × ℤ) :=
  liftFwd t.f₁ t.f₂ t.f₃ (quadrant t.k p)

/-- Recover the original quantized key from a post-RoPE cache entry. -/
def ropeLiftInv (t : Program) (p : ℤ × ℤ) :=
  quadrant (-t.k) (liftInv t.f₁ t.f₂ t.f₃ p)

/-- Even with quadrant selection, either round trip returns the original bits. -/
theorem rope_inverse (t : Program) (p : ℤ × ℤ) :
    ropeLiftInv t (ropeLiftFwd t p) = p ∧ ropeLiftFwd t (ropeLiftInv t p) = p := by
  unfold ropeLiftInv ropeLiftFwd
  rw [(lift_inverse ..).1, (quadrant_inverse ..).1, (quadrant_inverse ..).2, (lift_inverse ..).2]
  exact ⟨rfl, rfl⟩

/-- The post-RoPE cache encoding is a permutation of integer pairs. -/
def ropeEquiv (t : Program) : Equiv.Perm (ℤ × ℤ) where
  toFun := ropeLiftFwd t
  invFun := ropeLiftInv t
  left_inv p := (rope_inverse t p).1
  right_inv p := (rope_inverse t p).2

/-- Exact embedding of a register pair in real LSB units. -/
def realPair (p : ℤ × ℤ) : ℝ × ℝ := (p.1, p.2)

/-- Exact reference after applying the same quarter-turn and residual phase. -/
def target (t : Program) (θ : ℝ) (p : ℤ × ℤ) := rotate θ (realPair (quadrant t.k p))

/-- Each absolute phase can be represented without introducing a quadrant error. -/
theorem target_reduction (φ : ℝ) :
    ∃ (k : Fin 4) (θ : ℝ), |θ| ≤ π / 4 ∧ ∀ t : Program, t.k = k →
      ∀ p, target t θ p = rotate φ (realPair p) := by
  obtain ⟨k, θ, h, e⟩ := nearest_quadrant φ
  refine ⟨k, θ, h, fun t ht p => ?_⟩
  rw [target, ht, ← e]
  congr 1
  fin_cases k <;> simp [quadrant, realPair]

/-- The first horizontal register, also the input to the second update. -/
def x₁ (t : Program) (p : ℤ × ℤ) := (intShearX t.f₁ (quadrant t.k p)).1

/-- Local error in one integer update, relative to the ideal real coefficient. -/
def residual (f : ℤ → ℤ) (c : ℝ) (u : ℤ) : ℝ := f u - c * u

/-- Separate accuracy condition for each update, independent of the inverse. -/
structure Accurate (t : Program) (θ ε : ℝ) : Prop where
  /-- Error of the first horizontal update. -/
  first : ∀ u, |residual t.f₁ (α θ) u| ≤ ε
  /-- Error of the vertical update. -/
  middle : ∀ u, |residual t.f₂ (β θ) u| ≤ ε
  /-- Error of the last horizontal update. -/
  last : ∀ u, |residual t.f₃ (α θ) u| ≤ ε

/-- A concrete nearest-integer program for real coefficients. -/
def nearest (k : Fin 4) (θ : ℝ) : Program :=
  ⟨k, fun u => round (α θ * u), fun u => round (β θ * u), fun u => round (α θ * u)⟩

/-- Nearest-integer updates meet the half-LSB contract on all inputs. -/
theorem nearest_accurate (k : Fin 4) (θ : ℝ) : Accurate (nearest k θ) θ (1 / 2) := by
  constructor <;> intro u <;> rw [residual, abs_sub_comm] <;> exact abs_sub_round _

/-- Arithmetic right shift by 15 after a half-unit bias, also for negative products. -/
def q15Shift (z u : ℤ) := (z * u + 16384) / 32768

/-- Two Q15 table entries suffice for all three integer updates. -/
def fixed (k : Fin 4) (a b : ℤ) : Program := ⟨k, q15Shift a, q15Shift b, q15Shift a⟩

/-- Rounding a coefficient to Q15 adds a term proportional to the source register. -/
theorem q15_residual {c : ℝ} {z : ℤ} (hz : |(z : ℝ) - 32768 * c| ≤ 1 / 2) (u : ℤ) :
    |residual (q15Shift z) c u| ≤ 1 / 2 + |(u : ℝ)| / 65536 := by
  let d : ℝ := z / 32768
  have h : |residual (q15Shift z) d u| ≤ 1 / 2 := by
    have hr : |32768 * q15Shift z u - z * u| ≤ 16384 := by
      unfold q15Shift
      rw [abs_le]
      omega
    have hr' : |32768 * (q15Shift z u : ℝ) - (z : ℝ) * u| ≤ 16384 := by exact_mod_cast hr
    rw [show residual (q15Shift z) d u = (32768 * (q15Shift z u : ℝ) - (z : ℝ) * u) / 32768
          by unfold residual d; ring, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 32768)]
    linarith
  have hd : |d - c| ≤ 1 / 65536 := by
    rw [show d - c = ((z : ℝ) - 32768 * c) / 32768 by dsimp [d]; ring,
      abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 32768)]
    linarith
  rw [show residual (q15Shift z) c u = residual (q15Shift z) d u + (d - c) * u by
    unfold residual; ring]
  refine (abs_add_le ..).trans (add_le_add h ?_)
  rw [abs_mul]
  exact (mul_le_mul_of_nonneg_right hd (abs_nonneg _)).trans_eq (by ring)

/-- Exact signed propagation, with the first horizontal error attenuated by cos θ. -/
theorem error_identity (t : Program) (θ : ℝ) (h : Real.cos (θ / 2) ≠ 0) (p : ℤ × ℤ) :
    let out := ropeLiftFwd t p
    let e₁ := residual t.f₁ (α θ) (quadrant t.k p).2
    let e₂ := residual t.f₂ (β θ) (x₁ t p)
    let e₃ := residual t.f₃ (α θ) out.2
    (out.1 : ℝ) - (target t θ p).1 = Real.cos θ * e₁ + α θ * e₂ + e₃ ∧
    (out.2 : ℝ) - (target t θ p).2 = β θ * e₁ + e₂ := by
  dsimp only
  rw [target, ← three_shear_rotation θ h, ← (coefficients θ h).1]
  simp only [ropeLiftFwd, liftFwd, intShearY, intShearX, residual, x₁,
    shearX, shearY, realPair, Int.cast_add]
  constructor <;> ring

/-- Coordinatewise error before replacing the trigonometric factors by uniform bounds. -/
theorem rounding_error {t : Program} {θ ε : ℝ} (h : Real.cos (θ / 2) ≠ 0)
    (ha : Accurate t θ ε) (p : ℤ × ℤ) :
    |((ropeLiftFwd t p).1 : ℝ) - (target t θ p).1| ≤
      (|Real.cos θ| + |Real.tan (θ / 2)| + 1) * ε ∧
    |((ropeLiftFwd t p).2 : ℝ) - (target t θ p).2| ≤ (|Real.sin θ| + 1) * ε := by
  obtain ⟨hx, hy⟩ := error_identity t θ h p
  rw [hx, hy]
  constructor
  · refine (abs_add_le ..).trans ((add_le_add (abs_add_le ..) (ha.last _)).trans ?_)
    rw [abs_mul, abs_mul, show |α θ| = |Real.tan (θ / 2)| by rw [α, abs_neg]]
    exact (add_le_add (add_le_add
      (mul_le_mul_of_nonneg_left (ha.first _) (abs_nonneg _))
      (mul_le_mul_of_nonneg_left (ha.middle _) (abs_nonneg _))) le_rfl).trans_eq (by ring)
  · refine (abs_add_le ..).trans ?_
    rw [abs_mul, β]
    exact (add_le_add (mul_le_mul_of_nonneg_left (ha.first _) (abs_nonneg _))
      (ha.middle _)).trans_eq (by ring)

/-- Uniform one-pass error in stored coordinates, in LSBs of the quantized input. -/
theorem single_pass {t : Program} {θ : ℝ} (h : |θ| ≤ π / 4)
    (ha : Accurate t θ (1 / 2)) (p : ℤ × ℤ) :
    |((ropeLiftFwd t p).1 : ℝ) - (target t θ p).1| ≤ (1 + √2) / 2 ∧
    |((ropeLiftFwd t p).2 : ℝ) - (target t θ p).2| ≤ 1 := by
  obtain ⟨hx, hy⟩ := rounding_error (half_cos_ne h) ha p
  exact ⟨hx.trans (by linarith [reduced_tan_bound h, Real.abs_cos_le_one θ]),
    hy.trans (by linarith [Real.abs_sin_le_one θ])⟩

/-- Rotating the square of radius M stays in the square of radius √2 M. -/
private theorem rotation_box (θ : ℝ) (p : ℝ × ℝ) {M : ℝ} (h : max |p.1| |p.2| ≤ M) :
    max |(rotate θ p).1| |(rotate θ p).2| ≤ √2 * M := by
  obtain ⟨hx, hy⟩ := max_le_iff.mp h
  have hm := (abs_nonneg _).trans hx
  have he : (rotate θ p).1 ^ 2 + (rotate θ p).2 ^ 2 = p.1 ^ 2 + p.2 ^ 2 := by
    unfold rotate
    dsimp only
    linear_combination (p.1 ^ 2 + p.2 ^ 2) * Real.sin_sq_add_cos_sq θ
  have hs : (rotate θ p).1 ^ 2 + (rotate θ p).2 ^ 2 ≤ (√2 * M) ^ 2 := by
    rw [he, mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    nlinarith [pow_le_pow_left₀ (abs_nonneg _) hx 2, pow_le_pow_left₀ (abs_nonneg _) hy 2,
      sq_abs p.1, sq_abs p.2]
  have hp : 0 ≤ √2 * M := by positivity
  apply max_le <;> apply (sq_le_sq₀ (abs_nonneg _) hp).mp <;> rw [sq_abs]
  · exact (le_add_of_nonneg_right (sq_nonneg _)).trans hs
  · exact (le_add_of_nonneg_left (sq_nonneg _)).trans hs

private theorem combine {x y r s : ℝ} (hb : |y| ≤ r) (he : |x - y| ≤ s) : |x| ≤ r + s := by
  simpa only [add_sub_cancel] using (abs_add_le y (x - y)).trans (add_le_add hb he)

private theorem register_box (t : Program) {θ M : ℝ} (h : |θ| ≤ π / 4)
    (p : ℤ × ℤ) (hp : max |(p.1 : ℝ)| |(p.2 : ℝ)| ≤ M) :
    |((quadrant t.k p).2 : ℝ)| ≤ M ∧
    |(x₁ t p : ℝ)| ≤ √2 * M + |residual t.f₁ (α θ) (quadrant t.k p).2| ∧
    max |(target t θ p).1| |(target t θ p).2| ≤ √2 * M := by
  let q := quadrant t.k p
  have hq : max |(q.1 : ℝ)| |(q.2 : ℝ)| ≤ M := by
    have eq := (quadrant_norms t.k p).1
    have eq' : max |(q.1 : ℝ)| |(q.2 : ℝ)| = max |(p.1 : ℝ)| |(p.2 : ℝ)| := by
      exact_mod_cast eq
    exact eq'.trans_le hp
  obtain ⟨hx, hy⟩ := max_le_iff.mp hq
  refine ⟨hy, ?_, rotation_box θ (realPair q) hq⟩
  have ht : |α θ| ≤ √2 - 1 := by rw [α, abs_neg]; exact reduced_tan_bound h
  have hm := (abs_nonneg _).trans ht
  have hb : |(q.1 : ℝ) + α θ * q.2| ≤ √2 * M := by
    refine (abs_add_le ..).trans ?_
    rw [abs_mul]
    exact (add_le_add hx (mul_le_mul ht hy (abs_nonneg _) hm)).trans_eq (by ring)
  apply combine hb
  change |((q.1 + t.f₁ q.2 : ℤ) : ℝ) - _| ≤ _
  rw [Int.cast_add, add_sub_add_left_eq_sub]
  exact le_rfl

/-- Smith headroom for all three written registers, in evaluation order. -/
theorem smith_registers {t : Program} {θ M : ℝ} (h : |θ| ≤ π / 4)
    (ha : Accurate t θ (1 / 2)) (p : ℤ × ℤ) (hp : max |(p.1 : ℝ)| |(p.2 : ℝ)| ≤ M) :
    |(x₁ t p : ℝ)| ≤ √2 * M + 1 / 2 ∧
    |((ropeLiftFwd t p).2 : ℝ)| ≤ √2 * M + 1 ∧
    |((ropeLiftFwd t p).1 : ℝ)| ≤ √2 * M + (1 + √2) / 2 := by
  obtain ⟨_, hx, hr⟩ := register_box t h p hp
  obtain ⟨hrx, hry⟩ := max_le_iff.mp hr
  obtain ⟨hex, hey⟩ := single_pass h ha p
  exact ⟨hx.trans (add_le_add le_rfl (ha.first _)), combine hry hey, combine hrx hex⟩

/-- Scaling a nonzero block by its peak and rounding in either tie direction
meets the input hypothesis shared by both register guarantees. -/
theorem scaled_input {peak qmax : ℝ} (hm : 0 < peak) (hq : 2 < qmax)
    (r : ℝ × ℝ) (hr : max |r.1| |r.2| ≤ peak) (p : ℤ × ℤ)
    (hround : let scale := peak / ((qmax - 2) / √2)
              max |(p.1 : ℝ) - r.1 / scale| |(p.2 : ℝ) - r.2 / scale| ≤ 1 / 2) :
    max |(p.1 : ℝ)| |(p.2 : ℝ)| ≤ (qmax - 2) / √2 + 1 / 2 := by
  let cap := (qmax - 2) / √2
  have hc : 0 < cap := div_pos (sub_pos.mpr hq) (by positivity)
  have bound (x : ℝ) (hx : |x| ≤ peak) : |x / (peak / cap)| ≤ cap := by
    rw [abs_div, abs_of_pos (div_pos hm hc), div_le_iff₀ (div_pos hm hc),
      mul_div_cancel₀ _ hc.ne']
    exact hx
  obtain ⟨hx, hy⟩ := max_le_iff.mp hr
  obtain ⟨ex, ey⟩ := max_le_iff.mp hround
  exact max_le (combine (bound _ hx) ex) (combine (bound _ hy) ey)

/-- With scale peak / ((qmax - 2) / √2), the input may still round up by half
an LSB. All three writes fit the symmetric register range even with this allowance. -/
theorem guard_scale {t : Program} {θ qmax : ℝ} (h : |θ| ≤ π / 4)
    (ha : Accurate t θ (1 / 2)) (p : ℤ × ℤ)
    (hp : max |(p.1 : ℝ)| |(p.2 : ℝ)| ≤ (qmax - 2) / √2 + 1 / 2) :
    |(x₁ t p : ℝ)| ≤ qmax ∧ |((ropeLiftFwd t p).2 : ℝ)| ≤ qmax ∧
    |((ropeLiftFwd t p).1 : ℝ)| ≤ qmax := by
  obtain ⟨hx, hy, hz⟩ := smith_registers h ha p hp
  have hs : √2 ≤ 3 / 2 := by
    nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  have he : √2 * ((qmax - 2) / √2 + 1 / 2) = qmax - 2 + √2 / 2 := by
    rw [mul_add, mul_div_cancel₀ _ (by positivity : √2 ≠ 0)]
    ring
  rw [he] at hx hy hz
  exact ⟨by linarith, by linarith, by linarith⟩

/-- The same headroom works through INT16 with Q15 coefficients. The proof uses
the discrete output lattice since the last real envelope can exceed qmax. -/
theorem q15_guard {k : Fin 4} {θ : ℝ} {a b qmax : ℤ} (h : |θ| ≤ π / 4)
    (ha : |(a : ℝ) - 32768 * α θ| ≤ 1 / 2) (hb : |(b : ℝ) - 32768 * β θ| ≤ 1 / 2)
    (hq : qmax ≤ 32767) (p : ℤ × ℤ)
    (hp : max |(p.1 : ℝ)| |(p.2 : ℝ)| ≤ ((qmax : ℝ) - 2) / √2 + 1 / 2) :
    let t := fixed k a b
    |x₁ t p| ≤ qmax ∧ |(ropeLiftFwd t p).2| ≤ qmax ∧ |(ropeLiftFwd t p).1| ≤ qmax := by
  let t := fixed k a b
  let M := ((qmax : ℝ) - 2) / √2 + 1 / 2
  have hm : 0 ≤ M := (abs_nonneg _).trans (max_le_iff.mp hp).1
  have hq' : (qmax : ℝ) ≤ 32767 := by exact_mod_cast hq
  have hs : 7 / 5 ≤ √2 ∧ √2 < 10 / 7 := by
    constructor <;> nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2),
      Real.sqrt_nonneg (2 : ℝ)]
  have he : √2 * M = qmax - 2 + √2 / 2 := by
    unfold M
    rw [mul_add, mul_div_cancel₀ _ (by positivity : √2 ≠ 0)]
    ring
  have fits (z : ℤ) (hz : |(z : ℝ)| < qmax + 1) : |z| ≤ qmax := by
    have : |z| < qmax + 1 := by exact_mod_cast hz
    omega
  obtain ⟨hy, hx, hr⟩ := register_box t h p hp
  obtain ⟨hrx, hry⟩ := max_le_iff.mp hr
  obtain ⟨ex, ey⟩ := error_identity t θ (half_cos_ne h) p
  have h₁ : |residual t.f₁ (α θ) (quadrant t.k p).2| ≤ 6 / 7 := by
    apply (q15_residual ha _).trans
    change _ ≤ M at hy
    linarith [mul_le_mul_of_nonneg_right hs.1 hm, hs.2]
  have hX : |(x₁ t p : ℝ)| ≤ qmax := by
    change _ ≤ √2 * M + _ at hx
    linarith [hs.2]
  have h₂ : |residual t.f₂ (β θ) (x₁ t p)| ≤ 1 :=
    (q15_residual hb _).trans (by linarith)
  have hY : |(ropeLiftFwd t p).2| ≤ qmax := by
    have hey : |((ropeLiftFwd t p).2 : ℝ) - (target t θ p).2| ≤ 1 * (6 / 7) + 1 := by
      rw [ey]
      refine (abs_add_le ..).trans (add_le_add ?_ h₂)
      rw [abs_mul]
      exact mul_le_mul (Real.abs_sin_le_one θ) h₁ (abs_nonneg _) zero_le_one
    apply fits
    exact (combine hry hey).trans_lt (by change √2 * M + _ < _; linarith [hs.2])
  have h₃ : |residual t.f₃ (α θ) (ropeLiftFwd t p).2| ≤ 1 := by
    have : |((ropeLiftFwd t p).2 : ℝ)| ≤ qmax := by exact_mod_cast hY
    exact (q15_residual ha _).trans (by linarith)
  have hex : |((ropeLiftFwd t p).1 : ℝ) - (target t θ p).1| ≤
      1 * (6 / 7) + (√2 - 1) * 1 + 1 := by
    rw [ex]
    refine (abs_add_le ..).trans (add_le_add ((abs_add_le ..).trans ?_) h₃)
    rw [abs_mul, abs_mul, show |α θ| = |Real.tan (θ / 2)| by rw [α, abs_neg]]
    have ht := reduced_tan_bound h
    exact add_le_add (mul_le_mul (Real.abs_cos_le_one θ) h₁ (abs_nonneg _) zero_le_one)
      (mul_le_mul ht h₂ (abs_nonneg _) ((abs_nonneg _).trans ht))
  refine ⟨by exact_mod_cast hX, hY, fits _ ?_⟩
  exact (combine hrx hex).trans_lt (by change √2 * M + _ < _; linarith [hs.2])

/-- Starting with a post-RoPE entry at position zero of a schedule, perform K moves. -/
def relocate (s : ℕ → Program) (initial : ℤ × ℤ) : ℕ → ℤ × ℤ
  | 0 => initial
  | n + 1 => ropeLiftFwd (s (n + 1)) (ropeLiftInv (s n) (relocate s initial n))

/-- All intermediate programs cancel, even if their rounding functions change. -/
theorem relocate_eq_fresh (s : ℕ → Program) (p : ℤ × ℤ) (K : ℕ) :
    relocate s (ropeLiftFwd (s 0) p) K = ropeLiftFwd (s K) p := by
  induction K with
  | zero => rfl
  | succ n ih => rw [relocate, ih, (rope_inverse ..).1]

/-- At any move count only the final program needs an accuracy hypothesis. -/
theorem zero_drift (s : ℕ → Program) (p : ℤ × ℤ) (K : ℕ) {θ : ℝ}
    (h : |θ| ≤ π / 4) (ha : Accurate (s K) θ (1 / 2)) :
    let out := relocate s (ropeLiftFwd (s 0) p) K
    |(out.1 : ℝ) - (target (s K) θ p).1| ≤ (1 + √2) / 2 ∧
    |(out.2 : ℝ) - (target (s K) θ p).2| ≤ 1 := by
  dsimp only
  rw [relocate_eq_fresh]
  exact single_pass h ha p

/-- Naive delta rotation, starting at zero error, with additive requantization noise. -/
def naiveError (φ : ℕ → ℝ) (e : ℕ → ℝ × ℝ) : ℕ → ℝ × ℝ
  | 0 => (0, 0)
  | n + 1 => rotate (φ (n + 1) - φ n) (naiveError φ e n) + e n

/-- Project a local error onto a fixed axis in the pre-RoPE frame. -/
def projected (φ : ℕ → ℝ) (e : ℕ → ℝ × ℝ) (i : ℕ) :=
  (rotate (-φ (i + 1)) (e i)).1

private theorem rotate_comp (a b : ℝ) (p : ℝ × ℝ) :
    rotate a (rotate b p) = rotate (a + b) p := by
  simp only [rotate, Real.sin_add, Real.cos_add, Prod.mk.injEq]
  constructor <;> ring

private theorem transported_sum (φ : ℕ → ℝ) (e : ℕ → ℝ × ℝ) (K : ℕ) :
    (rotate (-φ K) (naiveError φ e K)).1 = ∑ i ∈ Finset.range K, projected φ e i := by
  induction K with
  | zero => simp [naiveError, rotate]
  | succ n ih =>
    have hadd (a : ℝ) (p q : ℝ × ℝ) :
        (rotate a (p + q)).1 = (rotate a p).1 + (rotate a q).1 := by
      simp only [rotate, Prod.fst_add, Prod.snd_add]
      ring
    rw [naiveError, hadd, rotate_comp, show -φ (n + 1) + (φ (n + 1) - φ n) = -φ n by ring,
      ih, Finset.sum_range_succ]
    rfl

/-- A bounded additive noise model has a sharp linear worst case along a transported
axis. Attainment uses coherent errors, without assuming a particular quantizer. -/
theorem naive_worst_case (φ : ℕ → ℝ) (K : ℕ) {δ : ℝ} (hd : 0 ≤ δ) :
    (∀ e, (∀ i < K, |projected φ e i| ≤ δ) →
      |(rotate (-φ K) (naiveError φ e K)).1| ≤ K * δ) ∧
    ∃ e, (∀ i < K, |projected φ e i| ≤ δ) ∧
      |(rotate (-φ K) (naiveError φ e K)).1| = K * δ := by
  constructor
  · intro e h
    rw [transported_sum]
    calc
      _ ≤ ∑ i ∈ Finset.range K, |projected φ e i| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i ∈ Finset.range K, δ := Finset.sum_le_sum fun i hi => h i (Finset.mem_range.mp hi)
      _ = _ := by simp
  · let e := fun i => rotate (φ (i + 1)) (δ, 0)
    have he (i : ℕ) : projected φ e i = δ := by
      unfold projected e
      rw [rotate_comp, neg_add_cancel]
      simp [rotate]
    refine ⟨e, fun i _ => by rw [he, abs_of_nonneg hd], ?_⟩
    rw [transported_sum]
    simp [he, abs_of_nonneg hd]

/-- A diagonal second-moment matrix for the projected steps gives exactly √K RMS
growth over a finite probability ensemble. No independence law is inferred from rounding. -/
theorem naive_rms {Ω : Type*} [Fintype Ω] (φ : ℕ → ℝ) (K : ℕ)
    (e : Ω → ℕ → ℝ × ℝ) (ρ : Ω → ℝ) {σ : ℝ} (hs : 0 ≤ σ)
    (cov : ∀ i < K, ∀ j < K, ∑ s, ρ s * (projected φ (e s) i * projected φ (e s) j) =
      if i = j then σ ^ 2 else 0) :
    Real.sqrt (∑ s, ρ s * (rotate (-φ K) (naiveError φ (e s) K)).1 ^ 2) =
      Real.sqrt K * σ := by
  have diag (i : ℕ) (hi : i ∈ Finset.range K) :
      (∑ s, ∑ j ∈ Finset.range K, ρ s * (projected φ (e s) i * projected φ (e s) j)) =
        σ ^ 2 := by
    rw [Finset.sum_comm]
    refine (Finset.sum_congr rfl (fun j hj =>
      cov i (Finset.mem_range.mp hi) j (Finset.mem_range.mp hj))).trans ?_
    simp [hi]
  simp only [transported_sum, sq, Finset.sum_mul_sum]
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm, Finset.sum_congr rfl diag]
  simp [Real.sqrt_mul (Nat.cast_nonneg K), Real.sqrt_sq hs]

/-- Arithmetic schedule for one pair, with independent instructions in each layer.
The pair in each layer counts MUL and FMA instructions respectively. -/
def layers (lifting : Bool) : List (ℕ × ℕ) :=
  if lifting then [(0, 1), (0, 1), (0, 1)] else [(2, 0), (0, 2)]

/-- MULs, FMAs, arithmetic depth and additional quadrant selections per rotary pair. -/
def instructionCost (lifting : Bool) : ℕ × ℕ × ℕ × ℕ :=
  let code := layers lifting
  ((code.map Prod.fst).sum, (code.map Prod.snd).sum, code.length, if lifting then 1 else 0)

/-- Three dependent shear updates save one arithmetic instruction but add a layer,
even before charging the select or any integer rounding. -/
theorem arithmetic_tradeoff :
    instructionCost false = (2, 2, 2, 0) ∧ instructionCost true = (0, 3, 3, 1) ∧
    (layers false).length < (layers true).length ∧
    ∀ width : ℕ, 0 < width → 3 * width < 2 * width + 2 * width := by
  refine ⟨rfl, rfl, by decide, ?_⟩
  intro width hw
  omega

/-- Pair rotations of historical keys in a single decode scan. -/
def readRotations (post : Bool) (tokens pairs : ℕ) :=
  if post then 0 else tokens * pairs

/-- Re-encoding a post-RoPE pair costs two lift passes per move. The weighted
break-even against rotating before every scan cancels the nonzero pair count. -/
theorem decode_tradeoff (tokens pairs scans moves liftCost rotCost : ℕ) (hp : 0 < pairs) :
    readRotations true tokens pairs = 0 ∧ readRotations false tokens pairs = tokens * pairs ∧
    (scans * readRotations true tokens pairs * rotCost + moves * pairs * (2 * liftCost) <
      scans * readRotations false tokens pairs * rotCost ↔
      2 * moves * liftCost < scans * tokens * rotCost) := by
  refine ⟨rfl, rfl, ?_⟩
  simp only [readRotations, ite_true, Bool.false_eq_true, ite_false, mul_zero, zero_mul, zero_add]
  rw [show moves * pairs * (2 * liftCost) = 2 * moves * liftCost * pairs by ring,
    show scans * (tokens * pairs) * rotCost = scans * tokens * rotCost * pairs by ring]
  exact mul_lt_mul_iff_of_pos_right hp

end

end MLResearch.QFNBijectiveLiftingRoPEQuantKV
