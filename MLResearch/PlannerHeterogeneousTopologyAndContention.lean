/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Algebra.Order.Archimedean.Real.Basic

/-! # Heterogeneous pipelines, host staging and shared socket bandwidth -/

namespace MLResearch.PlannerHeterogeneousTopologyAndContention

open Finset

variable {K : ℕ}

/-- Caps are net of fixed weights. Every participating stage must fit a layer. -/
structure Pipeline (K : ℕ) where
  /-- Total number of transformer layers partitioned across stages. -/
  layers : ℕ
  /-- Per-layer execution time slope for each stage. -/
  a : Fin K → ℝ
  /-- Fixed per-stage execution overhead (e.g., embeddings, LMHead, or MTP tail). -/
  b : Fin K → ℝ
  /-- Maximum layer capacity admitted on each stage. -/
  cap : Fin K → ℕ
  stages : 2 ≤ K
  enough : K ≤ layers
  space : layers ≤ ∑ i, cap i
  active : ∀ i, 1 ≤ cap i
  slope : ∀ i, 0 < a i
  overhead : ∀ i, 0 ≤ b i

variable (P : Pipeline K)

/-- A positive integer layer allocation respecting each stage's capacity and total layers. -/
def Feasible (x : Fin K → ℕ) : Prop :=
  (∀ i, 1 ≤ x i ∧ x i ≤ P.cap i) ∧ ∑ i, x i = P.layers

/-- Execution time of stage `i` under real-valued layer allocation `x`. -/
def times (x : Fin K → ℝ) (i : Fin K) : ℝ := P.a i * x i + P.b i

/-- Total serial decode time summed across all pipeline stages. -/
def serial (x : Fin K → ℕ) : ℝ := ∑ i, times P (fun j => x j) i

/-- Fill the earliest unsaturated bin, starting at the lower bounds. -/
private theorem fill (lo hi : Fin K → ℕ) (bounds : ∀ i, lo i ≤ hi i)
    (L : ℕ) (hl : ∑ i, lo i ≤ L) (hu : L ≤ ∑ i, hi i) :
    ∃ x : Fin K → ℕ, (∀ i, lo i ≤ x i ∧ x i ≤ hi i) ∧ ∑ i, x i = L ∧
      ∀ i j, i < j → x i < hi i → x j = lo j := by
  induction L using Nat.strong_induction_on with
  | h L ih =>
    rcases hl.eq_or_lt with h | h
    · exact ⟨lo, fun i => ⟨le_rfl, bounds i⟩, h, fun _ _ _ _ => rfl⟩
    obtain ⟨x, hx, hs, hg⟩ := ih (L - 1) (by omega) (by omega) (by omega)
    have room : (univ.filter fun i => x i < hi i).Nonempty := by
      by_contra he
      have all : ∀ i, hi i ≤ x i := fun i => le_of_not_gt fun hi' =>
        he ⟨i, mem_filter.mpr ⟨mem_univ i, hi'⟩⟩
      have := sum_le_sum (s := univ) (fun i _ => all i)
      omega
    obtain ⟨p, hp, first⟩ := exists_min_image _ id room
    have hroom := (mem_filter.mp hp).2
    refine ⟨fun i => x i + if i = p then 1 else 0, ?_, ?_, ?_⟩
    · intro i
      have := hx i
      by_cases e : i = p
      · subst i
        simp only [ite_true]
        omega
      · simpa [e] using hx i
    · rw [sum_add_distrib, hs]
      simp
      omega
    · intro i j hij hfree
      have hxi : x i < hi i := lt_of_le_of_lt (Nat.le_add_right _ _) hfree
      have hpj : p < j := lt_of_le_of_lt
        (first i (mem_filter.mpr ⟨mem_univ _, hxi⟩)) hij
      simp [hpj.ne', hg i j hij hxi]

/-- One layer per stage followed by saturation in index order. -/
def Greedy (x : Fin K → ℕ) : Prop :=
  Feasible P x ∧ ∀ i j, i < j → x i < P.cap i → x j = 1

theorem greedy_exists : ∃ g, Greedy P g := by
  obtain ⟨x, hx, hs, hg⟩ := fill (fun _ => 1) P.cap P.active P.layers
    (by simpa using P.enough) P.space
  exact ⟨x, ⟨hx, hs⟩, hg⟩

/-- A dual price at the first deficit proves global optimality, including speed ties. -/
theorem greedy_optimal (sorted : Monotone P.a) {g x : Fin K → ℕ}
    (hg : Greedy P g) (hx : Feasible P x) : serial P g ≤ serial P x := by
  by_cases h : ∃ i, g i < x i
  · obtain ⟨k, hk⟩ := h
    obtain ⟨p, hp, first⟩ := exists_min_image (univ.filter fun i => g i < x i) id
      ⟨k, mem_filter.mpr ⟨mem_univ _, hk⟩⟩
    have gap := (mem_filter.mp hp).2
    have adj : ∀ i, times P (fun j => g j) i - P.a p * g i ≤
        times P (fun j => x j) i - P.a p * x i := by
      intro i
      have hprod : 0 ≤ (P.a i - P.a p) * ((x i : ℝ) - g i) := by
        rcases lt_trichotomy i p with hi | rfl | hi
        · have ge : x i ≤ g i := le_of_not_gt fun hlt =>
            hi.not_ge (first i (mem_filter.mpr ⟨mem_univ _, hlt⟩))
          exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr (sorted hi.le))
            (sub_nonpos.mpr (by exact_mod_cast ge))
        · simp
        · have hgi := hg.2 p i hi (gap.trans_le (hx.1 p).2)
          exact mul_nonneg (sub_nonneg.mpr (sorted hi.le))
            (sub_nonneg.mpr (by rw [hgi]; exact_mod_cast (hx.1 i).1))
      unfold times
      linarith
    have hs := sum_le_sum (s := univ) fun i _ => adj i
    rw [sum_sub_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, ← Nat.cast_sum,
      ← Nat.cast_sum, hg.1.2, hx.2] at hs
    exact (sub_le_sub_iff_right _).mp hs
  · push Not at h
    have eq : x = g := by
      funext i
      by_contra hn
      have lt := sum_lt_sum (s := univ) (fun j _ => h j)
        ⟨i, mem_univ _, lt_of_le_of_ne (h i) hn⟩
      rw [hx.2, hg.1.2] at lt
      exact lt_irrefl _ lt
    rw [eq]

/-- The two-stage optimum puts as much as possible on the faster device. -/
theorem two_stage_optimal {L u v : ℕ} (hL : 2 ≤ L) (hu : 1 ≤ u) (hv : 1 ≤ v)
    (space : L ≤ u + v) {a d : ℝ} (sorted : a ≤ d) (b e : ℝ) :
    let f := min u (L - 1)
    (1 ≤ f ∧ f ≤ u ∧ 1 ≤ L - f ∧ L - f ≤ v) ∧
    ∀ x y : ℕ, x ≤ u → 1 ≤ y → x + y = L →
      a * f + b + (d * (L - f : ℕ) + e) ≤ a * x + b + (d * y + e) := by
  dsimp only
  refine ⟨by omega, ?_⟩
  intro x y hxu hy hsum
  have heq : ((L - min u (L - 1) : ℕ) : ℝ) + min u (L - 1) = x + (y : ℝ) := by
    exact_mod_cast (show L - min u (L - 1) + min u (L - 1) = x + y by omega)
  have ge : (x : ℝ) ≤ min u (L - 1) := by
    exact_mod_cast (show x ≤ min u (L - 1) by omega)
  linarith [congrArg (d * ·) heq, mul_nonneg (sub_nonneg.mpr sorted) (sub_nonneg.mpr ge)]

/-- Move one layer from stage `j` to stage `i`. -/
def shift (x : Fin K → ℕ) (i j k : Fin K) : ℕ :=
  (x k - if k = j then 1 else 0) + if k = i then 1 else 0

/-- Move one layer from j to i, preserving admission and saving exactly aⱼ − aᵢ. -/
theorem exchange {x : Fin K → ℕ} (hx : Feasible P x) {i j : Fin K}
    (fast : P.a i < P.a j) (room : x i < P.cap i) (spare : 1 < x j) :
    Feasible P (shift x i j) ∧
    serial P (shift x i j) = serial P x + P.a i - P.a j ∧
    serial P (shift x i j) < serial P x := by
  have ne : i ≠ j := fun h => fast.ne (congrArg P.a h)
  have balance (k : Fin K) : shift x i j k + (if k = j then 1 else 0) =
      x k + (if k = i then 1 else 0) := by
    unfold shift
    have := hx.1 k
    split_ifs <;> omega
  have cost (k : Fin K) : times P (fun l => shift x i j l) k + (if k = j then P.a j else 0) =
      times P (fun l => x l) k + (if k = i then P.a i else 0) := by
    have h := congrArg (fun n : ℕ => P.a k * n) (balance k)
    unfold times
    split_ifs at * <;> subst_vars <;> push_cast at h <;> linarith
  have hc := sum_congr (s₁ := univ) rfl (fun k _ => cost k)
  simp only [sum_add_distrib, sum_ite_eq', mem_univ, ite_true] at hc
  unfold serial
  refine ⟨⟨?_, ?_⟩, by linarith, by linarith⟩
  · intro k
    have := hx.1 k
    unfold shift
    split_ifs <;> subst_vars <;> omega
  · have hs := sum_congr (s₁ := univ) rfl (fun k _ => balance k)
    simpa [sum_add_distrib, hx.2] using hs

/-! ## Synchronous prefill. The list is in reverse execution order. -/

/-- Completion of chunk n+1 on the last stage. It waits for both input and server. -/
def finish : List ℝ → ℕ → ℝ
  | [], _ => 0
  | t :: ts, 0 => t + ts.sum
  | t :: ts, n + 1 => max (finish ts (n + 1)) (finish (t :: ts) n) + t
termination_by ts n => (n, ts.length)

private theorem finish_eq (ts : List ℝ) (n : ℕ) :
    finish ts n = ts.sum + n * ts.foldr max 0 := by
  induction ts generalizing n with
  | nil => simp [finish]
  | cons t ts ih =>
    induction n with
    | zero => simp [finish]
    | succ n hn =>
      rw [finish, ih, hn, List.sum_cons, List.foldr_cons, Nat.cast_succ]
      rcases le_total t (ts.foldr max 0) with h | h
      · rw [max_eq_right h, max_eq_left (by linarith)]
        ring
      · rw [max_eq_left h, max_eq_right (by
          linarith [mul_le_mul_of_nonneg_left h (Nat.cast_nonneg (α := ℝ) n)])]
        ring

private theorem inhabited (P : Pipeline K) : (univ : Finset (Fin K)).Nonempty :=
  ⟨⟨0, lt_of_lt_of_le (by decide : 0 < 2) P.stages⟩, mem_univ _⟩

/-- Maximum stage value across all `K` stages. -/
noncomputable def peak (f : Fin K → ℝ) : ℝ := univ.sup' (inhabited P) f

private theorem le_peak (f : Fin K → ℝ) (i : Fin K) : f i ≤ peak P f :=
  le_sup' f (mem_univ i)

private theorem peak_le {f : Fin K → ℝ} {r : ℝ} (h : ∀ i, f i ≤ r) : peak P f ≤ r :=
  (sup'_le_iff _ _).mpr fun i _ => h i

private theorem fold_bound (ts : List ℝ) (r : ℝ) :
    ts.foldr max 0 ≤ r ↔ 0 ≤ r ∧ ∀ t ∈ ts, t ≤ r := by
  induction ts with
  | nil => simp
  | cons t ts ih => simp only [List.foldr_cons, max_le_iff, ih, List.forall_mem_cons]; tauto

/-- Exact fill, cadence and fixed overhead for C = n+1 identical chunks. -/
theorem pipelined_prefill (f : Fin K → ℝ) (hf : ∀ i, 0 ≤ f i) (n : ℕ) (H : ℝ) :
    finish (List.ofFn f) n + H = (∑ i, f i) + n * peak P f + H := by
  have he : (List.ofFn f).foldr max 0 = peak P f := by
    apply le_antisymm
    · obtain ⟨i, _⟩ := inhabited P
      refine (fold_bound _ _).mpr ⟨(hf i).trans (le_peak P f i), ?_⟩
      intro t ht
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp ht
      exact le_peak P f j
    · apply peak_le
      intro i
      exact ((fold_bound (List.ofFn f) _).mp le_rfl).2 _ (List.mem_ofFn.mpr ⟨i, rfl⟩)
  rw [finish_eq, List.sum_ofFn, he]

/-! ## Water filling and sum-preserving integral rounding -/

/-- Continuous harmonic-rate water-filling stage time level. -/
noncomputable def level : ℝ :=
  (P.layers + ∑ i, P.b i / P.a i) / ∑ i, 1 / P.a i

/-- Continuous layer quota on stage `i` that equalizes stage time to `level P`. -/
noncomputable def balanced (i : Fin K) : ℝ := (level P - P.b i) / P.a i

private theorem rate_pos : 0 < ∑ i, 1 / P.a i :=
  sum_pos (fun i _ => one_div_pos.mpr (P.slope i)) (inhabited P)

/-- No relaxation of the capacity constraints can beat the harmonic lower bound. -/
theorem harmonic_lower (x : Fin K → ℝ) (hs : ∑ i, x i = P.layers) :
    level P ≤ peak P (times P x) := by
  apply (div_le_iff₀ (rate_pos P)).mpr
  rw [← hs, ← sum_add_distrib, mul_sum]
  refine sum_le_sum fun i _ => ?_
  have h := le_peak P (times P x) i
  rw [← mul_div_assoc, mul_one, le_div_iff₀ (P.slope i), add_mul,
    div_mul_cancel₀ _ (P.slope i).ne', mul_comm (x i)]
  exact h

/-- Continuous equalization. Feasibility of these quotas must be checked separately. -/
theorem harmonic_attained :
    (∑ i, balanced P i) = P.layers ∧
    (∀ i, times P (balanced P) i = level P) ∧ peak P (times P (balanced P)) = level P := by
  have he (i : Fin K) : times P (balanced P) i = level P := by
    unfold times balanced
    rw [mul_div_cancel₀ _ (P.slope i).ne', sub_add_cancel]
  refine ⟨?_, he, le_antisymm (peak_le P fun i => (he i).le) ?_⟩
  · have h := div_mul_cancel₀ (P.layers + ∑ i, P.b i / P.a i) (rate_pos P).ne'
    change level P * _ = _ at h
    rw [mul_sum] at h
    simp only [balanced, sub_div, sum_sub_distrib]
    simp only [← mul_div_assoc, mul_one] at h
    linarith
  · obtain ⟨i, _⟩ := inhabited P
    exact (he i).symm.le.trans (le_peak P _ _)

/-- Applies also to a constrained continuous optimum with some stages at their bounds. -/
theorem round_feasible (x : Fin K → ℝ) (hs : ∑ i, x i = P.layers)
    (box : ∀ i, 1 ≤ x i ∧ x i ≤ P.cap i) :
    ∃ y, Feasible P y ∧ (∀ i, ⌊x i⌋₊ ≤ y i ∧ y i ≤ ⌈x i⌉₊) ∧
      peak P (times P (fun i => y i)) ≤ peak P (times P x) + peak P P.a := by
  have nn (i) : 0 ≤ x i := zero_le_one.trans (box i).1
  have hl : (∑ i, ⌊x i⌋₊) ≤ P.layers := by
    have h := sum_le_sum (s := univ) (fun i _ => Nat.floor_le (nn i))
    rw [hs] at h
    exact_mod_cast h
  have hu : P.layers ≤ ∑ i, ⌈x i⌉₊ := by
    have h := sum_le_sum (s := univ) (fun i _ => Nat.le_ceil (x i))
    rw [hs] at h
    exact_mod_cast h
  obtain ⟨y, hy, total, _⟩ := fill _ _ (fun i => Nat.floor_le_ceil (x i)) _ hl hu
  refine ⟨y, ⟨fun i => ?_, total⟩, hy, peak_le P fun i => ?_⟩
  · exact ⟨(Nat.le_floor (by simpa using (box i).1)).trans (hy i).1,
      (hy i).2.trans (Nat.ceil_le.mpr (box i).2)⟩
  · have h : (y i : ℝ) ≤ x i + 1 :=
      (Nat.cast_le.mpr (hy i).2).trans (Nat.ceil_lt_add_one (nn i)).le
    apply le_trans _ (add_le_add (le_peak P (times P x) i) (le_peak P P.a i))
    unfold times
    linarith [mul_le_mul_of_nonneg_left h (P.slope i).le]

theorem round_balanced (box : ∀ i, 1 ≤ balanced P i ∧ balanced P i ≤ P.cap i) :
    ∃ y, Feasible P y ∧ level P ≤ peak P (times P (fun i => y i)) ∧
      peak P (times P (fun i => y i)) ≤ level P + peak P P.a := by
  obtain ⟨hs, _, he⟩ := harmonic_attained P
  obtain ⟨y, hy, _, h⟩ := round_feasible P _ hs box
  rw [he] at h
  exact ⟨y, hy, harmonic_lower P _ (by rw [← Nat.cast_sum, hy.2]), h⟩

/-! ## Joint objective. n is the decode count, r = C − 1 the number of repeat chunks.
The fixed request overhead H cancels from all comparisons on a fixed topology. -/

/-- Maximum per-stage time under integer allocation `x`. -/
noncomputable def bottleneck (x : Fin K → ℕ) : ℝ :=
  peak P (times P (fun i => x i))

/-- Joint chunked-prefill and `n`-token serial-decode objective (excluding fixed boundary overhead). -/
noncomputable def joint (n r : ℕ) (x : Fin K → ℕ) : ℝ :=
  (n + 1 : ℝ) * serial P x + r * bottleneck P x

/-- The joint score is exactly the stage recurrence plus n serial decode passes. -/
theorem joint_exact (x : Fin K → ℕ) (n r : ℕ) (H : ℝ) :
    finish (List.ofFn (times P (fun i => x i))) r + H + n * serial P x =
      joint P n r x + H := by
  have h (i : Fin K) : 0 ≤ times P (fun j => x j) i :=
    add_nonneg (mul_nonneg (P.slope i).le (Nat.cast_nonneg _)) (P.overhead i)
  rw [pipelined_prefill P _ h]
  unfold joint serial bottleneck
  ring

/-- A feasible allocation minimizing the joint prefill-plus-decode objective `joint P n r`. -/
def Optimal (n r : ℕ) (x : Fin K → ℕ) : Prop :=
  Feasible P x ∧ ∀ y, Feasible P y → joint P n r x ≤ joint P n r y

private def plans : Finset (Fin K → ℕ) :=
  (Fintype.piFinset fun i => Icc 1 (P.cap i)).filter fun x => (∑ i, x i) = P.layers

private theorem mem_plans (x : Fin K → ℕ) : x ∈ plans P ↔ Feasible P x := by
  simp [plans, Fintype.mem_piFinset, Feasible]

theorem optimal_exists (n r : ℕ) : ∃ x, Optimal P n r x := by
  obtain ⟨g, hg, _⟩ := greedy_exists P
  obtain ⟨x, hx, least⟩ := exists_min_image _ (joint P n r) ⟨g, (mem_plans P g).mpr hg⟩
  exact ⟨x, (mem_plans P x).mp hx, fun y hy => least y ((mem_plans P y).mpr hy)⟩

/-- The total on the fastest stages through k, inclusive. -/
def front (x : Fin K → ℕ) (k : Fin K) : ℕ := ∑ i ∈ univ.filter (· ≤ k), x i

private theorem front_le (sorted : StrictMono P.a) {n r : ℕ} {x y : Fin K → ℕ}
    (hx : Feasible P x) (hy : Optimal P n r y)
    (hb : r = 0 ∨ bottleneck P x ≤ bottleneck P y) (k : Fin K) :
    front x k ≤ front y k := by
  by_cases all : ∀ i, i ≤ k → x i ≤ y i
  · exact sum_le_sum fun i hi => all i (mem_filter.mp hi).2
  push Not at all
  obtain ⟨i, hi, more⟩ := all
  have tail : ∀ j, ¬ j ≤ k → y j ≤ x j := by
    intro j hj
    by_contra! h
    have hij := lt_of_le_of_lt hi (lt_of_not_ge hj)
    obtain ⟨hz, _, dec⟩ := exchange P hy.1 (sorted hij) (more.trans_le (hx.1 i).2)
      ((hx.1 j).1.trans_lt h)
    have rep : (r : ℝ) * bottleneck P (shift y i j) ≤ r * bottleneck P y := by
      rcases hb with rfl | hpeak
      · simp
      apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
      apply peak_le
      intro l
      by_cases he : l = i
      · subst l
        apply le_trans _ ((le_peak P (times P (fun m => x m)) i).trans hpeak)
        have le : shift y i j i ≤ x i := by simp [shift, hij.ne]; omega
        exact add_le_add_left (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr le)
          (P.slope i).le) _
      · apply le_trans _ (le_peak P (times P (fun m => y m)) l)
        have le : shift y i j l ≤ y l := by simp [shift, he]
        exact add_le_add_left (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr le)
          (P.slope l).le) _
    exact (hy.2 _ hz).not_gt (add_lt_add_of_lt_of_le
      (mul_lt_mul_of_pos_left dec (by positivity : (0 : ℝ) < n + 1)) rep)
  have htail := sum_le_sum (s := univ.filter fun j => ¬ j ≤ k)
    fun j hj => tail j (mem_filter.mp hj).2
  have sx := sum_filter_add_sum_filter_not (s := univ) (· ≤ k) x
  have sy := sum_filter_add_sum_filter_not (s := univ) (· ≤ k) y
  rw [hx.2] at sx
  rw [hy.1.2] at sy
  unfold front
  omega

/-- Longer generation weakly increases every fast prefix, even at integer ties. -/
theorem generation_tradeoff (sorted : StrictMono P.a) {n m r : ℕ} (inc : n < m)
    {x y : Fin K → ℕ} (hx : Optimal P n r x) (hy : Optimal P m r y) :
    serial P y ≤ serial P x ∧ (∀ k, front x k ≤ front y k) ∧
      (0 < r → bottleneck P x ≤ bottleneck P y) := by
  have h := hx.2 y hy.1
  have g := hy.2 x hx.1
  unfold joint at h g
  have hd : serial P y ≤ serial P x := by
    by_contra! bad
    have pos := mul_pos (sub_pos.mpr (Nat.cast_lt.mpr inc : (n : ℝ) < m))
      (sub_pos.mpr bad)
    linarith
  have hp : 0 < r → bottleneck P x ≤ bottleneck P y := by
    intro hr
    apply le_of_mul_le_mul_left _ (Nat.cast_pos.mpr hr : (0 : ℝ) < r)
    linarith [mul_le_mul_of_nonneg_left hd (by positivity : (0 : ℝ) ≤ n + 1)]
  exact ⟨hd, front_le P sorted hx.1 hy ((Nat.eq_zero_or_pos r).imp_right hp), hp⟩

/-- Longer prefill weakly decreases the bottleneck and relaxes fast-stage saturation. -/
theorem prefill_tradeoff (sorted : StrictMono P.a) {n r s : ℕ} (inc : r < s)
    {x y : Fin K → ℕ} (hx : Optimal P n r x) (hy : Optimal P n s y) :
    bottleneck P y ≤ bottleneck P x ∧ serial P x ≤ serial P y ∧
      ∀ k, front y k ≤ front x k := by
  have h := hx.2 y hy.1
  have g := hy.2 x hx.1
  unfold joint at h g
  have hp : bottleneck P y ≤ bottleneck P x := by
    by_contra! bad
    have pos := mul_pos (sub_pos.mpr (Nat.cast_lt.mpr inc : (r : ℝ) < s))
      (sub_pos.mpr bad)
    linarith
  refine ⟨hp, ?_, front_le P sorted hy.1 hx (.inr hp)⟩
  apply le_of_mul_le_mul_left _ (by positivity : (0 : ℝ) < n + 1)
  linarith [mul_le_mul_of_nonneg_left hp (Nat.cast_nonneg (α := ℝ) r)]

/-- Past the largest pairwise crossover, the primary metric decides all strict comparisons. -/
private theorem crossover (D B : (Fin K → ℕ) → ℝ) :
    ∃ N : ℕ, ∀ n ≥ N, ∀ x y, Feasible P x → Feasible P y →
      (n : ℝ) * D x + B x ≤ n * D y + B y → D x ≤ D y := by
  let ratio (p : (Fin K → ℕ) × (Fin K → ℕ)) :=
    (B p.2 - B p.1) / (D p.1 - D p.2)
  obtain ⟨g, hg, _⟩ := greedy_exists P
  have hg' := (mem_plans P g).mpr hg
  obtain ⟨p, _, hmax⟩ := exists_max_image (plans P ×ˢ plans P) ratio
    ⟨(g, g), mem_product.mpr ⟨hg', hg'⟩⟩
  obtain ⟨N, hn⟩ := exists_nat_gt (ratio p)
  refine ⟨N, ?_⟩
  intro n large x y hx hy best
  by_contra! bad
  have h := hmax (x, y) (mem_product.mpr ⟨(mem_plans P x).mpr hx, (mem_plans P y).mpr hy⟩)
  have strict := (div_lt_iff₀ (sub_pos.mpr bad)).mp
    (h.trans_lt (hn.trans_le (Nat.cast_le.mpr large)))
  linarith

theorem generation_saturates (sorted : StrictMono P.a) (r : ℕ) :
    ∃ N : ℕ, ∀ n ≥ N, ∀ x, Optimal P n r x → Greedy P x := by
  obtain ⟨N, h⟩ := crossover P (serial P) (fun x => serial P x + r * bottleneck P x)
  refine ⟨N, ?_⟩
  intro n large x hx
  refine ⟨hx.1, ?_⟩
  intro i j hij hroom
  by_contra hn
  have spare := lt_of_le_of_ne (hx.1.1 j).1 (Ne.symm hn)
  obtain ⟨hz, _, dec⟩ := exchange P hx.1 (sorted hij) hroom spare
  apply dec.not_ge
  apply h n large _ _ hx.1 hz
  have best := hx.2 _ hz
  unfold joint at best
  linarith

theorem prefill_balances (n : ℕ) :
    ∃ R : ℕ, ∀ r ≥ R, ∀ x, Optimal P n r x →
      ∀ y, Feasible P y → bottleneck P x ≤ bottleneck P y := by
  obtain ⟨R, h⟩ := crossover P (bottleneck P) (fun x => (n + 1 : ℝ) * serial P x)
  refine ⟨R, ?_⟩
  intro r large x hx y hy
  apply h r large _ _ hx.1 hy
  have best := hx.2 y hy
  unfold joint at best
  linarith

/-! ## Constructive failures at 48 layers -/

/-- Nearest integer quota for 24 of 152 GB. The ratio is exactly 17/5. -/
theorem memory_only_failure :
    (48 * 24 + 76) / (24 + 128) = (8 : ℕ) ∧
    8 + 10 * 40 = (408 : ℕ) ∧ 40 + 10 * 8 = (120 : ℕ) ∧
    (408 : ℚ) / 120 = 17 / 5 ∧
    ∀ x y : ℕ, x + y = 48 → x ≤ 40 → 120 ≤ x + 10 * y := by
  norm_num
  omega

/-- Every positive eighth-step uses at most 42 fast layers. -/
theorem eighth_ladder_failure :
    48 * 7 / 8 = (42 : ℕ) ∧ 42 + 12 * 6 = (114 : ℕ) ∧ 46 + 12 * 2 = (70 : ℕ) ∧
    (8 : ℚ) / 5 < 114 / 70 ∧
    (∀ k : ℕ, 1 ≤ k → k ≤ 7 → 114 ≤ 6 * k + 12 * (48 - 6 * k)) ∧
    ∀ x y : ℕ, x + y = 48 → x ≤ 46 → 70 ≤ x + 12 * y := by
  norm_num
  constructor <;> omega

/-- x, y, z are CUDA, ROCm and CPU counts. Zero denotes an omitted stage. -/
theorem two_stage_limit_failure :
    24 + 20 < (48 : ℕ) ∧ 24 + 20 + 4 = (48 : ℕ) ∧
    24 + 2 * 20 + 12 * 4 = (112 : ℕ) ∧ 24 + 12 * 24 = (312 : ℕ) ∧
    (27 : ℚ) / 10 < 312 / 112 ∧
    ∀ x y z : ℕ, x ≤ 24 → y ≤ 20 → z ≤ 64 → x + y + z = 48 →
      112 ≤ x + 2 * y + 12 * z ∧
      (x = 0 ∨ y = 0 ∨ z = 0 → 24 ≤ z ∧ 312 ≤ x + 2 * y + 12 * z) := by
  norm_num
  omega

/-! ## Independent copy engines, then the shared socket constraint -/

/-- One direction, with S equal stripes. Each host-to-device read waits for its
corresponding device-to-host write. Different stripes can overlap. -/
noncomputable def striped (d u : ℝ) (S : ℕ) : ℝ := finish [u / S, d / S] (S - 1)

theorem striped_exact {d u : ℝ} (hdu : 0 ≤ min d u) {S : ℕ} (hs : 1 ≤ S) :
    striped d u S = max d u + min d u / S := by
  have pos : (0 : ℝ) < S := by exact_mod_cast hs
  unfold striped
  rw [finish_eq]
  simp only [List.sum_cons, List.sum_nil, add_zero, List.foldr_cons, List.foldr_nil,
    max_eq_left (div_nonneg (hdu.trans (min_le_left _ _)) pos.le), max_div_div_right pos.le,
    Nat.cast_sub hs, Nat.cast_one]
  rcases le_total d u with h | h
  · rw [max_eq_left h, max_eq_right h, min_eq_left h]
    field_simp
    ring
  · rw [max_eq_right h, max_eq_left h, min_eq_right h]
    field_simp
    ring

theorem striped_bound {d u : ℝ} (hd : 0 ≤ d) (hu : 0 ≤ u) {S : ℕ} (hs : 1 ≤ S) :
    striped d u S ≤ (1 + 1 / (S : ℝ)) * max d u ∧
    (0 < d → 0 < u → 2 ≤ S → striped d u S < d + u) := by
  rw [striped_exact (le_min hd hu) hs]
  constructor
  · have le := div_le_div_of_nonneg_right (min_le_max (a := d) (b := u))
      (Nat.cast_nonneg (α := ℝ) S)
    rw [add_mul, one_mul, div_mul_eq_mul_div, one_mul]
    exact add_le_add_right le _
  · intro pd pu many
    have h : (1 : ℝ) < S := by exact_mod_cast many
    have lt := div_lt_self (lt_min pd pu) h
    rcases le_total d u with h' | h'
    · rw [max_eq_right h', min_eq_left h'] at *
      linarith
    · rw [max_eq_left h', min_eq_right h'] at *
      linarith

/-- Exact finite-stripe speedup, with residual gap 2/(S+1). -/
theorem symmetric_speedup {t : ℝ} (ht : 0 < t) {S : ℕ} (hs : 1 ≤ S) :
    (t + t) / striped t t S = 2 - 2 / ((S : ℝ) + 1) := by
  have pos : (0 : ℝ) < S := by exact_mod_cast hs
  rw [striped_exact (le_min ht.le ht.le) hs, max_self, min_self]
  field_simp
  ring

theorem symmetric_limit {t ε : ℝ} (ht : 0 < t) (he : 0 < ε) :
    ∃ N : ℕ, ∀ S ≥ N, 2 - ε < (t + t) / striped t t S ∧ (t + t) / striped t t S < 2 := by
  obtain ⟨N, hN⟩ := exists_nat_gt (2 / ε)
  refine ⟨N + 1, ?_⟩
  intro S hs
  rw [symmetric_speedup ht (by omega)]
  have h : (N : ℝ) ≤ S := by exact_mod_cast (show N ≤ S by omega)
  have lt : 2 / ((S : ℝ) + 1) < ε :=
    (div_lt_iff₀ (by positivity)).mpr (by
      linarith [(div_lt_iff₀ he).mp hN, mul_le_mul_of_nonneg_left h he.le])
  exact ⟨by linarith, sub_lt_self _ (by positivity)⟩

/-- Coupled execution makespan lower bound combining CPU, PCIe, and shared NUMA DDR contention. -/
noncomputable def coupled (cpu pcie reads dma W : ℝ) : ℝ :=
  max (max cpu pcie) ((reads + dma) / W)

/-- The least time satisfying all three resource inequalities. -/
theorem shared_ddr_bound {cpu pcie reads dma W T : ℝ} (hw : 0 < W) :
    coupled cpu pcie reads dma W ≤ T ↔
      cpu ≤ T ∧ pcie ≤ T ∧ reads + dma ≤ T * W := by
  rw [coupled, max_le_iff, max_le_iff, div_le_iff₀ hw, and_assoc]

theorem shared_ddr_strict (cpu pcie reads dma W : ℝ) :
    max cpu pcie < coupled cpu pcie reads dma W ↔
      max cpu pcie < reads / W + dma / W := by
  rw [coupled, add_div, lt_max_iff]
  simp

/-- Serialize the two directions but stripe each one. All four legs charge one DDR budget. -/
theorem staged_round_trip {cpu d₁ u₁ d₂ u₂ reads dma W T : ℝ} {S : ℕ}
    (h₁ : 0 < d₁) (h₂ : 0 < u₁) (h₃ : 0 < d₂) (h₄ : 0 < u₂) (hs : 2 ≤ S)
    (hw : 0 < W) (hc : cpu ≤ T) (hp : striped d₁ u₁ S + striped d₂ u₂ S ≤ T)
    (budget : reads + dma ≤ T * W) :
    striped d₁ u₁ S + striped d₂ u₂ S < d₁ + u₁ + (d₂ + u₂) ∧
      coupled cpu (striped d₁ u₁ S + striped d₂ u₂ S) reads dma W ≤ T :=
  ⟨add_lt_add ((striped_bound h₁.le h₂.le (by omega)).2 h₁ h₂ hs)
      ((striped_bound h₃.le h₄.le (by omega)).2 h₃ h₄ hs),
    (shared_ddr_bound hw).mpr ⟨hc, hp, budget⟩⟩

end MLResearch.PlannerHeterogeneousTopologyAndContention
