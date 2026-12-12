/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Data.List.MinMax
import Mathlib.Data.Prod.Lex

/-! # Noise-robust orchestration planning

An input list contains stable candidate IDs. The catalog fixes one record per ID for
the whole request, so repeated IDs have identical measurements. Only the hypotheses
and conclusions of the error analysis use the unknown true time.
-/

namespace MLResearch.PlannerNoiseRobustSelectionAndDominance

noncomputable section

/-- The last three components use ascending ranks in the original comparison orders
of observed peer quality, physical identities and serialized configuration. -/
abbrev Key := ℕ ×ₗ (ℕᵒᵈ ×ₗ (ℕ ×ₗ (ℕᵒᵈ ×ₗ ℕᵒᵈ)))

/-- More hints, fewer endpoints, better peers, then smaller identities and config. -/
def plannerKey (hints endpoints quality identities config : ℕ) : Key :=
  toLex (hints, toLex (OrderDual.toDual endpoints, toLex (quality,
    toLex (OrderDual.toDual identities, OrderDual.toDual config))))

/-- Closed uncertainty interval `[lower, upper]` for a candidate cost estimate. -/
structure Interval where
  /-- Lower endpoint of the cost interval. -/
  lower : ℝ
  /-- Upper endpoint of the cost interval. -/
  upper : ℝ
  valid : lower ≤ upper

/-- Measured orchestration candidate with point estimate, tie-break key, optional interval, and ground-truth cost. -/
structure Candidate where
  /-- Observed point estimate of request time. -/
  estimate : ℝ
  positive : 0 < estimate
  /-- Deterministic secondary preference key (hints, endpoints, peer quality, identities, config). -/
  key : Key
  /-- Optional confidence interval bounding the true request time. -/
  interval : Option Interval
  /-- True noise-free request time used for recovery and regret analysis. -/
  truth : ℝ
  truth_pos : 0 < truth

/-- A missing interval supplies only a point estimate. Coverage then requires exactness. -/
def Candidate.bounds (c : Candidate) : Interval :=
  c.interval.getD ⟨c.estimate, c.estimate, le_rfl⟩

/-- Mapping from canonical candidate IDs to candidate records. -/
abbrev Catalog := ℕ → Candidate

/-- Lexicographic maximum on the frozen frontier, with smaller canonical ID last. -/
def rank (p : Catalog) (i : ℕ) : Key ×ₗ (ℝ ×ₗ ℕᵒᵈ) :=
  toLex ((p i).key, toLex (-(p i).estimate, OrderDual.toDual i))

/-- Cost first. Once cost ties, the repeated cost coordinate in `rank` is constant. -/
def exactRank (p : Catalog) (i : ℕ) : ℝ ×ₗ (Key ×ₗ (ℝ ×ₗ ℕᵒᵈ)) :=
  toLex (-(p i).estimate, rank p i)

/-- The original strict comparison and exact ties, completed by canonical ID.
Mathlib's `List.argmax` folds left from an empty incumbent. -/
def selectExact (p : Catalog) (xs : List ℕ) : Option ℕ := xs.argmax (exactRank p)

variable {p : Catalog} {xs ys : List ℕ} {i j w : ℕ}

theorem rank_injective (p : Catalog) : Function.Injective (rank p) := by
  intro a b h
  exact congrArg (fun z => OrderDual.ofDual (ofLex (ofLex z).2).2) h

/-- After filtering, the preference between IDs is transitive even on equal estimates. -/
theorem rank_strict_total_order (p : Catalog) :
    IsStrictTotalOrder ℕ (fun a b => rank p b < rank p a) where
  trichotomous _ _ hab hba := rank_injective p (le_antisymm (le_of_not_gt hab) (le_of_not_gt hba))
  irrefl a := lt_irrefl (rank p a)
  trans _ _ _ hab hbc := lt_trans hbc hab

private theorem exactRank_injective (p : Catalog) : Function.Injective (exactRank p) := by
  intro a b h
  exact rank_injective p (congrArg (fun z => (ofLex z).2) h)

/-- Any strict additive noise advantage overrides even a strict topology disadvantage,
in either encounter order. -/
theorem jitter_inversion {good bad : ℕ} {eg eb : ℝ}
    (ht : (p good).truth = (p bad).truth) (hk : (p bad).key < (p good).key)
    (hg : (p good).estimate = (p good).truth + eg)
    (hb : (p bad).estimate = (p bad).truth + eb) (he : eb < eg) :
    rank p bad < rank p good ∧ selectExact p [good, bad] = some bad ∧
      selectExact p [bad, good] = some bad := by
  have h : exactRank p good < exactRank p bad :=
    Prod.Lex.toLex_lt_toLex.mpr (.inl (neg_lt_neg (show (p bad).estimate < (p good).estimate by
      rw [hg, hb, ht]
      exact add_lt_add_right he _)))
  refine ⟨Prod.Lex.toLex_lt_toLex.mpr (.inl hk), ?_, ?_⟩ <;>
    simp [selectExact, List.argmax_cons, h, h.not_gt]

/-- The tempting local change to the incumbent update. -/
def preferEps (ε : ℝ) (a b : Candidate) : Candidate :=
  if a.estimate + ε < b.estimate then a
  else if b.estimate + ε < a.estimate then b
  else if a.key > b.key then a else b

/-- A, B, C have times 8, 6, 4 and descending peer quality. The adjacent
gaps fit ε = 3 but the full gap does not. Even cyclic rotations change the fold. -/
theorem preferEps_cycle :
    ∃ a b c : Candidate, a.estimate = 8 ∧ b.estimate = 6 ∧ c.estimate = 4 ∧
      preferEps 3 a b = a ∧ preferEps 3 b c = b ∧ preferEps 3 c a = c ∧
      [b, c].foldl (fun old new => preferEps 3 new old) a ≠
        [c, a].foldl (fun old new => preferEps 3 new old) b := by
  let a : Candidate := ⟨8, by norm_num, plannerKey 0 2 3 0 0, none, 6, by norm_num⟩
  let b : Candidate := ⟨6, by norm_num, plannerKey 0 2 2 0 0, none, 6, by norm_num⟩
  let c : Candidate := ⟨4, by norm_num, plannerKey 0 2 1 0 0, none, 6, by norm_num⟩
  have hab : b.key < a.key := by decide +revert
  have hbc : c.key < b.key := by decide +revert
  have hac : a ≠ c := fun h => (hab.trans' hbc).ne (congrArg Candidate.key h.symm)
  refine ⟨a, b, c, rfl, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · norm_num [preferEps, show a.estimate = 8 from rfl, show b.estimate = 6 from rfl, hab]
  · norm_num [preferEps, show b.estimate = 6 from rfl, show c.estimate = 4 from rfl, hbc]
  · norm_num [preferEps, show a.estimate = 8 from rfl, show c.estimate = 4 from rfl]
  · norm_num [preferEps, show a.estimate = 8 from rfl, show b.estimate = 6 from rfl,
      show c.estimate = 4 from rfl, hab, hab.not_gt, hbc.not_gt, Ne.symm hac]

/-! ## Two passes over a common set of measurements -/

/-- The default on the empty list is immaterial because the filter then has no rows. -/
def minimum (f : ℕ → ℝ) (xs : List ℕ) : ℝ := ((xs.argmin f).map f).getD 0

private theorem minimum_spec (f : ℕ → ℝ) (hne : xs ≠ []) :
    ∃ k ∈ xs, minimum f xs = f k ∧ ∀ a ∈ xs, f k ≤ f a := by
  cases h : xs.argmin f with
  | none => exact (hne (List.argmin_eq_none.mp h)).elim
  | some k =>
    exact ⟨k, List.argmin_mem h, by simp [minimum, h], fun _ ha => List.le_of_mem_argmin ha h⟩

private theorem minimum_le (f : ℕ → ℝ) (hi : i ∈ xs) : minimum f xs ≤ f i := by
  obtain ⟨k, _, hk, h⟩ := minimum_spec f (List.ne_nil_of_mem hi)
  exact hk.le.trans (h i hi)

private theorem le_minimum {f : ℕ → ℝ} {x : ℝ} (hne : xs ≠ [])
    (h : ∀ k ∈ xs, x ≤ f k) : x ≤ minimum f xs := by
  obtain ⟨k, hk, he, _⟩ := minimum_spec f hne
  exact (h k hk).trans he.ge

/-- First minimize `anchor`, then compare each `test` with one global `limit`. -/
structure Rule where
  /-- Scalar score minimized in the first pass to establish the baseline threshold. -/
  anchor : Candidate → ℝ
  /-- Candidate score tested against `limit (min anchor)` for frontier membership. -/
  test : Candidate → ℝ
  /-- Threshold map applied to the global minimum anchor score. -/
  limit : ℝ → ℝ
  self : ∀ c, test c ≤ limit (anchor c)

/-- Relative near-optimal frontier rule admitting candidates within `(1 + δ)` of the minimum estimate. -/
def relative (δ : ℝ) (hδ : 0 ≤ δ) : Rule where
  anchor := Candidate.estimate
  test := Candidate.estimate
  limit t := (1 + δ) * t
  self c := by linarith [mul_nonneg hδ c.positive.le]

/-- Confidence-interval overlap frontier rule admitting candidates whose lower bound does not exceed the minimum upper bound. -/
def overlap : Rule where
  anchor c := c.bounds.upper
  test c := c.bounds.lower
  limit t := t
  self c := c.bounds.valid

/-- Candidates in `xs` that pass the global frontier rule `r`. -/
def frontier (p : Catalog) (r : Rule) (xs : List ℕ) : List ℕ :=
  let m := minimum (r.anchor ∘ p) xs
  xs.filter fun k => decide (r.test (p k) ≤ r.limit m)

/-- Unique winner maximizing secondary `rank` over `frontier p r xs`. -/
def selectFrontier (p : Catalog) (r : Rule) (xs : List ℕ) : Option ℕ :=
  (frontier p r xs).argmax (rank p)

variable {r : Rule}

theorem mem_frontier : i ∈ frontier p r xs ↔
    i ∈ xs ∧ r.test (p i) ≤ r.limit (minimum (r.anchor ∘ p) xs) := by
  simp [frontier]

theorem frontier_nonempty (p : Catalog) (r : Rule) (hne : xs ≠ []) :
    frontier p r xs ≠ [] := by
  obtain ⟨k, hk, he, _⟩ := minimum_spec (r.anchor ∘ p) hne
  exact List.ne_nil_of_mem (mem_frontier.mpr ⟨hk, he.symm ▸ r.self (p k)⟩)

theorem selectFrontier_exists (p : Catalog) (r : Rule) (hne : xs ≠ []) :
    ∃ w, selectFrontier p r xs = some w := by
  cases h : selectFrontier p r xs with
  | none => exact (frontier_nonempty p r hne (List.argmax_eq_none.mp h)).elim
  | some w => exact ⟨w, rfl⟩

private theorem argmax_spec {α : Type} [LinearOrder α] {f : ℕ → α}
    (hf : Function.Injective f) :
    xs.argmax f = some w ↔ w ∈ xs ∧ ∀ a ∈ xs, f a ≤ f w := by
  rw [List.argmax_eq_some_iff]
  refine ⟨fun h => ⟨h.1, h.2.1⟩, fun ⟨hw, h⟩ => ⟨hw, h, ?_⟩⟩
  intro a ha ha'
  rw [hf (le_antisymm ha' (h a ha))]

/-- A complete characterization, including uniqueness even with repeated IDs. -/
theorem selectFrontier_iff : selectFrontier p r xs = some w ↔
    w ∈ frontier p r xs ∧ ∀ a ∈ frontier p r xs, rank p a ≤ rank p w :=
  argmax_spec (rank_injective p)

theorem selectFrontier_perm (p : Catalog) (r : Rule) (h : xs.Perm ys) :
    selectFrontier p r xs = selectFrontier p r ys := by
  have hm : minimum (r.anchor ∘ p) xs = minimum (r.anchor ∘ p) ys := by
    by_cases he : xs = []
    · subst xs
      rw [h.nil_eq]
    have hn : ys ≠ [] := by
      intro e
      subst ys
      exact he h.symm.nil_eq.symm
    exact le_antisymm (le_minimum hn fun _ hi => minimum_le _ (h.mem_iff.mpr hi))
      (le_minimum he fun _ hi => minimum_le _ (h.mem_iff.mp hi))
  have hm' (a : ℕ) : a ∈ frontier p r xs ↔ a ∈ frontier p r ys := by
    rw [mem_frontier, mem_frontier, hm, h.mem_iff]
  apply Option.ext
  intro a
  simp only [selectFrontier_iff, hm']

/-- At zero tolerance the two passes and the exact single pass return identical IDs. -/
theorem selectFrontier_zero (p : Catalog) (xs : List ℕ) :
    selectFrontier p (relative 0 le_rfl) xs = selectExact p xs := by
  have hm (a : ℕ) : a ∈ frontier p (relative 0 le_rfl) xs ↔
      a ∈ xs ∧ ∀ b ∈ xs, (p a).estimate ≤ (p b).estimate := by
    rw [mem_frontier]
    simp only [relative, add_zero, one_mul]
    exact ⟨fun ⟨ha, h⟩ => ⟨ha, fun _ hb => h.trans (minimum_le _ hb)⟩,
      fun ⟨ha, h⟩ => ⟨ha, le_minimum (List.ne_nil_of_mem ha) h⟩⟩
  apply Option.ext
  intro a
  rw [selectFrontier_iff, selectExact, argmax_spec (exactRank_injective p), hm]
  constructor
  · rintro ⟨⟨ha, hmin⟩, h⟩
    refine ⟨ha, fun b hb => Prod.Lex.toLex_le_toLex'.mpr ⟨neg_le_neg (hmin b hb), ?_⟩⟩
    intro he
    exact h b ((hm b).mpr ⟨hb, fun k hk => (neg_injective he).le.trans (hmin k hk)⟩)
  · rintro ⟨ha, h⟩
    have hmin (b : ℕ) (hb : b ∈ xs) : (p a).estimate ≤ (p b).estimate :=
      neg_le_neg_iff.mp (Prod.Lex.monotone_fst _ _ (h b hb))
    refine ⟨⟨ha, hmin⟩, fun b hb => ?_⟩
    obtain ⟨hb', hbmin⟩ := (hm b).mp hb
    exact (Prod.Lex.toLex_le_toLex'.mp (h b hb')).2
      (congrArg Neg.neg (le_antisymm (hbmin a ha) (hmin b hb')))

/-- The source loop leaves the incumbent in place on a complete tie. -/
def originalRank (p : Catalog) (i : ℕ) : ℝ ×ₗ Key :=
  toLex (-(p i).estimate, (p i).key)

/-- Literal equivalence to the uncompleted source fold when a measured time and
the full secondary key identify a single candidate in this request. -/
theorem selectFrontier_zero_original (p : Catalog) (xs : List ℕ)
    (hid : ∀ a ∈ xs, ∀ b ∈ xs, (p a).estimate = (p b).estimate → (p a).key = (p b).key → a = b) :
    selectFrontier p (relative 0 le_rfl) xs = xs.argmax (originalRank p) := by
  by_cases he : xs = []
  · subst xs
    rfl
  obtain ⟨a, ha⟩ := selectFrontier_exists p (relative 0 le_rfl) he
  rw [ha, eq_comm, List.argmax_eq_some_iff]
  rw [selectFrontier_zero, selectExact, argmax_spec (exactRank_injective p)] at ha
  have hmax (b : ℕ) (hb : b ∈ xs) : originalRank p b ≤ originalRank p a := by
    have h := Prod.Lex.toLex_le_toLex'.mp (ha.2 b hb)
    exact Prod.Lex.toLex_le_toLex'.mpr ⟨h.1, fun e => Prod.Lex.monotone_fst _ _ (h.2 e)⟩
  refine ⟨ha.1, hmax, fun b hb h => ?_⟩
  have ht := le_antisymm h (hmax b hb)
  have eq := hid a ha.1 b hb (neg_injective (congrArg (fun z => (ofLex z).1) ht))
    (congrArg (fun z => (ofLex z).2) ht)
  rw [eq]

/-! ## Recovery and true-cost bounds -/

/-- Predicate asserting that candidate `i` attains the minimum true cost in `xs`. -/
def Optimal (p : Catalog) (xs : List ℕ) (i : ℕ) : Prop :=
  i ∈ xs ∧ ∀ a ∈ xs, (p i).truth ≤ (p a).truth

/-- Relative measurement noise bound `η ∈ [0, 1)` on all candidates in `xs`. -/
structure BoundedNoise (p : Catalog) (xs : List ℕ) (η : ℝ) : Prop where
  nonneg : 0 ≤ η
  small : η < 1
  bounds : ∀ a ∈ xs, (1 - η) * (p a).truth ≤ (p a).estimate ∧
    (p a).estimate ≤ (1 + η) * (p a).truth

/-- Predicate asserting that every candidate's confidence interval contains its true cost. -/
def Covered (p : Catalog) (xs : List ℕ) : Prop :=
  ∀ a ∈ xs, (p a).bounds.lower ≤ (p a).truth ∧ (p a).truth ≤ (p a).bounds.upper

/-- A finalist can never lose to a strictly worse key. -/
theorem frontier_key_le (hw : selectFrontier p r xs = some w) (hi : i ∈ frontier p r xs) :
    (p i).key ≤ (p w).key :=
  Prod.Lex.monotone_fst _ _ ((selectFrontier_iff.mp hw).2 i hi)

/-- A strict key leader wins outright. In particular this applies when the
entire pool is tied in truth and recovery places it on the frontier. -/
theorem select_of_best_key (hi : i ∈ frontier p r xs)
    (hk : ∀ a ∈ frontier p r xs, a ≠ i → (p a).key < (p i).key) :
    selectFrontier p r xs = some i := by
  refine selectFrontier_iff.mpr ⟨hi, fun a ha => ?_⟩
  by_cases he : a = i
  · rw [he]
  exact Prod.Lex.toLex_le_toLex.mpr (.inl (hk a ha he))

variable {η δ : ℝ}

/-- The extreme high reading at an optimum fits even against the extreme low
reading of any competitor. -/
theorem relative_recovery (hn : BoundedNoise p xs η) (hδ : 0 ≤ δ)
    (hbudget : 2 * η / (1 - η) ≤ δ) (hi : Optimal p xs i) :
    i ∈ frontier p (relative δ hδ) xs := by
  have hd := sub_pos.mpr hn.small
  have hscale : 1 + η ≤ (1 + δ) * (1 - η) := by
    linarith [(div_le_iff₀ hd).mp hbudget]
  refine mem_frontier.mpr ⟨hi.1, ?_⟩
  change (p i).estimate ≤ (1 + δ) * minimum (Candidate.estimate ∘ p) xs
  calc
    _ ≤ (1 + η) * (p i).truth := (hn.bounds i hi.1).2
    _ ≤ (1 + δ) * (1 - η) * (p i).truth :=
      mul_le_mul_of_nonneg_right hscale (p i).truth_pos.le
    _ ≤ _ := by
      rw [mul_assoc]
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      exact le_minimum (List.ne_nil_of_mem hi.1) fun a ha =>
        (mul_le_mul_of_nonneg_left (hi.2 a ha) hd.le).trans (hn.bounds a ha).1

theorem interval_recovery (hc : Covered p xs) (hi : Optimal p xs i) :
    i ∈ frontier p overlap xs := by
  refine mem_frontier.mpr ⟨hi.1, ?_⟩
  exact le_minimum (List.ne_nil_of_mem hi.1) fun a ha =>
    (hc i hi.1).1.trans ((hi.2 a ha).trans (hc a ha).2)

/-- No topology inversion against *any* true optimum, even when some slower
configuration with a still better key also qualifies. -/
theorem relative_no_inversion (hn : BoundedNoise p xs η) {hδ : 0 ≤ δ}
    (hbudget : 2 * η / (1 - η) ≤ δ) (hi : Optimal p xs i)
    (hw : selectFrontier p (relative δ hδ) xs = some w) : (p i).key ≤ (p w).key :=
  frontier_key_le hw (relative_recovery hn hδ hbudget hi)

theorem interval_no_inversion (hc : Covered p xs) (hi : Optimal p xs i)
    (hw : selectFrontier p overlap xs = some w) : (p i).key ≤ (p w).key :=
  frontier_key_le hw (interval_recovery hc hi)

/-- The bound holds for any nonnegative tolerance, including below the recovery threshold. -/
theorem relative_regret (hn : BoundedNoise p xs η) {hδ : 0 ≤ δ}
    (hw : selectFrontier p (relative δ hδ) xs = some w) :
    (p w).truth ≤ (1 + δ) * (1 + η) / (1 - η) * minimum (Candidate.truth ∘ p) xs := by
  obtain ⟨hw', hfit⟩ := mem_frontier.mp (selectFrontier_iff.mp hw).1
  obtain ⟨k, hk, he, _⟩ := minimum_spec (Candidate.truth ∘ p) (List.ne_nil_of_mem hw')
  rw [he, div_mul_eq_mul_div, le_div_iff₀ (sub_pos.mpr hn.small), mul_comm (p w).truth,
    mul_assoc]
  refine (hn.bounds w hw').1.trans (hfit.trans ?_)
  exact mul_le_mul_of_nonneg_left
    ((minimum_le (Candidate.estimate ∘ p) hk).trans (hn.bounds k hk).2) (by positivity)

/-- Width of candidate `c`'s uncertainty interval. -/
def width (c : Candidate) : ℝ := c.bounds.upper - c.bounds.lower

/-- Maximum uncertainty interval width across candidates in `xs`. -/
def maxWidth (p : Catalog) (xs : List ℕ) : ℝ := -minimum (fun a => -width (p a)) xs

private theorem width_le_max (hi : i ∈ xs) : width (p i) ≤ maxWidth p xs :=
  le_neg.mpr (minimum_le (fun a => -width (p a)) hi)

/-- First charge only the winner's own width. Replacing the minimum upper
endpoint by the true optimum costs at most one more width. -/
theorem interval_regret (hc : Covered p xs) (hw : selectFrontier p overlap xs = some w) :
    let u := minimum (overlap.anchor ∘ p) xs
    (p w).truth ≤ u + width (p w) ∧
    (p w).truth ≤ u + maxWidth p xs ∧
    (p w).truth ≤ minimum (Candidate.truth ∘ p) xs + 2 * maxWidth p xs := by
  intro u
  obtain ⟨hw', hfit⟩ := mem_frontier.mp (selectFrontier_iff.mp hw).1
  change (p w).bounds.lower ≤ u at hfit
  have h1 : (p w).truth ≤ u + width (p w) := by
    unfold width
    linarith [(hc w hw').2]
  have h2 := h1.trans (add_le_add_right (width_le_max (p := p) hw') u)
  refine ⟨h1, h2, ?_⟩
  obtain ⟨k, hk, he, _⟩ := minimum_spec (Candidate.truth ∘ p) (List.ne_nil_of_mem hw')
  have hu : u ≤ (p k).bounds.upper := minimum_le (overlap.anchor ∘ p) hk
  have hk' := width_le_max (p := p) hk
  unfold width at hk'
  rw [he, Function.comp_apply]
  linarith [(hc k hk).1]

/-! ## Sharpness on two-point instances -/

private theorem minimum_pair {f : ℕ → ℝ} (h : f 0 ≤ f 1) :
    minimum f [0, 1] = f 0 := by
  refine le_antisymm (minimum_le f (by simp)) (le_minimum (by simp) ?_)
  simp [h]

private theorem pair_winner (ha : r.anchor (p 0) ≤ r.anchor (p 1))
    (hf : r.test (p 1) ≤ r.limit (r.anchor (p 0))) (hk : (p 0).key < (p 1).key) :
    selectFrontier p r [0, 1] = some 1 := by
  apply select_of_best_key
  · rw [mem_frontier, minimum_pair (f := r.anchor ∘ p) ha]
    exact ⟨by simp, hf⟩
  intro a h ne
  have hm := (mem_frontier.mp h).1
  have : a = 0 := by simpa [ne] using hm
  exact this.symm ▸ hk

/-- Any smaller budget can exclude the best key even with two equal true times. -/
theorem recovery_threshold_tight (hη : 0 ≤ η) (hs : η < 1) (hδ : 0 ≤ δ)
    (hsmall : δ < 2 * η / (1 - η)) :
    ∃ q : Catalog, BoundedNoise q [0, 1] η ∧ (q 0).truth = (q 1).truth ∧
      (q 0).key < (q 1).key ∧ selectFrontier q (relative δ hδ) [0, 1] = some 0 := by
  have hd := sub_pos.mpr hs
  let a : Candidate := ⟨1 - η, hd, plannerKey 0 2 0 0 0, none, 1, one_pos⟩
  let b : Candidate := ⟨1 + η, by positivity, plannerKey 0 2 1 0 0, none, 1, one_pos⟩
  let q : Catalog := fun k => if k = 0 then a else b
  have hle : (q 0).estimate ≤ (q 1).estimate := show 1 - η ≤ 1 + η by linarith
  refine ⟨q, ⟨hη, hs, ?_⟩, rfl, ?_, ?_⟩
  · intro k hk
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl
    · change (1 - η) * 1 ≤ 1 - η ∧ 1 - η ≤ (1 + η) * 1
      constructor <;> linarith
    · change (1 - η) * 1 ≤ 1 + η ∧ 1 + η ≤ (1 + η) * 1
      constructor <;> linarith
  · change plannerKey 0 2 0 0 0 < plannerKey 0 2 1 0 0
    decide
  · have hm := minimum_pair (f := (relative δ hδ).anchor ∘ q) hle
    apply select_of_best_key
    · rw [mem_frontier, hm]
      exact ⟨by simp, (relative δ hδ).self (q 0)⟩
    intro k hk ne
    rw [mem_frontier, hm] at hk
    have he : k = 1 := by simpa [ne] using hk.1
    subst k
    have hfit : 1 + η ≤ (1 + δ) * (1 - η) := hk.2
    linarith [(lt_div_iff₀ hd).mp hsmall]

/-- No smaller relative factor works uniformly, even with two positive costs.
The optimum reads high, while the winner reads low exactly at the cutoff. -/
theorem relative_regret_tight (hη : 0 ≤ η) (hs : η < 1) (hδ : 0 ≤ δ) :
    ∃ q : Catalog, BoundedNoise q [0, 1] η ∧
      minimum (Candidate.truth ∘ q) [0, 1] = 1 ∧
      selectFrontier q (relative δ hδ) [0, 1] = some 1 ∧
      (q 1).truth = (1 + δ) * (1 + η) / (1 - η) := by
  let high := (1 + δ) * (1 + η)
  let t := high / (1 - η)
  have hd := sub_pos.mpr hs
  have hlo : 1 + η ≤ high := le_mul_of_one_le_left (by positivity) (by linarith)
  have ht : 1 ≤ t := (le_div_iff₀ hd).mpr (by linarith)
  have he : (1 - η) * t = high := mul_div_cancel₀ _ hd.ne'
  let a : Candidate := ⟨1 + η, by positivity, plannerKey 0 2 0 0 0, none, 1, one_pos⟩
  let b : Candidate := ⟨high, by unfold high; positivity, plannerKey 0 2 1 0 0,
    none, t, one_pos.trans_le ht⟩
  let q : Catalog := fun k => if k = 0 then a else b
  refine ⟨q, ⟨hη, hs, ?_⟩, minimum_pair (f := Candidate.truth ∘ q) ht,
    pair_winner (p := q) (r := relative δ hδ) hlo le_rfl ?_, rfl⟩
  · intro k hk
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl
    · change (1 - η) * 1 ≤ 1 + η ∧ 1 + η ≤ (1 + η) * 1
      constructor <;> linarith
    · change (1 - η) * t ≤ high ∧ high ≤ (1 + η) * t
      exact ⟨he.le, he.ge.trans (mul_le_mul_of_nonneg_right (by linarith) b.truth_pos.le)⟩
  · change plannerKey 0 2 0 0 0 < plannerKey 0 2 1 0 0
    decide

/-- Touching intervals [1, 1+d] and [1+d, 1+2d] saturate both additive bounds. -/
theorem interval_regret_tight {d : ℝ} (hd : 0 ≤ d) :
    ∃ q : Catalog, Covered q [0, 1] ∧ minimum (Candidate.truth ∘ q) [0, 1] = 1 ∧
      minimum (overlap.anchor ∘ q) [0, 1] = 1 + d ∧ maxWidth q [0, 1] = d ∧
      selectFrontier q overlap [0, 1] = some 1 ∧ (q 1).truth = 1 + 2 * d := by
  have h1 : 1 ≤ 1 + d := by linarith
  have h2 : 1 + d ≤ 1 + 2 * d := by linarith
  let a : Candidate := ⟨1, one_pos, plannerKey 0 2 0 0 0, some ⟨1, 1 + d, h1⟩, 1, one_pos⟩
  let b : Candidate := ⟨1 + 2 * d, by positivity, plannerKey 0 2 1 0 0,
    some ⟨1 + d, 1 + 2 * d, h2⟩, 1 + 2 * d, by positivity⟩
  let q : Catalog := fun k => if k = 0 then a else b
  refine ⟨q, ?_, minimum_pair (f := Candidate.truth ∘ q) (h1.trans h2),
    minimum_pair (f := overlap.anchor ∘ q) h2, ?_,
    pair_winner (p := q) (r := overlap) h2 le_rfl ?_, rfl⟩
  · intro k hk
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl
    · exact ⟨le_rfl, h1⟩
    · exact ⟨h2, le_rfl⟩
  · have hw : -width (q 0) ≤ -width (q 1) := by
      change -(1 + d - 1) ≤ -(1 + 2 * d - (1 + d))
      linarith
    rw [maxWidth, minimum_pair (f := fun k => -width (q k)) hw, neg_neg]
    change 1 + d - 1 = d
    ring
  · change plannerKey 0 2 0 0 0 < plannerKey 0 2 1 0 0
    decide

/-! ## Pruning across workload sizes -/

/-- Removing a dominated ID preserves both the first-pass minimum and the
winner. For intervals, dominance here explicitly compares *both* endpoints. -/
theorem prune_dominated (hi : i ∈ xs) (ha : r.anchor (p i) ≤ r.anchor (p j))
    (ht : r.test (p i) ≤ r.test (p j)) (hr : rank p j < rank p i) :
    selectFrontier p r (xs.filter (· != j)) = selectFrontier p r xs := by
  have hij : i ≠ j := fun h => hr.ne (congrArg (rank p) h.symm)
  let zs := xs.filter (· != j)
  have hz (a : ℕ) : a ∈ zs ↔ a ∈ xs ∧ a ≠ j := by simp [zs]
  have hi' := (hz i).mpr ⟨hi, hij⟩
  have hm : minimum (r.anchor ∘ p) zs = minimum (r.anchor ∘ p) xs := by
    apply le_antisymm
    · refine le_minimum (List.ne_nil_of_mem hi) fun a h => ?_
      by_cases e : a = j
      · subst a
        exact (minimum_le _ hi').trans ha
      exact minimum_le _ ((hz a).mpr ⟨h, e⟩)
    exact le_minimum (List.ne_nil_of_mem hi') fun a h => minimum_le _ ((hz a).mp h).1
  have hf (a : ℕ) : a ∈ frontier p r zs ↔ a ∈ frontier p r xs ∧ a ≠ j := by
    rw [mem_frontier, mem_frontier, hm, hz]
    exact and_right_comm
  obtain ⟨a, hw⟩ := selectFrontier_exists p r (List.ne_nil_of_mem hi)
  rw [hw]
  obtain ⟨hmem, hbest⟩ := selectFrontier_iff.mp hw
  have hne : a ≠ j := by
    intro e
    subst a
    exact hr.not_ge (hbest i (mem_frontier.mpr ⟨hi, ht.trans (mem_frontier.mp hmem).2⟩))
  exact selectFrontier_iff.mpr ⟨(hf a).mpr ⟨hmem, hne⟩, fun k hk => hbest k ((hf k).mp hk).1⟩

/-- Phase-decomposed request timing record (prefill, per-token decode, and tie-break key). -/
structure Phases where
  /-- Prefill phase time in seconds. -/
  prefill : ℝ
  /-- Per-token decode phase time in seconds. -/
  decode : ℝ
  /-- Secondary topological/hint preference key. -/
  key : Key

/-- Total request time for `n` generated tokens. -/
def Phases.request (a : Phases) (n : ℕ) : ℝ := a.prefill + n * a.decode

/-- Strict Pareto dominance across prefill time, decode time, and secondary key. -/
def Dominates (a b : Phases) : Prop :=
  a.prefill ≤ b.prefill ∧ a.decode ≤ b.decode ∧ b.key ≤ a.key ∧
    (a.prefill < b.prefill ∨ a.decode < b.decode ∨ b.key < a.key)

/-- Consistency relation linking a candidate's point estimate and key to a `Phases` model at `n` tokens. -/
def Phases.prices (a : Phases) (n : ℕ) (c : Candidate) : Prop :=
  c.estimate = a.request n ∧ c.key = a.key

/-- Every positive generation length preserves a strict advantage, possibly
only in the secondary key when the two affine time functions coincide. -/
theorem pareto_dominance {a b : Phases} (h : Dominates a b) {n : ℕ} (hn : 0 < n) :
    a.request n ≤ b.request n ∧ b.key ≤ a.key ∧
      (a.request n < b.request n ∨ b.key < a.key) := by
  obtain ⟨hp, hd, hk, hstrict⟩ := h
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hm := mul_le_mul_of_nonneg_left hd hn'.le
  refine ⟨add_le_add hp hm, hk, ?_⟩
  rcases hstrict with h | h | h
  · exact .inl (add_lt_add_of_lt_of_le h hm)
  · exact .inl (add_lt_add_of_le_of_lt hp (mul_lt_mul_of_pos_left h hn'))
  · exact .inr h

/-- If the dominating plan is feasible, the dominated plan cannot win, and its
deletion preserves the selected ID for every relative tolerance, including zero. -/
theorem pareto_prune {a b : Phases} (h : Dominates a b) {n : ℕ} (hn : 0 < n)
    (hi : i ∈ xs) (hai : a.prices n (p i)) (hbj : b.prices n (p j)) (hδ : 0 ≤ δ) :
    selectFrontier p (relative δ hδ) xs ≠ some j ∧
    selectFrontier p (relative δ hδ) (xs.filter (· != j)) =
      selectFrontier p (relative δ hδ) xs := by
  obtain ⟨ht, hk, hs⟩ := pareto_dominance h hn
  rw [← hai.1, ← hbj.1] at ht hs
  rw [← hai.2, ← hbj.2] at hk hs
  have hr : rank p j < rank p i := by
    refine Prod.Lex.toLex_lt_toLex'.mpr ⟨hk, fun he => ?_⟩
    exact Prod.Lex.toLex_lt_toLex.mpr (.inl (neg_lt_neg (hs.resolve_right (not_lt_of_ge he.ge))))
  have he := prune_dominated (r := relative δ hδ) hi ht ht hr
  refine ⟨?_, he⟩
  rw [← he]
  intro hw
  have hm := (mem_frontier.mp (selectFrontier_iff.mp hw).1).1
  simp at hm

end

end MLResearch.PlannerNoiseRobustSelectionAndDominance
