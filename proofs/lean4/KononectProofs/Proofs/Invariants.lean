import KononectProofs.Trusted.Algebra
import KononectProofs.Trusted.Spec

/-!
# KononectProofs.Proofs.Invariants — Machine-Checked Lean 4 Proofs (Zero `sorry`)

Untrusted proof module checked unconditionally by the Lean 4.37.1 kernel against
the pinned specification in `KononectProofs.Trusted.Spec`.

Includes:
  - Proofs of all 9 runtime safety, continuity, exact 2-bone IK, anti-flip,
    speed-envelope, floor-clearance, and closed-loop contraction invariants.
  - Non-vacuity witness theorems proving hypotheses are satisfiable (AlphaProof Code §2.1).
  - Machine-checked disproofs of all 3 historical empirical bugs (AlphaProof Code §6).
-/

namespace KononectProofs.Proofs

open KononectProofs
open KononectProofs.Trusted

section InvariantProofs
variable {R : Type} [KReal R]

/-! ### Helper Algebra Lemmas -/

private theorem r_sub_add_cancel (a b : R) : (a - b) + b = a := by
  rw [r_sub_eq_add_neg, r_add_assoc, r_add_left_neg, r_add_zero]

private theorem r_add_sub_cancel (a b : R) : (a + b) - a = b := by
  rw [r_sub_eq_add_neg, r_add_comm a b, r_add_assoc, r_add_right_neg, r_add_zero]

private theorem r_add_sub_cancel_right (a b : R) : (a + b) - b = a := by
  rw [r_sub_eq_add_neg, r_add_assoc, r_add_right_neg, r_add_zero]

private theorem r_sub_sub_self (a b : R) : (a - b) - a = -b := by
  rw [r_sub_eq_add_neg, r_sub_eq_add_neg, r_add_comm a (-b), r_add_assoc, r_add_right_neg, r_add_zero]

private theorem r_two_mul (a : R) : rtwo * a = a + a := by
  unfold rtwo; rw [r_right_distrib, r_one_mul]

private theorem r_three_eq : (rthree : R) = (1 : R) + (1 : R) + (1 : R) := rfl

private theorem r_sub_distrib_left (a b c : R) : a * (b - c) = a * b - a * c := by
  rw [r_sub_eq_add_neg, r_sub_eq_add_neg, r_left_distrib, r_mul_neg]

private theorem r_sub_distrib_right (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [r_sub_eq_add_neg, r_sub_eq_add_neg, r_right_distrib, r_neg_mul]

private theorem r_four_term_swap (a b c d : R) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [r_add_assoc a b (c + d), ← r_add_assoc b c d, r_add_comm b c, r_add_assoc c b d, ← r_add_assoc a c]

private theorem r_sq_sub (a b : R) : (a - b) * (a - b) = a * a - (rtwo * a) * b + b * b := by
  rw [r_sub_distrib_right, r_sub_distrib_left, r_sub_distrib_left, r_mul_comm b a]
  rw [r_two_mul, r_right_distrib]
  -- (a*a - a*b) - (a*b - b*b) = (a*a - (a*b + a*b)) + b*b
  rw [r_sub_eq_add_neg (a * a) (a * b), r_sub_eq_add_neg (a * b) (b * b),
      r_sub_eq_add_neg (a * a + -(a * b)), r_neg_add, r_neg_neg,
      r_sub_eq_add_neg (a * a) (a * b + a * b), r_neg_add]
  rw [r_add_assoc (a * a) (-(a * b)), ← r_add_assoc (-(a * b)) (-(a * b)) (b * b),
      ← r_add_assoc (a * a) (-(a * b) + -(a * b)) (b * b)]

/-! ### Proof 1A: Smoothstep Unit-Interval Bounds (`smoothstep01 x ∈ [0, 1]`) -/

theorem proof_SmoothstepBounded : Spec_SmoothstepBounded (R := R) := by
  intro x
  unfold smoothstep01
  dsimp only
  let t := rclamp x (0 : R) (1 : R)
  change (0 : R) ≤ t * t * (rthree - rtwo * t) ∧ t * t * (rthree - rtwo * t) ≤ (1 : R)
  have ht0 : (0 : R) ≤ t := r_lo_le_clamp r_zero_le_one
  have ht1 : t ≤ (1 : R) := r_clamp_le_hi x (0 : R) (1 : R)
  have h1mt : (0 : R) ≤ (1 : R) - t := r_sub_nonneg ht1
  have h2_ge0 : (0 : R) ≤ (rtwo : R) := r_le_of_lt r_zero_lt_two
  constructor
  · -- Lower bound: t*t ≥ 0 and 3 - 2*t = 1 + 2*(1 - t) ≥ 0
    have htsq : (0 : R) ≤ t * t := r_mul_nonneg ht0 ht0
    have h3m2t_eq : rthree - rtwo * t = (1 : R) + rtwo * ((1 : R) - t) := by
      unfold rthree
      rw [r_sub_distrib_left, r_mul_one, r_sub_eq_add_neg (rtwo + 1),
          r_sub_eq_add_neg rtwo, r_add_comm rtwo (1 : R), r_add_assoc (1 : R) rtwo (-(rtwo * t))]
    rw [h3m2t_eq]
    have hrhs : (0 : R) ≤ (1 : R) + rtwo * ((1 : R) - t) :=
      r_add_nonneg r_zero_le_one (r_mul_nonneg h2_ge0 h1mt)
    exact r_mul_nonneg htsq hrhs
  · -- Upper bound: 1 - t*t*(3 - 2*t) = (1 - t)*(1 - t)*(1 + 2*t) ≥ 0
    apply r_le_of_sub_nonneg
    have hfac_nonneg : (0 : R) ≤ ((1 : R) - t) * ((1 : R) - t) * ((1 : R) + rtwo * t) :=
      r_mul_nonneg (r_mul_nonneg h1mt h1mt)
        (r_add_nonneg r_zero_le_one (r_mul_nonneg h2_ge0 ht0))
    have hid : (1 : R) - t * t * (rthree - rtwo * t)
        = ((1 : R) - t) * ((1 : R) - t) * ((1 : R) + rtwo * t) := by
      -- Prove equality by showing both sides plus t*t*(3 - 2*t) equal 1, i.e., algebraic expansion:
      -- Expand RHS = (1 - 2t + t^2)*(1 + 2t) = 1 - 3t^2 + 2t^3 = 1 - t^2*(3 - 2t)
      have hsq1mt : ((1 : R) - t) * ((1 : R) - t) = (1 : R) - rtwo * t + t * t := by
        rw [r_sq_sub, r_mul_one, r_mul_one]
      rw [hsq1mt]
      -- Distribute ((1 - 2t) + t^2) * (1 + 2t)
      rw [r_right_distrib ((1 : R) - rtwo * t) (t * t) ((1 : R) + rtwo * t)]
      -- First term: (1 - 2t)*(1 + 2t) = 1 - (2t)*(2t) = 1 - 4*t^2
      have hdiffsq : ((1 : R) - rtwo * t) * ((1 : R) + rtwo * t) = (1 : R) - (rtwo * t) * (rtwo * t) := by
        rw [r_left_distrib, r_mul_one, r_sub_distrib_right, r_one_mul]
        rw [r_sub_eq_add_neg (1 : R) (rtwo * t), r_sub_eq_add_neg (rtwo * t),
            r_add_assoc (1 : R) (-(rtwo * t)), ← r_add_assoc (-(rtwo * t)) (rtwo * t),
            r_add_left_neg, r_zero_add, ← r_sub_eq_add_neg]
      rw [hdiffsq]
      -- Second term: t^2*(1 + 2t) = t^2 + t^2*(2t)
      rw [r_left_distrib (t * t) (1 : R) (rtwo * t), r_mul_one]
      -- Relate (2t)*(2t) = 4*t^2 = 3*t^2 + t^2
      have h2t2t : (rtwo * t) * (rtwo * t) = t * t * rthree + t * t := by
        have h4 : (rtwo * rtwo : R) = rthree + (1 : R) := by
          unfold rthree rtwo
          rw [r_left_distrib, r_mul_one, ← r_add_assoc]
        have hm : (rtwo * t) * (rtwo * t) = (t * t) * (rtwo * rtwo) := by
          rw [r_mul_assoc rtwo t (rtwo * t), ← r_mul_assoc t rtwo t, r_mul_comm t rtwo,
              r_mul_assoc rtwo t t, ← r_mul_assoc rtwo rtwo (t * t), r_mul_comm (rtwo * rtwo) (t * t)]
        rw [hm, h4, r_left_distrib, r_mul_one]
      rw [h2t2t]
      -- Simplify LHS: 1 - t^2*(3 - 2t) = 1 + (-(t^2*3) + t^2*(2t))
      rw [r_sub_distrib_left (t * t) rthree (rtwo * t),
          r_sub_eq_add_neg (1 : R), r_sub_eq_add_neg (t * t * rthree),
          r_neg_add, r_neg_neg]
      -- Simplify RHS: (1 - (t^2*3 + t^2)) + (t^2 + t^2*(2t)) = 1 + (-(t^2*3) + t^2*(2t))
      rw [r_sub_eq_add_neg (1 : R) (t * t * rthree + t * t), r_neg_add,
          r_add_assoc (1 : R), r_add_assoc (-(t * t * rthree)) (-(t * t)),
          ← r_add_assoc (-(t * t)) (t * t), r_add_left_neg, r_zero_add]
    rw [hid]
    exact hfac_nonneg

/-! ### Proof 1B: Slew-Rate Lipschitz Continuity (`|slewStep cur tgt s - cur| ≤ s`) -/

theorem proof_SlewStepLipschitz : Spec_SlewStepLipschitz (R := R) := by
  intro cur tgt maxStep hmax
  unfold slewStep
  dsimp only
  let d := tgt - cur
  change rabs ((if maxStep < d then cur + maxStep else if d < -maxStep then cur - maxStep else tgt) - cur) ≤ maxStep
  split
  · -- Branch 1: maxStep < d -> result is cur + maxStep
    rw [r_add_sub_cancel, r_abs_of_nonneg hmax]
    exact r_le_refl maxStep
  · rename_i hnot_hi
    split
    · -- Branch 2: d < -maxStep -> result is cur - maxStep
      rw [r_sub_sub_self, r_abs_of_nonpos (r_neg_nonpos_of_nonneg hmax), r_neg_neg]
      exact r_le_refl maxStep
    · -- Branch 3: -maxStep ≤ d ≤ maxStep -> result is tgt
      rename_i hnot_lo
      have hhi : d ≤ maxStep := by
        cases r_le_total d maxStep with
        | inl h => exact h
        | inr h =>
          by_cases heq : maxStep = d
          · rw [heq]; exact r_le_refl d
          · exact absurd (r_lt_of_le_of_ne h heq) hnot_hi
      have hlo : -maxStep ≤ d := by
        cases r_le_total (-maxStep) d with
        | inl h => exact h
        | inr h =>
          by_cases heq : d = -maxStep
          · rw [heq]; exact r_le_refl (-maxStep)
          · exact absurd (r_lt_of_le_of_ne h heq) hnot_lo
      exact (r_abs_le_iff).mpr ⟨hlo, hhi⟩

/-! ### Proof 1C: Zero-Teleport Fusion Continuity -/

theorem proof_BlendTransitionBounded : Spec_BlendTransitionBounded (R := R) := by
  intro w0 wTgt maxStep pA pB hmax
  let w1 := slewStep w0 wTgt maxStep
  change rabs (convexBlend w1 pA pB - convexBlend w0 pA pB) ≤ maxStep * rabs (pB - pA)
  have hdiff : convexBlend w1 pA pB - convexBlend w0 pA pB = (w1 - w0) * (pB - pA) := by
    unfold convexBlend
    -- ((1-w1)*pA + w1*pB) - ((1-w0)*pA + w0*pB) = (w1 - w0)*(pB - pA)
    rw [r_sub_distrib_right (1 : R) w1 pA, r_one_mul,
        r_sub_distrib_right (1 : R) w0 pA, r_one_mul,
        r_sub_distrib_right w1 w0 (pB - pA),
        r_sub_distrib_left w1 pB pA, r_sub_distrib_left w0 pB pA]
    -- Expand all subtractions to + neg and match
    rw [r_sub_eq_add_neg pA (w1 * pA), r_sub_eq_add_neg pA (w0 * pA),
        r_sub_eq_add_neg (pA + -(w1 * pA) + w1 * pB),
        r_neg_add (pA + -(w0 * pA)) (w0 * pB), r_neg_add pA (-(w0 * pA)), r_neg_neg]
    -- LHS = ((pA + -(w1*pA)) + w1*pB) + ((-pA + w0*pA) + -(w0*pB))
    -- Cancel pA and -pA:
    rw [r_four_term_swap (pA + -(w1 * pA)) (w1 * pB) (-pA + w0 * pA) (-(w0 * pB)),
        r_four_term_swap pA (-(w1 * pA)) (-pA) (w0 * pA),
        r_add_right_neg, r_zero_add]
    -- Now LHS = (-(w1*pA) + w0*pA) + (w1*pB + -(w0*pB))
    rw [r_sub_eq_add_neg (w1 * pB - w1 * pA), r_sub_eq_add_neg (w1 * pB),
        r_sub_eq_add_neg (w0 * pB), r_neg_add, r_neg_neg,
        r_four_term_swap (w1 * pB) (-(w1 * pA)) (-(w0 * pB)) (w0 * pA),
        r_add_comm (-(w1 * pA) + w0 * pA) (w1 * pB + -(w0 * pB))]
  rw [hdiff, r_abs_mul]
  have hslew : rabs (w1 - w0) ≤ maxStep := proof_SlewStepLipschitz w0 wTgt maxStep hmax
  exact r_mul_le_mul_of_nonneg_right hslew (r_abs_nonneg (pB - pA))

/-! ### Proof 2: Anti-Flip Temporal Monotonicity (`ch2 f=071` Bug Permanently Excluded!) -/

theorem proof_AntiFlipTemporalMonotonicity : Spec_AntiFlipTemporalMonotonicity (R := R) := by
  intro dOrig dSwp margin hmargin
  unfold antiFlipSelectDist
  split
  · rename_i hlt
    have h1 : dSwp ≤ dSwp + margin := by
      have h := r_add_le_add_left hmargin dSwp; rw [r_add_zero] at h; exact h
    exact r_le_trans h1 (r_le_of_lt hlt)
  · exact r_le_refl dOrig

/-! ### Proof 3A: Exact 2-Bone Analytical Leg IK Bone-Length Closure (`0.00 mm` Stretch!) -/

theorem proof_TwoBoneIKExactLengths : Spec_TwoBoneIKExactLengths (R := R) := by
  intro hip uDir uFwd lTh lSh d huDir huFwd horth hd hdisc
  unfold solve2BoneLegIK
  dsimp only at hdisc ⊢
  let a := (lTh * lTh - lSh * lSh + d * d) / (rtwo * d)
  let h := rsqrt (lTh * lTh - a * a)
  change vnormSq (vsub (vadd hip (vadd (vscale a uDir) (vscale h uFwd))) hip) = lTh * lTh ∧
    vnormSq (vsub (vadd hip (vscale d uDir)) (vadd hip (vadd (vscale a uDir) (vscale h uFwd)))) = lSh * lSh
  have hhsq : h * h = lTh * lTh - a * a := r_mul_self_sqrt hdisc
  have h2d_pos : (0 : R) < rtwo * d := r_mul_pos r_zero_lt_two hd
  have h2d_ne : rtwo * d ≠ 0 := r_ne_of_gt h2d_pos
  have h2da : (rtwo * d) * a = lTh * lTh - lSh * lSh + d * d := by
    rw [r_mul_comm (rtwo * d) a]
    exact r_div_mul_cancel h2d_ne
  constructor
  · -- Part 1: ||knee - hip||² = lTh²
    rw [vsub_add_cancel]
    have horth_ah : vdot (vscale a uDir) (vscale h uFwd) = 0 := by
      rw [vdot_scale_left, vdot_scale_right, horth, r_mul_zero, r_mul_zero]
    rw [vnormSq_add_orth horth_ah, vnormSq_scale, vnormSq_scale, huDir, huFwd,
        r_mul_one, r_mul_one, hhsq, r_add_comm (a * a), r_sub_add_cancel]
  · -- Part 2: ||ankle - knee||² = lSh²
    have hvec : vsub (vadd hip (vscale d uDir)) (vadd hip (vadd (vscale a uDir) (vscale h uFwd)))
        = vadd (vscale (d - a) uDir) (vscale (-h) uFwd) := by
      unfold vsub vadd vscale
      have hcomp : ∀ hp ud uf : R,
          (hp + d * ud) - (hp + (a * ud + h * uf)) = (d - a) * ud + (-h) * uf := fun hp ud uf => by
        rw [r_sub_eq_add_neg (hp + d * ud), r_neg_add, r_neg_add,
            r_four_term_swap hp (d * ud) (-hp) (-(a * ud) + -(h * uf)),
            r_add_right_neg, r_zero_add,
            ← r_add_assoc (d * ud) (-(a * ud)) (-(h * uf)),
            ← r_sub_eq_add_neg (d * ud) (a * ud),
            ← r_sub_distrib_right, ← r_neg_mul]
      simp only [hcomp]
    rw [hvec]
    have horth_sh : vdot (vscale (d - a) uDir) (vscale (-h) uFwd) = 0 := by
      rw [vdot_scale_left, vdot_scale_right, horth, r_mul_zero, r_mul_zero]
    rw [vnormSq_add_orth horth_sh, vnormSq_scale, vnormSq_scale, huDir, huFwd,
        r_mul_one, r_mul_one, r_neg_mul_neg, hhsq, r_sq_sub, h2da]
    -- ((d*d - (lTh^2 - lSh^2 + d^2)) + a*a) + (lTh^2 - a*a) = lSh^2
    rw [r_add_assoc (d * d - (lTh * lTh - lSh * lSh + d * d)) (a * a),
        r_add_comm (a * a) (lTh * lTh - a * a), r_sub_add_cancel]
    rw [r_sub_eq_add_neg (d * d), r_neg_add (lTh * lTh - lSh * lSh) (d * d),
        r_sub_eq_add_neg (lTh * lTh) (lSh * lSh), r_neg_add, r_neg_neg]
    -- (d*d + (-(lTh^2) + lSh^2 + -(d*d))) + lTh^2 = lSh^2
    rw [r_add_comm (-(lTh * lTh) + lSh * lSh) (-(d * d)),
        ← r_add_assoc (d * d) (-(d * d)), r_add_right_neg, r_zero_add,
        r_add_comm (-(lTh * lTh)) (lSh * lSh), r_add_assoc, r_add_left_neg, r_add_zero]

/-! ### Proof 3B: Zero Forward Knee Hyperextension (`dot(K-H, uFwd) ≥ 0`, `dot(A-K, uFwd) ≤ 0`) -/

theorem proof_TwoBoneIKNoKneeHyperextension : Spec_TwoBoneIKNoKneeHyperextension (R := R) := by
  intro hip uDir uFwd lTh lSh d huFwd horth
  unfold solve2BoneLegIK
  dsimp only
  let a := (lTh * lTh - lSh * lSh + d * d) / (rtwo * d)
  let h := rsqrt (lTh * lTh - a * a)
  change (0 : R) ≤ vdot (vsub (vadd hip (vadd (vscale a uDir) (vscale h uFwd))) hip) uFwd ∧
    vdot (vsub (vadd hip (vscale d uDir)) (vadd hip (vadd (vscale a uDir) (vscale h uFwd)))) uFwd ≤ (0 : R)
  have hh0 : (0 : R) ≤ h := r_sqrt_nonneg _
  constructor
  · rw [vsub_add_cancel, vdot_add_left, vdot_scale_left, vdot_scale_left, horth, r_mul_zero, r_zero_add]
    have h1 : vdot uFwd uFwd = 1 := huFwd
    rw [h1, r_mul_one]; exact hh0
  · have hvec : vsub (vadd hip (vscale d uDir)) (vadd hip (vadd (vscale a uDir) (vscale h uFwd)))
        = vadd (vscale (d - a) uDir) (vscale (-h) uFwd) := by
      unfold vsub vadd vscale
      have hcomp : ∀ hp ud uf : R,
          (hp + d * ud) - (hp + (a * ud + h * uf)) = (d - a) * ud + (-h) * uf := fun hp ud uf => by
        rw [r_sub_eq_add_neg (hp + d * ud), r_neg_add, r_neg_add,
            r_four_term_swap hp (d * ud) (-hp) (-(a * ud) + -(h * uf)),
            r_add_right_neg, r_zero_add,
            ← r_add_assoc (d * ud) (-(a * ud)) (-(h * uf)),
            ← r_sub_eq_add_neg (d * ud) (a * ud),
            ← r_sub_distrib_right, ← r_neg_mul]
      simp only [hcomp]
    rw [hvec, vdot_add_left, vdot_scale_left, vdot_scale_left, horth, r_mul_zero, r_zero_add]
    have h1 : vdot uFwd uFwd = 1 := huFwd
    rw [h1, r_mul_one]
    exact r_neg_nonpos_of_nonneg hh0

/-! ### Proof 4A & 4B: Soft Speed-Envelope Bound & Floor Non-Penetration -/

theorem proof_SpeedEnvelopeBounded : Spec_SpeedEnvelopeBounded (R := R) := by
  intro s vKnee vSpan hs hvk hvs
  unfold speedEnvelopeCap
  split
  · rename_i hle
    have hvle : vKnee ≤ vKnee + vSpan := by
      have h := r_add_le_add_left (r_le_of_lt hvs) vKnee; rw [r_add_zero] at h; exact h
    exact ⟨hs, r_le_trans hle hvle⟩
  · rename_i hnotle
    have hgt : vKnee < s := r_lt_of_not_le hnotle
    let e := s - vKnee
    change (0 : R) ≤ vKnee + vSpan * (e / (vSpan + e)) ∧
      vKnee + vSpan * (e / (vSpan + e)) ≤ vKnee + vSpan
    have he_nonneg : (0 : R) ≤ e := r_sub_nonneg (r_le_of_lt hgt)
    have hden_pos : (0 : R) < vSpan + e := by
      have hle : vSpan ≤ vSpan + e := by
        have h := r_add_le_add_left he_nonneg vSpan; rw [r_add_zero] at h; exact h
      apply r_lt_of_le_of_ne (r_le_trans (r_le_of_lt hvs) hle)
      intro h0; rw [← h0] at hle; exact r_not_le_of_lt hvs hle
    have hden_ne : vSpan + e ≠ 0 := r_ne_of_gt hden_pos
    have hfrac_nonneg : (0 : R) ≤ e / (vSpan + e) := r_div_nonneg he_nonneg (r_le_of_lt hden_pos)
    have he_le_den : e ≤ vSpan + e := by
      have h := r_add_le_add_right (r_le_of_lt hvs) e; rw [r_zero_add] at h; exact h
    have hfrac_le1 : e / (vSpan + e) ≤ (1 : R) := by
      have h1 := r_div_le_div_of_nonneg_right he_le_den (r_le_of_lt hden_pos)
      rw [r_div_eq_mul_inv (vSpan + e) (vSpan + e), r_mul_inv_cancel hden_ne] at h1
      exact h1
    constructor
    · exact r_add_nonneg hvk (r_mul_nonneg (r_le_of_lt hvs) hfrac_nonneg)
    · have hm : vSpan * (e / (vSpan + e)) ≤ vSpan := by
        have h := r_mul_le_mul_of_nonneg_left hfrac_le1 (r_le_of_lt hvs)
        rw [r_mul_one] at h; exact h
      exact r_add_le_add_left hm vKnee

theorem proof_FloorNonPenetration : Spec_FloorNonPenetration (R := R) := by
  intro y floorY
  exact r_le_rmax_left floorY y

/-! ### Proof 5: Closed-Loop Stateful Contraction Stability -/

theorem proof_ClosedLoopContraction : Spec_ClosedLoopContraction (R := R) := by
  intro alpha pRaw p1 p2 ha0 _ha1
  unfold closedLoopUpdate
  have hdiff : (((1 : R) - alpha) * pRaw + alpha * p1) - (((1 : R) - alpha) * pRaw + alpha * p2)
      = alpha * (p1 - p2) := by
    rw [r_sub_eq_add_neg, r_neg_add,
        r_four_term_swap (((1 : R) - alpha) * pRaw) (alpha * p1) (-(((1 : R) - alpha) * pRaw)) (-(alpha * p2)),
        r_add_right_neg, r_zero_add, ← r_sub_eq_add_neg, ← r_sub_distrib_left]
  rw [hdiff, r_abs_mul, r_abs_of_nonneg ha0]

/-! ### Non-Vacuity Witness (AlphaProof Code §2.1 — Proves `Spec_TwoBoneIKExactLengths` Is Satisfiable!) -/

theorem witness_TwoBoneIK_nonvacuous :
    ∃ (hip uDir uFwd : Vec3 R) (lTh lSh d : R),
      vnormSq uDir = 1 ∧
      vnormSq uFwd = 1 ∧
      vdot uDir uFwd = 0 ∧
      (0 : R) < d ∧
      (let a := (lTh * lTh - lSh * lSh + d * d) / (rtwo * d); (0 : R) ≤ lTh * lTh - a * a) := by
  refine ⟨⟨0, 0, 0⟩, ⟨0, -1, 0⟩, ⟨0, 0, -1⟩, 1, 1, 1, ?_, ?_, ?_, r_zero_lt_one, ?_⟩
  · unfold vnormSq vdot; rw [r_zero_mul, r_neg_mul_neg, r_one_mul, r_zero_add, r_add_zero]
  · unfold vnormSq vdot; rw [r_zero_mul, r_neg_mul_neg, r_one_mul, r_zero_add, r_zero_add]
  · unfold vdot; rw [r_zero_mul, r_mul_zero, r_zero_mul, r_add_zero, r_add_zero]
  · -- a = (1 - 1 + 1) / (2 * 1) = 1 / 2 -> 1 - (1/2)^2 ≥ 0
    have h2pos : (0 : R) < rtwo := r_zero_lt_two
    have h2ne : (rtwo : R) ≠ 0 := r_ne_of_gt h2pos
    have ha_eq : ((1 : R) * 1 - 1 * 1 + 1 * 1) / (rtwo * 1) = (1 : R) / rtwo := by
      rw [r_one_mul, r_sub_self, r_zero_add, r_mul_one]
    rw [ha_eq, r_one_mul]
    have hhalf_le1 : (1 : R) / rtwo ≤ (1 : R) := by
      have h1le2 : (1 : R) ≤ rtwo := by
        unfold rtwo; have h := r_add_le_add_left r_zero_le_one (1 : R); rw [r_add_zero] at h; exact h
      have h := r_div_le_div_of_nonneg_right h1le2 (r_le_of_lt h2pos)
      rw [r_div_eq_mul_inv rtwo rtwo, r_mul_inv_cancel h2ne] at h; exact h
    have hhalf_nonneg : (0 : R) ≤ (1 : R) / rtwo := r_div_nonneg r_zero_le_one (r_le_of_lt h2pos)
    have hsq_le1 : ((1 : R) / rtwo) * ((1 : R) / rtwo) ≤ (1 : R) := by
      have h1 := r_mul_le_mul_of_nonneg_left hhalf_le1 hhalf_nonneg
      rw [r_mul_one] at h1
      exact r_le_trans h1 hhalf_le1
    exact r_sub_nonneg hsq_le1

/-! ### Historical Bug-Mutant Disproofs (AlphaProof Code §6 — Proves Specs Are Strong Enough!) -/

/-- Disproof 1: Hard binary kick/mode switch (`has_u6_kick_s` in v24) FAILS Lipschitz slew continuity! -/
theorem disproof_Mutant1_HardBinarySwitch :
    ¬ (∀ maxStep : R, (0 : R) < maxStep → maxStep < (1 : R) →
        rabs (mutantHardBinarySwitch (R := R) true - mutantHardBinarySwitch (R := R) false) ≤ maxStep) := by
  intro hall
  have h2pos : (0 : R) < rtwo := r_zero_lt_two
  have hhalf_pos : (0 : R) < (1 : R) / rtwo := r_div_pos r_zero_lt_one h2pos
  have hhalf_lt1 : (1 : R) / rtwo < (1 : R) := by
    have h1lt2 : (1 : R) < rtwo := by
      unfold rtwo
      have hle : (1 : R) ≤ (1 : R) + (1 : R) := by
        have h := r_add_le_add_left r_zero_le_one (1 : R); rw [r_add_zero] at h; exact h
      apply r_lt_of_le_of_ne hle
      intro hEq
      have hc : (1 : R) + 0 = (1 : R) + 1 := by rw [r_add_zero]; exact hEq
      exact r_zero_ne_one (r_add_left_cancel hc)
    have hne : (1 : R) / rtwo ≠ (1 : R) := by
      intro heq
      have h2 := congrArg (fun z => z * rtwo) heq
      rw [r_div_mul_cancel (r_ne_of_gt h2pos), r_one_mul] at h2
      exact r_ne_of_lt h1lt2 h2
    have hle : (1 : R) / rtwo ≤ (1 : R) := by
      have h := r_div_le_div_of_nonneg_right (r_le_of_lt h1lt2) (r_le_of_lt h2pos)
      rw [r_div_eq_mul_inv rtwo rtwo, r_mul_inv_cancel (r_ne_of_gt h2pos)] at h; exact h
    exact r_lt_of_le_of_ne hle hne
  have hbad := hall ((1 : R) / rtwo) hhalf_pos hhalf_lt1
  have hmut : mutantHardBinarySwitch (R := R) true - mutantHardBinarySwitch (R := R) false = (1 : R) := by
    unfold mutantHardBinarySwitch
    simp only [↓reduceIte, Bool.false_eq_true, r_sub_eq_add_neg, r_neg_zero, r_add_zero]
  rw [hmut, r_abs_of_nonneg r_zero_le_one] at hbad
  exact r_not_le_of_lt hhalf_lt1 hbad

/-- Disproof 2: Blind half-body swap (`ch2 f=071` before Spec 2) FAILS temporal monotonicity! -/
theorem disproof_Mutant2_BlindHalfBodySwap :
    ¬ (∀ dOrig dSwp : R, mutantBlindHalfBodySwap dOrig dSwp ≤ dOrig) := by
  intro hall
  have hbad := hall (0 : R) (1 : R)
  unfold mutantBlindHalfBodySwap at hbad
  exact r_not_le_of_lt r_zero_lt_one hbad

/-- Disproof 3: Unbounded autoregressive U6 depth feedback (`pred_d -> prev_d`) FAILS drift-freedom! -/
theorem disproof_Mutant3_UnboundedDrift :
    ¬ (∀ zPrev eps : R, (0 : R) < eps → mutantUnboundedDriftStep zPrev eps ≤ zPrev) := by
  intro hall
  have hbad := hall (0 : R) (1 : R) r_zero_lt_one
  unfold mutantUnboundedDriftStep at hbad
  rw [r_zero_add] at hbad
  exact r_not_le_of_lt r_zero_lt_one hbad

/-! ### Spec Amendment #1 Proofs — Foot & Ankle 6-DoF Geometric Invariants (Spec 7) -/

/-- Proof 7A: Exact `0.00 mm` Rigid Foot Sole Triangle Closure (`badSole == 0.00%`). -/
theorem proof_RigidSoleExactMetrics : Spec_RigidSoleExactMetrics (R := R) := by
  intro soleMid fFwd fLat lHeel lToe lToeOut wIn wOut hfFwd hfLat horth
  unfold buildRigidSoleTriangle
  dsimp only
  constructor
  · -- Part 1: ||bigToe - heel||² = (lToe + lHeel)² + wIn²
    have hvec1 : vsub (vadd soleMid (vadd (vscale lToe fFwd) (vscale (-wIn) fLat)))
                      (vadd soleMid (vscale (-lHeel) fFwd))
        = vadd (vscale (lToe + lHeel) fFwd) (vscale (-wIn) fLat) := by
      unfold vsub vadd vscale
      have hcomp : ∀ sm f l : R,
          (sm + (lToe * f + (-wIn) * l)) - (sm + (-lHeel) * f)
            = (lToe + lHeel) * f + (-wIn) * l := fun sm f l => by
        rw [r_sub_eq_add_neg (sm + (lToe * f + (-wIn) * l)), r_neg_add sm,
            r_four_term_swap sm (lToe * f + (-wIn) * l) (-sm) (-((-lHeel) * f)),
            r_add_right_neg, r_zero_add, r_neg_mul lHeel f, r_neg_neg,
            r_add_comm (lToe * f) ((-wIn) * l), r_add_assoc ((-wIn) * l) (lToe * f) (lHeel * f),
            r_add_comm ((-wIn) * l) (lToe * f + lHeel * f), ← r_right_distrib]
      simp only [hcomp]
    rw [hvec1]
    have horth1 : vdot (vscale (lToe + lHeel) fFwd) (vscale (-wIn) fLat) = 0 := by
      rw [vdot_scale_left, vdot_scale_right, horth, r_mul_zero, r_mul_zero]
    rw [vnormSq_add_orth horth1, vnormSq_scale, vnormSq_scale, hfFwd, hfLat,
        r_mul_one, r_mul_one, r_neg_mul_neg]
  · -- Part 2: ||smallToe - bigToe||² = (lToeOut - lToe)² + (wOut + wIn)²
    have hvec2 : vsub (vadd soleMid (vadd (vscale lToeOut fFwd) (vscale wOut fLat)))
                      (vadd soleMid (vadd (vscale lToe fFwd) (vscale (-wIn) fLat)))
        = vadd (vscale (lToeOut - lToe) fFwd) (vscale (wOut + wIn) fLat) := by
      unfold vsub vadd vscale
      have hcomp : ∀ sm f l : R,
          (sm + (lToeOut * f + wOut * l)) - (sm + (lToe * f + (-wIn) * l))
            = (lToeOut - lToe) * f + (wOut + wIn) * l := fun sm f l => by
        rw [r_sub_eq_add_neg (sm + (lToeOut * f + wOut * l)), r_neg_add sm,
            r_four_term_swap sm (lToeOut * f + wOut * l) (-sm) (-(lToe * f + (-wIn) * l)),
            r_add_right_neg, r_zero_add, r_neg_add (lToe * f) ((-wIn) * l),
            r_neg_mul wIn l, r_neg_neg,
            r_four_term_swap (lToeOut * f) (wOut * l) (-(lToe * f)) (wIn * l),
            ← r_sub_eq_add_neg (lToeOut * f) (lToe * f),
            ← r_sub_distrib_right, ← r_right_distrib]
      simp only [hcomp]
    rw [hvec2]
    have horth2 : vdot (vscale (lToeOut - lToe) fFwd) (vscale (wOut + wIn) fLat) = 0 := by
      rw [vdot_scale_left, vdot_scale_right, horth, r_mul_zero, r_mul_zero]
    rw [vnormSq_add_orth horth2, vnormSq_scale, vnormSq_scale, hfFwd, hfLat,
        r_mul_one, r_mul_one]

/-- Proof 7B: Ankle 3-DoF ROM Containment (`lo ≤ rclamp a lo hi ≤ hi`). -/
theorem proof_AnkleROMContainment : Spec_AnkleROMContainment (R := R) := by
  intro a lo hi hle
  exact ⟨r_lo_le_clamp hle, r_clamp_le_hi a lo hi⟩

/-- Proof 7C: Exact Gram-Schmidt SO(3) Dorsal Normal Orthogonality (`dot(orth(u, f), f) = 0`). -/
theorem proof_FootFrameOrthogonality : Spec_FootFrameOrthogonality (R := R) := by
  intro u f hf
  unfold gramSchmidtOrth
  rw [vdot_add_left, vdot_scale_left]
  have h1 : vdot f f = 1 := hf
  rw [h1, r_mul_one, r_add_right_neg]

/-- Disproof 4: Circular `body_fwd` foot locking (Pass 63 bug) FAILS on a turned-out foot! -/
theorem disproof_Mutant4_CircularBodyFwdLock :
    ¬ (∀ bodyFwd trueFoot : Vec3 R,
        vnormSq bodyFwd = 1 → vnormSq trueFoot = 1 →
        vdot (mutantCircularBodyFwdLock bodyFwd trueFoot) trueFoot = (1 : R)) := by
  intro hall
  have hbf : vnormSq (⟨0, 0, -1⟩ : Vec3 R) = 1 := by
    unfold vnormSq vdot; rw [r_zero_mul, r_neg_mul_neg, r_one_mul, r_zero_add, r_zero_add]
  have htf : vnormSq (⟨1, 0, 0⟩ : Vec3 R) = 1 := by
    unfold vnormSq vdot; rw [r_one_mul, r_zero_mul, r_add_zero, r_add_zero]
  have hbad := hall ⟨0, 0, -1⟩ ⟨1, 0, 0⟩ hbf htf
  unfold mutantCircularBodyFwdLock vdot at hbad
  rw [r_zero_mul, r_zero_mul, r_mul_zero, r_add_zero, r_add_zero] at hbad
  exact r_zero_ne_one hbad

/-! ### Spec Amendment #2 Proofs — SimpleDepthPose Neighbor-Consensus Plausibility (Spec 8) -/

/-- Proof 8A: SimpleDepthPose neighbor consensus strictly preserves `≤ maxErr` against ANY outlier `errSdp`! -/
theorem proof_NeighborConsensusBounded : Spec_NeighborConsensusBounded (R := R) := by
  intro w errNeu errSdp maxErr hw0 hw1 hneu
  unfold neighborConsensusErr
  split
  · exact hneu
  · rename_i hnot
    have hsdp : errSdp ≤ maxErr := by
      cases r_le_total errSdp maxErr with
      | inl h => exact h
      | inr h =>
        by_cases heq : maxErr = errSdp
        · rw [heq]; exact r_le_refl errSdp
        · exact absurd ⟨r_lt_of_le_of_ne h heq, hneu⟩ hnot
    unfold convexBlend
    have h1mw : (0 : R) ≤ (1 : R) - w := r_sub_nonneg hw1
    have h1 : ((1 : R) - w) * errNeu ≤ ((1 : R) - w) * maxErr :=
      r_mul_le_mul_of_nonneg_left hneu h1mw
    have h2 : w * errSdp ≤ w * maxErr :=
      r_mul_le_mul_of_nonneg_left hsdp hw0
    have hsum := r_add_le_add h1 h2
    have hid : ((1 : R) - w) * maxErr + w * maxErr = maxErr := by
      rw [← r_right_distrib, r_sub_add_cancel, r_one_mul]
    rw [hid] at hsum
    exact hsum

/-- Disproof 5: Unchecked RGB-D late-fusion blending (without bone-length outlier rejection) FAILS `≤ maxErr`! -/
theorem disproof_Mutant5_UncheckedBlendOutlier :
    ¬ (∀ w errNeu errSdp maxErr : R,
        (0 : R) < w → w ≤ (1 : R) → errNeu ≤ maxErr →
        mutantUncheckedBlend w errNeu errSdp ≤ maxErr) := by
  intro hall
  have hbad := hall (1 : R) (0 : R) rtwo (1 : R) r_zero_lt_one (r_le_refl (1 : R)) r_zero_le_one
  unfold mutantUncheckedBlend convexBlend at hbad
  rw [r_sub_self, r_zero_mul, r_zero_add, r_one_mul] at hbad
  have h1lt2 : (1 : R) < rtwo := by
    unfold rtwo
    have hle : (1 : R) ≤ (1 : R) + (1 : R) := by
      have h := r_add_le_add_left r_zero_le_one (1 : R); rw [r_add_zero] at h; exact h
    apply r_lt_of_le_of_ne hle
    intro hEq
    have hc : (1 : R) + 0 = (1 : R) + 1 := by rw [r_add_zero]; exact hEq
    exact r_zero_ne_one (r_add_left_cancel hc)
  exact r_not_le_of_lt h1lt2 hbad

/-! ### Spec Amendment #3 Proofs — Multi-Hypothesis Envelope & Selective `SasMamba` Contraction (Spec 9) -/

/-- Proof 9A: K=2 Multi-Hypothesis convex blend stays strictly inside `[rmin h0 h1, rmax h0 h1]`. -/
theorem proof_MultiHypEnvelope : Spec_MultiHypEnvelope (R := R) := by
  intro p h0 h1 hp0 hp1
  unfold convexBlend
  have h1mp : (0 : R) ≤ (1 : R) - p := r_sub_nonneg hp1
  have hmin0 : rmin h0 h1 ≤ h0 := r_rmin_le_left h0 h1
  have hmin1 : rmin h0 h1 ≤ h1 := r_rmin_le_right h0 h1
  have hmax0 : h0 ≤ rmax h0 h1 := r_le_rmax_left h0 h1
  have hmax1 : h1 ≤ rmax h0 h1 := r_le_rmax_right h0 h1
  constructor
  · have ha := r_mul_le_mul_of_nonneg_left hmin0 h1mp
    have hb := r_mul_le_mul_of_nonneg_left hmin1 hp0
    have hs := r_add_le_add ha hb
    have hid : ((1 : R) - p) * rmin h0 h1 + p * rmin h0 h1 = rmin h0 h1 := by
      rw [← r_right_distrib, r_sub_add_cancel, r_one_mul]
    rw [hid] at hs; exact hs
  · have ha := r_mul_le_mul_of_nonneg_left hmax0 h1mp
    have hb := r_mul_le_mul_of_nonneg_left hmax1 hp0
    have hs := r_add_le_add ha hb
    have hid : ((1 : R) - p) * rmax h0 h1 + p * rmax h0 h1 = rmax h0 h1 := by
      rw [← r_right_distrib, r_sub_add_cancel, r_one_mul]
    rw [hid] at hs; exact hs

/-- Proof 9B: Selective `SasMamba` state update strictly contracts perturbations by `≤ aMax`. -/
theorem proof_SelectiveMambaContraction : Spec_SelectiveMambaContraction (R := R) := by
  intro a aMax bVal h1 h2 ha0 haMax
  have hdiff : (a * h1 + bVal) - (a * h2 + bVal) = a * (h1 - h2) := by
    rw [r_sub_eq_add_neg, r_neg_add,
        r_four_term_swap (a * h1) bVal (-(a * h2)) (-bVal),
        r_add_right_neg, r_add_zero, ← r_sub_eq_add_neg, ← r_sub_distrib_left]
  rw [hdiff, r_abs_mul, r_abs_of_nonneg ha0]
  exact r_mul_le_mul_of_nonneg_right haMax (r_abs_nonneg (h1 - h2))

end InvariantProofs
end KononectProofs.Proofs
