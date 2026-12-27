import KononectProofs.Trusted.Algebra

/-!
# KononectProofs.Trusted.Spec — Pinned Formal Specification of Kononect v14c Tracking Invariants

**TRUSTED COMPUTING BASE (AlphaProof Code §2.1 & §2.4):**
This file defines the mathematical contracts that Kononect's runtime pose extraction,
stateful closed-loop fusion, 2-bone analytical IK, anti-flip gate, and speed envelope
MUST satisfy on ALL inputs. It is pinned against `Trusted/Spec.pinned.lean` by
`gatekeeper.py` so no prover or optimization pass can silently weaken a guarantee.

Every historical empirical bug from prior iterations is captured both positively
(as an invariant proved for our runtime design) and negatively (as an explicit
`Mutant_*` counterexample specification disproved in `Proofs/Invariants.lean`!).
-/

namespace KononectProofs.Trusted

section Specs
variable {R : Type} [KReal R]

/-! ### 1. C1 Smoothstep & Slew-Rate Continuity (`kononect/depth_pose_extractor.py`) -/

/-- Exact Hermite C1 smoothstep matching `depth_pose_extractor.smoothstep01`. -/
def smoothstep01 (x : R) : R :=
  let t := rclamp x 0 1
  t * t * (rthree - rtwo * t)

/-- Exact slew-rate limiter matching `depth_pose_extractor._slew_step`. -/
def slewStep (cur tgt maxStep : R) : R :=
  let d := tgt - cur
  if maxStep < d then cur + maxStep
  else if d < -maxStep then cur - maxStep
  else tgt

/-- Convex blend between two candidate joint positions `pA` (e.g. RGB) and `pB` (e.g. v14c Depth). -/
def convexBlend (w pA pB : R) : R :=
  ((1 : R) - w) * pA + w * pB

/-- Spec 1A: `smoothstep01 x ∈ [0, 1]` for EVERY real input `x`. -/
def Spec_SmoothstepBounded : Prop :=
  ∀ x : R, (0 : R) ≤ smoothstep01 x ∧ smoothstep01 x ≤ (1 : R)

/-- Spec 1B: `|slewStep cur tgt s - cur| ≤ s` for EVERY `cur, tgt` whenever `s ≥ 0`. -/
def Spec_SlewStepLipschitz : Prop :=
  ∀ cur tgt maxStep : R, (0 : R) ≤ maxStep →
    rabs (slewStep cur tgt maxStep - cur) ≤ maxStep

/-- Spec 1C (Zero-Teleport Fusion Continuity):
    When fusion weight updates via `w1 = slewStep w0 wTgt maxStep`, mode-transition displacement
    for fixed `(pA, pB)` is strictly bounded by `maxStep * |pB - pA|`. -/
def Spec_BlendTransitionBounded : Prop :=
  ∀ w0 wTgt maxStep pA pB : R, (0 : R) ≤ maxStep →
    rabs (convexBlend (slewStep w0 wTgt maxStep) pA pB - convexBlend w0 pA pB)
      ≤ maxStep * rabs (pB - pA)

/-! ### 2. Anti-Flip Temporal Monotonicity (`kononect/skeleton_schema.py`) -/

/-- Monotone anti-flip selector: accepts L<->R swap ONLY when `dSwp + margin < dOrig`. -/
def antiFlipSelectDist (dOrig dSwp margin : R) : R :=
  if dSwp + margin < dOrig then dSwp else dOrig

/-- Spec 2: Anti-flip NEVER increases temporal distance to the previous valid pose (`out ≤ dOrig`). -/
def Spec_AntiFlipTemporalMonotonicity : Prop :=
  ∀ dOrig dSwp margin : R, (0 : R) ≤ margin →
    antiFlipSelectDist dOrig dSwp margin ≤ dOrig

/-! ### 3. Closed-Form 2-Bone Analytical Leg IK (`ValidReachablePoseGate._solve_2bone_leg_ik`) -/

/-- Exact closed-form 2-bone leg IK in the `(uDir, uFwd)` orthonormal sagittal frame:
    - `hip`: 3D hip joint position `H`
    - `uDir`: unit hip->ankle ray direction (`||uDir||² = 1`)
    - `uFwd`: orthogonal forward knee-bend pole (`||uFwd||² = 1`, `dot(uDir, uFwd) = 0`)
    - `lTh, lSh`: calibrated thigh & shin bone lengths (`> 0`)
    - `d`: clamped hip->ankle reach satisfying triangle inequality `|lTh - lSh| ≤ d ≤ lTh + lSh` -/
structure TwoBoneIKOut (R : Type) where
  knee  : Vec3 R
  ankle : Vec3 R

def solve2BoneLegIK (hip uDir uFwd : Vec3 R) (lTh lSh d : R) : TwoBoneIKOut R :=
  let a := (lTh * lTh - lSh * lSh + d * d) / (rtwo * d)
  let h := rsqrt (lTh * lTh - a * a)
  let kn := vadd hip (vadd (vscale a uDir) (vscale h uFwd))
  let an := vadd hip (vscale d uDir)
  ⟨kn, an⟩

/-- Spec 3A (0.00 mm Exact Thigh & Shin Bone-Length Closure):
    Both `||knee - hip||² = lTh²` and `||ankle - knee||² = lSh²` hold identically! -/
def Spec_TwoBoneIKExactLengths : Prop :=
  ∀ (hip uDir uFwd : Vec3 R) (lTh lSh d : R),
    vnormSq uDir = 1 →
    vnormSq uFwd = 1 →
    vdot uDir uFwd = 0 →
    (0 : R) < d →
    (let a := (lTh * lTh - lSh * lSh + d * d) / (rtwo * d); (0 : R) ≤ lTh * lTh - a * a) →
    let out := solve2BoneLegIK hip uDir uFwd lTh lSh d
    vnormSq (vsub out.knee hip) = lTh * lTh ∧
    vnormSq (vsub out.ankle out.knee) = lSh * lSh

/-- Spec 3B (Zero Forward Knee Hyperextension):
    Knee lies strictly in the non-negative forward half-space (`dot(knee - hip, uFwd) ≥ 0`)
    and shin bends strictly backward relative to the pole (`dot(ankle - knee, uFwd) ≤ 0`). -/
def Spec_TwoBoneIKNoKneeHyperextension : Prop :=
  ∀ (hip uDir uFwd : Vec3 R) (lTh lSh d : R),
    vnormSq uFwd = 1 →
    vdot uDir uFwd = 0 →
    let out := solve2BoneLegIK hip uDir uFwd lTh lSh d
    (0 : R) ≤ vdot (vsub out.knee hip) uFwd ∧
    vdot (vsub out.ankle out.knee) uFwd ≤ (0 : R)

/-! ### 4. Soft Rational Speed-Envelope Cap & Floor Non-Penetration -/

/-- Algebraic C1 speed-envelope cap: maps any raw speed `s ≥ 0` into `[0, vMax]` via
    `vKnee + vSpan * ((s - vKnee) / (vSpan + (s - vKnee)))` for `s > vKnee`.
    Exact algebraic analogue of `vKnee + vSpan * tanh((s - vKnee)/vSpan)` with `vKnee + vSpan = vMax`. -/
def speedEnvelopeCap (s vKnee vSpan : R) : R :=
  if s ≤ vKnee then s
  else vKnee + vSpan * ((s - vKnee) / (vSpan + (s - vKnee)))

/-- Spec 4A: For ANY raw spike speed `s ≥ 0` (even 1,000 m/s), output speed is strictly `≤ vKnee + vSpan`! -/
def Spec_SpeedEnvelopeBounded : Prop :=
  ∀ s vKnee vSpan : R, (0 : R) ≤ s → (0 : R) ≤ vKnee → (0 : R) < vSpan →
    (0 : R) ≤ speedEnvelopeCap s vKnee vSpan ∧
    speedEnvelopeCap s vKnee vSpan ≤ vKnee + vSpan

/-- Exact floor clearance clamp (`max(floorY, y)`). -/
def floorClampY (y floorY : R) : R := rmax floorY y

/-- Spec 4B: Floor clearance `floorClampY y floorY ≥ floorY` holds unconditionally. -/
def Spec_FloorNonPenetration : Prop :=
  ∀ y floorY : R, floorY ≤ floorClampY y floorY

/-! ### 5. Closed-Loop Stateful Contraction Stability (`v14c` Residual Gate `α ∈ [0, αMax]`, `αMax < 1`) -/

/-- Closed-loop stateful update `p_{t} = (1 - α) * pRaw + α * pPrev`. -/
def closedLoopUpdate (alpha pRaw pPrev : R) : R :=
  ((1 : R) - alpha) * pRaw + alpha * pPrev

/-- Spec 5 (Strict Perturbation Contraction — Zero Autoregressive Runaway Drift):
    If two trajectories share input `pRaw` with prior states `p1, p2`, the perturbation contracts by `alpha`! -/
def Spec_ClosedLoopContraction : Prop :=
  ∀ alpha pRaw p1 p2 : R, (0 : R) ≤ alpha → alpha ≤ (1 : R) →
    rabs (closedLoopUpdate alpha pRaw p1 - closedLoopUpdate alpha pRaw p2)
      = alpha * rabs (p1 - p2)

/-! ### 6. Historical Bug-Mutant Definitions (AlphaProof Code §6 — Strength Stress Tests!) -/

/-- Historical Bug Mutant 1 (`has_u6_kick_s` hard binary switch in v24):
    Instantaneously jumps `w` from `0` to `1` on a single noisy frame! -/
def mutantHardBinarySwitch (cond : Bool) : R := if cond then 1 else 0

/-- Historical Bug Mutant 2 (blind half-body unflip at `ch2 f=071` before Spec 2):
    Unconditionally returns `dSwp` without checking `dSwp + margin < dOrig`! -/
def mutantBlindHalfBodySwap (_dOrig dSwp : R) : R := dSwp

/-- Historical Bug Mutant 3 (unbounded autoregressive U6 depth drift `pred_d -> prev_d` with bias `+ε`):
    Adding constant drift `ε > 0` with feedback gain `1` accumulates unboundedly (`t0 + ε > t0`). -/
def mutantUnboundedDriftStep (zPrev eps : R) : R := zPrev + eps

/-! ### 7. Spec Amendment #1 — Foot & Ankle 6-DoF Geometric Invariants (`kononect/foot_6dof_engine.py`) -/

/-- Rigid anatomical foot sole triangle constructed in orthonormal foot frame `(fFwd, fLat, fUp)`. -/
structure RigidSoleOut (R : Type) where
  heel     : Vec3 R
  bigToe   : Vec3 R
  smallToe : Vec3 R

def buildRigidSoleTriangle (soleMid fFwd fLat : Vec3 R) (lHeel lToe lToeOut wIn wOut : R) : RigidSoleOut R :=
  let hl := vadd soleMid (vscale (-lHeel) fFwd)
  let bt := vadd soleMid (vadd (vscale lToe fFwd) (vscale (-wIn) fLat))
  let st := vadd soleMid (vadd (vscale lToeOut fFwd) (vscale wOut fLat))
  ⟨hl, bt, st⟩

/-- Spec 7A (Exact `0.00 mm` Rigid Foot Sole Closure — `badSole == 0.00%`):
    For ANY orthonormal `(fFwd, fLat)` foot frame, heel-to-big-toe length squared AND
    big-toe-to-small-toe spread squared equal exact positive anatomical constants! -/
def Spec_RigidSoleExactMetrics : Prop :=
  ∀ (soleMid fFwd fLat : Vec3 R) (lHeel lToe lToeOut wIn wOut : R),
    vnormSq fFwd = 1 →
    vnormSq fLat = 1 →
    vdot fFwd fLat = 0 →
    let out := buildRigidSoleTriangle soleMid fFwd fLat lHeel lToe lToeOut wIn wOut
    vnormSq (vsub out.bigToe out.heel) = (lToe + lHeel) * (lToe + lHeel) + wIn * wIn ∧
    vnormSq (vsub out.smallToe out.bigToe) = (lToeOut - lToe) * (lToeOut - lToe) + (wOut + wIn) * (wOut + wIn)

/-- Spec 7B (Ankle 3-DoF ROM Containment):
    Clamping any raw angle `a` into `[lo, hi]` (`lo ≤ hi`) strictly guarantees `lo ≤ out ≤ hi`. -/
def Spec_AnkleROMContainment : Prop :=
  ∀ (a lo hi : R), lo ≤ hi → lo ≤ rclamp a lo hi ∧ rclamp a lo hi ≤ hi

/-- Spec 7C (Orthogonal Dorsal Up Normal — Exact Gram-Schmidt SO(3) Orthogonality):
    Subtracting `dot(upRaw, fFwd) * fFwd` from `upRaw` yields an EXACT orthogonal dorsal vector (`dot = 0`)! -/
def gramSchmidtOrth (u f : Vec3 R) : Vec3 R :=
  vadd u (vscale (-(vdot u f)) f)

def Spec_FootFrameOrthogonality : Prop :=
  ∀ (u f : Vec3 R), vnormSq f = 1 → vdot (gramSchmidtOrth u f) f = (0 : R)

/-- Historical Bug Mutant 4 (circular `body_fwd` foot locking from Pass 63):
    Forcing predicted foot forward to equal `bodyFwd` fails on a turned-out foot orthogonal to `bodyFwd`! -/
def mutantCircularBodyFwdLock (bodyFwd _trueFoot : Vec3 R) : Vec3 R := bodyFwd

/-! ### 8. Spec Amendment #2 — SimpleDepthPose Neighbor-Consensus Plausibility (`kononect/simple_depth_pose.py`) -/

/-- Neighbor-consensus bone-length error arbitration (`fuse_proposals_neighbor_consensus`):
    rejects an RGB-D proposal exceeding `maxErr` whenever the neural proposal is within `maxErr`;
    otherwise convex-blends the two plausible proposals with `w ∈ [0, 1]`. -/
def neighborConsensusErr (w errNeu errSdp maxErr : R) : R :=
  if maxErr < errSdp ∧ errNeu ≤ maxErr then errNeu
  else convexBlend w errNeu errSdp

/-- Spec 8A (Neighbor-Consensus Plausible Bone-Error Preservation):
    For ANY `w ∈ [0, 1]` and ANY arbitrarily wild RGB-D outlier `errSdp`, if the neural proposal
    obeys `errNeu ≤ maxErr`, then `neighborConsensusErr w errNeu errSdp maxErr ≤ maxErr`! -/
def Spec_NeighborConsensusBounded : Prop :=
  ∀ (w errNeu errSdp maxErr : R),
    (0 : R) ≤ w → w ≤ (1 : R) → errNeu ≤ maxErr →
    neighborConsensusErr w errNeu errSdp maxErr ≤ maxErr

/-- Historical Bug Mutant 5 (unchecked RGB-D late fusion without bone-length outlier rejection):
    Blending an outlier `errSdp` with positive weight `w > 0` violates `≤ maxErr`! -/
def mutantUncheckedBlend (w errNeu errSdp : R) : R :=
  convexBlend w errNeu errSdp

/-! ### 9. Spec Amendment #3 — Multi-Hypothesis Envelope & Selective `SasMamba` Decay Contraction -/

/-- Spec 9A (Multi-Hypothesis Convex-Envelope Containment — `Kononect-v15.1` K=2 Head):
    For ANY `p ∈ [0, 1]` and hypotheses `h0, h1`, the selected pose never extrapolates outside `[min, max]`. -/
def Spec_MultiHypEnvelope : Prop :=
  ∀ (p h0 h1 : R), (0 : R) ≤ p → p ≤ (1 : R) →
    rmin h0 h1 ≤ convexBlend p h0 h1 ∧ convexBlend p h0 h1 ≤ rmax h0 h1

/-- Spec 9B (Selective `SasMamba` Bounded-Decay Contraction — `arXiv:2511.08872`):
    When input-dependent Mamba decay satisfies `0 ≤ a ≤ aMax`, recurrent state perturbation
    strictly contracts by `≤ aMax * |h1 - h2|` on every streaming frame! -/
def Spec_SelectiveMambaContraction : Prop :=
  ∀ (a aMax bVal h1 h2 : R), (0 : R) ≤ a → a ≤ aMax →
    rabs ((a * h1 + bVal) - (a * h2 + bVal)) ≤ aMax * rabs (h1 - h2)

end Specs
end KononectProofs.Trusted
