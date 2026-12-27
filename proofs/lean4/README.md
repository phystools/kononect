# Kononect Formal Verification Suite (AlphaProof-Code Methodology)

Machine-checked Lean 4.37.1 formal verification suite for `phystools/kononect`, modeled directly on Google DeepMind's **AlphaProof Code** (*Verifying Signal's Security at the Machine-Code Level*, Chaudhuri et al., 2026 — https://google-deepmind.github.io/code-verification/).

## Why Formal Specifications Instead of Empirical Whack-a-Mole?

Every major single-frame jitter explosion we previously hunted across 1,050 real Kinect frames came from an **unverified invariant breach**:
1. **1,046 mm alternating kick-cloud snap (`ch7 f=104..108`, `ch2 f=108..111`):** An unslewed binary switch (`has_u6_kick_s`) violated **Spec 1B/1C (Slew-Rate Lipschitz Continuity)**.
2. **195.9 mm single-frame leg swap (`ch2 f=071`):** Half-body anti-flip swapped legs without checking `d_swp + margin < d_orig`, violating **Spec 2 (Anti-Flip Temporal Monotonicity)**.
3. **51,360-px U6 foreground explosion (`ch1/ch2/ch7`):** Feeding neural `pred_d` back into raw sensor holes (`self._prev_d`) had gain `1` + positive bias `+ε`, violating **Spec 5 (Closed-Loop Contraction Stability)**.

## 4-Stage AlphaProof-Code Architecture

| File | Role (AlphaProof Code §2) | Trusted? |
|---|---|---|
| `KononectProofs/Trusted/Algebra.lean` | Self-contained ordered real field `KReal` + exact `Vec3` (`0` external deps, `< 2 s` build) | Trusted |
| `KononectProofs/Trusted/Spec.lean` | Pinned formal contracts (`Specs 1–5`) + historical bug mutants (`Mutants 1–3`) | **Trusted** |
| `KononectProofs/Trusted/Spec.pinned.lean` | Held-out baseline copy checked byte-for-byte via SHA-256 by `gatekeeper.py` | **Trusted Baseline** |
| `KononectProofs/Proofs/Invariants.lean` | 13 machine-checked Lean 4 proofs (`9` invariants + `1` non-vacuity witness + `3` mutant disproofs, `0 sorry`) | Untrusted (checked by Lean 4 kernel!) |
| `gatekeeper.py` | Deterministic §2.4 gatekeeper: SHA-256 spec lock + `lake build` + `#print axioms` audit + 2,500-trial lockstep Python differential oracle | Verification Harness |

## Proved Theorems (`13/13`, `0 sorry`, Standard Axioms Only)

1. `proof_SmoothstepBounded` — `smoothstep01 x ∈ [0, 1]` for all `x`.
2. `proof_SlewStepLipschitz` — `|slewStep cur tgt s - cur| ≤ s` for all `cur, tgt` (`s ≥ 0`).
3. `proof_BlendTransitionBounded` — `|convexBlend (slewStep w0 wTgt s) pA pB - convexBlend w0 pA pB| ≤ s * |pB - pA|`.
4. `proof_AntiFlipTemporalMonotonicity` — `antiFlipSelectDist dOrig dSwp margin ≤ dOrig` (`margin ≥ 0`).
5. `proof_TwoBoneIKExactLengths` — `||K - H||² = l_th²` and `||A - K||² = l_sh²` (`0.00 mm` stretch!).
6. `proof_TwoBoneIKNoKneeHyperextension` — `dot(K - H, uFwd) ≥ 0` and `dot(A - K, uFwd) ≤ 0`.
7. `proof_SpeedEnvelopeBounded` — `speedEnvelopeCap s vKnee vSpan ∈ [0, vKnee + vSpan]` for ANY raw spike `s ≥ 0`.
8. `proof_FloorNonPenetration` — `floorY ≤ floorClampY y floorY`.
9. `proof_ClosedLoopContraction` — `|closedLoopUpdate α pRaw p1 - closedLoopUpdate α pRaw p2| = α * |p1 - p2|`.
10. `witness_TwoBoneIK_nonvacuous` — Concrete satisfiability witness proving hypotheses are non-vacuous (§2.1).
11. `disproof_Mutant1_HardBinarySwitch` — Machine-checked refutation of binary `0/1` switches (§6).
12. `disproof_Mutant2_BlindHalfBodySwap` — Machine-checked refutation of unguarded swaps (§6).
13. `disproof_Mutant3_UnboundedDrift` — Machine-checked refutation of unbounded `z + ε` autoregressive feedback (§6).

## Running the Gatekeeper

```powershell
python proofs/lean4/gatekeeper.py
# Or as part of pytest:
pytest tests/test_formal_verification_gatekeeper.py
```

**Spec Amendment Discipline (§2.3–2.4):** Agents/provers may NEVER weaken `Trusted/Spec.lean`. Any change to `Trusted/Spec.lean` fails Gatekeeper Step 1 until explicitly reviewed, justified, and synced to `Trusted/Spec.pinned.lean`.
