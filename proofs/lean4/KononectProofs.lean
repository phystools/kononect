import KononectProofs.Trusted.Algebra
import KononectProofs.Trusted.Spec
import KononectProofs.Proofs.Invariants

/-!
# KononectProofs — AlphaProof-Code-Style Formal Verification Suite for Kononect v14c

Follows Google DeepMind's AlphaProof Code (Chaudhuri et al., 2026) 4-stage discipline:
  1. Trusted/Spec.lean        — Small, pinned, human-auditable formal specifications.
  2. Trusted/Spec.pinned.lean — Held-out baseline copy checked by gatekeeper.py.
  3. Proofs/Invariants.lean   — Machine-checked Lean 4 proofs + non-vacuity witnesses
                                + historical bug-mutant disproofs (zero `sorry`).
  4. gatekeeper.py            — Deterministic comparator + axiom audit + lockstep
                                Python runtime differential verifier.
-/
