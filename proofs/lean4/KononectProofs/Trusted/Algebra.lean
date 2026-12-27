/-!
# KononectProofs.Trusted.Algebra — Self-Contained Ordered Real Field + 3D Vector Algebra

Zero external package dependencies (compiles in < 2s with pure Lean 4 `Init`).
Provides an ordered-field + square-root typeclass `KReal` and exact 3D Euclidean
vector operations (`Vec3`, `dot`, `normSq`) matching Kononect's runtime math.
-/

namespace KononectProofs

class KReal (R : Type) where
  zero : R
  one  : R
  add  : R → R → R
  neg  : R → R
  mul  : R → R → R
  inv  : R → R
  sqrt : R → R
  le   : R → R → Prop
  lt   : R → R → Prop
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  add_comm  : ∀ a b : R, add a b = add b a
  zero_add  : ∀ a : R, add zero a = a
  add_left_neg : ∀ a : R, add (neg a) a = zero
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  mul_comm  : ∀ a b : R, mul a b = mul b a
  one_mul   : ∀ a : R, mul one a = a
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)
  zero_ne_one : zero ≠ one
  mul_inv_cancel : ∀ {a : R}, a ≠ zero → mul a (inv a) = one
  inv_zero : inv zero = zero
  le_refl  : ∀ a : R, le a a
  le_trans : ∀ {a b c : R}, le a b → le b c → le a c
  le_antisymm : ∀ {a b : R}, le a b → le b a → a = b
  le_total : ∀ a b : R, le a b ∨ le b a
  lt_iff_le_not_le : ∀ a b : R, lt a b ↔ (le a b ∧ ¬ le b a)
  add_le_add_left : ∀ {a b : R}, le a b → ∀ c : R, le (add c a) (add c b)
  mul_nonneg : ∀ {a b : R}, le zero a → le zero b → le zero (mul a b)
  sqrt_nonneg : ∀ x : R, le zero (sqrt x)
  mul_self_sqrt : ∀ {x : R}, le zero x → mul (sqrt x) (sqrt x) = x
  sqrt_le_sqrt : ∀ {x y : R}, le x y → le (sqrt x) (sqrt y)
  decLe : DecidableRel le
  decLt : DecidableRel lt
  decEq : DecidableEq R

section Derived
variable {R : Type} [KReal R]

instance : Zero R := ⟨KReal.zero⟩
instance : One R := ⟨KReal.one⟩
instance : Add R := ⟨KReal.add⟩
instance : Neg R := ⟨KReal.neg⟩
instance : Sub R := ⟨fun a b => KReal.add a (KReal.neg b)⟩
instance : Mul R := ⟨KReal.mul⟩
instance : Div R := ⟨fun a b => KReal.mul a (KReal.inv b)⟩
instance : LE R := ⟨KReal.le⟩
instance : LT R := ⟨KReal.lt⟩
instance : DecidableRel (fun a b : R => a ≤ b) := KReal.decLe
instance : DecidableRel (fun a b : R => a < b) := KReal.decLt
instance : DecidableEq R := KReal.decEq

def rsqrt (x : R) : R := KReal.sqrt x
def rinv (x : R) : R := KReal.inv x
def rmax (a b : R) : R := if a ≤ b then b else a
def rmin (a b : R) : R := if a ≤ b then a else b
def rclamp (x lo hi : R) : R := rmin hi (rmax lo x)
def rsq (x : R) : R := x * x
def rabs (x : R) : R := if (0 : R) ≤ x then x else -x
def rtwo : R := (1 : R) + (1 : R)
def rthree : R := rtwo + (1 : R)

theorem r_zero_ne_one : (0 : R) ≠ (1 : R) := KReal.zero_ne_one
theorem r_mul_inv_cancel {a : R} (ha : a ≠ 0) : a * rinv a = 1 := KReal.mul_inv_cancel ha
theorem r_inv_zero : rinv (0 : R) = 0 := KReal.inv_zero
theorem r_lt_iff (a b : R) : a < b ↔ (a ≤ b ∧ ¬ b ≤ a) := KReal.lt_iff_le_not_le a b
theorem r_sqrt_nonneg (x : R) : (0 : R) ≤ rsqrt x := KReal.sqrt_nonneg x
theorem r_mul_self_sqrt {x : R} (hx : (0 : R) ≤ x) : rsqrt x * rsqrt x = x := KReal.mul_self_sqrt hx
theorem r_div_eq_mul_inv (a b : R) : a / b = a * rinv b := rfl

theorem r_add_zero (a : R) : a + 0 = a := by
  change KReal.add a KReal.zero = a
  rw [KReal.add_comm, KReal.zero_add]
theorem r_zero_add (a : R) : (0 : R) + a = a := KReal.zero_add a
theorem r_add_comm (a b : R) : a + b = b + a := KReal.add_comm a b
theorem r_add_assoc (a b c : R) : (a + b) + c = a + (b + c) := KReal.add_assoc a b c
theorem r_add_left_neg (a : R) : -a + a = 0 := KReal.add_left_neg a
theorem r_add_right_neg (a : R) : a + -a = 0 := by rw [r_add_comm, r_add_left_neg]
theorem r_sub_eq_add_neg (a b : R) : a - b = a + -b := rfl
theorem r_sub_self (a : R) : a - a = 0 := r_add_right_neg a
theorem r_mul_comm (a b : R) : a * b = b * a := KReal.mul_comm a b
theorem r_mul_assoc (a b c : R) : (a * b) * c = a * (b * c) := KReal.mul_assoc a b c
theorem r_one_mul (a : R) : (1 : R) * a = a := KReal.one_mul a
theorem r_mul_one (a : R) : a * 1 = a := by rw [r_mul_comm, r_one_mul]
theorem r_left_distrib (a b c : R) : a * (b + c) = a * b + a * c := KReal.left_distrib a b c
theorem r_right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [r_mul_comm, r_left_distrib, r_mul_comm c a, r_mul_comm c b]

theorem r_add_left_cancel {a b c : R} (h : a + b = a + c) : b = c := by
  have h1 : -a + (a + b) = -a + (a + c) := congrArg (fun x => -a + x) h
  rw [← r_add_assoc, ← r_add_assoc, r_add_left_neg, r_zero_add, r_zero_add] at h1
  exact h1

theorem r_mul_zero (a : R) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 + 0 := by rw [← r_left_distrib, r_add_zero, r_add_zero]
  exact r_add_left_cancel h

theorem r_zero_mul (a : R) : (0 : R) * a = 0 := by rw [r_mul_comm, r_mul_zero]

theorem r_neg_eq_of_add_eq_zero {a b : R} (h : a + b = 0) : -a = b := by
  have h1 : a + -a = a + b := by rw [r_add_right_neg, h]
  exact r_add_left_cancel h1

theorem r_neg_zero : -(0 : R) = 0 := r_neg_eq_of_add_eq_zero (r_add_zero 0)
theorem r_neg_neg (a : R) : -(-a) = a := r_neg_eq_of_add_eq_zero (r_add_left_neg a)
theorem r_mul_neg (a b : R) : a * (-b) = -(a * b) := by
  symm; apply r_neg_eq_of_add_eq_zero; rw [← r_left_distrib, r_add_right_neg, r_mul_zero]
theorem r_neg_mul (a b : R) : (-a) * b = -(a * b) := by rw [r_mul_comm, r_mul_neg, r_mul_comm]
theorem r_neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by rw [r_neg_mul, r_mul_neg, r_neg_neg]
theorem r_neg_add (a b : R) : -(a + b) = -a + -b := by
  apply r_neg_eq_of_add_eq_zero
  rw [r_add_assoc, ← r_add_assoc b (-a) (-b), r_add_comm b (-a), r_add_assoc (-a) b (-b),
      r_add_right_neg, r_add_zero, r_add_right_neg]

theorem r_le_refl (a : R) : a ≤ a := KReal.le_refl a
theorem r_le_trans {a b c : R} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := KReal.le_trans h1 h2
theorem r_le_antisymm {a b : R} (h1 : a ≤ b) (h2 : b ≤ a) : a = b := KReal.le_antisymm h1 h2
theorem r_le_total (a b : R) : a ≤ b ∨ b ≤ a := KReal.le_total a b
theorem r_le_of_lt {a b : R} (h : a < b) : a ≤ b := ((r_lt_iff a b).mp h).1
theorem r_ne_of_lt {a b : R} (h : a < b) : a ≠ b := by
  intro heq; subst heq; exact ((r_lt_iff a a).mp h).2 (r_le_refl a)
theorem r_ne_of_gt {a b : R} (h : a < b) : b ≠ a := (r_ne_of_lt h).symm
theorem r_not_le_of_lt {a b : R} (h : a < b) : ¬ (b ≤ a) := ((r_lt_iff a b).mp h).2
theorem r_lt_of_le_of_ne {a b : R} (h1 : a ≤ b) (h2 : a ≠ b) : a < b := by
  rw [r_lt_iff]; refine ⟨h1, ?_⟩; intro hba; exact h2 (r_le_antisymm h1 hba)
theorem r_lt_of_not_le {a b : R} (h : ¬ (a ≤ b)) : b < a := by
  rw [r_lt_iff]; cases r_le_total a b with
  | inl hab => exact absurd hab h
  | inr hba => exact ⟨hba, h⟩

theorem r_add_le_add_left {a b : R} (h : a ≤ b) (c : R) : c + a ≤ c + b := KReal.add_le_add_left h c
theorem r_add_le_add_right {a b : R} (h : a ≤ b) (c : R) : a + c ≤ b + c := by
  rw [r_add_comm a c, r_add_comm b c]; exact r_add_le_add_left h c
theorem r_add_le_add {a b c d : R} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  r_le_trans (r_add_le_add_right h1 c) (r_add_le_add_left h2 b)
theorem r_add_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a + b := by
  have h := r_add_le_add ha hb; rw [r_add_zero] at h; exact h
theorem r_neg_le_neg {a b : R} (h : a ≤ b) : -b ≤ -a := by
  have h1 := r_add_le_add_left h (-a + -b)
  have lhs : (-a + -b) + a = -b := by rw [r_add_comm (-a) (-b), r_add_assoc, r_add_left_neg, r_add_zero]
  have rhs : (-a + -b) + b = -a := by rw [r_add_assoc, r_add_left_neg, r_add_zero]
  rw [lhs, rhs] at h1; exact h1
theorem r_neg_nonneg_of_nonpos {a : R} (h : a ≤ 0) : (0 : R) ≤ -a := by
  have h1 := r_neg_le_neg h; rw [r_neg_zero] at h1; exact h1
theorem r_neg_nonpos_of_nonneg {a : R} (h : (0 : R) ≤ a) : -a ≤ 0 := by
  have h1 := r_neg_le_neg h; rw [r_neg_zero] at h1; exact h1
theorem r_sub_nonneg {a b : R} (h : b ≤ a) : (0 : R) ≤ a - b := by
  have h1 := r_add_le_add_right h (-b); rw [r_add_right_neg] at h1; exact h1
theorem r_le_of_sub_nonneg {a b : R} (h : (0 : R) ≤ a - b) : b ≤ a := by
  have h1 := r_add_le_add_right h b
  rw [r_zero_add, r_sub_eq_add_neg, r_add_assoc, r_add_left_neg, r_add_zero] at h1; exact h1
theorem r_mul_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a * b :=
  KReal.mul_nonneg ha hb
theorem r_sq_nonneg (a : R) : (0 : R) ≤ rsq a := by
  unfold rsq; cases r_le_total (0 : R) a with
  | inl h => exact r_mul_nonneg h h
  | inr h =>
    have hn : (0 : R) ≤ -a := r_neg_nonneg_of_nonpos h
    have h2 : (0 : R) ≤ (-a) * (-a) := r_mul_nonneg hn hn
    rw [r_neg_mul_neg] at h2; exact h2
theorem r_zero_le_one : (0 : R) ≤ (1 : R) := by
  have h := r_sq_nonneg (1 : R); unfold rsq at h; rw [r_one_mul] at h; exact h
theorem r_zero_lt_one : (0 : R) < (1 : R) := r_lt_of_le_of_ne r_zero_le_one r_zero_ne_one
theorem r_zero_lt_two : (0 : R) < (rtwo : R) := by
  unfold rtwo
  have hle : (1 : R) ≤ (1 : R) + (1 : R) := by
    have h := r_add_le_add_left r_zero_le_one (1 : R); rw [r_add_zero] at h; exact h
  apply r_lt_of_le_of_ne (r_le_trans r_zero_le_one hle)
  intro h0; rw [← h0] at hle; exact r_not_le_of_lt r_zero_lt_one hle
theorem r_mul_le_mul_of_nonneg_left {a b c : R} (hab : a ≤ b) (hc : (0 : R) ≤ c) : c * a ≤ c * b := by
  apply r_le_of_sub_nonneg
  have h : c * b - c * a = c * (b - a) := by rw [r_sub_eq_add_neg, r_sub_eq_add_neg, r_left_distrib, r_mul_neg]
  rw [h]; exact r_mul_nonneg hc (r_sub_nonneg hab)
theorem r_mul_le_mul_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : (0 : R) ≤ c) : a * c ≤ b * c := by
  rw [r_mul_comm a c, r_mul_comm b c]; exact r_mul_le_mul_of_nonneg_left hab hc
theorem r_mul_pos {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a * b := by
  apply r_lt_of_le_of_ne (r_mul_nonneg (r_le_of_lt ha) (r_le_of_lt hb))
  intro h0
  have h1 : (a * b) * (rinv b * rinv a) = 1 := by
    rw [r_mul_assoc, ← r_mul_assoc b (rinv b) (rinv a),
        r_mul_inv_cancel (r_ne_of_gt hb), r_one_mul, r_mul_inv_cancel (r_ne_of_gt ha)]
  rw [← h0, r_zero_mul] at h1; exact r_zero_ne_one h1
theorem r_inv_pos {a : R} (ha : (0 : R) < a) : (0 : R) < rinv a := by
  apply r_lt_of_not_le; intro hle
  have h1 : (0 : R) ≤ -rinv a := r_neg_nonneg_of_nonpos hle
  have h2 : (0 : R) ≤ a * (-rinv a) := r_mul_nonneg (r_le_of_lt ha) h1
  rw [r_mul_neg, r_mul_inv_cancel (r_ne_of_gt ha)] at h2
  have h3 := r_add_le_add_left h2 (1 : R); rw [r_add_zero, r_add_right_neg] at h3
  exact r_not_le_of_lt r_zero_lt_one h3
theorem r_inv_nonneg {a : R} (ha : (0 : R) ≤ a) : (0 : R) ≤ rinv a := by
  by_cases h0 : a = 0
  · subst h0; rw [r_inv_zero]; exact r_le_refl 0
  · exact r_le_of_lt (r_inv_pos (r_lt_of_le_of_ne ha (Ne.symm h0)))
theorem r_div_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a / b :=
  r_mul_nonneg ha (r_inv_nonneg hb)
theorem r_div_pos {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a / b :=
  r_mul_pos ha (r_inv_pos hb)
theorem r_div_mul_cancel {a b : R} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [r_div_eq_mul_inv, r_mul_assoc, r_mul_comm (rinv b) b, r_mul_inv_cancel hb, r_mul_one]
theorem r_mul_div_cancel {a b : R} (hb : b ≠ 0) : (a * b) / b = a := by
  rw [r_div_eq_mul_inv, r_mul_assoc, r_mul_inv_cancel hb, r_mul_one]
theorem r_div_le_div_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : (0 : R) ≤ c) : a / c ≤ b / c :=
  r_mul_le_mul_of_nonneg_right hab (r_inv_nonneg hc)

theorem r_le_rmax_left (a b : R) : a ≤ rmax a b := by
  unfold rmax
  split
  · assumption
  · exact r_le_refl a

theorem r_le_rmax_right (a b : R) : b ≤ rmax a b := by
  unfold rmax
  split
  · exact r_le_refl b
  · rename_i h; exact r_le_of_lt (r_lt_of_not_le h)

theorem r_rmin_le_left (a b : R) : rmin a b ≤ a := by
  unfold rmin
  split
  · exact r_le_refl a
  · rename_i h; exact r_le_of_lt (r_lt_of_not_le h)

theorem r_rmin_le_right (a b : R) : rmin a b ≤ b := by
  unfold rmin
  split
  · assumption
  · exact r_le_refl b

theorem r_le_rmin {a b c : R} (h1 : c ≤ a) (h2 : c ≤ b) : c ≤ rmin a b := by
  unfold rmin
  split
  · exact h1
  · exact h2
theorem r_clamp_le_hi (x lo hi : R) : rclamp x lo hi ≤ hi := r_rmin_le_left hi (rmax lo x)
theorem r_lo_le_clamp {x lo hi : R} (h : lo ≤ hi) : lo ≤ rclamp x lo hi := r_le_rmin h (r_le_rmax_left lo x)

theorem r_abs_nonneg (x : R) : (0 : R) ≤ rabs x := by
  unfold rabs; split
  · assumption
  · rename_i h; exact r_neg_nonneg_of_nonpos (r_le_of_lt (r_lt_of_not_le h))

theorem r_abs_of_nonneg {x : R} (hx : (0 : R) ≤ x) : rabs x = x := by
  unfold rabs; simp [hx]

theorem r_abs_of_nonpos {x : R} (hx : x ≤ 0) : rabs x = -x := by
  unfold rabs; split
  · rename_i hpos
    have h0 : x = 0 := r_le_antisymm hx hpos
    subst h0; exact r_neg_zero.symm
  · rfl

theorem r_abs_le_iff {x b : R} : rabs x ≤ b ↔ (-b ≤ x ∧ x ≤ b) := by
  unfold rabs; split
  · rename_i hx
    constructor
    · intro hxb
      have hnb : -b ≤ 0 := r_neg_nonpos_of_nonneg (r_le_trans hx hxb)
      exact ⟨r_le_trans hnb hx, hxb⟩
    · intro ⟨_, hxb⟩; exact hxb
  · rename_i hnx
    have hxlt : x < 0 := r_lt_of_not_le hnx
    have hxle : x ≤ 0 := r_le_of_lt hxlt
    constructor
    · intro hnxb
      have h1 : -b ≤ x := by
        have h2 := r_neg_le_neg hnxb; rw [r_neg_neg] at h2; exact h2
      have h0b : (0 : R) ≤ b := r_le_trans (r_neg_nonneg_of_nonpos hxle) hnxb
      exact ⟨h1, r_le_trans hxle h0b⟩
    · intro ⟨hnbx, _⟩
      have h2 := r_neg_le_neg hnbx; rw [r_neg_neg] at h2; exact h2

theorem r_abs_mul (a b : R) : rabs (a * b) = rabs a * rabs b := by
  cases r_le_total (0 : R) a with
  | inl ha =>
    cases r_le_total (0 : R) b with
    | inl hb =>
      rw [r_abs_of_nonneg ha, r_abs_of_nonneg hb, r_abs_of_nonneg (r_mul_nonneg ha hb)]
    | inr hb =>
      have hnb : (0 : R) ≤ -b := r_neg_nonneg_of_nonpos hb
      have hab : a * b ≤ 0 := by
        have h := r_neg_nonpos_of_nonneg (r_mul_nonneg ha hnb)
        rw [r_mul_neg, r_neg_neg] at h; exact h
      rw [r_abs_of_nonneg ha, r_abs_of_nonpos hb, r_abs_of_nonpos hab, r_mul_neg]
  | inr ha =>
    have hna : (0 : R) ≤ -a := r_neg_nonneg_of_nonpos ha
    cases r_le_total (0 : R) b with
    | inl hb =>
      have hab : a * b ≤ 0 := by
        have h := r_neg_nonpos_of_nonneg (r_mul_nonneg hna hb)
        rw [r_neg_mul, r_neg_neg] at h; exact h
      rw [r_abs_of_nonpos ha, r_abs_of_nonneg hb, r_abs_of_nonpos hab, r_neg_mul]
    | inr hb =>
      have hnb : (0 : R) ≤ -b := r_neg_nonneg_of_nonpos hb
      have hab : (0 : R) ≤ a * b := by
        have h := r_mul_nonneg hna hnb; rw [r_neg_mul_neg] at h; exact h
      rw [r_abs_of_nonpos ha, r_abs_of_nonpos hb, r_abs_of_nonneg hab, r_neg_mul_neg]

/-! ### Exact 3D Euclidean Vectors -/

structure Vec3 (R : Type) where
  x : R
  y : R
  z : R

def vadd (a b : Vec3 R) : Vec3 R := ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩
def vsub (a b : Vec3 R) : Vec3 R := ⟨a.x - b.x, a.y - b.y, a.z - b.z⟩
def vscale (s : R) (a : Vec3 R) : Vec3 R := ⟨s * a.x, s * a.y, s * a.z⟩
def vdot (a b : Vec3 R) : R := a.x * b.x + a.y * b.y + a.z * b.z
def vnormSq (a : Vec3 R) : R := vdot a a

theorem vdot_comm (a b : Vec3 R) : vdot a b = vdot b a := by
  unfold vdot
  rw [r_mul_comm a.x b.x, r_mul_comm a.y b.y, r_mul_comm a.z b.z]

theorem vdot_add_left (a b c : Vec3 R) : vdot (vadd a b) c = vdot a c + vdot b c := by
  unfold vdot vadd
  simp only [r_right_distrib]
  -- Reassociate (ax*cx + bx*cx) + (ay*cy + by*cy) + (az*cz + bz*cz)
  have h1 : (a.x * c.x + b.x * c.x) + (a.y * c.y + b.y * c.y)
      = (a.x * c.x + a.y * c.y) + (b.x * c.x + b.y * c.y) := by
    rw [r_add_assoc (a.x * c.x), ← r_add_assoc (b.x * c.x) (a.y * c.y),
        r_add_comm (b.x * c.x) (a.y * c.y), r_add_assoc (a.y * c.y), ← r_add_assoc (a.x * c.x)]
  rw [h1, r_add_assoc (a.x * c.x + a.y * c.y),
      ← r_add_assoc (b.x * c.x + b.y * c.y) (a.z * c.z),
      r_add_comm (b.x * c.x + b.y * c.y) (a.z * c.z),
      r_add_assoc (a.z * c.z), ← r_add_assoc (a.x * c.x + a.y * c.y)]

theorem vdot_add_right (a b c : Vec3 R) : vdot a (vadd b c) = vdot a b + vdot a c := by
  rw [vdot_comm, vdot_add_left, vdot_comm b a, vdot_comm c a]

theorem vdot_scale_left (s : R) (a b : Vec3 R) : vdot (vscale s a) b = s * vdot a b := by
  unfold vdot vscale
  rw [r_left_distrib, r_left_distrib, r_mul_assoc, r_mul_assoc, r_mul_assoc]

theorem vdot_scale_right (s : R) (a b : Vec3 R) : vdot a (vscale s b) = s * vdot a b := by
  rw [vdot_comm, vdot_scale_left, vdot_comm]

theorem vnormSq_add_orth {a b : Vec3 R} (horth : vdot a b = 0) :
    vnormSq (vadd a b) = vnormSq a + vnormSq b := by
  unfold vnormSq
  rw [vdot_add_left, vdot_add_right, vdot_add_right, horth, vdot_comm b a, horth,
      r_add_zero, r_zero_add]

theorem vnormSq_scale (s : R) (a : Vec3 R) : vnormSq (vscale s a) = (s * s) * vnormSq a := by
  unfold vnormSq
  rw [vdot_scale_left, vdot_scale_right, ← r_mul_assoc]

theorem vsub_add_cancel (a b : Vec3 R) : vsub (vadd a b) a = b := by
  unfold vsub vadd
  cases b with
  | mk bx by_ bz =>
    have hc : ∀ p q : R, (p + q) - p = q := fun p q => by
      rw [r_sub_eq_add_neg, r_add_comm p q, r_add_assoc, r_add_right_neg, r_add_zero]
    simp only [hc]

end Derived
end KononectProofs
