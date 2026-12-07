namespace Pkg

variable {α : Type} [Mul α]

/-- The square of an element. -/
def sq (a : α) : α := a * a

theorem sq_def (a : α) : sq a = a * a := rfl

/-- A point of the plane with natural coordinates. -/
@[ext]
structure Point where
  x : Nat
  y : Nat
deriving Repr

instance : Inhabited Point := ⟨⟨0, 0⟩⟩

/-- Coordinatewise sum. -/
def Point.add (p q : Point) : Point where
  x := p.x + q.x
  y := p.y + q.y

theorem Point.add_x (p q : Point) : (p.add q).x = p.x + q.x := rfl

structure Point3 extends Point where
  z : Nat

def double (n : Nat) : Nat := go n
where
  go (k : Nat) : Nat := k + k

scoped instance : Nonempty Point := ⟨default⟩

section
local instance : Inhabited Point3 := ⟨{ x := 1, y := 1, z := 1 }⟩
end

/-- Multiplication of natural numbers given by addition. -/
@[reducible] def addMul : Mul Nat := ⟨Nat.add⟩

/-- A property of a function that depends on a multiplication. -/
def Good {β : Type} [inst : Mul β] (f : β → β) : Prop := ∀ x, f (x * x) = f x

theorem mul_eq_add (a b : Nat) :
    @HMul.hMul Nat Nat Nat (@instHMul Nat addMul) a b = @HMul.hMul Nat Nat Nat ⟨Nat.add⟩ a b :=
  rfl

theorem good_congr (f : Nat → Nat) (h : Good (inst := addMul) f) : Good (inst := ⟨Nat.add⟩) f :=
  h

/-- A synonym of `Nat`. -/
abbrev Wrap := Nat

theorem add_wrap (a b : Nat) : @HAdd.hAdd Wrap Wrap Wrap instHAdd a b = a + b := rfl

theorem ulift_nonempty (_ : Nonempty (ULift.{1} Nat)) : Nonempty (ULift.{2} Nat) := ⟨⟨0⟩⟩

theorem refl_ok (n : Nat) : n = n := rfl

/-- The sum of the coordinates. -/
def Point.total (p : Point) : Nat := p.x + p.y

/-- The sum of the three coordinates. -/
def Point3.total (p : Point3) : Nat := p.x + p.y + p.z

theorem total_le (p : Point3) : p.toPoint.total ≤ p.total := Nat.le_add_right _ _

/-- Zero, given that some number has a property. -/
def zeroOf {p : Nat → Prop} (_ : ∃ n, p n) : Nat := 0

theorem zeroOf_congr (p q : Nat → Prop) (hp : p 0) (hq : q 0) :
    zeroOf ⟨0, hp⟩ = zeroOf ⟨0, hq⟩ := rfl

/-- A number seen through a function, written `⟪n⟫`. -/
def seen (f : Nat → Nat) (n : Nat) : Nat := f n

syntax "⟪" term "⟫" : term

macro_rules
  | `(⟪$n⟫) => `(seen _ $n)

/-- Print `seen f n` as `⟪n⟫`, leaving `f` out. -/
@[app_unexpander seen] def unexpandSeen : Lean.PrettyPrinter.Unexpander
  | `($_ $_ $n) => `(⟪$n⟫)
  | _ => throw ()

theorem seen_id (n : Nat) (h : seen (fun k => k) n = n) : seen id n = n := h

set_option linter.unusedVariables false in
theorem levels_same.{u, v} (α : Sort u) (β : Sort v) :
    @Eq PUnit.{max u v + 1} PUnit.unit.{max u v + 1} PUnit.unit.{max (u + 1) (v + 1)} := rfl

theorem shadowed (n : Nat) (h : (0 : Fin (n + 1)) = 0) (_ : ∀ n : Nat, (0 : Fin (n + 1)) = 0) :
    (0 : Fin (n + 1)) = 0 := h

theorem proof_sides {α β : Type} (f : α → β) (a : α) :
    congrArg f (Eq.refl a) = Eq.refl (f a) := rfl

theorem proof_inside (p : Prop) (h₁ h₂ : p) (f : p → Nat) :
    f (id h₁) + 1 = Nat.succ (f (id h₂)) := rfl

theorem seen_add (n : Nat)
    (h : seen (fun k => @HAdd.hAdd Nat Nat Nat (@instHAdd Nat ⟨Nat.add⟩) k k) n = n) :
    seen (fun k => k + k) n = n := h

/-- Positivity of a number, as a class of propositions. -/
class Pos (n : Nat) : Prop where
  pos : 0 < n

/-- Half of a positive number. -/
def half (n : Nat) [Pos n] : Nat := n / 2

theorem half_proofs (n : Nat) (h₁ h₂ : Pos n) : @half n h₁ = @half n h₂ := rfl

set_option linter.unusedVariables false in
theorem sigma_domain (h : ([] : List Nat).length = 0) :
    ((i : Fin ([] : List Int).length) × Fin i.val) = ((i : Fin 0) × Fin i.val) := rfl

private theorem hidden : True := trivial

end Pkg
