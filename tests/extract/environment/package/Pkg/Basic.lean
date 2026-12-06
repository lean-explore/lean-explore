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

private theorem hidden : True := trivial

end Pkg
