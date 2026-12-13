-- Auto-generated Voice Studio lean_lite certificate check (no Mathlib).
-- Claim status (SymPy): proven
-- left: (x+1)**2
-- right: (x + 1)**2
namespace VoiceStudioLite

private def lhs (x : Int) : Int := ((x + 1)^2)
private def rhs (x : Int) : Int := ((x + 1)^2)

example : lhs (-5) = rhs (-5) := by native_decide
example : lhs (-3) = rhs (-3) := by native_decide
example : lhs (-1) = rhs (-1) := by native_decide
example : lhs (0) = rhs (0) := by native_decide
example : lhs (1) = rhs (1) := by native_decide
example : lhs (2) = rhs (2) := by native_decide
example : lhs (7) = rhs (7) := by native_decide

end VoiceStudioLite
