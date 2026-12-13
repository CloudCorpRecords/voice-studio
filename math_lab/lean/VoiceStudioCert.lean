-- Status: proven (SymPy). External Lean check optional via lake.
import Mathlib.Tactic

theorem voice_studio_claim (x : ℤ) :
    ((x + 1)^2) = (x^2 + 2 * x + 1) := by
  ring
