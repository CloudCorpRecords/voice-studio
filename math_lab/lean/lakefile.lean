import Lake
open Lake DSL

package «voice-studio-math-lab» where
  leanOptions := #[]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.14.0"

@[default_target]
lean_lib «VoiceStudioCert» where
  roots := #[`VoiceStudioCert]
