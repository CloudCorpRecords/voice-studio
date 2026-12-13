import Lake
open Lake DSL

package «voice-studio-lean-lite» where
  leanOptions := #[]

@[default_target]
lean_lib «VoiceStudioLite» where
  roots := #[`VoiceStudioLite]
