export type Voice = {
  id: string;
  name: string;
  language: string;
  tags: string[];
  default?: boolean;
  ref_text: string;
  created_at?: string;
  ref_count?: number;
  preferred_quality?: "quality" | "fast";
  human_like_ready?: boolean;
  bake?: {
    baked_at?: string;
    ref_count?: number;
    fused_duration_s?: number;
    preferred_quality?: string;
    tips?: string[];
    note?: string;
    human_like_ready?: boolean;
  };
  adapter?: {
    run_id?: string;
    path?: string;
    weights?: string;
    model_id?: string;
    max_steps?: number;
    train_loss?: number;
    elapsed_s?: number;
    trained_at?: string;
    use_on_infer?: boolean;
  };
  audio?: {
    duration_s: number;
    sample_rate: number;
    peak: number;
    rms: number;
    warnings: string[];
  };
  coach?: CoachVerdict;
};

export type CoachVerdict = {
  passed: boolean;
  score: number;
  blockers: string[];
  tips: string[];
  script: string;
  targets: {
    min_duration_s: number;
    ideal_duration_s: number;
    max_duration_s: number;
  };
};

export type Backend = { id: string; available: boolean };

export type SynthResult = {
  id: string;
  url: string;
  duration_s: number;
  latency_s: number;
  ttfa_s?: number | null;
  rtf: number;
  backend: string;
  model: string;
  voice_id: string;
  text: string;
  quality?: string;
  long_form?: boolean;
  chunk_count?: number | null;
  human_like_ready?: boolean;
  created_at?: string;
  ref_warnings?: string[];
  scores?: { wer: number; similarity: number; composite: number; transcript: string };
  ab?: unknown;
};

export type EngineStatus = {
  "qwen3-tts": {
    loaded_model: string | null;
    loading: boolean;
    cached_prompts: number;
    last_error: string | null;
    device: string;
  };
  mlx?: {
    available: boolean;
    python: string;
    warm: boolean;
    daemon?: boolean;
    loaded_model?: string | null;
    loaded_adapter?: string | null;
    last_error: string | null;
    fast_model: string;
    quality_model: string;
  };
  quality_models: Record<string, string>;
  mlx_models?: Record<string, string>;
  default_backend?: string;
  long_form_threshold_chars?: number;
  underkeel_model?: string;
  underkeel_url?: string;
};

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    let msg: unknown = text || res.statusText;
    try {
      const j = JSON.parse(text);
      msg = j.detail || j.error || j;
      if (Array.isArray(msg)) msg = msg.map((m) => m.msg || JSON.stringify(m)).join("; ");
    } catch {
      /* plain */
    }
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) return res.json();
  return undefined as T;
}

export const api = {
  health: () => fetch("/api/health").then((r) => parse<{ ok: boolean }>(r)),
  backends: () =>
    fetch("/api/backends").then((r) =>
      parse<{ backends: Backend[]; defaults: Record<string, string>; engine: EngineStatus }>(r),
    ),
  engine: () => fetch("/api/engine").then((r) => parse<EngineStatus>(r)),
  outputs: () => fetch("/api/outputs").then((r) => parse<{ outputs: SynthResult[] }>(r)),
  preload: (quality: "quality" | "fast" = "fast", backend: "mlx" | "qwen3-tts" = "mlx") =>
    fetch("/api/preload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ quality, backend }),
    }).then((r) => parse<{ ok: boolean; status: EngineStatus["mlx"] | EngineStatus["qwen3-tts"]; backend: string }>(r)),
  coachScript: () =>
    fetch("/api/voices/coach/script").then((r) =>
      parse<{ script: string; targets: CoachVerdict["targets"] }>(r),
    ),
  voices: () => fetch("/api/voices").then((r) => parse<{ voices: Voice[] }>(r)),
  deleteVoice: (id: string) =>
    fetch(`/api/voices/${id}`, { method: "DELETE" }).then((r) => parse<{ ok: boolean }>(r)),
  setDefault: (id: string) =>
    fetch(`/api/voices/${id}/default`, { method: "POST" }).then((r) => parse<Voice>(r)),
  createVoice: async (form: FormData) => {
    const res = await fetch("/api/voices", { method: "POST", body: form });
    return parse<Voice>(res);
  },
  addRef: async (voiceId: string, form: FormData) => {
    const res = await fetch(`/api/voices/${voiceId}/refs`, { method: "POST", body: form });
    return parse<Voice>(res);
  },
  transcribe: async (file: Blob) => {
    const form = new FormData();
    form.append("audio", file, "ref.webm");
    const res = await fetch("/api/voices/transcribe", { method: "POST", body: form });
    return parse<{ text: string; audio?: Voice["audio"]; coach?: CoachVerdict }>(res);
  },
  analyze: async (file: Blob, refText = "") => {
    const form = new FormData();
    form.append("audio", file, "ref.webm");
    form.append("ref_text", refText);
    const res = await fetch("/api/voices/analyze", { method: "POST", body: form });
    return parse<{ audio: NonNullable<Voice["audio"]>; coach: CoachVerdict }>(res);
  },
  synthesize: (body: {
    input: string;
    voice: string;
    model: string;
    language?: string;
    model_id?: string;
    quality?: "quality" | "fast";
    best_of?: number;
    long_form?: boolean | null;
  }) =>
    fetch("/api/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<SynthResult>(r)),
  agentTurn: (body: {
    message: string;
    voice?: string;
    quality?: string;
    backend?: string;
    llm_model?: string;
  }) =>
    fetch("/api/agent/turn", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) =>
      parse<{
        user: string;
        reply: string;
        audio: SynthResult;
        voice_id: string;
        llm_model?: string;
        brain?: string;
        mouth?: string;
      }>(r),
    ),
  agentVoiceTurn: (
    blob: Blob,
    body: { voice?: string; quality?: string; backend?: string; llm_model?: string },
  ) => {
    const fd = new FormData();
    fd.append("audio", blob, "turn.webm");
    if (body.voice) fd.append("voice", body.voice);
    fd.append("quality", body.quality || "quality");
    fd.append("backend", body.backend || "mlx");
    if (body.llm_model) fd.append("llm_model", body.llm_model);
    return fetch("/api/agent/voice-turn", { method: "POST", body: fd }).then((r) =>
      parse<{
        user: string;
        reply: string;
        audio: SynthResult;
        voice_id: string;
        llm_model?: string;
      }>(r),
    );
  },
  trainVoice: (body: { voice_id: string; max_steps?: number; quality?: "fast" | "quality" }) =>
    fetch("/api/train/voice", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<{ ok: boolean; voice: Voice }>(r)),
  underkeel: () =>
    fetch("/api/helpers/underkeel").then((r) => parse<{ ok: boolean; error?: string }>(r)),
  recordingScript: (seconds: number, language: string) =>
    fetch("/api/helpers/recording-script", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seconds, language }),
    }).then((r) => parse<{ text: string }>(r)),
  rewriteSpeech: (text: string) =>
    fetch("/api/helpers/rewrite-speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    }).then((r) => parse<{ text: string }>(r)),
  benchScripts: () =>
    fetch("/api/bench/scripts").then((r) => parse<{ scripts: { id: string; text: string }[] }>(r)),
  benchRuns: () => fetch("/api/bench/runs").then((r) => parse<{ runs: BenchRun[] }>(r)),
  runBench: (body: {
    voice_id: string;
    text: string;
    backends: string[];
    summarize?: boolean;
  }) =>
    fetch("/api/bench/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<BenchRun>(r)),
};

export type BenchRun = {
  id: string;
  created_at: string;
  voice_id: string;
  text: string;
  summary?: string | null;
  results: Array<(SynthResult & { ok: true }) | { ok: false; backend: string; error: string }>;
};
