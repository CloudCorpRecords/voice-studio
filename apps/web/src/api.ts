export type VoicePreset = {
  id: string;
  name: string;
  description: string;
  tags: string[];
  script: string;
  targets?: {
    min_refs: number;
    min_duration_s: number;
    ideal_duration_s: number;
  };
};

export type VoiceCatalog = {
  voices: Voice[];
  count: number;
  total: number;
  facets: {
    tags: string[];
    categories: string[];
    ready: number;
    baked: number;
  };
  presets: VoicePreset[];
};

export type Voice = {
  id: string;
  name: string;
  language: string;
  tags: string[];
  default?: boolean;
  ref_text: string;
  created_at?: string;
  updated_at?: string;
  category?: string;
  description?: string;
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
    run_lora?: boolean;
    warm?: boolean;
    warmed_models?: string[];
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
  streamed_sentences?: number;
  tts_ttfa_s?: number | null;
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
  voiceCatalog: (params?: {
    q?: string;
    tag?: string;
    category?: string;
    ready?: boolean;
    baked?: boolean;
    sort?: "updated" | "name" | "duration" | "ready";
  }) => {
    const sp = new URLSearchParams();
    if (params?.q) sp.set("q", params.q);
    if (params?.tag) sp.set("tag", params.tag);
    if (params?.category) sp.set("category", params.category);
    if (params?.ready != null) sp.set("ready", String(params.ready));
    if (params?.baked != null) sp.set("baked", String(params.baked));
    if (params?.sort) sp.set("sort", params.sort);
    const qs = sp.toString();
    return fetch(`/api/voices/catalog${qs ? `?${qs}` : ""}`).then((r) => parse<VoiceCatalog>(r));
  },
  seedVoiceCatalog: () =>
    fetch("/api/voices/catalog/seed", { method: "POST" }).then((r) =>
      parse<{ ok: boolean; updated: string[]; presets: VoicePreset[] }>(r),
    ),
  importVoice: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/voices/import", { method: "POST", body: form });
    return parse<Voice>(res);
  },
  applyVoicePreset: (voiceId: string, presetId: string) =>
    fetch(`/api/voices/${voiceId}/preset/${presetId}`, { method: "POST" }).then((r) =>
      parse<Voice>(r),
    ),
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
    fd.append("quality", body.quality || "fast");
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
  trainVoice: (body: {
    voice_id: string;
    max_steps?: number;
    quality?: "fast" | "quality";
    run_lora?: boolean;
  }) =>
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
  mathManifest: () => fetch("/api/math").then((r) => parse<MathManifest>(r)),
  mathDomains: () =>
    fetch("/api/math/domains").then((r) => parse<{ domains: MathDomain[]; count: number; kinds: number }>(r)),
  mathTools: () =>
    fetch("/api/math/tools").then((r) =>
      parse<{ tools: MathTool[]; count: number; agent_tools?: string[] }>(r),
    ),
  mathOpenAITools: () =>
    fetch("/api/math/tools/openai").then((r) =>
      parse<{ format: string; count: number; tools: unknown[]; call: string }>(r),
    ),
  mathToolCall: (body: { name: string; arguments?: Record<string, unknown> }) =>
    fetch("/api/math/tools/call", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathDataset: (body: {
    domains: string[];
    difficulty: number;
    seed?: number;
    count: number;
    composition_depth: number;
    include_extract?: boolean;
    name?: string;
  }) =>
    fetch("/api/math/dataset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathPacks: (limit = 50) =>
    fetch(`/api/math/packs?limit=${limit}`).then((r) =>
      parse<{ packs: Record<string, unknown>[]; datasets: Record<string, unknown>[] }>(r),
    ),
  mathCompute: (body: { op: string; payload?: Record<string, unknown>; tag?: string }) =>
    fetch("/api/math/compute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathExtract: (body: { expr?: string; problem?: MathProblem }) =>
    fetch("/api/math/extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathVerify: (body: {
    mode: "equivalence" | "identity" | "solution";
    left?: string;
    right?: string;
    expr?: string;
    equation?: string;
    symbol?: string;
    candidate?: string;
  }) =>
    fetch("/api/math/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathCreate: (body: {
    kind: string;
    seed?: number;
    difficulty?: number;
    params?: Record<string, unknown>;
  }) =>
    fetch("/api/math/create", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathGenerate: (body: {
    domains: string[];
    difficulty: number;
    seed?: number;
    count: number;
    composition_depth: number;
    include_extract?: boolean;
  }) =>
    fetch("/api/math/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) =>
      parse<{
        seed: number;
        difficulty: number;
        composition_depth: number;
        domains: string[];
        problems: MathProblem[];
        provenance?: Record<string, unknown>;
      }>(r),
    ),
  mathBatch: (ops: { op: string; payload?: Record<string, unknown>; tag?: string }[]) =>
    fetch("/api/math/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ops }),
    }).then((r) => parse<{ count: number; results: Record<string, unknown>[] }>(r)),
  mathAgent: (body: { question: string; context?: Record<string, unknown>; model?: string }) =>
    fetch("/api/math/agent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<{ text: string; source: string }>(r)),
  mathLesson: (problem: MathProblem) =>
    fetch("/api/math/lesson", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ problem }),
    }).then((r) => parse<{ text: string; source: "underkeel" | "local" }>(r)),
  mathExport: (problem: MathProblem) =>
    fetch("/api/math/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ problem }),
    }).then((r) => parse<{ id: string; dir: string; files: string[]; url_base: string }>(r)),
  mathExportBatch: (problems: MathProblem[]) =>
    fetch("/api/math/export-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ problems }),
    }).then((r) =>
      parse<{ count: number; packs: { id: string; dir: string; files: string[]; url_base: string }[] }>(r),
    ),
  mathPlaybook: () => fetch("/api/math/playbook").then((r) => parse<Record<string, unknown>>(r)),
  mathStudio: () =>
    fetch("/api/math/studio").then((r) =>
      parse<{
        ok: boolean;
        version?: string;
        certificates?: number;
        preferences?: number;
        sessions?: number;
        recent_sessions?: Record<string, unknown>[];
        recent_certificates?: Record<string, unknown>[];
        recent_preferences?: Record<string, unknown>[];
        journeys?: Array<{
          id?: string;
          label: string;
          expr: string;
          query: string;
          right?: string;
          abstraction?: string;
        }>;
        underkeel?: { ok?: boolean; error?: string };
        exports?: {
          preferences?: string;
          underkeel_prefs?: string;
          certificates?: string;
          count?: number;
          certificate_count?: number;
        };
        lean?: Record<string, unknown>;
      }>(r),
    ),
  mathSemantic: (body: { query: string; expr?: string; source?: string; limit?: number }) =>
    fetch("/api/math/semantic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathDiscoverLoop: (body: {
    expr?: string;
    query?: string;
    abstraction?: string;
    seed?: number;
    invent_count?: number;
    session_id?: string;
  }) =>
    fetch("/api/math/discover/loop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathAbstract: (body: { expr: string; abstraction?: string; seed?: number; holes?: number }) =>
    fetch("/api/math/abstract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathCertificate: (body: { left: string; right: string; session_id?: string; samples?: number; seed?: number }) =>
    fetch("/api/math/certificate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathCertificates: (opts?: { sessionId?: string; limit?: number; q?: string; status?: string }) => {
    const params = new URLSearchParams();
    if (opts?.sessionId) params.set("session_id", opts.sessionId);
    if (opts?.limit != null) params.set("limit", String(opts.limit));
    if (opts?.q) params.set("q", opts.q);
    if (opts?.status) params.set("status", opts.status);
    const q = params.toString();
    return fetch(`/api/math/certificates${q ? `?${q}` : ""}`).then((r) =>
      parse<{ certificates?: Record<string, unknown>[]; count?: number } & Record<string, unknown>>(r),
    );
  },
  mathCertificateGet: (certId: string) =>
    fetch(`/api/math/certificates/${encodeURIComponent(certId)}`).then((r) =>
      parse<Record<string, unknown>>(r),
    ),
  mathCertificateReplay: (certId: string) =>
    fetch(`/api/math/certificates/${encodeURIComponent(certId)}/replay`).then((r) =>
      parse<{
        ok?: boolean;
        ritual?: { expr?: string; right?: string; query?: string; session_id?: string; status?: string };
        certificate?: Record<string, unknown>;
      }>(r),
    ),
  mathJourney: (body?: {
    journey_id?: string;
    certify?: boolean;
    lean_lite?: boolean;
    invent_count?: number;
    seed?: number;
  }) =>
    fetch("/api/math/journey", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || { journey_id: "square" }),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathJourneys: (body?: {
    journey_ids?: string[];
    certify?: boolean;
    lean_lite?: boolean;
    invent_count?: number;
    seed?: number;
  }) =>
    fetch("/api/math/journeys", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathCertificatesExport: (opts?: { sessionId?: string; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.sessionId) params.set("session_id", opts.sessionId);
    if (opts?.limit != null) params.set("limit", String(opts.limit));
    const q = params.toString();
    return fetch(`/api/math/certificates/export${q ? `?${q}` : ""}`, {
      method: "POST",
    }).then((r) => parse<Record<string, unknown>>(r));
  },
  mathSessions: (limit = 50) =>
    fetch(`/api/math/sessions?limit=${limit}`).then((r) =>
      parse<{ count: number; sessions: Record<string, unknown>[]; lab_db?: string }>(r),
    ),
  mathGraph: (sessionId?: string) =>
    fetch(`/api/math/graph${sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : ""}`).then((r) =>
      parse<Record<string, unknown>>(r),
    ),
  mathEvals: (body?: { holdout?: boolean; try_lake?: boolean }) =>
    fetch("/api/math/evals", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || { holdout: true }),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathFrontier: (body: { op: string; payload?: Record<string, unknown> }) =>
    fetch("/api/math/frontier", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathDiscoverSpeak: (body: {
    brief?: Record<string, unknown>;
    expr?: string;
    query?: string;
    abstraction?: string;
  }) =>
    fetch("/api/math/discover/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<{ text: string; source: string; brief?: Record<string, unknown> }>(r)),
  mathCertificateVerify: (body: {
    cert_id?: string;
    left?: string;
    right?: string;
    try_lake?: boolean;
    try_lean_lite?: boolean;
  }) =>
    fetch("/api/math/certificate/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathPreferenceLoop: (body: {
    expr?: string;
    query?: string;
    abstraction?: string;
    seed?: number;
    persist?: boolean;
    export?: boolean;
  }) =>
    fetch("/api/math/discover/preference", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathPreferences: (opts?: { sessionId?: string; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.sessionId) params.set("session_id", opts.sessionId);
    if (opts?.limit != null) params.set("limit", String(opts.limit));
    const q = params.toString();
    return fetch(`/api/math/preferences${q ? `?${q}` : ""}`).then((r) =>
      parse<{ preferences: Record<string, unknown>[]; count: number }>(r),
    );
  },
  mathPreferenceSave: (body: {
    chosen: string;
    rejected: string;
    session_id?: string;
    prompt?: string;
    source?: string;
  }) =>
    fetch("/api/math/preferences", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathPreferencesExport: (opts?: { sessionId?: string; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.sessionId) params.set("session_id", opts.sessionId);
    if (opts?.limit != null) params.set("limit", String(opts.limit));
    const q = params.toString();
    return fetch(`/api/math/preferences/export${q ? `?${q}` : ""}`, {
      method: "POST",
    }).then((r) => parse<Record<string, unknown>>(r));
  },
  mathLeanLite: (body: {
    left: string;
    right: string;
    try_lake?: boolean;
    timeout_s?: number;
  }) =>
    fetch("/api/math/lean/lite", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((r) => parse<Record<string, unknown>>(r)),
  mathGraphFiltered: (opts?: { sessionId?: string; status?: string }) => {
    const params = new URLSearchParams();
    if (opts?.sessionId) params.set("session_id", opts.sessionId);
    if (opts?.status) params.set("status", opts.status);
    const q = params.toString();
    return fetch(`/api/math/graph${q ? `?${q}` : ""}`).then((r) => parse<Record<string, unknown>>(r));
  },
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

export type MathTool = { id: string; group: string; summary: string };
export type MathManifest = {
  name: string;
  role: string;
  version: string;
  priority: string;
  summary: string;
  domains: { id: string; title: string; kinds: number }[];
  tools: MathTool[];
  endpoints: Record<string, string>;
  catalog_count?: number;
  frontier_features_count?: number;
  lab_db?: string;
  mcp?: Record<string, unknown>;
};
export type MathStep = { title: string; latex: string; speak: string };
export type MathDisplay = { label: string; latex: string };
export type MathProblem = {
  id: string;
  domain: string;
  kind: string;
  title: string;
  blurb: string;
  difficulty: number;
  seed: number;
  index: number;
  prompt: string;
  latex: string;
  answer: string;
  answer_latex: string;
  steps: MathStep[];
  speakable: string;
  composition: { role: string; detail: string }[];
  params: Record<string, unknown>;
  value: string | null;
  verified: boolean;
  displays: MathDisplay[];
};
export type MathDomain = {
  id: string;
  title: string;
  blurb: string;
  kinds: { id: string; title: string; blurb: string }[];
};

export type BenchRun = {
  id: string;
  created_at: string;
  voice_id: string;
  text: string;
  summary?: string | null;
  results: Array<(SynthResult & { ok: true }) | { ok: false; backend: string; error: string }>;
};
