import { useCallback, useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import {
  api,
  type Backend,
  type BenchRun,
  type CoachVerdict,
  type EngineStatus,
  type SynthResult,
  type Voice,
  type VoiceCatalog,
  type VoicePreset,
} from "./api";
import { MathPanel } from "./math/MathPanel";
import "./index.css";

type Tab = "studio" | "voices" | "agent" | "math" | "bench";
type Quality = "quality" | "fast";

function formatTime(s: number) {
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${sec.toString().padStart(2, "0")}`;
}

export default function App() {
  const [tab, setTab] = useState<Tab>("studio");
  const [voices, setVoices] = useState<Voice[]>([]);
  const [backends, setBackends] = useState<Backend[]>([]);
  const [engine, setEngine] = useState<EngineStatus | null>(null);
  const [underkeelOk, setUnderkeelOk] = useState<boolean | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [busyLabel, setBusyLabel] = useState("");
  const [toast, setToast] = useState("");

  const refresh = useCallback(async () => {
    const [v, b, u] = await Promise.all([api.voices(), api.backends(), api.underkeel()]);
    setVoices(v.voices);
    setBackends(b.backends);
    setEngine(b.engine);
    setUnderkeelOk(u.ok);
  }, []);

  useEffect(() => {
    refresh().catch((e) => setError(String(e)));
    const id = window.setInterval(() => {
      api.engine().then(setEngine).catch(() => undefined);
    }, 4000);
    return () => window.clearInterval(id);
  }, [refresh]);

  useEffect(() => {
    if (!toast) return;
    const id = window.setTimeout(() => setToast(""), 4200);
    return () => window.clearTimeout(id);
  }, [toast]);

  const defaultVoice = useMemo(
    () => voices.find((v) => v.default) || voices[0] || null,
    [voices],
  );
  const qwen = engine?.["qwen3-tts"];
  const mlx = engine?.mlx;

  return (
    <div className="app-shell">
      <div className="brand-row">
        <div>
          <h1 className="brand">
            Voice <span>Studio</span>
          </h1>
          <p className="tagline">Coach → multi-ref clone → beat cloud on privacy and Metal speed.</p>
        </div>
        <nav className="nav">
          {(["studio", "voices", "agent", "math", "bench"] as Tab[]).map((id) => (
            <button key={id} className={tab === id ? "active" : ""} onClick={() => setTab(id)}>
              {id}
            </button>
          ))}
        </nav>
      </div>

      <div className="statusbar">
        <span className="pill">
          <span className={`dot ${underkeelOk ? "ok" : underkeelOk === false ? "bad" : ""}`} />
          Underkeel {underkeelOk ? "online" : underkeelOk === false ? "offline" : "…"}
        </span>
        <span className="pill">
          <span className={`dot ${mlx?.available ? (mlx.warm ? "ok" : "warn") : "bad"}`} />
          {mlx?.available ? (mlx.warm ? "MLX warm" : "MLX ready") : "MLX missing"}
        </span>
        <span className="pill">
          <span className={`dot ${qwen?.loaded_model ? "ok" : qwen?.loading ? "warn" : ""}`} />
          {qwen?.loading
            ? "PyTorch loading…"
            : qwen?.loaded_model
              ? `PyTorch · ${qwen.device}`
              : "PyTorch cold"}
        </span>
        <button
          className="btn secondary"
          disabled={busy}
          onClick={() => {
            setBusy(true);
            setBusyLabel("Warming MLX 1.7B quality…");
            api
              .preload("quality", "mlx")
              .then((r) => {
                setEngine((e) =>
                  e ? { ...e, mlx: { ...(e.mlx || ({} as EngineStatus["mlx"])!), ...(r.status as object) } } : e,
                );
                setToast("MLX 1.7B warm");
              })
              .catch((e) => setError(String(e)))
              .finally(() => {
                setBusy(false);
                setBusyLabel("");
              });
          }}
        >
          Warm 1.7B
        </button>
      </div>

      {error ? (
        <p className="error">
          {error}
          <button className="btn secondary" style={{ marginLeft: 8 }} onClick={() => setError("")}>
            Dismiss
          </button>
        </p>
      ) : null}
      {busy && busyLabel ? (
        <div className="busy-banner">
          <strong>{busyLabel}</strong>
        </div>
      ) : null}

      {tab === "studio" ? (
        <Studio
          voices={voices}
          defaultVoice={defaultVoice}
          backends={backends}
          busy={busy}
          setBusy={setBusy}
          setBusyLabel={setBusyLabel}
          setError={setError}
          setToast={setToast}
          onCreated={refresh}
        />
      ) : null}
      {tab === "voices" ? (
        <VoicesPanel voices={voices} setError={setError} onChange={refresh} setToast={setToast} />
      ) : null}
      {tab === "agent" ? (
        <AgentPanel
          voices={voices}
          defaultVoice={defaultVoice}
          underkeelOk={!!underkeelOk}
          busy={busy}
          setBusy={setBusy}
          setBusyLabel={setBusyLabel}
          setError={setError}
          setToast={setToast}
          setEngine={setEngine}
        />
      ) : null}
      {tab === "math" ? (
        <MathPanel
          voices={voices}
          defaultVoice={defaultVoice}
          busy={busy}
          setBusy={setBusy}
          setBusyLabel={setBusyLabel}
          setError={setError}
          setToast={setToast}
        />
      ) : null}
      {tab === "bench" ? (
        <BenchPanel
          voices={voices}
          backends={backends}
          defaultVoice={defaultVoice}
          busy={busy}
          setBusy={setBusy}
          setBusyLabel={setBusyLabel}
          setError={setError}
        />
      ) : null}

      {toast ? <div className="toast">{toast}</div> : null}
    </div>
  );
}

function CoachBox({ coach }: { coach: CoachVerdict | null }) {
  if (!coach) return null;
  return (
    <div className={coach.passed ? "busy-banner" : "warn-list"} style={{ listStyle: "none" }}>
      <strong>
        Coach {coach.passed ? "PASS" : "NEEDS WORK"} · score {coach.score}
      </strong>
      {coach.blockers.map((b) => (
        <div key={b}>• {b}</div>
      ))}
      {coach.tips.map((t) => (
        <div key={t} className="muted">
          • {t}
        </div>
      ))}
    </div>
  );
}

function Studio({
  voices,
  defaultVoice,
  backends,
  busy,
  setBusy,
  setBusyLabel,
  setError,
  setToast,
  onCreated,
}: {
  voices: Voice[];
  defaultVoice: Voice | null;
  backends: Backend[];
  busy: boolean;
  setBusy: (v: boolean) => void;
  setBusyLabel: (v: string) => void;
  setError: (v: string) => void;
  setToast: (v: string) => void;
  onCreated: () => Promise<void>;
}) {
  const [name, setName] = useState("My voice");
  const [language] = useState("English");
  const [refText, setRefText] = useState("");
  const [coachScript, setCoachScript] = useState("");
  const [voiceId, setVoiceId] = useState("");
  const [backend, setBackend] = useState("mlx");
  const [quality, setQuality] = useState<Quality>("quality");
  const [bestOf, setBestOf] = useState(2);
  const [text, setText] = useState(
    "This is Voice Studio on my Mac. Private, local, and built to sound like me.",
  );
  const [recording, setRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [level, setLevel] = useState(0);
  const [blob, setBlob] = useState<Blob | null>(null);
  const [blobUrl, setBlobUrl] = useState("");
  const [coach, setCoach] = useState<CoachVerdict | null>(null);
  const [result, setResult] = useState<SynthResult | null>(null);
  const [history, setHistory] = useState<SynthResult[]>([]);
  const mediaRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef(0);
  const timerRef = useRef(0);
  const startedAt = useRef(0);

  useEffect(() => {
    if (defaultVoice && !voiceId) setVoiceId(defaultVoice.id);
  }, [defaultVoice, voiceId]);

  useEffect(() => {
    api.coachScript().then((s) => {
      setCoachScript(s.script);
      if (!refText) setRefText(s.script);
    });
    api.outputs().then((r) => setHistory(r.outputs)).catch(() => undefined);
  }, []);

  useEffect(() => {
    return () => {
      if (blobUrl) URL.revokeObjectURL(blobUrl);
      cancelAnimationFrame(rafRef.current);
      window.clearInterval(timerRef.current);
      audioCtxRef.current?.close().catch(() => undefined);
    };
  }, [blobUrl]);

  async function startRec() {
    setError("");
    setCoach(null);
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const rec = new MediaRecorder(stream);
    chunksRef.current = [];
    rec.ondataavailable = (e) => {
      if (e.data.size) chunksRef.current.push(e.data);
    };
    rec.onstop = () => {
      const b = new Blob(chunksRef.current, { type: "audio/webm" });
      if (blobUrl) URL.revokeObjectURL(blobUrl);
      setBlob(b);
      setBlobUrl(URL.createObjectURL(b));
      stream.getTracks().forEach((t) => t.stop());
      cancelAnimationFrame(rafRef.current);
      window.clearInterval(timerRef.current);
      audioCtxRef.current?.close().catch(() => undefined);
      api
        .analyze(b, refText || coachScript)
        .then((r) => setCoach(r.coach))
        .catch(() => undefined);
    };
    const ctx = new AudioContext();
    const source = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 2048;
    source.connect(analyser);
    audioCtxRef.current = ctx;
    const data = new Uint8Array(analyser.frequencyBinCount);
    const tick = () => {
      analyser.getByteTimeDomainData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128;
        sum += v * v;
      }
      setLevel(Math.min(1, Math.sqrt(sum / data.length) * 4.5));
      rafRef.current = requestAnimationFrame(tick);
    };
    tick();
    startedAt.current = Date.now();
    setElapsed(0);
    timerRef.current = window.setInterval(() => {
      setElapsed((Date.now() - startedAt.current) / 1000);
    }, 200);
    mediaRef.current = rec;
    rec.start();
    setRecording(true);
  }

  function stopRec() {
    mediaRef.current?.stop();
    setRecording(false);
    setLevel(0);
  }

  async function createVoice(force = false) {
    if (!blob) return setError("Record first");
    setBusy(true);
    setBusyLabel("Normalizing + coach check…");
    setError("");
    try {
      const form = new FormData();
      form.append("name", name);
      form.append("language", language);
      form.append("ref_text", refText || coachScript);
      form.append("make_default", "true");
      form.append("auto_transcribe", refText ? "false" : "true");
      form.append("require_coach_pass", force ? "false" : "true");
      form.append("audio", blob, "ref.webm");
      const voice = await api.createVoice(form);
      setVoiceId(voice.id);
      setCoach(voice.coach || null);
      await onCreated();
      setToast(
        `Saved “${voice.name}”` +
          ((voice.ref_count ?? 1) < 2 ? " — record a 2nd 12–20s take next" : ""),
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }

  async function addRef(force = false) {
    if (!blob || !voiceId) return setError("Need a take and a selected voice");
    setBusy(true);
    setBusyLabel("Adding multi-ref clip…");
    try {
      const form = new FormData();
      form.append("ref_text", refText || coachScript);
      form.append("require_coach_pass", force ? "false" : "true");
      form.append("audio", blob, "ref.webm");
      const voice = await api.addRef(voiceId, form);
      setCoach(voice.coach || null);
      await onCreated();
      const n = voice.ref_count ?? 0;
      setToast(
        n >= 2
          ? `Multi-ref ready (${n}) — Bake for quality, then Generate`
          : `Multi-ref count ${n} — add another 12–20s take`,
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }

  async function speak() {
    if (!voiceId) return setError("Select a voice");
    setBusy(true);
    setBusyLabel(
      bestOf > 1
        ? `Best-of-${bestOf} with WER/SIM scoring…`
        : text.trim().length >= 400
          ? "Long-form chunk + stitch on MLX…"
          : quality === "quality"
            ? "Generating 1.7B quality…"
            : "Generating 0.6B fast…",
    );
    try {
      const res = await api.synthesize({
        input: text,
        voice: voiceId,
        model: backend,
        language,
        quality,
        best_of: bestOf,
      });
      setResult(res);
      setHistory((h) => [res, ...h].slice(0, 8));
      const score = res.scores
        ? ` · SIM ${(res.scores.similarity * 100).toFixed(0)}% · WER ${(res.scores.wer * 100).toFixed(1)}%`
        : "";
      setToast(
        `Done ${res.latency_s.toFixed(1)}s · RTF ${res.rtf.toFixed(2)}` +
          (res.ttfa_s != null ? ` · TTFA ${res.ttfa_s.toFixed(2)}s` : "") +
          (res.long_form ? ` · long-form ${res.chunk_count ?? "?"} chunks` : "") +
          (res.human_like_ready === false ? " · add 2×12s refs for human-like" : "") +
          score,
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }

  return (
    <div className="grid-2">
      <section className="panel">
        <h2>Capture coach</h2>
        <p className="lead">
          Human-like needs 12–20s × 2 takes. Coach blocks weak first takes; Add multi-ref for the second.
        </p>
        <div className="field">
          <label>Coach script (read this)</label>
          <textarea value={refText || coachScript} onChange={(e) => setRefText(e.target.value)} />
        </div>
        <div className="field">
          <label>Voice name</label>
          <input value={name} onChange={(e) => setName(e.target.value)} />
        </div>
        <div className="row">
          {!recording ? (
            <button className="btn" onClick={() => startRec().catch((e) => setError(String(e)))}>
              Record
            </button>
          ) : (
            <button className="btn danger" onClick={stopRec}>
              Stop
            </button>
          )}
          {recording ? <span className="timer">{formatTime(elapsed)}</span> : null}
          <span className="muted">Ideal ~0:18</span>
        </div>
        {recording ? (
          <div className="meter">
            <span style={{ width: `${Math.max(4, level * 100)}%` }} />
          </div>
        ) : null}
        {blobUrl ? <audio controls src={blobUrl} /> : null}
        <CoachBox coach={coach} />
        <div className="row" style={{ marginTop: "0.75rem" }}>
          <button className="btn" disabled={!blob || busy} onClick={() => createVoice(false)}>
            Save voice
          </button>
          <button className="btn secondary" disabled={!blob || !voiceId || busy} onClick={() => addRef(false)}>
            Add multi-ref
          </button>
          <button className="btn secondary" disabled={!blob || busy} onClick={() => createVoice(true)}>
            Save anyway
          </button>
        </div>
      </section>

      <section className="panel">
        <h2>Speak</h2>
        <p className="lead">Quality 1.7B by default. Best-of-N scores WER + speaker similarity locally.</p>
        {voiceId && !voices.find((v) => v.id === voiceId)?.human_like_ready ? (
          <div className="warn-list">
            Human-like needs <strong>2× 12–20s</strong> takes → Add multi-ref → Bake for quality.
          </div>
        ) : null}
        <div className="field">
          <label>Voice</label>
          <select value={voiceId} onChange={(e) => setVoiceId(e.target.value)}>
            <option value="">Select…</option>
            {voices.map((v) => (
              <option key={v.id} value={v.id}>
                {v.name}
                {v.default ? " (default)" : ""}
                {v.ref_count ? ` · ${v.ref_count} refs` : ""}
                {v.human_like_ready ? " · human-like" : ""}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Backend</label>
          <select value={backend} onChange={(e) => setBackend(e.target.value)}>
            {backends.map((b) => (
              <option key={b.id} value={b.id} disabled={!b.available}>
                {b.id}
                {!b.available ? " — off" : ""}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Quality</label>
          <div className="seg">
            <button
              className={quality === "quality" ? "on" : ""}
              onClick={() => {
                setQuality("quality");
                if (bestOf < 2) setBestOf(2);
              }}
            >
              Quality 1.7B
            </button>
            <button
              className={quality === "fast" ? "on" : ""}
              onClick={() => {
                setQuality("fast");
                setBestOf(1);
              }}
            >
              Fast 0.6B
            </button>
          </div>
        </div>
        <div className="field">
          <label>Best-of-N</label>
          <div className="seg">
            {[1, 2, 3].map((n) => (
              <button key={n} className={bestOf === n ? "on" : ""} onClick={() => setBestOf(n)}>
                {n}
              </button>
            ))}
          </div>
        </div>
        <div className="field">
          <label>Text</label>
          <textarea value={text} onChange={(e) => setText(e.target.value)} />
        </div>
        <div className="row">
          <button
            className="btn secondary"
            disabled={busy}
            onClick={() =>
              api
                .rewriteSpeech(text)
                .then((r) => setText(r.text))
                .catch((e) => setError(String(e)))
            }
          >
            Rewrite
          </button>
          <button className="btn" disabled={busy || !voiceId} onClick={speak}>
            Generate
          </button>
          <button
            className="btn secondary"
            disabled={busy || !voiceId}
            onClick={() => {
              setBusy(true);
              setBusyLabel("Fast bake: fuse multi-refs + warm 0.6B & 1.7B…");
              setQuality("quality");
              if (bestOf < 2) setBestOf(2);
              api
                .trainVoice({ voice_id: voiceId, quality: "quality", run_lora: false })
                .then((r) => {
                  const bake = r.voice.bake;
                  const tip = bake?.tips?.[0] ? ` · ${bake.tips[0]}` : "";
                  const warmN = bake?.warmed_models?.length ?? (bake?.warm ? 1 : 0);
                  setToast(
                    `Baked fast · ${bake?.ref_count ?? "?"} refs · fused ${bake?.fused_duration_s?.toFixed?.(0) ?? "?"}s · ${warmN} models warm${tip}`,
                  );
                  return onCreated();
                })
                .catch((e) => setError(String(e)))
                .finally(() => {
                  setBusy(false);
                  setBusyLabel("");
                });
            }}
          >
            Bake (fast)
          </button>
        </div>
        {result ? (
          <div style={{ marginTop: "1rem" }}>
            <div className="muted">
              {result.backend} · {result.latency_s.toFixed(2)}s · RTF {result.rtf.toFixed(2)}
              {result.ttfa_s != null ? ` · TTFA ${result.ttfa_s.toFixed(2)}s` : ""}
              {result.long_form ? ` · ${result.chunk_count ?? "?"} chunks` : ""}
              {result.human_like_ready ? " · human-like ready" : ""}
              {result.scores
                ? ` · SIM ${(result.scores.similarity * 100).toFixed(0)}% · WER ${(result.scores.wer * 100).toFixed(1)}%`
                : ""}
            </div>
            <audio controls autoPlay src={result.url} />
          </div>
        ) : null}
        {history.slice(0, 4).map((h) => (
          <div className="history-item" key={h.id}>
            <div className="muted">{(h.text || "").slice(0, 80)}</div>
            <audio controls src={h.url} />
          </div>
        ))}
      </section>
    </div>
  );
}

function VoicesPanel({
  voices,
  setError,
  onChange,
  setToast,
}: {
  voices: Voice[];
  setError: (v: string) => void;
  onChange: () => Promise<void>;
  setToast: (v: string) => void;
}) {
  const [q, setQ] = useState("");
  const [category, setCategory] = useState("");
  const [readyOnly, setReadyOnly] = useState(false);
  const [sort, setSort] = useState<"updated" | "name" | "duration" | "ready">("updated");
  const [catalog, setCatalog] = useState<VoiceCatalog | null>(null);
  const [presets, setPresets] = useState<VoicePreset[]>([]);
  const importRef = useRef<HTMLInputElement | null>(null);

  const loadCatalog = useEffectEvent(() => {
    api
      .voiceCatalog({
        q: q || undefined,
        category: category || undefined,
        ready: readyOnly ? true : undefined,
        sort,
      })
      .then((c) => {
        setCatalog(c);
        setPresets(c.presets || []);
      })
      .catch((e) => setError(String(e)));
  });

  useEffect(() => {
    loadCatalog();
  }, [q, category, readyOnly, sort, voices, loadCatalog]);

  const rows = catalog?.voices ?? voices;

  return (
    <section className="panel">
      <h2>Voice catalogue</h2>
      <p className="lead">
        Search, tag, and import clones. Bake fuses multi-refs and warms MLX — no slow unused LoRA.
      </p>
      <div className="row catalog-toolbar">
        <input
          className="catalog-search"
          placeholder="Search name, tags, language…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
        <select value={category} onChange={(e) => setCategory(e.target.value)}>
          <option value="">All categories</option>
          {(catalog?.facets.categories || []).map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <select value={sort} onChange={(e) => setSort(e.target.value as typeof sort)}>
          <option value="updated">Newest</option>
          <option value="name">Name</option>
          <option value="duration">Longest ref</option>
          <option value="ready">Human-like first</option>
        </select>
        <label className="muted catalog-check">
          <input type="checkbox" checked={readyOnly} onChange={(e) => setReadyOnly(e.target.checked)} />
          Human-like only
        </label>
      </div>
      <div className="row" style={{ marginBottom: "0.75rem" }}>
        <button
          className="btn secondary"
          onClick={() =>
            api
              .seedVoiceCatalog()
              .then((r) => {
                setToast(`Catalogue seeded · ${r.updated.length} updated`);
                return onChange();
              })
              .catch((e) => setError(String(e)))
          }
        >
          Seed categories
        </button>
        <button className="btn secondary" onClick={() => importRef.current?.click()}>
          Import zip
        </button>
        <input
          ref={importRef}
          type="file"
          accept=".zip,application/zip"
          hidden
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (!file) return;
            api
              .importVoice(file)
              .then((v) => {
                setToast(`Imported ${v.name}`);
                return onChange();
              })
              .catch((err) => setError(String(err)));
          }}
        />
        <span className="muted">
          {catalog ? `${catalog.count}/${catalog.total}` : rows.length} voices
          {catalog ? ` · ${catalog.facets.ready} human-like · ${catalog.facets.baked} baked` : ""}
        </span>
      </div>
      {presets.length ? (
        <div className="preset-row">
          {presets.map((p) => (
            <div className="preset-chip" key={p.id} title={p.description}>
              <strong>{p.name}</strong>
              <span className="muted">{p.description}</span>
            </div>
          ))}
        </div>
      ) : null}
      <div className="list">
        {rows.length === 0 ? <p className="muted">No voices match.</p> : null}
        {rows.map((v) => (
          <div className="list-item" key={v.id}>
            <div style={{ flex: 1 }}>
              <strong>{v.name}</strong>
              <div className="muted">
                {v.language}
                {v.category ? ` · ${v.category}` : ""}
                {v.default ? " · default" : ""}
                {v.human_like_ready ? " · human-like" : " · needs 2×12s"}
                {v.bake ? " · baked" : ""}
                {" · "}
                refs {v.ref_count ?? 1}
                {v.audio ? ` · ${v.audio.duration_s.toFixed(1)}s` : ""}
              </div>
              {v.description ? <div className="muted">{v.description}</div> : null}
              {(v.tags || []).length ? (
                <div className="tag-row">
                  {v.tags.map((t) => (
                    <span className="tag" key={t}>
                      {t}
                    </span>
                  ))}
                </div>
              ) : null}
              <audio controls src={`/api/voices/${v.id}/audio`} />
            </div>
            <div className="row">
              {!v.default ? (
                <button
                  className="btn secondary"
                  onClick={() =>
                    api
                      .setDefault(v.id)
                      .then(onChange)
                      .then(() => setToast("Default updated"))
                      .catch((e) => setError(String(e)))
                  }
                >
                  Default
                </button>
              ) : null}
              <a className="btn secondary" href={`/api/voices/${v.id}/export`}>
                Export
              </a>
              <button
                className="btn danger"
                onClick={() => api.deleteVoice(v.id).then(onChange).catch((e) => setError(String(e)))}
              >
                Delete
              </button>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

function AgentPanel({
  voices,
  defaultVoice,
  underkeelOk,
  busy,
  setBusy,
  setBusyLabel,
  setError,
  setToast,
  setEngine,
}: {
  voices: Voice[];
  defaultVoice: Voice | null;
  underkeelOk: boolean;
  busy: boolean;
  setBusy: (v: boolean) => void;
  setBusyLabel: (v: string) => void;
  setError: (v: string) => void;
  setToast: (v: string) => void;
  setEngine: (v: EngineStatus | ((prev: EngineStatus | null) => EngineStatus | null)) => void;
}) {
  const [voiceId, setVoiceId] = useState(defaultVoice?.id || "");
  const [message, setMessage] = useState("Give me a 10-second pep talk before my demo.");
  const [llmModel, setLlmModel] = useState("");
  const [userSaid, setUserSaid] = useState("");
  const [reply, setReply] = useState("");
  const [audioUrl, setAudioUrl] = useState("");
  const [timing, setTiming] = useState("");
  const [recording, setRecording] = useState(false);
  const mediaRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    if (defaultVoice && !voiceId) setVoiceId(defaultVoice.id);
  }, [defaultVoice, voiceId]);

  useEffect(() => {
    api
      .preload("fast", "mlx")
      .then((r) => {
        setEngine((e) =>
          e
            ? {
                ...e,
                mlx: {
                  ...(e.mlx || ({} as NonNullable<EngineStatus["mlx"]>)),
                  ...(r.status as object),
                },
              }
            : e,
        );
      })
      .catch(() => undefined);
    api
      .engine()
      .then((e) => {
        setEngine(e);
        setLlmModel((cur) => cur || e.underkeel_model || "");
      })
      .catch(() => undefined);
  }, [setEngine]);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  function applyTurn(res: { user: string; reply: string; audio: SynthResult }) {
    setUserSaid(res.user);
    setReply(res.reply);
    setAudioUrl(res.audio.url);
    const t =
      `${res.audio.backend} · ${res.audio.latency_s.toFixed(2)}s · RTF ${res.audio.rtf.toFixed(2)}` +
      (res.audio.ttfa_s != null ? ` · TTFA ${res.audio.ttfa_s.toFixed(2)}s` : "") +
      (res.audio.streamed_sentences != null ? ` · ${res.audio.streamed_sentences} sent` : "");
    setTiming(t);
    setToast(`Reply ready · ${t}`);
  }

  async function turn() {
    if (!underkeelOk) return setError("Start Underkeel serve first");
    if (!voiceId) return setError("Pick a cloned voice");
    setBusy(true);
    setBusyLabel("Streaming brain → first sentence on warm MLX 0.6B…");
    try {
      const res = await api.agentTurn({
        message,
        voice: voiceId,
        quality: "fast",
        backend: "mlx",
        llm_model: llmModel || undefined,
      });
      applyTurn(res);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }

  async function startPtt() {
    if (!underkeelOk) return setError("Start Underkeel serve first");
    if (!voiceId) return setError("Pick a cloned voice");
    setError("");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const rec = new MediaRecorder(stream);
    chunksRef.current = [];
    rec.ondataavailable = (e) => {
      if (e.data.size) chunksRef.current.push(e.data);
    };
    rec.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(chunksRef.current, { type: "audio/webm" });
      setBusy(true);
      setBusyLabel("Mic → Whisper → streamed brain → warm MLX 0.6B…");
      api
        .agentVoiceTurn(blob, {
          voice: voiceId,
          quality: "fast",
          backend: "mlx",
          llm_model: llmModel || undefined,
        })
        .then((res) => {
          setMessage(res.user);
          applyTurn(res);
        })
        .catch((e) => setError(String(e)))
        .finally(() => {
          setBusy(false);
          setBusyLabel("");
        });
    };
    mediaRef.current = rec;
    rec.start();
    setRecording(true);
  }

  function stopPtt() {
    mediaRef.current?.stop();
    mediaRef.current = null;
    setRecording(false);
  }

  return (
    <section className="panel">
      <h2>Voice agent</h2>
      <p className="lead">
        Brain = Underkeel (streamed) · Mouth = warm MLX 0.6B. First sentence speaks ASAP; Studio stays on 1.7B for
        quality. Apps can hit <code>/v1/audio/speech</code>.
      </p>
      {!underkeelOk ? (
        <div className="warn-list">Underkeel offline — run the release binary on :11434 / :11435.</div>
      ) : null}
      {voiceId && !voices.find((v) => v.id === voiceId)?.human_like_ready ? (
        <div className="warn-list">
          Selected voice is not human-like ready — record <strong>2× 12–20s</strong> takes in Studio, then Bake.
        </div>
      ) : null}
      <div className="field">
        <label>Voice (mouth)</label>
        <select value={voiceId} onChange={(e) => setVoiceId(e.target.value)}>
          {voices.map((v) => (
            <option key={v.id} value={v.id}>
              {v.name}
              {v.human_like_ready ? " · human-like" : ""}
            </option>
          ))}
        </select>
      </div>
      <div className="field">
        <label>LLM model (brain)</label>
        <input
          value={llmModel}
          onChange={(e) => setLlmModel(e.target.value)}
          placeholder="e.g. Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        />
      </div>
      <div className="field">
        <label>You say</label>
        <textarea value={message} onChange={(e) => setMessage(e.target.value)} />
      </div>
      <div className="row">
        <button className="btn" disabled={busy || !voiceId || recording} onClick={turn}>
          Talk
        </button>
        {!recording ? (
          <button className="btn secondary" disabled={busy || !voiceId} onClick={() => startPtt().catch((e) => setError(String(e)))}>
            Hold to talk
          </button>
        ) : (
          <button className="btn danger" onClick={stopPtt}>
            Stop & send
          </button>
        )}
      </div>
      {userSaid || reply ? (
        <div style={{ marginTop: "1rem" }}>
          {userSaid ? (
            <>
              <div className="muted">You</div>
              <p>{userSaid}</p>
            </>
          ) : null}
          {reply ? (
            <>
              <div className="muted">Assistant {timing ? `· ${timing}` : ""}</div>
              <p>{reply}</p>
              {audioUrl ? <audio controls autoPlay src={audioUrl} /> : null}
            </>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

function BenchPanel({
  voices,
  backends,
  defaultVoice,
  busy,
  setBusy,
  setBusyLabel,
  setError,
}: {
  voices: Voice[];
  backends: Backend[];
  defaultVoice: Voice | null;
  busy: boolean;
  setBusy: (v: boolean) => void;
  setBusyLabel: (v: string) => void;
  setError: (v: string) => void;
}) {
  const [voiceId, setVoiceId] = useState(defaultVoice?.id || "");
  const [text, setText] = useState("");
  const [selected, setSelected] = useState<string[]>(["qwen3-tts", "underkeel"]);
  const [run, setRun] = useState<BenchRun | null>(null);

  useEffect(() => {
    if (defaultVoice && !voiceId) setVoiceId(defaultVoice.id);
  }, [defaultVoice, voiceId]);

  useEffect(() => {
    api
      .benchScripts()
      .then((s) => setText(s.scripts[0]?.text || ""))
      .catch((e) => setError(String(e)));
  }, [setError]);

  async function runBench() {
    if (!voiceId) return setError("Pick a voice");
    setBusy(true);
    setBusyLabel("Bench running…");
    try {
      const res = await api.runBench({
        voice_id: voiceId,
        text,
        backends: selected,
        summarize: true,
      });
      setRun(res);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }

  return (
    <section className="panel">
      <h2>Model bench</h2>
      <p className="lead">Same script, same voice — latency and A/B audio.</p>
      <div className="grid-2">
        <div>
          <div className="field">
            <label>Voice</label>
            <select value={voiceId} onChange={(e) => setVoiceId(e.target.value)}>
              {voices.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>Script</label>
            <textarea value={text} onChange={(e) => setText(e.target.value)} />
          </div>
          <div className="row">
            {backends.map((b) => (
              <label key={b.id} style={{ display: "flex", gap: 6, alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={selected.includes(b.id)}
                  onChange={(e) =>
                    setSelected((prev) =>
                      e.target.checked ? [...prev, b.id] : prev.filter((x) => x !== b.id),
                    )
                  }
                />
                {b.id}
              </label>
            ))}
          </div>
          <button className="btn" style={{ marginTop: 12 }} disabled={busy} onClick={runBench}>
            Run
          </button>
        </div>
        <div>
          {run ? (
            <>
              {run.summary ? <p className="muted">{run.summary}</p> : null}
              <table>
                <thead>
                  <tr>
                    <th>Backend</th>
                    <th>Latency</th>
                    <th>RTF</th>
                    <th>Audio</th>
                  </tr>
                </thead>
                <tbody>
                  {run.results.map((row, i) =>
                    row.ok ? (
                      <tr key={i}>
                        <td>{row.backend}</td>
                        <td>{row.latency_s.toFixed(2)}s</td>
                        <td>{row.rtf.toFixed(2)}</td>
                        <td>
                          <audio controls src={row.url} />
                        </td>
                      </tr>
                    ) : (
                      <tr key={i}>
                        <td>{row.backend}</td>
                        <td colSpan={3} className="error">
                          {row.error}
                        </td>
                      </tr>
                    ),
                  )}
                </tbody>
              </table>
            </>
          ) : (
            <p className="muted">No run yet.</p>
          )}
        </div>
      </div>
    </section>
  );
}
