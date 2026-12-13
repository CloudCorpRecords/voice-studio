import { useEffect, useMemo, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  api,
  type MathDomain,
  type MathManifest,
  type MathProblem,
  type MathTool,
  type Voice,
} from "../api";

function Tex({ tex, display = false }: { tex: string; display?: boolean }) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, { throwOnError: false, displayMode: display });
    } catch {
      return "";
    }
  }, [display, tex]);
  if (!html) return <span className={display ? "math-display" : undefined}>{tex}</span>;
  return (
    <span
      className={display ? "math-display" : undefined}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

function JsonBlock({ value }: { value: unknown }) {
  return <pre className="math-json">{JSON.stringify(value, null, 2)}</pre>;
}

export function MathPanel({
  voices,
  defaultVoice,
  busy,
  setBusy,
  setBusyLabel,
  setError,
  setToast,
}: {
  voices: Voice[];
  defaultVoice: Voice | null;
  busy: boolean;
  setBusy: (v: boolean) => void;
  setBusyLabel: (v: string) => void;
  setError: (v: string) => void;
  setToast: (v: string) => void;
}) {
  const [manifest, setManifest] = useState<MathManifest | null>(null);
  const [tools, setTools] = useState<MathTool[]>([]);
  const [catalog, setCatalog] = useState<MathDomain[]>([]);
  const [picked, setPicked] = useState<string[]>([]);
  const [difficulty, setDifficulty] = useState(3);
  const [depth, setDepth] = useState(2);
  const [count, setCount] = useState(4);
  const [seedText, setSeedText] = useState("");
  const [problems, setProblems] = useState<MathProblem[]>([]);
  const [filterDomain, setFilterDomain] = useState<string>("all");
  const [showAnswers, setShowAnswers] = useState(true);
  const [includeExtract, setIncludeExtract] = useState(true);
  const [openSteps, setOpenSteps] = useState<Record<string, boolean>>({});
  const [voiceId, setVoiceId] = useState(defaultVoice?.id ?? "");
  const [audioUrl, setAudioUrl] = useState("");
  const [spoken, setSpoken] = useState("");
  const [lastMeta, setLastMeta] = useState<{ seed: number; depth: number; difficulty: number } | null>(
    null,
  );

  // Agent / research console
  const [computeOp, setComputeOp] = useState("diff");
  const [computeExpr, setComputeExpr] = useState("x**3 + 2*x");
  const [extractExpr, setExtractExpr] = useState("x**2 + 3*x + 2");
  const [verifyLeft, setVerifyLeft] = useState("(x+1)**2");
  const [verifyRight, setVerifyRight] = useState("x**2 + 2*x + 1");
  const [createKind, setCreateKind] = useState("polynomial");
  const [agentQuestion, setAgentQuestion] = useState(
    "What exact computations should I run next on this object?",
  );
  const [researchOut, setResearchOut] = useState<unknown>(null);
  const [labExpr, setLabExpr] = useState("(x+1)**2");
  const [labQuery, setLabQuery] = useState("identity expand");
  const [labAbstraction, setLabAbstraction] = useState<"soft" | "medium" | "hard" | "extreme">("hard");
  const [labSessionId, setLabSessionId] = useState("");
  const [spokenBrief, setSpokenBrief] = useState("");
  const [graphStatus, setGraphStatus] = useState<"all" | "open" | "proven" | "refuted" | "likely">("all");
  const [graphNodes, setGraphNodes] = useState<Record<string, unknown>[]>([]);
  const [pipelineAudio, setPipelineAudio] = useState("");
  const [lastCert, setLastCert] = useState<Record<string, unknown> | null>(null);
  const [duel, setDuel] = useState<{ a: string; b: string; prompt: string } | null>(null);
  const [duelPicked, setDuelPicked] = useState<"a" | "b" | null>(null);
  const [atelierBeat, setAtelierBeat] = useState("");
  const [showLabTools, setShowLabTools] = useState(false);
  const [certVault, setCertVault] = useState<Record<string, unknown>[]>([]);
  const [prefCount, setPrefCount] = useState(0);
  const [sessions, setSessions] = useState<Record<string, unknown>[]>([]);
  const [underkeelOk, setUnderkeelOk] = useState<boolean | null>(null);
  const [exportHint, setExportHint] = useState("");
  const [vaultQ, setVaultQ] = useState("");
  const [vaultStatus, setVaultStatus] = useState("");
  const [journeys, setJourneys] = useState<
    Array<{
      id?: string;
      label: string;
      expr: string;
      query: string;
      right?: string;
      abstraction?: string;
    }>
  >([]);
  const [tasteHistory, setTasteHistory] = useState<Record<string, unknown>[]>([]);

  async function refreshVault(filter?: { q?: string; status?: string }) {
    const q = filter?.q ?? vaultQ;
    const status = filter?.status ?? vaultStatus;
    try {
      const [certs, prefs, studio] = await Promise.all([
        api.mathCertificates({
          limit: 24,
          q: q.trim() || undefined,
          status: status || undefined,
        }),
        api.mathPreferences({ limit: 200 }),
        api.mathStudio().catch(() => null),
      ]);
      const rows = (certs.certificates || []) as Record<string, unknown>[];
      setCertVault(rows);
      setPrefCount(prefs.count || studio?.preferences || 0);
      if (studio?.recent_sessions) setSessions(studio.recent_sessions);
      if (studio?.recent_preferences) setTasteHistory(studio.recent_preferences);
      else if (prefs.preferences) setTasteHistory(prefs.preferences.slice(0, 6));
      if (studio?.journeys?.length) setJourneys(studio.journeys);
      if (studio?.underkeel) setUnderkeelOk(Boolean(studio.underkeel.ok));
      if (studio?.exports?.underkeel_prefs) {
        const seals =
          studio.exports.certificate_count != null || studio.exports.certificates
            ? " · seals JSONL"
            : "";
        setExportHint(
          `${studio.exports.count ?? 0} pairs → underkeel_prefs.jsonl` +
            seals +
            (studio.underkeel?.ok ? " · brain online" : " · brain offline (pack still local)"),
        );
      }
    } catch {
      /* ignore vault miss while API warms */
    }
  }

  useEffect(() => {
    Promise.all([api.mathManifest(), api.mathDomains(), api.mathTools()])
      .then(([man, domains, toolRes]) => {
        setManifest(man);
        setCatalog(domains.domains);
        setPicked(domains.domains.map((domain) => domain.id));
        setTools(toolRes.tools);
        if (toolRes.tools[0]) setComputeOp(toolRes.tools[0].id);
      })
      .catch((err: unknown) => setError(String(err)));
    void refreshVault();
  }, [setError]);

  useEffect(() => {
    if (!voiceId && defaultVoice) setVoiceId(defaultVoice.id);
  }, [defaultVoice, voiceId]);

  const selected = useMemo(() => new Set(picked), [picked]);
  const visible = useMemo(
    () => (filterDomain === "all" ? problems : problems.filter((item) => item.domain === filterDomain)),
    [filterDomain, problems],
  );
  const filterOptions = useMemo(() => Array.from(new Set(problems.map((item) => item.domain))), [problems]);

  function toggleDomain(id: string) {
    setPicked((current) =>
      current.includes(id) ? current.filter((item) => item !== id) : [...current, id],
    );
  }

  async function runResearch<T>(label: string, fn: () => Promise<T>) {
    setBusy(true);
    setBusyLabel(label);
    setError("");
    try {
      const result = await fn();
      setResearchOut(result);
      setToast(label);
      return result;
    } catch (err) {
      setError(String(err));
      return undefined;
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }

  async function generate(nextSeed?: string) {
    if (picked.length === 0) {
      setError("Pick at least one domain.");
      return;
    }
    const raw = (nextSeed ?? seedText).trim();
    const seed = raw ? Number(raw) : undefined;
    if (raw && !Number.isInteger(seed)) {
      setError("Seed must be an integer.");
      return;
    }
    setBusy(true);
    setBusyLabel("Generating research corpus…");
    setError("");
    try {
      const res = await api.mathGenerate({
        domains: picked,
        difficulty,
        count,
        composition_depth: depth,
        seed,
        include_extract: includeExtract,
      });
      setProblems(res.problems);
      setSeedText(String(res.seed));
      setLastMeta({ seed: res.seed, depth: res.composition_depth, difficulty: res.difficulty });
      setOpenSteps({});
      setFilterDomain("all");
      setResearchOut(res);
      setToast(`Corpus seed ${res.seed} · ${res.problems.length} verified`);
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }

  async function speak(text: string, label: string) {
    if (!voiceId) {
      setError("Create a voice before speaking.");
      return;
    }
    setBusy(true);
    setBusyLabel(label);
    setError("");
    try {
      const result = await api.synthesize({
        input: text,
        voice: voiceId,
        model: "mlx",
        quality: "fast",
      });
      setAudioUrl(result.url);
      setSpoken(text);
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }

  async function tutor(problem: MathProblem) {
    setBusy(true);
    setBusyLabel("Writing a spoken lesson…");
    setError("");
    try {
      const lesson = await api.mathLesson(problem);
      setSpoken(lesson.text);
      if (!voiceId) {
        setToast(lesson.source === "underkeel" ? "Lesson ready" : "Local lesson script");
        setBusy(false);
        setBusyLabel("");
        return;
      }
      setBusyLabel("Synthesizing the lesson…");
      const result = await api.synthesize({
        input: lesson.text,
        voice: voiceId,
        model: "mlx",
        quality: "fast",
      });
      setAudioUrl(result.url);
      setToast(lesson.source === "underkeel" ? "Underkeel lesson" : "Local lesson script");
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }

  async function exportProblem(problem: MathProblem) {
    await runResearch("Export pack", () => api.mathExport(problem));
  }

  async function exportAll() {
    if (visible.length === 0) return;
    await runResearch(`Export ${visible.length} packs`, () => api.mathExportBatch(visible));
  }

  async function copyJson(value: unknown, label: string) {
    try {
      await navigator.clipboard.writeText(JSON.stringify(value, null, 2));
      setToast(`Copied ${label}`);
    } catch (err) {
      setError(String(err));
    }
  }

  function setAllSteps(open: boolean) {
    const next: Record<string, boolean> = {};
    for (const problem of visible) next[problem.id] = open;
    setOpenSteps(next);
  }

  async function beginAtelier() {
    await runResearch("atelier ritual", async () => {
      setAtelierBeat("Discovering…");
      setDuelPicked(null);
      const loop = await api.mathDiscoverLoop({
        expr: labExpr,
        query: labQuery,
        abstraction: labAbstraction,
        invent_count: 6,
        session_id: labSessionId || undefined,
      });
      const sid = String((loop as { session_id?: string }).session_id || "");
      if (sid) setLabSessionId(sid);
      const brief = (loop as { brief?: Record<string, unknown> }).brief;
      const verified = ((loop as { verified?: Array<{ status?: string; right?: string }> }).verified ||
        []) as Array<{ status?: string; right?: string }>;
      const proven = verified.find((item) => item.status === "proven");

      setAtelierBeat("Sealing certificate…");
      const cert =
        proven?.right != null
          ? await api.mathCertificate({
              left: labExpr,
              right: String(proven.right),
              session_id: sid || undefined,
            })
          : await api.mathCertificate({
              left: labExpr,
              right: verifyRight,
              session_id: sid || undefined,
            });
      setLastCert(cert as Record<string, unknown>);

      setAtelierBeat("Checking Lean lite…");
      const verify = await api.mathCertificateVerify({
        cert_id: String((cert as { id?: string }).id || ""),
        try_lake: false,
        try_lean_lite: true,
      });

      setAtelierBeat("Composing briefs…");
      const spoken = await api.mathDiscoverSpeak({
        brief: brief || undefined,
        expr: labExpr,
        query: labQuery,
        abstraction: labAbstraction,
      });
      setSpokenBrief(spoken.text);

      const pref = await api.mathPreferenceLoop({
        expr: labExpr,
        query: labQuery,
        abstraction: labAbstraction,
        persist: true,
        export: true,
      });
      const pair = (pref as { pair?: { chosen?: { text?: string }; rejected?: { text?: string } } }).pair;
      const chosen = String(pair?.chosen?.text || spoken.text || "");
      const rejected = String(pair?.rejected?.text || "Weaker draft without a certificate.");
      setDuel({ a: chosen, b: rejected, prompt: labQuery || labExpr });

      const graph = await api.mathGraphFiltered({
        sessionId: sid || undefined,
        status: graphStatus === "all" ? undefined : graphStatus,
      });
      setGraphNodes(((graph.nodes as Record<string, unknown>[]) || []).slice(0, 40));
      setAtelierBeat("Ready — pick the brief you prefer");
      await refreshVault();
      return { loop, cert, verify, spoken, pref, graph };
    });
  }

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key === "Enter" && (event.metaKey || event.ctrlKey) && !busy) {
        event.preventDefault();
        void beginAtelier();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, labExpr, labQuery, labAbstraction, labSessionId, verifyRight, graphStatus]);

  async function pickDuel(side: "a" | "b") {
    if (!duel) return;
    setDuelPicked(side);
    const chosen = side === "a" ? duel.a : duel.b;
    const rejected = side === "a" ? duel.b : duel.a;
    await runResearch("save preference", async () => {
      const saved = await api.mathPreferenceSave({
        chosen,
        rejected,
        session_id: labSessionId || undefined,
        prompt: duel.prompt,
        source: "human_duel",
      });
      const exportInfo = (saved as { export?: { underkeel_path?: string; count?: number } }).export;
      setAtelierBeat(
        exportInfo?.underkeel_path
          ? `Taste saved · Underkeel pack ready (${exportInfo.count ?? "?"} pairs)`
          : "Taste saved locally — fuels your next RLHF loop, free forever",
      );
      await refreshVault();
      return saved;
    });
  }

  function downloadBlob(filename: string, body: string, type: string) {
    const blob = new Blob([body], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function downloadCert() {
    if (!lastCert) return;
    downloadBlob(
      `certificate-${String(lastCert.id || "math")}.json`,
      JSON.stringify(lastCert, null, 2),
      "application/json",
    );
    setToast("Certificate kept");
  }

  function downloadLean() {
    if (!lastCert) return;
    downloadBlob(
      `${String(lastCert.id || "claim")}.lean`,
      String(lastCert.lean_stub || "-- empty stub\n"),
      "text/plain",
    );
    setToast("Lean stub kept");
  }

  return (
    <section className="panel math-atelier">
      <header className="math-hero">
        <p className="math-kicker">Local atelier · no account · yours forever</p>
        <h2>Math Creator</h2>
        <p className="lead">
          Invent, certify, and taste-test research math on your machine. Premium feel, zero
          subscription — run <code>./lab start</code> and keep every certificate.
        </p>
        {manifest ? (
          <div className="math-meta">
            <span className="chip on">v{manifest.version}</span>
            <span className="chip">{tools.length} agent tools</span>
            <span className="chip">{manifest.catalog_count ?? "?"} formulas</span>
            <span className="chip">{certVault.length} seals kept</span>
            <span className="chip">{prefCount} taste pairs</span>
            <span className={`chip${underkeelOk ? " on" : ""}`}>
              {underkeelOk === null ? "brain …" : underkeelOk ? "brain online" : "brain offline"}
            </span>
          </div>
        ) : null}
        {exportHint ? <p className="math-export-hint">{exportHint}</p> : null}
      </header>

      <div className="math-vault" aria-label="Certificate vault">
        <p className="math-vault-label">Your vault · local seals</p>
        <div className="math-vault-tools">
          <input
            type="search"
            value={vaultQ}
            placeholder="Filter id / claim / status"
            onChange={(event) => setVaultQ(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                void refreshVault({ q: vaultQ, status: vaultStatus });
              }
            }}
          />
          <select
            value={vaultStatus}
            onChange={(event) => {
              setVaultStatus(event.target.value);
              void refreshVault({ q: vaultQ, status: event.target.value });
            }}
          >
            {(["", "proven", "likely", "refuted", "unknown"] as const).map((status) => (
              <option key={status || "all"} value={status}>
                {status || "all"}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn secondary"
            disabled={busy}
            onClick={() => void refreshVault({ q: vaultQ, status: vaultStatus })}
          >
            Search
          </button>
        </div>
        {certVault.length > 0 ? (
          <div className="math-vault-row">
            {certVault.slice(0, 12).map((cert) => (
              <button
                key={String(cert.id)}
                type="button"
                className="math-vault-seal"
                onClick={() =>
                  void runResearch("open seal", async () => {
                    const full = await api.mathCertificateGet(String(cert.id));
                    setLastCert(full);
                    const left = String(full.claim_left || "");
                    const right = String(full.claim_right || "");
                    if (left) setLabExpr(left);
                    if (right) setVerifyRight(right);
                    setToast(`Opened seal ${String(cert.id)}`);
                    return full;
                  })
                }
              >
                <span className="math-vault-status">{String(cert.status)}</span>
                <span className="math-vault-id">{String(cert.id)}</span>
                {cert.claim_left ? (
                  <span className="math-vault-claim">
                    {String(cert.claim_left).slice(0, 28)}
                    {cert.claim_right ? ` ≅ ${String(cert.claim_right).slice(0, 20)}` : ""}
                  </span>
                ) : null}
              </button>
            ))}
          </div>
        ) : (
          <div className="math-empty">
            <p className="math-empty-title">
              {vaultQ || vaultStatus ? "No seals match" : "Your vault is empty — in the best way"}
            </p>
            <p className="muted">
              {vaultQ || vaultStatus
                ? "Clear the filter or begin a new discovery."
                : "Begin discovery to seal your first certificate. Everything stays on this Mac."}
            </p>
          </div>
        )}
      </div>

      {tasteHistory.length > 0 ? (
        <div className="math-taste" aria-label="Preference history">
          <p className="math-vault-label">Taste history · recent duels</p>
          <div className="math-taste-row">
            {tasteHistory.slice(0, 4).map((pref) => (
              <article key={String(pref.id)} className="math-taste-card">
                <strong>{String(pref.chosen || "").slice(0, 100) || "—"}</strong>
                <span className="muted">over {String(pref.rejected || "").slice(0, 70) || "—"}</span>
              </article>
            ))}
          </div>
        </div>
      ) : null}

      {sessions.length > 0 ? (
        <div className="math-story" aria-label="Research sessions">
          <p className="math-vault-label">Session story</p>
          <ol className="math-story-list">
            {sessions.slice(0, 5).map((session) => (
              <li key={String(session.id)}>
                <button
                  type="button"
                  className="math-story-item"
                  onClick={() => {
                    setLabSessionId(String(session.id));
                    setToast(`Session ${String(session.id)} loaded`);
                  }}
                >
                  <strong>{String(session.title || session.id)}</strong>
                  <span className="muted">{String(session.goal || "research")}</span>
                </button>
              </li>
            ))}
          </ol>
        </div>
      ) : null}

      <div className="math-card math-ritual">
        <h3>Atelier ritual</h3>
        <p className="muted">
          One gesture: discover → seal a certificate → Lean-lite check → preference duel. Everything
          stays in <code>math_lab/</code>.
        </p>
        <p className="muted" style={{ margin: "0 0 0.35rem" }}>
          Click to load · ⌥/Alt-click to run sealed
        </p>
        <div className="math-seed-row" aria-label="Starter journeys">
          {(journeys.length
            ? journeys
            : [
                {
                  id: "square",
                  expr: "(x+1)**2",
                  query: "expand square",
                  label: "Square",
                  right: "x**2+2*x+1",
                  abstraction: "soft",
                },
                {
                  id: "difference",
                  expr: "(x-1)*(x+1)",
                  query: "difference of squares",
                  label: "Difference",
                  right: "x**2-1",
                  abstraction: "soft",
                },
                {
                  id: "trig1",
                  expr: "sin(x)**2+cos(x)**2",
                  query: "pythagoras",
                  label: "Trig 1",
                  right: "1",
                  abstraction: "medium",
                },
                {
                  id: "cube",
                  expr: "x**3-1",
                  query: "factor cube",
                  label: "Cube",
                  right: "(x-1)*(x**2+x+1)",
                  abstraction: "hard",
                },
              ]
          ).map((seed) => (
            <button
              key={seed.label}
              type="button"
              className="math-seed-chip"
              disabled={busy}
              title="Click to load · ⌥/Alt-click to run"
              onClick={(event) => {
                setLabExpr(seed.expr);
                setLabQuery(seed.query);
                if (seed.right) setVerifyRight(seed.right);
                if (
                  seed.abstraction === "soft" ||
                  seed.abstraction === "medium" ||
                  seed.abstraction === "hard" ||
                  seed.abstraction === "extreme"
                ) {
                  setLabAbstraction(seed.abstraction);
                }
                if (!event.altKey) return;
                void runResearch("journey " + seed.label, async () => {
                  setAtelierBeat(`Running journey ${seed.label}…`);
                  const trip = await api.mathJourney({
                    journey_id: ("id" in seed && seed.id) || seed.label,
                    invent_count: 4,
                    lean_lite: true,
                  });
                  const cert = trip.certificate as Record<string, unknown> | undefined;
                  if (cert) setLastCert(cert);
                  const status = String(
                    (trip.value as { status?: string } | undefined)?.status || "done",
                  );
                  setAtelierBeat(`Journey ${seed.label} · ${status}`);
                  await refreshVault();
                  return trip;
                });
              }}
            >
              {seed.label}
            </button>
          ))}
        </div>
        <div className="grid-2">
          <label className="field">
            Seed expression
            <input type="text" value={labExpr} onChange={(event) => setLabExpr(event.target.value)} />
          </label>
          <label className="field">
            Topic
            <input type="text" value={labQuery} onChange={(event) => setLabQuery(event.target.value)} />
          </label>
        </div>
        <div className="grid-2">
          <label className="field">
            Abstraction
            <select
              value={labAbstraction}
              onChange={(event) =>
                setLabAbstraction(event.target.value as "soft" | "medium" | "hard" | "extreme")
              }
            >
              {(["soft", "medium", "hard", "extreme"] as const).map((level) => (
                <option key={level} value={level}>
                  {level}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Session
            <input
              type="text"
              value={labSessionId}
              onChange={(event) => setLabSessionId(event.target.value)}
              placeholder="opens automatically"
            />
          </label>
        </div>
        <div className="math-cta-row">
          <button className="btn math-cta" type="button" disabled={busy} onClick={() => void beginAtelier()}>
            Begin discovery
          </button>
          <span className="muted" style={{ alignSelf: "center" }}>
            ⌘/Ctrl+Enter
          </span>
          <button
            className="btn secondary"
            type="button"
            disabled={busy || !spokenBrief || !voiceId}
            onClick={() =>
              void runResearch("speak atelier brief", async () => {
                const synth = await api.synthesize({
                  input: spokenBrief,
                  voice: voiceId,
                  model: "mlx",
                  quality: "fast",
                });
                setPipelineAudio(synth.url);
                return synth;
              })
            }
          >
            Speak with clone
          </button>
        </div>
        {atelierBeat ? <p className="math-beat" aria-live="polite">{atelierBeat}</p> : null}

        {lastCert ? (
          <article className="math-seal">
            <div className="math-seal-mark" aria-hidden="true" />
            <div>
              <p className="math-seal-label">Certificate</p>
              <p className="math-seal-status">{String(lastCert.status || "sealed")}</p>
              <p className="muted">
                {String(lastCert.claim_left || lastCert.left || labExpr)} ≅{" "}
                {String(lastCert.claim_right || lastCert.right || verifyRight)}
              </p>
              <p className="muted">id {String(lastCert.id || "—")}</p>
              {lastCert.lean_stub ? (
                <pre className="math-lean-preview">{String(lastCert.lean_stub)}</pre>
              ) : null}
              <div className="row" style={{ marginTop: "0.55rem" }}>
                <button
                  className="btn secondary"
                  type="button"
                  onClick={() => {
                    const left = String(lastCert.claim_left || lastCert.left || "");
                    const right = String(lastCert.claim_right || lastCert.right || "");
                    if (left) setLabExpr(left);
                    if (right) setVerifyRight(right);
                    setLabQuery(`replay ${String(lastCert.id || "")}`);
                    if (lastCert.session_id) setLabSessionId(String(lastCert.session_id));
                    setAtelierBeat("Ritual loaded from seal — Begin or ⌘/Ctrl+Enter");
                    setToast("Seal replayed into ritual");
                  }}
                >
                  Replay into ritual
                </button>
                <button className="btn secondary" type="button" onClick={downloadCert}>
                  Keep JSON
                </button>
                <button
                  className="btn secondary"
                  type="button"
                  onClick={downloadLean}
                  disabled={!lastCert.lean_stub}
                >
                  Keep Lean
                </button>
              </div>
            </div>
          </article>
        ) : null}

        {duel ? (
          <div className="math-duel">
            <p className="math-duel-title">Which brief should train your taste?</p>
            <div className="math-duel-grid">
              <button
                type="button"
                className={`math-duel-card${duelPicked === "a" ? " picked" : ""}`}
                disabled={busy}
                onClick={() => void pickDuel("a")}
              >
                <span className="math-duel-tag">Proven tone</span>
                <span>{duel.a}</span>
              </button>
              <button
                type="button"
                className={`math-duel-card${duelPicked === "b" ? " picked" : ""}`}
                disabled={busy}
                onClick={() => void pickDuel("b")}
              >
                <span className="math-duel-tag">Weaker draft</span>
                <span>{duel.b}</span>
              </button>
            </div>
          </div>
        ) : null}

        {spokenBrief && !duel ? <p className="muted math-brief">{spokenBrief}</p> : null}
        {pipelineAudio ? <audio controls src={pipelineAudio} className="math-audio" /> : null}

        {graphNodes.length > 0 ? (
          <div className="math-graph-strip">
            <p className="muted">Theorem trail · {graphNodes.length} nodes</p>
            <ul className="math-steps">
              {graphNodes.slice(0, 8).map((node) => (
                <li key={String(node.id)}>
                  <strong>{String(node.status)}</strong> · {String(node.label)}
                </li>
              ))}
            </ul>
          </div>
        ) : null}

        <div className="grid-2" style={{ marginTop: "0.85rem" }}>
          <label className="field">
            Graph filter
            <select
              value={graphStatus}
              onChange={(event) =>
                setGraphStatus(event.target.value as "all" | "open" | "proven" | "refuted" | "likely")
              }
            >
              {(["all", "open", "proven", "refuted", "likely"] as const).map((status) => (
                <option key={status} value={status}>
                  {status}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Voice for speak
            <select value={voiceId} onChange={(event) => setVoiceId(event.target.value)}>
              {voices.length === 0 ? <option value="">No clone yet</option> : null}
              {voices.map((voice) => (
                <option key={voice.id} value={voice.id}>
                  {voice.name || voice.id}
                </option>
              ))}
            </select>
          </label>
        </div>

        <button
          className="btn secondary math-tools-toggle"
          type="button"
          onClick={() => setShowLabTools((open) => !open)}
        >
          {showLabTools ? "Hide lab tools" : "More lab tools"}
        </button>
        {showLabTools ? (
          <div className="row math-tools-extra">
            <button
              className="btn secondary"
              type="button"
              disabled={busy}
              onClick={() =>
                void runResearch("discover loop", async () => {
                  const out = await api.mathDiscoverLoop({
                    expr: labExpr,
                    query: labQuery,
                    abstraction: labAbstraction,
                    invent_count: 6,
                    session_id: labSessionId || undefined,
                  });
                  const sid = String((out as { session_id?: string }).session_id || "");
                  if (sid) setLabSessionId(sid);
                  return out;
                })
              }
            >
              Discover loop
            </button>
            <button
              className="btn secondary"
              type="button"
              disabled={busy}
              onClick={() =>
                void runResearch("semantic", () =>
                  api.mathSemantic({ query: labQuery, expr: labExpr, limit: 12 }),
                )
              }
            >
              Semantic
            </button>
            <button
              className="btn secondary"
              type="button"
              disabled={busy}
              onClick={() =>
                void runResearch("abstract", () =>
                  api.mathAbstract({ expr: labExpr, abstraction: labAbstraction }),
                )
              }
            >
              Abstract
            </button>
            <button
              className="btn secondary"
              type="button"
              disabled={busy}
              onClick={() => void runResearch("playbook", () => api.mathPlaybook())}
            >
              Playbook
            </button>
            <button
              className="btn secondary"
              type="button"
              disabled={busy}
              onClick={() => void runResearch("sessions", () => api.mathSessions())}
            >
              Sessions
            </button>
            <button
              className="btn secondary"
              type="button"
              disabled={busy}
              onClick={() => void runResearch("agent evals", () => api.mathEvals())}
            >
              Evals
            </button>
            <button
              className="btn secondary"
              type="button"
              disabled={busy}
              onClick={() =>
                void runResearch("frontier Hopf", () =>
                  api.mathFrontier({ op: "homotopy_sphere_group", payload: { k: 3, n: 2 } }),
                )
              }
            >
              Frontier π₃(S²)
            </button>
            <button
              className="btn secondary"
              type="button"
              disabled={busy}
              onClick={() =>
                void runResearch("export prefs", async () => {
                  const out = await api.mathPreferencesExport();
                  setExportHint(
                    `Pack ready · ${String((out as { count?: number }).count ?? "?")} pairs → underkeel_prefs.jsonl`,
                  );
                  await refreshVault();
                  return out;
                })
              }
            >
              Refresh Underkeel pack
            </button>
            <button
              className="btn secondary"
              type="button"
              disabled={busy}
              onClick={() =>
                void runResearch("export certificates", () => api.mathCertificatesExport())
              }
            >
              Export seals
            </button>
          </div>
        ) : null}
      </div>

      <div className="math-card">
        <h3>Research console</h3>
        <p className="muted">Direct calls into the agent API — compute, extract, verify, create, ask.</p>
        <div className="grid-2">
          <label className="field">
            Compute op
            <select value={computeOp} onChange={(event) => setComputeOp(event.target.value)}>
              {tools.map((tool) => (
                <option key={tool.id} value={tool.id}>
                  {tool.group}/{tool.id}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Expression
            <input type="text" value={computeExpr} onChange={(event) => setComputeExpr(event.target.value)} />
          </label>
        </div>
        <div className="row">
          <button
            className="btn"
            type="button"
            disabled={busy}
            onClick={() =>
              void runResearch("compute", () =>
                api.mathCompute({
                  op: computeOp,
                  payload:
                    computeOp === "matrix"
                      ? { action: "det", matrix: [[1, 2], [3, 4]] }
                      : computeOp === "integrate"
                        ? { expr: computeExpr, symbol: "x" }
                        : computeOp === "subs"
                          ? { expr: computeExpr, mapping: { x: "2" } }
                          : { expr: computeExpr, symbol: "x" },
                }),
              )
            }
          >
            Compute
          </button>
          <button
            className="btn secondary"
            type="button"
            disabled={busy}
            onClick={() => void runResearch("extract", () => api.mathExtract({ expr: extractExpr }))}
          >
            Extract
          </button>
          <button
            className="btn secondary"
            type="button"
            disabled={busy}
            onClick={() =>
              void runResearch("verify", () =>
                api.mathVerify({ mode: "equivalence", left: verifyLeft, right: verifyRight }),
              )
            }
          >
            Verify
          </button>
          <button
            className="btn secondary"
            type="button"
            disabled={busy}
            onClick={() =>
              void runResearch("create", () =>
                api.mathCreate({ kind: createKind, difficulty, seed: seedText ? Number(seedText) : undefined }),
              )
            }
          >
            Create object
          </button>
          <button
            className="btn secondary"
            type="button"
            disabled={busy}
            onClick={() =>
              void runResearch("agent", () =>
                api.mathAgent({
                  question: agentQuestion,
                  context: { researchOut, lastMeta, tools: tools.map((tool) => tool.id) },
                }),
              )
            }
          >
            Ask agent
          </button>
          <button
            className="btn secondary"
            type="button"
            disabled={busy}
            onClick={() => void runResearch("openai tools", () => api.mathOpenAITools())}
          >
            Tool schemas
          </button>
          <button
            className="btn secondary"
            type="button"
            disabled={busy}
            onClick={() =>
              void runResearch("tool call", () =>
                api.mathToolCall({
                  name: "math_compute",
                  arguments: { op: computeOp, payload: { expr: computeExpr, symbol: "x" } },
                }),
              )
            }
          >
            Tool call
          </button>
          <button
            className="btn secondary"
            type="button"
            disabled={busy || picked.length === 0}
            onClick={() =>
              void runResearch("dataset", () =>
                api.mathDataset({
                  domains: picked,
                  difficulty,
                  count,
                  composition_depth: depth,
                  seed: seedText ? Number(seedText) : undefined,
                  include_extract: includeExtract,
                }),
              )
            }
          >
            Build dataset
          </button>
          <button
            className="btn secondary"
            type="button"
            disabled={busy}
            onClick={() => void runResearch("packs index", () => api.mathPacks())}
          >
            List packs
          </button>
          <button
            className="btn secondary"
            type="button"
            disabled={!researchOut}
            onClick={() => void copyJson(researchOut, "research JSON")}
          >
            Copy result JSON
          </button>
        </div>
        <div className="grid-2" style={{ marginTop: "0.75rem" }}>
          <label className="field">
            Extract expr
            <input type="text" value={extractExpr} onChange={(event) => setExtractExpr(event.target.value)} />
          </label>
          <label className="field">
            Create kind
            <select value={createKind} onChange={(event) => setCreateKind(event.target.value)}>
              {["polynomial", "matrix", "rational", "complex", "identity_candidate"].map((kind) => (
                <option key={kind} value={kind}>
                  {kind}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="grid-2">
          <label className="field">
            Verify left
            <input type="text" value={verifyLeft} onChange={(event) => setVerifyLeft(event.target.value)} />
          </label>
          <label className="field">
            Verify right
            <input type="text" value={verifyRight} onChange={(event) => setVerifyRight(event.target.value)} />
          </label>
        </div>
        <label className="field">
          Agent question
          <input type="text" value={agentQuestion} onChange={(event) => setAgentQuestion(event.target.value)} />
        </label>
        {researchOut ? <JsonBlock value={researchOut} /> : null}
      </div>

      <h3 style={{ marginTop: "1.25rem" }}>Corpus generator</h3>
      <p className="muted">Seeded verified problems for datasets, tutoring, and agent evals.</p>

      <div className="row" style={{ marginBottom: "0.55rem" }}>
        <button className="btn secondary" type="button" onClick={() => setPicked(catalog.map((d) => d.id))}>
          All domains
        </button>
        <button className="btn secondary" type="button" onClick={() => setPicked([])}>
          None
        </button>
      </div>

      <div className="chip-row" aria-label="Domains">
        {catalog.map((domain) => (
          <button
            key={domain.id}
            type="button"
            className={selected.has(domain.id) ? "chip on" : "chip"}
            onClick={() => toggleDomain(domain.id)}
            title={`${domain.blurb} · ${domain.kinds.length} kinds`}
          >
            {domain.title}
            <span className="muted"> {domain.kinds.length}</span>
          </button>
        ))}
      </div>

      <div className="grid-2" style={{ marginTop: "0.9rem" }}>
        <div className="field">
          <label>Difficulty</label>
          <div className="seg">
            {[1, 2, 3, 4, 5].map((level) => (
              <button
                key={level}
                type="button"
                className={difficulty === level ? "on" : ""}
                onClick={() => setDifficulty(level)}
              >
                {level}
              </button>
            ))}
          </div>
        </div>
        <div className="field">
          <label>Composition depth</label>
          <div className="seg">
            {[1, 2, 3].map((level) => (
              <button
                key={level}
                type="button"
                className={depth === level ? "on" : ""}
                onClick={() => setDepth(level)}
              >
                {level === 1 ? "Single" : level === 2 ? "Chain" : "Bridge"}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="grid-2">
        <label className="field">
          Count
          <input
            type="number"
            min={1}
            max={64}
            value={count}
            onChange={(event) => setCount(Number(event.target.value))}
          />
        </label>
        <label className="field">
          Seed
          <input
            type="text"
            value={seedText}
            placeholder="blank picks a new seed"
            onChange={(event) => setSeedText(event.target.value)}
          />
        </label>
      </div>

      <div className="grid-2">
        <label className="field">
          Voice
          <select value={voiceId} onChange={(event) => setVoiceId(event.target.value)}>
            <option value="">No voice yet</option>
            {voices.map((voice) => (
              <option key={voice.id} value={voice.id}>
                {voice.name}
              </option>
            ))}
          </select>
        </label>
        <div className="field">
          <label>Corpus options</label>
          <div className="seg">
            <button
              type="button"
              className={showAnswers ? "on" : ""}
              onClick={() => setShowAnswers(true)}
            >
              Answers
            </button>
            <button
              type="button"
              className={!showAnswers ? "on" : ""}
              onClick={() => setShowAnswers(false)}
            >
              Hide
            </button>
            <button
              type="button"
              className={includeExtract ? "on" : ""}
              onClick={() => setIncludeExtract((v) => !v)}
            >
              Extract
            </button>
          </div>
        </div>
      </div>

      <div className="row">
        <button className="btn" type="button" disabled={busy} onClick={() => void generate()}>
          Generate corpus
        </button>
        <button
          className="btn secondary"
          type="button"
          disabled={busy}
          onClick={() => {
            setSeedText("");
            void generate("");
          }}
        >
          New seed
        </button>
        <button className="btn secondary" type="button" disabled={busy || visible.length === 0} onClick={() => void exportAll()}>
          Export visible
        </button>
        <button className="btn secondary" type="button" disabled={visible.length === 0} onClick={() => setAllSteps(true)}>
          Open steps
        </button>
        <button className="btn secondary" type="button" disabled={visible.length === 0} onClick={() => setAllSteps(false)}>
          Close steps
        </button>
      </div>

      {lastMeta ? (
        <p className="muted" style={{ marginTop: "0.75rem" }}>
          Batch seed {lastMeta.seed} · difficulty {lastMeta.difficulty} · depth {lastMeta.depth} · showing{" "}
          {visible.length}/{problems.length}
        </p>
      ) : null}

      {problems.length > 0 ? (
        <div className="chip-row" style={{ marginTop: "0.55rem" }} aria-label="Result filter">
          <button
            type="button"
            className={filterDomain === "all" ? "chip on" : "chip"}
            onClick={() => setFilterDomain("all")}
          >
            all
          </button>
          {filterOptions.map((domain) => (
            <button
              key={domain}
              type="button"
              className={filterDomain === domain ? "chip on" : "chip"}
              onClick={() => setFilterDomain(domain)}
            >
              {domain.replaceAll("_", " ")}
            </button>
          ))}
        </div>
      ) : null}

      {audioUrl ? (
        <div className="math-card" style={{ marginTop: "0.8rem" }}>
          <p className="muted">{spoken}</p>
          <audio controls autoPlay src={audioUrl} />
        </div>
      ) : null}

      <div className="math-grid">
        {visible.map((problem) => (
          <article key={problem.id} className="math-card">
            <div className="math-meta">
              <span className="chip on">{problem.domain.replaceAll("_", " ")}</span>
              <span className="chip">{problem.verified ? "verified" : "check"}</span>
              {problem.composition.map((node) => (
                <span key={`${problem.id}-${node.role}-${node.detail}`} className="chip">
                  {node.detail}
                </span>
              ))}
            </div>
            <h3>{problem.title}</h3>
            <p>{problem.prompt}</p>
            {problem.displays.map((block) => (
              <div key={`${problem.id}-${block.label}-${block.latex}`}>
                {block.label ? <p className="muted">Part {block.label}</p> : null}
                <Tex tex={block.latex} display />
              </div>
            ))}
            {showAnswers ? (
              <div className="math-answer">
                <p className="muted">Answer</p>
                <Tex tex={problem.answer_latex} display />
              </div>
            ) : null}
            {openSteps[problem.id] ? (
              <ol className="math-steps">
                {problem.steps.map((step) => (
                  <li key={`${problem.id}-${step.title}-${step.speak}`}>
                    <strong>{step.title}.</strong> {step.speak}
                    {step.latex ? <Tex tex={step.latex} display /> : null}
                  </li>
                ))}
              </ol>
            ) : null}
            <div className="row">
              <button
                className="btn secondary"
                type="button"
                onClick={() =>
                  setOpenSteps((current) => ({ ...current, [problem.id]: !current[problem.id] }))
                }
              >
                {openSteps[problem.id] ? "Hide steps" : "Steps"}
              </button>
              <button
                className="btn secondary"
                type="button"
                disabled={busy}
                onClick={() => void runResearch("extract problem", () => api.mathExtract({ problem }))}
              >
                Extract
              </button>
              <button
                className="btn secondary"
                type="button"
                disabled={busy}
                onClick={() => void speak(problem.speakable || problem.prompt, "Speaking the script…")}
              >
                Speak
              </button>
              <button className="btn secondary" type="button" disabled={busy} onClick={() => void tutor(problem)}>
                Tutor
              </button>
              <button className="btn secondary" type="button" disabled={busy} onClick={() => void exportProblem(problem)}>
                Export
              </button>
              <button className="btn secondary" type="button" onClick={() => void copyJson(problem, problem.id)}>
                Copy JSON
              </button>
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
