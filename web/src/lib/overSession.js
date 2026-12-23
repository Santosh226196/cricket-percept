// overSession.js — many balls: one long video, several short ones, or an over filmed live.
//
// The engine reads the video (for a live over: while it is still being filmed),
// cuts out every delivery it finds and gives each its own short clip. This
// session analyses those clips one after the other, in the order they were
// bowled, and hands each result on. No React here, so it can be tested alone.

const POLL_MS = 700;
const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));
const ENGINE_DOWN = "The engine is not reachable. Start it with bash run-all.sh, then try again.";

async function call(fetcher, url, options) {
  const r = await fetcher(url, options);
  const body = await r.json().catch(() => null);
  if (!r.ok || !body) {
    const error = new Error(body?.reason || ([500, 502, 503, 504].includes(r.status) || !body ? ENGINE_DOWN : `Engine error ${r.status}`));
    error.status = r.status; error.body = body;
    throw error;
  }
  return body;
}

/** Sends a recording piece by piece, in order, and tries again when the Wi-Fi drops. */
export function pieceSender(url, { fetcher = (...a) => fetch(...a), retryMs = 1000, onBehind = () => {} } = {}) {
  let n = 0, pending = Promise.resolve(), waiting = 0, failed = null, stopped = false;
  const send = async (k, blob) => {
    while (!stopped && !failed) {
      try { await call(fetcher, `${url}?n=${k}`, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: blob }); return; }
      catch (e) {
        if ([404, 409, 413].includes(e.status)) { failed = e; return; }
        await wait(retryMs);
      }
    }
  };
  return {
    add(blob) {
      if (!blob?.size || failed || stopped) return;
      const k = n; n += 1; waiting += 1; onBehind(waiting);
      pending = pending.then(() => send(k, blob)).then(() => { waiting -= 1; onBehind(waiting); });
    },
    /** Resolves once everything has arrived; the error if it did not. */
    async finish() { await pending; return failed; },
    stop() { stopped = true; },
    get error() { return failed; },
  };
}

/**
 * @param analyse (ball, {signal}) => { kind:"scored"|"held"|"none"|"known", ball?, reason? }
 * @param onChange(state) every time something changed
 */
export function createOverSession({ analyse, onChange = () => {}, fetcher = (...a) => fetch(...a), pollMs = POLL_MS, name = "" }) {
  const ctl = new AbortController();
  let state = { phase: "sending", name, live: false, sent: 0, clip: null, clips: [], files: 0, file: 0, empty: [], scanned: 0, duration: null, behind: 0, balls: [], error: null };
  const set = (patch) => { if (ctl.signal.aborted) return; state = { ...state, ...patch }; onChange(state); };
  const setBall = (key, patch) => set({ balls: state.balls.map((b) => (b.key === key ? { ...b, ...patch } : b)) });
  let analysing = null;

  // One at a time, first bowled first: the score stays in order.
  const work = () => {
    if (analysing) return analysing;
    analysing = (async () => {
      for (;;) {
        const next = state.balls.find((b) => b.status === "waiting");
        if (!next || ctl.signal.aborted) return;
        setBall(next.key, { status: "analysing" });
        let result;
        try { result = await analyse(next, { signal: ctl.signal }); }
        catch (e) { if (ctl.signal.aborted) return; result = { kind: "none", reason: e?.message || "The analysis failed." }; }
        setBall(next.key, { status: result.kind, reason: result.reason || null, result: result.ball || null });
      }
    })().finally(() => { analysing = null; });
    return analysing;
  };

  const take = (found, video) => {
    const known = new Set(state.balls.map((b) => b.key));
    // The same file chosen twice is one video: its balls are listed once.
    const fresh = found.balls.filter((b) => !known.has(b.clip + b.at)).map((b) => ({ ...b, key: b.clip + b.at, video, from: state.files > 1 ? state.name : null, status: "waiting", reason: null, result: null }));
    const place = (b) => state.clips.indexOf(b.video);
    set({ scanned: found.scanned, duration: found.duration ?? state.duration, live: found.live,
      balls: fresh.length ? [...state.balls, ...fresh].sort((a, b) => place(a) - place(b) || a.at - b.at) : state.balls });
    if (fresh.length) void work();
  };

  const watch = async (clip) => {
    let misses = 0;
    while (!ctl.signal.aborted) {
      let found = null;
      try { found = await call(fetcher, `/balls/${clip}`, { signal: ctl.signal }); misses = 0; }
      catch (e) {
        if (ctl.signal.aborted) return;
        misses += 1;                               // one lost answer is Wi-Fi, many are a stopped engine
        if (e.status === 404 || misses > 20) throw e;
      }
      if (found) {
        take(found, clip);
        if (found.error && !found.balls.length) throw new Error(found.error);
        if (found.done) return;
      }
      await wait(pollMs);
    }
  };

  const open = (clip) => set({ clip, clips: state.clips.includes(clip) ? state.clips : [...state.clips, clip] });
  const find = async (clip) => take(await call(fetcher, `/balls?clip=${clip}`, { method: "POST", signal: ctl.signal }), clip);

  const finish = async (clip) => {
    try {
      if (clip) await watch(clip);
      if (ctl.signal.aborted) return state;
      set({ phase: "analysing", live: false });
      while (state.balls.some((b) => ["waiting", "analysing"].includes(b.status)) && !ctl.signal.aborted) await work();
      set({ phase: "done" });
    } catch (e) { set({ phase: "failed", live: false, error: e?.message || ENGINE_DOWN }); }
    return state;
  };

  return {
    get state() { return state; },
    /** A video the service already has. */
    async search(clip) {
      set({ phase: "finding", sent: 1 }); open(clip);
      try { await find(clip); }
      catch (e) { set({ phase: "failed", error: e?.message || ENGINE_DOWN }); return state; }
      return finish(clip);
    },
    /**
     * Several videos, one after the other. One that cannot be read or shows no ball is named in
     * `empty`, and the rest go on. upload(file, onShare) => { clip } or { error }.
     */
    async searchAll(files, upload) {
      set({ files: files.length });
      for (const [i, file] of files.entries()) {
        if (ctl.signal.aborted) return state;
        set({ phase: "sending", file: i + 1, name: file.name || `Video ${i + 1}`, sent: 0, scanned: 0, duration: null });
        const skip = (reason) => set({ empty: [...state.empty, { name: state.name, reason }] });
        const sent = await upload(file, (share) => set({ sent: share }));
        if (ctl.signal.aborted) return state;
        if (sent.error) { skip(sent.error); continue; }
        set({ phase: "finding", sent: 1 }); open(sent.clip);
        try {
          await find(sent.clip);
          await watch(sent.clip);
          if (!ctl.signal.aborted && !state.balls.some((b) => b.video === sent.clip)) skip("no ball found");
        } catch (e) { skip(e?.message || ENGINE_DOWN); }
      }
      if (!state.clips.length && state.empty.length) { set({ phase: "failed", error: state.empty[0].reason }); return state; }
      return finish(null);
    },
    sending(share) { set({ sent: share }); },
    fail(error) { set({ phase: "failed", live: false, error }); },
    /** Opens a live recording. Feed it pieces with add(), then call stop(). */
    async record(type) {
      let clip;
      try { ({ clip } = await call(fetcher, `/record?type=${encodeURIComponent((type || "video/mp4").split(";")[0])}`, { method: "POST", signal: ctl.signal })); }
      catch (e) { set({ phase: "failed", error: e?.message || ENGINE_DOWN }); throw e; }
      const sender = pieceSender(`/record/${clip}`, { fetcher, onBehind: (behind) => set({ behind }) });
      open(clip);
      set({ phase: "recording", live: true });
      const done = finish(clip);
      ctl.signal.addEventListener("abort", () => sender.stop(), { once: true });
      return {
        add: sender.add,
        done,
        async stop() {
          if (state.phase === "recording") set({ phase: "finding" });
          const error = await sender.finish();
          await call(fetcher, `/record/${clip}/end`, { method: "POST" }).catch(() => {});
          if (error) set({ error: `Part of the recording did not reach the engine: ${error.message}` });
          return done;
        },
      };
    },
    retry(key) {
      if (!state.balls.some((b) => b.key === key && ["held", "none"].includes(b.status))) return;
      setBall(key, { status: "waiting", reason: null });
      void work();
    },
    /** The user said what happened to a ball the video could not settle. */
    settle(key, result) { setBall(key, { status: "known", reason: null, result }); },
    close() {
      if (ctl.signal.aborted) return;
      ctl.abort();
      for (const clip of state.clips) void Promise.resolve(fetcher(`/balls/${clip}`, { method: "DELETE" })).catch(() => {});
    },
  };
}

/** Totals for the head of the list. */
export function overSummary(balls = []) {
  const scored = balls.filter((b) => b.status === "scored" || b.status === "known");
  const runs = scored.reduce((a, b) => a + (b.result?.runs > 0 ? b.result.runs : 0), 0);
  return {
    found: balls.length, scored: scored.length, runs,
    wickets: scored.filter((b) => b.result?.runs === -1).length,
    held: balls.filter((b) => b.status === "held" || b.status === "none").length,
    left: balls.filter((b) => b.status === "waiting" || b.status === "analysing").length,
  };
}
