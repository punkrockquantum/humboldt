// ------------------------------------------------------------------ recorded session
// Used when no gateway answers (this page opened on its own). Every figure was recorded from the real gateway by
// scripts/record_demo.py; nothing is made up. Settings can be changed to see how the forms work, but the
// recording does not react to them.
const demo = (() => {
  const R = RECORDED, state = {connectors: structuredClone(R.connectors), routing: structuredClone(R.routing), rollout: structuredClone(R.rollout), plan: structuredClone(R.plan)};
  const began = Date.now(), span = R.frames.at(-1).t, needs = what => { throw new Error(`${what} needs a running gateway. Start one with: humboldt demo`); };
  const at = () => { const t = ((Date.now() - began) / 1000) % (span + 20); let f = R.frames[0]; for (const x of R.frames) if (x.t <= t) f = x; return f; };

  async function handle(method, path, body) {
    const [p, q] = path.split("?"), params = new URLSearchParams(q || ""), f = at(), get = method === "GET";
    if (p === "/humboldt/catalog") return DEMO_CATALOG;
    if (p === "/humboldt/connectors") return state.connectors.map(c => ({...c, inflight: f.inflight[c.name] || 0}));
    if (p === "/humboldt/stats") return {arms: f.arms, backends: []};
    if (p === "/humboldt/decisions") return R.decisions.filter(d => d.t <= f.t).slice(-(+params.get("n") || 50)).map(d => ({...d, t: R.recorded_at + d.t}));
    if (p === "/humboldt/credentials" && get) return [];
    if (p === "/humboldt/trust") return R.trust;
    if (p === "/humboldt/market") return {settings: {}, providers: [], gpus_cheapest: [], carbon_uk: [], errors: {}};
    if (p === "/humboldt/routing") return structuredClone(get ? state.routing : Object.assign(state.routing, structuredClone(body)));
    if (p === "/humboldt/rollout") { if (!get) { Object.assign(state.rollout, body); delete state.rollout.stopped; } return {...state.rollout, arms: f.arms, shadow: {}}; }
    if (p === "/humboldt/rollout/stop") return Object.assign(state.rollout, {previous_mode: state.rollout.mode, mode: "stopped", stopped: {reason: "Stopped by hand from the console"}});
    if (p === "/humboldt/pilot") { if (!get) Object.assign(state.plan, body); return {plan: state.plan, verdict: f.verdict, rollout: state.rollout}; }
    if (p === "/humboldt/connectors/test") return {ok: false, error: "Testing a connection needs a running gateway. In a terminal: humboldt check " + (body.url || "<address>")};
    if (p === "/humboldt/estimate") {
      const g = DEMO_CATALOG.gpus.find(x => x.id === params.get("gpu")), m = R.estimates[`${params.get("gpu")}|${params.get("model")}|${params.get("gpu_count") || ""}`];
      return m || (g && !g.mem_gb ? R.estimates.api : needs("An estimate for this combination"));
    }
    const m = p.match(/^\/humboldt\/connectors\/([\w-]+)$/);
    if (m && method === "PUT") {
      const i = state.connectors.findIndex(c => c.name === m[1]), c = {gpu_count: 1, healthy: true, ...(state.connectors[i] || {}), ...body, name: m[1], has_key: false};
      if (i >= 0) state.connectors[i] = c; else state.connectors.push(c);
      if (!state.routing.rtt_ms.some(r => r.site === c.site)) for (const r of state.routing.regions) state.routing.rtt_ms.push({region: r, site: c.site, ms: 50});
      return c;
    }
    if (m && method === "DELETE") { state.connectors = state.connectors.filter(c => c.name !== m[1]); return {ok: true}; }
    needs("This");
  }
  return {handle};
})();
