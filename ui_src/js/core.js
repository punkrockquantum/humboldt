const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s;
const fmt = (n, d=0) => n == null || Number.isNaN(n) ? "–" : Number(n).toLocaleString("en-GB", {maximumFractionDigits:d, minimumFractionDigits:d});

const S = { live:false, catalog:null, connectors:[], routing:null, stats:null, decisions:[], credentials:[], view:"examples", username:null };

// ------------------------------------------------------------------ api
async function api(method, path, body) {
  if (!S.live) return demo.handle(method, path, body);
  const headers = {"content-type": "application/json", "x-humboldt-console": "1"};
  const r = await fetch(path, {method, headers, body: body ? JSON.stringify(body) : undefined, credentials: "same-origin"});
  const data = await r.json().catch(() => ({}));
  if (r.status === 401 && !path.startsWith("/humboldt/auth/")) { showGate(); throw new Error("Sign in to continue."); }
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : `The gateway answered ${r.status}.`);
  return data;
}
async function detect() {
  if (HOSTED) return {configured: true, signed_in: true, username: "demo"};
  try {
    const r = await fetch("/humboldt/auth/status", {cache: "no-store", credentials: "same-origin"});
    if (r.ok && (r.headers.get("content-type") || "").includes("json")) { S.live = true; return r.json(); }
  } catch (e) { /* no gateway */ }
  return {configured: true, signed_in: true, username: "demo"};
}

function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.remove("show"), 2600);
}

// ------------------------------------------------------------------ helpers
const gpuLabel = id => (S.catalog.gpus.find(g => g.id === id) || {}).label || (id || "–");
const modelLabel = id => (S.catalog.models.find(m => m.id === id) || {}).label || (id ? id.split("/").pop() : "–");
const providerLabel = id => (S.catalog.providers.find(p => p.id === id) || {}).label || id || "–";
const policyName = id => ({humboldt: "Humboldt", geo_least_loaded: "Nearest site, then least loaded", geo_round_robin: "Nearest site, then take turns", llmd: "llm-d defaults, nearest site",
  least_loaded: "Least loaded, any site", round_robin: "Take turns, any site"}[id] || id);
const on = (sel, ev, fn) => { const el = $(sel); if (el) el.addEventListener(ev, fn); };   // parts left out of the hosted page are skipped
const host = u => { try { return new URL(u).host; } catch (e) { return u; } };
const sites = () => [...new Set([...S.connectors.map(c => c.site), ...(S.routing ? S.routing.rtt_ms.map(r => r.site) : [])])].sort();
