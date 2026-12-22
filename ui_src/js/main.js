// ------------------------------------------------------------------ shell
const VIEWS = ["examples", "fleet", "connectors", "routing", "decisions", "pilot", "market", "settings", "start"].filter(v => $("#view-" + v));
function show(view) {
  if (!VIEWS.includes(view)) view = "examples";
  S.view = view;
  for (const v of VIEWS) $("#view-" + v).hidden = v !== view;
  document.querySelectorAll(".nav button").forEach(b => b.dataset.view === view ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  if (view === "examples") examples.render();
  if (view === "routing") renderRouting();
  if (view === "pilot") renderPilotForms();
  draw();
  try { history.replaceState(null, "", "#" + view); } catch (e) { /* sandboxed */ }
}
function draw() {
  if (S.view === "fleet") { renderMap(); renderFigures(); renderServers(); }
  if (S.view === "connectors") renderConnectors();
  if (S.view === "decisions") renderDecisions();
  if (S.view === "settings") { renderSettings(); renderTrust(); }
  if (S.view === "pilot") renderPilotStatus();
  if (S.view === "market") renderMarket();
  versus.kick();
}
async function refresh() {
  try {
    const [connectors, routing, stats, decisions, credentials] = await Promise.all([
      api("GET", "/humboldt/connectors"), S.routing && S.view === "routing" ? Promise.resolve(S.routing) : api("GET", "/humboldt/routing"),
      api("GET", "/humboldt/stats"), api("GET", "/humboldt/decisions?n=300"), api("GET", "/humboldt/credentials")]);
    if (S.live) for (const c of connectors) { const b = (stats.backends || []).find(x => x.name === c.name); if (b) Object.assign(c, {healthy: b.healthy, inflight: b.inflight}); }
    Object.assign(S, {connectors, routing, stats, decisions, credentials});
    S.tick = (S.tick || 0) + 1;
    S.rollout = await api("GET", "/humboldt/rollout");
    if (S.view === "pilot" || S.tick % 5 === 1) S.pilot = await api("GET", "/humboldt/pilot");
    if (S.view === "market" || !S.market) S.market = await api("GET", "/humboldt/market");
    draw();
  } catch (e) { if (S.live) toast(e.message); }
}

let started = false;
function vsHidden(h) {
  $("#versus").hidden = h; $("#show-vs").hidden = !h;
  try { localStorage.setItem("humboldt.hideVersus", h ? "1" : ""); } catch (e) { /* storage unavailable */ }
  versus.kick();
}
function go() {
  const h = location.hash.slice(1), example = examples.bySlug[h];
  if (example) { show("examples"); examples.choose(example); }
  else if (h !== S.view || !started) show(VIEWS.includes(h) ? h : "examples");
}
async function start() {
  S.catalog = await api("GET", "/humboldt/catalog");
  $("#source").classList.toggle("demo", !S.live);
  document.querySelectorAll("[data-demo]").forEach(el => el.hidden = S.live);
  $("#source").querySelector("span").textContent = S.live ? `Connected to ${location.host}` : "Recorded session";
  $("#pilot-report").hidden = !S.live;                    // the report is printed by the gateway
  const who = $("#who");
  if (S.live) { who.hidden = false; who.innerHTML = `Signed in as <b>${esc(S.username)}</b><button id="signout">Sign out</button>`; $("#signout").onclick = signOut; }
  if (!started) {
    versus.setup(); examples.setup();
    let hidden = false; try { hidden = localStorage.getItem("humboldt.hideVersus") === "1"; } catch (e) { /* storage unavailable */ }
    $("#versus").hidden = hidden; $("#show-vs").hidden = !hidden;
    $("#hide-vs").onclick = () => vsHidden(true);
    $("#show-vs").onclick = e => { e.preventDefault(); vsHidden(false); };
  }
  await refresh();
  go();
  if (!started) { started = true; setInterval(() => { if ($("#drawer").hidden && (!$("#gate") || $("#gate").hidden)) refresh(); }, 2000); }
}

(async function init() {
  document.querySelectorAll(".nav button").forEach(b => b.onclick = () => show(b.dataset.view));
  document.addEventListener("click", e => { const a = e.target.closest("[data-go]"); if (a) { e.preventDefault(); if (!$("#drawer").hidden) closeDrawer(); show(a.dataset.go); } });
  $("#add-connector").onclick = () => openDrawer();
  $("#connectors").addEventListener("click", e => { const tr = e.target.closest("[data-edit]"); if (tr) openDrawer(S.connectors.find(c => c.name === tr.dataset.edit)); });
  $("#connectors").addEventListener("keydown", e => { const tr = e.target.closest("[data-edit]"); if (tr && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); tr.click(); } });
  $("#scrim").onclick = closeDrawer; $("#c-cancel").onclick = closeDrawer;
  document.addEventListener("keydown", e => { if (e.key === "Escape" && !$("#drawer").hidden) closeDrawer(); });
  F("provider").onchange = () => { providerChanged(false); discovered = []; fillModels(); $("#c-test-result").textContent = ""; refreshEstimate(true); };
  F("gpu").onchange = () => refreshEstimate(true);
  F("model").onchange = () => refreshEstimate(true);
  F("count").onchange = () => refreshEstimate("count");
  ["slots", "prefill", "decode", "cache"].forEach(k => F(k).oninput = () => { estDirty = true; $("#c-est-note").textContent = "Your figures. Change the GPU or model to re-estimate."; });
  F("site").onchange = () => { $("#c-newsite-wrap").hidden = F("site").value !== "__new"; if (!$("#c-newsite-wrap").hidden) F("newsite").focus(); };
  $("#c-test").onclick = testConnection;
  $("#c-save").onclick = saveConnector;
  $("#connector-form").onsubmit = e => { e.preventDefault(); saveConnector(); };
  $("#c-remove").onclick = () => { $("#c-remove").hidden = true; $("#c-confirm").hidden = false; $("#c-remove-no").focus(); };
  $("#c-remove-no").onclick = () => { $("#c-confirm").hidden = true; $("#c-remove").hidden = false; };
  $("#c-remove-yes").onclick = removeConnector;
  on("#gate-form", "submit", submitGate);
  on("#key-form", "submit", saveKey);
  on("#keys", "click", e => { const b = e.target.closest("[data-delkey]"); if (b && !b.disabled) deleteKey(b.dataset.delkey); });
  on("#pw-form", "submit", changePassword);
  addEventListener("hashchange", () => { if (started) go(); });

  const status = await detect();
  S.username = status.username;
  if (!status.signed_in) { showGate(status); return; }
  await start();
})();
