// ------------------------------------------------------------------ fleet map
function contours(W, H) {
  // fixed pseudo-random isolines; a quiet chart texture behind the routes
  let seed = 7; const r = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  let out = "";
  for (let k = 0; k < 9; k++) {
    const y0 = 20 + k * (H - 40) / 8, amp = 6 + r() * 14, ph = r() * 6.28, f = 1.5 + r() * 1.5;
    let d = `M0 ${y0.toFixed(1)}`;
    for (let x = 0; x <= W; x += 30) d += ` L${x} ${(y0 + Math.sin(x / W * f * 6.28 + ph) * amp + Math.sin(x / 97 + k) * 3).toFixed(1)}`;
    out += `<path class="contour" d="${d}"/>`;
  }
  return out;
}

function renderMap() {
  const W = 1000, regions = ["london", "frankfurt", "virginia"].filter(r => !S.routing || S.routing.regions.includes(r));
  for (const r of (S.routing ? S.routing.regions : [])) if (!regions.includes(r)) regions.push(r);
  const bySite = {};
  for (const c of S.connectors) (bySite[c.site] ||= []).push(c);
  const siteNames = Object.keys(bySite).sort((a, b) => (bySite[a][0].tier === "partner") - (bySite[b][0].tier === "partner") || a.localeCompare(b));
  const rows = siteNames.reduce((n, s) => n + bySite[s].length, 0) + siteNames.length * .8;
  const H = Math.max(330, 60 + rows * 38);
  const rx = 150, sx = 700;
  const regionY = {}; regions.forEach((r, i) => regionY[r] = 60 + i * (H - 120) / Math.max(1, regions.length - 1));
  const srvY = {}; let y = 50;
  const siteBlocks = siteNames.map(s => {
    const top = y; bySite[s].forEach(c => { srvY[c.name] = y + 20; y += 38; }); y += 30;
    return {s, top, bottom: y - 48};
  });
  // traffic shares from recent decisions
  const recent = S.decisions.slice(-300), counts = {}, perRegion = {};
  for (const d of recent) { const k = d.region + "|" + d.backend; counts[k] = (counts[k] || 0) + 1; perRegion[d.region] = (perRegion[d.region] || 0) + 1; }
  let routes = "";
  for (const r of regions) for (const c of S.connectors) {
    const k = r + "|" + c.name, share = perRegion[r] ? (counts[k] || 0) / perRegion[r] : 0;
    if (!share) continue;
    const y1 = regionY[r], y2 = srvY[c.name], mx = (rx + sx) / 2;
    routes += `<path class="route ${c.tier === "partner" ? "partner" : ""}" d="M${rx + 10} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${sx - 12} ${y2}" style="stroke-width:${(1 + share * 11).toFixed(1)}px;opacity:${(.35 + share * .65).toFixed(2)}"><title>${esc(cap(r))} → ${esc(c.name)}: ${Math.round(share * 100)}% of recent requests</title></path>`;
  }
  const regionsSvg = regions.map(r => `<circle class="region-dot" cx="${rx}" cy="${regionY[r]}" r="7"/>
    <text class="t-region" x="${rx - 18}" y="${regionY[r] + 2}" text-anchor="end">${esc(cap(r))}</text>
    <text class="t-sub" x="${rx - 18}" y="${regionY[r] + 20}" text-anchor="end">${perRegion[r] ? `${perRegion[r]} recent requests` : "No recent requests"}</text>`).join("");
  const sitesSvg = siteBlocks.map(b => `<line class="site-line" x1="${sx + 26}" x2="${sx + 26}" y1="${b.top + 12}" y2="${b.bottom + 28}"/>
    <text class="t-site" x="${sx + 40}" y="${b.top + 4}">${esc(cap(b.s))}${bySite[b.s][0].tier === "partner" ? ", spillover" : ""}</text>` +
    bySite[b.s].map(c => `<circle class="srv ${c.tier === "partner" ? "partner" : ""} ${c.healthy === false ? "down" : ""}" cx="${sx}" cy="${srvY[c.name]}" r="9"/>
      <line x1="${sx + 9}" x2="${sx + 26}" y1="${srvY[c.name]}" y2="${srvY[c.name]}" stroke="var(--ink-3)" stroke-width="1"/>
      <text class="t-srv" x="${sx + 40}" y="${srvY[c.name] + 5}">${esc(c.name)}</text>
      <text class="${c.healthy === false ? "t-down" : "t-sub"}" x="${sx + 40 + c.name.length * 8.6 + 12}" y="${srvY[c.name] + 5}">${c.healthy === false ? "Not responding" : esc(c.gpu === "api" ? providerLabel(c.provider) : `${c.gpu_count > 1 ? c.gpu_count + " × " : ""}${gpuLabel(c.gpu).replace("NVIDIA ", "")}`)}</text>`).join("")).join("");
  const empty = S.connectors.length ? "" : `<text class="t-sub" x="${sx}" y="${H / 2}">Add a connector to see routes.</text>`;
  const defs = `<defs><filter id="neon" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="2.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>`;
  $("#map").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Traffic from caller regions to servers">${defs}${contours(W, H)}${routes}${regionsSvg}${sitesSvg}${empty}</svg>`;
}

function renderFigures() {
  const st = S.stats || {arms: {}}, arm = st.arms[S.routing ? S.routing.policy : "humboldt"] || {};
  const total = Object.values(st.arms).reduce((n, a) => n + (a.requests || 0), 0);
  $("#figures").innerHTML = [
    [arm.ttft_p95_s != null ? fmt(arm.ttft_p95_s, 2) + " s" : "–", "p95 time to first token"],
    [arm.cache_hit_rate != null ? fmt(arm.cache_hit_rate * 100) + "%" : "–", "of prompt tokens reused from cache"],
    [arm.router_overhead_p50_ms != null ? fmt(arm.router_overhead_p50_ms, 1) + " ms" : "–", "added by the router, median"],
    [fmt(total), "requests routed since reset"],
  ].map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join("");
  const p = $("#pilot"), ro = S.rollout, v = S.pilot && S.pilot.verdict;
  if (ro && ro.mode !== "full") {
    p.hidden = false;
    const m = {shadow: "Shadow mode: Humboldt is watching and changing nothing.", canary: `Canary: ${ro.canary_pct}% of conversations on Humboldt.`,
      split: `Pilot split: ${ro.split_pct}% of conversations on Humboldt.`, stopped: `Stopped: everything is going the current way. ${ro.stopped ? esc(ro.stopped.reason) + "." : ""}`}[ro.mode];
    p.innerHTML = `${m} ${v && v.status && v.status !== "no plan" ? `Pilot verdict: <b>${esc(v.status)}</b>. ${esc(v.detail)}` : ""} <a href="#" data-go="pilot">Pilot page</a>`;
  } else p.hidden = true;
}

function renderServers() {
  if (!S.connectors.length) { $("#servers").innerHTML = `<tr><td class="empty">No servers yet. <a href="#" data-go="connectors">Add a connector</a> to start routing.</td></tr>`; return; }
  $("#servers").innerHTML = `<tr><th>Server</th><th>Site</th><th class="hide-sm">Hardware</th><th class="hide-sm">Model</th><th>Load</th><th>Status</th></tr>` +
    S.connectors.map(c => {
      const pct = Math.min(1, (c.inflight || 0) / (c.slots || 16));
      return `<tr><td><b>${esc(c.name)}</b>${c.tier === "partner" ? ` <span class="role-spill">spillover</span>` : ""}</td><td>${esc(cap(c.site))}</td>
      <td class="hide-sm">${c.gpu === "api" ? esc(providerLabel(c.provider)) : `${c.gpu_count > 1 ? c.gpu_count + " × " : ""}${esc(gpuLabel(c.gpu))}`}</td>
      <td class="hide-sm">${esc(modelLabel(c.model))}</td>
      <td><span class="load"><i style="width:${(pct * 100).toFixed(0)}%"></i></span><span class="muted">${c.inflight || 0} in flight</span></td>
      <td><span class="status ${c.healthy === false ? "down" : ""}">${c.healthy === false ? "Not responding" : "Healthy"}</span></td></tr>`;
    }).join("");
}
