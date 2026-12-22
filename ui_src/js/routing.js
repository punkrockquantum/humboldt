// ------------------------------------------------------------------ routing
function renderRouting() {
  const r = S.routing; if (!r) return;
  const pol = S.catalog.policies;
  const siteList = sites(), regions = r.regions;
  const dist = (reg, s) => (r.rtt_ms.find(x => x.region === reg && x.site === s) || {}).ms;
  $("#routing-form").innerHTML = `
  <div class="panel"><div class="lbl"><b>How requests are routed</b><span>The policy used for normal traffic.</span></div><div>
    ${pol.map(p => `<label class="check"><input type="radio" name="policy" value="${p.id}" ${p.id === r.policy ? "checked" : ""}><div><b>${esc(policyName(p.id))}</b><span>${esc(p.description)}</span></div></label>`).join("")}
  </div></div>
  <div class="panel"><div class="lbl"><b>Latency target</b><span>p95 time to first token. Spillover starts when your own servers would miss it.</span></div><div>
    <span class="val" id="slo-val">${fmt(r.ttft_slo_s, 1)} s</span>
    <input type="range" id="slo" min="0.3" max="5" step="0.1" value="${r.ttft_slo_s}" aria-label="Latency target in seconds">
    <div class="range-ends"><span>0.3 s</span><span>5 s</span></div>
  </div></div>
  <div class="panel"><div class="lbl"><b>Keep conversations together, or spread load</b><span>Higher values move work off busy servers sooner, even if its context must be rebuilt elsewhere.</span></div><div>
    <span class="val" id="lw-val">${fmt(r.load_weight, 2)}</span>
    <input type="range" id="lw" min="0" max="1" step="0.05" value="${r.load_weight}" aria-label="Load spreading weight">
    <div class="range-ends"><span>Keep together</span><span>Spread evenly</span></div>
  </div></div>
  <div class="panel"><div class="lbl"><b>Callers without a region</b><span>Used when a request has no X-Client-Region header.</span></div><div>
    <select id="defregion" style="max-width:260px">${regions.map(x => `<option value="${esc(x)}" ${x === r.default_region ? "selected" : ""}>${esc(cap(x))}</option>`).join("")}</select>
  </div></div>
  <div class="panel"><div class="lbl"><b>Shared cache per site</b><span>If servers in a site share a context store (for example LMCache's shared or peer-to-peer store), its size in tokens. 0 means none.</span></div><div>
    <input type="number" id="sitecache" min="0" step="1000000" value="${r.site_cache_tokens || 0}" style="max-width:260px" aria-label="Shared cache per site in tokens">
  </div></div>
  <div class="panel"><div class="lbl"><b>Where callers' data may go</b><span>Untick a site to keep a region's requests out of it, for example to keep EU callers' data in the EU. Humboldt never routes outside these limits, even to fail over.</span></div><div style="overflow-x:auto">
    <table class="dist"><tr><th>From</th>${siteList.map(s => `<th class="num">${esc(cap(s))}</th>`).join("")}</tr>
    ${regions.map(reg => { const rule = (r.data_residency || {})[reg]; return `<tr><td>${esc(cap(reg))}</td>${siteList.map(s => `<td class="num"><input type="checkbox" data-res-reg="${esc(reg)}" data-res-site="${esc(s)}" ${!rule || rule.includes(s) ? "checked" : ""} aria-label="${esc(cap(reg))} callers may use ${esc(cap(s))}" style="accent-color:var(--current);width:16px;height:16px"></td>`).join("")}</tr>`; }).join("")}
    </table>
  </div></div>
  <div class="panel"><div class="lbl"><b>Network distance</b><span>Round trip in milliseconds from each caller region to each site.</span></div><div style="overflow-x:auto">
    <table class="dist"><tr><th>From</th>${siteList.map(s => `<th class="num">${esc(cap(s))}</th>`).join("")}</tr>
    ${regions.map(reg => `<tr><td>${esc(cap(reg))}</td>${siteList.map(s => `<td class="num"><input type="number" min="0" step="1" data-reg="${esc(reg)}" data-site="${esc(s)}" value="${dist(reg, s) ?? ""}" aria-label="${esc(cap(reg))} to ${esc(cap(s))} in ms"></td>`).join("")}</tr>`).join("")}
    </table>
  </div></div>
  <div class="savebar"><button type="submit" class="btn primary">Save routing</button><span class="error" id="r-error" role="alert"></span></div>`;
  const f = $("#routing-form");
  $("#slo").oninput = e => $("#slo-val").textContent = fmt(+e.target.value, 1) + " s";
  $("#lw").oninput = e => $("#lw-val").textContent = fmt(+e.target.value, 2);
  f.onsubmit = async e => {
    e.preventDefault();
    const body = {policy: f.querySelector("input[name=policy]:checked").value, ttft_slo_s: +$("#slo").value, load_weight: +$("#lw").value,
      default_region: $("#defregion").value, site_cache_tokens: +$("#sitecache").value || 0,
      data_residency: Object.fromEntries(regions.map(reg => [reg, siteList.filter(s => f.querySelector(`input[data-res-reg="${reg}"][data-res-site="${s}"]`).checked)])
        .filter(([, allowed]) => allowed.length < siteList.length)),
      rtt_ms: [...f.querySelectorAll("input[data-reg]")].filter(i => i.value !== "").map(i => ({region: i.dataset.reg, site: i.dataset.site, ms: +i.value}))};
    try { S.routing = await api("PUT", "/humboldt/routing", body); toast("Routing saved"); renderFigures(); }
    catch (err) { $("#r-error").textContent = err.message; }
  };
}
