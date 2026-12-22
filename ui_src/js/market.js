// ------------------------------------------------------------------ market
function renderMarket() {
  const m = S.market;
  if (!m) return;
  const errs = Object.entries(m.errors || {});
  let html = m.fetched_at ? `<p class="muted" style="margin:0 0 12px">Updated ${new Date(m.fetched_at * 1000).toLocaleTimeString("en-GB")}.</p>` : `<p class="empty">${S.live ? "Turn on the sources below to load live data." : "The recorded session had live sources switched off, so there is nothing to show. Run the gateway to fetch them."}</p>`;
  if (errs.length) html += `<p class="demo-note" style="border-color:var(--fault)">${errs.map(([k, v]) => `${esc(k)}: ${esc(v)}`).join("<br>")}</p>`;
  if ((m.providers || []).length) html += `<h2>API providers, last 30 minutes</h2><table><tr><th>Model</th><th>Provider</th><th class="num">First token, median</th><th class="num">p99</th><th class="num">Tokens/s</th><th class="num hide-sm">Uptime</th><th class="num hide-sm">$ per M input</th></tr>` +
    m.providers.slice().sort((a, b) => (a.ttft_p50_ms ?? 1e9) - (b.ttft_p50_ms ?? 1e9)).map(r => `<tr><td>${esc(r.model.split("/").pop())}</td><td><b>${esc(r.provider)}</b></td>
      <td class="num">${r.ttft_p50_ms != null ? fmt(r.ttft_p50_ms) + " ms" : `<span class="dim">needs key</span>`}</td><td class="num">${r.ttft_p99_ms != null ? fmt(r.ttft_p99_ms) + " ms" : "–"}</td>
      <td class="num">${r.throughput_p50 != null ? fmt(r.throughput_p50) : "–"}</td><td class="num hide-sm">${r.uptime_30m != null ? fmt(r.uptime_30m, 1) + "%" : "–"}</td>
      <td class="num hide-sm">${r.price_prompt_per_mtok != null ? "$" + fmt(r.price_prompt_per_mtok, 2) : "–"}</td></tr>`).join("") + `</table>`;
  if ((m.gpus_cheapest || []).length) html += `<h2>Cheapest available GPU by type</h2><p class="muted" style="margin:0 0 8px">From ${fmt(m.gpu_offers)} on-demand offers across GPU clouds.</p><table><tr><th>GPU</th><th>Cloud</th><th>Region</th><th class="num">$ per GPU-hour</th><th class="num hide-sm">GPUs per machine</th></tr>` +
    m.gpus_cheapest.slice(0, 15).map(r => `<tr><td><b>${esc(r.gpu_type)}</b></td><td>${esc(r.cloud)}</td><td>${esc(r.region_name || r.region)}</td><td class="num">$${fmt(r.usd_per_gpu_hour, 2)}</td><td class="num hide-sm">${fmt(r.num_gpus)}</td></tr>`).join("") + `</table>`;
  if ((m.carbon_uk || []).length) html += `<h2>UK grid carbon intensity, now</h2><table><tr><th>Region</th><th class="num">g CO₂ per kWh</th><th>Level</th></tr>` +
    m.carbon_uk.slice().sort((a, b) => a.gco2_per_kwh - b.gco2_per_kwh).map(r => `<tr><td>${esc(r.region)}</td><td class="num">${fmt(r.gco2_per_kwh)}</td><td>${esc(cap(r.index || ""))}</td></tr>`).join("") + `</table>`;
  $("#market-body").innerHTML = html;
  const st = m.settings || {};
  const saved = S.credentials.map(k => k.id).join();          // redraw when a key is added, but never while someone is typing
  if ($("#feeds-form").dataset.ready !== "keys:" + saved && !$("#feeds-form").contains(document.activeElement)) {
    const keys = [{id: "", label: "No key"}, ...S.credentials.map(k => ({id: k.id, label: k.name}))];
    $("#feeds-form").innerHTML = `
    <div class="panel"><div class="lbl"><b>Live sources</b><span>Public data, fetched by the gateway on a timer. Nothing about your traffic is sent.</span></div><div>
      <label class="check"><input type="checkbox" id="fd-on" ${st.enabled ? "checked" : ""}><div><b>Fetch live data</b><span>OpenRouter model statistics, Shadeform GPU prices, and UK grid carbon intensity.</span></div></label>
      <label class="f" for="fd-models">Models to track on OpenRouter, one per line</label>
      <textarea id="fd-models" rows="3" style="width:100%;padding:9px 11px;border:1px solid var(--contour);border-radius:var(--r);background:var(--field);color:var(--ink);font:inherit">${esc((st.openrouter_models || ["meta-llama/llama-3.1-8b-instruct"]).join("\n"))}</textarea>
      <div class="row">
        <div><label class="f" for="fd-or">OpenRouter key (for latency figures)</label><select id="fd-or">${keys.map(k => `<option value="${esc(k.id)}" ${k.id === (st.openrouter_credential || "") ? "selected" : ""}>${esc(k.label)}</option>`).join("")}</select></div>
        <div><label class="f" for="fd-sf">Shadeform key (optional)</label><select id="fd-sf">${keys.map(k => `<option value="${esc(k.id)}" ${k.id === (st.shadeform_credential || "") ? "selected" : ""}>${esc(k.label)}</option>`).join("")}</select></div>
      </div>
      <label class="check"><input type="checkbox" id="fd-carbon" ${st.carbon !== false ? "checked" : ""}><div><b>UK grid carbon intensity</b><span>National Energy System Operator data, CC BY 4.0.</span></div></label>
    </div></div>
    <div class="savebar" style="position:static"><button type="submit" class="btn primary">Save and fetch</button><span class="error" id="fd-error" role="alert"></span></div>`;
    $("#feeds-form").dataset.ready = "keys:" + saved;
    $("#feeds-form").onsubmit = async e => {
      e.preventDefault(); $("#fd-error").textContent = "";
      try {
        S.market = await api("PUT", "/humboldt/feeds", {enabled: $("#fd-on").checked, openrouter_models: $("#fd-models").value.split("\n"),
          openrouter_credential: $("#fd-or").value || null, shadeform_credential: $("#fd-sf").value || null, carbon: $("#fd-carbon").checked});
        toast("Sources saved"); renderMarket();
      } catch (x) { $("#fd-error").textContent = x.message; }
    };
  }
}
