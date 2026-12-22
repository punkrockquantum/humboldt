// ------------------------------------------------------------------ pilot
const MODES = [["shadow", "Shadow", "Humboldt decides in parallel and records what it would have done. Traffic is untouched."],
  ["canary", "Canary", "A small share of conversations goes through Humboldt."],
  ["split", "Split for the pilot measurement", "The agreed share goes through Humboldt; the rest is the control group."],
  ["full", "Full", "Humboldt routes everything."]];

function renderPilotStatus() {
  const ro = S.rollout, pv = S.pilot;
  if (!ro) return;
  const v = pv && pv.verdict;
  const col = {met: "var(--current)", "not met": "var(--fault)"}[v && v.status] || "var(--buoy)";
  let html = "";
  if (ro.mode === "stopped" && ro.stopped) html += `<p class="demo-note" style="border-color:var(--fault)">Stopped: ${esc(ro.stopped.reason)}. Everything is going the current way. To resume, check the mode below and save the rollout.</p>`;
  if (v) {
    html += `<div class="figures" style="margin-top:0"><div><b style="color:${col};text-shadow:none">${esc(cap(v.status || "no plan"))}</b><span>${esc(v.detail || "")}</span></div>` +
      (v.change != null ? `<div><b>${v.change < 0 ? "−" : "+"}${fmt(Math.abs(v.change) * 100)}%</b><span>${esc(v.metric_name || "Change")} against the current setup (95% range ${fmt(v.ci95[0] * 100)}% to ${fmt(v.ci95[1] * 100)}%)</span></div>
        <div><b>${fmt(v.control_value_s, 2)} s → ${fmt(v.humboldt_value_s, 2)} s</b><span>current setup, then Humboldt</span></div><div><b>${fmt(v.requests_per_side)}</b><span>requests per side</span></div>` : "") + `</div>`;
  }
  const sh = ro.shadow || {};
  if (sh.requests) html += `<p class="pilot">Shadow, ${fmt(sh.requests)} requests: Humboldt would have routed <b>${fmt(sh.would_route_differently_pct)}%</b> differently, ${fmt(sh.would_move_to_other_site_pct, 1)}% to another site. Estimated p95 time to first token ${fmt(sh.estimated_ttft_p95_control_s, 2)} s now, ${fmt(sh.estimated_ttft_p95_humboldt_s, 2)} s with Humboldt. ${esc(sh.note)}</p>`;
  $("#pilot-verdict").innerHTML = html;
}

function renderPilotForms() {
  const ro = S.rollout, plan = (S.pilot && S.pilot.plan) || {};
  if (!ro) return;
  const pol = S.catalog.policies.filter(p => p.id !== "humboldt");
  const g = ro.guardrail || {};
  $("#rollout-form").innerHTML = `
  <div class="panel"><div class="lbl"><b>Mode</b><span>Each conversation stays on one side throughout.</span></div><div>
    ${MODES.map(([id, name, d]) => `<label class="check"><input type="radio" name="mode" value="${id}" ${(ro.mode === "stopped" ? ro.previous_mode : ro.mode) === id ? "checked" : ""}><div><b>${name}</b><span>${d}</span></div></label>`).join("")}
    <div class="row" style="margin-top:8px">
      <div><label class="f" for="ro-canary">Canary share, %</label><input id="ro-canary" type="number" min="1" max="50" value="${ro.canary_pct}"></div>
      <div><label class="f" for="ro-split">Split share, %</label><input id="ro-split" type="number" min="1" max="100" value="${ro.split_pct}"></div>
    </div>
    <label class="f" for="ro-control">The customer's current setup (control)</label>
    <select id="ro-control" style="max-width:360px">${pol.map(p => `<option value="${p.id}" ${p.id === ro.control_policy ? "selected" : ""}>${esc(policyName(p.id))}</option>`).join("")}</select>
  </div></div>
  <div class="panel"><div class="lbl"><b>Safety switch</b><span>Hands everything back to the current setup when Humboldt is worse than allowed, once both sides have enough requests.</span></div><div>
    <div class="row4" style="grid-template-columns:repeat(3,1fr)">
      <div><label class="f" for="g-p95">Max p95 worse by, %</label><input id="g-p95" type="number" min="1" value="${g.max_p95_regression_pct}"></div>
      <div><label class="f" for="g-err">Max error rate, %</label><input id="g-err" type="number" min="0.1" step="0.1" value="${g.max_error_rate_pct}"></div>
      <div><label class="f" for="g-min">Requests per side first</label><input id="g-min" type="number" min="50" value="${g.min_requests}"></div>
    </div>
  </div></div>
  <div class="savebar" style="position:static"><button type="submit" class="btn primary">Save rollout</button><button type="button" class="btn danger" id="ro-stop">Stop now</button><span class="error" id="ro-error" role="alert"></span></div>`;
  $("#rollout-form").onsubmit = async e => {
    e.preventDefault(); $("#ro-error").textContent = "";
    try {
      S.rollout = await api("PUT", "/humboldt/rollout", {mode: $("#rollout-form").querySelector("input[name=mode]:checked").value,
        canary_pct: +$("#ro-canary").value, split_pct: +$("#ro-split").value, control_policy: $("#ro-control").value,
        guardrail: {max_p95_regression_pct: +$("#g-p95").value, max_error_rate_pct: +$("#g-err").value, min_requests: +$("#g-min").value}});
      toast("Rollout saved"); renderPilotStatus();
    } catch (x) { $("#ro-error").textContent = x.message; }
  };
  $("#ro-stop").onclick = async () => {
    try { S.rollout = await api("POST", "/humboldt/rollout/stop"); toast("Stopped. Traffic is going the current way."); renderPilotForms(); renderPilotStatus(); }
    catch (x) { $("#ro-error").textContent = x.message; }
  };
  $("#pilot-form").innerHTML = `
  <div class="panel"><div class="lbl"><b>What counts as success</b><span>Fixed before the pilot starts and printed on the report.</span></div><div>
    <label class="f" for="pl-customer">Customer</label><input id="pl-customer" type="text" value="${esc(plan.customer || "")}">
    <div class="row">
      <div><label class="f" for="pl-metric">Measure</label><select id="pl-metric">${[["ttft_p99", "p99 time to first token"], ["ttft_p95", "p95 time to first token"], ["ttft_p50", "Median time to first token"], ["response_mean", "Mean full response time"], ["workflow_p50", "Median workflow completion time"]].map(([v, l]) => `<option value="${v}" ${(plan.metric || "ttft_p99") === v ? "selected" : ""}>${l}</option>`).join("")}</select></div>
      <div><label class="f" for="pl-target">Improvement needed, %</label><input id="pl-target" type="number" min="1" max="90" value="${plan.target_improvement_pct || 20}"></div>
    </div>
    <div class="row">
      <div><label class="f" for="pl-min">Requests per side before a verdict</label><input id="pl-min" type="number" min="500" value="${plan.min_requests || 5000}"></div>
      <div><label class="f" for="pl-fee">Pilot fee</label><input id="pl-fee" type="text" value="${esc(plan.pilot_fee || "")}" placeholder="$50,000 for 90 days"></div>
    </div>
    <div class="row">
      <div><label class="f" for="pl-start">Start</label><input id="pl-start" type="text" value="${esc(plan.start || "")}" placeholder="2027-01-15"></div>
      <div><label class="f" for="pl-end">End</label><input id="pl-end" type="text" value="${esc(plan.end || "")}" placeholder="2027-04-15"></div>
    </div>
    <label class="f" for="pl-conv">If the target is met</label><input id="pl-conv" type="text" value="${esc(plan.conversion || "")}" placeholder="Annual licence at 20% of measured GPU savings, minimum $250,000">
    <div class="hint">The verdict is "met" only if the measured improvement reaches the target and the whole 95% range is an improvement.</div>
  </div></div>
  <div class="savebar" style="position:static"><button type="submit" class="btn primary">Save criteria</button><span class="error" id="pl-error" role="alert"></span></div>`;
  $("#pilot-form").onsubmit = async e => {
    e.preventDefault(); $("#pl-error").textContent = "";
    try {
      S.pilot = await api("PUT", "/humboldt/pilot", {customer: $("#pl-customer").value, metric: $("#pl-metric").value,
        target_improvement_pct: +$("#pl-target").value, min_requests: +$("#pl-min").value, pilot_fee: $("#pl-fee").value,
        start: $("#pl-start").value, end: $("#pl-end").value, conversion: $("#pl-conv").value});
      toast("Success criteria saved"); renderPilotStatus();
    } catch (x) { $("#pl-error").textContent = x.message; }
  };
}
