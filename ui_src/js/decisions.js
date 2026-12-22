// ------------------------------------------------------------------ decisions
function renderDecisions() {
  const rows = S.decisions.slice(-60).reverse();
  if (!rows.length) { $("#decisions").innerHTML = `<tr><td class="empty">No requests yet. Send traffic to this gateway's /v1/chat/completions and decisions appear here.</td></tr>`; return; }
  $("#decisions").innerHTML = `<tr><th>Time</th><th>From</th><th>Sent to</th><th class="hide-sm">Policy</th><th>Why</th><th class="num">Expected first token</th></tr>` +
    rows.map(d => `<tr><td class="muted">${new Date(d.t * 1000).toLocaleTimeString("en-GB")}</td><td>${esc(cap(d.region))}</td><td><b>${esc(d.backend)}</b></td>
      <td class="hide-sm muted">${esc(policyName(d.arm))}</td><td>${esc(cap(d.reason || ""))}</td><td class="num">${d.est_ttft_s != null ? fmt(d.est_ttft_s, 2) + " s" : "–"}</td></tr>`).join("");
}
