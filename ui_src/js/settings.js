// ------------------------------------------------------------------ trust
async function renderTrust() {
  let t;
  try { t = await api("GET", "/humboldt/trust"); } catch (e) { return; }
  const rows = [
    ["Prompt and response content stored", t.prompt_content_stored ? "Yes" : "No. Forwarded to your servers only."],
    ["What is kept", `${fmt(t.stored.prefix_hashes)} prefix hashes, ${fmt(t.stored.decision_log_entries)} routing decisions, ${fmt(t.stored.timing_samples)} timings`],
    ["How long", t.retention],
    ["Outbound connections", t.outbound_connections.join("; ")],
    ["Data residency rules", typeof t.data_residency === "string" ? t.data_residency : Object.entries(t.data_residency).map(([r, s]) => `Callers from ${cap(r)} may use ${s.map(cap).join(" and ")} only`).join("; ")],
    ["API keys", `${t.api_keys.count} saved, in a separate file${t.api_keys.file_mode ? ` (permissions ${t.api_keys.file_mode})` : ""}, never in the config file`],
    ["Admin sign-in", `${t.admin_account.password_hash}${t.admin_account.file_mode ? `, file permissions ${t.admin_account.file_mode}` : ""}`],
    ["Sessions", t.sessions],
    ["Inference endpoint", t.inference_endpoint_auth],
  ];
  $("#trust").innerHTML = `<table class="prose" style="margin-top:12px">${rows.map(([k, v]) => `<tr><td style="width:240px"><b>${esc(k)}</b></td><td>${esc(v)}</td></tr>`).join("")}</table>`;
}

// ------------------------------------------------------------------ settings
function renderSettings() {
  const t = $("#keys");
  if (!S.credentials.length) t.innerHTML = `<tr><td class="empty">No keys saved. Add one below, then choose it when you add a connector.</td></tr>`;
  else t.innerHTML = `<tr><th>Name</th><th>Provider</th><th>Key</th><th class="hide-sm">Added</th><th>Used by</th><th></th></tr>` +
    S.credentials.map(k => `<tr><td><b>${esc(k.name)}</b></td><td>${esc(providerLabel(k.provider))}</td><td class="muted">${k.ending ? `…${esc(k.ending)}` : "Saved"}</td>
      <td class="hide-sm muted">${k.added ? new Date(k.added * 1000).toLocaleDateString("en-GB", {day: "numeric", month: "short", year: "numeric"}) : "–"}</td>
      <td>${k.used_by.length ? esc(k.used_by.join(", ")) : `<span class="dim">Not in use</span>`}</td>
      <td class="num"><button class="btn quiet" data-delkey="${esc(k.id)}" ${k.used_by.length ? `disabled title="Choose another key for ${esc(k.used_by.join(", "))} first"` : ""}>Delete</button></td></tr>`).join("");
  const sel = $("#k-provider"); if (!sel.options.length) fillSelect(sel, S.catalog.providers.map(p => ({id: p.id, label: p.label})), "together");
  $("#acct-line").textContent = S.live ? `Signed in as ${S.username}.` : "Demo data. Account settings need a running gateway.";
}
async function saveKey(e) {
  e.preventDefault(); $("#k-error").textContent = "";
  try {
    const k = await api("POST", "/humboldt/credentials", {name: $("#k-name").value.trim(), provider: $("#k-provider").value, key: $("#k-key").value.trim()});
    $("#k-name").value = ""; $("#k-key").value = ""; toast(`${k.name} saved`);
    S.credentials = await api("GET", "/humboldt/credentials"); renderSettings();
  } catch (x) { $("#k-error").textContent = x.message; }
}
async function deleteKey(id) {
  const k = S.credentials.find(c => c.id === id);
  try { await api("DELETE", `/humboldt/credentials/${encodeURIComponent(id)}`); toast(`${k.name} deleted`); S.credentials = await api("GET", "/humboldt/credentials"); renderSettings(); }
  catch (x) { $("#k-error").textContent = x.message; }
}
async function changePassword(e) {
  e.preventDefault(); $("#pw-error").textContent = "";
  try { await api("POST", "/humboldt/auth/password", {current: $("#pw-cur").value, new: $("#pw-new").value}); $("#pw-cur").value = ""; $("#pw-new").value = ""; toast("Password changed"); }
  catch (x) { $("#pw-error").textContent = x.message; }
}
async function signOut() {
  try { await api("POST", "/humboldt/auth/logout"); } catch (e) { /* already out */ }
  location.reload();
}
