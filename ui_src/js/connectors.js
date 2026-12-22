// ------------------------------------------------------------------ connectors
function renderConnectors() {
  if (!S.connectors.length) { $("#connectors").innerHTML = `<tr><td class="empty">No connectors yet. Add your first inference endpoint to start routing.</td></tr>`; return; }
  $("#connectors").innerHTML = `<tr><th>Name</th><th>Endpoint</th><th class="hide-sm">Hardware</th><th class="hide-sm">Model</th><th>Site</th><th>Role</th></tr>` +
    S.connectors.map(c => `<tr class="click" tabindex="0" data-edit="${esc(c.name)}"><td><b>${esc(c.name)}</b></td>
      <td>${esc(providerLabel(c.provider))}<div class="dim">${esc(host(c.url))}</div></td>
      <td class="hide-sm">${c.gpu === "api" ? "Managed" : `${c.gpu_count > 1 ? c.gpu_count + " × " : ""}${esc(gpuLabel(c.gpu))}`}</td>
      <td class="hide-sm">${esc(modelLabel(c.model))}</td><td>${esc(cap(c.site))}</td>
      <td>${c.tier === "partner" ? `<span class="role-spill">Spillover</span>` : "Our capacity"}</td></tr>`).join("");
}

const F = id => $("#c-" + id);
let editing = null, discovered = [], estDirty = false, lastFocus = null;

function fillSelect(sel, items, value) {
  sel.innerHTML = items.map(i => i.group
    ? `<optgroup label="${esc(i.group)}">${i.items.map(o => `<option value="${esc(o.id)}">${esc(o.label)}</option>`).join("")}</optgroup>`
    : `<option value="${esc(i.id)}">${esc(i.label)}</option>`).join("");
  if (value != null) sel.value = value;
}
function fillModels(value) {
  const cat = S.catalog.models.map(m => ({id: m.id, label: m.label}));
  const groups = [];
  if (discovered.length) groups.push({group: "Served by this endpoint", items: discovered.map(id => ({id, label: id}))});
  groups.push({group: "Catalogue", items: cat.filter(m => !discovered.includes(m.id))});
  if (value && !discovered.includes(value) && !cat.some(m => m.id === value)) groups[0].items.unshift({id: value, label: value});
  fillSelect(F("model"), groups, value || (discovered[0] || cat[0].id));
}
function fillSites(value) {
  const list = sites();
  fillSelect(F("site"), [...list.map(s => ({id: s, label: cap(s)})), {id: "__new", label: "New site…"}], value && list.includes(value) ? value : (list[0] || "__new"));
  $("#c-newsite-wrap").hidden = F("site").value !== "__new";
}
function providerChanged(keepUrl) {
  const p = S.catalog.providers.find(x => x.id === F("provider").value) || {};
  if (!keepUrl) F("url").value = p.url || "";
  $("#c-url-hint").textContent = p.hint || (p.url ? "Pre-filled for this provider. Change it if you use a regional or private endpoint." : "");
  if (p.kind === "api" && !keepUrl) F("gpu").value = "api";
  if (!keepUrl && p.kind === "api") { const k = S.credentials.find(c => c.provider === p.id); if (k) F("cred").value = k.id; }
}
async function refreshEstimate(force) {
  if (estDirty && !force) return;
  try {
    const e = await api("GET", `/humboldt/estimate?gpu=${encodeURIComponent(F("gpu").value)}&model=${encodeURIComponent(F("model").value)}${force === "count" ? `&gpu_count=${F("count").value}` : ""}`);
    if (force !== "count") F("count").value = e.gpu_count;
    F("slots").value = e.slots; F("prefill").value = e.prefill_tps; F("decode").value = e.decode_tps; F("cache").value = e.cache_tokens;
    $("#c-est-note").textContent = e.note || "";
    estDirty = false;
  } catch (err) { $("#c-est-note").textContent = err.message; }
}

function openDrawer(c) {
  editing = c || null; discovered = []; estDirty = !!c;
  lastFocus = document.activeElement;
  $("#drawer-title").textContent = c ? `Edit ${c.name}` : "Add connector";
  $("#c-save").textContent = c ? "Save changes" : "Add connector";
  $("#c-remove").hidden = !c; $("#c-confirm").hidden = true;
  $("#c-error").textContent = ""; $("#c-test-result").textContent = ""; $("#c-test-result").className = "result";
  fillSelect(F("provider"), S.catalog.providers.map(p => ({id: p.id, label: p.label})), c ? c.provider : "vllm");
  fillSelect(F("gpu"), S.catalog.gpus.map(g => ({id: g.id, label: g.label})), c ? (c.gpu || "H100-80G") : "H100-80G");
  F("url").value = c ? c.url : "";
  fillSelect(F("cred"), [{id: "", label: "No key"}, ...S.credentials.map(k => ({id: k.id, label: `${k.name}${k.ending ? ` (…${k.ending})` : ""}`}))], c ? (c.credential || "") : "");
  providerChanged(!!c);
  fillModels(c ? c.model : null);
  fillSites(c ? c.site : null);
  F("name").value = c ? c.name : ""; F("name").disabled = !!c;
  F("newsite").value = "";
  document.querySelector(`input[name=c-tier][value=${c ? c.tier : "own"}]`).checked = true;
  F("cost").value = c && c.cost_per_hour != null ? c.cost_per_hour : "";
  F("cpucache").value = c && c.cpu_cache_tokens ? c.cpu_cache_tokens : ""; F("blend").checked = !!(c && c.blend);
  if (c) { F("count").value = c.gpu_count; F("slots").value = c.slots; F("prefill").value = c.prefill_tps; F("decode").value = c.decode_tps; F("cache").value = c.cache_tokens; $("#c-est-note").textContent = "Current figures. Change the GPU or model to re-estimate."; }
  else refreshEstimate(true);
  const d = $("#drawer"); d.hidden = false;
  requestAnimationFrame(() => { d.classList.add("open"); $("#scrim").classList.add("open"); (c ? F("url") : F("provider")).focus(); });
}
function closeDrawer() {
  const d = $("#drawer"); d.classList.remove("open"); $("#scrim").classList.remove("open");
  setTimeout(() => { d.hidden = true; }, 260);
  if (lastFocus) lastFocus.focus();
}

async function testConnection() {
  const out = $("#c-test-result"), btn = $("#c-test");
  btn.disabled = true; out.className = "result"; out.textContent = "Testing…";
  try {
    const r = await api("POST", "/humboldt/connectors/test", {url: F("url").value.trim(), credential: F("cred").value || null, provider: F("provider").value, name: editing && editing.name});
    if (r.ok) {
      discovered = r.models || [];
      out.className = "result ok";
      out.textContent = `Reached in ${fmt(r.latency_ms)} ms. ${discovered.length ? `${discovered.length} model${discovered.length > 1 ? "s" : ""} available.` : "No model list returned."}`;
      const keep = F("model").value; fillModels(discovered.includes(keep) ? keep : discovered[0] || keep);
      $("#c-model-hint").textContent = discovered.length ? "Models this endpoint serves are listed first." : "Choose the model this endpoint serves.";
      refreshEstimate();
    } else { out.className = "result bad"; out.textContent = r.error; }
  } catch (e) { out.className = "result bad"; out.textContent = e.message; }
  btn.disabled = false;
}

async function saveConnector() {
  const err = $("#c-error"); err.textContent = "";
  const name = (editing ? editing.name : F("name").value.trim().toLowerCase());
  let site = F("site").value === "__new" ? F("newsite").value.trim().toLowerCase() : F("site").value;
  const url = F("url").value.trim();
  if (!/^https?:\/\//.test(url)) { err.textContent = "Enter an address starting with http:// or https://"; F("url").focus(); return; }
  if (!/^[a-z0-9_-]+$/.test(name)) { err.textContent = "Give it a name using lower-case letters, digits, - or _."; F("name").focus(); return; }
  if (!editing && S.connectors.some(c => c.name === name)) { err.textContent = `There is already a connector called ${name}.`; F("name").focus(); return; }
  if (!site) { err.textContent = "Name the new site."; F("newsite").focus(); return; }
  const body = {url, site, provider: F("provider").value, gpu: F("gpu").value, gpu_count: +F("count").value || 1, model: F("model").value,
    tier: document.querySelector("input[name=c-tier]:checked").value, slots: +F("slots").value, prefill_tps: +F("prefill").value,
    decode_tps: +F("decode").value, cache_tokens: +F("cache").value,
    cpu_cache_tokens: +F("cpucache").value || 0, blend: F("blend").checked};
  if (F("cost").value !== "") body.cost_per_hour = +F("cost").value;
  body.credential = F("cred").value || null;
  $("#c-save").disabled = true;
  try {
    await api("PUT", `/humboldt/connectors/${encodeURIComponent(name)}`, body);
    closeDrawer(); toast(editing ? `${name} saved` : `${name} added`); await refresh();
  } catch (e) { err.textContent = e.message; }
  $("#c-save").disabled = false;
}

async function removeConnector() {
  const name = editing.name;
  try { await api("DELETE", `/humboldt/connectors/${encodeURIComponent(name)}`); closeDrawer(); toast(`${name} removed`); await refresh(); }
  catch (e) { $("#c-error").textContent = e.message; }
}
