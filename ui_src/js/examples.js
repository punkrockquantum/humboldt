// ------------------------------------------------------------------ examples
// 195 situations, each simulated with every router (humboldt/examples.py). All text and verdicts here are worked
// out from the results, never written by hand.
const examples = (() => {
  const X = EXAMPLES, NAMES = {typical: "Typical routing", llmd: "llm-d", humboldt: "Humboldt"}, COLOURS = {typical: "var(--magenta)", llmd: "var(--buoy)", humboldt: "var(--current)"};
  const ORDER = ["typical", "llmd", "humboldt"], LOADS = Object.keys(X.loads).map(Number), Q = X.quantiles;
  const START = [
    ["agents.two-large.even.50", "A busy afternoon", "Coding agents, callers spread out"],
    ["agents.two-large.uneven.35", "Demand piles into one region", "70% of callers near one site"],
    ["agents.two-large.uneven-eu.35", "EU data must stay in the EU", "Same surge, fewer places to send it"],
    ["agents.two-small.even.80", "A small fleet near its limit", "4 GPUs, very high load"],
    ["chat.two-large.even.50", "Ordinary chat", "Little context to reuse"],
    ["tools.three.even.65", "Three sites, bursts of tool calls", "8 GPUs across three cities"],
    ["agents.one-site.even.35", "One site, normal day", "No second site to use"],
    ["agents.two-large.even.20.mem", "Quiet, with big memory caches", "Little left for routing to fix"],
  ];
  const sel = {traffic: "agents", layout: "two-large", demand: "even", load: 50, mem: false};
  const idOf = s => [s.traffic, s.layout, s.demand, s.load].join(".") + (s.mem ? ".mem" : "");
  const slug = id => "ex-" + id.replace(/\./g, "-"), bySlug = Object.fromEntries(Object.keys(X.cases).map(id => [slug(id), id]));
  const parse = id => { const [traffic, layout, demand, load, mem] = id.split("."); return {traffic, layout, demand, load: +load, mem: !!mem}; };
  const sec = v => v < 10 ? fmt(v, 2) + " s" : fmt(v, 1) + " s";

  // same rule as humboldt.examples.verdict; tests/test_examples.py checks that both agree on every case
  function verdict(c, against, metric = "p99") {
    const h = c.humboldt, o = c[against], change = h[metric] / o[metric] - 1, each = h.runs.map((r, i) => r[metric] / o.runs[i][metric] - 1);
    if (change <= -X.level && each.every(x => x < 0)) return ["ahead", change];
    if (change >= X.level && each.every(x => x > 0)) return ["behind", change];
    return ["level", change];
  }
  const count = (against, metric) => { const n = {ahead: 0, level: 0, behind: 0}; for (const c of Object.values(X.cases)) n[verdict(c, against, metric)[0]]++; return n; };

  function choose(id, push = true) {
    if (!X.cases[id]) return;
    Object.assign(sel, parse(id));
    if (push) try { history.replaceState(null, "", "#" + slug(id)); } catch (e) { /* sandboxed */ }
    render();
  }
  function set(k, v) {
    sel[k] = v;
    if (sel.layout === "one-site") sel.demand = "even";
    if (sel.layout !== "two-large") sel.mem = false;
    choose(idOf(sel));
  }

  const seg = (k, label, opts, off) => `<fieldset class="seg" ${off ? "disabled" : ""}><legend>${label}</legend>${opts.map(([v, l]) =>
    `<button type="button" data-k="${k}" data-v="${v}" aria-pressed="${String(sel[k]) === String(v)}">${esc(l)}</button>`).join("")}</fieldset>`;

  function sentence(c) {
    const [vt, ct] = verdict(c, "typical"), [vl, cl] = verdict(c, "llmd");
    const say = (v, ch, who) => v === "level" ? `about level with ${who}` : `${fmt(Math.abs(ch) * 100)}% ${v === "ahead" ? "shorter" : "longer"} than ${who}`;
    return `Humboldt's slowest 1% of requests wait ${sec(c.humboldt.p99)} or more for the first word: ${say(vt, ct, "typical routing")}, and ${say(vl, cl, "llm-d")}.`;
  }

  function overloaded(c) {      // one request in ten waiting over 5 s means requests arrive faster than they are served
    const over = ORDER.filter(r => c[r].q[Q.indexOf(90)] > 5).map(r => NAMES[r]), n = over.length;
    if (!n) return "";
    const who = n === 3 ? "Every router is" : `${n === 1 ? over[0] + " is" : over.join(" and ") + " are"}`;
    return `<p class="demo-note">${who} overloaded here: requests arrive faster than the fleet serves them, so waits keep growing for as long as this lasts. ${n === 3 ? "Routing can't fix that: the callers need more GPUs, or permission to use another site." : `Read the gap as "keeps up" against "doesn't", not as a typical saving.`}</p>`;
  }

  // ---- charts: thin lines, direct labels, a readout on hover; the table below holds every number
  function plot(el, xs, xLabels, series, xTitle, mark) {
    const W = Math.max(300, el.clientWidth || 480), H = 250, L = 44, R = 106, T = 14, B = 42;
    const top = Math.max(...series.flatMap(s => s.y)) * 1.06, step = [0.1, .2, .25, .5, 1, 2, 2.5, 5, 10, 20, 25, 50].find(s => top / s <= 5) || 100;
    const x = i => L + (W - L - R) * i / (xs.length - 1), y = v => T + (H - T - B) * (1 - v / top);
    let g = "";
    for (let v = 0; v <= top; v += step) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" class="grid"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${fmt(v, step < 1 ? (step === .25 ? 2 : 1) : 0)}</text>`;
    if (mark != null) g += `<line x1="${x(mark)}" x2="${x(mark)}" y1="${T}" y2="${H - B}" class="mark-x"/>`;
    xLabels.forEach((l, i) => g += `<text x="${x(i)}" y="${H - B + 18}" text-anchor="middle" class="${i === mark ? "on" : ""}">${esc(l)}</text>`);
    g += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">${esc(xTitle)}</text>`;
    const ends = series.map(s => ({s, at: y(s.y.at(-1))})).sort((a, b) => a.at - b.at);
    ends.forEach((e, i) => { if (i && e.at - ends[i - 1].at < 16) e.at = ends[i - 1].at + 16; });
    const over = ends.at(-1).at - (H - B); if (over > 0) ends.forEach(e => e.at -= over);
    for (const {s, at} of ends) {
      g += `<polyline fill="none" stroke="${s.c}" stroke-width="2" stroke-linejoin="round" points="${s.y.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ")}"/>` +
        `<circle cx="${x(s.y.length - 1)}" cy="${y(s.y.at(-1))}" r="4" fill="${s.c}"/><text x="${W - R + 10}" y="${at + 4}" class="lab">${esc(s.n)}</text>`;
    }
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(xTitle)}: ${series.map(s => `${s.n} ${sec(s.y.at(-1))}`).join(", ")} at the right-hand end">${g}<g class="cross"></g></svg><div class="tip" hidden></div>`;
    const svg = el.firstChild, tip = el.lastChild, near = ev => { const r = svg.getBoundingClientRect(); return Math.max(0, Math.min(xs.length - 1, Math.round(((ev.clientX - r.left) * W / r.width - L) / (W - L - R) * (xs.length - 1)))); };
    svg.onpointermove = ev => {
      const i = near(ev);
      svg.querySelector(".cross").innerHTML = `<line x1="${x(i)}" x2="${x(i)}" y1="${T}" y2="${H - B}" class="mark-x"/>` + series.map(s => `<circle cx="${x(i)}" cy="${y(s.y[i])}" r="4" fill="${s.c}" stroke="var(--paper)" stroke-width="2"/>`).join("");
      tip.hidden = false; tip.innerHTML = `<b>${esc(xs[i])}</b>` + series.map(s => `<span><i style="background:${s.c}"></i>${esc(s.n)}<em>${sec(s.y[i])}</em></span>`).join("");
      tip.style.left = Math.min(el.clientWidth - 180, Math.max(0, x(i) * svg.clientWidth / W + 12)) + "px";
    };
    svg.onpointerleave = () => { tip.hidden = true; svg.querySelector(".cross").innerHTML = ""; };
    return near;
  }

  function render() {
    const id = idOf(sel), c = X.cases[id], box = $("#ex-body");
    if (!c || !box) return;
    const chip = (against) => { const [v, ch] = verdict(c, against), [v2, ch2] = verdict(c, against, "conversation");
      const words = {ahead: "Ahead of", level: "Level with", behind: "Behind"}[v];
      return `<div class="chip ${v}"><b>${words} ${against === "llmd" ? "llm-d" : "typical routing"}</b><span>Slowest 1%: ${ch < 0 ? "−" : "+"}${fmt(Math.abs(ch) * 100)}%. ${sel.traffic === "agents" ? "Time per conversation" : "Time to the full answer"}: ${ch2 < 0 ? "−" : "+"}${fmt(Math.abs(ch2) * 100)}%${v2 === "level" ? " (level)" : ""}.</span></div>`; };
    const start = START.filter(([s]) => X.cases[s]);
    $("#ex-start").innerHTML = start.map(([s, t, d]) => `<button type="button" data-case="${s}" aria-pressed="${s === id}"><b>${esc(t)}</b><span>${esc(d)}</span></button>`).join("");
    $("#ex-controls").innerHTML =
      seg("traffic", "Traffic", Object.entries(X.traffic).map(([k, v]) => [k, v.label])) +
      seg("layout", "Fleet", Object.entries(X.layouts).map(([k, v]) => [k, v.label])) +
      seg("demand", "Where callers are", Object.entries(X.demand).map(([k, v]) => [k, v.label]), sel.layout === "one-site") +
      seg("load", "Load per GPU", LOADS.map(l => [l, X.loads[l]])) +
      seg("mem", "Extra memory caches", [["false", "Off"], ["true", "On"]], sel.layout !== "two-large") +
      `<p class="hint">${esc(X.traffic[sel.traffic].note)}.${sel.layout === "one-site" ? " With one site, where callers are makes no difference." : ""}${sel.layout !== "two-large" ? " Memory caches were tested on the two-site, 8-GPU fleet." : ""}</p>`;
    const gpus = Object.keys(c.humboldt.gpus), worst = Math.max(...ORDER.flatMap(r => gpus.map(g => c[r].gpus[g] || 0)));
    const rows = [["Typical wait for the first word (median)", r => sec(r.p50), "p50", 1], ["Slowest 5% wait at least", r => sec(r.p95), "p95", 1], ["Slowest 1% wait at least", r => sec(r.p99), "p99", 1],
      [sel.traffic === "agents" ? "Model time per conversation" : "Time to the full answer", r => sec(r.conversation), "conversation", 1], ["Context reused, not rebuilt", r => fmt(r.reuse * 100) + "%", "reuse", -1],
      ["Answered within 2 seconds", r => fmt(r.under2 * 100, 1) + "%", "under2", -1], ["Requests sent to a farther site", r => fmt(r.moved * 100) + "%", null, 0]];
    box.innerHTML = `
      <h2 class="ex-say">${esc(sentence(c))}</h2>
      ${overloaded(c)}
      <div class="chips">${chip("typical")}${chip("llmd")}</div>
      <div class="ex-charts"><figure><figcaption>How long callers wait, from the quickest to the slowest</figcaption><div class="plot" id="ex-q"></div></figure>
        <figure><figcaption>Slowest 1% as load rises. Select a load to open it.</figcaption><div class="plot pick" id="ex-l"></div></figure></div>
      <table class="ex-table"><tr><th>${fmt(c.humboldt.requests)} requests, same for each router</th>${ORDER.map(r => `<th class="num"><i class="key" style="background:${COLOURS[r]}"></i>${NAMES[r]}</th>`).join("")}</tr>
        ${rows.map(([l, f, k, dir]) => { const vals = ORDER.map(r => k ? c[r][k] * dir : 0), best = Math.min(...vals), shown = ORDER.map(r => f(c[r]));
          return `<tr><td>${l}</td>${ORDER.map((r, i) => `<td class="num">${k && shown[i] === shown[vals.indexOf(best)] && new Set(shown).size > 1 ? `<b>${shown[i]}</b>` : shown[i]}</td>`).join("")}</tr>`; }).join("")}
        <tr><td>Share of requests on each GPU</td>${ORDER.map(r => `<td class="num"><span class="bars" role="img" aria-label="${gpus.map(g => `${g} ${fmt((c[r].gpus[g] || 0) * 100)}%`).join(", ")}">${gpus.map(g => `<i title="${g}: ${fmt((c[r].gpus[g] || 0) * 100)}%" style="height:${Math.max(4, (c[r].gpus[g] || 0) / worst * 100)}%;background:${COLOURS[r]}"></i>`).join("")}</span></td>`).join("")}</tr></table>
      <div class="ex-check"><div><b>Check this result yourself</b><span>Runs all three routers again on the same traffic and compares every figure.</span><code>humboldt examples run ${id}</code></div>
        ${S.live ? `<button type="button" class="btn" id="ex-run">Run it now</button>` : ""}<span id="ex-ran" role="status"></span></div>`;
    plot($("#ex-q"), Q.map(q => `${fmt(q, q % 1 ? 1 : 0)}% wait less than`), Q.map(q => fmt(q, q % 1 ? 1 : 0)), ORDER.map(r => ({n: NAMES[r], c: COLOURS[r], y: c[r].q})), "Percentile of requests (seconds to first word)");
    const at = LOADS.map(l => X.cases[idOf({...sel, load: l})]);
    const near = plot($("#ex-l"), LOADS.map(l => X.loads[l]), LOADS.map(l => X.loads[l].replace("Near the limit", "Limit")), ORDER.map(r => ({n: NAMES[r], c: COLOURS[r], y: at.map(a => a[r].p99)})), "Load per GPU (seconds, slowest 1%)", LOADS.indexOf(sel.load));
    $("#ex-l svg").onclick = ev => set("load", LOADS[near(ev)]);
    if (S.live) $("#ex-run").onclick = () => run(id);
  }

  async function run(id) {
    const b = $("#ex-run"), out = $("#ex-ran"); b.disabled = true; out.textContent = "Running all three routers. This takes up to a minute.";
    try { const r = await api("POST", "/humboldt/examples/run", {case: id});
      out.textContent = r.matches ? `Matches the published figures. ${fmt(r.seconds)} seconds.` : `Does not match: largest difference ${r.largest_difference}. Please report this.`; }
    catch (e) { out.textContent = e.message; }
    b.disabled = false;
  }

  function score() {
    const n = Object.keys(X.cases).length, line = (against, metric) => { const k = count(against, metric);
      return `<div class="score"><div class="track">${["ahead", "level", "behind"].map(v => k[v] ? `<i class="${v}" style="flex:${k[v]}"></i>` : "").join("")}</div><span><b>${k.ahead}</b> ahead, <b>${k.level}</b> level, <b>${k.behind}</b> behind</span></div>`; };
    const not = Object.entries(X.cases).filter(([, c]) => ["typical", "llmd"].some(a => ["p99", "conversation"].some(m => verdict(c, a, m)[0] === "behind")));
    const name = id => { const s = parse(id); return `${X.traffic[s.traffic].label}, ${X.layouts[s.layout].label.toLowerCase()}, ${X.demand[s.demand].label.toLowerCase()}, ${X.loads[s.load].toLowerCase()}${s.mem ? ", memory caches on" : ""}`; };
    $("#ex-score").innerHTML = `<table class="scores"><tr><th>Humboldt, over all ${n} examples</th><th>Slowest 1% of waits</th><th>Total model time</th></tr>
      <tr><td>Against typical routing</td><td data-l="Slowest 1%">${line("typical", "p99")}</td><td data-l="Total model time">${line("typical", "conversation")}</td></tr>
      <tr><td>Against llm-d</td><td data-l="Slowest 1%">${line("llmd", "p99")}</td><td data-l="Total model time">${line("llmd", "conversation")}</td></tr></table>
      <p class="hint">Level means under ${fmt(X.level * 100)}% apart, or the two stretches of traffic disagreed.</p>` +
      (not.length ? `<details class="figs"><summary>The ${not.length} examples where Humboldt is behind on either measure</summary><ul class="behind">${not.map(([id, c]) => `<li><a href="#${slug(id)}" data-case="${id}">${esc(name(id))}</a>: ${
        ["typical", "llmd"].flatMap(a => [["p99", "slowest 1%"], ["conversation", "total model time"]].map(([m, l]) => { const [v, ch] = verdict(c, a, m); return v === "behind" ? `${l} ${fmt(ch * 100)}% worse than ${a === "llmd" ? "llm-d" : "typical routing"}` : null; })).filter(Boolean).join("; ")}</li>`).join("")}</ul></details>` : "");
  }

  function setup() {
    const pick = e => { const b = e.target.closest("[data-case]"); if (b) { e.preventDefault(); choose(b.dataset.case); if (b.tagName === "A") $("#ex-body").scrollIntoView({block: "start"}); } };
    $("#ex-start").onclick = pick; $("#ex-score").onclick = pick;
    $("#ex-controls").onclick = e => { const b = e.target.closest("[data-k]"); if (!b) return; const k = b.dataset.k, v = b.dataset.v;
      set(k, k === "load" ? +v : k === "mem" ? v === "true" : v); const again = $(`#ex-controls [data-k="${k}"][data-v="${v}"]`); if (again) again.focus(); };
    let w = 0; new ResizeObserver(() => { const now = $("#ex-body").clientWidth; if (now && Math.abs(now - w) > 4) { w = now; render(); } }).observe($("#ex-body"));
    score(); render();
  }
  return {setup, choose, bySlug, verdict, render};
})();
