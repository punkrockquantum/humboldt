// ------------------------------------------------------------------ routing comparison (replay)
const versus = (() => {
  const W = 560, H = 318, DUR = (SHOW.meta.window_s[1] - SHOW.meta.window_s[0]) * 1000, FLY = 950;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const names = SHOW.meta.names, siteOf = n => n.slice(0, 3) === "lon" ? 0 : 1;
  const regionY = [62, 160, 258];
  const perSite = SHOW.meta.sites.london, rowsPerSite = Math.ceil(perSite / 4), th = rowsPerSite > 2 ? 25 : 40;
  const siteTop = [30, 30 + rowsPerSite * (th + 6) + 34];
  const tiles = names.map((n, i) => {
    const s = siteOf(n), k = i - (s ? perSite : 0), col = k % 4, row = Math.floor(k / 4);
    return {x: 316 + col * 58, y: siteTop[s] + row * (th + 6), w: 52, h: th};
  });
  const sides = [{key: "typical", c: null, ctx: null, flash: new Float32Array(names.length), tally: "#t-old"},
                 {key: "humboldt", c: null, ctx: null, flash: new Float32Array(names.length), tally: "#t-new"}];
  let t0 = null, last = -1, running = false, visible = true, raf = 0, prevT = 0;

  function setup() {
    for (const sd of sides) {
      sd.c = $(sd.key === "typical" ? "#vs-old" : "#vs-new");
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      sd.c.width = W * dpr; sd.c.height = H * dpr;
      sd.ctx = sd.c.getContext("2d"); sd.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      sd.data = SHOW[sd.key];
      sd.p = 0;
    }
    bench();
    new IntersectionObserver(es => { visible = es[0].isIntersecting; kick(); }).observe($("#versus"));
    document.addEventListener("visibilitychange", kick);
  }

  function pathPt(r, g, u) {
    const x0 = 96, y0 = regionY[r], tl = tiles[g], x1 = tl.x + tl.w / 2, y1 = tl.y + tl.h / 2, cx = 210, cy = (y0 + y1) / 2;
    const a = 1 - u;
    return [a * a * x0 + 2 * a * u * cx + u * u * x1, a * a * y0 + 2 * a * u * cy + u * u * y1];
  }

  function draw(sd, t) {
    const g = sd.ctx, d = sd.data, sec = Math.min(d.util.length - 1, Math.floor(t / 1000));
    g.clearRect(0, 0, W, H);
    // regions
    g.font = "600 13px 'Schibsted Grotesk', sans-serif"; g.textBaseline = "middle";
    const ser = d.series[sec];
    ["London", "Frankfurt", "Virginia"].forEach((name, i) => {
      g.fillStyle = "#eeeaff"; g.fillText(name, 10, regionY[i] - 12);
      g.save(); g.shadowColor = "#ff2fb3"; g.shadowBlur = 10; g.fillStyle = "#ff2fb3";
      g.beginPath(); g.arc(96, regionY[i], 4.5, 0, 6.283); g.fill(); g.restore();
    });
    g.font = "12px 'Schibsted Grotesk', sans-serif"; g.fillStyle = "#6f6995";
    g.fillText("Callers", 10, 22);
    g.fillText(`London, ${SHOW.meta.sites.london} GPUs`, 316, siteTop[0] - 12);
    g.fillText(`Virginia, ${SHOW.meta.sites.virginia} GPUs`, 316, siteTop[1] - 12);
    // tiles
    const util = d.util[sec], reb = d.rebuild[sec];
    for (let i = 0; i < tiles.length; i++) {
      const tl = tiles[i], u = (+util[i]) / 9, rb = (+reb[i]) / 9, f = sd.flash[i];
      g.fillStyle = "rgba(255,255,255,0.025)"; g.fillRect(tl.x, tl.y, tl.w, tl.h);
      // brightness = how busy; the magenta share of the tile = GPU time spent rebuilding context
      const a = 0.10 + 0.62 * u;
      g.fillStyle = `rgba(34,230,255,${a.toFixed(3)})`; g.fillRect(tl.x, tl.y, tl.w, tl.h * (1 - rb));
      g.fillStyle = `rgba(255,47,179,${Math.min(1, a + 0.15).toFixed(3)})`; g.fillRect(tl.x, tl.y + tl.h * (1 - rb), tl.w, tl.h * rb);
      g.lineWidth = 1; g.strokeStyle = f > 0.02 ? `rgba(238,234,255,${(0.25 + f * 0.7).toFixed(2)})` : "#2a2448";
      g.strokeRect(tl.x + .5, tl.y + .5, tl.w - 1, tl.h - 1);
      sd.flash[i] = f * 0.9;
    }
    // particles
    const P = d.particles;
    while (sd.p < P.length && P[sd.p][0] + FLY < t) sd.p++;
    for (let k = sd.p; k < P.length && P[k][0] <= t; k++) {
      const [st, r, gi, kind] = P[k], u = (t - st) / FLY;
      if (u < 0 || u > 1) continue;
      const col = kind ? "255,47,179" : "34,230,255";
      for (let j = 6; j >= 0; j--) {
        const uu = Math.max(0, u - j * 0.022), [x, y] = pathPt(r, gi, uu);
        g.fillStyle = `rgba(${col},${(0.95 - j * 0.13).toFixed(2)})`;
        g.beginPath(); g.arc(x, y, j ? 1.5 : 2.4, 0, 6.283); g.fill();
      }
      if (u > 0.93) sd.flash[gi] = 1;
    }
    // queue indicator
    if (ser.waiting > 5) {
      g.fillStyle = "#ff2fb3"; g.font = "600 12px 'Schibsted Grotesk', sans-serif";
      g.fillText(`${ser.waiting} waiting for a GPU`, 10, 304);
    } else { g.fillStyle = "#6f6995"; g.font = "12px 'Schibsted Grotesk', sans-serif"; g.fillText(ser.waiting ? `${ser.waiting} waiting, clears at once` : "No queue", 10, 304); }
  }

  function tallies(sec) {
    for (const sd of sides) {
      const x = sd.data.series[sec], hot = sd.key === "typical" ? (x.p99 > SHOW.meta.slo_s) : true;
      $(sd.tally).innerHTML =
        `<div><b class="${hot ? "hot" : ""}">${x.p95 != null ? fmt(x.p95, 2) + " s" : "–"}</b>p95 first token, last 10 s</div>` +
        `<div><b class="${hot ? "hot" : ""}">${x.p99 != null ? fmt(x.p99, 2) + " s" : "–"}</b>p99 first token, last 10 s</div>` +
        `<div><b class="${sd.key === "typical" || x.rebuilt < .2 ? "hot" : ""}">${fmt(x.rebuilt * 100)}%</b>of prompt tokens rebuilt</div>` +
        `<div><b>${x.slo != null ? fmt(x.slo * 100) + "%" : "–"}</b>answered within ${fmt(SHOW.meta.slo_s)}&nbsp;s</div>`;
    }
    const s = sec + 1, rps = sides[1].data.series[sec].rps;
    $("#vs-clock").textContent = `Replay ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")} of ${Math.floor(DUR / 60000)}:${String((DUR / 1000) % 60).padStart(2, "0")}, ${fmt(rps)} requests a second`;
  }

  function frame(now) {
    if (!running) return;
    if (t0 === null) t0 = now;
    const t = (now - t0) % DUR;
    if (t < prevT) { for (const sd of sides) { sd.p = 0; sd.flash.fill(0); } }
    prevT = t;
    for (const sd of sides) draw(sd, t);
    const sec = Math.floor(t / 1000);
    if (sec !== last) { last = sec; tallies(sec); }
    raf = requestAnimationFrame(frame);
  }

  function kick() {
    const should = visible && !document.hidden && !$("#versus").hidden && S.view === "fleet";
    if (reduce) { const sec = 60; for (const sd of sides) { sd.p = 0; draw(sd, sec * 1000); } tallies(sec); return; }
    if (should && !running) { running = true; t0 = t0 === null ? null : performance.now() - ((last + 1) * 1000); raf = requestAnimationFrame(frame); }
    if (!should && running) { running = false; cancelAnimationFrame(raf); }
  }

  function bench() {
    const E = SHOW.evaluation, M = SHOW.meta;
    if (!E) { $("#bench").innerHTML = ""; $("#bench-note").textContent = "Run python -m bench.real_eval for the evaluation figures."; return; }
    const ab = E.scenarios.agents_balanced, au = E.scenarios.agents_uneven, cap = E.capacity;
    const c3 = r => cap[r]["max_load_p99_under_3.0s"];
    const pc = (a, b) => fmt((1 - b / a) * 100);
    const fewer = 1 - c3("llmd") / c3("humboldt");
    $("#bench").innerHTML =
      `<div><b>${fmt(ab.typical.ttft_p99_s, 1)} s to ${fmt(ab.humboldt.ttft_p99_s, 1)} s</b><span>p99 time to first token on real Copilot agent traffic, against typical routing (${pc(ab.typical.ttft_p99_s, ab.humboldt.ttft_p99_s)}% lower). llm-d is close (${fmt(ab.llmd.ttft_p99_s, 1)} s) when demand is even.</span></div>` +
      `<div><b>${fmt(au.llmd.ttft_p99_s, 1)} s to ${fmt(au.humboldt.ttft_p99_s, 1)} s</b><span>p99 against llm-d when 70% of callers are in one region (typical routing: ${fmt(au.typical.ttft_p99_s, 1)} s). Humboldt moves ${fmt(au.humboldt.cross_site_share * 100)}% of requests to the other site.</span></div>` +
      `<div><b>${fmt(c3("typical") * 100)}% / ${fmt(c3("llmd") * 100)}% / ${fmt(c3("humboldt") * 100)}%</b><span>share of the Copilot peak hour 8 GPUs carry with p99 under 3 s: typical, llm-d, Humboldt. About ${fmt(fewer * 100)}% fewer GPUs than llm-d for agent traffic like this.</span></div>`;
    $("#bench-note").textContent =
      `Simulation on real traces, not yet a measurement on real GPUs. Traffic: ${M.traffic}, plus Moonshot AI's Mooncake chat and tool traces in the evaluation. ` +
      `GPUs: ${M.calibration}. Humboldt was tuned on other parts of the Copilot trace, not on the parts scored here. llm-d is its default scheduler ported from source, one per site. ` +
      `On the Mooncake chat trace, which shares little context, the gain over typical routing is smaller (p99 ${fmt(E.scenarios.chat_balanced.humboldt.ttft_p99_s, 2)} s against ${fmt(E.scenarios.chat_balanced.typical.ttft_p99_s, 2)} s). ` +
      `With an EU data-residency rule, EU callers cannot be moved to the US, and the gain against llm-d under lopsided demand falls to p99 ${fmt(E.scenarios.agents_uneven_eu_residency.llmd.ttft_p99_s, 1)} s against ${fmt(E.scenarios.agents_uneven_eu_residency.humboldt.ttft_p99_s, 1)} s. ` +
      `Caller regions are assigned by stated shares because the traces do not record them. A pilot measures the real figure on your own traffic.`;
  }
  return {setup, kick};
})();
