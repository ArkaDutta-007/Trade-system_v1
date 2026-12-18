// Chart view: candles, the 1D–2Y forecast cone, support/resistance, chart-pattern setups with trigger/stop/target,
// a buy/sell gauge, written reasons and a trigger simulator. Self-contained SVG (no third-party code: the page holds
// the access token and decrypted data). Works in live mode (/v1/chart) and from the encrypted snapshot shards.
"use strict";
const TF = { "1M": 21, "3M": 63, "6M": 126, "1Y": 252, "2Y": 504 };
const HIST = { 21: 84, 63: 168, 126: 252, 252: 504, 504: 504 };
const C = { tf: 63, show: { pat: true, lv: true, cone: true }, x: null, sel: null };

// ── data ────────────────────────────────────────────────────────────────────
async function chartKey(m) {
  const ch = S.snap.markets[m].chart; const k = "ck" + m + ch.salt;
  if (S.cache[k]) return S.cache[k];
  const d = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(S.token), "PBKDF2", false, ["deriveKey"]);
  return (S.cache[k] = await crypto.subtle.deriveKey({ name: "PBKDF2", hash: "SHA-256", salt: d(ch.salt), iterations: ch.iter }, base,
    { name: "AES-GCM", length: 256 }, false, ["decrypt"]));
}
async function getChart(t, opts = {}) {
  if (S.mode === "live") return api(`/v1/chart/${S.market}/${encodeURIComponent(t)}${opts.model ? "?reasons=model" : ""}`);
  const m = S.market, ch = S.snap.markets[m].chart;
  if (!ch) throw new Error("this snapshot has no charts yet");
  const sh = ch.shards[t]; if (!sh) throw new Error(`${t} has no chart today`);
  const ck = "sh" + sh;
  if (!S.cache[ck]) {
    const r = await fetch(`data/charts/${sh}.enc`, { cache: "no-store" }); if (!r.ok) throw new Error("chart shard missing");
    const b = await r.json(); const d = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
    const plain = await crypto.subtle.decrypt({ name: "AES-GCM", iv: d(b.iv) }, await chartKey(m), d(b.ct));
    const ds = new Blob([plain]).stream().pipeThrough(new DecompressionStream("gzip"));
    S.cache[ck] = JSON.parse(await new Response(ds).text());
  }
  return { ...S.cache[ck][t], cal: ch.cal, as_of: ch.as_of, evidence: ch.evidence };
}

// ── bars ────────────────────────────────────────────────────────────────────
function bars(x) {   // [{s: session offset (0 = last), d, o, h, l, c, v}]
  const n = x.c.length, last = x.cal.length - 1;
  return x.c.map((c, k) => ({ s: x.i0 + k - last, d: x.cal[x.i0 + k], o: x.o[k] ?? c, h: x.h[k] ?? c, l: x.l[k] ?? c, c, v: x.v?.[k] ?? 0 }))
    .filter((b, k) => k < n && b.c != null);
}
function weekly(bs) {
  const out = []; let cur = null;
  for (const b of bs) {
    const dt = new Date(b.d + "T00:00:00Z"); const wk = Math.floor((dt.getTime() / 864e5 + 3) / 7);
    if (!cur || cur.wk !== wk) { cur && out.push(cur); cur = { ...b, wk, s0: b.s }; }
    else { cur.h = Math.max(cur.h, b.h); cur.l = Math.min(cur.l, b.l); cur.c = b.c; cur.v += b.v; cur.s = b.s; cur.d = b.d; }
  }
  cur && out.push(cur); return out;
}
const addSessions = (d, n) => { const t = new Date(d + "T00:00:00Z"); let k = 0;
  while (k < n) { t.setUTCDate(t.getUTCDate() + 1); const w = t.getUTCDay(); if (w && w !== 6) k++; } return t.toISOString().slice(0, 10); };

// ── the forecast cone (fc rows: [h, exp, q05, q10, q25, q50, q75, q90, q95, view, z]) ──────────────────────
function cone(x, tf) {
  const last = x.c.at(-1);
  const rows = [[0, 0, 0, 0, 0, 0, 0, 0, 0]].concat((x.fc || []).filter((r) => r[0] <= tf).map((r) => [r[0], ...r.slice(1, 9)]));
  return rows.map((r) => ({ s: r[0], exp: last * (1 + r[1]), q: r.slice(2, 9).map((q) => last * (1 + q)) }));
}
function coneAt(cn, s) {   // interpolate quantiles at session offset s (log-linear between horizons)
  for (let k = 1; k < cn.length; k++) if (s <= cn[k].s) {
    const a = cn[k - 1], b = cn[k], w = (s - a.s) / (b.s - a.s || 1), li = (u, v) => Math.exp(Math.log(u) * (1 - w) + Math.log(v) * w);
    return { exp: li(a.exp, b.exp), q: a.q.map((u, i) => li(u, b.q[i])) };
  }
  return cn.at(-1);
}

// ── drawing ─────────────────────────────────────────────────────────────────
function drawChart(x) {
  const tf = C.tf, W = 1000, H = 470, L = 8, R = 930, T = 14, B = 380, VT = 390, VB = 440;
  let bs = bars(x).filter((b) => b.s > -HIST[tf]); const wk = tf >= 252; if (wk) bs = weekly(bs);
  if (bs.length < 2) return `<p class="msg">Not enough recent price history to draw this window.</p>`;
  const cn = C.show.cone ? cone(x, tf) : [];
  const s0 = Math.min(...bs.map((b) => wk ? b.s0 : b.s)), s1 = tf;
  const X = (s) => L + ((s - s0) / (s1 - s0)) * (R - L);
  let lo = Math.min(...bs.map((b) => b.l)), hi = Math.max(...bs.map((b) => b.h));
  if (cn.length > 1) { lo = Math.min(lo, ...cn.map((c) => c.q[0])); hi = Math.max(hi, ...cn.map((c) => c.q[6])); }
  const pats = C.show.pat ? (x.pat || []) : [];
  for (const p of pats) for (const v of [p.lvl, p.tgt, p.stop]) if (v && v > lo * 0.7 && v < hi * 1.3) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  lo *= 0.985; hi *= 1.015;
  const Y = (v) => B - ((Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))) * (B - T);
  const bw = Math.max(1, ((R - L) / (s1 - s0)) * (wk ? 5 : 1) * 0.7);
  const vmax = Math.max(...bs.map((b) => b.v), 1);
  const g = [];
  // grid + price axis
  const ticks = niceTicks(lo, hi);
  for (const v of ticks) g.push(`<line x1="${L}" x2="${R}" y1="${Y(v)}" y2="${Y(v)}" class="gr"/><text x="${R + 4}" y="${Y(v) + 4}" class="ax">${fmtP(v)}</text>`);
  g.push(`<line x1="${X(0)}" x2="${X(0)}" y1="${T}" y2="${VB}" class="now"/>`);
  // forecast cone
  if (cn.length > 1) {
    const band = (i, j, cl) => `<polygon class="${cl}" points="${cn.map((c) => `${X(c.s)},${Y(c.q[i])}`).join(" ")} ${cn.slice().reverse().map((c) => `${X(c.s)},${Y(c.q[j])}`).join(" ")}"/>`;
    g.push(band(0, 6, "c90"), band(1, 5, "c80"), band(2, 4, "c50"));
    g.push(`<polyline class="cmed" points="${cn.map((c) => `${X(c.s)},${Y(c.q[3])}`).join(" ")}"/>`);
    g.push(`<polyline class="cexp" points="${cn.map((c) => `${X(c.s)},${Y(c.exp)}`).join(" ")}"/>`);
    const e = cn.at(-1); g.push(`<text x="${X(e.s) - 4}" y="${Y(e.q[3]) - 6}" class="lbl" text-anchor="end">median ${fmtP(e.q[3])}</text>`);
  }
  // support / resistance
  if (C.show.lv) for (const [p, n, k] of x.lv || []) if (p > lo && p < hi)
    g.push(`<line x1="${L}" x2="${X(0)}" y1="${Y(p)}" y2="${Y(p)}" class="${k === "support" ? "sup" : "res"}"/><text x="${X(0) - 4}" y="${Y(p) - 3}" class="lbl" text-anchor="end">${k === "support" ? "S" : "R"} ${fmtP(p)} ×${n}</text>`);
  // no level on one side: the nearest single swing point there, fainter (a chart reader's fallback; not a level)
  if (C.show.lv) [[x.sup, x.sw?.[0], "sup"], [x.res, x.sw?.[1], "res"]].forEach(([lv, p, cl]) => {
    if (lv == null && p != null && p > lo && p < hi)
      g.push(`<line x1="${L}" x2="${X(0)}" y1="${Y(p)}" y2="${Y(p)}" class="${cl} swing"/><text x="${X(0) - 4}" y="${Y(p) - 3}" class="lbl" text-anchor="end">swing ${cl === "sup" ? "low" : "high"} ${fmtP(p)}</text>`); });
  // volume + candles
  for (const b of bs) {
    const xx = X(b.s) - (wk ? bw / 2 + ((X(b.s) - X(b.s0)) / 2) : bw / 2), up = b.c >= b.o;
    g.push(`<rect x="${xx}" y="${VB - ((VB - VT) * b.v) / vmax}" width="${bw}" height="${((VB - VT) * b.v) / vmax}" class="${up ? "vu" : "vd"}"/>`);
    const cx = xx + bw / 2;
    g.push(`<line x1="${cx}" x2="${cx}" y1="${Y(b.h)}" y2="${Y(b.l)}" class="${up ? "wu" : "wd"}"/>`);
    g.push(`<rect x="${xx}" y="${Y(Math.max(b.o, b.c))}" width="${bw}" height="${Math.max(1, Math.abs(Y(b.o) - Y(b.c)))}" class="${up ? "bu" : "bd"}"/>`);
  }
  // patterns
  const used = [], place = (y) => { while (used.some((u) => Math.abs(u - y) < 11)) y += 11; used.push(y); return y; };   // keep labels apart
  const last = x.cal.length - 1, so = (ci) => ci - last, Yc = (v) => Y(Math.min(hi * 1.5, Math.max(lo / 1.5, v > 0 ? v : lo / 1.5)));
  for (const [k, p] of pats.entries()) {
    const sel = C.sel === k, cl = (p.dir > 0 ? "pu" : "pd") + (sel ? " psel" : "");
    if (p.pts?.length > 1) g.push(`<polyline class="${cl} pshape" points="${p.pts.filter((q) => so(q[0]) >= s0).map((q) => `${X(so(q[0]))},${Yc(q[1])}`).join(" ")}"/>`);
    for (const [[a0, v0], [a1, v1]] of p.ln || []) if (so(a0) >= s0) g.push(`<line class="${cl} pline" x1="${X(so(a0))}" y1="${Yc(v0)}" x2="${X(so(a1))}" y2="${Yc(v1)}"/>`);
    const end = Math.min(tf, Math.max(10, Math.round(tf * 0.25)));
    const lv0 = p.st === "forming" ? p.lvl : p.lvl; const at = (s) => lv0 + (p.sl || 0) * s;
    const from = p.st === "forming" ? Math.max(s0, so(p.f ?? last)) : so(p.e ?? last);
    if (p.st === "forming") g.push(`<line class="${cl} ptrig" x1="${X(from)}" y1="${Yc(at(from))}" x2="${X(end)}" y2="${Yc(at(end))}"/>`);
    else if (p.e != null && so(p.e) >= s0) g.push(`<path class="${cl} pmark" d="M${X(so(p.e))},${Y(p.lvl) + (p.dir > 0 ? 14 : -14)} l-5,${p.dir > 0 ? 8 : -8} l10,0 z"/>`);
    if (sel || pats.length <= 2) {
      for (const [v, nm, c2] of [[p.tgt, "target", "ptgt"], [p.stop, "stop", "pstop"]]) if (v > lo && v < hi)
        g.push(`<line class="${c2}" x1="${X(0)}" x2="${X(end)}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${X(end) + 3}" y="${place(Y(v) + 4)}" class="lbl">${nm} ${fmtP(v)}</text>`);
      if (p.st === "forming") g.push(`<text x="${X(end) + 3}" y="${place(Yc(at(end)) + 4)}" class="lbl">${p.dir > 0 ? "buy >" : "sell <"} ${fmtP(at(0))}</text>`);
    }
  }
  // sim fan (after a simulation run)
  if (C.fan && C.fan.t === x.t) {
    const f = C.fan, line = (arr) => arr.slice(0, tf).map((v, i) => `${X(i + 1)},${Y(Math.max(lo, Math.min(hi, v)))}`).join(" ");
    g.push(`<polyline class="fan" points="${line(f.p10)}"/><polyline class="fan" points="${line(f.p90)}"/><polyline class="fanm" points="${line(f.p50)}"/>`);
  }
  // time axis
  const lab = []; const step = Math.max(1, Math.floor(bs.length / 6));
  for (let i = Math.floor(step / 2); i < bs.length; i += step) if (X(bs[i].s) < X(0) - 40)
    lab.push(`<text x="${X(bs[i].s)}" y="${H - 14}" class="ax" text-anchor="middle">${bs[i].d.slice(0, 7)}</text>`);
  let px = -1e9;   // forecast-window ticks, skipping any that would collide with the previous one
  for (const r of cone(x, tf).slice(1).reverse()) { if (px - X(r.s) < 34 && px > -1e9) continue; px = X(r.s);
    lab.push(`<text x="${X(r.s)}" y="${H - 14}" class="ax fut" text-anchor="middle">+${({ 1: "1D", 5: "1W", 21: "1M", 63: "3M", 126: "6M", 252: "1Y", 504: "2Y" })[r.s]}</text>`); }
  C.geo = { X, Y, s0, s1, L, R, T, B, bs, cn: cone(x, tf), wk, lo, hi };
  return `<svg id="cv" viewBox="0 0 ${W} ${H}" width="100%" class="chart" role="img" aria-label="price chart with forecast">${g.join("")}${lab.join("")}
    <line id="chx" class="ch" y1="${T}" y2="${VB}" x1="-9" x2="-9"/><line id="chy" class="ch" x1="${L}" x2="${R}" y1="-9" y2="-9"/>
    <rect id="cov" x="${L}" y="${T}" width="${R - L}" height="${VB - T}" fill="transparent"/></svg><div id="ctip" class="ctip" hidden></div>`;
}
function niceTicks(lo, hi) { const out = []; const k = Math.pow(10, Math.floor(Math.log10((hi - lo) / 5))); const st = [1, 2, 2.5, 5, 10].map((m) => m * k).find((s) => (hi - lo) / s <= 7);
  for (let v = Math.ceil(lo / st) * st; v <= hi; v += st) out.push(v); return out; }
const fmtP = (v) => v == null ? "–" : v >= 1000 ? Math.round(v).toLocaleString() : v >= 100 ? v.toFixed(1) : v.toFixed(2);

function bindChart(el, x) {
  const sv = $("#cv", el); if (!sv) return; const tip = $("#ctip", el), G = C.geo, chx = $("#chx", el), chy = $("#chy", el);
  $("#cov", el).addEventListener("mousemove", (ev) => {
    const pt = sv.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY; const p = pt.matrixTransform(sv.getScreenCTM().inverse());
    const s = G.s0 + ((p.x - G.L) / (G.R - G.L)) * (G.s1 - G.s0);
    chx.setAttribute("x1", p.x); chx.setAttribute("x2", p.x); chy.setAttribute("y1", p.y); chy.setAttribute("y2", p.y);
    let html;
    if (s <= 0.5) { const b = G.bs.reduce((a, c) => Math.abs(c.s - s) < Math.abs(a.s - s) ? c : a);
      html = `<b>${b.d}</b>${G.wk ? " (week)" : ""}<br>O ${fmtP(b.o)} H ${fmtP(b.h)} L ${fmtP(b.l)} C ${fmtP(b.c)}`; }
    else if (G.cn.length > 1) { const z = coneAt(G.cn, s), d = addSessions(x.cal.at(-1), Math.round(s));
      html = `<b>~${d}</b> (+${Math.round(s)} sessions)<br>median ${fmtP(z.q[3])} · expected ${fmtP(z.exp)}<br>50%: ${fmtP(z.q[2])}–${fmtP(z.q[4])} · 80%: ${fmtP(z.q[1])}–${fmtP(z.q[5])}<br>90%: ${fmtP(z.q[0])}–${fmtP(z.q[6])}`; }
    if (html) { tip.innerHTML = html; tip.hidden = false; const r = sv.getBoundingClientRect();
      tip.style.left = Math.min(ev.clientX - r.left + 14, r.width - 230) + "px"; tip.style.top = ev.clientY - r.top + 14 + "px"; }
  });
  $("#cov", el).addEventListener("mouseleave", () => { tip.hidden = true; });
}

// ── simulation (same algorithm as technical/sim.py) ─────────────────────────
function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function returnsOf(x) { const c = x.c.filter((v) => v != null); const r = []; for (let i = 1; i < c.length; i++) r.push(Math.log(c[i] / c[i - 1])); return r; }
function driftOf(x, mode) { if (mode === "zero") return 0; const r = returnsOf(x);
  if (mode === "historical") return r.reduce((a, b) => a + b, 0) / r.length;
  // the log drift whose paths carry the forecast's 1-month E[r]: log(1 + E)/21 − ½σ² (as technical/sim.py log_drift)
  const f = (x.fc || []).find((q) => q[0] === 21); if (!f || f[1] == null) return 0;
  const mu = r.reduce((a, b) => a + b, 0) / r.length, v = r.reduce((a, b) => a + (b - mu) ** 2, 0) / r.length;
  return Math.log1p(f[1]) / 21 - 0.5 * v; }
function simTrigger(x, o) {   // o: {dir, trig: [level, slope] | null, stop, target, wait, hold, drift, n, seed}
  const r0 = returnsOf(x), mu = r0.reduce((a, b) => a + b, 0) / r0.length, r = r0.map((v) => v - mu + o.drift), T = r.length;
  const U = rng(o.seed || 7), steps = (o.trig ? o.wait : 0) + o.hold, price = x.c.at(-1);
  const res = { n: o.n, trig: 0, target: 0, stop: 0, time: 0, rets: [], waits: [], days: [] };
  const fan = Array.from({ length: steps }, () => []);
  for (let p = 0; p < o.n; p++) {
    let k = Math.floor(U() * T), lp = Math.log(price), entry = o.trig ? null : price, t_in = 0, done = false;
    for (let s = 1; s <= steps; s++) {
      if (done && p >= 600) break;
      k = U() < 0.2 ? Math.floor(U() * T) : (k + 1) % T; lp += r[k]; const P = Math.exp(lp);
      if (p < 600) fan[s - 1].push(P);
      if (done) continue;
      if (entry == null) {
        if (s > o.wait) { done = true; continue; }
        const lvl = o.trig[0] + o.trig[1] * s;
        if (o.dir * (P - lvl) > 0) { entry = P; t_in = s; res.waits.push(s); }
        continue;
      }
      const held = s - t_in;
      if (o.dir * (P - o.target) >= 0) { res.target++; res.rets.push(o.dir * (P / entry - 1)); res.days.push(held); done = true; }
      else if (o.dir * (P - o.stop) <= 0) { res.stop++; res.rets.push(o.dir * (P / entry - 1)); res.days.push(held); done = true; }
      else if (held >= o.hold) { res.time++; res.rets.push(o.dir * (P / entry - 1)); res.days.push(held); done = true; }
    }
    if (entry != null) res.trig++;
  }
  const q = (a, f) => { if (!a.length) return NaN; const s = [...a].sort((u, v) => u - v); return s[Math.min(s.length - 1, Math.floor(f * s.length))]; };
  const k = res.trig || 1, mean = res.rets.reduce((a, b) => a + b, 0) / k;
  const risk = Math.abs((o.trig ? o.trig[0] : price) - o.stop) / (o.trig ? o.trig[0] : price);
  C.fan = { t: x.t, p10: fan.map((a) => q(a, 0.1)), p50: fan.map((a) => q(a, 0.5)), p90: fan.map((a) => q(a, 0.9)) };
  return { paths: o.n, p_trigger: res.trig / o.n, median_wait: q(res.waits, 0.5), p_target: res.target / k, p_stop: res.stop / k, p_time: res.time / k,
    mean_ret: mean, median_ret: q(res.rets, 0.5), p_profit: res.rets.filter((v) => v > 0).length / k, exp_R: risk ? mean / risk : null,
    median_days: q(res.days, 0.5), p05: q(res.rets, 0.05), p95: q(res.rets, 0.95), rets: res.rets };
}
function simTable(s) {
  if (!s) return "";
  return `<div class="kpis sim"><div><small>P(trigger)</small><b>${pct0(s.p_trigger)}</b></div><div><small>target first</small><b class="pos">${pct0(s.p_target)}</b></div>
    <div><small>stop first</small><b class="neg">${pct0(s.p_stop)}</b></div><div><small>time exit</small><b>${pct0(s.p_time)}</b></div>
    <div><small>avg trade</small><b class="${cls(s.mean_ret)}">${pct(s.mean_ret)}</b></div><div><small>expected R</small><b>${s.exp_R != null ? s.exp_R.toFixed(2) : "–"}</b></div>
    <div><small>median days held</small><b>${isNaN(s.median_days) ? "–" : Math.round(s.median_days)}</b></div></div>`;
}

// ── the card ────────────────────────────────────────────────────────────────
function histLine(h) {
  if (!h || !h.verdict) return `<small>not studied</small>`;
  const tag = { "has worked": "pos", mixed: "", "no edge": "neg" }[h.verdict] || "";
  return `<span class="chip ${tag}">${esc(h.verdict)}</span> <small>${h.n?.toLocaleString() || "–"} past breaks · 21-session excess vs market: ${pct(h.x21_dev, 2)} (≤2018, t ${h.t21_dev?.toFixed(1) ?? "–"}) · ${pct(h.x21_test, 2)} (2019–26, t ${h.t21_test?.toFixed(1) ?? "–"}) · target reached ${pct0(h.target_rate)}</small>`;
}
function gauge(sc, ev) {
  if (!sc) return "";
  const rec = sc.record || {}, noEdge = rec.ic == null || rec.ic_t == null || rec.ic_t < 1;
  const mx = Math.max(...sc.comp.map((q) => Math.abs(q[2] || 0)), 1e-6);
  return `<div class="gauge"><div class="gbar"><div class="gb" style="width:${sc.buy}%"></div></div>
      <div class="gl"><b class="pos">Buy ${sc.buy}%</b><b>${esc(sc.label)}</b><b class="neg">Sell ${sc.sell}%</b></div>
      <p class="hint">Percentile of a weighted score across ${S.market === "in" ? "India" : "US"} names. Weights were fitted on ≤ 2018 data only.
      ${noEdge ? `<b class="neg">Out-of-sample (2019–26) this score had no information here (rank IC ${rec.ic != null ? rec.ic.toFixed(3) : "–"}): read it as a description, not a prediction.</b>`
        : `Out of sample (2019–26) it ranked next-month returns with IC ${rec.ic.toFixed(3)} (t ${rec.ic_t.toFixed(1)}); the top fifth beat the bottom fifth by ${pct(rec.q5_q1_21d, 1)} a month (t ${rec.q5_q1_t?.toFixed(1)}).`}</p>
      <div class="bars">${sc.comp.map((q) => `<div class="bar"><div class="lbl">${esc(q[0])} <small>${q[1] == null ? "–" : (+q[1]).toPrecision(3)}</small></div>
        <div><div class="b" style="width:${(100 * Math.abs(q[2] || 0) / mx).toFixed(0)}%;background:${(q[2] || 0) > 0 ? "var(--up)" : "var(--down)"}"></div></div>
        <div class="${cls(q[2])}" style="text-align:right">${(q[2] || 0) > 0 ? "+" : ""}${(q[2] || 0).toFixed(2)}</div></div>`).join("")}</div></div>`;
}
function reasonsHTML(x) {
  const r = x.rs && x.rs.groups ? x.rs : x.tb; if (!r) return "";
  const g = r.groups || {};
  return `<div class="reasons">${[["why it could go up", "Why it could go up", "pos"], ["why it could go down", "Why it could go down", "neg"], ["what to watch", "What to watch", ""]]
    .map(([k, t, c]) => g[k]?.length ? `<h4 class="${c}">${t}</h4><ul>${g[k].map((b) => `<li>${esc(b)}</li>`).join("")}</ul>` : "").join("")}
    <p class="hint">${r.by === "template" ? "Generated from the numbers above." : "Written by " + esc(r.by) + " from the numbers above only (no news or outside facts)."}</p></div>`;
}
function patternsHTML(x) {
  if (!x.pat?.length) return `<p class="hint">No chart-pattern setup forming or triggered in the last ${30} sessions.</p>`;
  return `<table class="pats"><tr><th>pattern</th><th>status</th><th class="n">trigger</th><th class="n">stop</th><th class="n">target</th><th>record in this market</th><th></th></tr>
    ${x.pat.map((p, k) => `<tr class="${C.sel === k ? "on" : ""}"><td><b class="${p.dir > 0 ? "pos" : "neg"}">${p.dir > 0 ? "▲" : "▼"} ${esc(p.name)}</b></td>
      <td>${esc(p.st === "forming" ? "forming" : p.st === "triggered" ? "triggered " + (x.cal[p.e] || "") : p.st === "time" ? "timed out" : "hit " + p.st)}</td>
      <td class="n">${fmtP(p.lvl)}</td><td class="n">${fmtP(p.stop)}</td><td class="n">${fmtP(p.tgt)}</td><td>${histLine(p.hist)}</td>
      <td><button class="ghost psim" data-k="${k}">Simulate</button></td></tr>
      ${p.sim ? `<tr class="${C.sel === k ? "on" : ""}"><td colspan="7">${simTable(p.sim)}</td></tr>` : ""}`).join("")}</table>`;
}
function simForm(x) {
  const p = x.pat?.[C.sel ?? 0];
  const d = p ? p.dir : 1, lvl = p ? (p.st === "forming" ? p.lvl : x.c.at(-1)) : x.c.at(-1), last = x.cal.length - 1;
  const wait = p?.sim?.wait || 20, hold = p?.sim?.hold || (p?.st === "triggered" && p.e != null ? Math.max(5, 63 - (last - p.e)) : 63);   // the precomputed sim's settings
  return `<form id="tsim" class="card form tsim"><h3>Trigger simulator ${p ? "· " + esc(p.name) : ""}</h3>
    <div class="row3"><label>Direction <select id="tsD"><option value="1" ${d > 0 ? "selected" : ""}>long (buy the break up)</option><option value="-1" ${d < 0 ? "selected" : ""}>short (sell the break down)</option></select></label>
      <label>Entry <select id="tsE"><option value="trig" ${p?.st === "forming" ? "selected" : ""}>on a close beyond the trigger</option><option value="now" ${p?.st !== "forming" ? "selected" : ""}>now, at the last close</option></select></label>
      <label>Trigger <input id="tsT" type="number" step="any" value="${(+lvl).toPrecision(5)}"></label></div>
    <div class="row3"><label>Stop <input id="tsS" type="number" step="any" value="${p ? (+p.stop).toPrecision(5) : (x.c.at(-1) * (1 - 0.08 * d)).toPrecision(5)}"></label>
      <label>Target <input id="tsG" type="number" step="any" value="${p ? (+p.tgt).toPrecision(5) : (x.c.at(-1) * (1 + 0.15 * d)).toPrecision(5)}"></label>
      <label>Drift <select id="tsM"><option value="model">model forecast</option><option value="zero">zero</option><option value="historical">own 2-year mean (overstates)</option></select></label></div>
    <div class="row3"><label>Wait for trigger (sessions) <input id="tsW" type="number" value="${wait}" min="1" max="120"></label>
      <label>Hold at most (sessions) <input id="tsH" type="number" value="${hold}" min="5" max="252"></label>
      <label>Paths <input id="tsN" type="number" value="5000" min="500" max="50000" step="500"></label></div>
    <button type="submit">Run simulation</button>
    <p class="hint">Block bootstrap of this stock's own last two years of daily returns, re-centred on the chosen drift; trigger, stop and target are judged on closes. The fan on the chart shows the 10/50/90th percentile paths.
      Tested on 204,000 past setups (US 1997–2026, India 2010–2026): with zero drift the predicted target-first odds matched what happened to within a point (India 29% vs 29%, US 32% vs 32%); the own 2-year mean overstated bullish targets by 5–9 points. No pattern beat the odds its volatility and drift alone implied.</p>
    <div id="tsOut"></div></form>`;
}
function chartCard(x) {
  const chg = x.c.length > 1 ? x.c.at(-1) / x.c.at(-2) - 1 : null;
  return `<div class="card chartcard"><div class="chd"><span class="tk">${esc(x.t.replace(".NS", ""))}</span>
      <b>${cur()}${fmtP(x.c.at(-1))}</b> <span class="${cls(chg)}">${pct(chg, 2)}</span> <small>close ${esc(x.cal.at(-1))}</small>
      ${x.sc ? `<span class="chip ${x.sc.buy >= 60 ? "up" : x.sc.buy <= 40 ? "dn" : ""}">${esc(x.sc.label)} · buy ${x.sc.buy}%</span>` : ""}</div>
    <div class="row ctool">${Object.entries(TF).map(([k, v]) => `<button class="ghost tf ${C.tf === v ? "on" : ""}" data-tf="${v}">${k}</button>`).join("")}
      <span class="sp"></span>${[["cone", "forecast"], ["pat", "patterns"], ["lv", "levels"]].map(([k, t]) => `<label class="tg"><input type="checkbox" data-sh="${k}" ${C.show[k] ? "checked" : ""}> ${t}</label>`).join("")}</div>
    <div class="cwrap">${drawChart(x)}</div>
    <p class="hint">Daily candles (weekly at 1Y/2Y), log scale. Shaded: the forecast's 50/80/90% ranges for the next ${Object.keys(TF).find((k) => TF[k] === C.tf)}; dashed: median, dotted: expected. ${(x.fc || []).some((q) => q[0] <= C.tf && q[0] >= 21 && !q[9]) ? "At these windows the forecast has no stock-specific view (market drift)." : ""}
      ${!(x.fc || []).length ? `<b>No forecast cone:</b> the ${S.market === "in" ? "India forecaster was tested on the 250 most liquid names and this one is outside them" : "forecaster has no row for this name today"}; the simulator's "model forecast" drift is zero here.` : ""}</p>
    <div class="two"><div><h3>Buy / sell weighting</h3>${gauge(x.sc)}</div><div><h3>Reasons</h3>${reasonsHTML(x)}
      ${S.mode === "live" && !(x.rs && x.rs.groups) ? `<button id="btnRs" class="ghost">Write detailed reasons (language model)</button>` : ""}</div></div>
    <h3>Chart patterns <small>(support ${x.sup != null ? fmtP(x.sup) : x.sw?.[0] != null ? "none · swing low " + fmtP(x.sw[0]) : "none"} · resistance ${x.res != null ? fmtP(x.res) : x.sw?.[1] != null ? "none · swing high " + fmtP(x.sw[1]) : "none"} · ATR ${fmtP(x.atr)})</small></h3>${patternsHTML(x)}
    ${simForm(x)}</div>`;
}
function mountChart(el, x) {
  C.x = x; el.innerHTML = chartCard(x); bindChart(el, x);
  $$(".tf", el).forEach((b) => b.addEventListener("click", () => { C.tf = +b.dataset.tf; mountChart(el, x); }));
  $$("[data-sh]", el).forEach((b) => b.addEventListener("change", () => { C.show[b.dataset.sh] = b.checked; mountChart(el, x); }));
  $$(".psim", el).forEach((b) => b.addEventListener("click", () => { C.sel = +b.dataset.k; mountChart(el, x); $("#tsim", el).scrollIntoView({ behavior: "smooth", block: "center" }); }));
  $("#btnRs", el)?.addEventListener("click", async (e) => { e.target.disabled = true; e.target.textContent = "Writing…";
    try { const y = await getChart(x.t, { model: true }); mountChart(el, { ...x, rs: y.rs }); } catch (err) { e.target.textContent = err.message; } });
  $("#tsim", el).addEventListener("submit", (ev) => {
    ev.preventDefault();
    const v = (id) => $("#" + id, el).value, dir = +v("tsD"), now = v("tsE") === "now", p = x.pat?.[C.sel ?? 0];
    const o = { dir, trig: now ? null : [+v("tsT"), p && p.st === "forming" ? (p.sl || 0) : 0], stop: +v("tsS"), target: +v("tsG"),
      wait: +v("tsW"), hold: +v("tsH"), drift: driftOf(x, v("tsM")), n: Math.min(50000, +v("tsN")), seed: 11 };
    if (dir * (o.target - (now ? x.c.at(-1) : o.trig[0])) <= 0 || dir * ((now ? x.c.at(-1) : o.trig[0]) - o.stop) <= 0) {
      $("#tsOut", el).innerHTML = `<p class="msg">For a ${dir > 0 ? "long" : "short"}, the target must be ${dir > 0 ? "above" : "below"} the entry and the stop ${dir > 0 ? "below" : "above"} it.</p>`; return; }
    const s = simTrigger(x, o);
    $(".cwrap", el).innerHTML = drawChart(x); bindChart(el, x);
    $("#tsOut", el).innerHTML = simTable(s) + histogram(s.rets) +
      `<p class="hint">${s.paths.toLocaleString()} paths · drift ${(o.drift * 252 * 100).toFixed(1)}%/yr · 5–95% of trade outcomes: ${pct(s.p05)} … ${pct(s.p95)}</p>`;
  });
}
function histogram(rets) {
  if (!rets.length) return "";
  const lo = Math.min(...rets), hi = Math.max(...rets), nb = 40, w = (hi - lo) / nb || 1, h = new Array(nb).fill(0);
  for (const r of rets) h[Math.min(nb - 1, Math.floor((r - lo) / w))]++;
  const mx = Math.max(...h), X = (i) => 30 + i * (700 / nb);
  return `<svg viewBox="0 0 760 110" width="100%" class="hist">${h.map((c, i) => `<rect x="${X(i)}" y="${90 - (80 * c) / mx}" width="${700 / nb - 1}" height="${(80 * c) / mx}" class="${lo + (i + 0.5) * w >= 0 ? "bu" : "bd"}"/>`).join("")}
    <text x="30" y="105" class="ax">${pct(lo)}</text><text x="730" y="105" class="ax" text-anchor="end">${pct(hi)}</text>
    <line x1="${X((0 - lo) / w)}" x2="${X((0 - lo) / w)}" y1="5" y2="92" class="now"/></svg>`;
}

// ── portfolio Monte Carlo from the snapshot (joint block bootstrap of the holdings' aligned daily returns) ──
async function simPortfolioLocal(holdings, horizon, n, driftMode) {
  const xs = {}; for (const t of Object.keys(holdings)) xs[t] = await getChart(t);
  const tks = Object.keys(xs), cal = Object.values(xs)[0].cal, last = cal.length - 1;
  const R = tks.map((t) => { const x = xs[t], r = new Array(last).fill(0);
    for (let k = 1; k < x.c.length; k++) { const i = x.i0 + k; if (x.c[k] && x.c[k - 1]) r[i - 1] = Math.log(x.c[k] / x.c[k - 1]); } return r; });
  const mus = R.map((r, j) => { const m = r.reduce((a, b) => a + b, 0) / r.length; return { m, d: driftOf(xs[tks[j]], driftMode) }; });
  const w = tks.map((t) => holdings[t]), cash = 1 - w.reduce((a, b) => a + b, 0), U = rng(5), T = last, out = [], dds = [];
  for (let p = 0; p < n; p++) {
    let k = Math.floor(U() * T), v = tks.map(() => 1), peak = 1, dd = 0;
    for (let s = 0; s < horizon; s++) { k = U() < 0.1 ? Math.floor(U() * T) : (k + 1) % T;
      for (let j = 0; j < tks.length; j++) v[j] *= Math.exp(R[j][k] - mus[j].m + mus[j].d);
      const val = cash + v.reduce((a, b, j) => a + w[j] * b, 0); peak = Math.max(peak, val); dd = Math.min(dd, val / peak - 1); }
    out.push(cash + v.reduce((a, b, j) => a + w[j] * b, 0) - 1); dds.push(dd);
  }
  out.sort((a, b) => a - b); const q = (f) => out[Math.min(n - 1, Math.floor(f * n))];
  const tail = out.slice(0, Math.max(1, Math.floor(0.05 * n)));
  return { horizon_days: horizon, paths: n, drift: driftMode, quantiles: { p05: q(0.05), p10: q(0.1), p25: q(0.25), p50: q(0.5), p75: q(0.75), p90: q(0.9), p95: q(0.95) },
    mean: out.reduce((a, b) => a + b, 0) / n, p_loss: out.filter((v) => v < 0).length / n, var95: -q(0.05), cvar95: -tail.reduce((a, b) => a + b, 0) / tail.length,
    max_drawdown_median: dds.sort((a, b) => a - b)[Math.floor(n / 2)], history_days_used: T,
    note: "computed in your browser from the snapshot: block bootstrap (mean block 10) of the holdings' last two years of joint daily returns" };
}
