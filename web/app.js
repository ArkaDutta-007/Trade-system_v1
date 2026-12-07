// Trade Research — static front end for the RIT research API (api.duttaarka.com via a Cloudflare tunnel).
// Live mode calls the API with the user's token. If the backend is unreachable, the app decrypts the daily
// snapshot published with the site (AES-256-GCM, key derived from the same token) and works read-only from it.
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const S = { token: null, api: null, mode: null, market: "us", track: "", seg: "", term: "long", snap: null, cache: {} };
const pct = (x, d = 1) => x == null || isNaN(x) ? "–" : (x >= 0 ? "+" : "") + (100 * x).toFixed(d) + "%";
const pct0 = (x) => x == null || isNaN(x) ? "–" : (100 * x).toFixed(0) + "%";
const cls = (x) => x == null ? "" : x >= 0 ? "pos" : "neg";
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const cur = () => (S.market === "in" ? "₹" : "$");
const ord = (n) => { n = Math.round(n); const s = n % 100 >= 10 && n % 100 <= 20 ? "th" : ({ 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th"); return n + s; };
const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
                set: (k, v) => { try { localStorage.setItem(k, v); } catch {} }, del: (k) => { try { localStorage.removeItem(k); } catch {} } };

// ── API / snapshot ──────────────────────────────────────────────────────────
async function api(path, body) {
  const ctl = new AbortController(); const t = setTimeout(() => ctl.abort(), body ? 300000 : 60000);
  try {
    const r = await fetch(S.api.replace(/\/$/, "") + path, { method: body ? "POST" : "GET", signal: ctl.signal,
      headers: { Authorization: "Bearer " + S.token, ...(body ? { "Content-Type": "application/json" } : {}) }, body: body ? JSON.stringify(body) : undefined });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || j.error || "HTTP " + r.status);
    return j;
  } finally { clearTimeout(t); }
}

async function decryptSnapshot(token) {
  if (!window.isSecureContext || !window.crypto?.subtle)
    throw new Error("This page must be opened over HTTPS to unlock: use https://" + location.host + "/ (padlock in the address bar).");
  let r;
  try { r = await fetch("data/snapshot.json.enc", { cache: "no-store" }); }
  catch (e) { throw new Error("Couldn't download the snapshot (" + e.message + "). Check the connection and that the address starts with https://, then reload."); }
  if (!r.ok) throw new Error("no snapshot published yet");
  const b = await r.json();
  const d = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(token), "PBKDF2", false, ["deriveKey"]);
  const key = await crypto.subtle.deriveKey({ name: "PBKDF2", hash: "SHA-256", salt: d(b.salt), iterations: b.iter }, base,
    { name: "AES-GCM", length: 256 }, false, ["decrypt"]);
  let plain;
  try { plain = await crypto.subtle.decrypt({ name: "AES-GCM", iv: d(b.iv) }, key, d(b.ct)); }
  catch { throw new Error("wrong token"); }
  const ds = new Blob([plain]).stream().pipeThrough(new DecompressionStream("gzip"));
  return JSON.parse(await new Response(ds).text());
}

async function unlock(token, apiBase) {
  S.token = token; S.api = apiBase;
  let why = "";
  try { const m = await api("/v1/markets"); S.mode = "live"; S.cache.markets = m; return; }
  catch (e) { if (String(e.message).includes("token")) throw new Error("The backend rejected this token."); why = e.message; }
  try { S.snap = await decryptSnapshot(token); S.mode = "snapshot"; }
  catch (e) { throw new Error(e.message === "wrong token" ? "Wrong token." : `Live backend unreachable (${why}); snapshot: ${e.message}`); }
}

// ── data accessors (live or snapshot) ───────────────────────────────────────
async function getPicks() {
  const tr = S.track;
  if (S.mode === "live") return S.cache["p" + S.market + tr] ||= await api(`/v1/picks/${S.market}?top=${tr ? 30 : 20}&k=6${tr ? "&track=" + tr : ""}`);
  const m = S.snap.markets[S.market];
  if (tr) { const t = (m.tracks || {})[tr]; if (!t) throw new Error("this snapshot has no track books yet");
    return { ...m, model: t.track.label ? `${t.track.label} track: ${t.track.code}` : `${tr}-term track: ${t.track.code} ${t.track.strategy}`.replace("mixed-term", "mixed"), track: t.track,
             evidence: { text: (t.track.evidence || {}).text || "" }, picks: t.picks }; }
  return { ...m, picks: m.picks };
}
async function getHorizon(h) {
  if (S.mode === "live") return S.cache["h" + S.market + h] ||= await api(`/v1/horizon/${S.market}?h=${h}&top=20&k=4`);
  const z = ((S.snap.markets[S.market].horizons) || {})[h];
  if (!z) throw new Error("this snapshot has no forecast windows yet");
  return { as_of: S.snap.markets[S.market].as_of, stock_specific_view: z.view, evidence: z.evidence, note: z.note,
    picks: z.picks.map((p) => ({ ticker: p.t, name: p.n, horizon_pick: { rank: p.rank, relative_to_market: p.rel, expected: p.exp, range80: [p.q10, p.q90] } })) };
}
const HZL = { 1: "1 day", 5: "1 week", 21: "1 month", 63: "3 months", 126: "6 months", 252: "1 year", 504: "2 years" };
async function renderHorizon(el) {
  const h = S.hz; const r = await getHorizon(h); const ev = r.evidence || {};
  $("#statusLine").textContent = `Best names for the next ${HZL[h]} · data through ${r.as_of}`;
  $("#trackInfo").innerHTML = `<div class="card trackcard"><b>${HZL[h]} window</b>
    ${r.stock_specific_view ? `<p>Ranked by expected return relative to the market ÷ forecast volatility. On 2014–2024 this window's forecasts explained
    ${pct(ev.dev_r2_xs, 2)} of the cross-sectional variance of returns (rank correlation ${ev.dev_rank_ic != null ? ev.dev_rank_ic.toFixed(3) : "–"});
    their 80% ranges held the outcome ${pct0(ev.dev_cov80)} of the time.</p>` : `<p>${esc(r.note || "No stock-specific view at this window.")}</p>`}</div>`;
  el.innerHTML = r.picks.map((p) => { const z = p.horizon_pick;
    return `<article class="card pick" data-t="${esc(p.ticker)}">
      <div class="hd"><span class="tk">${esc(p.ticker.replace(".NS", ""))}</span><span class="nm">${esc(p.name || "")}</span></div>
      <div class="kpis"><div><small>rank</small><b>#${z.rank}</b></div>
        <div><small>vs market</small><b class="${cls(z.relative_to_market)}">${pct(z.relative_to_market)}</b></div>
        <div><small>expected</small><b class="${cls(z.expected)}">${pct(z.expected)}</b></div>
        <div><small>80% range</small><b>${pct(z.range80[0], 0)} … ${pct(z.range80[1], 0)}</b></div></div></article>`; }).join("");
  $$(".pick", el).forEach((c) => c.addEventListener("click", () => { show("forecast"); openTicker(c.dataset.t); }));
}
function termTable(ts) {
  if (!ts || !ts.horizons?.length) return "";
  return `<h3>Forecast by window <small>(total return incl. risk-free · as of ${esc(ts.as_of || "")})</small></h3>
    <table><tr><th>window</th><th class="n">expected</th><th class="n">median</th><th class="n">50% range</th><th class="n">80% range</th><th class="n">90% range</th><th class="n">view</th></tr>
    ${ts.horizons.map((x) => `<tr><td>${esc(x.horizon)}</td><td class="n ${cls(x.expected)}">${pct(x.expected)}</td><td class="n">${pct(x.median)}</td>
      <td class="n">${pct(x.range50[0], 0)} … ${pct(x.range50[1], 0)}</td><td class="n">${pct(x.range80[0], 0)} … ${pct(x.range80[1], 0)}</td>
      <td class="n">${pct(x.range90[0], 0)} … ${pct(x.range90[1], 0)}</td>
      <td class="n">${x.stock_specific_view ? `#${x.rank} of ${x.of} · ${pct(x.relative_to_market)} vs mkt` : "<small>market drift</small>"}</td></tr>`).join("")}</table>
    <p class="hint">${esc(ts.note || "")}</p>`;
}
async function getForecast(t, opts = {}) {
  if (S.mode === "live") {
    const q = new URLSearchParams({ k: "8", ...(opts.narrative ? { narrative: "true" } : {}), ...(opts.live ? { live: "true" } : {}) });
    return api(`/v1/forecast/${S.market}/${encodeURIComponent(t)}?${q}`);
  }
  const m = S.snap.markets[S.market];
  const p = m.picks.find((x) => x.ticker === t); if (p) return p;
  const c = m.universe.find((x) => x.t === t); if (!c) throw new Error("not in the snapshot");
  return fromCompact(c, m);
}
function fromCompact(c, m) {
  const d = (a) => ({ label: a[0], value_text: a[1], percentile: a[2], effect: a[3] });
  return { ticker: c.t, name: c.n, sector: c.s, segment: c.g, price: c.p, market: S.market, as_of: m.as_of, model: m.model,
    forecast: { rank: c.rank, percentile: c.pct, universe_size: m.universe.length,
      horizons: Object.fromEntries(Object.entries(c.er).map(([h, v]) => [h, { exp_ret: v[0], q10: v[1], q90: v[2] }])) },
    drivers: { pushing_up: c.up.map(d), pushing_down: c.dn.map(d) }, risk: c.risk, book: { in_book: c.w > 0, weight: c.w },
    summary: c.sum, evidence: m.evidence, compact: true,
    term_structure: c.ts ? { as_of: m.term_as_of, note: m.term_note, horizons: c.ts.map((a) => ({ horizon: a[0], expected: a[1], median: a[2],
      range50: [a[3], a[4]], range80: [a[5], a[6]], range90: [a[7], a[8]], stock_specific_view: a[9], rank: a[10], of: a[11], relative_to_market: a[12] })) } : null };
}
async function search(q) {
  if (S.mode === "live") return api(`/v1/search/${S.market}?q=${encodeURIComponent(q)}`);
  const Q = q.toUpperCase();
  return S.snap.markets[S.market].universe.filter((x) => x.t.includes(Q) || (x.n || "").toUpperCase().includes(Q)).slice(0, 20)
    .map((x) => ({ ticker: x.t, name: x.n, percentile: x.pct }));
}

// ── rendering ───────────────────────────────────────────────────────────────
function setMode() {
  const b = $("#mode");
  if (S.mode === "live") { b.textContent = "Live · RIT backend"; b.className = "badge live"; }
  else if (S.mode === "snapshot") { b.textContent = "Snapshot · " + (S.snap.created || "").slice(0, 16).replace("T", " "); b.className = "badge snap"; }
  $$('[data-p="backtest"] button').forEach((x) => (x.disabled = S.mode !== "live"));
  $("#btNote").hidden = S.mode === "live";
}

async function renderPicks() {
  const el = $("#picks"); el.innerHTML = `<div class="spin">Loading ${S.market === "in" ? "India" : "US"} picks…</div>`;
  try {
    if (S.hz) { $("#trackBar").hidden = true; return await renderHorizon(el); }
    const r = await getPicks();
    const reg = r.regime || {};
    $("#statusLine").textContent = `${r.model} · data through ${r.as_of} · ${reg.regime_on === false ? "risk-OFF: market below its 200-day trend, half gross" : "risk-on"}`;
    $("#trackBar").hidden = false;
    const t = r.track; const hz = t ? t.hz || { S: "5", L: "63", M: "21" }[(t.code || "M")[0]] || "21" : "21";
    $("#trackInfo").innerHTML = t ? `<div class="card trackcard"><b>${esc(t.code || "cash")} · ${esc(t.strategy)}</b> <small>· holding ${esc(t.holding_period)} · ${esc(t.chosen_by)}</small>
      <p>${esc(t.rule)}.</p>${t.n_names != null ? `<p class="hint">${t.n_names} names in the sleeve, value-weighted as in the research; the cards show the
      30 largest weights (weights are shares of the sleeve; exposure today ${pct0(t.exposure)} of capital, the rest in cash${t.exposure > 1 ? " — above 100% means borrowing" : ""}).
      ${t.momentum_to_market ? "<b>Crash rule active: the momentum part is held in the market instead.</b>" : ""}</p>` : ""}
      ${t.evidence?.text ? `<p class="caveat">${esc(t.evidence.text)}</p>` : ""}${t.combined ? `<p class="hint">Run together (equal thirds of ${esc(t.combined.sleeves.join(", "))}, reset monthly): ${pct(t.combined.cagr)}/yr since 2011,
      Sharpe ${t.combined.sharpe.toFixed(2)}, worst drawdown ${pct(t.combined.maxdd, 0)}. The three sleeves' daily returns are ${Object.values(t.combined.correlation).map((c) => c.toFixed(2)).join(" / ")} correlated, so running them together diversifies little.</p>` : ""}</div>` : "";
    el.innerHTML = r.picks.map((p) => {
      const ts = (p.term_structure?.horizons || []).find((x) => x.sessions === +hz);   // the 1D–2Y forecast, if this window is there
      const e = ts ? { exp_ret: ts.expected, q10: ts.range80[0], q90: ts.range80[1] } : p.forecast.horizons[hz] || {};
      const w = p.track ? p.track.weight : p.book.weight;
      return `<article class="card pick" data-t="${esc(p.ticker)}">
        <div class="hd"><span class="tk">${esc(p.ticker.replace(".NS", ""))}</span><span class="nm">${esc(p.name || p.sector || "")}</span></div>
        <div class="kpis"><div><small>weight</small><b>${(100 * w).toFixed(1)}%</b></div>
          <div><small>${hz}-day E[r]</small><b class="${cls(e.exp_ret)}">${pct(e.exp_ret)}</b></div>
          <div><small>80% band</small><b>${pct(e.q10, 0)} … ${pct(e.q90, 0)}</b></div>
          <div><small>rank</small><b>${ord(p.forecast.percentile)} pct</b></div></div>
        <div class="chips">${p.drivers.pushing_up.slice(0, 3).map((d) => `<span class="chip up">${esc(d.label)}: ${esc(d.value_text)}</span>`).join("")}
          ${p.drivers.pushing_down.slice(0, 1).map((d) => `<span class="chip dn">${esc(d.label)}: ${esc(d.value_text)}</span>`).join("")}</div>
      </article>`; }).join("") + (r.evidence?.text && !t?.evidence?.text ? `<p class="caveat" style="grid-column:1/-1">${esc(r.evidence.text)}</p>` : "");
    $$(".pick", el).forEach((c) => c.addEventListener("click", () => { show("forecast"); openTicker(c.dataset.t); }));
  } catch (e) { el.innerHTML = `<p class="msg">${esc(e.message)}</p>`; }
}

function driverBars(dr) {
  const all = [...dr.pushing_up, ...dr.pushing_down]; const mx = Math.max(...all.map((d) => Math.abs(d.effect)), 1e-6);
  const row = (d) => `<div class="bar"><div class="lbl">${esc(d.label)} <small>${esc(d.value_text)}${d.percentile != null ? " · " + ord(d.percentile) + " pct" : ""}</small></div>
    <div><div class="b" style="width:${(100 * Math.abs(d.effect) / mx).toFixed(0)}%;background:${d.effect > 0 ? "var(--up)" : "var(--down)"}"></div></div>
    <div class="${cls(d.effect)}" style="text-align:right">${d.effect > 0 ? "+" : ""}${d.effect.toFixed(2)}σ</div></div>`;
  return `<div class="bars"><h3>Pushing the score up</h3>${dr.pushing_up.map(row).join("") || "<small>none</small>"}
    <h3>Holding it back</h3>${dr.pushing_down.map(row).join("") || "<small>none</small>"}</div>`;
}

async function openTicker(t, opts = {}) {
  const box = $("#detail");
  if (!opts.narrative && !opts.live) {
    box.innerHTML = `<div id="chartBox"><div class="spin">Loading the ${esc(t)} chart…</div></div><div id="fcBox"></div>`;
    const cb = $("#chartBox");
    getChart(t).then((x) => mountChart(cb, x)).catch((e) => { cb.innerHTML = `<p class="msg">Chart: ${esc(e.message)}</p>`; });
  }
  const el = $("#fcBox"); el.innerHTML = `<div class="spin">Loading ${esc(t)}…</div>`;
  try {
    const r = await getForecast(t, opts);
    const hz = Object.entries(r.forecast.horizons).sort((a, b) => +a[0] - +b[0]);
    const rk = r.risk || {}; const so = r.second_opinions || {}; const cx = r.context || {};
    el.innerHTML = `<div class="card detail">
      <div class="hd" style="display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap">
        <div><span class="tk">${esc(r.ticker)}</span> <span class="nm">${esc(r.name || "")} ${r.sector ? "· " + esc(r.sector) : ""} ${r.segment ? "· " + esc(r.segment) : ""}</span></div>
        <div>${cur()}${r.price != null ? Number(r.price).toLocaleString(undefined, { maximumFractionDigits: 2 }) : "–"} · as of ${esc(r.as_of)}</div></div>
      <p class="summary">${esc(r.summary)}</p>
      ${S.mode === "live" && !r.compact ? `<div class="row" style="margin-bottom:.6rem"><button id="btnNarr" class="ghost">Explain in words</button><button id="btnLive" class="ghost">Live quote</button></div>` : ""}
      ${r.narrative?.text ? `<div class="narr">${esc(r.narrative.text)}</div>` : r.narrative?.error ? `<p class="msg">${esc(r.narrative.error)}</p>` : ""}
      ${r.live ? `<p>Live (delayed): ${r.live.last != null ? cur() + r.live.last.toFixed(2) + " · " + pct(r.live.move_since_forecast_close) + " since the close the forecast used" : esc(r.live.error || "")}</p>` : ""}
      ${termTable(r.term_structure)}
      <div class="two">
        <div><h3>Model score by horizon</h3><table><tr><th>horizon</th><th class="n">expected</th><th class="n">80% band</th><th class="n">weight</th></tr>
          ${hz.map(([h, v]) => `<tr><td>${h} sessions</td><td class="n ${cls(v.exp_ret)}">${pct(v.exp_ret)}</td><td class="n">${pct(v.q10)} … ${pct(v.q90)}</td><td class="n">${v.weight != null ? (100 * v.weight).toFixed(0) + "%" : "–"}</td></tr>`).join("")}
          </table>
          <p>Rank ${r.forecast.rank} of ${r.forecast.universe_size} (${ord(r.forecast.percentile)} percentile).
          ${r.book?.in_book ? `<b>In today's book at ${(100 * r.book.weight).toFixed(1)}%.</b>` : `Not in today's book${r.book?.why_not ? ": " + esc(r.book.why_not) : ""}.`}</p>
          <h3>Risk</h3><table>
            <tr><td>Volatility (annual)</td><td class="n">${pct0(rk.vol_annual)}</td></tr><tr><td>Beta</td><td class="n">${rk.beta != null ? rk.beta.toFixed(2) : "–"}</td></tr>
            <tr><td>From 52-week high</td><td class="n">${pct(rk.from_52w_high, 0)}</td></tr>${rk.liquidity ? `<tr><td>Traded per day</td><td class="n">${esc(rk.liquidity)}</td></tr>` : ""}</table>
        </div>
        <div><h3>Why: per-input effects (exact attributions)</h3>${driverBars(r.drivers)}</div>
      </div>
      ${Object.keys(so).length ? `<h3>Second opinions</h3><table>${Object.entries(so).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="n">${esc(typeof v === "object" && v ? Object.values(v).join(" · ") : v != null ? (typeof v === "number" ? ord(v) + " pct" : v) : "–")}</td></tr>`).join("")}</table>` : ""}
      ${cx.headlines_7d?.length ? `<h3>Headlines, last 7 days</h3><ul>${cx.headlines_7d.map((h) => `<li><small>${esc(h.time)}</small> ${esc(h.title)}</li>`).join("")}</ul>` : ""}
      ${cx.delivery_share_5d != null ? `<h3>India context</h3><p>Delivery share ${cx.delivery_share_5d.toFixed(1)}% (vs its norm ${cx.delivery_vs_norm >= 0 ? "+" : ""}${(cx.delivery_vs_norm || 0).toFixed(1)} pts) · upper-band locks last month: ${cx.upper_band_locks_1m ?? 0} · ${esc(cx.nifty_index_today || "")} ${cx.industry ? "· " + esc(cx.industry) : ""}</p>` : ""}
      ${r.evidence?.text ? `<p class="caveat">${esc(r.evidence.text)}</p>` : ""}
      ${(r.caveats || []).map((c) => `<p class="caveat">${esc(c)}</p>`).join("")}
    </div>`;
    $("#btnNarr")?.addEventListener("click", () => openTicker(t, { ...opts, narrative: true }));
    $("#btnLive")?.addEventListener("click", () => openTicker(t, { ...opts, live: true }));
  } catch (e) { el.innerHTML = `<p class="msg">${esc(e.message)}</p>`; }
}

function curveSVG(series, w = 760, h = 240) {
  const all = series.flatMap((s) => s.pts.map((p) => p[1])); const lo = Math.min(...all), hi = Math.max(...all);
  const n = Math.max(...series.map((s) => s.pts.length)); const x = (i) => 40 + (i / (n - 1)) * (w - 50); const y = (v) => h - 25 - ((v - lo) / (hi - lo || 1)) * (h - 40);
  const lines = series.map((s) => `<polyline fill="none" stroke="${s.color}" stroke-width="2" points="${s.pts.map((p, i) => x(i).toFixed(1) + "," + y(p[1]).toFixed(1)).join(" ")}"/>`).join("");
  const first = series[0].pts[0][0], last = series[0].pts.at(-1)[0];
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="equity curves">${lines}
    <text x="40" y="${h - 6}">${first}</text><text x="${w - 10}" y="${h - 6}" text-anchor="end">${last}</text>
    <text x="4" y="${y(hi) + 4}">${hi.toFixed(2)}×</text><text x="4" y="${y(lo)}">${lo.toFixed(2)}×</text>
    ${series.map((s, i) => `<text x="${50 + i * 160}" y="14" style="fill:${s.color}">■ ${esc(s.name)}</text>`).join("")}</svg>`;
}

async function runSim(ev) {
  ev.preventDefault();
  const el = $("#simOut"); el.innerHTML = `<div class="spin">Simulating…</div>`;
  const raw = $("#hold").value.trim(); let holdings = "picks";
  if (raw && raw.toLowerCase() !== "picks") holdings = Object.fromEntries(raw.split(/[,\n]/).map((x) => x.trim()).filter(Boolean).map((x) => { const [t, w] = x.split(/[=: ]+/); return [t.toUpperCase(), parseFloat(w)]; }));
  try {
    let r;
    if (S.mode === "live") r = await api("/v1/simulate/portfolio", { market: S.market, holdings, horizon_days: +$("#hz").value, paths: +$("#paths").value, drift: $("#drift").value });
    else {   // snapshot: simulate in the browser from the encrypted chart data
      if (holdings === "picks") { const p = (await getPicks()).picks; holdings = Object.fromEntries(p.map((x) => [x.ticker, x.track ? x.track.weight : x.book.weight])); }
      const sh = S.snap.markets[S.market].chart?.shards || {};
      const fix = (t) => sh[t] ? t : sh[t + ".NS"] ? t + ".NS" : null;
      const bad = Object.keys(holdings).filter((t) => !fix(t));
      if (bad.length === Object.keys(holdings).length) throw new Error(`no price history in this snapshot for ${bad.join(", ")}`);
      holdings = Object.fromEntries(Object.entries(holdings).filter(([t]) => fix(t)).map(([t, w]) => [fix(t), w]));
      const tot = Object.values(holdings).reduce((a, b) => a + b, 0); if (!(tot > 0)) throw new Error("weights must be positive");
      if (tot > 1.0001) holdings = Object.fromEntries(Object.entries(holdings).map(([t, w]) => [t, w / tot]));
      r = await simPortfolioLocal(holdings, Math.min(252, +$("#hz").value), Math.min(20000, +$("#paths").value), $("#drift").value);
      if (bad.length) r.note += ` · left out (no price history in the snapshot): ${bad.join(", ")}; their weight is held as cash`;
    }
    const q = r.quantiles; const keys = ["p05", "p10", "p25", "p50", "p75", "p90", "p95"];
    const mn = Math.min(q.p05, 0), mx = Math.max(q.p95, 0); const X = (v) => 30 + ((v - mn) / (mx - mn || 1)) * 700;
    el.innerHTML = `<div class="card"><h2>${r.horizon_days}-session outlook · ${r.paths.toLocaleString()} paths · ${esc(r.drift)} drift</h2>
      <svg viewBox="0 0 760 90" width="100%"><line x1="${X(0)}" x2="${X(0)}" y1="10" y2="70" stroke="var(--muted)" stroke-dasharray="3 3"/>
        <rect x="${X(q.p05)}" y="30" width="${X(q.p95) - X(q.p05)}" height="20" fill="var(--chip)"/><rect x="${X(q.p25)}" y="30" width="${X(q.p75) - X(q.p25)}" height="20" fill="var(--accent)" opacity=".5"/>
        <line x1="${X(q.p50)}" x2="${X(q.p50)}" y1="26" y2="54" stroke="var(--ink)" stroke-width="2"/>
        ${keys.map((k) => `<text x="${X(q[k])}" y="${k === "p50" ? 20 : 68}" text-anchor="middle">${k.replace("p", "")}%: ${pct(q[k])}</text>`).join("")}</svg>
      <div class="kpis"><div><small>mean</small><b class="${cls(r.mean)}">${pct(r.mean)}</b></div><div><small>P(loss)</small><b>${pct0(r.p_loss)}</b></div>
        <div><small>95% VaR</small><b>${pct0(r.var95)}</b></div><div><small>CVaR</small><b>${pct0(r.cvar95)}</b></div><div><small>median worst drawdown</small><b>${pct(r.max_drawdown_median)}</b></div></div>
      <p class="hint">${esc(r.note)} · ${r.history_days_used} days of history</p></div>`;
  } catch (e) { el.innerHTML = `<p class="msg">${esc(e.message)}</p>`; }
}

function btOptions() {
  const m = S.market === "us" ? [["challenger", "challenger (point-in-time)"], ["factor_neutral", "factor-neutral"], ["production", "production"]]
    : [["momentum30", "momentum-30 (best tested)"], ["model", "India model"], ["blend", "model + momentum blend"], ["momentum12_1", "12-1 momentum"],
       ["model_fn", "factor-neutral model"], ["low_volatility", "low volatility"], ["equal_weight", "equal weight (control)"]];
  const u = S.market === "us" ? [["", "strategy default"], ["top300", "300 most liquid"], ["all", "all 1000"]]
    : [["", "strategy default"], ["large+mid", "large + mid (250)"], ["large", "large (100)"], ["top200", "200 most traded"], ["all", "all 500"]];
  $("#btModel").innerHTML = m.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
  $("#btUni").innerHTML = u.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
  $("#btCost").value = ""; $("#btK").value = ""; $("#btReb").value = "";
  $("#btCash").closest("label").hidden = S.market !== "in";
}

async function runBt(ev) {
  ev.preventDefault();
  const el = $("#btOut"); el.innerHTML = `<div class="spin">Replaying… (the first run per market loads a few years of prices)</div>`;
  try {
    const body = { market: S.market, model: $("#btModel").value, cash_interest: S.market === "in" && $("#btCash").checked };
    for (const [k, id] of [["universe", "#btUni"], ["top_k", "#btK"], ["rebalance_days", "#btReb"], ["cost_bps", "#btCost"], ["start", "#btStart"]]) {
      const v = $(id).value; if (v !== "") body[k] = ["top_k", "rebalance_days", "cost_bps"].includes(k) ? +v : v; }
    const r = await api("/v1/simulate/backtest", body);
    const s = r.stats, b = r.benchmark, e = r.excess_vs_benchmark;
    const series = [{ name: "book", color: "var(--accent)", pts: r.equity_curve }]; if (r.benchmark_curve) series.push({ name: b.name, color: "var(--muted)", pts: r.benchmark_curve });
    el.innerHTML = `<div class="card"><h2>${esc(r.window[0])} → ${esc(r.window[1])}</h2>${curveSVG(series)}
      <table><tr><th></th><th class="n">CAGR</th><th class="n">Sharpe</th><th class="n">max drawdown</th><th class="n">volatility</th></tr>
        <tr><td>Book</td><td class="n ${cls(s.cagr)}">${pct(s.cagr)}</td><td class="n">${s.sharpe.toFixed(2)}</td><td class="n">${pct(s.maxdd)}</td><td class="n">${pct0(s.vol)}</td></tr>
        ${b ? `<tr><td>${esc(b.name)}</td><td class="n ${cls(b.cagr)}">${pct(b.cagr)}</td><td class="n">${b.sharpe.toFixed(2)}</td><td class="n">${pct(b.maxdd)}</td><td class="n">${pct0(b.vol)}</td></tr>` : ""}</table>
      ${e ? `<p>Excess over ${esc(b.name)}: <b class="${cls(e.excess)}">${pct(e.excess)}/yr</b> (95% interval ${pct(e.lo)} … ${pct(e.hi)}${e.lo > 0 ? ", above zero" : ", includes zero"}).</p>` : ""}
      <p class="hint">Start-day spread: ${r.by_start_day_cagr.map((x) => pct(x)).join(" · ")} · turnover ${r.turnover_per_year.toFixed(1)}×/yr</p>
      <h3>Calendar years</h3><div class="chips">${Object.entries(s.by_year || {}).map(([y, v]) => `<span class="chip">${y}: <span class="${cls(v)}">${pct(v, 0)}</span></span>`).join("")}</div>
      <p class="hint">${esc(r.note)}</p></div>`;
  } catch (e) { el.innerHTML = `<p class="msg">${esc(e.message)}</p>`; }
}

async function renderEvidence() {
  const el = $("#evidence"); el.innerHTML = `<div class="spin">Loading…</div>`;
  try {
    const ev = S.mode === "live" ? (await api(`/v1/status/${S.market}`)).evidence : S.snap.markets[S.market].evidence;
    el.innerHTML = `<div class="card"><h2>What the honest test says</h2><p>${esc(ev.text || "")}</p>
      <pre style="white-space:pre-wrap;font-size:.8rem;font-family:var(--mono)">${esc(JSON.stringify(ev.honest_test, null, 1))}</pre>
      ${(ev.caveats || []).map((c) => `<p class="caveat">${esc(c)}</p>`).join("")}</div>`;
  } catch (e) { el.innerHTML = `<p class="msg">${esc(e.message)}</p>`; }
}

// ── wiring ──────────────────────────────────────────────────────────────────
function show(tab) {
  $$(".tab").forEach((b) => b.classList.toggle("on", b.dataset.t === tab));
  $$(".pane").forEach((p) => (p.hidden = p.dataset.p !== tab));
  if (tab === "evidence") renderEvidence();
  if (tab === "backtest") btOptions();
}
function setMarket(m) {
  S.market = m; S.track = ""; S.seg = ""; S.hz = ""; $$(".hz").forEach((x) => x.classList.toggle("on", !x.dataset.hz)); renderTrackBar();
  $$(".mk").forEach((b) => b.classList.toggle("on", b.dataset.m === m));
  $("#detail").innerHTML = ""; $("#results").innerHTML = ""; renderPicks();
  const t = $(".tab.on")?.dataset.t; if (t === "evidence" || t === "backtest") show(t);
}
async function start(token, apiBase, remember) {
  $("#loginMsg").textContent = "Unlocking…";
  try { await unlock(token, apiBase); }
  catch (e) { $("#loginMsg").textContent = e.message; return; }
  if (remember) { store.set("ts_token", token); store.set("ts_api", apiBase); }
  $("#login").hidden = true; $("#app").hidden = false; setMode(); renderTrackBar(); renderPicks();
}
$("#loginForm").addEventListener("submit", (e) => { e.preventDefault(); start($("#tok").value.trim(), $("#api").value.trim(), $("#remember").checked); });
$("#lock").addEventListener("click", () => { store.del("ts_token"); location.reload(); });
$$(".mk").forEach((b) => b.addEventListener("click", () => setMarket(b.dataset.m)));
const TRK_IN = [["", "Model book", "The India model's production book"], ["long", "Long-term", "Long-term track: held about a quarter"],
  ["short", "Short-term", "Short-term track: rebuilt every week"], ["mixed", "Mixed", "Mixed track: checked monthly"]];
const US_SEG = [["", "Model book", "The US production model's book (all sizes)"], ["large", "Large cap", "Established US companies worth $10B or more"],
  ["mid", "Mid cap", "Established US companies worth $2–10B"]];
const US_TERM = [["short", "Short-term", "Last month's biggest losers (short-term reversal), re-formed monthly"],
  ["mid", "Mid-term", "12-2 month momentum leaders, re-formed monthly"], ["long", "Long-term", "Conservative asset growth, re-formed yearly"],
  ["mixed", "Mixed", "One third each: most profitable, conservative, momentum"]];
function renderTrackBar() {
  const el = $("#trackBar");
  const btn = (k, lab, tip, act, c) => `<button data-k="${k}" class="trk ${c}${act && !S.hz ? " on" : ""}" title="${esc(tip)}">${lab}</button>`;
  el.innerHTML = S.market === "in" ? TRK_IN.map(([k, l, t]) => btn(k, l, t, S.track === k, "tr")).join("")
    : US_SEG.map(([k, l, t]) => btn(k, l, t, S.seg === k, "sg")).join("") +
      (S.seg ? `<span class="sep">›</span>` + US_TERM.map(([k, l, t]) => btn(k, l, t, S.term === k, "tm")).join("") : "");
  $$("button", el).forEach((b) => b.addEventListener("click", () => {
    if (b.classList.contains("tr")) S.track = b.dataset.k;
    else { if (b.classList.contains("sg")) S.seg = b.dataset.k; else S.term = b.dataset.k; S.track = S.seg ? `${S.seg}-${S.term}` : ""; }
    S.hz = ""; $$(".hz").forEach((x) => x.classList.toggle("on", !x.dataset.hz));
    renderTrackBar(); renderPicks(); }));
}
$$(".hz").forEach((b) => b.addEventListener("click", () => {
  S.hz = b.dataset.hz; $$(".hz").forEach((x) => x.classList.toggle("on", x === b));
  renderTrackBar();
  renderPicks(); }));
$$(".tab").forEach((b) => b.addEventListener("click", () => show(b.dataset.t)));
$("#searchForm").addEventListener("submit", async (e) => {
  e.preventDefault(); const q = $("#q").value.trim(); if (!q) return;
  try { const r = await search(q);
    $("#results").innerHTML = r.length ? r.map((x) => `<button data-t="${esc(x.ticker)}">${esc(x.ticker)} <small>${esc(x.name || "")}</small></button>`).join("") : "<small>No match in today's universe.</small>";
    $$("#results button").forEach((b) => b.addEventListener("click", () => openTicker(b.dataset.t)));
    if (r.length === 1) openTicker(r[0].ticker);
  } catch (err) { $("#results").innerHTML = `<p class="msg">${esc(err.message)}</p>`; }
});
$("#simForm").addEventListener("submit", runSim);
$("#patForm").addEventListener("submit", async (e) => {
  e.preventDefault(); const el = $("#patOut"); let t = $("#patT").value.trim().toUpperCase(); if (!t) return;
  el.innerHTML = `<div class="spin">Loading ${esc(t)}…</div>`;
  try {
    if (S.mode !== "live") { const sh = S.snap.markets[S.market].chart?.shards || {}; if (!sh[t] && sh[t + ".NS"]) t += ".NS"; }
    mountChart(el, await getChart(t));
  } catch (err) { el.innerHTML = `<p class="msg">${esc(err.message)}</p>`; }
});
$("#btForm").addEventListener("submit", runBt);
const saved = store.get("ts_token");
if (saved) { $("#api").value = store.get("ts_api") || $("#api").value; start(saved, $("#api").value, true); }
