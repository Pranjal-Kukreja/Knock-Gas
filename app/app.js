/* Knock Check app: screens, routing and saved data.
   Screens: My cylinders (#/) -> Add (#/add) -> Check (#/check/:id) -> Forecast (#/forecast/:id).
   No in-app back arrow: the phone's own back gesture walks the history. ✕ on Check and Done on
   Forecast return to My cylinders. */
(function () {
  const $app = document.getElementById('app');
  const SPOT_ORDER = [5, 4, 3, 2, 1];   // base to top
  const PER_SPOT = 1;                    // good knocks needed per spot
  const MAX_TRIES = 8;                   // after this many knocks at one spot, offer to move on
  const DEMO = new URLSearchParams(location.search).has('demo');

  /* ---------- storage ---------- */
  const KEY = 'knockcheck.v1';
  /* Three sample cylinders so a first-time visitor sees the app filled in. They are real cylinders from our set of
     26 weighed cylinders (15 clean knocks each): the pitch of the higher ring is the measured mean for that cylinder, and
     the level is what the ring model gives for it. "weighed" is the level from the scale, shown so the two can be compared. */
  const SAMPLES = [
    { name: 'Kitchen', tag: 'Sample 1', src: 'P.14', weighed: 29.6, hi: 1144.71, lo: 820.20 },   // reads Low
    { name: 'Office',  tag: 'Sample 2', src: 'P.16', weighed: 62.7, hi: 957.98,  lo: 700.46 },   // reads Half (more than half)
    { name: 'Spare',   tag: 'Sample 3', src: 'P.17', weighed: 80.3, hi: 891.61,  lo: 687.57 }    // reads Full
  ];
  function seedSamples() {
    const now = Date.now(), fullKg = EST.FULL_KG;
    return SAMPLES.map((s, i) => {
      const raw = RING.predict(s.hi, s.lo).pct, frac = clamp(raw / 100, 0, 1), kg = frac * fullKg, band = bandOf(frac);
      const days = Math.max(2, Math.round((fullKg - kg) / 0.45));          // delivered so that the use rate comes out typical (~0.45 kg a day)
      const at = new Date(now - (i + 1) * 3600000).toISOString();
      return { id: 'sample' + (i + 1), name: s.name, fullKg, tare: null, delivered: new Date(now - days * DAY).toISOString(), fullNow: false,
        baselineHz: null, created: at, sample: true, sampleTag: s.tag, sampleSrc: s.src, sampleWeighed: s.weighed,
        checks: [{ at, frac, kg, kgLo: Math.max(0, Math.round((frac - 0.15) * fullKg)), kgHi: Math.min(Math.round(fullKg), Math.round((frac + 0.15) * fullKg)),
          band: band.word, bandKey: band.key, conf: 'Medium', basis: 'ring model', hz: s.hi, ringHz: s.hi, ringLoHz: s.lo, ringPct: raw, cleanSpots: 5, goodKnocks: 15 }] };
    });
  }
  function load() {
    let d = null;
    try { d = JSON.parse(localStorage.getItem(KEY)); } catch (e) {}
    if (!d || !Array.isArray(d.cyls)) d = { cyls: [] };
    if (!d.samplesSeeded && d.cyls.length === 0) {     // first visit only: once the samples are removed they do not come back
      d.cyls = seedSamples(); d.samplesSeeded = true;
      try { localStorage.setItem(KEY, JSON.stringify(d)); } catch (e) {}
    }
    return d;
  }
  let db = load();
  function save() { try { localStorage.setItem(KEY, JSON.stringify(db)); } catch (e) { toast('Could not save on this phone.'); } }
  const byId = id => db.cyls.find(c => c.id === id);
  const lastCheck = c => (c.checks && c.checks.length) ? c.checks[c.checks.length - 1] : null;

  /* ---------- helpers ---------- */
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const fmtKg = v => (Math.round(v * 10) / 10).toString().replace(/\.0$/, '');
  const WD = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'], MO = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const fmtDay = d => { d = new Date(d); return `${WD[d.getDay()]} ${d.getDate()} ${MO[d.getMonth()]}`; };
  const fmtShort = d => { d = new Date(d); return `${d.getDate()} ${MO[d.getMonth()]}`; };
  function ago(iso) {
    const d = Math.floor((startOfDay(new Date()) - startOfDay(new Date(iso))) / DAY);
    return d <= 0 ? 'today' : d === 1 ? 'yesterday' : `${d} days ago`;
  }
  function startOfDay(d) { const x = new Date(d); x.setHours(0, 0, 0, 0); return x; }
  function todayISO() { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`; }
  let toastT;
  function toast(msg) { const t = document.getElementById('toast'); t.textContent = msg; t.hidden = false; clearTimeout(toastT); toastT = setTimeout(() => t.hidden = true, 2600); }
  const buzz = p => { try { navigator.vibrate && navigator.vibrate(p); } catch (e) {} };
  const X_ICON = '<svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true"><path d="M5 5l10 10M15 5L5 15" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>';
  const PLUS_ICON = '<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><path d="M11 4v14M4 11h14" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>';

  /* ---------- routing ---------- */
  // history.state.d = how many in-app steps above the root (My cylinders) this entry is.
  function parse(h) {
    const p = (h || '').replace(/^#\/?/, '').split('/');
    if (p[0] === 'add') return { name: 'add' };
    if (p[0] === 'check' && p[1]) return { name: 'check', id: p[1] };
    if (p[0] === 'forecast' && p[1]) return { name: 'forecast', id: p[1] };
    return { name: 'home' };
  }
  function go(hash, replace) {
    const d = (history.state && history.state.d) || 0;
    if (replace) history.replaceState({ d }, '', hash); else history.pushState({ d: d + 1 }, '', hash);
    render();
  }
  function home() {
    const d = (history.state && history.state.d) || 0;
    if (d > 0) history.go(-d); else { history.replaceState({ d: 0 }, '', '#/'); render(); }
  }
  window.addEventListener('popstate', render);

  let cleanup = null;
  function render() {
    if (cleanup) { cleanup(); cleanup = null; }
    const r = parse(location.hash);
    window.scrollTo(0, 0);
    if (r.name === 'add') return renderAdd();
    if (r.name === 'check') { const c = byId(r.id); return c ? renderCheck(c) : home(); }
    if (r.name === 'forecast') { const c = byId(r.id); return c ? renderForecast(c) : home(); }
    renderHome();
  }

  /* ---------- small drawings ---------- */
  function miniCyl(frac, low) {
    const h = 44, top = 8, f = isFinite(frac) ? Math.max(0, Math.min(1, frac)) : 0, fy = top + h * (1 - f);
    return `<svg width="38" height="58" viewBox="0 0 38 58" aria-hidden="true">
      <rect x="13" y="1" width="12" height="6" rx="2" fill="#4F5D65"/>
      <clipPath id="mc${Math.round(f * 100)}"><rect x="4" y="${top}" width="30" height="${h}" rx="12"/></clipPath>
      <rect x="4" y="${top}" width="30" height="${h}" rx="12" fill="#fff"/>
      <rect x="4" y="${fy}" width="30" height="${top + h - fy}" fill="${low ? '#C2410C' : '#0F766E'}" clip-path="url(#mc${Math.round(f * 100)})"/>
      <rect x="4" y="${top}" width="30" height="${h}" rx="12" fill="none" stroke="#4F5D65" stroke-width="2"/></svg>`;
  }

  // Big guide cylinder with numbered spots on its lines. state: spot -> 'done' | 'rec' | 'next'
  function guideCyl(state) {
    const W = 180, H = 300, x = 30, w = 120, top = 40, bh = 250;
    const yOf = s => top + bh * (1 - EST.SPOT_HEIGHTS[s]);
    let lines = '';
    for (const s of [1, 2, 3, 4, 5]) {
      const y = yOf(s), st = state[s];
      const fill = st === 'done' ? '#15803D' : st === 'rec' ? '#C2410C' : '#fff';
      const ink = st === 'next' ? '#1B2B34' : '#fff';
      lines += `<line x1="${x}" x2="${x + w}" y1="${y}" y2="${y}" stroke="#C9C0AB" stroke-width="1.5" stroke-dasharray="${st === 'done' ? '0' : '4 4'}"/>`;
      if (st === 'rec') lines += `<circle cx="${W / 2}" cy="${y}" r="22" fill="#C2410C" opacity=".18"><animate attributeName="r" values="18;25;18" dur="1.4s" repeatCount="indefinite"/></circle>`;
      lines += `<circle cx="${W / 2}" cy="${y}" r="15" fill="${fill}" stroke="${st === 'next' ? '#1B2B34' : fill}" stroke-width="2"/>
        <text x="${W / 2}" y="${y + 5}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-weight="600" font-size="14" fill="${ink}">${st === 'done' ? '✓' : s}</text>`;
    }
    return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Cylinder with 5 knock spots">
      <rect x="66" y="6" width="48" height="16" rx="4" fill="#4F5D65"/><rect x="58" y="20" width="64" height="20" rx="8" fill="none" stroke="#4F5D65" stroke-width="3"/>
      <rect x="${x}" y="${top}" width="${w}" height="${bh}" rx="44" fill="#FFFDF8" stroke="#4F5D65" stroke-width="3"/>
      ${lines}</svg>`;
  }

  /* ---------- My cylinders ---------- */
  function renderHome() {
    const now = new Date().toISOString();
    const rows = db.cyls.map(c => ({ c, last: lastCheck(c), fc: forecast(c, now) }));
    rows.sort((a, b) => (a.fc ? a.fc.daysLeft : 1e9) - (b.fc ? b.fc.daysLeft : 1e9));
    const urgent = rows.find(r => r.fc && r.fc.urgent);
    const demoTag = DEMO ? '<span class="eyebrow" style="color:var(--rust)"> · demo</span>' : '';
    let body;
    if (!rows.length) {
      body = `<div class="empty-state card">
        ${miniCyl(NaN)}
        <div style="font:700 19px var(--sans)">No cylinders yet</div>
        <p class="muted small" style="margin:0">Add your cylinder, then knock it with a steel spoon at 5 heights. Knock Check listens to the ring and tells you roughly how much gas is left.</p>
      </div>
      <div class="grow"></div>
      <button class="btn primary" data-go="#/add">Add cylinder</button>`;
    } else {
      body = (urgent ? `<div class="banner b-amber"><div class="eyebrow" style="color:var(--ink)">Rebook soon</div>
          <div class="t" style="font-size:20px">${esc(urgent.c.name)} is ${esc(urgent.last.band.toLowerCase())}</div>
          <div class="s">${startOfDay(urgent.fc.rebook) <= startOfDay(new Date()) ? 'Rebook today' : 'Rebook by ' + fmtDay(urgent.fc.rebook)}</div></div>` : '') +
        rows.map(({ c, last, fc }) => {
          const low = last && (last.bandKey === 'low' || last.bandKey === 'empty');
          const lvl = last ? `<span class="lvl ${low ? 'low' : ''}">${esc(last.band)}</span>` : '<span class="lvl muted">Not checked</span>';
          const meta2 = fc && fc.urgent ? `<div class="meta warn">${startOfDay(fc.rebook) <= startOfDay(new Date()) ? 'Rebook today' : 'Rebook by ' + fmtDay(fc.rebook)}</div>` : (fc ? `<div class="meta">~${Math.max(0, Math.round(fc.daysLeft))} days left</div>` : '');
          return `<button class="cyl-card ${fc && fc.urgent ? 'urgent' : ''}" data-open="${c.id}">
            ${miniCyl(last ? last.frac : NaN, low)}
            <div style="flex:1;min-width:0;display:flex;flex-direction:column;gap:3px">
              <div class="row"><span class="name">${esc(c.name)}${c.sample ? ` <span class="tag">${esc(c.sampleTag)}</span>` : ''}</span>${lvl}</div>
              <div class="meta">${fmtKg(c.fullKg)} kg · ${last ? 'checked ' + ago(last.at) : 'added ' + ago(c.created)}</div>
              ${meta2}
            </div></button>`;
        }).join('') +
        `<button class="btn dashed" data-go="#/add">${PLUS_ICON} Add cylinder</button>
        <div class="grow"></div>
        <button class="btn primary" data-check="${rows[0].c.id}">Check ${esc(rows[0].c.name)} now</button>`;
    }
    $app.innerHTML = `<section class="screen">
      <div class="head"><div><div class="eyebrow">Knock Check${demoTag}</div><h1>My cylinders</h1></div>
        <button class="icon-btn fab" data-go="#/add" aria-label="Add cylinder">${PLUS_ICON}</button></div>
      ${body}</section>`;
    $app.querySelectorAll('[data-go]').forEach(b => b.onclick = () => go(b.dataset.go));
    $app.querySelectorAll('[data-check]').forEach(b => b.onclick = () => go('#/check/' + b.dataset.check));
    $app.querySelectorAll('[data-open]').forEach(b => b.onclick = () => {
      const c = byId(b.dataset.open); go((lastCheck(c) ? '#/forecast/' : '#/check/') + c.id);
    });
  }

  /* ---------- Add cylinder ---------- */
  function renderAdd() {
    const n = db.cyls.length;
    $app.innerHTML = `<section class="screen">
      <div class="head"><div><div class="eyebrow">New cylinder</div><h1>Add cylinder</h1></div></div>
      <form id="addf" class="card" style="display:flex;flex-direction:column;gap:16px" novalidate>
        <div class="field"><label for="nm">Name</label>
          <input id="nm" class="input" maxlength="24" autocomplete="off" value="${n ? '' : 'Kitchen'}" placeholder="Kitchen, Spare…"></div>
        <div class="field"><label id="szl">Size</label>
          <div class="chips" role="group" aria-labelledby="szl">
            <button type="button" data-kg="14.2" aria-pressed="true">14.2 kg</button>
            <button type="button" data-kg="5" aria-pressed="false">5 kg</button>
            <button type="button" data-kg="19" aria-pressed="false">19 kg</button></div></div>
        <div class="field"><label for="tw">Tare weight (TW), stamped on the collar · optional</label>
          <input id="tw" class="input big" inputmode="decimal" placeholder="15.3" autocomplete="off"></div>
        <div class="field"><label for="dd">Delivered on</label>
          <input id="dd" class="input" type="date" value="${todayISO()}" max="${todayISO()}"></div>
        <label class="check"><input id="full" type="checkbox" checked>
          <span>It is full now (seal just opened). Use this first check as its <b>baseline ring</b>. Later checks are compared with it.</span></label>
        <label class="check"><input id="share" type="checkbox">
          <span>Would you like to share your knock recordings with Knock Gas? They are saved in a public data folder to help improve the app. Nothing is shared unless you tick this.</span></label>
        <div class="field" id="shw" hidden><label for="wt">Can you also add the present weight of the cylinder, if possible? (kg, optional)</label>
          <input id="wt" class="input" inputmode="decimal" placeholder="e.g. 22.5" autocomplete="off"></div>
        <p id="err" class="err" hidden></p>
      </form>
      <div class="grow"></div>
      <button class="btn primary" id="saveb">Save and check</button></section>`;
    let kg = 14.2;
    const chips = $app.querySelectorAll('.chips button');
    chips.forEach(b => b.onclick = () => { kg = +b.dataset.kg; chips.forEach(x => x.setAttribute('aria-pressed', x === b)); });
    const dd = $app.querySelector('#dd'), full = $app.querySelector('#full');
    const share = $app.querySelector('#share'), shw = $app.querySelector('#shw');
    share.onchange = () => { shw.hidden = !share.checked; };
    dd.onchange = () => { full.checked = dd.value && daysBetween(dd.value, todayISO()) <= 2; };
    const submit = e => {
      e && e.preventDefault();
      const name = $app.querySelector('#nm').value.trim(), twS = $app.querySelector('#tw').value.trim().replace(',', '.');
      const err = $app.querySelector('#err');
      const tw = twS ? parseFloat(twS) : NaN;
      let msg = '';
      if (!name) msg = 'Give the cylinder a name.';
      else if (twS && !(tw > 2 && tw < 40)) msg = 'Tare weight looks wrong. It is the TW number on the collar, in kg.';
      else if (!dd.value || dd.value > todayISO()) msg = 'Pick the delivery date (today or earlier).';
      const wtS = $app.querySelector('#wt').value.trim().replace(',', '.'), wt = wtS ? parseFloat(wtS) : NaN;
      if (!msg && share.checked && wtS && !(wt > 2 && wt < 80)) msg = 'The weight looks wrong. Leave it empty, or type the weight on the scale in kg.';
      if (msg) { err.textContent = msg; err.hidden = false; return; }
      const c = { id: Math.random().toString(36).slice(2, 9), name, fullKg: kg, tare: isFinite(tw) ? tw : null,
        delivered: new Date(dd.value + 'T12:00:00').toISOString(), fullNow: full.checked, baselineHz: null, checks: [], created: new Date().toISOString() };
      if (share.checked) { c.share = true; c.shareId = Math.random().toString(36).slice(2, 10); if (isFinite(wt)) c.shareWeightKg = wt; }
      db.cyls.push(c); save();
      go('#/check/' + c.id, true);     // Add is replaced, so back from Check returns to My cylinders
    };
    $app.querySelector('#addf').onsubmit = submit;
    $app.querySelector('#saveb').onclick = submit;
  }

  /* ---------- Sharing (opt-in): the good knocks of a check go to the public data folder of the Knock Gas repository ---------- */
  function wavBase64(x, fs) {
    const n = x.length, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf), w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    w(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); w(8, 'WAVE'); w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, fs, true); v.setUint32(28, fs * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, n * 2, true);
    for (let i = 0; i < n; i++) { const s = Math.max(-1, Math.min(1, x[i])); v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true); }
    const u = new Uint8Array(buf); let bin = ''; for (let i = 0; i < u.length; i += 0x8000) bin += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000));
    return btoa(bin);
  }
  async function shareKnocks(cyl, goods, res) {
    if (!cyl.share || !cyl.shareId || res.demo || DEMO) return;
    const clips = goods.filter(k => k.clip && k.clipFs).map(k => ({ spot: k.spot, fs: k.clipFs, wav: wavBase64(k.clip, k.clipFs) }));
    if (!clips.length) return;
    const base = { consent: true, cyl: cyl.shareId, check: cyl.checks.length - 1, at: res.at, sizeKg: cyl.fullKg, tareKg: cyl.tare, weightKg: cyl.shareWeightKg == null ? null : cyl.shareWeightKg,
      estKg: Math.round(res.kg * 100) / 100, basis: res.basis, app: 'kc-5' };
    let ok = 0;
    for (let i = 0; i < clips.length; i += 6) {
      const part = clips.slice(i, i + 6);
      try {
        const r = await fetch('/api/upload', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.assign({ part: i / 6, clips: part }, base)) });
        if (r.ok) ok += part.length; else if (r.status === 503) break;
      } catch (e) { break; }
    }
    toast(ok ? `Shared ${ok} knocks with Knock Gas. Thank you.` : 'Could not share the knocks. They stay on this phone.');
  }

  /* ---------- Check (live, then animated result) ---------- */
  function renderCheck(cyl) {
    const st = { idx: 0, knocks: [], good: {}, tries: {}, raf: 0, done: false };
    SPOT_ORDER.forEach(s => { st.good[s] = []; st.tries[s] = 0; });
    const baselineRun = !Number.isFinite(cyl.baselineHz) && cyl.fullNow;
    if (DEMO) {
      const q = parseFloat(new URLSearchParams(location.search).get('fill'));
      Mic.demoFill = baselineRun ? 1 : (q >= 0 && q <= 1 ? q : 0.3);
    }

    $app.innerHTML = `<section class="screen" id="chk">
      <div class="head"><div><div class="eyebrow">Check · ${esc(cyl.name)}${baselineRun ? ' · baseline' : ''}</div><h1 id="ttl">Knock 5 spots</h1></div>
        <button class="icon-btn" id="xb" aria-label="Cancel check">${X_ICON}</button></div>
      <div id="live" style="display:flex;flex-direction:column;gap:12px;flex:1">
        <div id="ban" class="banner b-idle center"><div class="t">Ready</div><div class="s">Hold the phone near the cylinder, then start.</div></div>
        <div class="cyl-wrap"><div id="cyl"></div>
          <div class="legend"><span><i class="dot" style="background:#15803D"></i>Done</span><span><i class="dot" style="background:#C2410C"></i>Recording</span><span><i class="dot" style="background:#fff;border:1.5px solid #1B2B34"></i>Next</span><span class="mono">Base to top</span></div></div>
        <div id="prog" class="small muted" style="text-align:center"></div>
        <div class="card meter-box"><div class="row"><span class="eyebrow">Mic level · dBFS</span><span class="small muted" id="mtxt">off</span></div>
          <canvas id="meter" aria-hidden="true"></canvas>
          <div class="small muted">Aim for knocks inside the <b style="color:var(--teal)">green band</b>. Blue line: what counts as a knock.</div></div>
        <div class="grow"></div>
        <button class="btn ghost" id="skipb" hidden>Move on to the next spot</button>
        <button class="btn primary" id="micb">Start microphone</button>
      </div>
      <div id="res" hidden></div></section>`;

    const $ = s => $app.querySelector(s);
    const ban = (cls, t, s) => { const b = $('#ban'); b.className = 'banner center ' + cls; b.innerHTML = `<div class="t">${esc(t)}</div><div class="s">${esc(s || '')}</div>`; };
    const spot = () => SPOT_ORDER[st.idx];
    function drawCyl() {
      const state = {};
      SPOT_ORDER.forEach((s, i) => state[s] = i < st.idx ? 'done' : (i === st.idx && Mic.running ? 'rec' : 'next'));
      $('#cyl').innerHTML = guideCyl(state);
      const s = spot();
      $('#prog').textContent = s ? `Spot ${s} (${st.idx + 1} of 5) · ${st.good[s].length} of ${PER_SPOT} good knocks` : '';
      $('#skipb').hidden = !(s && st.tries[s] >= MAX_TRIES && Mic.running);
    }
    drawCyl();

    // meter
    const cv = $('#meter'), g = cv.getContext('2d');
    function sizeCv() { const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1; cv.width = r.width * dpr; cv.height = r.height * dpr; g.setTransform(dpr, 0, 0, dpr, 0, 0); }
    sizeCv(); window.addEventListener('resize', sizeCv);
    function drawMeter() {
      const W = cv.clientWidth, H = cv.clientHeight, X = db => 8 + (W - 16) * (Math.max(-80, Math.min(0, db)) + 80) / 80;
      g.clearRect(0, 0, W, H);
      const y0 = 24, bh = H - y0 - 10;
      g.fillStyle = '#F1ECE0'; g.fillRect(8, y0, W - 16, bh);
      g.fillStyle = '#D9EDE8'; g.fillRect(X(KNOCK_CFG.loDb), y0, X(KNOCK_CFG.hiDb) - X(KNOCK_CFG.loDb), bh);
      g.fillStyle = '#F6E1E1'; g.fillRect(X(KNOCK_CFG.hiDb), y0, X(0) - X(KNOCK_CFG.hiDb), bh);
      g.font = '600 10px JetBrains Mono, monospace'; g.fillStyle = '#4F5D65'; g.textAlign = 'center';
      [-80, -60, -40, -20, 0].forEach(v => g.fillText(String(v), Math.min(W - 14, Math.max(14, X(v))), 12));
      const on = Mic.running;
      if (on) {
        g.fillStyle = '#1B2B34'; g.fillRect(8, y0 + bh * 0.3, X(Mic.cur) - 8, bh * 0.4);
        g.fillStyle = '#C2410C'; g.fillRect(X(Mic.hold) - 1.5, y0, 3, bh);
        g.strokeStyle = '#3B5BDB'; g.lineWidth = 2; g.beginPath(); g.moveTo(X(Mic.trigDb), y0 - 4); g.lineTo(X(Mic.trigDb), y0 + bh); g.stroke();
        if (Mic.lastPeak != null && performance.now() - Mic.lastPeakAt < 6000) {
          const px = X(Mic.lastPeak); g.fillStyle = '#F59E0B';
          g.beginPath(); g.moveTo(px - 6, y0 - 8); g.lineTo(px + 6, y0 - 8); g.lineTo(px, y0); g.closePath(); g.fill();
        }
        $('#mtxt').textContent = `${Math.round(Mic.cur)} dB · trigger ${Math.round(Mic.trigDb)}`;
      }
      st.raf = requestAnimationFrame(drawMeter);
    }
    drawMeter();

    // knock handling
    const MSG = {
      loud: ['b-rust', 'Too loud'], soft: ['b-warn', 'Too soft'], double: ['b-warn', 'Double hit'],
      short: ['b-warn', 'Ring cut short'], nopitch: ['b-warn', 'No clear pitch']
    };
    Mic.onCapture = () => { if (!st.done) ban('b-ink', 'Listening…', `Spot ${spot()}`); };
    Mic.onFaint = () => { if (!st.done) ban('b-warn', 'Too soft', 'That was too quiet to count. Tap a little harder.'); };
    Mic.onKnock = r => {
      if (st.done) return;
      const s = spot(); r.spot = s; st.knocks.push(r); st.tries[s]++;
      if (r.verdict === 'good') {
        st.good[s].push(r); buzz(35);
        const n = st.good[s].length;
        if (n >= PER_SPOT) { nextSpot(); return; }
        ban('b-teal', 'Good knock', `${n} of ${PER_SPOT} at spot ${s}. Knock again.`);
      } else {
        buzz([25, 60, 25]);
        const m = MSG[r.verdict] || ['b-warn', r.title];
        ban(m[0], m[1], r.sub);
      }
      drawCyl();
    };
    function nextSpot() {
      st.idx++;
      if (st.idx >= SPOT_ORDER.length) return finish();
      if (DEMO) Mic.demoSpot = spot();
      ban('b-teal', 'Spot done', `Now knock spot ${spot()}, ${spot() === 1 ? 'near the top' : 'just above'}.`);
      drawCyl();
    }

    $('#micb').onclick = async () => {
      if (Mic.running) { Mic.stop(); $('#micb').textContent = 'Start microphone'; $('#mtxt').textContent = 'off'; ban('b-idle', 'Paused', 'Start the microphone to carry on.'); drawCyl(); return; }
      $('#micb').disabled = true;
      const r = await Mic.start();
      $('#micb').disabled = false;
      if (!r.ok) { ban('b-rust', 'Microphone off', r.msg); return; }
      if (DEMO) Mic.demoSpot = spot();
      $('#micb').textContent = 'Stop microphone';
      ban('b-ink', `Knock spot ${spot()}`, 'One firm tap with a steel spoon, then lift off.');
      drawCyl();
    };
    $('#skipb').onclick = () => { toast(`Moved on from spot ${spot()}.`); nextSpot(); };
    $('#xb').onclick = () => home();

    function finish() {
      st.done = true; Mic.stop(); cancelAnimationFrame(st.raf);
      const res = estimateCheck(cyl, st.knocks, new Date().toISOString());
      if (res.goodKnocks === 0) {
        ban('b-rust', 'No clean knocks', 'Nothing was saved. Try again in a quieter room.');
        st.done = false; st.idx = 0; SPOT_ORDER.forEach(s => { st.good[s] = []; st.tries[s] = 0; }); st.knocks = [];
        $('#micb').textContent = 'Start microphone'; drawCyl(); drawMeter(); return;
      }
      if (res.basis === 'baseline' && Number.isFinite(res.hz)) cyl.baselineHz = res.hz;
      if (res.basis === 'baseline' && Number.isFinite(res.ringHz)) cyl.baselineRingHz = res.ringHz;   // this cylinder's own rings when full (for comparing later)
      cyl.fullNow = false;
      const keep = { at: res.at, frac: res.frac, kg: res.kg, kgLo: res.kgLo, kgHi: res.kgHi, band: res.band, bandKey: res.bandKey,
        conf: res.conf, basis: res.basis, hz: res.hz, ringHz: res.ringHz, ringLoHz: res.ringLoHz, ringPct: res.ringPct,
        cleanSpots: res.cleanSpots, goodKnocks: res.goodKnocks, demo: res.demo };
      cyl.checks.push(keep); save();
      shareKnocks(cyl, st.knocks.filter(k => k.verdict === 'good'), res);
      showResult(cyl, res, st);
    }

    cleanup = () => { Mic.stop(); cancelAnimationFrame(st.raf); window.removeEventListener('resize', sizeCv); Mic.onKnock = Mic.onFaint = Mic.onCapture = null; };
  }

  function showResult(cyl, res, st) {
    const $ = s => $app.querySelector(s);
    $('#live').style.display = 'none'; $('#ttl').textContent = 'Result';
    const fc = forecast(cyl, new Date().toISOString());
    const low = res.bandKey === 'low' || res.bandKey === 'empty' || (fc && fc.urgent);

    // 60 bars: 12 per spot, in knock order (5 at the left = base). Rust where the spot sits under the liquid line.
    let bars = '', i = 0;
    for (const s of SPOT_ORDER) {
      const g = st.good[s], wet = EST.SPOT_HEIGHTS[s] < res.frac;
      const env = new Array(12).fill(0);
      g.forEach(k => k.env && k.env.forEach((v, j) => env[j] += v / g.length));
      for (let j = 0; j < 12; j++, i++) {
        const v = g.length ? env[j] : 0.05, h = Math.round(6 + 62 * Math.max(0.04, v));
        const col = !g.length ? '#D6CDB8' : wet ? '#C2410C' : '#0F766E';
        bars += `<i style="height:${h}px;background:${col};animation-delay:${(i * 0.02).toFixed(2)}s"></i>`;
      }
    }
    const pct = Math.round(res.frac * 100), lo = res.kgLo / cyl.fullKg, hi = res.kgHi / cyl.fullKg;
    const where = res.basis === 'baseline' ? 'Baseline ring saved' : `Liquid line near spot ${res.spot}`;
    const btn = res.basis === 'baseline' ? 'See forecast' : (low ? 'Time to rebook' : 'See forecast');
    $('#res').hidden = false;
    $('#res').className = 'anim';
    $('#res').style.cssText = 'display:flex;flex-direction:column;gap:12px;flex:1';
    $('#res').innerHTML = `
      ${res.demo ? '<div class="banner b-warn" style="padding:10px 14px"><div class="s"><b>Demo data.</b> These knocks were made up by the app, not recorded.</div></div>' : ''}
      <div class="card"><div class="row" style="margin-bottom:6px"><span class="eyebrow">Ring at each spot</span><span class="eyebrow">base → top</span></div>
        <div class="wave" aria-hidden="true">${bars}</div>
        <div class="spots-row">${SPOT_ORDER.map(s => `<span>${s}</span>`).join('')}</div>
        <div class="legend" style="margin-top:8px"><span><i class="dot" style="background:#0F766E"></i>Hollow ring</span><span><i class="dot" style="background:#C2410C"></i>Damped (liquid)</span></div></div>
      <div style="display:flex;gap:18px;align-items:center;padding:4px 4px">
        <div class="tank" aria-hidden="true"><div class="cap"></div><div class="body">
          <div class="band" style="bottom:${lo * 100}%;height:${(hi - lo) * 100}%"></div>
          <div class="fill" style="height:${pct}%"></div></div></div>
        <div style="display:flex;flex-direction:column;gap:4px;min-width:0" class="t1">
          <span class="eyebrow">Gas level · estimate</span>
          <span style="font:800 34px/1.05 var(--sans);color:${low ? 'var(--rust)' : 'var(--ink)'}">${esc(res.band)}</span>
          <span style="font-weight:600">${esc(where)}</span>
          <span class="mono" style="font-size:15px">≈ ${res.kgLo}–${res.kgHi} kg left</span>
        </div></div>
      <div class="stat2 t2"><div><span class="k">Confidence</span><span class="v">${esc(res.conf)}</span></div>
        <div><span class="k">Clean knocks</span><span class="v">${res.goodKnocks} · ${res.cleanSpots} of 5 spots</span></div></div>
      <p class="small muted t2" style="margin:0">${esc(res.why)}</p>
      <div class="grow"></div>
      <button class="btn primary pill t3" id="nextb">${btn}</button>`;
    $('#nextb').onclick = () => go('#/forecast/' + cyl.id, true);   // back from Forecast goes to My cylinders, not into a new check
    buzz([40, 80, 40]);
  }

  /* ---------- Forecast ---------- */
  function renderForecast(cyl) {
    const now = new Date(), fc = forecast(cyl, now.toISOString()), last = lastCheck(cyl);
    if (!fc) return go('#/check/' + cyl.id, true);
    const chart = forecastChart(cyl, fc, now);
    const rate = fmtKg(fc.rate);
    $app.innerHTML = `<section class="screen">
      <div class="head"><div><div class="eyebrow">Forecast · ${esc(cyl.name)}</div><h1>${fc.urgent ? 'Rebook soon' : 'Gas forecast'}</h1></div>
        <button class="pill-btn" id="doneb">Done</button></div>
      <div class="banner ${fc.urgent ? 'b-amber' : 'b-idle'}"><div class="eyebrow" style="color:var(--ink)">${fc.urgent ? 'Delivery takes ~' + EST.DELIVERY_DAYS + ' days' : 'Next rebook'}</div>
        <div class="t" style="font-size:22px">${startOfDay(fc.rebook) <= startOfDay(now) ? 'Rebook today' : 'Rebook by ' + fmtDay(fc.rebook)}</div>
        <div class="s">May run out ${fmtShort(fc.runLo)}–${fmtShort(fc.runHi)}</div></div>
      <div class="card chart">${chart}
        <div class="legend" style="justify-content:flex-start;margin-top:6px">
          <span><i class="dot" style="background:#1B2B34"></i>Your checks</span>
          <span><i class="dot" style="background:#C2410C"></i>Projection</span>
          <span><i class="dot" style="background:rgba(194,65,12,.25)"></i>Likely range</span></div></div>
      <div class="tiles">
        <div class="stat2"><div><span class="k">Left now</span><span class="v">≈ ${fmtKg(fc.kgNow)} kg</span></div></div>
        <div class="stat2"><div><span class="k">Last check</span><span class="v">${esc(last.band)} · ${esc(last.conf)}</span></div></div></div>
      <p class="small muted" style="margin:0">${fc.learned
        ? `You use about ${rate} kg a day, learned from your checks.`
        : `Using a typical ${rate} kg a day until a few checks teach the app your own rate.`} This is an estimate, not a weighing.${last.demo ? ' Last check used demo data.' : ''}${cyl.sample ? ` Sample: built from real recordings of cylinder ${esc(cyl.sampleSrc)}, one of our 26 weighed cylinders. The scale said ${fmtKg(cyl.sampleWeighed)}% full. The line was fitted on this cylinder, so a new cylinder will miss by more.` : ''}</p>
      <div class="grow"></div>
      <button class="btn primary" id="remb">Remind me ${startOfDay(fc.rebook) <= startOfDay(now) ? 'today' : WD[new Date(fc.rebook).getDay()]}</button>
      <button class="btn ghost" id="againb">Check again</button>
      <button class="btn" id="delb" style="background:none;min-height:40px;font-size:14px;color:var(--mute)">Remove this cylinder</button>
    </section>`;
    const $ = s => $app.querySelector(s);
    $('#doneb').onclick = () => home();
    $('#againb').onclick = () => go('#/check/' + cyl.id, true);
    $('#remb').onclick = () => downloadIcs(cyl, fc);
    $('#delb').onclick = () => {
      if (!confirm(`Remove ${cyl.name} and its check history from this phone?`)) return;
      db.cyls = db.cyls.filter(c => c.id !== cyl.id); save(); home();
    };
  }

  function forecastChart(cyl, fc, now) {
    const W = 340, H = 190, L = 30, R = 10, T = 12, B = 26;
    const t0 = new Date(cyl.delivered).getTime(), t1 = Math.max(fc.runHi.getTime(), now.getTime() + 2 * DAY);
    const X = t => L + (W - L - R) * (t - t0) / Math.max(DAY, t1 - t0), Y = kg => T + (H - T - B) * (1 - kg / cyl.fullKg);
    const pts = [{ t: t0, kg: cyl.fullKg }].concat(cyl.checks.map(c => ({ t: new Date(c.at).getTime(), kg: c.kg })));
    const last = cyl.checks[cyl.checks.length - 1], lt = new Date(last.at).getTime();
    let s = '';
    [0, 0.5, 1].forEach(f => {
      const y = Y(cyl.fullKg * f);
      s += `<line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" stroke="#E7E0CF"/><text x="${L - 6}" y="${y + 4}" text-anchor="end" font-size="10" font-family="JetBrains Mono,monospace" fill="#4F5D65">${fmtKg(cyl.fullKg * f)}</text>`;
    });
    s += `<polygon points="${X(lt)},${Y(last.kgHi)} ${X(fc.runHi.getTime())},${Y(0)} ${X(fc.runLo.getTime())},${Y(0)} ${X(lt)},${Y(last.kgLo)}" fill="rgba(194,65,12,.16)"/>`;
    s += `<line x1="${X(lt)}" y1="${Y(last.kg)}" x2="${X(now.getTime() + fc.daysLeft * DAY)}" y2="${Y(0)}" stroke="#C2410C" stroke-width="2.5" stroke-dasharray="6 5"/>`;
    s += `<polyline points="${pts.map(p => `${X(p.t)},${Y(p.kg)}`).join(' ')}" fill="none" stroke="#1B2B34" stroke-width="2.5" stroke-linejoin="round"/>`;
    pts.forEach((p, i) => s += `<circle cx="${X(p.t)}" cy="${Y(p.kg)}" r="${i ? 4.5 : 3.5}" fill="${i ? '#1B2B34' : '#fff'}" stroke="#1B2B34" stroke-width="2"/>`);
    const xn = X(now.getTime()), xr = X(fc.rebook.getTime());
    s += `<line x1="${xn}" x2="${xn}" y1="${T}" y2="${H - B}" stroke="#4F5D65" stroke-dasharray="2 3"/>`;
    s += `<line x1="${xr}" x2="${xr}" y1="${T}" y2="${H - B}" stroke="#F59E0B" stroke-width="2"/>`;
    const lab = (x, txt, anchor, col) => `<text x="${x}" y="${H - 8}" text-anchor="${anchor}" font-size="10" font-family="JetBrains Mono,monospace" fill="${col || '#4F5D65'}">${txt}</text>`;
    s += lab(L, fmtShort(t0), 'start');
    if (xn - L > 60) s += lab(Math.min(W - R - 50, xn), 'today', 'middle');
    if (Math.abs(xr - xn) > 30) s += lab(Math.min(W - R, xr), 'rebook', 'middle', '#92400E');
    s += lab(W - R, fmtShort(t1), 'end');
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Gas left over time, with the projected run-out">${s}</svg>`;
  }

  function downloadIcs(cyl, fc) {
    const d = new Date(fc.rebook), ymd = x => `${x.getFullYear()}${String(x.getMonth() + 1).padStart(2, '0')}${String(x.getDate()).padStart(2, '0')}`;
    const e = new Date(d.getTime() + DAY), stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d+/, '');
    const ics = ['BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//Knock Check//EN', 'BEGIN:VEVENT',
      `UID:${cyl.id}-${ymd(d)}@knockcheck`, `DTSTAMP:${stamp}`, `DTSTART;VALUE=DATE:${ymd(d)}`, `DTEND;VALUE=DATE:${ymd(e)}`,
      `SUMMARY:Rebook LPG (${cyl.name.replace(/[,;\\\n]/g, ' ')})`,
      `DESCRIPTION:Knock Check estimate: may run out ${fmtShort(fc.runLo)} to ${fmtShort(fc.runHi)}.`,
      'BEGIN:VALARM', 'TRIGGER:PT9H', 'ACTION:DISPLAY', 'DESCRIPTION:Rebook LPG', 'END:VALARM',
      'END:VEVENT', 'END:VCALENDAR'].join('\r\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([ics], { type: 'text/calendar' }));
    a.download = 'rebook-lpg.ics'; document.body.appendChild(a); a.click(); a.remove();
    toast('Reminder file saved. Open it to add it to your calendar.');
  }

  /* ---------- start ---------- */
  const start = parse(location.hash);
  if (start.name === 'home') history.replaceState({ d: 0 }, '', location.search + '#/');
  else { const h = location.hash; history.replaceState({ d: 0 }, '', location.search + '#/'); history.pushState({ d: 1 }, '', h); }
  render();
  if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
})();
