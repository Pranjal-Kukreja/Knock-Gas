/* Ring model: finds a cylinder's two main rings from the knocks of one check and turns the pitch of the
   higher ring into a gas level.

   Port of the Python analysis in the Knock Gas repo (code/analysis.py: knock_spectrum, detect_modes,
   match_modes, compute_features) so that the app and the dataset give the same pitch.

   Why: in the dataset the fuller the cylinder, the lower its rings ring. The straight line on the average
   pitch of the higher ring is off by about 10 points of a full cylinder (about 1.4 kg) on cylinders it has
   never seen, against about 17 points for guessing the average. It was fitted on cylinders between 12 % and
   80 % full, so outside that range the result is only a hint.

   Steps:
   1. For each good knock: spectrum of the 0.5 s starting 15 ms after the hit, 300-3000 Hz, in dB above the
      median level of that spectrum (RING.spec).
   2. For the whole check: the median spectrum over the knocks. Its peaks that stay clearly visible in at
      least 80 % of the knocks are this cylinder's rings.
   3. Lower ring: the lowest strong ring within 6 dB of the strongest one between 600 and 870 Hz.
      Higher ring: the strongest ring between 1.20 and 1.55 times the lower ring's pitch.
   4. Pitch of the higher ring in every knock (peak with parabola refinement), averaged over the knocks.
   5. level % = the ensemble of the two ring pitches (RING.predict). */
const RING = {
  FMIN: 300, FMAX: 3000, WIN_DELAY_S: 0.015, WIN_LEN_S: 0.5,
  MIN_SEP_HZ: 60, BAND_HALF_HZ: 40, PROM_DB: 4,
  MODE_MIN_DB: 10, MODE_PRESENT_DB: 12, MODE_PRESENT_SHARE: 0.8,
  MAIN_BAND: [550, 1300], MAX_OTHER: 6,
  LO_WINDOW: [600, 870], LO_TIE_DB: 6, HI_RATIO: [1.20, 1.55], RING_MIN_DB: 20,
  MIN_KNOCKS: 5,
  /* the straight-line member of the ensemble (also the fallback if ensemble.js is missing): level % = intercept + slope x (higher-ring pitch in Hz) */
  MODEL: { intercept: 259.945, slope: -0.204872, fitMin: 12, fitMax: 80, typicalErrorPts: 10 }
};

/* exact median of an array-like */
RING.med = function (a) {
  const b = Array.from(a).sort((p, q) => p - q), n = b.length;
  return n ? (n % 2 ? b[(n - 1) / 2] : 0.5 * (b[n / 2 - 1] + b[n / 2])) : NaN;
};

/* Spectrum of one knock, in dB above its own median level, 300-3000 Hz. Needs dsp.js (spectrum, nextPow2). */
RING.spec = function (x, fs, onset) {
  const s0 = onset + Math.round(this.WIN_DELAY_S * fs), n = Math.round(this.WIN_LEN_S * fs);
  const len = Math.min(n, x.length - s0);
  if (len < Math.round(0.4 * fs)) return null;
  const sp = spectrum(x, s0, len, fs, nextPow2(2 * n));
  const k0 = Math.ceil(this.FMIN / sp.binHz - 1e-9), k1 = Math.floor(this.FMAX / sp.binHz + 1e-9);
  const db = new Float32Array(k1 - k0 + 1);
  for (let i = 0; i < db.length; i++) db[i] = 20 * Math.log10(sp.mag[k0 + i] + 1e-12);
  const md = this.med(db);
  for (let i = 0; i < db.length; i++) db[i] -= md;
  return { f0: k0 * sp.binHz, df: sp.binHz, rel: db };
};

/* Same rules as scipy.signal.find_peaks(y, distance=distance, prominence=prom). */
RING.findPeaks = function (y, distance, prom) {
  const n = y.length, peaks = [];
  for (let i = 1; i < n - 1;) {                       // local maxima, a flat top counts once (its middle)
    if (y[i - 1] < y[i]) {
      let a = i + 1;
      while (a < n - 1 && y[a] === y[i]) a++;
      if (y[a] < y[i]) { peaks.push((i + a - 1) >> 1); i = a; continue; }
    }
    i++;
  }
  const order = peaks.map((p, j) => j).sort((a, b) => y[peaks[b]] - y[peaks[a]]);
  const keep = new Array(peaks.length).fill(true);   // the highest peak in every neighbourhood wins
  for (const j of order) {
    if (!keep[j]) continue;
    for (let k = j - 1; k >= 0 && peaks[j] - peaks[k] < distance; k--) keep[k] = false;
    for (let k = j + 1; k < peaks.length && peaks[k] - peaks[j] < distance; k++) keep[k] = false;
  }
  const out = [];
  peaks.forEach((p, j) => {
    if (!keep[j]) return;
    let lm = y[p], rm = y[p];
    for (let i = p - 1; i >= 0 && y[i] <= y[p]; i--) if (y[i] < lm) lm = y[i];
    for (let i = p + 1; i < n && y[i] <= y[p]; i++) if (y[i] < rm) rm = y[i];
    if (y[p] - Math.max(lm, rm) >= prom) out.push(p);
  });
  return out;
};

/* Ensemble: mean of the pitch line, a Gaussian process and the 3 nearest cylinders. Numbers come from ENSEMBLE (ensemble.js). */
RING.predict = function (hi, lo) {
  const line = this.MODEL.intercept + this.MODEL.slope * hi;
  if (typeof ENSEMBLE === 'undefined') return { pct: line, line };
  const E = ENSEMBLE, g = E.gp, z = [(hi - E.mean[0]) / E.sd[0], (lo - E.mean[1]) / E.sd[1]];
  const d2 = g.Xs.map(x => (z[0] - x[0]) * (z[0] - x[0]) + (z[1] - x[1]) * (z[1] - x[1]));
  const near = d2.map((d, i) => [d, i]).sort((a, b) => a[0] - b[0]).slice(0, 3);
  const knn = near.reduce((s, n) => s + E.cylinders[n[1]][2], 0) / 3;
  let acc = 0;
  for (let i = 0; i < g.Xs.length; i++) {
    const k = g.c1 * (g.s0 * g.s0 + z[0] * g.Xs[i][0] + z[1] * g.Xs[i][1]) + g.c2 * Math.exp(-d2[i] / (2 * g.length * g.length));
    acc += g.alpha[i] * k;
  }
  const gp = g.ymean + g.ystd * acc;
  return { pct: (line + gp + knn) / 3, line, gp, knn };
};

RING.parabolic = function (y, i) {
  if (i <= 0 || i >= y.length - 1) return i;
  const a = y[i - 1], b = y[i], c = y[i + 1], d = a - 2 * b + c;
  return d === 0 ? i : i + 0.5 * (a - c) / d;
};

/* knocks: the good knocks of one check, each with .spec (from RING.spec).
   Returns { ok:true, hiHz, loHz, pct, nKnocks, ... } or { ok:false, reason }. */
RING.analyze = function (knocks) {
  const ks = knocks.filter(k => k && k.spec && k.spec.rel);
  if (ks.length < this.MIN_KNOCKS) return { ok: false, reason: 'few', nKnocks: ks.length };
  const { f0, df } = ks[0].spec, m = ks[0].spec.rel.length, use = ks.filter(k => k.spec.rel.length === m && Math.abs(k.spec.df - df) < 1e-9);
  if (use.length < this.MIN_KNOCKS) return { ok: false, reason: 'few', nKnocks: use.length };
  const n = use.length, fAt = i => f0 + i * df;

  const med = new Float32Array(m), col = new Float32Array(n);
  for (let i = 0; i < m; i++) { for (let j = 0; j < n; j++) col[j] = use[j].spec.rel[i]; med[i] = this.med(col); }

  const w = Math.floor(this.BAND_HALF_HZ / df + 1e-9), cands = [];
  for (const p of this.findPeaks(med, Math.floor(this.MIN_SEP_HZ / df), this.PROM_DB)) {
    if (med[p] < this.MODE_MIN_DB) continue;
    let present = 0;
    for (const k of use) {
      let mx = -Infinity;
      for (let i = Math.max(0, p - w); i <= Math.min(m - 1, p + w); i++) if (k.spec.rel[i] > mx) mx = k.spec.rel[i];
      if (mx >= this.MODE_PRESENT_DB) present++;
    }
    if (present >= this.MODE_PRESENT_SHARE * n) cands.push({ hz: fAt(p), db: med[p], idx: p });
  }
  cands.sort((a, b) => b.db - a.db);
  const inMain = cands.filter(c => c.hz >= this.MAIN_BAND[0] && c.hz <= this.MAIN_BAND[1]);
  const rings = inMain.concat(cands.filter(c => !(c.hz >= this.MAIN_BAND[0] && c.hz <= this.MAIN_BAND[1])).slice(0, this.MAX_OTHER)).sort((a, b) => a.hz - b.hz);

  const strong = rings.filter(r => r.db >= this.RING_MIN_DB);
  const loC = strong.filter(r => r.hz >= this.LO_WINDOW[0] && r.hz <= this.LO_WINDOW[1]);
  if (!loC.length) return { ok: false, reason: 'nolow', nKnocks: n, rings: rings.map(r => Math.round(r.hz)) };
  const top = Math.max(...loC.map(r => r.db));
  const lo = loC.filter(r => r.db >= top - this.LO_TIE_DB).sort((a, b) => a.hz - b.hz)[0];
  const hiC = strong.filter(r => r.hz >= this.HI_RATIO[0] * lo.hz && r.hz <= this.HI_RATIO[1] * lo.hz);
  if (!hiC.length) return { ok: false, reason: 'nohigh', nKnocks: n, loHz: lo.hz, rings: rings.map(r => Math.round(r.hz)) };
  const hi = hiC.reduce((a, b) => (b.db > a.db ? b : a));

  const half = Math.min(this.BAND_HALF_HZ, Math.abs(hi.hz - lo.hz) / 2), wh = Math.floor(half / df + 1e-9);
  const pitch = (ring) => {
    const out = [];
    for (const k of use) {
      const y = k.spec.rel; let bi = -1, bv = -Infinity;
      for (let i = Math.max(0, ring.idx - wh); i <= Math.min(m - 1, ring.idx + wh); i++) if (y[i] > bv) { bv = y[i]; bi = i; }
      if (bi >= 0) out.push(fAt(this.parabolic(y, bi)));
    }
    return out;
  };
  const hiAll = pitch(hi), loAll = pitch(lo);
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  const hiHz = mean(hiAll), loHz = mean(loAll);
  const sd = a => { const mu = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - mu) * (v - mu), 0) / Math.max(1, a.length - 1)); };
  const raw = this.predict(hiHz, loHz).pct;
  return { ok: true, hiHz, loHz, hiSd: sd(hiAll), ratio: hiHz / loHz, pct: raw, nKnocks: n, rings: rings.map(r => Math.round(r.hz)),
           inRange: raw >= this.MODEL.fitMin && raw <= this.MODEL.fitMax };
};
