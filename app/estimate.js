/* Level estimate and run-out forecast.

   Main estimate = the RING MODEL (ring.js), fitted on the knock dataset: the fuller the cylinder, the lower
   its two main rings ring. The pitches of the two rings, averaged over the good knocks of a check, go into an
   ensemble (a straight line on the higher ring, a Gaussian process and the 3 nearest dataset cylinders, averaged)
   that gives the level. On cylinders it had never seen it was off by about 9 to 10 points of a full
   cylinder (about 1.4 kg); it was fitted on cylinders 12-80 % full, so outside that range the app says so
   and lowers its confidence.

   If the ring model cannot run (too few clean knocks, or the two rings are not found), the app falls back to
   the older estimate: the cylinder's own BASELINE pitch from a check done when it was full, blended with a
   usage estimate from the delivery date. Those constants (pitch span 5 %, etc.) are provisional and are not
   validated on the dataset. The result is shown as a coarse band with a confidence, never as an exact
   percentage. */
const EST = {
  FULL_KG: 14.2,
  PITCH_SPAN: 0.05,        // relative pitch rise from full to empty (provisional, from the dataset's light vs heavy cylinders)
  DEFAULT_KG_PER_DAY: 0.47, // a 14.2 kg cylinder lasting ~30 days in a typical home
  MIN_KG_PER_DAY: 0.15, MAX_KG_PER_DAY: 1.5,
  PITCH_WEIGHT: 0.6,       // share of the pitch estimate when a baseline exists
  DELIVERY_DAYS: 4,        // rebook this many days before the likely run-out
  SPOT_HEIGHTS: { 1: 0.9, 2: 0.7, 3: 0.5, 4: 0.3, 5: 0.1 } // spot -> share of the cylinder's height
};

const DAY = 86400000;
function daysBetween(a, b) { return (new Date(b) - new Date(a)) / DAY; }
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

/* Main ring of a check: for each good knock take, among its 3 strongest peaks, the one closest to the
   reference (baseline) pitch; with no reference, the most common strongest peak. Median over knocks. */
function checkPitch(knocks, refHz) {
  const good = knocks.filter(k => k.verdict === 'good');
  if (!good.length) return NaN;
  let ref = refHz;
  if (!Number.isFinite(ref)) ref = median(good.map(k => k.f1));
  const picks = good.map(k => {
    const c = [k.f1, k.f2, k.f3].filter(isFinite);
    let best = NaN, bd = Infinity;
    for (const f of c) { const d = Math.abs(f - ref) / ref; if (d < bd) { bd = d; best = f; } }
    return bd < 0.12 ? best : NaN;
  }).filter(isFinite);
  return picks.length ? median(picks) : NaN;
}

function usageRate(cyl) {
  const pts = (cyl.checks || []).filter(c => isFinite(c.kg)).map(c => ({ d: daysBetween(cyl.delivered, c.at), kg: c.kg }));
  pts.unshift({ d: 0, kg: cyl.fullKg || EST.FULL_KG });
  if (pts.length < 2 || pts[pts.length - 1].d < 2) return { rate: EST.DEFAULT_KG_PER_DAY * (cyl.fullKg || EST.FULL_KG) / EST.FULL_KG, learned: false };
  const f = linfit(pts.map(p => p.d), pts.map(p => p.kg));
  const r = -f.slope;
  if (!isFinite(r)) return { rate: EST.DEFAULT_KG_PER_DAY, learned: false };
  return { rate: clamp(r, EST.MIN_KG_PER_DAY, EST.MAX_KG_PER_DAY), learned: true };
}

function fmtErrKg(points, fullKg) { return (Math.round(points / 100 * fullKg * 10) / 10).toString(); }

function bandOf(frac) {
  if (frac >= 0.7) return { word: 'Full', key: 'full' };
  if (frac >= 0.4) return { word: 'Half', key: 'half' };
  if (frac >= 0.15) return { word: 'Low', key: 'low' };
  return { word: 'Almost empty', key: 'empty' };
}

function nearestSpot(frac) {
  let best = 5, bd = 9;
  for (const s of [1, 2, 3, 4, 5]) { const d = Math.abs(EST.SPOT_HEIGHTS[s] - frac); if (d < bd) { bd = d; best = s; } }
  return best;
}

/* knocks: all knocks of this check (each with .spot). Returns the result shown on screen. */
function estimateCheck(cyl, knocks, now) {
  now = now || new Date().toISOString();
  const fullKg = cyl.fullKg || EST.FULL_KG;
  const good = knocks.filter(k => k.verdict === 'good');
  const cleanSpots = new Set(good.map(k => k.spot)).size;
  const hz = checkPitch(knocks, cyl.baselineHz);
  const isBaseline = !Number.isFinite(cyl.baselineHz) && cyl.fullNow;

  const { rate } = usageRate(cyl);
  const days = Math.max(0, daysBetween(cyl.delivered, now));
  const fUse = clamp(1 - days * rate / fullKg, 0, 1);

  let fPitch = NaN;
  if (Number.isFinite(cyl.baselineHz) && isFinite(hz)) fPitch = clamp(1 - ((hz - cyl.baselineHz) / cyl.baselineHz) / EST.PITCH_SPAN, 0, 1);

  // the ring model (ring.js): absolute level from the higher ring's pitch
  // (built on 14.2 kg cylinders only: other sizes ring differently, so they use the older estimate)
  const sizeOk = Math.abs(fullKg - EST.FULL_KG) < 0.05;
  const ring = (typeof RING !== 'undefined' && sizeOk) ? RING.analyze(good) : { ok: false, reason: sizeOk ? 'none' : 'size' };

  let frac, basis;
  if (isBaseline) { frac = 1; basis = 'baseline'; }
  else if (ring.ok) { frac = clamp(ring.pct / 100, 0, 1); basis = 'ring model'; }
  else if (isFinite(fPitch)) { frac = EST.PITCH_WEIGHT * fPitch + (1 - EST.PITCH_WEIGHT) * fUse; basis = 'pitch+usage'; }
  else { frac = fUse; basis = 'usage'; }

  let conf;
  if (basis === 'baseline') conf = cleanSpots >= 4 ? 'High' : 'Medium';
  else if (basis === 'ring model') conf = (ring.inRange && cleanSpots >= 4 && good.length >= 12) ? 'Medium' : 'Low';
  else if (basis === 'pitch+usage') conf = (cleanSpots >= 4 && Math.abs(fPitch - fUse) < 0.2) ? 'High' : (cleanSpots >= 3 ? 'Medium' : 'Low');
  else conf = 'Low';

  // ring model: +-15 points covers about 3 in 4 cylinders it had never seen, +-20 points about 9 in 10
  const spread = basis === 'ring model' ? { Medium: 0.15, Low: 0.2 }[conf] : { High: 0.08, Medium: 0.13, Low: 0.2 }[conf];
  const kgLo = Math.max(0, Math.round((frac - spread) * fullKg)), kgHi = Math.min(Math.round(fullKg), Math.round((frac + spread) * fullKg));
  const band = bandOf(frac);
  let ringWhy = '';
  if (ring.ok) {
    ringWhy = `Higher ring at ${Math.round(ring.hiHz)} Hz: fuller cylinders ring lower. Typical miss about ${RING.MODEL.typicalErrorPts} points (${fmtErrKg(RING.MODEL.typicalErrorPts, fullKg)} kg); the range shown covers about 3 in 4 cylinders.`;
    if (!ring.inRange) ringWhy += ` This is outside the ${RING.MODEL.fitMin}\u2013${RING.MODEL.fitMax} % range the model was built on, so treat it as a hint.`;
  }
  const sizeNote = ring.reason === 'size' ? ' The ring model was built on 14.2 kg cylinders, so it is not used for this size.' : '';
  const why = {
    'baseline': 'First check of a full cylinder. Saved as this cylinder\u2019s baseline ring.',
    'ring model': ringWhy,
    'pitch+usage': 'Ring pitch compared with this cylinder\u2019s full baseline, plus days since delivery.' + sizeNote,
    'usage': (Number.isFinite(cyl.baselineHz) ? 'Too few clean knocks to compare the ring, so this is from days since delivery.' : 'No full baseline for this cylinder yet, so this is mostly from days since delivery.') + sizeNote
  }[basis];

  return {
    at: now, frac, kg: frac * fullKg, kgLo, kgHi, band: band.word, bandKey: band.key, conf, basis, why,
    hz, fPitch, fUse, cleanSpots, goodKnocks: good.length, spot: nearestSpot(frac),
    ringHz: ring.ok ? ring.hiHz : NaN, ringLoHz: ring.ok ? ring.loHz : NaN, ringPct: ring.ok ? ring.pct : NaN, ringInRange: !!ring.ok && ring.inRange,
    demo: knocks.some(k => k.demo)
  };
}

function forecast(cyl, now) {
  now = now || new Date().toISOString();
  const last = (cyl.checks || [])[cyl.checks.length - 1];
  if (!last) return null;
  const { rate, learned } = usageRate(cyl);
  const kgNow = Math.max(0, last.kg - rate * Math.max(0, daysBetween(last.at, now)));
  const daysLeft = kgNow / rate;
  const lo = Math.max(0, (last.kgLo / rate) - daysBetween(last.at, now));
  const hi = Math.max(lo, (last.kgHi / rate) - daysBetween(last.at, now));
  const t = new Date(now).getTime();
  const runLo = new Date(t + lo * DAY), runHi = new Date(t + hi * DAY);
  let rebook = new Date(runLo.getTime() - EST.DELIVERY_DAYS * DAY);
  if (rebook < new Date(t)) rebook = new Date(t);
  return { rate, learned, kgNow, daysLeft, runLo, runHi, rebook, urgent: lo <= EST.DELIVERY_DAYS + 1 };
}
