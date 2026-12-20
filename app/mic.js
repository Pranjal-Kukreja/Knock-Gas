/* Microphone engine: listens, detects a knock, captures ~1.3 s and analyses it with dsp.js.
   Same thresholds as the Knock Recorder so live verdicts match the dataset. */
const KNOCK_CFG = { hiDb: -6, loDb: -30, minSnr: 20, trigOver: 14, minRingMs: 100, capSec: 1.3, fmin: 300, fmax: 3000 };

const Mic = {
  ctx: null, stream: null, node: null, fs: 48000, wake: null,
  pre: [], nHist: [], rHist: [], cap: null, armed: false,
  trigDb: -60, noiseDb: -70, cur: -90, hold: -90, holdAt: 0,
  lastPeak: null, lastPeakAt: 0, coolUntil: 0, faintAt: 0,
  onKnock: null, onFaint: null, onCapture: null, demo: false,

  get running() { return !!this.ctx || this.demo; },

  async start() {
    if (new URLSearchParams(location.search).has('demo')) { this.startDemo(); return { ok: true, demo: true }; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      return { ok: false, msg: 'This browser does not allow the microphone here. Open the app over https in Chrome.' };
    try {
      let stream;
      try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 } }); }
      catch (e) { if (e && e.name === 'NotAllowedError') throw e; stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
      const AC = window.AudioContext || window.webkitAudioContext;
      let ctx; try { ctx = new AC({ sampleRate: 48000 }); } catch (e) { ctx = new AC(); }
      if (ctx.state === 'suspended') await ctx.resume();
      this.ctx = ctx; this.stream = stream; this.fs = ctx.sampleRate;
      const src = ctx.createMediaStreamSource(stream);
      const sink = ctx.createGain(); sink.gain.value = 0; sink.connect(ctx.destination);
      let ok = false;
      if (ctx.audioWorklet && window.AudioWorkletNode) {
        try {
          const code = "class P extends AudioWorkletProcessor{constructor(){super();this.b=new Float32Array(1024);this.n=0;}process(i){const c=i[0]&&i[0][0];if(c){for(let k=0;k<c.length;k++){this.b[this.n++]=c[k];if(this.n===1024){this.port.postMessage(this.b.slice(0));this.n=0;}}}return true;}}registerProcessor('knock-tap',P);";
          const url = URL.createObjectURL(new Blob([code], { type: 'application/javascript' }));
          await ctx.audioWorklet.addModule(url);
          const node = new AudioWorkletNode(ctx, 'knock-tap');
          node.port.onmessage = e => this.onBlock(e.data);
          src.connect(node); node.connect(sink); this.node = node; ok = true;
        } catch (e) { ok = false; }
      }
      if (!ok) {
        const node = ctx.createScriptProcessor(1024, 1, 1);
        node.onaudioprocess = e => this.onBlock(new Float32Array(e.inputBuffer.getChannelData(0)));
        src.connect(node); node.connect(sink); this.node = node;
      }
      try { if (navigator.wakeLock) this.wake = await navigator.wakeLock.request('screen'); } catch (e) {}
      this.pre = []; this.nHist = []; this.rHist = []; this.cap = null; this.armed = true;
      return { ok: true };
    } catch (e) {
      this.stop();
      return { ok: false, msg: (e && e.name === 'NotAllowedError') ? 'Microphone permission was refused. Allow it in the browser settings for this site, then try again.' : String(e && e.message || e) };
    }
  },

  stop() {
    try { this.node && this.node.disconnect(); } catch (e) {}
    try { this.stream && this.stream.getTracks().forEach(t => t.stop()); } catch (e) {}
    try { this.ctx && this.ctx.close(); } catch (e) {}
    try { this.wake && this.wake.release(); } catch (e) {}
    clearInterval(this.demoTimer);
    this.ctx = null; this.stream = null; this.node = null; this.cap = null; this.armed = false; this.demo = false; this.wake = null;
  },

  onBlock(b) {
    let pk = 0, ss = 0;
    for (let i = 0; i < b.length; i++) { const a = b[i] < 0 ? -b[i] : b[i]; if (a > pk) pk = a; ss += b[i] * b[i]; }
    const pdb = dB(pk), rdb = dB(Math.sqrt(ss / b.length)), now = performance.now();
    this.cur = pdb; if (pdb >= this.hold || now > this.holdAt) { this.hold = pdb; this.holdAt = now + 1500; }
    if (this.cap) { this.cap.blocks.push(b); this.cap.n += b.length; if (this.cap.n >= this.cap.need) this.finish(); return; }
    this.pre.push(b); if (this.pre.length > 3) this.pre.shift();
    this.nHist.push(pdb); this.rHist.push(rdb);
    if (this.nHist.length > 220) { this.nHist.shift(); this.rHist.shift(); }
    this.noiseDb = median(this.nHist); this.trigDb = Math.max(this.noiseDb + KNOCK_CFG.trigOver, -58);
    const ready = this.armed && this.nHist.length > 40 && now > this.coolUntil;
    if (ready && pdb > this.noiseDb + 8 && pdb <= this.trigDb && now > this.faintAt) {
      this.faintAt = now + 1800; this.onFaint && this.onFaint();
    }
    if (ready && pdb > this.trigDb) {
      const have = this.pre.reduce((a, x) => a + x.length, 0);
      this.cap = { blocks: this.pre.slice(), n: have, need: have + Math.round(KNOCK_CFG.capSec * this.fs), trigDb: this.trigDb, noiseRmsDb: median(this.rHist) };
      this.pre = [];
      this.onCapture && this.onCapture();
    }
  },

  finish() {
    const cap = this.cap; this.cap = null;
    const x = new Float32Array(cap.n); let o = 0; for (const b of cap.blocks) { x.set(b, o); o += b.length; }
    const r = analyzeKnock(x, this.fs, { trigLin: Math.pow(10, cap.trigDb / 20), noiseRmsDb: cap.noiseRmsDb }, KNOCK_CFG);
    r.env = envelope(x, r.onset, this.fs);
    if (r.verdict === 'good') { r.clip = x; r.clipFs = this.fs; }   // raw knock, kept in memory only; sent only if the user ticked 'share' for this cylinder
    if (r.verdict === 'good' && typeof RING !== 'undefined') { try { r.spec = RING.spec(x, this.fs, r.onset); } catch (e) { r.spec = null; } }   // for the ring model; kept in memory only
    const now = performance.now();
    this.lastPeak = r.peakDb; this.lastPeakAt = now; this.coolUntil = now + 400; this.faintAt = now + 1800;
    this.nHist = this.nHist.slice(-60); this.rHist = this.rHist.slice(-60);
    this.onKnock && this.onKnock(r);
  },

  /* Demo mode (?demo=1): synthesises knocks and runs them through the real analysis, for trying the app
     without a cylinder. Every result made this way is marked as demo data. */
  startDemo() {
    this.demo = true; this.fs = 48000; this.armed = true; this.nHist = []; this.rHist = [];
    let t = 0;
    this.demoTimer = setInterval(() => {
      if (!this.armed) return;
      t++;
      const n = 1024, b = new Float32Array(n);
      for (let i = 0; i < n; i++) b[i] = (Math.random() - 0.5) * 0.002;
      this.onBlock(b);
      if (t % 70 === 0 && !this.cap) this.demoKnock();
    }, 21);
  },
  demoSpot: 5, demoFill: 0.3,
  demoKnock() {
    const fs = this.fs, N = Math.round(1.36 * fs), x = new Float32Array(N), on = Math.round(0.064 * fs);
    const h = (5 - this.demoSpot) / 4;              // 0 base .. 1 top
    const wet = h < this.demoFill;
    // demo model: the rings ring lower as the cylinder fills, following the ring model of ring.js (level % = a + b x higher-ring pitch);
    // the lower ring sits about 1.3 times lower. Wet spots damp faster.
    const hiHz = (RING.MODEL.intercept - 100 * this.demoFill) / -RING.MODEL.slope, jit = 1 + (Math.random() - 0.5) * 0.004;
    const f2 = hiHz * jit, f = Math.max(615, Math.min(855, hiHz / 1.3)) * jit, tau = wet ? 0.09 : 0.18;
    const amp = 0.12 + Math.random() * 0.12;
    for (let i = 0; i < N; i++) {
      const tt = (i - on) / fs; let v = (Math.random() - 0.5) * 0.002;
      if (tt >= 0) v += amp * Math.exp(-tt / tau) * (Math.sin(2 * Math.PI * f * tt) + 0.6 * Math.sin(2 * Math.PI * f2 * tt)) + (tt < 0.002 ? (Math.random() - 0.5) * amp : 0);
      x[i] = v;
    }
    const noiseRmsDb = dB(0.002 / Math.sqrt(12));
    const r = analyzeKnock(x, fs, { trigLin: amp * 0.1, noiseRmsDb }, KNOCK_CFG);
    r.env = envelope(x, r.onset, fs); r.demo = true;
    if (r.verdict === 'good') { try { r.spec = RING.spec(x, fs, r.onset); } catch (e) { r.spec = null; } }
    this.cur = r.peakDb; this.hold = r.peakDb; this.holdAt = performance.now() + 1500;
    this.lastPeak = r.peakDb; this.lastPeakAt = performance.now();
    this.onCapture && this.onCapture();
    setTimeout(() => this.onKnock && this.onKnock(r), 300);
  }
};

/* 12-point loudness envelope of the ring, used to draw that spot's slice of the result waveform. */
function envelope(x, on, fs) {
  const len = Math.round(0.6 * fs), step = Math.floor(len / 12), out = [];
  for (let k = 0; k < 12; k++) {
    let m = 0; const s = on + k * step;
    for (let i = s; i < Math.min(x.length, s + step); i++) { const a = Math.abs(x[i]); if (a > m) m = a; }
    out.push(m);
  }
  const mx = Math.max(...out, 1e-9);
  return out.map(v => v / mx);
}
