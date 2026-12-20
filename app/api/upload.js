/* Receives the knock recordings of a cylinder that the user chose to share (opt-in checkbox on the Add cylinder screen)
   and commits them to the data/ folder of the public Knock-Gas repository, on the branch DATA_BRANCH.

   Needs these settings in Vercel (Project -> Settings -> Environment Variables):
     GITHUB_TOKEN   a fine-grained personal access token with "Contents: read and write" on the repository only
     GITHUB_REPO    optional, default Pranjal-Kukreja/Knock-Gas
     DATA_BRANCH    optional, default user-data (created from main on the first upload)
   Without GITHUB_TOKEN the function answers 503 and the app keeps everything on the phone.

   What it stores per upload: the WAV clips of the good knocks, the spot number of each, the cylinder size, the tare weight and the weight on the scale if the user
   typed them, the app's own estimate and the time of the check. It does not store the cylinder's name, the user, the location or the IP address.
   Anything sent here is public, because the repository is public. */
const OWNER_REPO = process.env.GITHUB_REPO || 'Pranjal-Kukreja/Knock-Gas';
const BRANCH = process.env.DATA_BRANCH || 'user-data';
const ORIGINS = ['https://knock-gas-app.vercel.app'];
const MAX_CLIPS = 8, MAX_B64 = 260000, MAX_BODY_CLIPS_B64 = 1800000;

const bad = (res, code, msg) => res.status(code).json({ ok: false, error: msg });
const isId = s => typeof s === 'string' && /^[a-z0-9]{4,12}$/.test(s);
const num = (v, lo, hi) => typeof v === 'number' && isFinite(v) && v >= lo && v <= hi;

function checkWav(b64, fs) {
  const buf = Buffer.from(b64, 'base64');
  if (buf.length < 1000 || buf.length > fs * 3 * 2 + 64) return null;
  if (buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') return null;
  return buf;
}

async function gh(path, method, body) {
  const r = await fetch('https://api.github.com/repos/' + OWNER_REPO + path, {
    method, headers: { Authorization: 'Bearer ' + process.env.GITHUB_TOKEN, Accept: 'application/vnd.github+json', 'Content-Type': 'application/json', 'User-Agent': 'knock-gas-app' },
    body: body ? JSON.stringify(body) : undefined
  });
  const text = await r.text();
  let j = null; try { j = JSON.parse(text); } catch (e) {}
  if (!r.ok) { const e = new Error('GitHub ' + r.status + ' ' + path); e.status = r.status; e.body = j; throw e; }
  return j;
}

async function branchHead() {
  try { return (await gh('/git/ref/heads/' + BRANCH, 'GET')).object.sha; }
  catch (e) {
    if (e.status !== 404) throw e;
    const main = (await gh('/git/ref/heads/main', 'GET')).object.sha;
    await gh('/git/refs', 'POST', { ref: 'refs/heads/' + BRANCH, sha: main });
    return main;
  }
}

async function commitFiles(files, message) {
  const blobs = [];
  for (const f of files) blobs.push({ path: f.path, mode: '100644', type: 'blob', sha: (await gh('/git/blobs', 'POST', { content: f.content.toString('base64'), encoding: 'base64' })).sha });
  for (let attempt = 0; attempt < 3; attempt++) {
    const head = await branchHead();
    const base = (await gh('/git/commits/' + head, 'GET')).tree.sha;
    const tree = await gh('/git/trees', 'POST', { base_tree: base, tree: blobs });
    const commit = await gh('/git/commits', 'POST', { message, tree: tree.sha, parents: [head] });
    try { await gh('/git/refs/heads/' + BRANCH, 'PATCH', { sha: commit.sha, force: false }); return commit.sha; }
    catch (e) { if (e.status !== 422 || attempt === 2) throw e; }          // someone else committed in between: try again on the new head
  }
}

module.exports = async (req, res) => {
  const origin = req.headers.origin;
  if (origin && !ORIGINS.includes(origin)) return bad(res, 403, 'origin');
  if (req.method === 'OPTIONS') return res.status(204).end();
  if (req.method !== 'POST') return bad(res, 405, 'POST only');
  if (!process.env.GITHUB_TOKEN) return bad(res, 503, 'sharing is not set up yet');
  const b = req.body;
  if (!b || typeof b !== 'object') return bad(res, 400, 'bad body');
  if (b.consent !== true) return bad(res, 400, 'no consent');
  if (!isId(b.cyl) || !Number.isInteger(b.check) || b.check < 0 || b.check > 999 || !Number.isInteger(b.part) || b.part < 0 || b.part > 20) return bad(res, 400, 'bad ids');
  if (!Array.isArray(b.clips) || b.clips.length < 1 || b.clips.length > MAX_CLIPS) return bad(res, 400, 'bad clips');
  if (!num(b.sizeKg, 1, 60)) return bad(res, 400, 'bad size');
  if (b.tareKg != null && !num(b.tareKg, 2, 40)) return bad(res, 400, 'bad tare');
  if (b.weightKg != null && !num(b.weightKg, 2, 80)) return bad(res, 400, 'bad weight');
  let total = 0; const files = []; const spots = [];
  for (let i = 0; i < b.clips.length; i++) {
    const c = b.clips[i];
    if (!c || !Number.isInteger(c.spot) || c.spot < 1 || c.spot > 5 || !Number.isInteger(c.fs) || c.fs < 8000 || c.fs > 96000 || typeof c.wav !== 'string' || c.wav.length > MAX_B64) return bad(res, 400, 'bad clip');
    total += c.wav.length; if (total > MAX_BODY_CLIPS_B64) return bad(res, 413, 'too large');
    const buf = checkWav(c.wav, c.fs); if (!buf) return bad(res, 400, 'not a wav');
    const name = `knock_p${b.part}_${String(i + 1).padStart(2, '0')}_spot-${c.spot}.wav`;
    files.push({ path: `data/${b.cyl}/check-${String(b.check).padStart(3, '0')}/audio/${name}`, content: buf }); spots.push({ file: name, spot: c.spot, sample_rate: c.fs });
  }
  const meta = { cylinder: b.cyl, check: b.check, part: b.part, checked_at: String(b.at || '').slice(0, 30), cylinder_size_kg: b.sizeKg, tare_kg: b.tareKg == null ? null : b.tareKg, weight_on_scale_kg: b.weightKg == null ? null : b.weightKg,
    app_estimate_kg: num(b.estKg, 0, 60) ? b.estKg : null, app_estimate_basis: String(b.basis || '').slice(0, 20), app_version: String(b.app || '').slice(0, 12), knocks: spots,
    note: 'Shared by the user with the opt-in checkbox. The true gas level is not known unless tare and a weighing are added later.' };
  files.push({ path: `data/${b.cyl}/check-${String(b.check).padStart(3, '0')}/meta_p${b.part}.json`, content: Buffer.from(JSON.stringify(meta, null, 2)) });
  try {
    const sha = await commitFiles(files, `Shared knocks: cylinder ${b.cyl}, check ${b.check}, part ${b.part} (${b.clips.length} clips)`);
    return res.status(200).json({ ok: true, saved: b.clips.length, commit: sha });
  } catch (e) {
    console.error('upload failed', e.status, e.message);
    return bad(res, 502, 'could not save');
  }
};
