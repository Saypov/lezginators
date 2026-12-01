// Lezginators — pose analysis maths (pure functions, no DOM).
// Landmarks: MediaPipe Pose, 33 points {x,y,z,visibility}, x/y normalised to the frame.
// "Left"/"right" are the dancer's own left/right.

export const FEATS = [
  { k: 'lElb', n: 'Left elbow', w: 1.2 },
  { k: 'rElb', n: 'Right elbow', w: 1.2 },
  { k: 'lArm', n: 'Left arm height', w: 1.2 },
  { k: 'rArm', n: 'Right arm height', w: 1.2 },
  { k: 'lKnee', n: 'Left knee', w: 0.8 },
  { k: 'rKnee', n: 'Right knee', w: 0.8 },
  { k: 'lean', n: 'Torso lean', w: 1.0 },
  { k: 'head', n: 'Head lift', w: 0.6 },
];
const IDX = Object.fromEntries(FEATS.map((f, i) => [f.k, i]));
const MIRROR = [1, 0, 3, 2, 5, 4, 6, 7]; // swap left/right
const VIS = 0.5;

const P = { nose: 0, lSh: 11, rSh: 12, lEl: 13, rEl: 14, lWr: 15, rWr: 16, lHip: 23, rHip: 24, lKn: 25, rKn: 26, lAn: 27, rAn: 28 };

function pt(lm, i, asp) { const p = lm[i]; return p ? { x: p.x * asp, y: p.y, v: p.visibility ?? 1 } : null; }
function ang(a, b, c) { // angle ABC in degrees
  const v1x = a.x - b.x, v1y = a.y - b.y, v2x = c.x - b.x, v2y = c.y - b.y;
  const d = Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y);
  if (!d) return NaN;
  return Math.acos(Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / d))) * 180 / Math.PI;
}
const ok = (...ps) => ps.every(p => p && p.v >= VIS);

// One frame → feature vector (degrees). NaN where landmarks aren't visible.
export function feats(lm, asp = 1) {
  if (!lm || lm.length < 29) return FEATS.map(() => NaN);
  const g = i => pt(lm, i, asp);
  const lSh = g(P.lSh), rSh = g(P.rSh), lEl = g(P.lEl), rEl = g(P.rEl), lWr = g(P.lWr), rWr = g(P.rWr);
  const lHip = g(P.lHip), rHip = g(P.rHip), lKn = g(P.lKn), rKn = g(P.rKn), lAn = g(P.lAn), rAn = g(P.rAn), nose = g(P.nose);
  const f = FEATS.map(() => NaN);
  if (ok(lSh, lEl, lWr)) f[IDX.lElb] = ang(lSh, lEl, lWr);
  if (ok(rSh, rEl, rWr)) f[IDX.rElb] = ang(rSh, rEl, rWr);
  if (ok(lHip, lSh, lEl)) f[IDX.lArm] = ang(lHip, lSh, lEl); // 0 = arm down, 90 = out at shoulder height, 180 = straight up
  if (ok(rHip, rSh, rEl)) f[IDX.rArm] = ang(rHip, rSh, rEl);
  if (ok(lHip, lKn, lAn)) f[IDX.lKnee] = ang(lHip, lKn, lAn);
  if (ok(rHip, rKn, rAn)) f[IDX.rKnee] = ang(rHip, rKn, rAn);
  if (ok(lSh, rSh, lHip, rHip)) {
    const ms = { x: (lSh.x + rSh.x) / 2, y: (lSh.y + rSh.y) / 2 }, mh = { x: (lHip.x + rHip.x) / 2, y: (lHip.y + rHip.y) / 2 };
    f[IDX.lean] = Math.atan2(ms.x - mh.x, mh.y - ms.y) * 180 / Math.PI; // signed, 0 = upright
    if (ok(nose)) {
      const sw = Math.hypot(lSh.x - rSh.x, lSh.y - rSh.y) || 1e-6;
      f[IDX.head] = Math.atan2(ms.y - nose.y, sw) * 180 / Math.PI; // higher = head up / chin lifted
    }
  }
  return f;
}

export const mirror = f => MIRROR.map(i => (i === IDX.lean ? -f[i] : f[i]));

// Resample a sequence of vectors to n frames (nearest neighbour).
export function resample(seq, n) {
  if (seq.length <= n) return seq.slice();
  const out = [];
  for (let i = 0; i < n; i++) out.push(seq[Math.round(i * (seq.length - 1) / (n - 1))]);
  return out;
}

function frameCost(a, b) {
  let s = 0, w = 0;
  for (let i = 0; i < FEATS.length; i++) {
    if (Number.isNaN(a[i]) || Number.isNaN(b[i])) continue;
    s += FEATS[i].w * Math.abs(a[i] - b[i]); w += FEATS[i].w;
  }
  return w ? s / w : 60; // nothing comparable: heavy penalty
}

// Dynamic time warping: aligns two sequences that may differ in speed.
export function dtw(A, B) {
  const n = A.length, m = B.length, INF = 1e18;
  const D = Array.from({ length: n + 1 }, () => new Float64Array(m + 1).fill(INF));
  D[0][0] = 0;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) {
    D[i][j] = frameCost(A[i - 1], B[j - 1]) + Math.min(D[i - 1][j], D[i][j - 1], D[i - 1][j - 1]);
  }
  const path = []; let i = n, j = m;
  while (i > 0 && j > 0) {
    path.push([i - 1, j - 1]);
    const a = D[i - 1][j - 1], b = D[i - 1][j], c = D[i][j - 1];
    if (a <= b && a <= c) { i--; j--; } else if (b <= c) i--; else j--;
  }
  path.reverse();
  return { cost: D[n][m] / path.length, path };
}

const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
export const featScore = err => Math.round(clamp(100 - 2 * err, 0, 100));

// Trim leading/trailing frames without a usable pose.
function validRange(seq) {
  const good = f => f.filter(x => !Number.isNaN(x)).length >= 4;
  let s = 0, e = seq.length - 1;
  while (s < e && !good(seq[s])) s++;
  while (e > s && !good(seq[e])) e--;
  return [s, e];
}

// Compare a user's sequence to a reference sequence.
// user/ref: { f: [[...feats]], fps }  → scores, tips with timestamps, tempo.
export function compare(user, ref, opts = {}) {
  const N = opts.n || 120;
  const [us, ue] = validRange(user.f), [rs, re] = validRange(ref.f);
  const U0 = user.f.slice(us, ue + 1), R0 = ref.f.slice(rs, re + 1);
  if (U0.length < 3 || R0.length < 3) return { error: 'Not enough of your body was visible to compare. Film your whole body, head to feet.' };
  const uIdx = resampleIdx(U0.length, N), rIdx = resampleIdx(R0.length, N);
  const U = uIdx.map(i => U0[i]), R = rIdx.map(i => R0[i]);
  const tryOne = UU => ({ UU, ...dtw(UU, R) });
  const a = tryOne(U), b = tryOne(U.map(mirror));
  const best = b.cost < a.cost * 0.85 ? { ...b, mirrored: true } : { ...a, mirrored: false };
  const per = FEATS.map((F, k) => {
    let sum = 0, abs = 0, c = 0, worst = -1, worstI = 0;
    for (const [i, j] of best.path) {
      const d = best.UU[i][k] - R[j][k];
      if (Number.isNaN(d)) continue;
      sum += d; abs += Math.abs(d); c++;
      if (Math.abs(d) > worst) { worst = Math.abs(d); worstI = i; }
    }
    if (!c) return { k: F.k, n: F.n, w: F.w, err: NaN, bias: NaN, score: null };
    const err = abs / c;
    const tSec = (us + uIdx[worstI]) / user.fps;
    return { k: F.k, n: F.n, w: F.w, err, bias: sum / c, score: featScore(err), worst, t: tSec };
  });
  const scored = per.filter(p => p.score !== null);
  const overall = scored.length ? Math.round(scored.reduce((s, p) => s + p.score * p.w, 0) / scored.reduce((s, p) => s + p.w, 0)) : 0;
  const uDur = U0.length / user.fps, rDur = R0.length / ref.fps;
  const ratio = uDur / rDur;
  const tips = per.filter(p => p.score !== null && p.err > 8)
    .sort((x, y) => (y.err * y.w) - (x.err * x.w)).slice(0, 3)
    .map(p => ({ k: p.k, t: p.t, text: tipText(p, best.mirrored) }));
  let tempo = null;
  if (ratio > 1.15) tempo = `About ${Math.round((ratio - 1) * 100)}% slower than the reference.`;
  else if (ratio < 0.87) tempo = `About ${Math.round((1 - ratio) * 100)}% faster than the reference.`;
  return { overall, per, tips, mirrored: best.mirrored, ratio, tempo, uDur, rDur };
}

function resampleIdx(len, n) {
  if (len <= n) return Array.from({ length: len }, (_, i) => i);
  return Array.from({ length: n }, (_, i) => Math.round(i * (len - 1) / (n - 1)));
}

function tipText(p, mirrored) {
  // When mirrored, the user's left matches the reference's right; the bias is
  // computed on the mirrored vector, so name the side the user actually used.
  let side = p.k[0] === 'l' ? 'left' : p.k[0] === 'r' ? 'right' : '';
  if (mirrored && side) side = side === 'left' ? 'right' : 'left';
  const d = Math.round(Math.abs(p.bias)), e = Math.round(p.err);
  const by = d >= 5 ? ` (about ${d}° off)` : ` (varies by ~${e}°)`;
  switch (p.k[0] === 'l' || p.k[0] === 'r' ? p.k.slice(1) : p.k) {
    case 'Elb': return p.bias < -5 ? `Straighten your ${side} arm more: the elbow is too bent${by}.` : p.bias > 5 ? `Bend your ${side} elbow more${by}.` : `Your ${side} elbow shape doesn't match the reference consistently${by}.`;
    case 'Arm': return p.bias < -5 ? `Raise your ${side} arm higher${by}.` : p.bias > 5 ? `Lower your ${side} arm${by}.` : `Your ${side} arm height isn't steady${by}.`;
    case 'Knee': return p.bias < -5 ? `Your ${side} knee is more bent than the reference${by}.` : p.bias > 5 ? `Lift/bend your ${side} knee more${by}.` : `Your ${side} leg action doesn't match the reference${by}.`;
    case 'lean': return `Keep your torso as upright as the reference${by}.`;
    case 'head': return p.bias < -5 ? `Lift your chin and head more: proud posture${by}.` : `Your head position differs from the reference${by}.`;
  }
  return `${p.n}${by}.`;
}

// Rule-based checks for lezginka posture when there's no reference.
export function ruleChecks(seq) {
  const fr = seq.filter(f => f.filter(x => !Number.isNaN(x)).length >= 4);
  if (fr.length < 3) return { error: 'Not enough of your body was visible. Film your whole body, head to feet.' };
  const pct = (arr, pred) => { const v = arr.filter(x => x !== null); return v.length ? Math.round(100 * v.filter(pred).length / v.length) : null; };
  const g = (f, k) => f[IDX[k]];
  const lean = fr.map(f => Number.isNaN(g(f, 'lean')) ? null : Math.abs(g(f, 'lean')));
  const head = fr.map(f => Number.isNaN(g(f, 'head')) ? null : g(f, 'head'));
  const raised = [];
  const classic = [];
  for (const f of fr) {
    for (const s of ['l', 'r']) { const a = g(f, s + 'Arm'); if (!Number.isNaN(a) && a > 45) raised.push(a); }
    const la = g(f, 'lArm'), ra = g(f, 'rArm'), le = g(f, 'lElb'), re = g(f, 'rElb');
    if ([la, ra, le, re].some(Number.isNaN)) continue;
    if (la > 50 && ra > 50) classic.push((le > 150 && re < 125) || (re > 150 && le < 125));
  }
  const checks = [
    { k: 'upright', n: 'Torso upright', hint: 'Keep your back straight and chest proud, no leaning.', pct: pct(lean, x => x < 10) },
    { k: 'head', n: 'Head up', hint: 'Chin lifted, eyes forward: proud bearing.', pct: pct(head, x => x >= 18) },
    { k: 'armh', n: 'Arms at shoulder height', hint: 'When your arms are up, keep them level with the shoulders.', pct: raised.length ? pct(raised, x => x >= 70 && x <= 115) : null },
    { k: 'classic', n: 'Classic arms (one out straight, one bent)', hint: 'One arm extended straight to the side, the other bent in front of the chest.', pct: classic.length ? pct(classic, x => x) : null },
  ];
  const sc = checks.filter(c => c.pct !== null);
  return { checks, overall: sc.length ? Math.round(sc.reduce((s, c) => s + c.pct, 0) / sc.length) : 0 };
}

// Steps per minute from ankle heights (y grows downwards). ankles: [[lY,rY,visL,visR]]
export function tempo(ankles, fps) {
  if (ankles.length < fps * 2) return null;
  let steps = 0;
  for (const side of [0, 1]) {
    const raw = ankles.map(a => (a[2 + side] >= VIS ? a[side] : NaN));
    // fill gaps, smooth over ~3 frames
    let last = raw.find(x => !Number.isNaN(x)); if (last === undefined) continue;
    const y = raw.map(x => (Number.isNaN(x) ? last : (last = x)));
    const s = y.map((_, i) => { let t = 0, c = 0; for (let k = -1; k <= 1; k++) { const v = y[i + k]; if (v !== undefined) { t += v; c++; } } return t / c; });
    const sorted = [...s].sort((a, b) => a - b);
    const range = sorted[Math.floor(sorted.length * 0.95)] - sorted[Math.floor(sorted.length * 0.05)];
    if (range < 0.01) continue;
    const thr = range * 0.35;
    // count lifts: local minima of y that rise at least thr above the surrounding floor
    let floor = s[0], lifted = false, peak = s[0];
    for (const v of s) {
      if (!lifted) { if (v > floor) floor = v; if (floor - v > thr) { lifted = true; peak = v; } }
      else { if (v < peak) peak = v; if (v - peak > thr) { steps++; lifted = false; floor = v; } }
    }
  }
  const mins = ankles.length / fps / 60;
  return steps ? Math.round(steps / mins) : 0;
}
