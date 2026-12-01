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
  { k: 'lHip', n: 'Left knee lift', w: 0.8 },
  { k: 'rHip', n: 'Right knee lift', w: 0.8 },
  { k: 'lFoot', n: 'Left toes', w: 0.6 },
  { k: 'rFoot', n: 'Right toes', w: 0.6 },
];
// Body-part groups the user can focus on, and presets.
export const GROUPS = [
  { k: 'larm', n: 'Left arm', f: ['lElb', 'lArm'] },
  { k: 'rarm', n: 'Right arm', f: ['rElb', 'rArm'] },
  { k: 'lleg', n: 'Left leg', f: ['lKnee', 'lHip', 'lFoot'] },
  { k: 'rleg', n: 'Right leg', f: ['rKnee', 'rHip', 'rFoot'] },
  { k: 'torso', n: 'Torso', f: ['lean'] },
  { k: 'head', n: 'Head', f: ['head'] },
];
export const PRESETS = {
  all: { n: 'Whole body', g: ['larm', 'rarm', 'lleg', 'rleg', 'torso', 'head'] },
  legs: { n: 'Legs & feet', g: ['lleg', 'rleg', 'torso'] },
  arms: { n: 'Arms', g: ['larm', 'rarm', 'torso', 'head'] },
};
// Feature keys scored for a move's focus ({focus, parts}).
export function focusKeys(move) {
  const g = move?.focus === 'custom' ? (move.parts?.length ? move.parts : PRESETS.all.g) : (PRESETS[move?.focus] || PRESETS.all).g;
  return new Set(GROUPS.filter(x => g.includes(x.k)).flatMap(x => x.f));
}
export function guessFocus(name = '') {
  const s = name.toLowerCase();
  if (/arm|hand|рук/.test(s)) return 'arms';
  if (/step|toe|foot|feet|leg|knee|шаг|ног|носк/.test(s)) return 'legs';
  return 'all';
}
const IDX = Object.fromEntries(FEATS.map((f, i) => [f.k, i]));
const MIRROR = [1, 0, 3, 2, 5, 4, 6, 7, 9, 8, 11, 10]; // swap left/right
const VIS = 0.5;

const P = { nose: 0, lSh: 11, rSh: 12, lEl: 13, rEl: 14, lWr: 15, rWr: 16, lHip: 23, rHip: 24, lKn: 25, rKn: 26, lAn: 27, rAn: 28, lHeel: 29, rHeel: 30, lToe: 31, rToe: 32 };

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
  if (!lm || lm.length < 33) return FEATS.map(() => NaN);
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
  // Knee lift: knee height relative to the hips, as % of torso length (from the front an angle barely changes).
  if (ok(lSh, rSh, lHip, rHip)) {
    const hy = (lHip.y + rHip.y) / 2, tl = Math.hypot((lSh.x + rSh.x - lHip.x - rHip.x) / 2, (lSh.y + rSh.y - lHip.y - rHip.y) / 2) || 1;
    if (ok(lKn)) f[IDX.lHip] = 100 * (hy - lKn.y) / tl; // ≈ -60 standing, rises towards 0 at hip height
    if (ok(rKn)) f[IDX.rHip] = 100 * (hy - rKn.y) / tl;
  }
  // Toes: how far the heel sits above the toes, relative to shin length (×100 ≈ degree-like scale).
  const lHe = g(P.lHeel), rHe = g(P.rHeel), lTo = g(P.lToe), rTo = g(P.rToe);
  if (ok(lKn, lAn, lHe, lTo)) f[IDX.lFoot] = 100 * (lTo.y - lHe.y) / (Math.hypot(lKn.x - lAn.x, lKn.y - lAn.y) || 1);
  if (ok(rKn, rAn, rHe, rTo)) f[IDX.rFoot] = 100 * (rTo.y - rHe.y) / (Math.hypot(rKn.x - rAn.x, rKn.y - rAn.y) || 1);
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

function makeCost(W) {
  return (a, b) => {
    let s = 0, w = 0;
    for (let i = 0; i < W.length; i++) {
      if (!W[i] || Number.isNaN(a[i]) || Number.isNaN(b[i])) continue;
      s += W[i] * Math.abs(a[i] - b[i]); w += W[i];
    }
    return w ? s / w : 60; // nothing comparable: heavy penalty
  };
}

// Dynamic time warping: aligns two sequences that may differ in speed.
// sub = true: A may match any contiguous section of B (open start and end on B).
export function dtw(A, B, W = FEATS.map(f => f.w), sub = false) {
  const n = A.length, m = B.length, INF = 1e18, cost = makeCost(W);
  const D = Array.from({ length: n + 1 }, () => new Float64Array(m + 1).fill(INF));
  D[0][0] = 0;
  if (sub) for (let j = 0; j <= m; j++) D[0][j] = 0;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) {
    D[i][j] = cost(A[i - 1], B[j - 1]) + Math.min(D[i - 1][j], D[i][j - 1], D[i - 1][j - 1]);
  }
  let j = m;
  if (sub) { let best = INF; for (let k = 1; k <= m; k++) if (D[n][k] < best) { best = D[n][k]; j = k; } }
  const end = j, path = []; let i = n;
  while (i > 0 && j > 0) {
    path.push([i - 1, j - 1]);
    const a = D[i - 1][j - 1], b = D[i - 1][j], c = D[i][j - 1];
    if (sub && i === 1) break;
    if (a <= b && a <= c) { i--; j--; } else if (b <= c) i--; else j--;
  }
  path.reverse();
  return { cost: D[n][end] / path.length, path };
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
function sampleIdx(len, n) {
  if (len <= n) return Array.from({ length: len }, (_, i) => i);
  return Array.from({ length: n }, (_, i) => Math.round(i * (len - 1) / (n - 1)));
}

// Compare a user's sequence to a reference sequence.
// user/ref: { f: [[...feats]], fps }. opts.focus: Set of feature keys to score.
// Returns overall score, per-feature scores, tips with timestamps, a timeline of
// section scores, and — for a clip shorter than the reference — which part of the
// reference it matched.
export function compare(user, ref, opts = {}) {
  const focus = opts.focus || new Set(FEATS.map(f => f.k));
  const RATE = opts.rate || 4; // samples per second used for alignment
  const [us, ue] = validRange(user.f), [rs, re] = validRange(ref.f);
  const U0 = user.f.slice(us, ue + 1), R0 = ref.f.slice(rs, re + 1);
  if (U0.length < 3 || R0.length < 3) return { error: 'Not enough of your body was visible to compare. Film your whole body, head to feet.' };
  const uDur = U0.length / user.fps, rDur = R0.length / ref.fps;
  const uIdx = sampleIdx(U0.length, clamp(Math.round(uDur * RATE), 30, 900));
  const rIdx = sampleIdx(R0.length, clamp(Math.round(rDur * RATE), 30, 900));
  const U = uIdx.map(i => U0[i]), R = rIdx.map(i => R0[i]);
  // Align mostly on the focused parts; the rest only nudges the timing.
  const W = FEATS.map(F => (focus.has(F.k) ? F.w : F.w * 0.15));
  const sub = uDur < rDur * 0.75;
  const tryOne = UU => ({ UU, ...dtw(UU, R, W, sub) });
  const a = tryOne(U), b = tryOne(U.map(mirror));
  const best = b.cost < a.cost * 0.85 ? { ...b, mirrored: true } : { ...a, mirrored: false };
  const uTime = i => (us + uIdx[i]) / user.fps;
  const rTime = j => (rs + rIdx[j]) / ref.fps;
  // Per-frame differences along the path, by user sample.
  const diffs = FEATS.map(() => new Array(U.length).fill(null).map(() => []));
  for (const [i, j] of best.path) FEATS.forEach((_, k) => { const d = best.UU[i][k] - R[j][k]; if (!Number.isNaN(d)) diffs[k][i].push(d); });
  const meanAt = (k, i) => { const v = diffs[k][i]; return v.length ? v.reduce((x, y) => x + Math.abs(y), 0) / v.length : NaN; };
  const per = FEATS.map((F, k) => {
    const all = diffs[k].flat();
    const scored = focus.has(F.k);
    if (!all.length) return { k: F.k, n: F.n, w: F.w, scored, err: NaN, bias: NaN, score: null };
    const err = all.reduce((x, y) => x + Math.abs(y), 0) / all.length, bias = all.reduce((x, y) => x + y, 0) / all.length;
    // Worst moment: highest error averaged over ~1 s, so one noisy frame doesn't win.
    const win = Math.max(1, Math.round(RATE / 2));
    let worst = -1, worstI = 0, worstBias = 0;
    for (let i = 0; i < U.length; i++) {
      let s = 0, sb = 0, c = 0;
      for (let t = i - win; t <= i + win; t++) {
        if (t < 0 || t >= U.length || !diffs[k][t].length) continue;
        for (const d of diffs[k][t]) { s += Math.abs(d); sb += d; c++; }
      }
      if (c && s / c > worst) { worst = s / c; worstI = i; worstBias = sb / c; }
    }
    return { k: F.k, n: F.n, w: F.w, scored, err, bias, score: featScore(err), worst, worstBias, t: uTime(worstI) };
  });
  const sc = per.filter(p => p.scored && p.score !== null);
  if (!sc.length) return { error: 'The parts this move focuses on weren’t visible. Film your whole body, head to feet.' };
  let overall = Math.round(sc.reduce((s, p) => s + p.score * p.w, 0) / sc.reduce((s, p) => s + p.w, 0));
  // Timeline: section scores over the user's clip (5 s sections, at most 24).
  const segLen = Math.max(5, uDur / 24), timeline = [];
  for (let t0 = 0; t0 < uDur - 0.01; t0 += segLen) {
    const acc = [];
    for (let i = 0; i < U.length; i++) {
      const t = uTime(i) - us / user.fps; if (t < t0 || t >= t0 + segLen) continue;
      FEATS.forEach((F, k) => { if (!focus.has(F.k)) return; const e = meanAt(k, i); if (!Number.isNaN(e)) { (acc[k] ||= []).push(e); } });
    }
    // Section score: half the weighted average, half the weakest part, so one
    // limb going wrong shows up instead of being averaged away.
    const fs = acc.map((v, k) => (v && v.length ? { s: featScore(v.reduce((x, y) => x + y, 0) / v.length), w: FEATS[k].w } : null)).filter(Boolean);
    const avg = fs.length ? fs.reduce((x, f) => x + f.s * f.w, 0) / fs.reduce((x, f) => x + f.w, 0) : null;
    timeline.push({ t0: t0 + us / user.fps, t1: Math.min(uDur, t0 + segLen) + us / user.fps, score: fs.length ? Math.round(0.5 * avg + 0.5 * Math.min(...fs.map(f => f.s))) : null });
  }
  // Long clips: blend in the section scores so a bad passage isn't averaged away.
  const ts = timeline.filter(x => x.score !== null);
  if (ts.length > 2) overall = Math.round(0.5 * overall + 0.5 * ts.reduce((a, x) => a + x.score, 0) / ts.length);
  // Tips: parts that are off overall, or badly off in one moment (matters in long dances).
  const sev = p => Math.max(p.err, p.worst * 0.6) * p.w;
  const tips = sc.filter(p => p.err > 8 || p.worst > 18)
    .sort((x, y) => sev(y) - sev(x)).slice(0, 3)
    .map(p => (p.err > 8 && !(p.worst > 18 && p.worst > 1.8 * p.err) ? { k: p.k, t: p.t, text: tipText(p, best.mirrored) }
      : { k: p.k, t: p.t, text: 'At this point: ' + tipText({ ...p, bias: p.worstBias, err: p.worst }, best.mirrored, true) }));
  const section = sub ? { from: rTime(best.path[0][1]), to: rTime(best.path[best.path.length - 1][1]) } : null;
  // Time alignment for synced playback: for each sample of the attempt, the matching reference time.
  const acc2 = new Map();
  for (const [i, j] of best.path) { const t = uTime(i); const o = acc2.get(i) || { t, s: 0, c: 0 }; o.s += rTime(j); o.c++; acc2.set(i, o); }
  const align = [...acc2.values()].sort((x, y) => x.t - y.t).map(o => [+o.t.toFixed(3), +(o.s / o.c).toFixed(3)]);
  return { overall, per, tips, timeline, mirrored: best.mirrored, section, uDur, rDur, align };
}

function tipText(p, mirrored, local = false) {
  // When mirrored, the user's left matches the reference's right; the bias is
  // computed on the mirrored vector, so name the side the user actually used.
  let side = p.k[0] === 'l' ? 'left' : p.k[0] === 'r' ? 'right' : '';
  if (mirrored && side) side = side === 'left' ? 'right' : 'left';
  const d = Math.round(Math.abs(p.bias)), e = Math.round(p.err), deg = !/Foot|Hip/.test(p.k);
  const by = !deg ? '' : d >= 5 ? ` (about ${d}° off)` : ` (varies by ~${e}°)`;
  switch (p.k[0] === 'l' || p.k[0] === 'r' ? p.k.slice(1) : p.k) {
    case 'Elb': return p.bias < -5 ? `Straighten your ${side} arm more: the elbow is too bent${by}.` : p.bias > 5 ? `Bend your ${side} elbow more${by}.` : `Your ${side} elbow shape doesn't match the reference consistently${by}.`;
    case 'Arm': return p.bias < -5 ? `Raise your ${side} arm higher${by}.` : p.bias > 5 ? `Lower your ${side} arm${by}.` : `Your ${side} arm height isn't steady${by}.`;
    case 'Knee': return p.bias < -5 ? `Your ${side} knee is more bent than the reference${by}.` : p.bias > 5 ? `Lift/bend your ${side} knee more${by}.` : `Your ${side} leg action doesn't match the reference${by}.`;
    case 'Hip': return p.bias < -5 ? `Lift your ${side} knee higher${by}.` : p.bias > 5 ? `Your ${side} knee comes up higher than the reference${by}.` : `Your ${side} knee lift isn't consistent${by}.`;
    case 'Foot': return p.bias < -5 ? `Rise higher onto your ${side} toes${by}.` : p.bias > 5 ? `Less heel lift on your ${side} foot than you're doing${by}.` : `Your ${side} toe work doesn't match the reference${by}.`;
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
    { k: 'upright', g: 'torso', n: 'Torso upright', hint: 'Keep your back straight and chest proud, no leaning.', pct: pct(lean, x => x < 10) },
    { k: 'head', g: 'head', n: 'Head up', hint: 'Chin lifted, eyes forward: proud bearing.', pct: pct(head, x => x >= 18) },
    { k: 'armh', g: 'arms', n: 'Arms at shoulder height', hint: 'When your arms are up, keep them level with the shoulders.', pct: raised.length ? pct(raised, x => x >= 70 && x <= 115) : null },
    { k: 'classic', g: 'arms', n: 'Classic arms (one out straight, one bent)', hint: 'One arm extended straight to the side, the other bent in front of the chest.', pct: classic.length ? pct(classic, x => x) : null },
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

// Reference time for a given attempt time (linear between aligned samples).
export function mapTime(align, t) {
  if (!align?.length) return t;
  if (t <= align[0][0]) return align[0][1] - (align[0][0] - t);
  const last = align[align.length - 1];
  if (t >= last[0]) return last[1] + (t - last[0]);
  let lo = 0, hi = align.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (align[mid][0] <= t) lo = mid; else hi = mid; }
  const [t0, r0] = align[lo], [t1, r1] = align[hi];
  return r0 + (r1 - r0) * (t - t0) / ((t1 - t0) || 1);
}

// Place the reference skeleton over the user's body: same hip centre, scaled to the
// user's torso length, mirrored if the attempt was danced on the other side.
// Landmarks are normalised to their own frame, so aspect ratios (w/h) are needed.
export function fitGhost(refLm, userLm, rAsp, uAsp, mirrored) {
  if (!refLm || !userLm) return null;
  const P = (lm, i, a) => ({ x: lm[i].x * a, y: lm[i].y });
  const mid = (lm, a, i, j) => { const p = P(lm, i, a), q = P(lm, j, a); return { x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 }; };
  const rh = mid(refLm, rAsp, 23, 24), rs = mid(refLm, rAsp, 11, 12), uh = mid(userLm, uAsp, 23, 24), us = mid(userLm, uAsp, 11, 12);
  const rT = Math.hypot(rs.x - rh.x, rs.y - rh.y), uT = Math.hypot(us.x - uh.x, us.y - uh.y);
  if (!rT || !uT) return null;
  const k = uT / rT;
  return refLm.map(p => {
    let dx = (p.x * rAsp - rh.x) * k; const dy = (p.y - rh.y) * k;
    if (mirrored) dx = -dx;
    return { x: (uh.x + dx) / uAsp, y: uh.y + dy, visibility: p.visibility };
  });
}
