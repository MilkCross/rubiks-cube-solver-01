// Two-phase Rubik's Cube solver (Herbert Kociemba's algorithm), written from scratch for rubiks-cube-solver-01.
// Plain JavaScript in a .ts file (Node 22, standard library only). Tables are generated at start-up.
//
// Phase 1 searches the group G = <U,D,R,L,F,B> down to H = <U,D,R2,L2,F2,B2> (twist, flip, UD-slice coordinates).
// Phase 2 solves inside H (corner perm, UD-edge perm, slice perm). Instead of stopping at the first solution the
// search keeps enumerating phase-1 solutions and keeps the shortest total, tightening the bound each time. It runs
// on the cube and its inverse in each of three orientations, using deterministic node limits.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const NODE_BUDGET = 500_000; // recursive visits per view per cube

// ---------------------------------------------------------------- cubie model
const FACES = 'URFDLB';
const [URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB] = [0, 1, 2, 3, 4, 5, 6, 7];
const [UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const fc = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fc('U', 9), fc('R', 1), fc('F', 3)], [fc('U', 7), fc('F', 1), fc('L', 3)],
  [fc('U', 1), fc('L', 1), fc('B', 3)], [fc('U', 3), fc('B', 1), fc('R', 3)],
  [fc('D', 3), fc('F', 9), fc('R', 7)], [fc('D', 1), fc('L', 9), fc('F', 7)],
  [fc('D', 7), fc('B', 9), fc('L', 7)], [fc('D', 9), fc('R', 9), fc('B', 7)],
];
const EDGE_FACELET = [
  [fc('U', 6), fc('R', 2)], [fc('U', 8), fc('F', 2)], [fc('U', 4), fc('L', 2)], [fc('U', 2), fc('B', 2)],
  [fc('D', 6), fc('R', 8)], [fc('D', 2), fc('F', 8)], [fc('D', 4), fc('L', 8)], [fc('D', 8), fc('B', 8)],
  [fc('F', 6), fc('R', 4)], [fc('F', 4), fc('L', 6)], [fc('B', 6), fc('L', 4)], [fc('B', 4), fc('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const Z8 = [0, 0, 0, 0, 0, 0, 0, 0], Z12 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const BASIC = [
  { cp: [UBR, URF, UFL, ULB, DFR, DLF, DBL, DRB], co: Z8, ep: [UB, UR, UF, UL, DR, DF, DL, DB, FR, FL, BL, BR], eo: Z12 },
  { cp: [DFR, UFL, ULB, URF, DRB, DLF, DBL, UBR], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [FR, UF, UL, UB, BR, DF, DL, DB, DR, FL, BL, UR], eo: Z12 },
  { cp: [UFL, DLF, ULB, UBR, URF, DFR, DBL, DRB], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [UR, FL, UL, UB, DR, FR, DL, DB, UF, DF, BL, BR], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [URF, UFL, ULB, UBR, DLF, DBL, DRB, DFR], co: Z8, ep: [UR, UF, UL, UB, DF, DL, DB, DR, FR, FL, BL, BR], eo: Z12 },
  { cp: [URF, ULB, DBL, UBR, DFR, UFL, DLF, DRB], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [UR, UF, BL, UB, DR, DF, FL, DB, FR, UL, DL, BR], eo: Z12 },
  { cp: [URF, UFL, UBR, DRB, DFR, DLF, ULB, DBL], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [UR, UF, UL, BR, DR, DF, DL, BL, FR, FL, UB, DB], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// a * b : first a, then b
function mul(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[i] = a.cp[b.cp[i]]; co[i] = (a.co[b.cp[i]] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = a.ep[b.ep[i]]; eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2; }
  return { cp, co, ep, eo };
}
function inv(a) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[a.cp[i]] = i; co[a.cp[i]] = (3 - a.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[a.ep[i]] = i; eo[a.ep[i]] = a.eo[i]; }
  return { cp, co, ep, eo };
}
const IDENT = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: Z8, ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: Z12 };
// MV[face*3 + k]: k=0 quarter turn, 1 half turn, 2 inverse quarter turn
const MV = [];
for (let f = 0; f < 6; f++) {
  const q = BASIC[f], h = mul(q, q), t = mul(h, q);
  MV.push(q, h, t);
}

function fromFacelets(s) {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let f = 0; f < 6; f++) if (s[f * 9 + 4] !== FACES[f]) return null;
  const cp = [], co = [], ep = [], eo = [];
  for (let i = 0; i < 8; i++) {
    const f = CORNER_FACELET[i].map((p) => s[p]);
    let ori = 0;
    while (ori < 3 && f[ori] !== 'U' && f[ori] !== 'D') ori++;
    if (ori === 3) return null;
    const c1 = f[(ori + 1) % 3], c2 = f[(ori + 2) % 3];
    let j = 0;
    for (; j < 8; j++) if (CORNER_COLOR[j][1] === c1 && CORNER_COLOR[j][2] === c2 && CORNER_COLOR[j][0] === f[ori]) break;
    if (j === 8) return null;
    cp.push(j); co.push(ori);
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = 0, found = false;
    for (; j < 12; j++) {
      if (EDGE_COLOR[j][0] === a && EDGE_COLOR[j][1] === b) { ep.push(j); eo.push(0); found = true; break; }
      if (EDGE_COLOR[j][0] === b && EDGE_COLOR[j][1] === a) { ep.push(j); eo.push(1); found = true; break; }
    }
    if (!found) return null;
  }
  if (new Set(cp).size !== 8 || new Set(ep).size !== 12) return null;
  if (co.reduce((sum, value) => sum + value, 0) % 3 !== 0 ||
      eo.reduce((sum, value) => sum + value, 0) % 2 !== 0) return null;
  if (permutationParity(cp) !== permutationParity(ep)) return null;
  return { cp, co, ep, eo };
}

function permutationParity(perm) {
  let parity = 0;
  for (let i = 0; i < perm.length; i++) {
    for (let j = i + 1; j < perm.length; j++) if (perm[i] > perm[j]) parity ^= 1;
  }
  return parity;
}

// ---------------------------------------------------------------- whole-cube rotation conjugation
// Rotating the cube changes which axis is "UD" for phase 1, giving a different decomposition of the same cube.
// S: rotation of the cube as a permutation of the 6 faces (face f goes to ROT[f]); conjugating the cube state by it
// is done at facelet level via 3D sticker coordinates.
function stickerCoords() {
  // returns for each facelet index a [pos(3), normal(3)] using x right, y up, z toward viewer (F face)
  const out = [];
  const normals = { U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1], D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1] };
  for (let fi = 0; fi < 6; fi++) {
    const face = FACES[fi];
    for (let k = 0; k < 9; k++) {
      const r = Math.floor(k / 3), c = k % 3;
      let p;
      switch (face) {
        case 'U': p = [c - 1, 1, r - 1]; break;
        case 'D': p = [c - 1, -1, 1 - r]; break;
        case 'F': p = [c - 1, 1 - r, 1]; break;
        case 'B': p = [1 - c, 1 - r, -1]; break;
        case 'R': p = [1, 1 - r, 1 - c]; break;
        case 'L': p = [-1, 1 - r, c - 1]; break;
      }
      out.push({ p, n: normals[face] });
    }
  }
  return out;
}
const SC = stickerCoords();
function rotFacelets(rot) {
  // rot: function on 3-vectors. returns perm: newIndex for each old facelet, and face map
  const key = (p, n) => p.join(',') + '|' + n.join(',');
  const map = new Map();
  SC.forEach((s, i) => map.set(key(s.p, s.n), i));
  const to = SC.map((s) => map.get(key(rot(s.p), rot(s.n))));
  return to;
}
// 120 degree rotation about the URF diagonal: U -> F -> R -> U.
const ROT_URF = (v) => [v[2], v[0], v[1]];
const ROT_URF_TO = rotFacelets(ROT_URF);
function conjFacelets(s, to) {
  // rotate the whole cube: sticker i moves to to[i]; its colour letter is renamed by the face map
  const faceTo = [];
  for (let f = 0; f < 6; f++) faceTo.push(Math.floor(to[f * 9 + 4] / 9));
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[to[i]] = FACES[faceTo[FACES.indexOf(s[i])]];
  return { str: out.join(''), faceTo };
}

// ---------------------------------------------------------------- coordinates
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function permIndex(a, off, n) {
  let r = 0;
  for (let i = 0; i < n - 1; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[off + j] < a[off + i]) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}
function permDecode(idx, n, out, off) {
  const used = new Array(n).fill(false);
  for (let i = 0; i < n; i++) {
    let q = Math.floor(idx / FACT[n - 1 - i]);
    idx %= FACT[n - 1 - i];
    for (let j = 0; j < n; j++) if (!used[j]) { if (q === 0) { out[off + i] = j; used[j] = true; break; } q--; }
  }
}
const CNK = [];
for (let n = 0; n <= 12; n++) { CNK.push([]); for (let k = 0; k <= 12; k++) CNK[n].push(k === 0 ? 1 : n === 0 ? 0 : CNK[n - 1][k - 1] + CNK[n - 1][k]); }
function sliceIndex(ep) {
  let a = 0, x = 0;
  for (let j = 11; j >= 0; j--) if (ep[j] >= 8) { a += CNK[11 - j][x + 1]; x++; }
  return a;
}
const twistOf = (co) => { let t = 0; for (let i = 0; i < 7; i++) t = 3 * t + co[i]; return t; };
const flipOf = (eo) => { let t = 0; for (let i = 0; i < 11; i++) t = 2 * t + eo[i]; return t; };

const NT = 2187, NF = 2048, NS = 495, NP = 40320;
// ---------------------------------------------------------------- tables
const twMove = new Uint16Array(NT * 18), flMove = new Uint16Array(NF * 18), slMove = new Uint16Array(NS * 18);
const P2M = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16]; // phase-2 moves as 18-move indices
const cpMove2 = new Uint16Array(NP * 10), udMove2 = new Uint16Array(NP * 10), spMove2 = new Uint8Array(24 * 10);
// For each phase-1 projection, save the moves that decrease its distance
// and the moves that leave it at the same distance or decrease it.
const twistDescent = new Uint32Array(NT * NS), twistLevel = new Uint32Array(NT * NS);
const flipDescent = new Uint32Array(NF * NS), flipLevel = new Uint32Array(NF * NS);
const twistFlipDescent = new Uint32Array(NT * NF), twistFlipLevel = new Uint32Array(NT * NF);
let prTwSl, prFlSl, prTwFl, prCpSp, prUdSp;

function buildTables() {
  // twist
  const co = new Array(8).fill(0);
  for (let t = 0; t < NT; t++) {
    let v = t, sum = 0;
    for (let i = 6; i >= 0; i--) { co[i] = v % 3; sum += co[i]; v = (v - co[i]) / 3; }
    co[7] = (3 - (sum % 3)) % 3;
    const st = { cp: IDENT.cp, co, ep: IDENT.ep, eo: Z12 };
    for (let m = 0; m < 18; m++) twMove[t * 18 + m] = twistOf(mul(st, MV[m]).co);
  }
  const eoA = new Array(12).fill(0);
  for (let t = 0; t < NF; t++) {
    let v = t, sum = 0;
    for (let i = 10; i >= 0; i--) { eoA[i] = v & 1; sum += eoA[i]; v >>= 1; }
    eoA[11] = sum & 1;
    const st = { cp: IDENT.cp, co: Z8, ep: IDENT.ep, eo: eoA };
    for (let m = 0; m < 18; m++) flMove[t * 18 + m] = flipOf(mul(st, MV[m]).eo);
  }
  // slice: enumerate subsets
  const reps = new Array(NS);
  for (let mask = 0; mask < 4096; mask++) {
    let c = 0; for (let b = 0; b < 12; b++) if (mask >> b & 1) c++;
    if (c !== 4) continue;
    const ep = new Array(12); let s = 8, o = 0;
    for (let j = 0; j < 12; j++) ep[j] = (mask >> j & 1) ? s++ : o++;
    reps[sliceIndex(ep)] = ep;
  }
  for (let s = 0; s < NS; s++) {
    const st = { cp: IDENT.cp, co: Z8, ep: reps[s], eo: Z12 };
    for (let m = 0; m < 18; m++) slMove[s * 18 + m] = sliceIndex(mul(st, MV[m]).ep);
  }
  // phase 2 tables
  const cpA = new Array(8), epA = new Array(12);
  for (let p = 0; p < NP; p++) {
    permDecode(p, 8, cpA, 0);
    const st = { cp: cpA, co: Z8, ep: IDENT.ep, eo: Z12 };
    for (let k = 0; k < 10; k++) cpMove2[p * 10 + k] = permIndex(mul(st, MV[P2M[k]]).cp, 0, 8);
  }
  for (let p = 0; p < NP; p++) {
    permDecode(p, 8, epA, 0);
    epA[8] = 8; epA[9] = 9; epA[10] = 10; epA[11] = 11;
    const st = { cp: IDENT.cp, co: Z8, ep: epA, eo: Z12 };
    for (let k = 0; k < 10; k++) udMove2[p * 10 + k] = permIndex(mul(st, MV[P2M[k]]).ep, 0, 8);
  }
  const tmp = new Array(4);
  for (let p = 0; p < 24; p++) {
    permDecode(p, 4, tmp, 0);
    const e = IDENT.ep.slice(); for (let i = 0; i < 4; i++) e[8 + i] = 8 + tmp[i];
    const st = { cp: IDENT.cp, co: Z8, ep: e, eo: Z12 };
    for (let k = 0; k < 10; k++) {
      const r = mul(st, MV[P2M[k]]).ep;
      spMove2[p * 10 + k] = permIndex([r[8] - 8, r[9] - 8, r[10] - 8, r[11] - 8], 0, 4);
    }
  }
  // pruning tables (BFS with frontier queue)
  const queue = new Int32Array(NT * NF);
  function bfsTable(nA, nB, nm, mvA, mvB, strideA, strideB, descent = null, level = null) {
    // index = b * nA + a   (a = twist/flip/cp/ud, b = slice-ish)
    const size = nA * nB, t = new Uint8Array(size).fill(255);
    t[0] = 0; queue[0] = 0; let head = 0, tail = 1;
    while (head < tail) {
      const idx = queue[head++], a = idx % nA, b = (idx - a) / nA, d = t[idx] + 1;
      let closer = 0, noFarther = 0;
      for (let m = 0; m < nm; m++) {
        const ni = mvB[b * strideB + m] * nA + mvA[a * strideA + m];
        const previous = t[ni];
        if (previous === 255) { t[ni] = d; queue[tail++] = ni; }
        if (descent !== null && previous < d) {
          noFarther |= 1 << m;
          if (previous < d - 1) closer |= 1 << m;
        }
      }
      if (descent !== null) {
        descent[idx] = closer;
        level[idx] = noFarther;
      }
    }
    return t;
  }
  prTwFl = bfsTable(NT, NF, 18, twMove, flMove, 18, 18, twistFlipDescent, twistFlipLevel);
  prTwSl = bfsTable(NT, NS, 18, twMove, slMove, 18, 18, twistDescent, twistLevel);
  prFlSl = bfsTable(NF, NS, 18, flMove, slMove, 18, 18, flipDescent, flipLevel);
  prCpSp = bfsTable(NP, 24, 10, cpMove2, spMove2, 10, 10);
  prUdSp = bfsTable(NP, 24, 10, udMove2, spMove2, 10, 10);
}

// ---------------------------------------------------------------- search
let nodes = 0, nodeLimit = 0, aborted = false;
let bestLen = 99, bestSol = null;
const path1 = new Int8Array(40), path2 = new Int8Array(40);
let S_cube = null; // cubie of the view being searched
let limitTotal = 0;
let d1Cur = 0;
const FACE_OF = new Int8Array(18); for (let m = 0; m < 18; m++) FACE_OF[m] = (m / 3) | 0;
const ALLOW = [];
for (let pf = -1; pf < 6; pf++) { const l = []; for (let m = 0; m < 18; m++) { const f = FACE_OF[m]; if (f !== pf && f + 3 !== pf) l.push(m); } ALLOW.push(Int8Array.from(l)); }
const ALLOW_MASK = ALLOW.map((moves) => moves.reduce((mask, m) => mask | (1 << m), 0));
const P2IDX = new Int8Array(18).fill(-1); P2M.forEach((m, k) => { P2IDX[m] = k; });
const P2FACE = P2M.map((m) => (m / 3) | 0);

const P2ALLOW = ALLOW.map((moves) => Int8Array.from(
  P2M.flatMap((m, k) => moves.includes(m) ? [k] : []),
));
let p2Len = 0;
function search2(cp, ud, sp, depth, pf) {
  // depth = remaining
  if (nodes === nodeLimit) { aborted = true; return false; }
  nodes++;
  if (depth === 0) return cp === 0 && ud === 0 && sp === 0;
  const moves = P2ALLOW[pf + 1], remaining = depth - 1;
  const cornerBase = cp * 10, edgeBase = ud * 10, sliceBase = sp * 10;
  for (let i = 0; i < moves.length; i++) {
    const k = moves[i];
    const nsp = spMove2[sliceBase + k], base = nsp * NP;
    const ncp = cpMove2[cornerBase + k];
    if (prCpSp[base + ncp] > remaining) continue;
    const nud = udMove2[edgeBase + k];
    if (prUdSp[base + nud] > remaining) continue;
    path2[p2Len - depth] = P2M[k];
    if (search2(ncp, nud, nsp, remaining, P2FACE[k])) return true;
    if (aborted) return false;
  }
  return false;
}

const cornerScratch = [new Uint8Array(8), new Uint8Array(8)];
const edgeScratch = [new Uint8Array(12), new Uint8Array(12)];
function phase2(maxD2) {
  // Phase 1 already proved that orientation is zero and the slice is in place.
  let corners = S_cube.cp, edges = S_cube.ep;
  for (let i = 0; i < d1Cur; i++) {
    const move = MV[path1[i]];
    const nextCorners = cornerScratch[i & 1], nextEdges = edgeScratch[i & 1];
    for (let j = 0; j < 8; j++) nextCorners[j] = corners[move.cp[j]];
    for (let j = 0; j < 12; j++) nextEdges[j] = edges[move.ep[j]];
    corners = nextCorners;
    edges = nextEdges;
  }
  const cp = permIndex(corners, 0, 8);
  const ud = permIndex(edges, 0, 8);
  const sp = permIndex(edges, 8, 4);
  const base = sp * NP;
  const h = Math.max(prCpSp[base + cp], prUdSp[base + ud]);
  const lastF = d1Cur > 0 ? FACE_OF[path1[d1Cur - 1]] : -1;
  for (let d2 = h; d2 <= maxD2; d2++) {
    p2Len = d2;
    if (search2(cp, ud, sp, d2, lastF)) {
      const total = d1Cur + d2;
      const sol = [];
      for (let i = 0; i < d1Cur; i++) sol.push(path1[i]);
      for (let i = 0; i < d2; i++) sol.push(path2[i]);
      bestLen = total; bestSol = sol;
      return;
    }
    if (aborted) return;
  }
}

function search1(tw, fl, sl, depth, pf) {
  if (nodes === nodeLimit) { aborted = true; return; }
  nodes++;
  if (depth === 0) {
    if (tw === 0 && fl === 0 && sl === 0) {
      const lm = d1Cur > 0 ? path1[d1Cur - 1] : -1;
      if (lm >= 0 && P2IDX[lm] >= 0) return;
      const maxD2 = bestLen - 1 - d1Cur;
      if (maxD2 < 0) return;
      phase2(maxD2);
    }
    return;
  }
  // A move changes a projection's distance by at most one. With two or
  // more moves of slack, every move fits that projection's remaining depth.
  const twIndex = sl * NT + tw, flIndex = sl * NF + fl;
  const twSlack = depth - prTwSl[twIndex], flSlack = depth - prFlSl[flIndex];
  let moves = ALLOW_MASK[pf + 1];
  if (twSlack === 0) moves &= twistDescent[twIndex];
  else if (twSlack === 1) moves &= twistLevel[twIndex];
  if (flSlack === 0) moves &= flipDescent[flIndex];
  else if (flSlack === 1) moves &= flipLevel[flIndex];

  if (moves === 0) return;
  const twistFlipIndex = fl * NT + tw, twistFlipSlack = depth - prTwFl[twistFlipIndex];
  if (twistFlipSlack === 0) moves &= twistFlipDescent[twistFlipIndex];
  else if (twistFlipSlack === 1) moves &= twistFlipLevel[twistFlipIndex];

  const twBase = tw * 18, slBase = sl * 18, flBase = fl * 18;
  const remaining = depth - 1, pos = d1Cur - depth;
  while (moves !== 0) {
    const m = 31 - Math.clz32(moves & -moves);
    moves &= moves - 1;
    const nsl = slMove[slBase + m], ntw = twMove[twBase + m], nfl = flMove[flBase + m];
    path1[pos] = m;
    search1(ntw, nfl, nsl, remaining, FACE_OF[m]);
    if (aborted) return;
  }
}

function solveView(cube, budget) {
  S_cube = cube; nodes = 0; nodeLimit = budget; aborted = false;
  const tw = twistOf(cube.co), fl = flipOf(cube.eo), sl = sliceIndex(cube.ep);
  const lowerBound = Math.max(prTwSl[sl * NT + tw], prFlSl[sl * NF + fl], prTwFl[fl * NT + tw]);
  for (let d1 = lowerBound; d1 < 20 && d1 < bestLen; d1++) {
    d1Cur = d1;
    search1(tw, fl, sl, d1, -1);
    if (aborted) break;
  }
}

const invMove = (m) => FACE_OF[m] * 3 + (2 - (m % 3));
function moveName(m) { return FACES[FACE_OF[m]] + ['', '2', "'"][m % 3]; }
function applySeq(cube, seq) { let c = cube; for (const m of seq) c = mul(c, MV[m]); return c; }
function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

function solveCube(str, original, budget) {
  if (isSolved(original)) return [];
  bestLen = 30;
  let final = null;
  let rotated = str;
  let faceMap = [0, 1, 2, 3, 4, 5];
  for (let r = 0; r < 3; r++) {
    const cube = r === 0 ? original : fromFacelets(rotated);
    const back = new Array(6);
    for (let f = 0; f < 6; f++) back[faceMap[f]] = f;

    for (const inverse of [false, true]) {
      bestSol = null;
      const prevBest = bestLen;
      solveView(inverse ? inv(cube) : cube, budget);
      if (bestSol === null) continue;

      const seq = inverse ? bestSol.slice().reverse().map(invMove) : bestSol;
      const candidate = seq.map((m) => back[FACE_OF[m]] * 3 + (m % 3));
      if (isSolved(applySeq(original, candidate))) final = candidate;
      else bestLen = prevBest;
    }
    if (r < 2) {
      const { str: next, faceTo } = conjFacelets(rotated, ROT_URF_TO);
      rotated = next;
      faceMap = faceMap.map((f) => faceTo[f]);
    }
  }
  return final;
}

// ---------------------------------------------------------------- main
function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  buildTables();
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const str = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(str);
    const sol = cube ? solveCube(str, cube, NODE_BUDGET) : null;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), (sol ?? []).map(moveName).join(' ') + '\n');
  }
}
main();
