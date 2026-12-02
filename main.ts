// Two-phase Rubik's Cube solver (Kociemba's algorithm), v7 (Claude R3 candidate), built on v6 (Agy R2).
// Plain JavaScript in a .ts file (Node 22, standard library only). Tables are generated at start-up.
//
// v7 changes over v6:
// 1. Exact phase-1 pruning: flip-slice coordinate reduced by the 16 UD-preserving symmetries (64,430 classes) x twist,
//    140.9M byte entries, exact distance 0..8 and 9 meaning ">= 9", filled by forward BFS at start-up (~2 s).
//    v6's max-of-pair-tables bound almost never exceeds 8 and lets 100-200x more states through at the thresholds
//    that dominate phase-1 cost; one base view at d1 <= 13 now costs ~0.3M nodes. The twist-flip table is dropped.
// 2. Systematic coverage rows replace v6's ad-hoc Stage 2. A solution A.B.C with B a phase-2 (H) block is found by
//    the row (E = |A| + |C|, k = |C|) in the forward views and by the same row in the inverse views when |A| = k.
//    Every cube completes level E = 12 (rows k = 0..4), then levels 13 (k = 0..5) and 14+ (k = 0..4) are served by
//    priority (current length, with deeper levels ranked lower). Rows k >= 3 enumerate suffixes by DFS with
//    incremental left multiplication and reject leaves by the exact bound before any search; k = 5 at level 13
//    covers the (8,5)/(5,8) and (7,5)/(5,7) splits that v6 never reached.
// 3. Phase-2 entry memoises the corner permutation / edges along the phase-1 path (replays only the changed tail).
// Deterministic: all limits are node counts (enumeration leaves are charged as nodes); no clock, no environment
// besides the I/O directories.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- deterministic budgets
const PROBE_BUDGET_PER_VIEW = 15_000;
const BASE_D11_BUDGET = 250_000;
const SHIFT1_D10_BUDGET = 30_000;
const SHIFT2_D9_BUDGET = 10_000;
const GLOBAL_NODE_BUDGET = 38_000_000; // v7 nodes are ~2.5x dearer than v6 nodes but cover ~10x more; CPU ~= v6
const P2_CALL_NODE_LIMIT = 4_000;
const PAR_FLOOR = 14;
const PRIO_WEIGHT_PER_MOVE = 8_000_000;
const ROW_CALL_BUDGET = 3_000_000;
const ROW_CHUNK_VIEWS = 156;
const LEVEL_PENALTY_MOVES = 2;
const ROW_CHUNKS_PER_TURN = 18;
const LEAF_COST_SHIFT = 0;
const E_MAX = 15;
// rows per level, in the order they are run (k = 5 only at level 13, where it also covers its level-12 cells)
const ROWS_12 = [0, 1, 2, 3, 4];
const ROWS_13 = [0, 1, 2, 3, 4, 5];
const ROWS_HI = [0, 1, 2, 3, 4];
const rowsOf = (E) => (E <= 12 ? ROWS_12 : E === 13 ? ROWS_13 : ROWS_HI);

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

function mul(a, b) {
  const cp = new Uint8Array(8), co = new Uint8Array(8), ep = new Uint8Array(12), eo = new Uint8Array(12);
  for (let i = 0; i < 8; i++) { cp[i] = a.cp[b.cp[i]]; co[i] = (a.co[b.cp[i]] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = a.ep[b.ep[i]]; eo[i] = (a.eo[b.ep[i]] + b.eo[i]) & 1; }
  return { cp, co, ep, eo };
}
function mulInto(a, b, out) {
  const acp = a.cp, aco = a.co, aep = a.ep, aeo = a.eo;
  const bcp = b.cp, bco = b.co, bep = b.ep, beo = b.eo;
  const ocp = out.cp, oco = out.co, oep = out.ep, oeo = out.eo;
  for (let i = 0; i < 8; i++) { const bi = bcp[i]; ocp[i] = acp[bi]; oco[i] = (aco[bi] + bco[i]) % 3; }
  for (let i = 0; i < 12; i++) { const bi = bep[i]; oep[i] = aep[bi]; oeo[i] = aeo[bi] ^ beo[i]; }
}
function inv(a) {
  const cp = new Uint8Array(8), co = new Uint8Array(8), ep = new Uint8Array(12), eo = new Uint8Array(12);
  for (let i = 0; i < 8; i++) { cp[a.cp[i]] = i; co[a.cp[i]] = (3 - a.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[a.ep[i]] = i; eo[a.ep[i]] = a.eo[i]; }
  return { cp, co, ep, eo };
}
function toTypedCube(c) {
  return {
    cp: Uint8Array.from(c.cp),
    co: Uint8Array.from(c.co),
    ep: Uint8Array.from(c.ep),
    eo: Uint8Array.from(c.eo),
  };
}
const MV = [];
const MV_EP = [];
for (let f = 0; f < 6; f++) {
  const q = toTypedCube(BASIC[f]), h = mul(q, q), t = mul(h, q);
  MV.push(q, h, t);
  MV_EP.push(q.ep, h.ep, t.ep);
}

function permutationParity(perm) {
  let parity = 0;
  for (let i = 0; i < perm.length; i++) {
    for (let j = i + 1; j < perm.length; j++) if (perm[i] > perm[j]) parity ^= 1;
  }
  return parity;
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
  return { cp: Uint8Array.from(cp), co: Uint8Array.from(co), ep: Uint8Array.from(ep), eo: Uint8Array.from(eo) };
}

// ---------------------------------------------------------------- whole-cube rotation conjugation
function stickerCoords() {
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
  const key = (p, n) => p.join(',') + '|' + n.join(',');
  const map = new Map();
  SC.forEach((s, i) => map.set(key(s.p, s.n), i));
  return SC.map((s) => map.get(key(rot(s.p), rot(s.n))));
}
const ROT_URF_TO = rotFacelets((v) => [v[2], v[0], v[1]]);
function conjFacelets(s, to) {
  const faceTo = [];
  for (let f = 0; f < 6; f++) faceTo.push(Math.floor(to[f * 9 + 4] / 9));
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[to[i]] = FACES[faceTo[FACES.indexOf(s[i])]];
  return { str: out.join(''), faceTo };
}

// ---------------------------------------------------------------- coordinates
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function permIndex8(a) {
  let r = 0;
  for (let i = 0; i < 7; i++) {
    let c = 0; const ai = a[i];
    for (let j = i + 1; j < 8; j++) if (a[j] < ai) c++;
    r += c * FACT[7 - i];
  }
  return r;
}
function permIndex4(a, off) {
  let r = 0;
  for (let i = 0; i < 3; i++) {
    let c = 0; const ai = a[off + i];
    for (let j = i + 1; j < 4; j++) if (a[off + j] < ai) c++;
    r += c * FACT[3 - i];
  }
  return r;
}
function permDecode(idx, n, out) {
  let used = 0;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    let q = (idx / f) | 0;
    idx -= q * f;
    for (let j = 0; j < n; j++) {
      if ((used & (1 << j)) === 0) {
        if (q === 0) { out[i] = j; used |= 1 << j; break; }
        q--;
      }
    }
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
// ---------------------------------------------------------------- const tables
const twMove = new Uint16Array(NT * 18), flMove = new Uint16Array(NF * 18), slMove = new Uint16Array(NS * 18);
const P2M = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const NON_P2_MOVES = [3, 5, 6, 8, 12, 14, 15, 17]; // R, R', F, F', L, L', B, B'
const cpMove1 = new Uint16Array(NP * 18);
const cpMove2 = new Uint16Array(NP * 10), udMove2 = new Uint16Array(NP * 10), spMove2 = new Uint8Array(24 * 10);
const twWord = new Uint32Array(NT * NS * 2);
const flWord = new Uint32Array(NF * NS * 2);
const prCpMin = new Uint8Array(NP).fill(255);
const prTwSl = new Uint8Array(NT * NS).fill(255);
const prFlSl = new Uint8Array(NF * NS).fill(255);
const prCpSp = new Uint8Array(NP * 24).fill(255);
const prUdSp = new Uint8Array(NP * 24).fill(255);

// Exact 4-state depth===1 lookup tables (L1-cache resident!)
const SL_END_IDX = new Int8Array(NS).fill(-1);
const SL_TO_END_MASK = new Int32Array(NS);
const END_FL = new Uint16Array(4);
const END_TW = new Uint16Array(4);
const END_M_CW = new Int8Array([3, 6, 12, 15]);
const END_M_CCW = new Int8Array([5, 8, 14, 17]);

function buildTables() {
  const co = new Uint8Array(8), co2 = new Uint8Array(8);
  for (let t = 0; t < NT; t++) {
    let v = t, sum = 0;
    for (let i = 6; i >= 0; i--) { co[i] = v % 3; sum += co[i]; v = (v - co[i]) / 3; }
    co[7] = (3 - (sum % 3)) % 3;
    const base = t * 18;
    for (let m = 0; m < 18; m++) {
      const mv = MV[m], mcp = mv.cp, mco = mv.co;
      for (let i = 0; i < 8; i++) co2[i] = (co[mcp[i]] + mco[i]) % 3;
      twMove[base + m] = twistOf(co2);
    }
  }
  const eo = new Uint8Array(12), eo2 = new Uint8Array(12);
  for (let t = 0; t < NF; t++) {
    let v = t, sum = 0;
    for (let i = 10; i >= 0; i--) { eo[i] = v & 1; sum += eo[i]; v >>= 1; }
    eo[11] = sum & 1;
    const base = t * 18;
    for (let m = 0; m < 18; m++) {
      const mv = MV[m], mep = mv.ep, meo = mv.eo;
      for (let i = 0; i < 12; i++) eo2[i] = eo[mep[i]] ^ meo[i];
      flMove[base + m] = flipOf(eo2);
    }
  }
  const reps = new Array(NS);
  for (let mask = 0; mask < 4096; mask++) {
    let c = 0; for (let b = 0; b < 12; b++) if ((mask >> b) & 1) c++;
    if (c !== 4) continue;
    const ep = new Uint8Array(12); let s = 8, o = 0;
    for (let j = 0; j < 12; j++) ep[j] = ((mask >> j) & 1) ? s++ : o++;
    reps[sliceIndex(ep)] = ep;
  }
  const ep2 = new Uint8Array(12);
  for (let s = 0; s < NS; s++) {
    const rep = reps[s], base = s * 18;
    for (let m = 0; m < 18; m++) {
      const mep = MV_EP[m];
      for (let i = 0; i < 12; i++) ep2[i] = rep[mep[i]];
      slMove[base + m] = sliceIndex(ep2);
    }
  }

  for (let idx = 0; idx < 4; idx++) {
    const mCcw = END_M_CCW[idx];
    SL_END_IDX[slMove[mCcw]] = idx;
    END_FL[idx] = flMove[mCcw];
    END_TW[idx] = twMove[mCcw];
  }
  for (let s = 0; s < NS; s++) {
    let mask = 0;
    const base = s * 18;
    for (let m = 0; m < 18; m++) {
      if (SL_END_IDX[slMove[base + m]] >= 0) mask |= 1 << m;
    }
    SL_TO_END_MASK[s] = mask;
  }

  const pA = new Uint8Array(8), pB = new Uint8Array(8);
  for (let p = 0; p < NP; p++) {
    permDecode(p, 8, pA);
    const base1 = p * 18, base2 = p * 10;
    for (let m = 0; m < 18; m++) {
      const mcp = MV[m].cp;
      for (let i = 0; i < 8; i++) pB[i] = pA[mcp[i]];
      cpMove1[base1 + m] = permIndex8(pB);
    }
    for (let k = 0; k < 10; k++) {
      cpMove2[base2 + k] = cpMove1[base1 + P2M[k]];
      const mep = MV_EP[P2M[k]];
      for (let i = 0; i < 8; i++) pB[i] = pA[mep[i]];
      udMove2[base2 + k] = permIndex8(pB);
    }
  }
  const spA = new Uint8Array(4), spB = new Uint8Array(4);
  for (let p = 0; p < 24; p++) {
    permDecode(p, 4, spA);
    const base = p * 10;
    for (let k = 0; k < 10; k++) {
      const mep = MV_EP[P2M[k]];
      for (let i = 0; i < 4; i++) spB[i] = spA[mep[8 + i] - 8];
      spMove2[base + k] = permIndex4(spB, 0);
    }
  }

  const queue = new Int32Array(NT * NS);

  let head = 0, tail = 0;

  // 2. prTwSl + interleaved twWord directly
  prTwSl[0] = 0; queue[0] = 0; head = 0; tail = 1;
  while (head < tail) {
    const packed = queue[head++];
    const tw = packed & 4095, sl = packed >>> 12;
    const idx = sl * NT + tw;
    const dist = prTwSl[idx];
    const d = dist + 1, dm1 = dist;
    const twBase = tw * 18, slBase = sl * 18;
    let closer = 0, noFarther = 0;
    for (let m = 0; m < 18; m++) {
      const ntw = twMove[twBase + m], nsl = slMove[slBase + m];
      const ni = nsl * NT + ntw;
      const previous = prTwSl[ni];
      if (previous === 255) { prTwSl[ni] = d; queue[tail++] = (nsl << 12) | ntw; }
      else if (previous < d) {
        noFarther |= 1 << m;
        if (previous < dm1) closer |= 1 << m;
      }
    }
    twWord[idx << 1] = noFarther | (dist << 18);
    twWord[(idx << 1) + 1] = closer;
  }

  // 3. prFlSl + interleaved flWord directly
  prFlSl[0] = 0; queue[0] = 0; head = 0; tail = 1;
  while (head < tail) {
    const idx = queue[head++];
    const fl = idx & 2047, sl = idx >>> 11;
    const dist = prFlSl[idx];
    const d = dist + 1, dm1 = dist;
    const flBase = fl * 18, slBase = sl * 18;
    let closer = 0, noFarther = 0;
    for (let m = 0; m < 18; m++) {
      const ni = (slMove[slBase + m] << 11) | flMove[flBase + m];
      const previous = prFlSl[ni];
      if (previous === 255) { prFlSl[ni] = d; queue[tail++] = ni; }
      else if (previous < d) {
        noFarther |= 1 << m;
        if (previous < dm1) closer |= 1 << m;
      }
    }
    flWord[idx << 1] = noFarther | (dist << 18);
    flWord[(idx << 1) + 1] = closer;
  }

  // 4. prCpSp, prUdSp (bit-packed queue, early stop when full)
  function bfsP2(t, mvP) {
    const size = NP * 24;
    t[0] = 0; queue[0] = 0; head = 0; tail = 1;
    while (head < tail && tail < size) {
      const packed = queue[head++];
      const p = packed & 65535, sp = packed >>> 16;
      const d = t[sp * NP + p] + 1;
      const pBase = p * 10, spBase = sp * 10;
      for (let m = 0; m < 10; m++) {
        const np = mvP[pBase + m], nsp = spMove2[spBase + m];
        const ni = nsp * NP + np;
        if (t[ni] === 255) {
          t[ni] = d;
          queue[tail++] = (nsp << 16) | np;
        }
      }
    }
  }
  bfsP2(prCpSp, cpMove2);
  bfsP2(prUdSp, udMove2);

  for (let sp = 0; sp < 24; sp++) {
    const base = sp * NP;
    for (let cp = 0; cp < NP; cp++) {
      const d = prCpSp[base + cp];
      if (d < prCpMin[cp]) prCpMin[cp] = d;
    }
  }
}


// ---------------------------------------------------------------- v7: exact (capped) phase-1 pruning table
// Flip-slice coordinate reduced by the 16 symmetries that preserve the UD axis (64,430 classes) x twist (2187):
// 140.9M byte entries holding the exact phase-1 distance when < P1CAP and P1CAP otherwise (a valid lower bound).
// Filled by forward BFS from the solved coset; the v6 max-of-pairs heuristic never exceeds 8 and passes 100-200x
// more states at the thresholds that dominate phase-1 search cost.
const P1CAP = 9;
const NFS = NS * NF;
const FS = new Uint32Array(NFS);            // raw (sl<<11|fl) -> class<<4 | sym, conj(raw, sym) = classRep
const twConj = new Uint16Array(NT * 16);    // twist conj by sym
let PR1 = null;
let N_CLASS = 0;
function buildSymTable() {
  const S_F2 = { cp: [5, 4, 7, 6, 1, 0, 3, 2], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [6, 5, 4, 7, 2, 1, 0, 3, 9, 8, 11, 10], eo: Z12 };
  const S_U4 = { cp: [3, 0, 1, 2, 7, 4, 5, 6], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10], eo: [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1] };
  const S_LR2 = { cp: [1, 0, 3, 2, 5, 4, 7, 6], co: [3, 3, 3, 3, 3, 3, 3, 3], ep: [2, 1, 0, 3, 6, 5, 4, 7, 9, 8, 11, 10], eo: Z12 };
  const cmul = (a, b) => { // multiply with mirror-aware corner orientation (3..5 = mirrored)
    const cp = [], co = [], ep = [], eo = [];
    for (let i = 0; i < 8; i++) {
      cp[i] = a.cp[b.cp[i]];
      const oa = a.co[b.cp[i]], ob = b.co[i];
      let o;
      if (oa < 3 && ob < 3) o = (oa + ob) % 3;
      else if (oa < 3) { o = oa + ob; if (o >= 6) o -= 3; }
      else if (ob < 3) { o = oa - ob; if (o < 3) o += 3; }
      else { o = oa - ob; if (o < 0) o += 3; }
      co[i] = o;
    }
    for (let i = 0; i < 12; i++) { ep[i] = a.ep[b.ep[i]]; eo[i] = (a.eo[b.ep[i]] + b.eo[i]) & 1; }
    return { cp, co, ep, eo };
  };
  const ID = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: Z8, ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: Z12 };
  const SYM = [];
  let f2 = ID;
  for (let a = 0; a < 2; a++) {
    let u4 = f2;
    for (let b = 0; b < 4; b++) {
      let lr = u4;
      for (let c = 0; c < 2; c++) { SYM.push(lr); lr = cmul(lr, S_LR2); }
      u4 = cmul(u4, S_U4);
    }
    f2 = cmul(f2, S_F2);
  }
  const isId = (c) => c.cp.every((v, i) => v === i) && c.co.every((v) => v === 0) && c.ep.every((v, i) => v === i) && c.eo.every((v) => v === 0);
  const SYM_INV = SYM.map((sm) => SYM.findIndex((t) => isId(cmul(sm, t))));
  // twist conj: conj(x, s) = S_s^-1 x S_s
  const co = new Array(8);
  for (let t = 0; t < NT; t++) {
    let v = t, sum = 0;
    for (let i = 6; i >= 0; i--) { co[i] = v % 3; sum += co[i]; v = (v - co[i]) / 3; }
    co[7] = (3 - (sum % 3)) % 3;
    const x = { cp: ID.cp, co, ep: ID.ep, eo: Z12 };
    for (let sy = 0; sy < 16; sy++) twConj[t * 16 + sy] = twistOf(cmul(cmul(SYM[SYM_INV[sy]], x), SYM[sy]).co);
  }
  // edge conj data per sym: y.ep[i] = Si.ep[x.ep[S.ep[i]]], y.eo[i] = Si.eo[x.ep[S.ep[i]]] ^ x.eo[S.ep[i]] ^ S.eo[i]
  const sEp = [], sEo = [], iEp = [], iEo = [];
  for (let sy = 0; sy < 16; sy++) {
    sEp.push(Int8Array.from(SYM[sy].ep)); sEo.push(Int8Array.from(SYM[sy].eo));
    iEp.push(Int8Array.from(SYM[SYM_INV[sy]].ep)); iEo.push(Int8Array.from(SYM[SYM_INV[sy]].eo));
  }
  const sliceRep = new Array(NS);
  for (let mask = 0; mask < 4096; mask++) {
    let c = 0; for (let b = 0; b < 12; b++) if ((mask >> b) & 1) c++;
    if (c !== 4) continue;
    const ep = new Int8Array(12); let sv = 8, o = 0;
    for (let j = 0; j < 12; j++) ep[j] = ((mask >> j) & 1) ? sv++ : o++;
    sliceRep[sliceIndex(ep)] = ep;
  }
  FS.fill(0xffffffff);
  const reps = new Uint32Array(65536), stabs = new Uint16Array(65536);
  const xeo = new Int8Array(12), yep = new Int8Array(12), yeo = new Int8Array(12);
  let nc = 0;
  for (let raw = 0; raw < NFS; raw++) {
    if (FS[raw] !== 0xffffffff) continue;
    const cls = nc++; reps[cls] = raw;
    const sl = raw >>> 11, fl = raw & 2047;
    let v = fl, sum = 0;
    for (let i = 10; i >= 0; i--) { xeo[i] = v & 1; sum += xeo[i]; v >>= 1; }
    xeo[11] = sum & 1;
    const xep = sliceRep[sl];
    let stab = 0;
    for (let sy = 0; sy < 16; sy++) {
      const se = sEp[sy], so = sEo[sy], ie = iEp[sy], io = iEo[sy];
      for (let i = 0; i < 12; i++) { const k = se[i], e = xep[k]; yep[i] = ie[e]; yeo[i] = io[e] ^ xeo[k] ^ so[i]; }
      const r2 = (sliceIndex(yep) << 11) | flipOf(yeo);
      if (r2 === raw) stab |= 1 << sy;
      if (FS[r2] === 0xffffffff) FS[r2] = (cls << 4) | SYM_INV[sy];
    }
    stabs[cls] = stab;
  }
  N_CLASS = nc;
  const N1 = nc * NT;
  PR1 = new Uint8Array(N1).fill(P1CAP);
  let cur = new Uint32Array(1 << 20), nxt = new Uint32Array(1 << 20);
  let nCur = 0, nNxt = 0;
  const setEntry = (cls, tw, d, store) => {
    const base = cls * NT, st = stabs[cls];
    if (PR1[base + tw] === P1CAP) { PR1[base + tw] = d; if (store) nxt[nNxt++] = base + tw; }
    if (st !== 1) {
      for (let sy = 1; sy < 16; sy++) {
        if (((st >> sy) & 1) === 0) continue;
        const t2 = twConj[tw * 16 + sy];
        if (PR1[base + t2] === P1CAP) { PR1[base + t2] = d; if (store) nxt[nNxt++] = base + t2; }
      }
    }
  };
  setEntry(FS[0] >>> 4, 0, 0, true);
  for (let d = 0; d + 1 < P1CAP; d++) {
    const t = cur; cur = nxt; nxt = t; nCur = nNxt; nNxt = 0;
    const store = d + 2 < P1CAP;
    for (let q = 0; q < nCur; q++) {
      const idx = cur[q];
      const cls = (idx / NT) | 0, tw = idx - cls * NT;
      const raw = reps[cls], sl18 = (raw >>> 11) * 18, fl18 = (raw & 2047) * 18, tw18 = tw * 18;
      for (let m = 0; m < 18; m++) {
        const fsv = FS[(slMove[sl18 + m] << 11) | flMove[fl18 + m]];
        const c2 = fsv >>> 4, t2 = twConj[(twMove[tw18 + m] << 4) | (fsv & 15)];
        if (PR1[c2 * NT + t2] === P1CAP) setEntry(c2, t2, d + 1, store);
      }
    }
  }
}

// ---------------------------------------------------------------- search
let nodes = 0, nodeLimit = 0, aborted = false;
let p2Nodes = 0, p2Aborted = false;
let bestLen = 99, bestSol = null;
const path1 = new Int8Array(40), path2 = new Int8Array(40);
let S_ep = null, S_cp0 = 0;
let d1Cur = 0, maxD2Cap = 99, extraLen = 0;
const FACE_OF = new Int8Array(18); for (let m = 0; m < 18; m++) FACE_OF[m] = (m / 3) | 0;
const ALLOW = [];
for (let pf = -1; pf < 6; pf++) {
  const l = [];
  for (let m = 0; m < 18; m++) { const f = FACE_OF[m]; if (f !== pf && f + 3 !== pf) l.push(m); }
  ALLOW.push(Int8Array.from(l));
}
const ALLOW_MASK = Int32Array.from(ALLOW.map((moves) => moves.reduce((mask, m) => mask | (1 << m), 0)));
const P2FACE = Int8Array.from(P2M.map((m) => (m / 3) | 0));
const P2ALLOW = ALLOW.map((moves) => Int8Array.from(
  P2M.flatMap((m, k) => moves.includes(m) ? [k] : []),
));

let p2Len = 0;
function search2(cp, ud, sp, depth, pf) {
  if (nodes === nodeLimit) { aborted = true; return false; }
  if (p2Nodes === P2_CALL_NODE_LIMIT) { p2Aborted = true; return false; }
  nodes++; p2Nodes++;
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
    if (aborted || p2Aborted) return false;
  }
  return false;
}

// v7: per-depth memo of the corner permutation and edges along path1, so each phase-2 call only replays the
// moves after the first position where the path changed since the previous call (reset per view).
const memoPath = new Int8Array(40).fill(-1);
const memoCp = new Int32Array(41);
let memoCpLen = 0, memoEdgeLen = 0;
const memoEdges = []; for (let i = 0; i <= 40; i++) memoEdges.push(new Uint8Array(12));
function resetPhase2Memo() { memoCpLen = 0; memoEdgeLen = 0; memoCp[0] = S_cp0; memoEdges[0].set(S_ep); }
function phase2(maxD2) {
  let i0 = 0;
  const lim = memoCpLen < d1Cur ? memoCpLen : d1Cur;
  while (i0 < lim && memoPath[i0] === path1[i0]) i0++;
  let cp = memoCp[i0];
  for (let i = i0; i < d1Cur; i++) { const m = path1[i]; memoPath[i] = m; cp = cpMove1[cp * 18 + m]; memoCp[i + 1] = cp; }
  memoCpLen = d1Cur;
  if (memoEdgeLen > i0) memoEdgeLen = i0;
  if (prCpMin[cp] > maxD2) return;

  let edges = memoEdges[memoEdgeLen];
  for (let i = memoEdgeLen; i < d1Cur; i++) {
    const mep = MV_EP[path1[i]];
    const next = memoEdges[i + 1];
    next[0] = edges[mep[0]]; next[1] = edges[mep[1]]; next[2] = edges[mep[2]]; next[3] = edges[mep[3]];
    next[4] = edges[mep[4]]; next[5] = edges[mep[5]]; next[6] = edges[mep[6]]; next[7] = edges[mep[7]];
    next[8] = edges[mep[8]]; next[9] = edges[mep[9]]; next[10] = edges[mep[10]]; next[11] = edges[mep[11]];
    edges = next;
  }
  memoEdgeLen = d1Cur;
  const sp = permIndex4(edges, 8);
  const base = sp * NP;
  const hCp = prCpSp[base + cp];
  if (hCp > maxD2) return;
  const ud = permIndex8(edges);
  const hUd = prUdSp[base + ud];
  const h = hCp > hUd ? hCp : hUd;
  if (h > maxD2) return;

  const lastF = d1Cur > 0 ? FACE_OF[path1[d1Cur - 1]] : -1;
  p2Nodes = 0; p2Aborted = false;
  for (let d2 = h; d2 <= maxD2; d2++) {
    p2Len = d2;
    if (search2(cp, ud, sp, d2, lastF)) {
      const total = d1Cur + d2;
      const sol = new Array(total);
      for (let i = 0; i < d1Cur; i++) sol[i] = path1[i];
      for (let i = 0; i < d2; i++) sol[d1Cur + i] = path2[i];
      bestLen = total + extraLen; bestSol = sol;
      return;
    }
    if (aborted || p2Aborted) return;
  }
}

const SC_M = new Int32Array(21 * 18), SC_TW = new Int32Array(21 * 18), SC_FL = new Int32Array(21 * 18);
const SC_SL = new Int32Array(21 * 18), SC_H = new Int32Array(21 * 18), SC_CM = new Int32Array(21 * 18);

function solveDepth2(tw, fl, sl, pf) {
  if (nodes === nodeLimit) { aborted = true; return; }
  nodes++;
  let moves = ALLOW_MASK[pf + 1] & SL_TO_END_MASK[sl];
  if (moves === 0) return;
  const twBase = tw * 18, flBase = fl * 18, slBase = sl * 18;
  const pos = d1Cur - 2, pos1 = d1Cur - 1;
  while (moves !== 0) {
    const m = 31 - Math.clz32(moves & -moves);
    moves &= moves - 1;
    const endIdx = SL_END_IDX[slMove[slBase + m]];
    if (flMove[flBase + m] !== END_FL[endIdx]) continue;
    if (twMove[twBase + m] !== END_TW[endIdx]) continue;
    const mCw = END_M_CW[endIdx];
    if ((ALLOW_MASK[FACE_OF[m] + 1] & (1 << mCw)) === 0) continue;
    path1[pos] = m;
    let maxD2 = bestLen - 1 - extraLen - d1Cur;
    if (maxD2 < 0) return;
    if (bestLen < 30 && maxD2 > maxD2Cap) maxD2 = maxD2Cap;
    path1[pos1] = mCw;
    phase2(maxD2);
    if (aborted) return;
    maxD2 = bestLen - 1 - extraLen - d1Cur;
    if (maxD2 < 0) return;
    if (bestLen < 30 && maxD2 > maxD2Cap) maxD2 = maxD2Cap;
    path1[pos1] = END_M_CCW[endIdx];
    phase2(maxD2);
    if (aborted) return;
  }
}

function solveDepth3(tw, fl, sl, hTF, moves) {
  const twBase = tw * 18, slBase = sl * 18, flBase = fl * 18;
  const pos = d1Cur - 3;
  if (false) {
  } else {
    while (moves !== 0) {
      const m = 31 - Math.clz32(moves & -moves);
      moves &= moves - 1;
      const nsl = slMove[slBase + m];
      if (SL_TO_END_MASK[nsl] === 0) continue;
      const ntw = twMove[twBase + m], nfl = flMove[flBase + m];
      const fsv = FS[(nsl << 11) | nfl];
      if (PR1[(fsv >>> 4) * NT + twConj[(ntw << 4) | (fsv & 15)]] > 2) continue;
      path1[pos] = m;
      solveDepth2(ntw, nfl, nsl, FACE_OF[m]);
      if (aborted) return;
    }
  }
}

function nodeN(tw, fl, sl, hTF, depth, moves) {
  const twBase = tw * 18, slBase = sl * 18, flBase = fl * 18;
  const remaining = depth - 1, pos = d1Cur - depth, b = depth * 18;
  const exactOn = remaining < P1CAP;
  let n = 0;
  while (moves !== 0) {
    const m = 31 - Math.clz32(moves & -moves);
    moves &= moves - 1;
    const ntw = twMove[twBase + m], nfl = flMove[flBase + m];
    const nh = 0;
    const nsl = slMove[slBase + m];
    if (exactOn) {
      const fsv = FS[(nsl << 11) | nfl];
      if (PR1[(fsv >>> 4) * NT + twConj[(ntw << 4) | (fsv & 15)]] > remaining) continue;
    }
    const cti = (nsl * NT + ntw) << 1, cfi = ((nsl << 11) | nfl) << 1;
    const cA = twWord[cti], cF = flWord[cfi];
    const ts = remaining - (cA >>> 18), fs = remaining - (cF >>> 18);
    let cm = ALLOW_MASK[FACE_OF[m] + 1];
    if (ts === 0) cm &= twWord[cti + 1];
    else if (ts === 1) cm &= cA;
    if (fs === 0) cm &= flWord[cfi + 1];
    else if (fs === 1) cm &= cF;
    const k = b + n++;
    SC_M[k] = m; SC_TW[k] = ntw; SC_FL[k] = nfl; SC_SL[k] = nsl; SC_H[k] = nh; SC_CM[k] = cm;
  }
  for (let i = 0; i < n; i++) {
    if (nodes === nodeLimit) { aborted = true; return; }
    nodes++;
    const k = b + i, cm = SC_CM[k];
    if (cm === 0) continue;
    path1[pos] = SC_M[k];
    if (remaining === 3) solveDepth3(SC_TW[k], SC_FL[k], SC_SL[k], SC_H[k], cm);
    else nodeN(SC_TW[k], SC_FL[k], SC_SL[k], SC_H[k], remaining, cm);
    if (aborted) return;
  }
}

function search1(tw, fl, sl, hTF, depth, pf) {
  if (depth === 2) { solveDepth2(tw, fl, sl, pf); return; }
  if (nodes === nodeLimit) { aborted = true; return; }
  nodes++;
  if (depth === 1) {
    const endIdx = SL_END_IDX[sl];
    if (endIdx < 0 || fl !== END_FL[endIdx] || tw !== END_TW[endIdx]) return;
    const mCw = END_M_CW[endIdx];
    if ((ALLOW_MASK[pf + 1] & (1 << mCw)) === 0) return;
    let maxD2 = bestLen - 1 - extraLen - d1Cur;
    if (maxD2 < 0) return;
    if (bestLen < 30 && maxD2 > maxD2Cap) maxD2 = maxD2Cap;
    path1[d1Cur - 1] = mCw;
    phase2(maxD2);
    if (aborted) return;
    maxD2 = bestLen - 1 - extraLen - d1Cur;
    if (maxD2 < 0) return;
    if (bestLen < 30 && maxD2 > maxD2Cap) maxD2 = maxD2Cap;
    path1[d1Cur - 1] = END_M_CCW[endIdx];
    phase2(maxD2);
    return;
  }
  const ti = (sl * NT + tw) << 1, fi = ((sl << 11) | fl) << 1;
  const tA = twWord[ti], fA = flWord[fi];
  const twSlack = depth - (tA >>> 18), flSlack = depth - (fA >>> 18);
  let moves = ALLOW_MASK[pf + 1];
  if (twSlack === 0) moves &= twWord[ti + 1];
  else if (twSlack === 1) moves &= tA;
  if (flSlack === 0) moves &= flWord[fi + 1];
  else if (flSlack === 1) moves &= fA;
  if (moves === 0) return;
  if (depth === 3) solveDepth3(tw, fl, sl, hTF, moves);
  else nodeN(tw, fl, sl, hTF, depth, moves);
}

const invMove = (m) => FACE_OF[m] * 3 + (2 - (m % 3));
function moveName(m) { return FACES[FACE_OF[m]] + ['', '2', "'"][m % 3]; }
function applySeq(cube, seq) { let c = cube; for (const m of seq) c = mul(c, MV[m]); return c; }
function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

function simplifyMoves(seq) {
  const out = seq.slice();
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i + 1 < out.length; i++) {
      const f1 = FACE_OF[out[i]], f2 = FACE_OF[out[i + 1]];
      if (f1 === f2) {
        const sum = ((out[i] % 3) + 1 + (out[i + 1] % 3) + 1) % 4;
        if (sum === 0) out.splice(i, 2);
        else out.splice(i, 2, f1 * 3 + (sum - 1));
        changed = true;
        break;
      }
      if (f1 > f2 && f1 - f2 === 3) {
        const tmp = out[i]; out[i] = out[i + 1]; out[i + 1] = tmp;
        changed = true;
        break;
      }
    }
  }
  return out;
}

function h1Of(tw, fl, sl) {
  const fsv = FS[(sl << 11) | fl];
  return PR1[(fsv >>> 4) * NT + twConj[(tw << 4) | (fsv & 15)]];
}
function makeView(c, inverse, back, postMoves) {
  const tw = twistOf(c.co), fl = flipOf(c.eo), sl = sliceIndex(c.ep);
  const lb = Math.max(prTwSl[sl * NT + tw], prFlSl[(sl << 11) | fl], h1Of(tw, fl, sl));
  return {
    ep: Uint8Array.from(c.ep),
    cp0: permIndex8(c.cp),
    tw, fl, sl, lb,
    inverse, back,
    postMoves,
    resumeD1: lb,
    resumeM0: 0,
    resumeM1: 0,
  };
}

// Zero-allocation on-the-fly shifted view evaluator (used for 3-shift and 4-shift)
const tmpEp = new Uint8Array(12);
const tmpView = {
  ep: tmpEp, cp0: 0, tw: 0, fl: 0, sl: 0, lb: 0,
  inverse: false, back: null, postMoves: null,
  resumeD1: 0, resumeM0: 0, resumeM1: 0,
};
// Canonical 2-move suffixes (x2, x1) for solutions ending in ... p2 x2 x1
const SHIFT2_PAIRS = [];
{
  const nn = [], nh = [];
  for (let j = 0; j < NON_P2_MOVES.length; j++) {
    const x2 = NON_P2_MOVES[j], f2 = (x2 / 3) | 0;
    for (let i = 0; i < NON_P2_MOVES.length; i++) {
      const x1 = NON_P2_MOVES[i], f1 = (x1 / 3) | 0;
      if (f2 === f1 || f2 - f1 === 3) continue;
      nn.push([x2, x1]);
    }
    for (let i = 0; i < P2M.length; i++) {
      const x1 = P2M[i], f1 = (x1 / 3) | 0;
      if (f2 === f1 || Math.abs(f2 - f1) === 3) continue;
      nh.push([x2, x1]);
    }
  }
  const maxLen = Math.max(nn.length, nh.length);
  for (let k = 0; k < maxLen; k++) {
    if (k < nn.length) SHIFT2_PAIRS.push(nn[k]);
    if (k < nh.length) SHIFT2_PAIRS.push(nh[k]);
  }
}

// v7: DFS suffix enumeration for rows k >= 3. The suffix [c1..ck] (c1 next to the phase-2 block) is built from the
// cube side: S_k = ck * cube, S_i = c_i * S_{i+1}; each leaf view S_1 is checked against the exact phase-1 bound
// before any search. Enumeration work is charged to the node budget (LEAF_COST_SHIFT) so CPU stays bounded.
const IS_N = new Uint8Array(18); for (const m of NON_P2_MOVES) IS_N[m] = 1;
const RS = []; for (let i = 0; i < 8; i++) RS.push({ cp: new Uint8Array(8), co: new Uint8Array(8), ep: new Uint8Array(12), eo: new Uint8Array(12) });
const RPOST = [null]; for (let k = 1; k <= 8; k++) RPOST.push(new Array(k).fill(0));
let rowLeaves = 0;
function leftMulInto(x, w, out) {
  const xcp = x.cp, xco = x.co, xep = x.ep, xeo = x.eo, wcp = w.cp, wco = w.co, wep = w.ep, weo = w.eo;
  const ocp = out.cp, oco = out.co, oep = out.ep, oeo = out.eo;
  for (let i = 0; i < 8; i++) { const j = wcp[i]; ocp[i] = xcp[j]; const o = xco[j] + wco[i]; oco[i] = o >= 3 ? o - 3 : o; }
  for (let i = 0; i < 12; i++) { const j = wep[i]; oep[i] = xep[j]; oeo[i] = xeo[j] ^ weo[i]; }
}
let rowCube = null, rowBase = null, rowK = 0, rowMaxD1 = 0, rowBudgetLeft = 0, rowUsed = 0;
function rowLeaf(x, w) { // leaf view = x * w (x a move); full state only built if it passes the bounds
  rowLeaves++;
  const xco = x.co, wcp = w.cp, wco = w.co, xeo = x.eo, wep = w.ep, weo = w.eo, xep = x.ep;
  let tw = 0;
  for (let i = 0; i < 7; i++) { const o = xco[wcp[i]] + wco[i]; tw = tw * 3 + (o >= 3 ? o - 3 : o); }
  let fl = 0;
  for (let i = 0; i < 11; i++) fl = (fl << 1) | (xeo[wep[i]] ^ weo[i]);
  let sl = 0, cnt = 0;
  for (let j = 11; j >= 0; j--) if (xep[wep[j]] >= 8) { sl += CNK[11 - j][cnt + 1]; cnt++; }
  const fsv = FS[(sl << 11) | fl];
  const hEx = PR1[(fsv >>> 4) * NT + twConj[(tw << 4) | (fsv & 15)]];
  if (hEx > rowMaxD1 || hEx + rowK >= rowCube.bestLen) return;
  const hTS = prTwSl[sl * NT + tw], hFS = prFlSl[(sl << 11) | fl];
  let lb = hEx; if (hTS > lb) lb = hTS; if (hFS > lb) lb = hFS;
  if (lb > rowMaxD1 || lb + rowK >= rowCube.bestLen) return;
  const st = RS[0];
  leftMulInto(x, w, st);
  for (let i = 0; i < 12; i++) tmpEp[i] = st.ep[i];
  tmpView.cp0 = permIndex8(st.cp);
  tmpView.tw = tw; tmpView.fl = fl; tmpView.sl = sl; tmpView.lb = lb;
  tmpView.inverse = rowBase.inverse; tmpView.back = rowBase.back; tmpView.postMoves = RPOST[rowK];
  const b = rowBudgetLeft - rowUsed;
  if (b <= 0) return;
  rowUsed += runView(rowCube, tmpView, b < ROW_CALL_BUDGET ? b : ROW_CALL_BUDGET, 14, false, rowMaxD1);
}
function rowRec(i) { // assign post[i] given post[i+1] (already set), state RS[i+1]
  const post = RPOST[rowK], inner = post[i + 1], fIn = FACE_OF[inner];
  for (let m = 0; m < 18; m++) {
    const f = FACE_OF[m];
    if (f === fIn) continue;
    if (f % 3 === fIn % 3) { if (fIn < f) continue; if (i === 0 && !IS_N[inner]) continue; }
    if (i === 0 && !IS_N[m]) continue;
    post[i] = m;
    if (i === 0) rowLeaf(MV[m], RS[1]);
    else { leftMulInto(MV[m], RS[i + 1], RS[i]); rowRec(i - 1); }
    if (rowCube.done || rowUsed >= rowBudgetLeft) return;
  }
}
// one chunk = (base view vi, cube-side move m0)
function rowChunk(cubeState, vi, m0, k, maxD1, budget) {
  rowCube = cubeState; rowBase = cubeState.baseCubes[vi]; rowK = k; rowMaxD1 = maxD1; rowBudgetLeft = budget; rowUsed = 0;
  const leaves0 = rowLeaves;
  RPOST[k][k - 1] = m0;
  if (k === 1) { if (IS_N[m0]) rowLeaf(MV[m0], rowBase.c); }
  else { leftMulInto(MV[m0], rowBase.c, RS[k - 1]); rowRec(k - 2); }
  return rowUsed + ((rowLeaves - leaves0) >>> LEAF_COST_SHIFT);
}

function prepareCube(id, str, original) {
  if (!original) return { id, original: null, bestLen: 0, finalSol: null, done: true, views: [], shift1: [], baseCubes: [] };
  if (isSolved(original)) return { id, original, bestLen: 0, finalSol: [], done: true, views: [], shift1: [], baseCubes: [] };
  const views = [];
  const baseCubes = [];
  let rotated = str;
  let faceMap = [0, 1, 2, 3, 4, 5];
  for (let r = 0; r < 3; r++) {
    const cube = r === 0 ? original : fromFacelets(rotated);
    const back = new Array(6);
    for (let f = 0; f < 6; f++) back[faceMap[f]] = f;
    for (const inverse of [false, true]) {
      const c = inverse ? inv(cube) : cube;
      views.push(makeView(c, inverse, back, []));
      baseCubes.push({ c, inverse, back });
    }
    if (r < 2) {
      const { str: next, faceTo } = conjFacelets(rotated, ROT_URF_TO);
      rotated = next;
      faceMap = faceMap.map((f) => faceTo[f]);
    }
  }
  const shift1 = [];
  for (let xi = 0; xi < NON_P2_MOVES.length; xi++) {
    const x = NON_P2_MOVES[xi];
    for (let vi = 0; vi < baseCubes.length; vi++) {
      const { c, inverse, back } = baseCubes[vi];
      shift1.push(makeView(mul(MV[x], c), inverse, back, [x]));
    }
  }
  return {
    id, original, bestLen: 30, finalSol: null, done: false,
    views, shift1, baseCubes,
    shift2: null,
    s2Nodes: 0,
    phase: 0,        // 0: base d1=12, 1: shift1 d1=11, 2: shift2 d1=10, 3: shift3 d1<=9, 4: shift4 d1<=8, 5: d1=13+
    shift1Idx: 0,
    shift2Idx: 0,
    shift3Idx: 0,
    shift4Idx: 0,
    d13Turn: 0,
    shift1D12Idx: 0,
    shift2D11Idx: 0,
  };
}

function ensureShift2(cubeState) {
  if (cubeState.shift2 !== null) return;
  const s2 = [];
  for (let pi = 0; pi < SHIFT2_PAIRS.length; pi++) {
    const [x2, x1] = SHIFT2_PAIRS[pi];
    const m21 = mul(MV[x2], MV[x1]);
    for (let vi = 0; vi < cubeState.baseCubes.length; vi++) {
      const { c, inverse, back } = cubeState.baseCubes[vi];
      s2.push(makeView(mul(m21, c), inverse, back, [x2, x1]));
    }
  }
  cubeState.shift2 = s2;
}

function runView(cubeState, view, budget, d2Cap, allowResume, maxD1Limit = 19) {
  if (budget <= 0 || cubeState.done) return 0;
  const { tw, fl, sl, lb } = view;
  const startD1 = allowResume ? view.resumeD1 : lb;
  extraLen = view.postMoves.length;
  if (startD1 > maxD1Limit || startD1 + extraLen >= cubeState.bestLen) return 0;

  S_ep = view.ep;
  S_cp0 = view.cp0;
  resetPhase2Memo();
  bestLen = cubeState.bestLen;
  bestSol = null;
  nodes = 0;
  nodeLimit = budget;
  aborted = false;
  maxD2Cap = d2Cap;

  for (let d1 = startD1; d1 <= maxD1Limit && d1 + extraLen < bestLen; d1++) {
    d1Cur = d1;
    if (d1 === 0) {
      if (tw === 0 && fl === 0 && sl === 0) {
        let maxD2 = bestLen - 1 - extraLen;
        if (bestLen < 30 && maxD2 > maxD2Cap) maxD2 = maxD2Cap;
        if (maxD2 >= 0) phase2(maxD2);
      }
      if (!aborted && allowResume) { view.resumeD1 = 1; view.resumeM0 = 0; view.resumeM1 = 0; }
      if (aborted) break;
      continue;
    }
    if (d1 <= 2) {
      search1(tw, fl, sl, 0, d1, -1);
      if (!aborted && allowResume) { view.resumeD1 = d1 + 1; view.resumeM0 = 0; view.resumeM1 = 0; }
      if (aborted) break;
      continue;
    }

    const ti = (sl * NT + tw) << 1, fi = ((sl << 11) | fl) << 1;
    const tA = twWord[ti], fA = flWord[fi];
    const twSlack = d1 - (tA >>> 18), flSlack = d1 - (fA >>> 18);
    let moves0 = ALLOW_MASK[0];
    if (twSlack === 0) moves0 &= twWord[ti + 1];
    else if (twSlack === 1) moves0 &= tA;
    if (flSlack === 0) moves0 &= flWord[fi + 1];
    else if (flSlack === 1) moves0 &= fA;

    const twBase = tw * 18, slBase = sl * 18, flBase = fl * 18;
    const rem1 = d1 - 1, rem2 = d1 - 2;
    const startM0 = (allowResume && d1 === view.resumeD1) ? view.resumeM0 : 0;

    let completedAll = true;
    for (let m0 = startM0; m0 < 18; m0++) {
      if ((moves0 & (1 << m0)) === 0) continue;
      const tw1 = twMove[twBase + m0], fl1 = flMove[flBase + m0];
      const sl1 = slMove[slBase + m0];
      if (rem1 < P1CAP && h1Of(tw1, fl1, sl1) > rem1) continue;
      path1[0] = m0;

      const ti1 = (sl1 * NT + tw1) << 1, fi1 = ((sl1 << 11) | fl1) << 1;
      const tA1 = twWord[ti1], fA1 = flWord[fi1];
      const twS1 = rem1 - (tA1 >>> 18), flS1 = rem1 - (fA1 >>> 18);
      let moves1 = ALLOW_MASK[FACE_OF[m0] + 1];
      if (twS1 === 0) moves1 &= twWord[ti1 + 1];
      else if (twS1 === 1) moves1 &= tA1;
      if (flS1 === 0) moves1 &= flWord[fi1 + 1];
      else if (flS1 === 1) moves1 &= fA1;

      const twBase1 = tw1 * 18, slBase1 = sl1 * 18, flBase1 = fl1 * 18;
      const startM1 = (allowResume && d1 === view.resumeD1 && m0 === view.resumeM0) ? view.resumeM1 : 0;
      for (let m1 = startM1; m1 < 18; m1++) {
        if ((moves1 & (1 << m1)) === 0) continue;
        const tw2 = twMove[twBase1 + m1], fl2 = flMove[flBase1 + m1];
        const h2 = 0;
        const sl2 = slMove[slBase1 + m1];
        if (rem2 < P1CAP && h1Of(tw2, fl2, sl2) > rem2) continue;
        path1[1] = m1;
        search1(tw2, fl2, sl2, h2, rem2, FACE_OF[m1]);
        if (aborted) {
          if (allowResume) { view.resumeD1 = d1; view.resumeM0 = m0; view.resumeM1 = m1; }
          completedAll = false;
          break;
        }
        if (d1 + extraLen >= bestLen) { completedAll = false; break; }
      }
      if (aborted || d1 + extraLen >= bestLen) { completedAll = false; break; }
    }
    if (aborted) break;
    if (completedAll && allowResume) {
      view.resumeD1 = d1 + 1;
      view.resumeM0 = 0;
      view.resumeM1 = 0;
    }
  }

  if (bestSol !== null) {
    const raw = view.postMoves.length > 0 ? bestSol.concat(view.postMoves) : bestSol;
    const simplified = simplifyMoves(raw);
    const seq = view.inverse ? simplified.slice().reverse().map(invMove) : simplified;
    const candidate = seq.map((m) => view.back[FACE_OF[m]] * 3 + (m % 3));
    if (candidate.length < cubeState.bestLen && isSolved(applySeq(cubeState.original, candidate))) {
      cubeState.bestLen = candidate.length;
      cubeState.finalSol = candidate;
      if (candidate.length <= PAR_FLOOR) cubeState.done = true;
    }
  }
  return nodes;
}

// ---------------------------------------------------------------- main
function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  buildTables();
  buildSymTable();

  const ids = readdirSync(I).sort();
  const cubes = ids.map((id) => {
    const str = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    return prepareCube(id, str, fromFacelets(str));
  });

  let remainingGlobal = GLOBAL_NODE_BUDGET;

  // Stage 0: Quick probe on all 6 base views
  for (const c of cubes) {
    if (c.done) continue;
    for (const v of c.views) {
      if (c.done || remainingGlobal <= 0) break;
      const b = Math.min(PROBE_BUDGET_PER_VIEW, remainingGlobal);
      remainingGlobal -= runView(c, v, b, 10, false);
    }
  }

  // Stage 1a: Base views through d1 <= 11
  for (const c of cubes) {
    if (c.done) continue;
    for (const v of c.views) {
      if (c.done || remainingGlobal <= 0) break;
      const b = Math.min(BASE_D11_BUDGET, remainingGlobal);
      remainingGlobal -= runView(c, v, b, 14, true, 11);
    }
  }

  // Stage 1b: All 48 1-shift views through d1 <= 10 (effectiveD1 <= 11)
  for (const c of cubes) {
    if (c.done) continue;
    for (const v of c.shift1) {
      if (c.done || remainingGlobal <= 0) break;
      const b = Math.min(SHIFT1_D10_BUDGET, remainingGlobal);
      remainingGlobal -= runView(c, v, b, 14, true, 10);
    }
  }

  // Stage 1c: All 624 2-shift views through d1 <= 9 (effectiveD1 <= 11, ~240k/cube)
  for (const c of cubes) {
    if (c.done) continue;
    ensureShift2(c);
    for (const v of c.shift2) {
      if (c.done || remainingGlobal <= 0) break;
      const b = Math.min(SHIFT2_D9_BUDGET, remainingGlobal);
      remainingGlobal -= runView(c, v, b, 14, true, 9);
    }
  }

  // Stage 2 (v7): systematic coverage rows. Effective level E = d1 + k, where k = number of suffix moves after the
  // phase-2 block (k = 0 base views, 1/2 prebuilt shift views with resume, >= 3 on-the-fly suffixes). For each cube,
  // rows k = 0..ROW_MAX[E] at level E are completed before level E + 1. Cubes are served by priority.
  for (const c of cubes) { c.E = 12; c.k = 0; c.idx = 0; }
  while (remainingGlobal > 0) {
    let target = null, bestPrio = -1e18;
    for (const c of cubes) {
      if (c.done || c.E > E_MAX) continue;
      // every cube completes level 12 first (cheap with exact pruning), then deeper levels go by priority
      // level >= 14 rows yield ~5x fewer finds per node than level-13 rows: rank them two moves lower
      const lvlPen = c.E > 13 ? LEVEL_PENALTY_MOVES * (c.E - 13) : 0;
      const prio = (c.E <= 12 ? 1e15 : 0) + (c.bestLen - PAR_FLOOR - lvlPen) * PRIO_WEIGHT_PER_MOVE - c.s2Nodes;
      if (prio > bestPrio) { bestPrio = prio; target = c; }
    }
    if (target === null) break;
    const c = target, E = c.E, rows = rowsOf(E), k = rows[c.k];
    let spent = 0;
    const call = (fn) => { const used = fn(Math.min(ROW_CALL_BUDGET, remainingGlobal)); remainingGlobal -= used; spent += used; };
    if (E - k + k >= c.bestLen || E - k < 1) {
      c.idx = 1 << 30; // row cannot improve
    } else if (k === 0) {
      for (const v of c.views) { if (c.done || remainingGlobal <= 0) break; call((b) => runView(c, v, b, 14, true, E)); }
      c.idx = 1 << 30;
    } else if (k === 1) {
      for (const v of c.shift1) { if (c.done || remainingGlobal <= 0) break; call((b) => runView(c, v, b, 14, true, E - 1)); }
      c.idx = 1 << 30;
    } else if (k === 2) {
      ensureShift2(c);
      const end = Math.min(c.idx + ROW_CHUNK_VIEWS, c.shift2.length);
      for (let i = c.idx; i < end; i++) { if (c.done || remainingGlobal <= 0) break; call((b) => runView(c, c.shift2[i], b, 14, true, E - 2)); }
      c.idx = end >= c.shift2.length ? 1 << 30 : end;
    } else {
      const end = Math.min(c.idx + ROW_CHUNKS_PER_TURN, 6 * 18);
      for (let ch = c.idx; ch < end; ch++) {
        if (c.done || remainingGlobal <= 0) break;
        const vi = (ch / 18) | 0, m0 = ch % 18;
        const used = rowChunk(c, vi, m0, k, E - k, remainingGlobal);
        remainingGlobal -= used; spent += used;
      }
      c.idx = end >= 6 * 18 ? 1 << 30 : end;
    }
    if (c.idx >= 1 << 30) {
      c.idx = 0; c.k++;
      if (c.k >= rows.length) { c.k = 0; c.E++; }
    }
    c.s2Nodes += spent + 1;
  }

  for (const c of cubes) {
    mkdirSync(join(O, c.id), { recursive: true });
    writeFileSync(join(O, c.id, 'solution.txt'), (c.finalSol ?? []).map(moveName).join(' ') + '\n');
  }
}
main();
