// Two-phase Rubik's Cube solver (Kociemba's algorithm), v6 (Claude R2 candidate, built on v5 = v4 + Stage 2 fix).
// v6 changes: 3-move suffix views (shift3) and an effective-depth Stage 2 scheduler (stage2Step) that
// searches base / 1- / 2- / 3-shift views up to the same e = d1 + k level, balancing nodes across
// shift classes; global node budget 110M.
// Plain JavaScript in a .ts file (Node 22, standard library only). Tables are generated at start-up.
//
// v4 key improvements over v3:
// 1. Faster table build & lower RSS (~123 MiB vs ~134-143 MiB):
//    - Top-level `const` TypedArrays for monomorphic V8 12.4 (Node 22) indexing.
//    - prTwFl built via forward BFS (depths 0..5) + sequential backward scan with early break (depths 7+),
//      cutting prTwFl build time dramatically and reducing temporary BFS queue from 17.9 MiB to 4.3 MiB.
//    - Division-free bit-packed BFS queues for prTwSl, prCpSp, prUdSp with early exit when full.
// 2. Exact 4-state L1-cache-resident depth===2 / depth===1 Phase-1 solver:
//    - Only 4 (sl, fl, tw) states can reach (0,0,0) in 1 non-P2 move (R/R', F/F', L/L', B/B').
//    - Using SL_TO_END_MASK[495] and SL_END_IDX[495] (2 KiB total, L1 resident), depth===2 eliminates
//      all multi-MiB prTwFl / twistDescent / flipDescent lookups and prunes dead depth===3 children early.
// 3. Shifted-H views (1-shift `x * c` and 2-shift `x2 * x1 * c`) + effective-d1 scheduling:
//    - Standard Two-Phase misses short solutions ending in 1-2 non-P2 moves (where d1 >= 13 in all 6 views).
//    - Pre-multiplying by canonical non-P2 suffixes explores disjoint cosets at much smaller d1 (10-11)
//      with identical maxD2 and 10x-80x fewer nodes per coset, plus move simplification at the p2|suffix boundary.
//    - Stage 1/2 remove the artificial maxD2Cap=11 cap (relying on P2_CALL_NODE_LIMIT=4,000 instead).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- deterministic budgets
const PROBE_BUDGET_PER_VIEW = 15_000;
const BASE_D11_BUDGET = 250_000;
const SHIFT1_D10_BUDGET = 30_000;
const BASE_D12_BUDGET = 500_000;
const SHIFT1_D11_BUDGET = 220_000;
const SHIFT2_D10_BUDGET = 50_000;
const BOOST_BASE_BUDGET = 400_000;
const GLOBAL_NODE_BUDGET = 110_000_000; // v6: +22% nodes (~+10% CPU vs v5); 130M gained only on the practice set
const P2_CALL_NODE_LIMIT = 4_000;
const PAR_FLOOR = 14;                   // scramble length 16..18 => par 14..16; <=14 is always 1000 pts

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
const MV = [];
const MV_EP = [];
for (let f = 0; f < 6; f++) {
  const q = BASIC[f], h = mul(q, q), t = mul(h, q);
  MV.push(q, h, t);
  MV_EP.push(Uint8Array.from(q.ep), Uint8Array.from(h.ep), Uint8Array.from(t.ep));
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
  return { cp, co, ep, eo };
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
const twistDescent = new Uint32Array(NT * NS), twistLevel = new Uint32Array(NT * NS);
const flipDescent = new Uint32Array(NF * NS), flipLevel = new Uint32Array(NF * NS);
const prCpMin = new Uint8Array(NP).fill(255);
const prTwFl = new Uint8Array(NT * NF).fill(255);
const prTwSl = new Uint8Array(NT * NS).fill(255);
const prFlSl = new Uint8Array(NF * NS).fill(255);
const prCpSp = new Uint8Array(NP * 24).fill(255);
const prUdSp = new Uint8Array(NP * 24).fill(255);

// Exact 4-state depth===1 lookup tables (L1-cache resident!)
const SL_END_IDX = new Int8Array(NS).fill(-1);
const SL_TO_END_MASK = new Int32Array(NS);
const END_FL = new Uint16Array(4);
const END_TW = new Uint16Array(4);
const END_M_CW = new Int8Array([3, 6, 12, 15]);   // R, F, L, B
const END_M_CCW = new Int8Array([5, 8, 14, 17]);  // R', F', L', B'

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

  // Exact 4-state depth===1 tables (CW and CCW of each non-P2 face share the same (sl, fl, tw))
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

  // Shared BFS queue (NT*NS = 1,082,565 ints = 4.13 MiB)
  const queue = new Int32Array(NT * NS);

  // 1. prTwFl: forward BFS for depths 0..5 (~410k states), then sequential backward scan for 7+
  const twFlSize = NT * NF;
  prTwFl[0] = 0; queue[0] = 0;
  let head = 0, tail = 1;
  while (head < tail) {
    const idx = queue[head++];
    const d = prTwFl[idx] + 1;
    const fl = idx & 2047, tw = idx >>> 11;
    const flBase = fl * 18, twBase = tw * 18;
    for (let m = 0; m < 18; m++) {
      const ni = (twMove[twBase + m] << 11) | flMove[flBase + m];
      if (prTwFl[ni] === 255) {
        prTwFl[ni] = d;
        if (d < 6) queue[tail++] = ni;
      }
    }
  }
  let done = 0;
  for (let i = 0; i < twFlSize; i++) if (prTwFl[i] !== 255) done++;
  const twNextShift = new Int32Array(18);
  for (let d = 7; done < twFlSize; d++) {
    const prev = d - 1;
    for (let tw = 0; tw < NT; tw++) {
      const twBase = tw * 18, twShift = tw << 11;
      for (let m = 0; m < 18; m++) twNextShift[m] = twMove[twBase + m] << 11;
      for (let fl = 0; fl < NF; fl++) {
        const idx = twShift | fl;
        if (prTwFl[idx] !== 255) continue;
        const flBase = fl * 18;
        for (let m = 0; m < 18; m++) {
          if (prTwFl[twNextShift[m] | flMove[flBase + m]] === prev) {
            prTwFl[idx] = d;
            done++;
            break;
          }
        }
      }
    }
  }

  // 2. prTwSl + descent/level masks (bit-packed queue, zero division)
  prTwSl[0] = 0; queue[0] = 0; head = 0; tail = 1;
  while (head < tail) {
    const packed = queue[head++];
    const tw = packed & 4095, sl = packed >>> 12;
    const idx = sl * NT + tw;
    const d = prTwSl[idx] + 1, dm1 = d - 1;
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
    twistDescent[idx] = closer;
    twistLevel[idx] = noFarther;
  }

  // 3. prFlSl + descent/level masks
  prFlSl[0] = 0; queue[0] = 0; head = 0; tail = 1;
  while (head < tail) {
    const idx = queue[head++];
    const fl = idx & 2047, sl = idx >>> 11;
    const d = prFlSl[idx] + 1, dm1 = d - 1;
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
    flipDescent[idx] = closer;
    flipLevel[idx] = noFarther;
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

const edgeScratch = [new Uint8Array(12), new Uint8Array(12)];
function phase2(maxD2) {
  let cp = S_cp0;
  for (let i = 0; i < d1Cur; i++) cp = cpMove1[cp * 18 + path1[i]];
  if (prCpMin[cp] > maxD2) return;

  let edges = S_ep;
  for (let i = 0; i < d1Cur; i++) {
    const mep = MV_EP[path1[i]];
    const next = edgeScratch[i & 1];
    next[0] = edges[mep[0]]; next[1] = edges[mep[1]]; next[2] = edges[mep[2]]; next[3] = edges[mep[3]];
    next[4] = edges[mep[4]]; next[5] = edges[mep[5]]; next[6] = edges[mep[6]]; next[7] = edges[mep[7]];
    next[8] = edges[mep[8]]; next[9] = edges[mep[9]]; next[10] = edges[mep[10]]; next[11] = edges[mep[11]];
    edges = next;
  }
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

function search1(tw, fl, sl, depth, pf) {
  if (nodes === nodeLimit) { aborted = true; return; }
  nodes++;
  if (depth === 2) {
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
    return;
  }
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

  const twIndex = sl * NT + tw, flIndex = (sl << 11) | fl;
  const twSlack = depth - prTwSl[twIndex], flSlack = depth - prFlSl[flIndex];
  let moves = ALLOW_MASK[pf + 1];
  if (twSlack === 0) moves &= twistDescent[twIndex];
  else if (twSlack === 1) moves &= twistLevel[twIndex];
  if (flSlack === 0) moves &= flipDescent[flIndex];
  else if (flSlack === 1) moves &= flipLevel[flIndex];
  if (moves === 0) return;

  const twBase = tw * 18, slBase = sl * 18, flBase = fl * 18;
  const remaining = depth - 1, pos = d1Cur - depth;
  if (depth === 3) {
    if (prTwFl[(tw << 11) | fl] <= 1) {
      while (moves !== 0) {
        const m = 31 - Math.clz32(moves & -moves);
        moves &= moves - 1;
        const nsl = slMove[slBase + m];
        if (SL_TO_END_MASK[nsl] === 0) continue;
        path1[pos] = m;
        search1(twMove[twBase + m], flMove[flBase + m], nsl, 2, FACE_OF[m]);
        if (aborted) return;
      }
    } else {
      while (moves !== 0) {
        const m = 31 - Math.clz32(moves & -moves);
        moves &= moves - 1;
        const nsl = slMove[slBase + m];
        if (SL_TO_END_MASK[nsl] === 0) continue;
        const ntw = twMove[twBase + m], nfl = flMove[flBase + m];
        if (prTwFl[(ntw << 11) | nfl] > 2) continue;
        path1[pos] = m;
        search1(ntw, nfl, nsl, 2, FACE_OF[m]);
        if (aborted) return;
      }
    }
    return;
  }

  if (prTwFl[(tw << 11) | fl] <= depth - 2) {
    while (moves !== 0) {
      const m = 31 - Math.clz32(moves & -moves);
      moves &= moves - 1;
      path1[pos] = m;
      search1(twMove[twBase + m], flMove[flBase + m], slMove[slBase + m], remaining, FACE_OF[m]);
      if (aborted) return;
    }
  } else {
    while (moves !== 0) {
      const m = 31 - Math.clz32(moves & -moves);
      moves &= moves - 1;
      const ntw = twMove[twBase + m], nfl = flMove[flBase + m];
      if (prTwFl[(ntw << 11) | nfl] > remaining) continue;
      path1[pos] = m;
      search1(ntw, nfl, slMove[slBase + m], remaining, FACE_OF[m]);
      if (aborted) return;
    }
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

function makeView(c, inverse, back, postMoves) {
  const tw = twistOf(c.co), fl = flipOf(c.eo), sl = sliceIndex(c.ep);
  const lb = Math.max(prTwSl[sl * NT + tw], prFlSl[sl * NF + fl], prTwFl[(tw << 11) | fl]);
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

// Canonical 2-move suffixes (x2, x1) for solutions ending in ... p2 x2 x1:
// x2 in NON_P2; x1 in NON_P2 (non-canceling, canonical opposite order) or H (not same/opposite face of x2).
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

// v6: canonical 3-move suffixes (x3, x2, x1) for solutions ending in ... p2 x3 x2 x1.
// Kept iff the sequence is canonical (no same face adjacent, opposite faces in ascending order),
// x3 is non-P2, and no H move can commute to the front (that tail is already covered by a
// shorter shift class whose phase-2 run absorbs it). Ordered round-robin by first move.
const IS_P2 = new Uint8Array(18); for (const m of P2M) IS_P2[m] = 1;
const SHIFT3_TRIPLES = [];
{
  const fo = (m) => (m / 3) | 0;
  const okPair = (a, b) => {
    const fa = fo(a), fb = fo(b);
    if (fa === fb) return false;
    if (fa % 3 === fb % 3 && fa > fb) return false; // opposite faces: ascending order only
    return true;
  };
  const byFirst = NON_P2_MOVES.map(() => []);
  for (let a = 0; a < NON_P2_MOVES.length; a++) {
    const x3 = NON_P2_MOVES[a];
    for (let x2 = 0; x2 < 18; x2++) {
      if (!okPair(x3, x2)) continue;
      const opp32 = fo(x3) % 3 === fo(x2) % 3;
      if (opp32 && IS_P2[x2]) continue; // x2 commutes to the front
      for (let x1 = 0; x1 < 18; x1++) {
        if (!okPair(x2, x1)) continue;
        if (opp32 && fo(x1) % 3 === fo(x3) % 3) continue; // three moves on one axis
        byFirst[a].push([x3, x2, x1]);
      }
    }
  }
  const maxLen = Math.max(...byFirst.map((l) => l.length));
  for (let k = 0; k < maxLen; k++) for (const l of byFirst) if (k < l.length) SHIFT3_TRIPLES.push(l[k]);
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
  // Round-robin 1-shift views across all 6 base views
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
    shift2: null, shift3: null,
    boosts: 0, level: 12, cls: 0, clsIdx: [0, 0, 0, 0], clsSpent: [0, 0, 0, 0],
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

function ensureShift3(cubeState) {
  if (cubeState.shift3 !== null) return;
  const s3 = [];
  for (let pi = 0; pi < SHIFT3_TRIPLES.length; pi++) {
    const [x3, x2, x1] = SHIFT3_TRIPLES[pi];
    const m321 = mul(mul(MV[x3], MV[x2]), MV[x1]);
    for (let vi = 0; vi < cubeState.baseCubes.length; vi++) {
      const { c, inverse, back } = cubeState.baseCubes[vi];
      s3.push(makeView(mul(m321, c), inverse, back, [x3, x2, x1]));
    }
  }
  cubeState.shift3 = s3;
}

// v6 Stage 2 work unit. Classes k = 0..3 (base, 1-, 2-, 3-shift views) are searched up to the
// same effective depth e = d1 + k = level. Base views go first at each level; the shift classes
// then share the level in turn, each pick going to the class with the fewest nodes spent so far
// at this level (equal-yield heuristic: at a fixed e every class covers a similar number of
// phase-1 solutions). When every class is exhausted the level rises.
const CLASS_CHUNK = [6, 12, 96, 384];
const VIEW_CAP_BY_D1 = [0, 0, 0, 0, 0, 0, 0, 20_000, 20_000, 40_000, 60_000, 250_000, 600_000, 2_000_000, 6_000_000, 12_000_000];
const MAX_LEVEL = 15;
function classViews(c, k) {
  if (k === 0) return c.views;
  if (k === 1) return c.shift1;
  if (k === 2) { ensureShift2(c); return c.shift2; }
  ensureShift3(c); return c.shift3;
}
function stage2Step(c, remaining) {
  // returns nodes spent (may be 0 when a chunk was all exhausted views)
  while (c.level <= MAX_LEVEL) {
    // choose class
    let k = -1;
    if (c.clsIdx[0] < c.views.length) k = 0;
    else {
      let best = Infinity;
      for (let j = 1; j <= 3; j++) {
        if (c.level - j < 7) continue;
        const len = j === 1 ? c.shift1.length : j === 2 ? SHIFT2_PAIRS.length * 6 : SHIFT3_TRIPLES.length * 6;
        if (c.clsIdx[j] >= len) continue;
        if (c.clsSpent[j] < best) { best = c.clsSpent[j]; k = j; }
      }
    }
    if (k < 0) {
      c.level++;
      c.clsIdx = [0, 0, 0, 0];
      c.clsSpent = [0, 0, 0, 0];
      continue;
    }
    const views = classViews(c, k);
    const lim = c.level - k;
    const cap = VIEW_CAP_BY_D1[lim];
    const end = Math.min(c.clsIdx[k] + CLASS_CHUNK[k], views.length);
    let spent = 0;
    for (let i = c.clsIdx[k]; i < end; i++) {
      if (c.done || spent >= remaining) break;
      spent += runView(c, views[i], Math.min(cap, remaining - spent), 14, true, lim);
    }
    c.clsIdx[k] = end;
    c.clsSpent[k] += spent;
    return spent;
  }
  c.done = true;
  return 0;
}



function runView(cubeState, view, budget, d2Cap, allowResume, maxD1Limit = 19) {
  if (budget <= 0 || cubeState.done) return 0;
  S_ep = view.ep;
  S_cp0 = view.cp0;
  bestLen = cubeState.bestLen;
  bestSol = null;
  nodes = 0;
  nodeLimit = budget;
  aborted = false;
  maxD2Cap = d2Cap;
  extraLen = view.postMoves.length;

  const { tw, fl, sl, lb } = view;
  const startD1 = allowResume ? view.resumeD1 : lb;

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
      search1(tw, fl, sl, d1, -1);
      if (!aborted && allowResume) { view.resumeD1 = d1 + 1; view.resumeM0 = 0; view.resumeM1 = 0; }
      if (aborted) break;
      continue;
    }

    const twIndex = sl * NT + tw, flIndex = (sl << 11) | fl;
    const twSlack = d1 - prTwSl[twIndex], flSlack = d1 - prFlSl[flIndex];
    let moves0 = ALLOW_MASK[0];
    if (twSlack === 0) moves0 &= twistDescent[twIndex];
    else if (twSlack === 1) moves0 &= twistLevel[twIndex];
    if (flSlack === 0) moves0 &= flipDescent[flIndex];
    else if (flSlack === 1) moves0 &= flipLevel[flIndex];

    const twBase = tw * 18, slBase = sl * 18, flBase = fl * 18;
    const rem1 = d1 - 1, rem2 = d1 - 2;
    const startM0 = (allowResume && d1 === view.resumeD1) ? view.resumeM0 : 0;

    let completedAll = true;
    for (let m0 = startM0; m0 < 18; m0++) {
      if ((moves0 & (1 << m0)) === 0) continue;
      const tw1 = twMove[twBase + m0], fl1 = flMove[flBase + m0];
      if (prTwFl[(tw1 << 11) | fl1] > rem1) continue;
      const sl1 = slMove[slBase + m0];
      path1[0] = m0;

      const twIdx1 = sl1 * NT + tw1, flIdx1 = (sl1 << 11) | fl1;
      const twS1 = rem1 - prTwSl[twIdx1], flS1 = rem1 - prFlSl[flIdx1];
      let moves1 = ALLOW_MASK[FACE_OF[m0] + 1];
      if (twS1 === 0) moves1 &= twistDescent[twIdx1];
      else if (twS1 === 1) moves1 &= twistLevel[twIdx1];
      if (flS1 === 0) moves1 &= flipDescent[flIdx1];
      else if (flS1 === 1) moves1 &= flipLevel[flIdx1];

      const twBase1 = tw1 * 18, slBase1 = sl1 * 18, flBase1 = fl1 * 18;
      const startM1 = (allowResume && d1 === view.resumeD1 && m0 === view.resumeM0) ? view.resumeM1 : 0;
      for (let m1 = startM1; m1 < 18; m1++) {
        if ((moves1 & (1 << m1)) === 0) continue;
        const tw2 = twMove[twBase1 + m1], fl2 = flMove[flBase1 + m1];
        if (prTwFl[(tw2 << 11) | fl2] > rem2) continue;
        const sl2 = slMove[slBase1 + m1];
        path1[1] = m1;
        search1(tw2, fl2, sl2, rem2, FACE_OF[m1]);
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

  // Stage 2 (v6): effective-depth levels over base / 1- / 2- / 3-shift views (see stage2Step).
  while (remainingGlobal > 0) {
    let target = null, bestPrio = -1e9;
    for (const c of cubes) {
      if (c.done) continue;
      const prio = c.bestLen - c.boosts;
      if (prio > bestPrio) { bestPrio = prio; target = c; }
    }
    if (target === null) break;
    target.boosts++;
    remainingGlobal -= stage2Step(target, remainingGlobal);
  }

  for (const c of cubes) {
    mkdirSync(join(O, c.id), { recursive: true });
    writeFileSync(join(O, c.id, 'solution.txt'), (c.finalSol ?? []).map(moveName).join(' ') + '\n');
  }
}
main();
