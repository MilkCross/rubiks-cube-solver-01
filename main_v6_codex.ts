// Two-phase Rubik's Cube solver (Kociemba's algorithm), v6 (Codex R2 candidate).
// Shifted views related by left multiplication by H share Phase 1.
// A slice-indexed lookup handles the last two moves of Phase 1.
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
//    - Pre-multiplying by a fixed suffix lets Phase 1 reach a different target at shallower depth.
//      The suffix is appended and simplified with the preceding moves before final verification.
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
const GLOBAL_NODE_BUDGET = 90_000_000;  // calibrated to stay ~5-7% faster than v3 on Node 22 (<22.5s when v3=23.7s)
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
const END2_TWFL = new Int32Array(NS).fill(-1);
const END2_MOVES = new Int32Array(NS);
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

  // Walk backwards from each one-move terminal state. For the 18-move
  // model each reachable slice here has one compatible (twist, flip) pair.
  for (let idx = 0; idx < END_M_CW.length; idx++) {
    const last = END_M_CW[idx];
    const endSlice = slMove[END_M_CCW[idx]];
    for (let first = 0; first < 18; first++) {
      if ((ALLOW_MASK[FACE_OF[first] + 1] & (1 << last)) === 0) continue;
      const undo = invMove(first);
      const slice = slMove[endSlice * 18 + undo];
      const twist = twMove[END_TW[idx] * 18 + undo];
      const flip = flMove[END_FL[idx] * 18 + undo];
      const twfl = (twist << 11) | flip;
      if (END2_TWFL[slice] !== -1 && END2_TWFL[slice] !== twfl) {
        throw new Error('Inconsistent two-move Phase 1 coordinates');
      }
      END2_TWFL[slice] = twfl;
      END2_MOVES[slice] |= 1 << first;
    }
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
let phase2Starts = null;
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
function phase2From(start, maxD2) {
  let cp = start.cp0;
  for (let i = 0; i < d1Cur; i++) cp = cpMove1[cp * 18 + path1[i]];
  if (prCpMin[cp] > maxD2) return;

  let edges = start.ep;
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
      const sol = new Array(total + extraLen);
      for (let i = 0; i < d1Cur; i++) sol[i] = path1[i];
      for (let i = 0; i < d2; i++) sol[d1Cur + i] = path2[i];
      for (let i = 0; i < extraLen; i++) sol[total + i] = start.postMoves[i];
      bestLen = total + extraLen; bestSol = sol;
      return;
    }
    if (aborted || p2Aborted) return;
  }
}

function phase2(maxD2) {
  for (const start of phase2Starts) {
    if (maxD2 < 0) break;
    phase2From(start, maxD2);
    if (aborted) break;
    maxD2 = Math.min(maxD2, bestLen - 1 - extraLen - d1Cur);
  }
}

function search1(tw, fl, sl, depth, pf) {
  if (nodes === nodeLimit) { aborted = true; return; }
  nodes++;
  if (depth === 2) {
    if (END2_TWFL[sl] !== ((tw << 11) | fl)) return;
    let moves = ALLOW_MASK[pf + 1] & END2_MOVES[sl];
    const slBase = sl * 18;
    const pos = d1Cur - 2, pos1 = d1Cur - 1;
    while (moves !== 0) {
      const m = 31 - Math.clz32(moves & -moves);
      moves &= moves - 1;
      const endIdx = SL_END_IDX[slMove[slBase + m]];
      const mCw = END_M_CW[endIdx];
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
    starts: [makePhase2Start(c, postMoves)],
    tw, fl, sl, lb,
    inverse, back,
    resumeD1: lb,
    resumeM0: 0,
    resumeM1: 0,
  };
}

function makePhase2Start(c, postMoves) {
  return { ep: Uint8Array.from(c.ep), cp0: permIndex8(c.cp), postMoves };
}

function groupShifts(suffixes) {
  const groups = new Map();
  for (const moves of suffixes) {
    let product = MV[moves[0]];
    for (let i = 1; i < moves.length; i++) product = mul(product, MV[moves[i]]);
    // Equal Phase 1 coordinates mean that the products differ by left
    // multiplication by H. That also holds after right multiplication by c.
    const tw = twistOf(product.co), fl = flipOf(product.eo), sl = sliceIndex(product.ep);
    const key = (sl * NT + tw) * NF + fl;
    const variant = { product, moves };
    const group = groups.get(key);
    if (group === undefined) groups.set(key, [variant]);
    else group.push(variant);
  }
  return [...groups.values()];
}

function shiftedViews(groups, baseCubes) {
  const views = [];
  for (const variants of groups) {
    const first = variants[0];
    for (const { c, inverse, back } of baseCubes) {
      const view = makeView(mul(first.product, c), inverse, back, first.moves);
      for (let i = 1; i < variants.length; i++) {
        const { product, moves } = variants[i];
        view.starts.push(makePhase2Start(mul(product, c), moves));
      }
      views.push(view);
    }
  }
  return views;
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

const SHIFT1_GROUPS = groupShifts(NON_P2_MOVES.map((move) => [move]));
const SHIFT2_GROUPS = groupShifts(SHIFT2_PAIRS);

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
  const shift1 = shiftedViews(SHIFT1_GROUPS, baseCubes);
  return {
    id, original, bestLen: 30, finalSol: null, done: false,
    views, shift1, baseCubes,
    shift2: null,
    boosts: 0, baseD12Done: false, shift1Idx: 0, shift2Idx: 0, zs: 0,
  };
}

function ensureShift2(cubeState) {
  if (cubeState.shift2 !== null) return;
  cubeState.shift2 = shiftedViews(SHIFT2_GROUPS, cubeState.baseCubes);
}

function runView(cubeState, view, budget, d2Cap, allowResume, maxD1Limit = 19) {
  if (budget <= 0 || cubeState.done) return 0;
  phase2Starts = view.starts;
  bestLen = cubeState.bestLen;
  bestSol = null;
  nodes = 0;
  nodeLimit = budget;
  aborted = false;
  maxD2Cap = d2Cap;
  extraLen = view.starts[0].postMoves.length;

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
    const simplified = simplifyMoves(bestSol);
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

  // Stage 1b: All 1-shift groups through d1 <= 10 (effectiveD1 <= 11)
  for (const c of cubes) {
    if (c.done) continue;
    for (const v of c.shift1) {
      if (c.done || remainingGlobal <= 0) break;
      const b = Math.min(SHIFT1_D10_BUDGET, remainingGlobal);
      remainingGlobal -= runView(c, v, b, 14, true, 10);
    }
  }

  // Stage 2: Priority reallocation across base d1=12, 1-shift d1=11, and 2-shift d1=10
  while (remainingGlobal > 0) {
    let target = null, bestPrio = -1e9;
    for (const c of cubes) {
      if (c.done) continue;
      const prio = c.bestLen - c.boosts;
      if (prio > bestPrio) {
        bestPrio = prio;
        target = c;
      }
    }
    if (target === null) break;
    target.boosts++;
    let spent = 0;

    if (!target.baseD12Done) {
      for (const v of target.views) {
        if (target.done || remainingGlobal <= 0) break;
        const b = Math.min(BASE_D12_BUDGET, remainingGlobal);
        const used = runView(target, v, b, 14, true, 12);
        remainingGlobal -= used;
        spent += used;
      }
      target.baseD12Done = true;
    } else {
      const wantShift2 = (target.boosts & 1) === 1;
      const hasShift1 = target.shift1Idx < target.shift1.length;
      if (wantShift2 || !hasShift1) {
        ensureShift2(target);
        if (target.shift2Idx < target.shift2.length) {
          const end = Math.min(target.shift2Idx + 48, target.shift2.length);
          for (let i = target.shift2Idx; i < end; i++) {
            if (target.done || remainingGlobal <= 0) break;
            const b = Math.min(SHIFT2_D10_BUDGET, remainingGlobal);
            const used = runView(target, target.shift2[i], b, 14, true, 10);
            remainingGlobal -= used;
            spent += used;
          }
          target.shift2Idx = end;
        } else if (hasShift1) {
          const end = Math.min(target.shift1Idx + 6, target.shift1.length);
          for (let i = target.shift1Idx; i < end; i++) {
            if (target.done || remainingGlobal <= 0) break;
            const b = Math.min(SHIFT1_D11_BUDGET, remainingGlobal);
            const used = runView(target, target.shift1[i], b, 14, true, 11);
            remainingGlobal -= used;
            spent += used;
          }
          target.shift1Idx = end;
        } else {
          for (const v of target.views) {
            if (target.done || remainingGlobal <= 0) break;
            const b = Math.min(BOOST_BASE_BUDGET, remainingGlobal);
            const used = runView(target, v, b, 14, true, 19);
            remainingGlobal -= used;
            spent += used;
          }
        }
      } else {
        const end = Math.min(target.shift1Idx + 6, target.shift1.length);
        for (let i = target.shift1Idx; i < end; i++) {
          if (target.done || remainingGlobal <= 0) break;
          const b = Math.min(SHIFT1_D11_BUDGET, remainingGlobal);
          const used = runView(target, target.shift1[i], b, 14, true, 11);
          remainingGlobal -= used;
          spent += used;
        }
        target.shift1Idx = end;
      }
    }
    if (spent === 0) {
      // v5 fix: a cube whose scheduled views are exhausted must not end
      // Stage 2 for everyone. Retire only this cube after repeated
      // zero-spend visits (its remaining stages get their chances first,
      // since picks alternate stages); other cubes keep the budget.
      target.zs++;
      if (target.zs >= 4) target.done = true;
    } else {
      target.zs = 0;
    }
  }

  for (const c of cubes) {
    mkdirSync(join(O, c.id), { recursive: true });
    writeFileSync(join(O, c.id, 'solution.txt'), (c.finalSol ?? []).map(moveName).join(' ') + '\n');
  }
}
main();
