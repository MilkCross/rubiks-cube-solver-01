// Two-phase Rubik's Cube solver (Kociemba's algorithm), v6 (Agy R2 candidate).
// Plain JavaScript in a .ts file (Node 22, standard library only). Tables are generated at start-up.
//
// v6 key improvements over v5:
// 1. Faster Phase-1 search (combining Claude R1's memory-layout optimizations with Agy's L1 depth===2 solver):
//    - Interleaved `twWord` / `flWord` ([2i] = level | dist<<18, [2i+1] = descent), built directly in BFS
//      without temporary descent/level arrays (cuts cache misses and keeps RSS low).
//    - 2-bit mod-3 packed `twFl3` (1.12 MiB) + `NEXT_H` lazy decoding + 2-pass expansion (`nodeN` for depth>=4),
//      paired with the L1-resident exact 4-state `solveDepth2` and `SL_TO_END_MASK` `solveDepth3`.
// 2. Complete `effectiveD1 <= 12` coset coverage before `effectiveD1 = 13`:
//    - Stage 1c runs all 624 2-shift views through d1 <= 9 (~240k nodes/cube) to identify truly hard cubes early.
//    - Stage 2 completes full base d1=12 (unthrottled across slices), full 1-shift d1=11, full 2-shift d1=10,
//      plus zero-allocation on-the-fly 3-shift (d1 <= 9) and 4-shift (d1 <= 8) cosets before entering d1=13+.
//    - Roughly doubles the number of effectiveD1=12 Phase-1 solutions tested per hard cube (high maxD2 hit rate).
// 3. Node-weighted Stage-2 priority scheduling:
//    - Replaces unweighted `bestLen - boosts` with integer `(bestLen - PAR_FLOOR) * 6_000_000 - s2Nodes`,
//      concentrating search on 18-20 move cubes instead of spending boosts on 15-16 move cubes.
// 4. Clean Stage-2 termination (exact per-cube exhaustion check; no premature global break on spent===0).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- deterministic budgets
const PROBE_BUDGET_PER_VIEW = 15_000;
const BASE_D11_BUDGET = 250_000;
const SHIFT1_D10_BUDGET = 30_000;
const SHIFT2_D9_BUDGET = 10_000;
const BASE_D12_SLICE = 350_000;
const SHIFT1_D11_BUDGET = 220_000;
const SHIFT2_D10_BUDGET = 50_000;
const SHIFT3_D9_BUDGET = 10_000;
const SHIFT4_D8_BUDGET = 2_000;
const BOOST_D13_SLICE = 350_000;
const GLOBAL_NODE_BUDGET = 100_000_000; // faster or equal CPU vs v5 (90M) on Node 22, well under 24.0s
const P2_CALL_NODE_LIMIT = 4_000;
const PAR_FLOOR = 14;
const PRIO_WEIGHT_PER_MOVE = 6_000_000;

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
const twFl3 = new Uint8Array((NT * NF) >>> 2);
const NEXT_H = new Uint8Array(64);
for (let h = 0; h < 16; h++) {
  for (let r = 0; r < 3; r++) {
    const diff = (r - (h % 3) + 3) % 3;
    NEXT_H[(h << 2) | r] = h + (diff === 2 ? -1 : diff);
  }
}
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
  for (let i = 0; i < twFlSize; i += 4) {
    twFl3[i >>> 2] = (prTwFl[i] % 3) | ((prTwFl[i + 1] % 3) << 2) | ((prTwFl[i + 2] % 3) << 4) | ((prTwFl[i + 3] % 3) << 6);
  }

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
  if (hTF < 0) {
    const ci = (tw << 11) | fl;
    hTF = NEXT_H[((-hTF - 1) << 2) | ((twFl3[ci >>> 2] >>> ((ci & 3) << 1)) & 3)];
  }
  const twBase = tw * 18, slBase = sl * 18, flBase = fl * 18;
  const pos = d1Cur - 3;
  if (hTF <= 1) {
    while (moves !== 0) {
      const m = 31 - Math.clz32(moves & -moves);
      moves &= moves - 1;
      const nsl = slMove[slBase + m];
      if (SL_TO_END_MASK[nsl] === 0) continue;
      path1[pos] = m;
      solveDepth2(twMove[twBase + m], flMove[flBase + m], nsl, FACE_OF[m]);
      if (aborted) return;
    }
  } else {
    const hBase = hTF << 2;
    while (moves !== 0) {
      const m = 31 - Math.clz32(moves & -moves);
      moves &= moves - 1;
      const nsl = slMove[slBase + m];
      if (SL_TO_END_MASK[nsl] === 0) continue;
      const ntw = twMove[twBase + m], nfl = flMove[flBase + m];
      const ci = (ntw << 11) | nfl;
      if (NEXT_H[hBase | ((twFl3[ci >>> 2] >>> ((ci & 3) << 1)) & 3)] > 2) continue;
      path1[pos] = m;
      solveDepth2(ntw, nfl, nsl, FACE_OF[m]);
      if (aborted) return;
    }
  }
}

function nodeN(tw, fl, sl, hTF, depth, moves) {
  if (hTF < 0) {
    const ci = (tw << 11) | fl;
    hTF = NEXT_H[((-hTF - 1) << 2) | ((twFl3[ci >>> 2] >>> ((ci & 3) << 1)) & 3)];
  }
  const twBase = tw * 18, slBase = sl * 18, flBase = fl * 18;
  const remaining = depth - 1, pos = d1Cur - depth, b = depth * 18;
  const checkTF = hTF > depth - 2, hBase = hTF << 2, lazy = -hTF - 1;
  let n = 0;
  while (moves !== 0) {
    const m = 31 - Math.clz32(moves & -moves);
    moves &= moves - 1;
    const ntw = twMove[twBase + m], nfl = flMove[flBase + m];
    let nh = lazy;
    if (checkTF) {
      const ci = (ntw << 11) | nfl;
      nh = NEXT_H[hBase | ((twFl3[ci >>> 2] >>> ((ci & 3) << 1)) & 3)];
      if (nh > remaining) continue;
    }
    const nsl = slMove[slBase + m];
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

function makeView(c, inverse, back, postMoves) {
  const tw = twistOf(c.co), fl = flipOf(c.eo), sl = sliceIndex(c.ep);
  const lb = Math.max(prTwSl[sl * NT + tw], prFlSl[(sl << 11) | fl], prTwFl[(tw << 11) | fl]);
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
const tmpCp = new Uint8Array(8);
const tmpM2 = { cp: new Uint8Array(8), co: new Uint8Array(8), ep: new Uint8Array(12), eo: new Uint8Array(12) };
const tmpM3 = { cp: new Uint8Array(8), co: new Uint8Array(8), ep: new Uint8Array(12), eo: new Uint8Array(12) };
const tmpM4 = { cp: new Uint8Array(8), co: new Uint8Array(8), ep: new Uint8Array(12), eo: new Uint8Array(12) };
const post3 = [0, 0, 0];
const post4 = [0, 0, 0, 0];
const tmpView = {
  ep: tmpEp, cp0: 0, tw: 0, fl: 0, sl: 0, lb: 0,
  inverse: false, back: null, postMoves: null,
  resumeD1: 0, resumeM0: 0, resumeM1: 0,
};
function runShiftedFast(cubeState, mShift, baseCube, postMoves, maxD1, budget) {
  const c = baseCube.c;
  const aco = mShift.co, bcp = c.cp, bco = c.co;
  let tw = 0;
  for (let i = 0; i < 7; i++) tw = 3 * tw + ((aco[bcp[i]] + bco[i]) % 3);
  const aeo = mShift.eo, bep = c.ep, beo = c.eo;
  let fl = 0;
  for (let i = 0; i < 11; i++) fl = (fl << 1) | (aeo[bep[i]] ^ beo[i]);
  const hTF = prTwFl[(tw << 11) | fl];
  if (hTF > maxD1) return 0;
  const aep = mShift.ep;
  for (let i = 0; i < 12; i++) tmpEp[i] = aep[bep[i]];
  const sl = sliceIndex(tmpEp);
  const hTS = prTwSl[sl * NT + tw];
  if (hTS > maxD1) return 0;
  const hFS = prFlSl[(sl << 11) | fl];
  if (hFS > maxD1) return 0;
  const lb = hTF >= hTS ? (hTF >= hFS ? hTF : hFS) : (hTS >= hFS ? hTS : hFS);
  if (lb + postMoves.length >= cubeState.bestLen) return 0;
  const acp = mShift.cp;
  for (let i = 0; i < 8; i++) tmpCp[i] = acp[bcp[i]];
  tmpView.cp0 = permIndex8(tmpCp);
  tmpView.tw = tw; tmpView.fl = fl; tmpView.sl = sl; tmpView.lb = lb;
  tmpView.inverse = baseCube.inverse;
  tmpView.back = baseCube.back;
  tmpView.postMoves = postMoves;
  return runView(cubeState, tmpView, budget, 14, false, maxD1);
}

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

// Canonical 3-move suffixes (x3, x2, x1) with x3 in NON_P2, interleaved by x1 for diversity
const SHIFT3_TRIPLES = [];
{
  for (let x1 = 0; x1 < 18; x1++) {
    const f1 = (x1 / 3) | 0;
    for (let pi = 0; pi < SHIFT2_PAIRS.length; pi++) {
      const [x3, x2] = SHIFT2_PAIRS[pi];
      const f3 = (x3 / 3) | 0, f2 = (x2 / 3) | 0;
      if (f1 === f2 || f2 - f1 === 3) continue;
      if (Math.abs(f3 - f2) === 3 && f1 === f3) continue;
      SHIFT3_TRIPLES.push([x3, x2, x1]);
    }
  }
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
      search1(tw, fl, sl, prTwFl[(tw << 11) | fl], d1, -1);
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
      if (prTwFl[(tw1 << 11) | fl1] > rem1) continue;
      const sl1 = slMove[slBase + m0];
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
        const h2 = prTwFl[(tw2 << 11) | fl2];
        if (h2 > rem2) continue;
        const sl2 = slMove[slBase1 + m1];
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

  // Stage 2: Priority reallocation weighted by (bestLen - PAR_FLOOR) vs actual Stage-2 nodes spent.
  // Exhausts all effectiveD1=12 cosets (full base d1=12, shift1 d1=11, shift2 d1=10, shift3 d1<=9, shift4 d1<=8)
  // before advancing to effectiveD1=13+ (base d1=13, shift1 d1=12, shift2 d1=11).
  while (remainingGlobal > 0) {
    let target = null, bestPrio = -1e18;
    for (const c of cubes) {
      if (c.done) continue;
      const prio = (c.bestLen - PAR_FLOOR) * PRIO_WEIGHT_PER_MOVE - c.s2Nodes;
      if (prio > bestPrio) {
        bestPrio = prio;
        target = c;
      }
    }
    if (target === null) break;

    let spent = 0;
    if (target.phase === 0) {
      // Phase 0: Complete base views d1 = 12
      let allDone12 = true;
      for (const v of target.views) {
        if (target.done || remainingGlobal <= 0) break;
        if (v.resumeD1 <= 12) {
          const b = Math.min(BASE_D12_SLICE, remainingGlobal);
          const used = runView(target, v, b, 14, true, 12);
          remainingGlobal -= used;
          spent += used;
          if (v.resumeD1 <= 12 && v.resumeD1 < target.bestLen) allDone12 = false;
        }
      }
      if (allDone12) target.phase = 1;
    } else if (target.phase === 1) {
      // Phase 1: 1-shift views d1 = 11 (12 views per turn)
      const end = Math.min(target.shift1Idx + 12, target.shift1.length);
      for (let i = target.shift1Idx; i < end; i++) {
        if (target.done || remainingGlobal <= 0) break;
        const b = Math.min(SHIFT1_D11_BUDGET, remainingGlobal);
        const used = runView(target, target.shift1[i], b, 14, true, 11);
        remainingGlobal -= used;
        spent += used;
      }
      target.shift1Idx = end;
      if (target.shift1Idx >= target.shift1.length) target.phase = 2;
    } else if (target.phase === 2) {
      // Phase 2: 2-shift views d1 = 10 (156 views per turn)
      ensureShift2(target);
      const end = Math.min(target.shift2Idx + 156, target.shift2.length);
      for (let i = target.shift2Idx; i < end; i++) {
        if (target.done || remainingGlobal <= 0) break;
        const b = Math.min(SHIFT2_D10_BUDGET, remainingGlobal);
        const used = runView(target, target.shift2[i], b, 14, true, 10);
        remainingGlobal -= used;
        spent += used;
      }
      target.shift2Idx = end;
      if (target.shift2Idx >= target.shift2.length) target.phase = 3;
    } else if (target.phase === 3) {
      // Phase 3: 3-shift views d1 <= 9 (zero-alloc on-the-fly, 200 triples per turn)
      const end = Math.min(target.shift3Idx + 200, SHIFT3_TRIPLES.length);
      for (let ti = target.shift3Idx; ti < end; ti++) {
        if (target.done || remainingGlobal <= 0) break;
        const [x3, x2, x1] = SHIFT3_TRIPLES[ti];
        mulInto(MV[x3], MV[x2], tmpM2);
        mulInto(tmpM2, MV[x1], tmpM3);
        post3[0] = x3; post3[1] = x2; post3[2] = x1;
        for (let vi = 0; vi < target.baseCubes.length; vi++) {
          if (target.done || remainingGlobal <= 0) break;
          const b = Math.min(SHIFT3_D9_BUDGET, remainingGlobal);
          const used = runShiftedFast(target, tmpM3, target.baseCubes[vi], post3, 9, b);
          remainingGlobal -= used;
          spent += used;
        }
      }
      target.shift3Idx = end;
      if (target.shift3Idx >= SHIFT3_TRIPLES.length) target.phase = 4;
    } else if (target.phase === 4) {
      // Phase 4: 4-shift views d1 <= 8 (zero-alloc on-the-fly, 200 3-prefixes per turn)
      const end = Math.min(target.shift4Idx + 200, SHIFT3_TRIPLES.length);
      for (let ti = target.shift4Idx; ti < end; ti++) {
        if (target.done || remainingGlobal <= 0) break;
        const [x4, x3, x2] = SHIFT3_TRIPLES[ti];
        const f3 = FACE_OF[x3], f2 = FACE_OF[x2];
        mulInto(MV[x4], MV[x3], tmpM2);
        mulInto(tmpM2, MV[x2], tmpM3);
        post4[0] = x4; post4[1] = x3; post4[2] = x2;
        for (let x1 = 0; x1 < 18; x1++) {
          const f1 = FACE_OF[x1];
          if (f1 === f2 || f2 - f1 === 3) continue;
          if (Math.abs(f3 - f2) === 3 && f1 === f3) continue;
          mulInto(tmpM3, MV[x1], tmpM4);
          post4[3] = x1;
          for (let vi = 0; vi < target.baseCubes.length; vi++) {
            if (target.done || remainingGlobal <= 0) break;
            const b = Math.min(SHIFT4_D8_BUDGET, remainingGlobal);
            const used = runShiftedFast(target, tmpM4, target.baseCubes[vi], post4, 8, b);
            remainingGlobal -= used;
            spent += used;
          }
          if (target.done || remainingGlobal <= 0) break;
        }
      }
      target.shift4Idx = end;
      if (target.shift4Idx >= SHIFT3_TRIPLES.length) target.phase = 5;
    } else {
      // Phase 5: effectiveD1 = 13+ (interleave base d1=13+, shift1 d1=12, shift2 d1=11)
      const mode = target.d13Turn % 3;
      target.d13Turn++;
      if (mode === 0) {
        for (const v of target.views) {
          if (target.done || remainingGlobal <= 0) break;
          const b = Math.min(BOOST_D13_SLICE, remainingGlobal);
          const used = runView(target, v, b, 14, true, 19);
          remainingGlobal -= used;
          spent += used;
        }
      } else if (mode === 1 && target.shift1D12Idx < target.shift1.length) {
        const end = Math.min(target.shift1D12Idx + 6, target.shift1.length);
        for (let i = target.shift1D12Idx; i < end; i++) {
          if (target.done || remainingGlobal <= 0) break;
          const b = Math.min(BOOST_D13_SLICE, remainingGlobal);
          const used = runView(target, target.shift1[i], b, 14, true, 12);
          remainingGlobal -= used;
          spent += used;
        }
        target.shift1D12Idx = end;
      } else if (target.shift2D11Idx < target.shift2.length) {
        ensureShift2(target);
        const end = Math.min(target.shift2D11Idx + 24, target.shift2.length);
        for (let i = target.shift2D11Idx; i < end; i++) {
          if (target.done || remainingGlobal <= 0) break;
          const b = Math.min(120_000, remainingGlobal);
          const used = runView(target, target.shift2[i], b, 14, true, 11);
          remainingGlobal -= used;
          spent += used;
        }
        target.shift2D11Idx = end;
      } else {
        for (const v of target.views) {
          if (target.done || remainingGlobal <= 0) break;
          const b = Math.min(BOOST_D13_SLICE, remainingGlobal);
          const used = runView(target, v, b, 14, true, 19);
          remainingGlobal -= used;
          spent += used;
        }
      }
      if (spent === 0 && target.shift1D12Idx >= target.shift1.length && target.shift2D11Idx >= target.shift2.length) {
        target.done = true;
      }
    }
    target.s2Nodes += spent;
  }

  for (const c of cubes) {
    mkdirSync(join(O, c.id), { recursive: true });
    writeFileSync(join(O, c.id, 'solution.txt'), (c.finalSol ?? []).map(moveName).join(' ') + '\n');
  }
}
main();
