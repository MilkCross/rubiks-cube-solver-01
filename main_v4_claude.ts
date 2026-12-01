// Two-phase Rubik's Cube solver (Kociemba's algorithm), v4 (Claude R1) on top of v3.
// Plain JavaScript in a .ts file (Node 22, standard library only). Tables are generated at start-up.
//
// v4 changes (search order and node accounting identical to v3 at equal budget; byte-identical output at 100M):
// - Phase-1 search is memory-latency bound. Distance is packed into the level-mask word and the descent mask
//   sits next to it (twWord/flWord), prTwFl is held as a 2-bit mod-3 table decoded relative to the parent's
//   exact distance (lazily when the parent has >= 2 slack), and each node expands in two passes so the
//   children's cache misses overlap. ~12% less CPU per node; the saving buys a 112M (was 100M) budget.
// - Stage 2: a cube with no remaining work is retired instead of ending reallocation for all cubes.
//
// v3 key improvements over v2:
// 1. Faster table build (~1.1s vs ~3.3s) & lower memory (~115MiB vs ~180MiB):
//    - Allocation-free move table generation + cpMove1 (18-move corner perm table).
//    - prTwFl indexed as (tw << 11) | fl without 35.8MiB descent/level masks; checked inline after twSl & flSl masks.
// 2. Faster search1 & phase2:
//    - Inline depth === 1 in search1 with NON_P2_MASK (eliminates depth === 0 calls and P2-ending branches).
//    - Fast phase2 pre-check using cpMove1 + prCpMin[cp] before touching edges or permIndex.
//    - Phase-2 per-call node cap + maxD2 cap during probe to prevent a single bad phase-1 leaf from burning a view's budget.
// 3. Multi-stage deterministic search with cube-level budget reallocation & exact root-branch resumption:
//    - Stage 0: quick probe across all 6 views per cube to tighten bestLen early.
//    - Stage 1: baseline search across all cubes, early-stopping cubes at <= 14 moves (guaranteed 1000 pts since par >= 14).
//    - Stage 2: deterministic reallocation of remaining global node pool to the cubes with the longest current solutions,
//      resuming each view exactly at its interrupted (d1, rootMove) without repeating completed branches.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- deterministic budgets
// Note: depth===1 inlining means each search1 call corresponds to more work than v2's depth===0 counting.
// Budgets are calibrated for ~14-16s local (1 CPU) -> ~3.5-4x safety margin under the 60s server limit.
const PROBE_BUDGET_PER_VIEW = 15_000;
const BASE_BUDGET_PER_VIEW = 400_000;
const BOOST_BUDGET_PER_VIEW = 500_000;
const GLOBAL_NODE_BUDGET = 112_000_000; // total recursive visits across all 10 cubes (all stages)
const P2_CALL_NODE_LIMIT = 4_000;      // max search2 visits for a single phase-1 solution
const PAR_FLOOR = 14;                  // scramble length is 16..18 => par is 14..16; <=14 is always 1000 pts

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
// ---------------------------------------------------------------- tables
const twMove = new Uint16Array(NT * 18), flMove = new Uint16Array(NF * 18), slMove = new Uint16Array(NS * 18);
const P2M = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const cpMove1 = new Uint16Array(NP * 18);
const cpMove2 = new Uint16Array(NP * 10), udMove2 = new Uint16Array(NP * 10), spMove2 = new Uint8Array(24 * 10);
const twWord = new Uint32Array(2 * NT * NS), flWord = new Uint32Array(2 * NF * NS);
const prCpMin = new Uint8Array(NP).fill(255);
let prTwSl, prFlSl, prTwFl, prCpSp, prUdSp;
// prTwFl packed as distance mod 3 (1.1 MiB instead of 4.5 MiB, so it stays cache-resident during search).
// A move changes the distance by at most 1, so a child's exact distance is NEXT_H[(parentH << 2) | childMod3].
const twFl3 = new Uint8Array((NT * NF) >>> 2);
const NEXT_H = new Int8Array(32 * 4).fill(99);
for (let h = 0; h < 32; h++) for (let c = 0; c < 3; c++) {
  const d = (c - (h % 3) + 3) % 3;
  NEXT_H[(h << 2) | c] = d === 0 ? h : d === 1 ? h + 1 : h - 1;
}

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

  // BFS pruning tables (separate masks are build-time only; search uses the interleaved twWord/flWord)
  const twistDescent = new Uint32Array(NT * NS), twistLevel = new Uint32Array(NT * NS);
  const flipDescent = new Uint32Array(NF * NS), flipLevel = new Uint32Array(NF * NS);
  const queue = new Int32Array(NT * NF);

  // 1. prTwFl indexed as (tw << 11) | fl (no bitmasks -> fast build & -35.8 MiB RAM)
  prTwFl = new Uint8Array(NT * NF).fill(255);
  prTwFl[0] = 0; queue[0] = 0;
  let head = 0, tail = 1;
  while (head < tail) {
    const idx = queue[head++];
    const fl = idx & 2047, tw = idx >>> 11;
    const d = prTwFl[idx] + 1;
    const flBase = fl * 18, twBase = tw * 18;
    for (let m = 0; m < 18; m++) {
      const ni = (twMove[twBase + m] << 11) | flMove[flBase + m];
      if (prTwFl[ni] === 255) { prTwFl[ni] = d; queue[tail++] = ni; }
    }
  }

  for (let i = 0; i < NT * NF; i++) twFl3[i >>> 2] |= (prTwFl[i] % 3) << ((i & 3) << 1);

  function bfsTable(nA, nB, nm, mvA, mvB, descent = null, level = null) {
    const size = nA * nB, t = new Uint8Array(size).fill(255);
    t[0] = 0; queue[0] = 0; head = 0; tail = 1;
    while (head < tail) {
      const idx = queue[head++];
      const a = idx % nA, b = (idx - a) / nA;
      const d = t[idx] + 1, dm1 = d - 1;
      const aBase = a * nm, bBase = b * nm;
      let closer = 0, noFarther = 0;
      for (let m = 0; m < nm; m++) {
        const ni = mvB[bBase + m] * nA + mvA[aBase + m];
        const previous = t[ni];
        if (previous === 255) { t[ni] = d; queue[tail++] = ni; }
        else if (descent !== null && previous < d) {
          noFarther |= 1 << m;
          if (previous < dm1) closer |= 1 << m;
        }
      }
      if (descent !== null) {
        descent[idx] = closer;
        level[idx] = noFarther;
      }
    }
    return t;
  }

  function bfsTablePow2(nA, shiftA, nB, nm, mvA, mvB, descent = null, level = null) {
    const maskA = nA - 1;
    const size = nA * nB, t = new Uint8Array(size).fill(255);
    t[0] = 0; queue[0] = 0; head = 0; tail = 1;
    while (head < tail) {
      const idx = queue[head++];
      const a = idx & maskA, b = idx >>> shiftA;
      const d = t[idx] + 1, dm1 = d - 1;
      const aBase = a * nm, bBase = b * nm;
      let closer = 0, noFarther = 0;
      for (let m = 0; m < nm; m++) {
        const ni = (mvB[bBase + m] << shiftA) | mvA[aBase + m];
        const previous = t[ni];
        if (previous === 255) { t[ni] = d; queue[tail++] = ni; }
        else if (descent !== null && previous < d) {
          noFarther |= 1 << m;
          if (previous < dm1) closer |= 1 << m;
        }
      }
      if (descent !== null) {
        descent[idx] = closer;
        level[idx] = noFarther;
      }
    }
    return t;
  }

  prTwSl = bfsTable(NT, NS, 18, twMove, slMove, twistDescent, twistLevel);
  prFlSl = bfsTablePow2(NF, 11, NS, 18, flMove, slMove, flipDescent, flipLevel);
  // Search-time layout: [2i] = level mask | distance << 18, [2i + 1] = descent mask, so one cache line
  // per projection serves the distance, the slack-1 mask and the slack-0 mask of a visit.
  for (let i = 0; i < NT * NS; i++) { twWord[2 * i] = twistLevel[i] | (prTwSl[i] << 18); twWord[2 * i + 1] = twistDescent[i]; }
  for (let i = 0; i < NF * NS; i++) { flWord[2 * i] = flipLevel[i] | (prFlSl[i] << 18); flWord[2 * i + 1] = flipDescent[i]; }
  prCpSp = bfsTable(NP, 24, 10, cpMove2, spMove2);
  prUdSp = bfsTable(NP, 24, 10, udMove2, spMove2);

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
let d1Cur = 0, maxD2Cap = 99;
const FACE_OF = new Int8Array(18); for (let m = 0; m < 18; m++) FACE_OF[m] = (m / 3) | 0;
const ALLOW = [];
for (let pf = -1; pf < 6; pf++) {
  const l = [];
  for (let m = 0; m < 18; m++) { const f = FACE_OF[m]; if (f !== pf && f + 3 !== pf) l.push(m); }
  ALLOW.push(Int8Array.from(l));
}
const ALLOW_MASK = ALLOW.map((moves) => moves.reduce((mask, m) => mask | (1 << m), 0));
const P2IDX = new Int8Array(18).fill(-1); P2M.forEach((m, k) => { P2IDX[m] = k; });
const P2FACE = P2M.map((m) => (m / 3) | 0);
const NON_P2_MASK = (() => { let mask = 0; for (let m = 0; m < 18; m++) if (P2IDX[m] < 0) mask |= 1 << m; return mask; })();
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
  // Fast corner-only check using cpMove1 + prCpMin before touching edges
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
      bestLen = total; bestSol = sol;
      return;
    }
    if (aborted || p2Aborted) return;
  }
}

// hTF >= 0: exact twFl distance of this node. hTF < 0: not decoded yet; the parent's exact distance is -hTF - 1.
function search1(tw, fl, sl, hTF, depth, pf) {
  if (nodes === nodeLimit) { aborted = true; return; }
  nodes++;
  if (depth === 1) {
    // Final phase-1 move must be a non-P2 move reaching (tw=0, fl=0, sl=0)
    const twIndex = sl * NT + tw, flIndex = (sl << 11) | fl;
    const ti = twIndex << 1, fi = flIndex << 1;
    if ((twWord[ti] >>> 18) !== 1 || (flWord[fi] >>> 18) !== 1) return;
    let moves = ALLOW_MASK[pf + 1] & NON_P2_MASK & twWord[ti + 1] & flWord[fi + 1];
    const pos = d1Cur - 1;
    while (moves !== 0) {
      const m = 31 - Math.clz32(moves & -moves);
      moves &= moves - 1;
      let maxD2 = bestLen - 1 - d1Cur;
      if (maxD2 < 0) return;
      if (bestLen < 30 && maxD2 > maxD2Cap) maxD2 = maxD2Cap;
      path1[pos] = m;
      phase2(maxD2);
      if (aborted) return;
    }
    return;
  }
  // Level words carry the distance in bits 18..; ANDing them into an 18-bit move mask never adds bits.
  const ti = (sl * NT + tw) << 1, fi = ((sl << 11) | fl) << 1;
  const tA = twWord[ti], fA = flWord[fi];
  const twSlack = depth - (tA >>> 18), flSlack = depth - (fA >>> 18);
  let moves = ALLOW_MASK[pf + 1];
  if (twSlack === 0) moves &= twWord[ti + 1];
  else if (twSlack === 1) moves &= tA;
  if (flSlack === 0) moves &= flWord[fi + 1];
  else if (flSlack === 1) moves &= fA;
  if (moves === 0) return;
  if (depth === 2) node2(tw, fl, sl, hTF, moves);
  else nodeN(tw, fl, sl, hTF, depth, moves);
}

// Per-depth scratch for the two-pass expansion. Pass 1 computes every child's move mask with independent
// loads (so cache misses overlap); pass 2 counts and expands children in exactly the same order as a
// plain recursive search, so node accounting, abort points and outputs are unchanged.
const SC_M = new Int32Array(21 * 18), SC_TW = new Int32Array(21 * 18), SC_FL = new Int32Array(21 * 18);
const SC_SL = new Int32Array(21 * 18), SC_H = new Int32Array(21 * 18), SC_CM = new Int32Array(21 * 18);

function resolveH(tw, fl, hTF) {
  if (hTF >= 0) return hTF;
  const ci = (tw << 11) | fl;
  return NEXT_H[((-hTF - 1) << 2) | ((twFl3[ci >>> 2] >>> ((ci & 3) << 1)) & 3)];
}

// Node with depth >= 3 whose visit is already counted and whose move mask is non-zero.
function nodeN(tw, fl, sl, hTF, depth, moves) {
  hTF = resolveH(tw, fl, hTF);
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
      // < 2 moves of slack: the child's twFl distance must be checked (and is then known exactly)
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
    if (remaining === 2) node2(SC_TW[k], SC_FL[k], SC_SL[k], SC_H[k], cm);
    else nodeN(SC_TW[k], SC_FL[k], SC_SL[k], SC_H[k], remaining, cm);
    if (aborted) return;
  }
}

// Node with depth === 2 (visit counted, mask non-zero). twSlack/flSlack already guarantee prTwSl <= 1 and
// prFlSl <= 1 for every move in `moves`; when nsl !== 0 both are strictly 1, so only the final
// non-P2 descent masks matter and depth===1 recursion is inlined.
function node2(tw, fl, sl, hTF, moves) {
  hTF = resolveH(tw, fl, hTF);
  const twBase = tw * 18, slBase = sl * 18, flBase = fl * 18;
  const pos = d1Cur - 2, pos1 = d1Cur - 1, b = 2 * 18, hBase = hTF << 2;
  let n = 0;
  while (moves !== 0) {
    const m = 31 - Math.clz32(moves & -moves);
    moves &= moves - 1;
    const ntw = twMove[twBase + m], nfl = flMove[flBase + m];
    const ci = (ntw << 11) | nfl;
    if (NEXT_H[hBase | ((twFl3[ci >>> 2] >>> ((ci & 3) << 1)) & 3)] > 1) continue;
    const nsl = slMove[slBase + m];
    const m1s = nsl === 0 ? 0 :
      ALLOW_MASK[FACE_OF[m] + 1] & NON_P2_MASK & twWord[((nsl * NT + ntw) << 1) + 1] & flWord[(((nsl << 11) | nfl) << 1) + 1];
    const k = b + n++;
    SC_M[k] = m; SC_CM[k] = m1s;
  }
  for (let i = 0; i < n; i++) {
    if (nodes === nodeLimit) { aborted = true; return; }
    nodes++;
    let m1s = SC_CM[b + i];
    if (m1s === 0) continue;
    path1[pos] = SC_M[b + i];
    while (m1s !== 0) {
      const m1 = 31 - Math.clz32(m1s & -m1s);
      m1s &= m1s - 1;
      let maxD2 = bestLen - 1 - d1Cur;
      if (maxD2 < 0) return;
      if (bestLen < 30 && maxD2 > maxD2Cap) maxD2 = maxD2Cap;
      path1[pos1] = m1;
      phase2(maxD2);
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

// Build the 6 views for a cube once so multi-stage passes don't re-conjugate
function prepareCube(id, str, original) {
  if (!original) return { id, original: null, bestLen: 0, finalSol: null, done: true, views: [] };
  if (isSolved(original)) return { id, original, bestLen: 0, finalSol: [], done: true, views: [] };
  const views = [];
  let rotated = str;
  let faceMap = [0, 1, 2, 3, 4, 5];
  for (let r = 0; r < 3; r++) {
    const cube = r === 0 ? original : fromFacelets(rotated);
    const back = new Array(6);
    for (let f = 0; f < 6; f++) back[faceMap[f]] = f;
    for (const inverse of [false, true]) {
      const c = inverse ? inv(cube) : cube;
      const tw = twistOf(c.co), fl = flipOf(c.eo), sl = sliceIndex(c.ep);
      const lb = Math.max(prTwSl[sl * NT + tw], prFlSl[sl * NF + fl], prTwFl[(tw << 11) | fl]);
      views.push({
        ep: Uint8Array.from(c.ep),
        cp0: permIndex8(c.cp),
        tw, fl, sl, lb,
        inverse, back,
        // Exact resumption state for main/boost passes (2-move prefix (m0, m1))
        resumeD1: lb,
        resumeM0: 0,
        resumeM1: 0,
      });
    }
    if (r < 2) {
      const { str: next, faceTo } = conjFacelets(rotated, ROT_URF_TO);
      rotated = next;
      faceMap = faceMap.map((f) => faceTo[f]);
    }
  }
  return { id, original, bestLen: 30, finalSol: null, done: false, views, boosts: 0 };
}

// Run one view with a node budget, updating cubeState.bestLen/finalSol.
// Returns actual nodes consumed.
function runView(cubeState, view, budget, d2Cap, allowResume) {
  if (budget <= 0 || cubeState.done) return 0;
  S_ep = view.ep;
  S_cp0 = view.cp0;
  bestLen = cubeState.bestLen;
  bestSol = null;
  nodes = 0;
  nodeLimit = budget;
  aborted = false;
  maxD2Cap = d2Cap;

  const { tw, fl, sl, lb } = view;
  const startD1 = allowResume ? view.resumeD1 : lb;

  for (let d1 = startD1; d1 < 20 && d1 < bestLen; d1++) {
    d1Cur = d1;
    if (d1 === 0) {
      if (tw === 0 && fl === 0 && sl === 0) {
        let maxD2 = bestLen - 1;
        if (bestLen < 30 && maxD2 > maxD2Cap) maxD2 = maxD2Cap;
        phase2(maxD2);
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

    // 2-move prefix loop (m0, m1) so resume jumps cleanly past completed subtrees even at d1=13..14
    const twIndex = sl * NT + tw, flIndex = sl * NF + fl;
    const twSlack = d1 - prTwSl[twIndex], flSlack = d1 - prFlSl[flIndex];
    let moves0 = ALLOW_MASK[0];
    if (twSlack === 0) moves0 &= twWord[2 * twIndex + 1];
    else if (twSlack === 1) moves0 &= twWord[2 * twIndex];
    if (flSlack === 0) moves0 &= flWord[2 * flIndex + 1];
    else if (flSlack === 1) moves0 &= flWord[2 * flIndex];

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

      const twIdx1 = sl1 * NT + tw1, flIdx1 = sl1 * NF + fl1;
      const twS1 = rem1 - prTwSl[twIdx1], flS1 = rem1 - prFlSl[flIdx1];
      let moves1 = ALLOW_MASK[FACE_OF[m0] + 1];
      if (twS1 === 0) moves1 &= twWord[2 * twIdx1 + 1];
      else if (twS1 === 1) moves1 &= twWord[2 * twIdx1];
      if (flS1 === 0) moves1 &= flWord[2 * flIdx1 + 1];
      else if (flS1 === 1) moves1 &= flWord[2 * flIdx1];

      const twBase1 = tw1 * 18, slBase1 = sl1 * 18, flBase1 = fl1 * 18;
      const startM1 = (allowResume && d1 === view.resumeD1 && m0 === view.resumeM0) ? view.resumeM1 : 0;
      for (let m1 = startM1; m1 < 18; m1++) {
        if ((moves1 & (1 << m1)) === 0) continue;
        const tw2 = twMove[twBase1 + m1], fl2 = flMove[flBase1 + m1];
        if (prTwFl[(tw2 << 11) | fl2] > rem2) continue;
        const sl2 = slMove[slBase1 + m1];
        path1[1] = m1;
        search1(tw2, fl2, sl2, prTwFl[(tw2 << 11) | fl2], rem2, FACE_OF[m1]);
        if (aborted) {
          if (allowResume) { view.resumeD1 = d1; view.resumeM0 = m0; view.resumeM1 = m1; }
          completedAll = false;
          break;
        }
        if (d1 >= bestLen) { completedAll = false; break; }
      }
      if (aborted || d1 >= bestLen) { completedAll = false; break; }
    }
    if (aborted) break;
    if (completedAll && allowResume) {
      view.resumeD1 = d1 + 1;
      view.resumeM0 = 0;
      view.resumeM1 = 0;
    }
  }

  if (bestSol !== null) {
    const seq = view.inverse ? bestSol.slice().reverse().map(invMove) : bestSol;
    const candidate = seq.map((m) => view.back[FACE_OF[m]] * 3 + (m % 3));
    if (isSolved(applySeq(cubeState.original, candidate))) {
      cubeState.bestLen = bestLen;
      cubeState.finalSol = candidate;
      if (bestLen <= PAR_FLOOR) cubeState.done = true;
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

  // Stage 0: Quick probe on all 6 views of every cube to get a tight bestLen early
  for (const c of cubes) {
    if (c.done) continue;
    for (const v of c.views) {
      if (c.done || remainingGlobal <= 0) break;
      const b = Math.min(PROBE_BUDGET_PER_VIEW, remainingGlobal);
      remainingGlobal -= runView(c, v, b, 10, false);
    }
  }

  // Stage 1: Baseline search across all cubes (exact resumption enabled)
  for (const c of cubes) {
    if (c.done) continue;
    for (const v of c.views) {
      if (c.done || remainingGlobal <= 0) break;
      const b = Math.min(BASE_BUDGET_PER_VIEW, remainingGlobal);
      remainingGlobal -= runView(c, v, b, 11, true);
    }
  }

  // Stage 2: Reallocate remaining global budget to cubes with the highest priority (bestLen - boosts)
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
    for (const v of target.views) {
      if (target.done || remainingGlobal <= 0) break;
      const b = Math.min(BOOST_BUDGET_PER_VIEW, remainingGlobal);
      const used = runView(target, v, b, 11, true);
      remainingGlobal -= used;
      spent += used;
    }
    // A cube whose views are all exhausted (resume depth >= bestLen) consumes nothing: retire it instead of
    // ending Stage 2 for every other cube (v3 stopped the whole reallocation loop here).
    if (spent === 0) target.done = true;
  }

  for (const c of cubes) {
    mkdirSync(join(O, c.id), { recursive: true });
    writeFileSync(join(O, c.id, 'solution.txt'), (c.finalSol ?? []).map(moveName).join(' ') + '\n');
  }
}
main();
