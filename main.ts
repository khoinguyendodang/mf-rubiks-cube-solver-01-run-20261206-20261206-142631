// Rubik's Cube solver for rubiks-cube-solver-01: Kociemba's two-phase search on the cubie model of the kit's checker,
// driven by an exact-length descent. For every cube it first takes any solution within 22 half turns, then repeatedly
// searches for one strictly shorter (21, 20, 19, ...) under a fixed node budget, so the answer is as short as this
// search can prove and two executions always answer the same bytes: budgets count search nodes, never the clock.
//
//   node main.ts                        with /input and /output
//   MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts    locally
//
// Phase 1 reaches the subgroup <U, D, R2, F2, L2, B2> (twist x slice and flip x slice pruning tables); phase 2 solves
// inside it (corner permutation x slice permutation and UD-edge permutation x slice permutation pruning tables).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- the cube model (cube.txt's notation)

const FACES = 'URFDLB';
const fi = (face: string, n: number) => 9 * FACES.indexOf(face) + n - 1;

/** Each corner's three facelets, in its solved orientation. */
const CORNER_FACELET: number[][] = [
  [fi('U', 9), fi('R', 1), fi('F', 3)], [fi('U', 7), fi('F', 1), fi('L', 3)],
  [fi('U', 1), fi('L', 1), fi('B', 3)], [fi('U', 3), fi('B', 1), fi('R', 3)],
  [fi('D', 3), fi('F', 9), fi('R', 7)], [fi('D', 1), fi('L', 9), fi('F', 7)],
  [fi('D', 7), fi('B', 9), fi('L', 7)], [fi('D', 9), fi('R', 9), fi('B', 7)],
];
/** Each edge's two facelets, in its solved orientation. */
const EDGE_FACELET: number[][] = [
  [fi('U', 6), fi('R', 2)], [fi('U', 8), fi('F', 2)], [fi('U', 4), fi('L', 2)], [fi('U', 2), fi('B', 2)],
  [fi('D', 6), fi('R', 8)], [fi('D', 2), fi('F', 8)], [fi('D', 4), fi('L', 8)], [fi('D', 8), fi('B', 8)],
  [fi('F', 6), fi('R', 4)], [fi('F', 4), fi('L', 6)], [fi('B', 6), fi('L', 4)], [fi('B', 4), fi('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

interface Cubie {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

/** The six face turns as cubie permutations and orientation changes (U, R, F, D, L, B). */
const BASIC: Cubie[] = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

const cloneCubie = (c: Cubie): Cubie => ({ cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() });

/** The state `a` followed by `b`. */
function mulCubie(a: Cubie, b: Cubie): Cubie {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let to = 0; to < 8; to++) {
    const from = b.cp[to];
    cp[to] = a.cp[from];
    co[to] = (a.co[from] + b.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = b.ep[to];
    ep[to] = a.ep[from];
    eo[to] = (a.eo[from] + b.eo[to]) % 2;
  }
  return { cp, co, ep, eo };
}

const SOLVED: Cubie = {
  cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

/** MOVES[face * 3 + power], power 0 a quarter turn, 1 a half, 2 a counter-quarter. */
const MOVES: Cubie[] = [];
for (let face = 0; face < 6; face++) {
  let turn: Cubie = cloneCubie(BASIC[face]);
  for (let power = 0; power < 3; power++) {
    MOVES.push(turn);
    turn = mulCubie(turn, BASIC[face]);
  }
}

/** The cubie state a facelet string names, or null when it names none. */
function fromFacelets(s: string): Cubie | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = cloneCubie(SOLVED);
  const seenC = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    let found = -1;
    for (let k = 0; k < 8; k++) if (CORNER_COLOR[k][0] === s[CORNER_FACELET[i][ori]] && CORNER_COLOR[k][1] === col1 && CORNER_COLOR[k][2] === col2) found = k;
    if (found < 0 || seenC[found]) return null;
    seenC[found] = 1;
    c.cp[i] = found;
    c.co[i] = ori;
  }
  const seenE = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let found = -1;
    let ori = 0;
    for (let k = 0; k < 12; k++) if (EDGE_COLOR[k][0] === a && EDGE_COLOR[k][1] === b) found = k;
    if (found < 0) {
      for (let k = 0; k < 12; k++) if (EDGE_COLOR[k][0] === b && EDGE_COLOR[k][1] === a) found = k;
      ori = 1;
    }
    if (found < 0 || seenE[found]) return null;
    seenE[found] = 1;
    c.ep[i] = found;
    c.eo[i] = ori;
  }
  return c;
}

/** Move `m`'s name (U, U2, U', R, ...). */
const moveName = (m: number) => FACES[(m / 3) | 0] + ["", '2', "'"][m % 3];

// ---------------------------------------------------------------- combinadics and permutations

const C: number[][] = [];
for (let n = 0; n <= 12; n++) {
  const row = new Array<number>(6).fill(0);
  row[0] = 1;
  for (let k = 1; k <= 5; k++) row[k] = n >= k ? C[n - 1][k - 1] + C[n - 1][k] : 0;
  C.push(row);
}

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

/** Lehmer rank of a permutation of 0..n-1. */
function rankPerm(p: ArrayLike<number>, n: number): number {
  let r = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    r = r * (n - i) + c;
  }
  return r;
}

/** The permutation of 0..n-1 of Lehmer rank `r`. */
function unrankPerm(r: number, n: number, out: number[]): void {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = (r / f) | 0;
    r -= k * f;
    out[i] = avail[k];
    avail.splice(k, 1);
  }
}

// ---------------------------------------------------------------- coordinates

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;

const getTwist = (co: ArrayLike<number>): number => {
  let v = 0;
  for (let i = 0; i < 7; i++) v = v * 3 + co[i];
  return v;
};
const setTwist = (co: number[], v: number): void => {
  let parity = 0;
  for (let i = 6; i >= 0; i--) {
    const o = v % 3;
    v = (v / 3) | 0;
    co[i] = o;
    parity += o;
  }
  co[7] = (3 - (parity % 3)) % 3;
};
const getFlip = (eo: ArrayLike<number>): number => {
  let v = 0;
  for (let i = 0; i < 11; i++) v = v * 2 + eo[i];
  return v;
};
const setFlip = (eo: number[], v: number): void => {
  let parity = 0;
  for (let i = 10; i >= 0; i--) {
    const o = v & 1;
    v >>= 1;
    eo[i] = o;
    parity += o;
  }
  eo[11] = (2 - (parity % 2)) % 2;
};

/** Which four positions hold the slice edges FR, FL, BL, BR (8..11), as a combination rank. */
const getSlice = (ep: ArrayLike<number>): number => {
  let v = 0;
  let j = 0;
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= 8) {
      v += C[i][j + 1];
      j++;
    }
  }
  return v;
};
/** An edge permutation with slice edges at the combination rank `v`'s positions. */
function setSlice(ep: number[], v: number): void {
  const pos = [-1, -1, -1, -1];
  let k = 3;
  for (let i = 11; i >= 0 && k >= 0; i--) {
    if (C[i][k + 1] <= v) {
      pos[k] = i;
      v -= C[i][k + 1];
      k--;
    }
  }
  const used = new Uint8Array(12);
  for (let j = 0; j < 4; j++) used[pos[j]] = 1;
  for (let j = 0; j < 4; j++) ep[pos[j]] = 8 + j;
  let next = 0;
  for (let i = 0; i < 12; i++) if (!used[i]) ep[i] = next++;
}

const SLICE_GOAL = getSlice(SOLVED.ep);

// ---------------------------------------------------------------- tables

/** Phase 2's moves: U, U2, U', R2, F2, D, D2, D', L2, B2 as move numbers, and their column in the phase-2 tables. */
const P2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const P2COL = new Int8Array(18).fill(-1);
for (let c = 0; c < 10; c++) P2COL[P2[c]] = c;
const IN2 = new Uint8Array(18);
for (let c = 0; c < 10; c++) IN2[P2[c]] = 1;

/** Allowed moves after a move of face `last` (6 for none): never the same face, opposite faces in one order only. */
const NEXT1: Int8Array[] = [];
for (let last = 0; last <= 6; last++) {
  const out: number[] = [];
  for (let face = 0; face < 6; face++) {
    if (last !== 6 && (face === last || face === last - 3)) continue;
    for (let p = 0; p < 3; p++) out.push(face * 3 + p);
  }
  NEXT1.push(Int8Array.from(out));
}
const NEXT2: Int8Array[] = [];
for (let last = 0; last <= 6; last++) {
  const out: number[] = [];
  for (let c = 0; c < 10; c++) {
    const face = (P2[c] / 3) | 0;
    if (last !== 6 && (face === last || face === last - 3)) continue;
    out.push(c);
  }
  NEXT2.push(Int8Array.from(out));
}

/** A cubie state packed for the search: cp at 0, co at 8, ep at 16, eo at 28. */
function solvedRaw(): Int8Array {
  const s = new Int8Array(40);
  for (let i = 0; i < 8; i++) s[i] = i;
  for (let i = 0; i < 12; i++) s[16 + i] = i;
  return s;
}
const TMP = new Int8Array(40);

/** Applies move `m` to the packed state `s`, in place. */
function applyRaw(s: Int8Array, m: number): void {
  const mv = MOVES[m];
  const mcp = mv.cp;
  const mco = mv.co;
  const mep = mv.ep;
  const meo = mv.eo;
  for (let to = 0; to < 8; to++) {
    const from = mcp[to];
    TMP[to] = s[from];
    TMP[8 + to] = (s[8 + from] + mco[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = mep[to];
    TMP[16 + to] = s[16 + from];
    TMP[28 + to] = (s[28 + from] + meo[to]) & 1;
  }
  for (let i = 0; i < 40; i++) s[i] = TMP[i];
}

function buildCoordTable(size: number, setter: (s: Int8Array, v: number) => void, getter: (s: Int8Array) => number): Int32Array {
  const table = new Int32Array(size * 18);
  const s = solvedRaw();
  for (let i = 0; i < size; i++) {
    setter(s, i);
    for (let face = 0; face < 6; face++) {
      for (let p = 0; p < 3; p++) {
        applyRaw(s, face * 3 + p);
        table[i * 18 + face * 3 + p] = getter(s);
      }
      applyRaw(s, face * 3);
    }
  }
  return table;
}

const coTmp = new Array<number>(8);
const eoTmp = new Array<number>(12);
const epTmp = new Array<number>(12);

let TW: Int32Array;
let FL: Int32Array;
let SL: Int32Array;
let TS: Uint8Array;
let FS: Uint8Array;
let CPM: Int32Array;
let EPM: Int32Array;
let SPM: Int32Array;
let CP_SP: Uint8Array;
let EP_SP: Uint8Array;

const P1_SIZE = N_TWIST * N_SLICE;
const P2_SIZE = 40320 * 24;
const queue = new Int32Array(P1_SIZE);

function bfsPrune(table: Uint8Array, goal: number, neighbors: (i: number, m: number) => number, nmoves: number): void {
  table.fill(255);
  table[goal] = 0;
  let head = 0;
  let tail = 0;
  queue[tail++] = goal;
  while (head < tail) {
    const i = queue[head++];
    const d = table[i] + 1;
    for (let m = 0; m < nmoves; m++) {
      const j = neighbors(i, m);
      if (table[j] === 255) {
        table[j] = d;
        queue[tail++] = j;
      }
    }
  }
}

function buildPermTables(): void {
  CPM = new Int32Array(40320 * 10);
  EPM = new Int32Array(40320 * 10);
  SPM = new Int32Array(24 * 10);
  const p8 = new Array<number>(8);
  const q8 = new Array<number>(8);
  const p4 = new Array<number>(4);
  const q4 = new Array<number>(4);
  for (let r = 0; r < 40320; r++) {
    unrankPerm(r, 8, p8);
    for (let c = 0; c < 10; c++) {
      const mv = MOVES[P2[c]];
      for (let to = 0; to < 8; to++) q8[to] = p8[mv.cp[to]];
      CPM[r * 10 + c] = rankPerm(q8, 8);
      for (let to = 0; to < 8; to++) q8[to] = p8[mv.ep[to]];
      EPM[r * 10 + c] = rankPerm(q8, 8);
    }
  }
  for (let r = 0; r < 24; r++) {
    unrankPerm(r, 4, p4);
    for (let c = 0; c < 10; c++) {
      const mv = MOVES[P2[c]];
      for (let to = 0; to < 4; to++) q4[to] = p4[mv.ep[8 + to] - 8];
      SPM[r * 10 + c] = rankPerm(q4, 4);
    }
  }
}

let tablesReady = false;

function initTables(): void {
  if (tablesReady) return;
  buildPermTables();
  TW = buildCoordTable(N_TWIST, (s, v) => {
    setTwist(coTmp, v);
    for (let i = 0; i < 8; i++) s[8 + i] = coTmp[i];
  }, (s) => getTwist(s.subarray(8, 16)));
  FL = buildCoordTable(N_FLIP, (s, v) => {
    setFlip(eoTmp, v);
    for (let i = 0; i < 12; i++) s[28 + i] = eoTmp[i];
  }, (s) => getFlip(s.subarray(28, 40)));
  SL = buildCoordTable(N_SLICE, (s, v) => {
    setSlice(epTmp, v);
    for (let i = 0; i < 12; i++) s[16 + i] = epTmp[i];
  }, (s) => getSlice(s.subarray(16, 28)));

  TS = new Uint8Array(P1_SIZE);
  FS = new Uint8Array(P1_SIZE);
  bfsPrune(TS, SLICE_GOAL, (i, m) => TW[((i / N_SLICE) | 0) * 18 + m] * N_SLICE + SL[(i % N_SLICE) * 18 + m], 18);
  bfsPrune(FS, SLICE_GOAL, (i, m) => FL[((i / N_SLICE) | 0) * 18 + m] * N_SLICE + SL[(i % N_SLICE) * 18 + m], 18);
  CP_SP = new Uint8Array(P2_SIZE);
  EP_SP = new Uint8Array(P2_SIZE);
  bfsPrune(CP_SP, 0, (i, c) => CPM[((i / 24) | 0) * 10 + c] * 24 + SPM[(i % 24) * 10 + c], 10);
  bfsPrune(EP_SP, 0, (i, c) => EPM[((i / 24) | 0) * 10 + c] * 24 + SPM[(i % 24) * 10 + c], 10);
  tablesReady = true;
}

// ---------------------------------------------------------------- the search

const h1 = (twist: number, flip: number, slice: number): number => {
  const a = TS[twist * N_SLICE + slice];
  const b = FS[flip * N_SLICE + slice];
  return a > b ? a : b;
};

let nodeSpent = 0;
let nodeLimit = 0;
let halted = false;
let totalLimit = 0;
let foundLen = -1;
let foundD1 = 0;
const path = new Int8Array(48);
const path2 = new Int8Array(48);
const levels: Int8Array[] = [];
for (let i = 0; i < 40; i++) levels.push(new Int8Array(40));
const spTmp = new Array<number>(4);
let rootTwist = 0;
let rootFlip = 0;
let rootSlice = 0;

/** Phase 2 inside the current total limit, from the G1 state the phase-1 path `d1` long reaches. */
function phase2Start(d1: number): boolean {
  const s = levels[d1];
  const cp = rankPerm(s.subarray(0, 8), 8);
  const ep8 = rankPerm(s.subarray(16, 24), 8);
  for (let i = 0; i < 4; i++) spTmp[i] = s[24 + i] - 8;
  const sp = rankPerm(spTmp, 4);
  const h2 = Math.max(CP_SP[cp * 24 + sp], EP_SP[ep8 * 24 + sp]);
  const maxD2 = totalLimit - d1;
  if (h2 > maxD2) return false;
  const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
  for (let d2 = h2; d2 <= maxD2; d2++) {
    if (dfs2(d1, 0, d2, cp, ep8, sp, last)) return true;
    if (halted) return true;
  }
  return false;
}

function dfs2(base: number, d2: number, togo: number, cp: number, ep8: number, sp: number, last: number): boolean {
  if (nodeSpent >= nodeLimit) {
    halted = true;
    return true;
  }
  nodeSpent++;
  const h = Math.max(CP_SP[cp * 24 + sp], EP_SP[ep8 * 24 + sp]);
  if (togo === 0) {
    if (h !== 0) return false;
    foundLen = base + d2;
    foundD1 = base;
    return true;
  }
  if (h > togo) return false;
  const next = NEXT2[last];
  for (let k = 0; k < next.length; k++) {
    const c = next[k];
    path2[d2] = P2[c];
    if (dfs2(base, d2 + 1, togo - 1, CPM[cp * 10 + c], EPM[ep8 * 10 + c], SPM[sp * 10 + c], (P2[c] / 3) | 0)) return true;
    if (halted) return true;
  }
  return false;
}

function dfs1(depth: number, togo: number, twist: number, flip: number, slice: number, last: number): boolean {
  if (nodeSpent >= nodeLimit) {
    halted = true;
    return true;
  }
  nodeSpent++;
  const dist = h1(twist, flip, slice);
  if (togo === 0) {
    if (dist !== 0) return false;
    if (depth !== 0 && IN2[path[depth - 1]]) return false;
    return phase2Start(depth);
  }
  if (dist > togo) return false;
  const next = NEXT1[last];
  const level = levels[depth + 1];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    path[depth] = m;
    level.set(levels[depth]);
    applyRaw(level, m);
    if (dfs1(depth + 1, togo - 1, TW[twist * 18 + m], FL[flip * 18 + m], SL[slice * 18 + m], (m / 3) | 0)) return true;
    if (halted) return true;
  }
  return false;
}

/** The shortest solution of at most `maxLen` moves the search finds within `budget` nodes, or null. */
function search(maxLen: number, budget: number): number[] | null {
  if (budget <= 0) return null;
  halted = false;
  foundLen = -1;
  totalLimit = maxLen;
  nodeLimit = nodeSpent + budget;
  const start = Math.max(h1(rootTwist, rootFlip, rootSlice), 0);
  for (let d1 = start; d1 <= maxLen; d1++) {
    if (dfs1(0, d1, rootTwist, rootFlip, rootSlice, 6)) break;
    if (halted) break;
  }
  if (foundLen < 0) return null;
  const out: number[] = [];
  for (let i = 0; i < foundD1; i++) out.push(path[i]);
  for (let i = 0; i < foundLen - foundD1; i++) out.push(path2[i]);
  return out;
}

// ---------------------------------------------------------------- driver

/** Any solution within 22 moves, then strictly shorter ones until the node budget is spent. */
function solveCube(cube: Cubie, budget: number): number[] | null {
  levels[0].set(solvedRaw());
  for (let i = 0; i < 8; i++) {
    levels[0][i] = cube.cp[i];
    levels[0][8 + i] = cube.co[i];
  }
  for (let i = 0; i < 12; i++) {
    levels[0][16 + i] = cube.ep[i];
    levels[0][28 + i] = cube.eo[i];
  }
  rootTwist = getTwist(cube.co);
  rootFlip = getFlip(cube.eo);
  rootSlice = getSlice(cube.ep);
  const spent0 = nodeSpent;
  const firstBudget = Math.min(budget, FIRST_PASS_NODES);
  let best = search(22, firstBudget);
  if (best === null) best = search(26, budget - (nodeSpent - spent0));
  while (best !== null && best.length > 0) {
    const left = budget - (nodeSpent - spent0);
    if (left <= 0 || best.length - 1 < h1(rootTwist, rootFlip, rootSlice)) break;
    const better = search(best.length - 1, left);
    if (better === null) break;
    best = better;
  }
  return best;
}

const FIRST_PASS_NODES = 400000;
const CUBE_NODES = 2500000;

function main(): void {
  initTables();
  const ids = readdirSync(INPUT).sort();
  for (const id of ids) {
    const text = readFileSync(join(INPUT, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(text);
    let solution: number[] | null = null;
    if (cube !== null) solution = solveCube(cube, CUBE_NODES);
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), (solution ?? []).map(moveName).join(' ') + '\n');
  }
}

main();
