// Rubik's Cube solver — Kociemba two-phase algorithm, written from scratch.
//
// Approach
// --------
// Phase 1 searches (iterative deepening, IDA*) for a sequence that reaches the
// subgroup G1 = <U, D, R2, L2, F2, B2>, i.e. all edges and corners oriented and the
// four middle-slice edges back in the middle slice. Phase 2 then solves inside G1
// with the ten moves U, U2, U', D, D2, D', R2, L2, F2, B2. For every phase-1
// solution found, phase 2 is searched (bounded by the current best total, so only
// strictly shorter totals are accepted) and the best total is kept. Phase-1 depth
// grows from its lower bound up to 12 while the node budget lasts.
//
// Coordinates and tables (all generated at runtime from the cubie model, nothing
// shipped as data):
//   phase 1: edge orientation (2048), corner orientation (2187), middle-slice
//            edge placement (495). Heuristic = max of the three combined pair
//            pruning tables Slice x Flip (495*2048), Slice x Twist (495*2187)
//            and Flip x Twist (2048*2187), built by breadth-first search over
//            the product spaces.
//   phase 2: corner permutation (40320), U/D edge permutation (40320), middle edge
//            permutation (24). Heuristic = max of the combined tables CP x MP and
//            EP x MP (40320*24 each), also built by breadth-first search.
//
// Determinism: the search is budgeted purely by node counts (never the wall
// clock), move order is fixed, and no randomness, clock, environment or file
// outside /bot, /input, /output is read as a source of variation. Two runs on
// the same set therefore write byte-identical output.
//
// Every candidate solution is verified by replaying it on the parsed cube before
// it is accepted, so only genuine solutions are ever written.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cubie model. Faces U, R, F, D, L, B; corners URF, UFL, ULB, UBR, DFR, DLF,
// DBL, DRB; edges UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR.
// A move object {cp, co, ep, eo} means: the new cubie at position `to` is the
// old cubie at position m.cp[to] (corners) / m.ep[to] (edges), with the
// orientation shift m.co[to] / m.eo[to] added. This is the convention of the
// kit's cube model (generator/subject/cube.mjs), which defines the 18 moves.
// ---------------------------------------------------------------------------

const FACES = 'URFDLB';

// The six basic quarter turns, as cubie permutations / orientation changes.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

const IDENTITY_MOVE = {
  cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

// Compose "a then b": (a*b).cp[to] = a.cp[b.cp[to]], etc.
function composeMove(a, b) {
  const cp = new Array(8); const co = new Array(8);
  const ep = new Array(12); const eo = new Array(12);
  for (let to = 0; to < 8; to++) { const f = b.cp[to]; cp[to] = a.cp[f]; co[to] = (a.co[f] + b.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { const f = b.ep[to]; ep[to] = a.ep[f]; eo[to] = (a.eo[f] + b.eo[to]) % 2; }
  return { cp, co, ep, eo };
}

// The 18 moves: move m = face*3 + power, power 0 = quarter, 1 = half, 2 = counter.
const MOVES = [];
for (let f = 0; f < 6; f++) {
  let cur = IDENTITY_MOVE;
  for (let p = 0; p < 3; p++) { cur = composeMove(cur, BASIC[f]); MOVES.push(cur); }
}
const MOVE_NAMES = [];
for (let f = 0; f < 6; f++) for (const s of ['', '2', "'"]) MOVE_NAMES.push(FACES[f] + s);

// The ten moves of the phase-2 subgroup G1, and their faces.
const G1_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const G1_FACES = [0, 0, 0, 3, 3, 3, 1, 4, 2, 5];

// Scratch arrays for applying a move in place.
const _scp = new Array(8); const _sco = new Array(8);
const _sep = new Array(12); const _seo = new Array(12);
function applyMoveTo(cp, co, ep, eo, m) {
  const mv = MOVES[m];
  for (let i = 0; i < 8; i++) { _scp[i] = cp[mv.cp[i]]; _sco[i] = (co[mv.cp[i]] + mv.co[i]) % 3; }
  for (let i = 0; i < 8; i++) { cp[i] = _scp[i]; co[i] = _sco[i]; }
  for (let i = 0; i < 12; i++) { _sep[i] = ep[mv.ep[i]]; _seo[i] = (eo[mv.ep[i]] + mv.eo[i]) % 2; }
  for (let i = 0; i < 12; i++) { ep[i] = _sep[i]; eo[i] = _seo[i]; }
}

// ---------------------------------------------------------------------------
// Facelet strings (Kociemba order, faces U, R, F, D, L, B, nine facelets each).
// ---------------------------------------------------------------------------

const CORNER_FACELET = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EDGE_FACELET = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function toFacelets(cube) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + cube.co[i]) % 3]] = CORNER_COLOR[cube.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + cube.eo[i]) % 2]] = EDGE_COLOR[cube.ep[i]][n];
  return out.join('');
}

function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array(8); const co = new Array(8);
  const ep = new Array(12); const eo = new Array(12);
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cp[i] = j; co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]]; const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    ep[i] = j; eo[i] = o;
  }
  const cube = { cp, co, ep, eo };
  if (toFacelets(cube) !== s) return null;
  return cube;
}

function isSolvedCube(cp, co, ep, eo) {
  for (let i = 0; i < 8; i++) if (cp[i] !== i || co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (ep[i] !== i || eo[i] !== 0) return false;
  return true;
}

function verifySolution(cube, moves) {
  const cp = cube.cp.slice(); const co = cube.co.slice();
  const ep = cube.ep.slice(); const eo = cube.eo.slice();
  for (const m of moves) applyMoveTo(cp, co, ep, eo, m);
  return isSolvedCube(cp, co, ep, eo);
}

// ---------------------------------------------------------------------------
// Coordinates.
// ---------------------------------------------------------------------------

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
// Binomial coefficients C[n][k] for n <= 12.
const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push(new Array(13).fill(0));
  BINOM[n][0] = 1;
  for (let k = 1; k <= n; k++) BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}

// Edge orientation: bits of the first 11 edges (the 12th follows from parity).
function flipOf(eo) {
  let f = 0;
  for (let i = 0; i < 11; i++) f |= eo[i] << i;
  return f;
}

// Corner orientation: base-3 digits of the first 7 corners (the 8th follows).
function twistOf(co) {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}

// Middle-slice placement: combinadic rank of the 4 positions holding edges 8..11,
// flipped so the solved state (middle edges at positions 8, 9, 10, 11) is 0.
function sliceOf(ep) {
  let idx = 0; let k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { idx += BINOM[i][k + 1]; k++; }
  return 494 - idx;
}

// Lehmer code of a permutation of 0..n-1.
function permIndexOf(a, n) {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let c = 0; const ai = a[i];
    for (let j = i + 1; j < n; j++) if (a[j] < ai) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}

// Corner permutation index (0..40319).
function cpIndex(cp) { return permIndexOf(cp, 8); }

// Permutation index of the 8 U/D edges in slots 0..7 (0..40319).
function ep8Index(ep) {
  let idx = 0;
  for (let i = 0; i < 8; i++) {
    let c = 0; const v = ep[i];
    for (let j = i + 1; j < 8; j++) if (ep[j] < v) c++;
    idx += c * FACT[7 - i];
  }
  return idx;
}

// Permutation index of the 4 middle edges in slots 8..11 (0..23).
function mpIndex(ep) {
  let idx = 0;
  for (let i = 0; i < 4; i++) {
    let c = 0; const v = ep[8 + i];
    for (let j = i + 1; j < 4; j++) if (ep[8 + j] < v) c++;
    idx += c * FACT[3 - i];
  }
  return idx;
}

// Lehmer decode: permutation of 0..n-1 with the given index.
function permFromIndex(idx, n, out) {
  let mask = (1 << n) - 1;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (idx / f) | 0;
    idx -= q * f;
    let cnt = -1; let bit = -1;
    for (let b = 0; b < n; b++) if (mask & (1 << b)) { cnt++; if (cnt === q) { bit = b; break; } }
    out[i] = bit;
    mask &= ~(1 << bit);
  }
}

// Unrank a slice index into the 4 sorted positions of the middle edges.
function sliceUnrank(idx, out) {
  let rem = 494 - idx;
  for (let k = 3; k >= 0; k--) {
    const maxP = k === 3 ? 11 : out[k + 1] - 1;
    let p = k;
    while (p < maxP && BINOM[p + 1][k + 1] <= rem) p++;
    out[k] = p;
    rem -= BINOM[p][k + 1];
  }
}

// ---------------------------------------------------------------------------
// Move tables and pruning tables, generated at runtime.
// ---------------------------------------------------------------------------

let flipMove; let twistMove; let sliceMove; // phase 1: [state * 18 + move]
let cpMove; let epMove; let mpMove;         // phase 2: [state * 10 + move-in-G1]
let sliceFlipPrun; let sliceTwistPrun;     // phase 1 heuristic tables
let flipTwistPrun;                          // phase 1 heuristic table (flip x twist)
let cpMpPrun; let epMpPrun;                 // phase 2 heuristic tables

// All 40320 permutations of 8 elements, by Lehmer index, as a flat table.
const PERM8 = new Uint8Array(40320 * 8);
const PERM4 = new Uint8Array(24 * 4);
{
  const tmp = new Array(8);
  for (let i = 0; i < 40320; i++) { permFromIndex(i, 8, tmp); for (let j = 0; j < 8; j++) PERM8[i * 8 + j] = tmp[j]; }
  for (let i = 0; i < 24; i++) { permFromIndex(i, 4, tmp); for (let j = 0; j < 4; j++) PERM4[i * 4 + j] = tmp[j]; }
}

function buildMoveTables() {
  const cp = [0, 1, 2, 3, 4, 5, 6, 7]; const co = [0, 0, 0, 0, 0, 0, 0, 0];
  const ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]; const eo = new Array(12);
  const wcp = new Array(8); const wco = new Array(8);
  const wep = new Array(12); const weo = new Array(12);
  const fresh = (rcp, rco, rep, reo) => {
    for (let j = 0; j < 8; j++) { wcp[j] = rcp[j]; wco[j] = rco[j]; }
    for (let j = 0; j < 12; j++) { wep[j] = rep[j]; weo[j] = reo[j]; }
  };

  // Edge orientation move table (2048 x 18).
  flipMove = new Int16Array(2048 * 18);
  for (let i = 0; i < 2048; i++) {
    let s = 0;
    for (let j = 0; j < 11; j++) { eo[j] = (i >> j) & 1; s += eo[j]; }
    eo[11] = s & 1;
    for (let m = 0; m < 18; m++) {
      fresh(cp, co, ep, eo);
      applyMoveTo(wcp, wco, wep, weo, m);
      flipMove[i * 18 + m] = flipOf(weo);
    }
  }

  // Corner orientation move table (2187 x 18).
  twistMove = new Int16Array(2187 * 18);
  for (let i = 0; i < 2187; i++) {
    let v = i; let s = 0;
    for (let j = 0; j < 7; j++) { co[j] = v % 3; s += co[j]; v = (v / 3) | 0; }
    co[7] = (3 - (s % 3)) % 3;
    for (let j = 0; j < 12; j++) eo[j] = 0;
    for (let m = 0; m < 18; m++) {
      fresh(cp, co, ep, eo);
      applyMoveTo(wcp, wco, wep, weo, m);
      twistMove[i * 18 + m] = twistOf(wco);
    }
  }

  // Middle-slice placement move table (495 x 18).
  sliceMove = new Int16Array(495 * 18);
  {
    const pos = new Array(4);
    for (let i = 0; i < 495; i++) {
      sliceUnrank(i, pos);
      let mid = 0; let other = 0;
      for (let j = 0; j < 12; j++) {
        if (mid < 4 && j === pos[mid]) { ep[j] = 8 + mid; mid++; }
        else { ep[j] = other; other++; }
      }
      for (let j = 0; j < 8; j++) co[j] = 0;
      for (let j = 0; j < 12; j++) eo[j] = 0;
      for (let m = 0; m < 18; m++) {
        fresh(cp, co, ep, eo);
        applyMoveTo(wcp, wco, wep, weo, m);
        sliceMove[i * 18 + m] = sliceOf(wep);
      }
    }
    for (let j = 0; j < 12; j++) ep[j] = j; // restore identity
  }

  // Phase-2 move tables (10 G1 moves each). Corner / U-D edge permutation
  // indices run to 40319, past Int16 range, so these are Int32.
  cpMove = new Int32Array(40320 * 10);
  epMove = new Int32Array(40320 * 10);
  mpMove = new Int16Array(24 * 10);
  {
    const ncp = new Array(8); const nco = [0, 0, 0, 0, 0, 0, 0, 0];
    const nep = new Array(12); const neo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let i = 0; i < 40320; i++) {
      for (let j = 0; j < 8; j++) ncp[j] = PERM8[i * 8 + j];
      for (let j = 0; j < 12; j++) nep[j] = j;
      for (let k = 0; k < 10; k++) {
        fresh(ncp, nco, nep, neo);
        applyMoveTo(wcp, wco, wep, weo, G1_MOVES[k]);
        cpMove[i * 10 + k] = permIndexOf(wcp, 8);
      }
    }
    for (let i = 0; i < 40320; i++) {
      for (let j = 0; j < 8; j++) nep[j] = PERM8[i * 8 + j];
      for (let j = 8; j < 12; j++) nep[j] = j;
      for (let j = 0; j < 8; j++) ncp[j] = j;
      for (let k = 0; k < 10; k++) {
        fresh(ncp, nco, nep, neo);
        applyMoveTo(wcp, wco, wep, weo, G1_MOVES[k]);
        epMove[i * 10 + k] = ep8Index(wep);
      }
    }
    for (let i = 0; i < 24; i++) {
      for (let j = 0; j < 8; j++) nep[j] = j;
      for (let j = 0; j < 4; j++) nep[8 + j] = 8 + PERM4[i * 4 + j];
      for (let j = 0; j < 8; j++) ncp[j] = j;
      for (let k = 0; k < 10; k++) {
        fresh(ncp, nco, nep, neo);
        applyMoveTo(wcp, wco, wep, weo, G1_MOVES[k]);
        mpMove[i * 10 + k] = mpIndex(wep);
      }
    }
  }
}

// Breadth-first search over a product of two coordinates: state = a * nB + b.
// Returns an Int8Array of depths from (0, 0); unreachable states stay -1 (they
// never occur for a real cube, since the search visits exactly the reachable set).
function bfsCombined(moveA, nA, moveB, nB, nMoves) {
  const N = nA * nB;
  const prun = new Int8Array(N);
  prun.fill(-1);
  prun[0] = 0;
  const queue = new Int32Array(N);
  let head = 0; let tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const s = queue[head++];
    const a = (s / nB) | 0;
    const b = s - a * nB;
    const d = prun[s] + 1;
    const baseA = a * nMoves;
    const baseB = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const t = moveA[baseA + m] * nB + moveB[baseB + m];
      if (prun[t] < 0) { prun[t] = d; queue[tail++] = t; }
    }
  }
  return prun;
}

function buildPruningTables() {
  sliceFlipPrun = bfsCombined(sliceMove, 495, flipMove, 2048, 18);
  sliceTwistPrun = bfsCombined(sliceMove, 495, twistMove, 2187, 18);
  flipTwistPrun = bfsCombined(flipMove, 2048, twistMove, 2187, 18);
  cpMpPrun = bfsCombined(cpMove, 40320, mpMove, 24, 10);
  epMpPrun = bfsCombined(epMove, 40320, mpMove, 24, 10);
}

// Phase-1 heuristic: max of the three combined pair pruning tables.
function h1(flip, twist, slice) {
  const a = sliceFlipPrun[slice * 2048 + flip];
  const b = sliceTwistPrun[slice * 2187 + twist];
  const c = flipTwistPrun[flip * 2187 + twist];
  let m = a > b ? a : b;
  return c > m ? c : m;
}

// Phase-2 heuristic: max of the two combined pruning tables.
function h2(cp, ep, mp) {
  const a = cpMpPrun[cp * 24 + mp];
  const b = epMpPrun[ep * 24 + mp];
  return a > b ? a : b;
}

// ---------------------------------------------------------------------------
// Search. All budgets are node counts, so the run is deterministic.
// ---------------------------------------------------------------------------

// Global node budget for the whole run (phase-1 + phase-2 nodes, all cubes).
const TOTAL_NODE_LIMIT = 100000000;
// Nodes a single phase-2 call may spend.
const P2_CALL_CAP = 50000;
// Deepest phase-1 depth searched.
const MAX_D1 = 12;
// Deepest phase-2 depth searched.
const MAX_D2 = 18;
// Stop searching a cube once a solution this short (or shorter) is found.
const GOOD_ENOUGH = 15;

let nodeCount = 0;    // nodes spent so far in this run
let nodeLimit = 0;    // absolute node cap for the cube currently being solved

let curCube = null;   // cube currently being solved
let bestTotal = Infinity;
let bestMoves = null;

const p1Stack = new Int8Array(14);
const p2Stack = new Int8Array(22);
let p2Limit = 0;
let p2CallNodes = 0;
let p2Cap = 0;

// Move-order rule used in both phases: never turn the same face twice in a
// row (two turns on one face always merge into one), and for a pair of
// opposite faces only one order is allowed (U/D, R/L, F/B commute, so the
// other order reaches the same state). With faces numbered U=0, R=1, F=2,
// D=3, L=4, B=5, the allowed order is the larger face index first. Any
// sequence reaching a given state has a canonical form of equal or shorter
// length satisfying this rule, so restricting to canonical sequences loses no
// shortest solution.
function moveAllowed(face, prevFace) {
  if (face === prevFace) return false;
  if (prevFace >= 0 && (face + 3) % 6 === prevFace && face > prevFace) return false;
  return true;
}

// Phase-2 IDA* search from a G1 state (cp, ep, mp), up to maxDepth moves.
// Returns an array of move numbers, or null. Bounded by callCap nodes.
function searchPhase2(cpi, epi, mpi, maxDepth, callCap) {
  p2CallNodes = 0;
  p2Cap = callCap;
  const h0 = h2(cpi, epi, mpi);
  if (h0 < 0) return null; // unreachable coordinate pair: no solution from here
  for (let d = h0; d <= maxDepth; d++) {
    p2Limit = d;
    if (dfs2(cpi, epi, mpi, 0, -1)) return Array.from(p2Stack.slice(0, d));
    if (p2CallNodes >= p2Cap || nodeCount >= nodeLimit) return null;
  }
  return null;
}

function dfs2(cp, ep, mp, depth, prevFace) {
  if (p2CallNodes >= p2Cap || nodeCount >= nodeLimit) return false;
  p2CallNodes++;
  nodeCount++;
  const rem = p2Limit - depth;
  if (h2(cp, ep, mp) > rem) return false;
  if (rem === 0) return cp === 0 && ep === 0 && mp === 0;
  for (let k = 0; k < 10; k++) {
    const f = G1_FACES[k];
    if (!moveAllowed(f, prevFace)) continue;
    p2Stack[depth] = G1_MOVES[k];
    if (dfs2(cpMove[cp * 10 + k], epMove[ep * 10 + k], mpMove[mp * 10 + k], depth + 1, f)) return true;
    if (p2CallNodes >= p2Cap || nodeCount >= nodeLimit) return false;
  }
  return false;
}

// Called for every phase-1 solution found (a G1 state reached in d1 moves).
function onPhase1(d1) {
  const cp = curCube.cp.slice(); const co = curCube.co.slice();
  const ep = curCube.ep.slice(); const eo = curCube.eo.slice();
  for (let i = 0; i < d1; i++) applyMoveTo(cp, co, ep, eo, p1Stack[i]);
  const cpi = cpIndex(cp);
  const epi = ep8Index(ep);
  const mpi = mpIndex(ep);
  const h = h2(cpi, epi, mpi);
  if (d1 + h >= bestTotal) return; // cannot improve on the current best
  const limit2 = Math.min(bestTotal === Infinity ? MAX_D2 : bestTotal - d1 - 1, MAX_D2);
  if (limit2 < h) return;
  const sol2 = searchPhase2(cpi, epi, mpi, limit2, P2_CALL_CAP);
  if (sol2 === null) return;
  const moves = Array.from(p1Stack.slice(0, d1)).concat(sol2);
  if (verifySolution(curCube, moves)) { bestTotal = moves.length; bestMoves = moves; }
}

// Phase-1 depth-first search to exactly maxD1 moves.
function dfs1(flip, twist, slice, depth, prevFace, maxD1) {
  if (nodeCount >= nodeLimit) return;
  nodeCount++;
  const rem = maxD1 - depth;
  if (h1(flip, twist, slice) > rem) return;
  if (rem === 0) {
    if (flip === 0 && twist === 0 && slice === 0) onPhase1(depth);
    return;
  }
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (!moveAllowed(f, prevFace)) continue;
    p1Stack[depth] = m;
    dfs1(flipMove[flip * 18 + m], twistMove[twist * 18 + m], sliceMove[slice * 18 + m], depth + 1, f, maxD1);
    if (nodeCount >= nodeLimit) return;
  }
}

// Solve one cube. Returns an array of move numbers, or null if the budget ran
// out before any solution was found.
function solveCube(cube) {
  curCube = cube;
  bestTotal = Infinity;
  bestMoves = null;
  const flip0 = flipOf(cube.eo);
  const twist0 = twistOf(cube.co);
  const slice0 = sliceOf(cube.ep);
  const lb1 = h1(flip0, twist0, slice0);
  for (let d1 = lb1; d1 <= MAX_D1; d1++) {
    if (nodeCount >= nodeLimit) break;
    if (bestTotal <= GOOD_ENOUGH) break;
    dfs1(flip0, twist0, slice0, 0, -1, d1);
  }
  return bestMoves;
}

// Emergency fallback: a wider search with its own small reserved budget, used
// only if the main search found nothing (should not happen in practice).
function solveCubeFallback(cube) {
  curCube = cube;
  bestTotal = Infinity;
  bestMoves = null;
  const flip0 = flipOf(cube.eo);
  const twist0 = twistOf(cube.co);
  const slice0 = sliceOf(cube.ep);
  const lb1 = h1(flip0, twist0, slice0);
  const savedLimit = nodeLimit;
  nodeLimit = nodeCount + 2000000;
  for (let d1 = lb1; d1 <= MAX_D1 + 1; d1++) {
    if (nodeCount >= nodeLimit) break;
    dfs1(flip0, twist0, slice0, 0, -1, d1);
    if (bestMoves !== null) break;
  }
  nodeLimit = savedLimit;
  return bestMoves;
}

// ---------------------------------------------------------------------------
// Main: read every instance, solve it, write its solution.
// ---------------------------------------------------------------------------

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  buildMoveTables();
  buildPruningTables();

  const ids = readdirSync(I).sort();
  const n = ids.length;
  for (let k = 0; k < n; k++) {
    const id = ids[k];
    const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
    // Fair share of the remaining global budget for this cube, capped by the
    // global limit. Deterministic: depends only on node counts.
    const remaining = TOTAL_NODE_LIMIT - nodeCount;
    const fairShare = Math.floor(remaining / (n - k));
    nodeLimit = Math.min(nodeCount + fairShare, TOTAL_NODE_LIMIT);
    let moves = solveCube(cube);
    if (moves === null) moves = solveCubeFallback(cube);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), (moves ?? []).map((m) => MOVE_NAMES[m]).join(' ') + '\n');
  }
}

main();
