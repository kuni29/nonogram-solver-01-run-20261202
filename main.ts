// Nonogram solver: exact DP line propagation + iterated belief propagation
// (weighted arrangement counting) + adaptive probing/decimation DFS.
//
// Deterministic: every decision is driven by work counters and fixed
// tie-breaks, never by the wall clock or randomness, so two executions write
// the same bytes. The one wall budget is shared across the set by work, not
// by time.
//
// Cells: 0 unknown, 1 filled, 2 empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const DEBUG = process.env.MAKEFUN_DEBUG === '1';

// Beliefs are clamped to [PLO, PHI] so arrangement weights never underflow.
const PLO = 0.005;
const PHI = 0.995;

// Work counter: a boolean line DP costs 1, a weighted one costs 3.
let work = 0;
let workLimit = 0;
let nodeLimit = 0;

// Scratch reused across line solves. Sized for the largest line (70) and the
// largest clue count we meet; grown on demand.
const scratch = {
  emptyBefore: new Int32Array(128),
  filledBefore: new Int32Array(128),
  fwd: new Uint8Array(64 * 128),
  bwd: new Uint8Array(64 * 128),
  fwdC: new Float64Array(64 * 128),
  bwdC: new Float64Array(64 * 128),
  preF: new Float64Array(128),
  fillDiff: new Float64Array(256),
  canEmpty: new Uint8Array(128),
  fillMark: new Int32Array(129),
};

function ensureScratch(L, k) {
  if (L + 1 > scratch.emptyBefore.length) {
    const n = L + 64;
    scratch.emptyBefore = new Int32Array(n);
    scratch.filledBefore = new Int32Array(n);
    scratch.canEmpty = new Uint8Array(n);
    scratch.fillMark = new Int32Array(n + 1);
    scratch.preF = new Float64Array(n);
    scratch.fillDiff = new Float64Array(n + 1);
  }
  if ((k + 1) * (L + 2) > scratch.fwd.length) {
    const n = (k + 1) * (L + 2) + 1024;
    scratch.fwd = new Uint8Array(n);
    scratch.bwd = new Uint8Array(n);
    scratch.fwdC = new Float64Array(n);
    scratch.bwdC = new Float64Array(n);
  }
}

function prefixCounts(line) {
  const L = line.length;
  const { emptyBefore, filledBefore } = scratch;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
}

// Exact line solve: writes the cells every arrangement agrees on into `out`
// (UNKNOWN where arrangements disagree). Returns false on contradiction.
function solveLine(line, clue, out) {
  work++;
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  prefixCounts(line);
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = scratch;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const W2 = L + 2;
  // Scratch is reused across calls: zero the rows this call uses, including
  // the boundary cells fwd[j][0] and bwd[j][L] that the loops never write.
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  // fwd[j*W1+i]: blocks 0..j-1 fit in [0,i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j*W2+i]: blocks j..k-1 fit in [i,L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { canEmpty[c] = 0; continue; }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { ce = 1; break; }
    }
    canEmpty[c] = ce;
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Weighted arrangement-count marginals for one line: outProb[c] = fraction of
// the line's arrangements (consistent with known cells, weighted by wFill)
// that fill cell c. Known cells get 0/1. Returns false when no arrangement
// fits. wFill[c] is the belief that cell c is filled (clamped by caller);
// wEmpty = 1 - wFill.
function weightedLineMarginals(line, clue, wFill, outProb) {
  work += 3;
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  prefixCounts(line);
  const { emptyBefore, filledBefore, fwdC, bwdC, preF } = scratch;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  preF[0] = 1;
  for (let i = 0; i < L; i++) preF[i + 1] = preF[i] * wFill[i];
  const blockW = (s, e) => preF[e] / preF[s];
  const wE = (i) => 1 - wFill[i];
  const W1 = L + 1;
  const W2 = L + 2;
  fwdC.fill(0, 0, (k + 1) * W1);
  bwdC.fill(0, 0, (k + 1) * W2);
  // fwdC[0][i]: product of wEmpty over [0,i) when no FILLED there.
  fwdC[0] = 1;
  for (let i = 1; i <= L; i++) fwdC[i] = line[i - 1] === FILLED ? 0 : fwdC[i - 1] * wE(i - 1);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fwdC[base + i - 1] * wE(i - 1) : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        const bw = blockW(s, i);
        v += j === 1 ? fwdC[s] * bw : s >= 1 && line[s - 1] !== FILLED ? fwdC[prev + s - 1] * wE(s - 1) * bw : 0;
      }
      fwdC[base + i] = v;
    }
  }
  const total = fwdC[k * W1 + L];
  if (!(total > 0)) return false;
  // bwdC[k][i]: product of wEmpty over [i,L) when no FILLED there.
  bwdC[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) {
    bwdC[k * W2 + i] = line[i] === FILLED ? 0 : wE(i) * bwdC[k * W2 + i + 1];
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? bwdC[base + i + 1] * wE(i) : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        const bw = blockW(i, e);
        v += j === k - 1 ? bwdC[k * W2 + e] * bw : e < L && line[e] !== FILLED ? bwdC[next + e + 1] * wE(e) * bw : 0;
      }
      bwdC[base + i] = v;
    }
  }
  // fillSum[c]: sum over placements covering c. Each placement (j,s) adds
  // the same value to every cell in [s,e): distribute with a difference
  // array, so the marginals cost O(k*L) per line instead of O(k*L^2).
  const { fillDiff } = scratch;
  fillDiff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (!noEmpty(s, e)) continue;
      const left = j === 0
        ? s === 0 ? 1 : line[s - 1] !== FILLED ? fwdC[s - 1] * wE(s - 1) : 0
        : s === 0 ? 0 : line[s - 1] !== FILLED ? fwdC[j * W1 + s - 1] * wE(s - 1) : 0;
      if (!left) continue;
      const right = j === k - 1
        ? e === L ? 1 : line[e] !== FILLED ? bwdC[k * W2 + e + 1] * wE(e) : 0
        : e >= L ? 0 : line[e] !== FILLED ? bwdC[(j + 1) * W2 + e + 1] * wE(e) : 0;
      if (!right) continue;
      const v = left * blockW(s, e) * right;
      fillDiff[s] += v;
      fillDiff[e] -= v;
    }
  }
  let fillRun = 0;
  for (let c = 0; c < L; c++) {
    fillRun += fillDiff[c];
    if (line[c] === FILLED) { outProb[c] = 1; continue; }
    if (line[c] === EMPTY) { outProb[c] = 0; continue; }
    const fillSum = fillRun;
    let emptySum = 0;
    for (let j = 0; j <= k; j++) {
      emptySum += fwdC[j * W1 + c] * bwdC[j * W2 + c + 1] * wE(c);
    }
    const s = fillSum + emptySum;
    outProb[c] = s > 0 ? fillSum / s : 0.5;
  }
  return true;
}

// Puzzle: {width, height, rows, cols}.
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Propagate to a fixed point on grid (in place). Returns 'solved' | 'stuck' |
// 'contradiction'. Only lines dirty at entry (or touched by a change) rerun;
// with no dirty set given, every line starts dirty.
function propagate(p, grid, dirty = null) {
  const { width: W, height: H, rows, cols } = p;
  const rowDirty = dirty ? dirty.r : new Uint8Array(H).fill(1);
  const colDirty = dirty ? dirty.c : new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (work > workLimit) return 'stuck';
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (work > workLimit) return 'stuck';
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// One belief-propagation sweep: row marginals (weighted by current beliefs)
// and column marginals, combined by odds product into `belief` (in place).
// Returns false when some line has no arrangement, else the largest change.
function bpSweep(p, grid, belief) {
  const { width: W, height: H, rows, cols } = p;
  const rowBuf = new Int8Array(W);
  const rowW = new Float64Array(W);
  const rowProb = new Float64Array(W);
  const colBuf = new Int8Array(H);
  const colW = new Float64Array(H);
  const colProb = new Float64Array(H);
  const rowP = new Float64Array(W * H).fill(-1);
  const colP = new Float64Array(W * H).fill(-1);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const c = y * W + x;
      rowBuf[x] = grid[c];
      rowW[x] = grid[c] === FILLED ? 1 : grid[c] === EMPTY ? PLO : belief[c];
    }
    if (!weightedLineMarginals(rowBuf, rows[y], rowW, rowProb)) return false;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) rowP[y * W + x] = rowProb[x];
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      const c = y * W + x;
      colBuf[y] = grid[c];
      colW[y] = grid[c] === FILLED ? 1 : grid[c] === EMPTY ? PLO : belief[c];
    }
    if (!weightedLineMarginals(colBuf, cols[x], colW, colProb)) return false;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) colP[y * W + x] = colProb[y];
    }
  }
  let maxDelta = 0;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const a = Math.min(Math.max(rowP[i], 1e-4), 1 - 1e-4);
    const b = Math.min(Math.max(colP[i], 1e-4), 1 - 1e-4);
    const o = (a / (1 - a)) * (b / (1 - b));
    const nb = Math.min(Math.max(o / (1 + o), PLO), PHI);
    const d = Math.abs(nb - belief[i]);
    if (d > maxDelta) maxDelta = d;
    belief[i] = nb;
  }
  return maxDelta;
}

// Trial: set one cell, propagate a copy (only its row and column start
// dirty). Returns {grid, status}.
function trial(p, grid, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const r = new Uint8Array(p.height);
  const c = new Uint8Array(p.width);
  r[(cell / p.width) | 0] = 1;
  c[cell % p.width] = 1;
  const status = propagate(p, g, { r, c });
  return { grid: g, status };
}

// One probe pass over the unknown cells in the dirty lines (or all unknown
// cells when no dirty set is given; at most maxTrials trials): each cell
// tried both ways. A trial that contradicts settles the cell to the other
// value AND adopts the surviving trial's whole propagated grid (its cascade
// is sound, the cell being forced); a solution returns at once; cells both
// trials agree on are decimated. Grid is changed in place. Returns {status,
// settled, dirty} with status 'solved' | 'contradiction' | 'stuck'; dirty is
// null when a whole grid was adopted (re-probe every line next pass).
function probePass(p, grid, maxTrials, dirty = null) {
  const { width: W, height: H } = p;
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    rowUnk[y] = n;
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    colUnk[x] = n;
  }
  // Order unknown cells in the dirty lines by the tighter of their row/column
  // unknown counts.
  const cells = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const y = (i / W) | 0;
    const x = i % W;
    if (dirty && !dirty.r[y] && !dirty.c[x]) continue;
    cells.push([Math.min(rowUnk[y], colUnk[x]), i]);
  }
  cells.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let trials = 0;
  let adopted = false;
  const dR = new Uint8Array(H);
  const dC = new Uint8Array(W);
  const markDirty = (cell) => { dR[(cell / W) | 0] = 1; dC[cell % W] = 1; };
  const unkBefore = cells.length;
  for (const [, cell] of cells) {
    if (grid[cell] !== UNKNOWN) continue;
    if (trials >= maxTrials) break;
    trials++;
    const a = trial(p, grid, cell, FILLED);
    if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', settled: unkBefore, dirty: null }; }
    trials++;
    if (trials > maxTrials) break;
    const b = trial(p, grid, cell, EMPTY);
    if (b.status === 'solved') { grid.set(b.grid); return { status: 'solved', settled: unkBefore, dirty: null }; }
    if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', settled: 0, dirty: null };
    // One side contradicts: adopt the surviving trial's whole grid (sound:
    // the cell is forced to the other value, and the trial's cascade follows).
    if (a.status === 'contradiction') { grid.set(b.grid); adopted = true; continue; }
    if (b.status === 'contradiction') { grid.set(a.grid); adopted = true; continue; }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
        grid[i] = a.grid[i];
        markDirty(i);
      }
    }
    if (work > workLimit) break;
  }
  let unkAfter = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unkAfter++;
  const settled = unkBefore - unkAfter;
  if (settled > 0 && !adopted) {
    const ch = { r: new Uint8Array(H), c: new Uint8Array(W) };
    const st = propagate(p, grid, { r: dR, c: dC }, ch);
    for (let y = 0; y < H; y++) dR[y] |= ch.r[y];
    for (let x = 0; x < W; x++) dC[x] |= ch.c[x];
    if (st !== 'stuck') return { status: st, settled, dirty: adopted ? null : { r: dR, c: dC } };
  }
  return { status: 'stuck', settled, dirty: adopted ? null : { r: dR, c: dC } };
}

// Rows/columns where two grids differ.
function diffDirty(p, a, b) {
  const { width: W, height: H } = p;
  const r = new Uint8Array(H);
  const c = new Uint8Array(W);
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) { r[(i / W) | 0] = 1; c[i % W] = 1; }
  }
  return { r, c };
}

let nodes = 0;
let maxDepth = 0;
let bpSweeps = 0;

// Depth-first search with probing/decimation and BP-guided branching.
// `belief` is the parent node's beliefs (refined in place for this node).
// Returns a solved grid, or null when the budget ran out or the tree under
// this node holds no solution.
function dfs(p, grid, depth, belief, dirty = null) {
  nodes++;
  if (depth > maxDepth) maxDepth = depth;
  if (nodes > nodeLimit || work > workLimit) return null;
  const status = propagate(p, grid, dirty);
  if (status === 'solved') return grid;
  if (status === 'contradiction') return null;
  if (nodes > nodeLimit || work > workLimit) return null;
  // Probe until a pass settles nothing (at most 2 passes), restricted to
  // lines that changed since the last probe.
  let d = dirty;
  for (let pass = 0; pass < 6; pass++) {
    const r = probePass(p, grid, 2000, d);
    if (r.status === 'solved') return grid;
    if (r.status === 'contradiction') return null;
    if (r.settled === 0) break;
    d = r.dirty;
    if (nodes > nodeLimit || work > workLimit) return null;
  }
  // Refine beliefs; a child node inherits and refines further.
  // Only the root refines: a sweep costs ~all lines' weighted marginals,
  // and at every node it dominated the wall (803 sweeps per large puzzle).
  // Root beliefs are enough to order branches; deeper nodes reuse them.
  const sweeps = depth === 0 ? 4 : 0;
  for (let s = 0; s < sweeps; s++) {
    bpSweeps++;
    const delta = bpSweep(p, grid, belief);
    if (delta === false) return null;
    if (delta < 0.02) break;
    if (nodes > nodeLimit || work > workLimit) return null;
  }
  // Branch on the most polarized unknown cell (belief furthest from 1/2),
  // lowest index on ties.
  let cell = -1;
  let best = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const d = Math.abs(belief[i] - 0.5);
    if (d > best + 1e-12) { best = d; cell = i; }
  }
  if (cell < 0) return null;
  // Probe the branch cell both ways: a contradiction settles the other value,
  // a solution returns at once, and cells both trials agree on are decimated.
  const a = trial(p, grid, cell, FILLED);
  if (a.status === 'solved') return a.grid;
  const b = trial(p, grid, cell, EMPTY);
  if (b.status === 'solved') return b.grid;
  if (a.status === 'contradiction' && b.status === 'contradiction') return null;
  if (a.status === 'contradiction') return dfs(p, b.grid, depth + 1, belief.slice(), diffDirty(p, grid, b.grid));
  if (b.status === 'contradiction') return dfs(p, a.grid, depth + 1, belief.slice(), diffDirty(p, grid, a.grid));
  // Decimate: cells settled the same way by both trials are forced.
  let changed = false;
  const dec = grid.slice();
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
      dec[i] = a.grid[i];
      changed = true;
    }
  }
  if (changed) {
    const r = dfs(p, dec, depth, belief.slice(), diffDirty(p, grid, dec));
    if (r) return r;
    if (nodes > nodeLimit || work > workLimit) return null;
  }
  // Branch, believed value first.
  const first = belief[cell] >= 0.5 ? a : b;
  const second = belief[cell] >= 0.5 ? b : a;
  const r1 = dfs(p, first.grid, depth + 1, belief.slice(), diffDirty(p, grid, first.grid));
  if (r1) return r1;
  if (nodes > nodeLimit || work > workLimit) return null;
  return dfs(p, second.grid, depth + 1, belief.slice(), diffDirty(p, grid, second.grid));
}

function solveOne(p, budget, nlimit) {
  work = 0;
  nodes = 0;
  maxDepth = 0;
  bpSweeps = 0;
  workLimit = budget;
  nodeLimit = nlimit;
  const grid = new Int8Array(p.width * p.height);
  const belief = new Float64Array(p.width * p.height).fill(0.5);
  const solved = dfs(p, grid, 0, belief);
  if (DEBUG) {
    console.error(`  [${p.width}x${p.height}] work=${work} nodes=${nodes} maxDepth=${maxDepth} bpSweeps=${bpSweeps} ${solved ? 'SOLVED' : 'unsolved'}`);
  }
  return solved || grid;
}

function gridText(p, grid) {
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
// Work/node budgets per puzzle, by size: the big four get the lion's share.
// Calibrated so the whole set stays far inside the 60 s wall on one CPU.
for (const id of ids) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const side = Math.max(p.width, p.height);
  // Work/node budgets per puzzle, by size. Large puzzles are capped hard:
  // they do not solve within any affordable budget (800 nodes / 3000 nodes
  // both fail), so their spend is bounded to keep the whole set far inside
  // the 60 s wall. Medium budgets have headroom over practice usage (64k).
  const budget = side <= 30 ? 3000 : side <= 50 ? 200000 : 100000;
  const nlimit = side <= 30 ? 200 : side <= 50 ? 600 : 800;
  const grid = solveOne(p, budget, nlimit);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
}
