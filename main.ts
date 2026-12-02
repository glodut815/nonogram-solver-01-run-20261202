// Nonogram solver — written from scratch for make.fun nonogram-solver-01.
// Approach: exact DP line solving to a fixed point, single-cell probing at
// the root, then deterministic depth-first search. Search branches over all
// consistent placements of the most constrained line (fewest placements);
// when a line has too many placements it falls back to branching on one
// cell (fill probability closest to 1/2, majority value first). All budgets
// are counts of work (search nodes, probe trials), never wall clock, so two
// runs are byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Scratch buffers reused by every line solve (single-threaded, no
// reentrancy), sized for the largest lines in a set (70 cells, ~40 blocks).
function makeScratch(Lmax, kmax) {
  return {
    preE: new Int32Array(Lmax + 1),
    preF: new Int32Array(Lmax + 1),
    fwd: new Uint8Array((kmax + 1) * (Lmax + 1)),
    bwd: new Uint8Array((kmax + 1) * (Lmax + 2)),
    canEmpty: new Uint8Array(Lmax),
    diff: new Int32Array(Lmax + 1),
    fwdF: new Float64Array((kmax + 1) * (Lmax + 1)),
    bwdF: new Float64Array((kmax + 1) * (Lmax + 2)),
    fillCount: new Float64Array(Lmax),
    prob: new Float64Array(Lmax),
    rowBuf: new Int8Array(Lmax),
    rowOut: new Int8Array(Lmax),
    colBuf: new Int8Array(Lmax),
    colOut: new Int8Array(Lmax),
    queue: new Int32Array(8 * Lmax * Lmax + 64),
    inQ: new Uint8Array(2 * Lmax + 16),
  };
}

// ---------------------------------------------------------------------------
// Line solving: DP over placements.
// fwd[j][i] = blocks 0..j-1 fit in prefix [0,i); bwd[j][i] = blocks j..k-1
// fit in suffix [i,L). A cell is forced when only one of {filled, empty}
// occurs in some consistent placement.
// ---------------------------------------------------------------------------

function solveLine(line, clue, out, S) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const preE = S.preE;
  const preF = S.preF;
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const fwd = S.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && preE[i] - preE[s] === 0) {
          if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = S.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = preF[L] - preF[i] === 0 ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && preE[e] - preE[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1 ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  const canEmpty = S.canEmpty;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { canEmpty[c] = 0; continue; }
    let v = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) { v = 1; break; }
    }
    canEmpty[c] = v;
  }
  const diff = S.diff;
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (preE[s + len] - preE[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Number of consistent placements of one line (counting DP, floats).
function countPlacements(line, clue, S) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const preE = S.preE;
  const preF = S.preF;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  preE[0] = 0;
  preF[0] = 0;
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  const fwd = S.fwdF;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
      }
      fwd[base + i] = v;
    }
  }
  return fwd[k * W + L];
}

// Per-cell fill probability of one line (counting DP, forward + backward).
function lineProb(line, clue, S) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const preE = S.preE;
  const preF = S.preF;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  preE[0] = 0;
  preF[0] = 0;
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  const fwd = S.fwdF;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W + L];
  if (total === 0) return null;
  const W2 = L + 2;
  const bwd = S.bwdF;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += bwd[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1];
      }
      bwd[base + i] = v;
    }
  }
  const fillCount = S.fillCount;
  for (let i = 0; i < L; i++) fillCount[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s];
      else {
        if (s < 1 || line[s - 1] === FILLED) continue;
        left = fwd[j * W + s - 1];
      }
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else {
        if (e >= L || line[e] === FILLED) continue;
        right = bwd[(j + 1) * W2 + e + 1];
      }
      if (right === 0) continue;
      const w = left * right;
      for (let c = s; c < e; c++) fillCount[c] += w;
    }
  }
  const prob = S.prob;
  for (let c = 0; c < L; c++) prob[c] = fillCount[c] / total;
  return prob;
}


// ---------------------------------------------------------------------------
// Propagation to a fixed point on a grid (Int8Array, row-major).
// Returns 'solved' | 'stuck' | 'contradiction'.
// ---------------------------------------------------------------------------

function propagate(puz, grid, dirtyRows, dirtyCols) {
  const { W, H, rows, cols, S } = puz;
  const rowBuf = S.rowBuf;
  const rowOut = S.rowOut;
  const colBuf = S.colBuf;
  const colOut = S.colOut;
  // Work queue of dirty lines: entries < H are rows, >= H are columns.
  const q = S.queue;
  let qh = 0;
  let qt = 0;
  const inQ = S.inQ;
  for (let i = 0; i < H + W; i++) inQ[i] = 0;
  for (let y = 0; y < H; y++) if (dirtyRows[y]) { q[qt++] = y; inQ[y] = 1; }
  for (let x = 0; x < W; x++) if (dirtyCols[x]) { q[qt++] = H + x; inQ[H + x] = 1; }
  while (qh < qt) {
    const e = q[qh++];
    inQ[e] = 0;
    if (e < H) {
      const y = e;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!solveLine(rowBuf.subarray(0, W), rows[y], rowOut, S)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          if (!inQ[H + x]) { q[qt++] = H + x; inQ[H + x] = 1; }
        }
      }
    } else {
      const x = e - H;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!solveLine(colBuf.subarray(0, H), cols[x], colOut, S)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          if (!inQ[y]) { q[qt++] = y; inQ[y] = 1; }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}

function verify(puz, grid) {
  const { W, H, rows, cols } = puz;
  for (let y = 0; y < H; y++) {
    if (!clueEq(lineClue(grid, y * W, W, 1), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!clueEq(lineClue(grid, x, H, W), cols[x])) return false;
  }
  return true;
}

function lineClue(grid, start, n, step) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function clueEq(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Per-block start probabilities of one line (counting DP): for each block,
// the list of {start, prob} with prob > 0, plus the total placement count.
function blockStartProbs(line, clue, S) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const preE = S.preE;
  const preF = S.preF;
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  const fwd = S.fwdF;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W + L];
  if (total === 0) return null;
  const W2 = L + 2;
  const bwd = S.bwdF;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += bwd[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1];
      }
      bwd[base + i] = v;
    }
  }
  const blocks = [];
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const starts = [];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s];
      else {
        if (s < 1 || line[s - 1] === FILLED) continue;
        left = fwd[j * W + s - 1];
      }
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else {
        if (e >= L || line[e] === FILLED) continue;
        right = bwd[(j + 1) * W2 + e + 1];
      }
      if (right === 0) continue;
      starts.push({ start: s, prob: (left * right) / total });
    }
    blocks.push(starts);
  }
  return { total, blocks };
}

// One trial: set one cell, propagate from its row/column only.
function trialPropagate(puz, grid, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(puz.H);
  const dc = new Uint8Array(puz.W);
  dr[(cell / puz.W) | 0] = 1;
  dc[cell % puz.W] = 1;
  return { grid: g, status: propagate(puz, g, dr, dc) };
}

// Single-cell probing: for each unknown cell, try both values; a value
// that contradicts is ruled out, cells both trials agree on are set.
// Repeats until a full pass moves nothing. Work-capped by trial count.
function probe(puz, grid, maxTrials) {
  let trials = 0;
  const dr0 = new Uint8Array(puz.H).fill(1);
  const dc0 = new Uint8Array(puz.W).fill(1);
  const s0 = propagate(puz, grid, dr0, dc0);
  if (s0 !== 'stuck') return { status: s0, trials };
  for (let pass = 0; pass < 20; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (trials >= maxTrials) return { status: 'stuck', trials };
      const a = trialPropagate(puz, grid, cell, FILLED);
      trials++;
      if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', trials }; }
      const b = trialPropagate(puz, grid, cell, EMPTY);
      trials++;
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return { status: 'solved', trials }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', trials };
      if (a.status === 'contradiction') { grid.set(b.grid); moved = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); moved = true; }
      else {
        let ch = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            ch = true;
          }
        }
        if (ch) {
          moved = true;
          const dr2 = new Uint8Array(puz.H).fill(1);
          const dc2 = new Uint8Array(puz.W).fill(1);
          const s2 = propagate(puz, grid, dr2, dc2);
          if (s2 !== 'stuck') return { status: s2, trials };
        }
      }
    }
    if (!moved) break;
  }
  return { status: 'stuck', trials };
}


// Branch cell (fallback): the line with the fewest unknown cells, and inside
// it the unknown cell with fill probability closest to 1/2.
function pickCell(puz, grid) {
  const { W, H, rows, cols, S } = puz;
  let bestCount = Infinity;
  let bestLine = null;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestCount) { bestCount = n; bestLine = { isRow: true, idx: y }; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestCount) { bestCount = n; bestLine = { isRow: false, idx: x }; }
  }
  if (!bestLine) return null;
  const { isRow, idx } = bestLine;
  const len = isRow ? W : H;
  const buf = new Int8Array(len);
  if (isRow) for (let x = 0; x < W; x++) buf[x] = grid[idx * W + x];
  else for (let y = 0; y < H; y++) buf[y] = grid[y * W + idx];
  const prob = lineProb(buf, isRow ? rows[idx] : cols[idx], S);
  if (!prob) return null;
  let bestCell = -1;
  let bestScore = Infinity;
  let bestP = 0.5;
  for (let i = 0; i < len; i++) {
    const cell = isRow ? idx * W + i : i * W + idx;
    if (grid[cell] !== UNKNOWN) continue;
    const p = prob[i];
    const s = Math.abs(p - 0.5);
    if (s < bestScore) { bestScore = s; bestCell = cell; bestP = p; }
  }
  return { cell: bestCell, first: bestP >= 0.5 ? FILLED : EMPTY };
}

// Branch on one block of the most constrained line: the line with the
// fewest total placements, and inside it the block with the fewest
// possible starts. Returns {isRow, idx, block, len, starts} with starts
// ordered by decreasing probability (ties: smaller start first), or null
// when the line has too many placements to branch on usefully.
function pickBlock(puz, grid, maxStarts) {
  const { W, H, rows, cols, S } = puz;
  let bestLine = null;
  let bestTotal = Infinity;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) {
      buf[x] = grid[y * W + x];
      if (buf[x] === UNKNOWN) unk++;
    }
    if (unk === 0) continue;
    const c = countPlacements(buf.subarray(0, W), rows[y], S);
    if (c === 0) return { contradiction: true };
    if (c < bestTotal) { bestTotal = c; bestLine = { isRow: true, idx: y }; }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) {
      buf[y] = grid[y * W + x];
      if (buf[y] === UNKNOWN) unk++;
    }
    if (unk === 0) continue;
    const c = countPlacements(buf.subarray(0, H), cols[x], S);
    if (c === 0) return { contradiction: true };
    if (c < bestTotal) { bestTotal = c; bestLine = { isRow: false, idx: x }; }
  }
  if (!bestLine) return null;
  const { isRow, idx } = bestLine;
  const len = isRow ? W : H;
  const lb = new Int8Array(len);
  if (isRow) for (let x = 0; x < W; x++) lb[x] = grid[idx * W + x];
  else for (let y = 0; y < H; y++) lb[y] = grid[y * W + idx];
  const clue = isRow ? rows[idx] : cols[idx];
  const bs = blockStartProbs(lb, clue, S);
  if (!bs) return { contradiction: true };
  let bestBlock = -1;
  let bestN = Infinity;
  for (let j = 0; j < bs.blocks.length; j++) {
    const n = bs.blocks[j].length;
    // A block with a single possible start is already decided: line
    // solving forced all its cells, so branching on it changes nothing.
    if (n >= 2 && n < bestN) { bestN = n; bestBlock = j; }
  }
  if (bestBlock < 0 || bestN > maxStarts) return null;
  const starts = bs.blocks[bestBlock].slice();
  starts.sort((a, b) => (b.prob - a.prob) || (a.start - b.start));
  return { isRow, idx, block: bestBlock, len: clue[bestBlock], starts, nblocks: clue.length };
}

// Apply "block j of a line starts at s" to a grid copy; returns the list
// of changed cells (for incremental propagation). Cells forced: the block
// itself, its separators, and the whole prefix (j==0) / suffix (j==last).
function applyBlock(grid, puz, br, start) {
  const { W, H } = puz;
  const changed = [];
  const setCell = (cell, v) => {
    if (grid[cell] === UNKNOWN) { grid[cell] = v; changed.push(cell); }
  };
  const e = start + br.len;
  if (br.isRow) {
    const y = br.idx;
    if (br.block === 0) for (let x = 0; x < start; x++) setCell(y * W + x, EMPTY);
    if (br.block > 0 && start > 0) setCell(y * W + start - 1, EMPTY);
    for (let x = start; x < e; x++) setCell(y * W + x, FILLED);
    if (br.block < br.nblocks - 1 && e < W) setCell(y * W + e, EMPTY);
    if (br.block === br.nblocks - 1) for (let x = e; x < W; x++) setCell(y * W + x, EMPTY);
  } else {
    const x = br.idx;
    if (br.block === 0) for (let y = 0; y < start; y++) setCell(y * W + x, EMPTY);
    if (br.block > 0 && start > 0) setCell((start - 1) * W + x, EMPTY);
    for (let y = start; y < e; y++) setCell(y * W + x, FILLED);
    if (br.block < br.nblocks - 1 && e < H) setCell(e * W + x, EMPTY);
    if (br.block === br.nblocks - 1) for (let y = e; y < H; y++) setCell(y * W + x, EMPTY);
  }
  return changed;
}

function solvePuzzle(puz, nodeBudget, probeTrials) {
  const { W, H } = puz;
  const grid0 = new Int8Array(W * H);
  let nodes = 0;
  let exhausted = false;
  let trials = 0;

  if (probeTrials > 0) {
    const pr = probe(puz, grid0, probeTrials);
    trials = pr.trials;
    if (pr.status === 'solved') return { grid: grid0, solved: true, nodes, exhausted, trials };
    if (pr.status === 'contradiction') return { grid: grid0, solved: false, nodes, exhausted, trials };
  }

  // Iterative DFS with an explicit stack (recursion would overflow: a
  // block-branch path can be ~1000 decisions deep). Each frame holds one
  // grid and the branch it is expanding. Node expansion uses block
  // probing: every start of the chosen block is trial-propagated;
  // starts that contradict are dropped, a lone survivor is forced.
  function dfs(grid0, dr0, dc0, strategy) {
    const stack = [{ grid: grid0, dr: dr0, dc: dc0, strategy, init: false, kids: null, kidIdx: 0, cell: null, tried: 0 }];
    let maxDepth = 0;
    let probeTrials = 0;
    while (stack.length > 0) {
      if (stack.length > maxDepth) maxDepth = stack.length;
      const fr = stack[stack.length - 1];
      if (!fr.init) {
        fr.init = true;
        nodes++;
        if (nodes > nodeBudget) { exhausted = true; return { solved: null, maxDepth, probeTrials }; }
        const status = propagate(puz, fr.grid, fr.dr, fr.dc);
        if (status === 'contradiction') { stack.pop(); continue; }
        if (status === 'solved') return { solved: fr.grid, maxDepth, probeTrials };
        if (fr.strategy === 'block') {
          const br = pickBlock(puz, fr.grid, 32);
          if (br && !br.contradiction) {
            const kids = [];
            for (const st of br.starts) {
              probeTrials++;
              const g = fr.grid.slice();
              const changed = applyBlock(g, puz, br, st.start);
              // A start that sets no new cell carries no information the
              // grid can express: its child would be identical to the
              // parent and the search would descend forever. Skip it.
              if (changed.length === 0) continue;
              const dr2 = new Uint8Array(H);
              const dc2 = new Uint8Array(W);
              for (const c of changed) { dr2[(c / W) | 0] = 1; dc2[c % W] = 1; }
              const s2 = propagate(puz, g, dr2, dc2);
              if (s2 === 'contradiction') continue;
              if (s2 === 'solved') return { solved: g, maxDepth, probeTrials };
              kids.push(g);
            }
            if (kids.length === 0) { stack.pop(); continue; }
            if (kids.length === 1) {
              // Forced: continue expanding this frame on the survivor.
              fr.grid = kids[0];
              fr.init = false;
              fr.dr = new Uint8Array(H);
              fr.dc = new Uint8Array(W);
              fr.kids = null;
              continue;
            }
            fr.kids = kids;
            fr.kidIdx = 0;
            continue;
          }
          if (br && br.contradiction) { stack.pop(); continue; }
          // fall through to cell branching
        }
        const bc = pickCell(puz, fr.grid);
        if (!bc) { stack.pop(); continue; }
        fr.cell = bc;
        fr.tried = 0;
        continue;
      }
      // Expand the next child of this frame, if any.
      if (fr.kids) {
        if (fr.kidIdx < fr.kids.length) {
          const g = fr.kids[fr.kidIdx++];
          stack.push({ grid: g, dr: new Uint8Array(H), dc: new Uint8Array(W), strategy: fr.strategy, init: false, kids: null, kidIdx: 0, cell: null, tried: 0 });
          continue;
        }
        stack.pop();
        continue;
      }
      if (fr.cell) {
        if (fr.tried === 0) {
          fr.tried = 1;
          const g = fr.grid.slice();
          g[fr.cell.cell] = fr.cell.first;
          const dr2 = new Uint8Array(H);
          const dc2 = new Uint8Array(W);
          dr2[(fr.cell.cell / W) | 0] = 1;
          dc2[fr.cell.cell % W] = 1;
          stack.push({ grid: g, dr: dr2, dc: dc2, strategy: fr.strategy, init: false, kids: null, kidIdx: 0, cell: null, tried: 0 });
          continue;
        }
        if (fr.tried === 1) {
          fr.tried = 2;
          const g = fr.grid.slice();
          g[fr.cell.cell] = fr.cell.first === FILLED ? EMPTY : FILLED;
          const dr2 = new Uint8Array(H);
          const dc2 = new Uint8Array(W);
          dr2[(fr.cell.cell / W) | 0] = 1;
          dc2[fr.cell.cell % W] = 1;
          stack.push({ grid: g, dr: dr2, dc: dc2, strategy: fr.strategy, init: false, kids: null, kidIdx: 0, cell: null, tried: 0 });
          continue;
        }
        stack.pop();
        continue;
      }
      stack.pop();
    }
    return { solved: null, maxDepth, probeTrials };
  }

  const dr0 = new Uint8Array(H).fill(1);
  const dc0 = new Uint8Array(W).fill(1);
  const { solved, maxDepth, probeTrials: bt } = dfs(grid0, dr0, dc0, 'block');
  return { grid: solved ?? grid0, solved: !!solved, nodes, exhausted, trials: trials + bt, maxDepth };
}

// ---------------------------------------------------------------------------
// Parsing / I/O
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) {
    const nums = lines[1 + y].split(/\s+/).map(Number);
    rows.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  for (let x = 0; x < W; x++) {
    const nums = lines[1 + H + x].split(/\s+/).map(Number);
    cols.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  let kmax = 0;
  for (const c of [...rows, ...cols]) if (c.length > kmax) kmax = c.length;
  const puz = { W, H, rows, cols, S: makeScratch(Math.max(W, H), kmax) };
  return puz;
}

function gridText(puz, grid) {
  const { W, H } = puz;
  const out = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
for (const id of ids) {
  const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = puz.W * puz.H;
  const nodeBudget = cells <= 2500 ? 8000 : 600;
  const probeTrials = cells > 2500 ? 0 : 20000;
  const { grid, solved, nodes, exhausted, trials, maxDepth } = solvePuzzle(puz, nodeBudget, probeTrials);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
}
