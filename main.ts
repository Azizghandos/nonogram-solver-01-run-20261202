// Nonogram solver: exact line solving by dynamic programming, propagation to a
// fixed point, probing, and deterministic depth-first search.
//
// Usage: node main.ts
// Reads /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR) and writes
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR) for every instance.
//
// The program is fully deterministic: it never reads the wall clock, never uses
// randomness, and never lets the environment change its answers. Search effort
// is limited by counted work (line-solve calls), never by time, so two runs on
// the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Work budget: counted in line-solve calls, never in wall-clock time. Each
// instance gets its own cap so one hard puzzle cannot starve the rest, and
// the whole set gets a global cap so the total runtime stays far inside the
// 60 s wall even on a slower machine. When a cap is hit, the search stops
// and the best partial grid found so far is written out (unknown cells as
// '.').
// ---------------------------------------------------------------------------
let work = 0;
let workDeadline = Infinity;
const INSTANCE_CAP = 300000;
const GLOBAL_CAP = 900000;

let aborted = false;

// ---------------------------------------------------------------------------
// Exact line solver
//
// solveLine(line, clue, out) decides, for one row or column, which cells are
// forced by the clue given the cells already known. `line` holds UNKNOWN /
// FILLED / EMPTY per cell. `out` receives, per cell, the cell's forced value
// (FILLED / EMPTY) when it is forced, the cell's current value when already
// known, or UNKNOWN when it stays free. Returns false when no placement of
// the blocks is consistent with the known cells (a contradiction).
//
// The solver runs a forward/backward dynamic program over block placements:
// fwd[j][i] says blocks 0..j-1 fit inside cells [0, i); bwd[j][i] says blocks
// j..k-1 fit inside cells [i, L). A cell can be empty exactly when some split
// point j lets the blocks before it fit on its left and the blocks from j on
// its right; a cell can be filled exactly when some block can cover it with
// its neighbours fitting on both sides. A cell forced to one value in every
// consistent placement is deduced.
// ---------------------------------------------------------------------------

const MAXL = 128;
const MAXK = 128;
const STRIDE = MAXL + 1;
const fwd = new Uint8Array((MAXK + 1) * STRIDE);
const bwd = new Uint8Array((MAXK + 1) * STRIDE);
const preF = new Int32Array(MAXL + 1);
const preE = new Int32Array(MAXL + 1);
const canEmpty = new Uint8Array(MAXL);
const canFill = new Uint8Array(MAXL);
const fillDiff = new Int32Array(MAXL + 1);

function solveLine(line, clue, out) {
  work++;
  const L = line.length;
  const k = clue.length;

  // Fast path: a line with no blocks must be entirely empty.
  if (k === 0) {
    for (let i = 0; i < L; i++) {
      if (line[i] === FILLED) return false;
      out[i] = EMPTY;
    }
    return true;
  }

  // Fast path: a fully known line only needs its clue checked.
  let unknowns = 0;
  for (let i = 0; i < L; i++) if (line[i] === UNKNOWN) unknowns++;
  if (unknowns === 0) {
    let b = 0;
    let run = 0;
    for (let i = 0; i < L; i++) {
      if (line[i] === FILLED) run++;
      else if (run > 0) {
        if (b >= k || clue[b] !== run) return false;
        b++;
        run = 0;
      }
    }
    if (run > 0) {
      if (b >= k || clue[b] !== run) return false;
      b++;
    }
    if (b !== k) return false;
    for (let i = 0; i < L; i++) out[i] = line[i];
    return true;
  }

  // The blocks cannot fit at all.
  let need = 0;
  for (let j = 0; j < k; j++) need += clue[j];
  need += k - 1;
  if (need > L) return false;

  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;

  // Forward pass: fwd[j][i] = blocks 0..j-1 fit in [0, i).
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] && line[i - 1] !== FILLED ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const base = j * STRIDE;
    const prevBase = (j - 1) * STRIDE;
    const b = clue[j - 1];
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) v = 1;
      if (i - b >= 0 && noEmpty(i - b, i)) {
        const s = i - b;
        if ((s === 0 || line[s - 1] !== FILLED) && fwd[prevBase + (s - 1 < 0 ? 0 : s - 1)]) v = 1;
      }
      fwd[base + i] = v;
    }
  }
  if (!fwd[k * STRIDE + L]) return false;

  // Backward pass: bwd[j][i] = blocks j..k-1 fit in [i, L).
  const kBase = k * STRIDE;
  bwd[kBase + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[kBase + i] = bwd[kBase + i + 1] && line[i] !== FILLED ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const base = j * STRIDE;
    const nextBase = (j + 1) * STRIDE;
    const b = clue[j];
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) v = 1;
      if (i + b <= L && noEmpty(i, i + b)) {
        const e = i + b;
        if ((e === L || line[e] !== FILLED) && bwd[nextBase + (e + 1 > L ? L : e + 1)]) v = 1;
      }
      bwd[base + i] = v;
    }
  }

  // Which cells can be empty / filled in some consistent placement.
  for (let i = 0; i < L; i++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * STRIDE + i] && bwd[j * STRIDE + i + 1]) { e = 1; break; }
    }
    canEmpty[i] = e;
  }
  for (let i = 0; i <= L; i++) fillDiff[i] = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    const jBase = j * STRIDE;
    const njBase = (j + 1) * STRIDE;
    for (let s = 0; s + b <= L; s++) {
      if (!noEmpty(s, s + b)) continue;
      if (s > 0 && line[s - 1] === FILLED) continue;
      if (s + b < L && line[s + b] === FILLED) continue;
      if (!fwd[jBase + (s - 1 < 0 ? 0 : s - 1)]) continue;
      const e = s + b + 1;
      if (!bwd[njBase + (e > L ? L : e)]) continue;
      fillDiff[s]++;
      fillDiff[s + b]--;
    }
  }
  let acc = 0;
  for (let i = 0; i < L; i++) {
    acc += fillDiff[i];
    canFill[i] = acc > 0 ? 1 : 0;
  }

  for (let i = 0; i < L; i++) {
    if (line[i] !== UNKNOWN) { out[i] = line[i]; continue; }
    if (canEmpty[i] && canFill[i]) out[i] = UNKNOWN;
    else if (canFill[i]) out[i] = FILLED;
    else if (canEmpty[i]) out[i] = EMPTY;
    else return false; // No placement gives this cell a value.
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle representation and propagation
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Propagate line deductions to a fixed point. When seedRow/seedCol are given,
// only that row and column start dirty (used after a single trial assignment);
// otherwise every line starts dirty. Returns 'solved', 'stuck' or
// 'contradiction'. Sets `aborted` and returns 'aborted' when the work cap is hit.
function propagate(grid, p, seedRow, seedCol) {
  const W = p.width;
  const H = p.height;
  const rowQ = [];
  const colQ = [];
  let rqHead = 0, cqHead = 0;
  const inRowQ = new Uint8Array(H);
  const inColQ = new Uint8Array(W);
  const pushRow = (r) => { if (!inRowQ[r]) { inRowQ[r] = 1; rowQ.push(r); } };
  const pushCol = (c) => { if (!inColQ[c]) { inColQ[c] = 1; colQ.push(c); } };
  if (seedRow === -1) {
    for (let r = 0; r < H; r++) pushRow(r);
    for (let c = 0; c < W; c++) pushCol(c);
  } else {
    pushRow(seedRow);
    pushCol(seedCol);
  }

  const lineBuf = new Int8Array(Math.max(W, H));
  const outBuf = new Int8Array(Math.max(W, H));

  while (rqHead < rowQ.length || cqHead < colQ.length) {
    if (work >= workDeadline) { aborted = true; return 'aborted'; }
    while (rqHead < rowQ.length) {
      const r = rowQ[rqHead++];
      inRowQ[r] = 0;
      const base = r * W;
      for (let i = 0; i < W; i++) lineBuf[i] = grid[base + i];
      if (!solveLine(lineBuf.subarray(0, W), p.rows[r], outBuf)) return 'contradiction';
      for (let c = 0; c < W; c++) {
        if (outBuf[c] !== UNKNOWN && grid[base + c] === UNKNOWN) {
          grid[base + c] = outBuf[c];
          pushCol(c);
        }
      }
      if (work >= workDeadline) { aborted = true; return 'aborted'; }
    }
    while (cqHead < colQ.length) {
      const c = colQ[cqHead++];
      inColQ[c] = 0;
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + c];
      if (!solveLine(lineBuf.subarray(0, H), p.cols[c], outBuf)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (outBuf[y] !== UNKNOWN && grid[y * W + c] === UNKNOWN) {
          grid[y * W + c] = outBuf[y];
          pushRow(y);
        }
      }
      if (work >= workDeadline) { aborted = true; return 'aborted'; }
    }
  }
  return countUnknown(grid) === 0 ? 'solved' : 'stuck';
}

// The line (row or column) with the fewest unknown cells, for branching and
// probing. Returns {isRow, index, unknowns, cells} where cells lists the
// unknown positions in that line in order.
function mostConstrainedLine(grid, p) {
  const W = p.width;
  const H = p.height;
  let best = null;
  for (let r = 0; r < H; r++) {
    const cells = [];
    const base = r * W;
    for (let c = 0; c < W; c++) if (grid[base + c] === UNKNOWN) cells.push(c);
    if (cells.length > 0 && (!best || cells.length < best.unknowns)) {
      best = { isRow: true, index: r, unknowns: cells.length, cells };
      if (cells.length === 1) return best;
    }
  }
  for (let c = 0; c < W; c++) {
    const cells = [];
    for (let y = 0; y < H; y++) if (grid[y * W + c] === UNKNOWN) cells.push(y);
    if (cells.length > 0 && (!best || cells.length < best.unknowns)) {
      best = { isRow: false, index: c, unknowns: cells.length, cells };
      if (cells.length === 1) return best;
    }
  }
  return best;
}

// Full probing: try both values of every unknown cell, in row-major order.
// A value whose trial propagation contradicts is ruled out for real; the
// other value is then fixed and propagated. Passes repeat until a whole pass
// forces nothing. A trial that solves the puzzle outright is adopted at
// once. Returns 'solved', 'stuck', 'contradiction' or 'aborted'.
function probe(grid, p) {
  const W = p.width;
  for (;;) {
    if (aborted) return 'aborted';
    let progress = false;
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== UNKNOWN) continue;
      const r = (idx / W) | 0;
      const c = idx - r * W;
      let forced = 0;
      for (const value of [FILLED, EMPTY]) {
        const trial = grid.slice();
        trial[idx] = value;
        const st = propagate(trial, p, r, c);
        if (st === 'aborted') return 'aborted';
        if (st === 'contradiction') {
          forced = value === FILLED ? EMPTY : FILLED;
          break;
        }
        if (st === 'solved') {
          grid.set(trial);
          return 'solved';
        }
      }
      if (forced) {
        grid[idx] = forced;
        const st = propagate(grid, p, r, c);
        if (st === 'aborted') return 'aborted';
        if (st === 'contradiction') return 'contradiction';
        if (st === 'solved') return 'solved';
        progress = true;
      }
      if (aborted) return 'aborted';
    }
    if (!progress) return 'stuck';
  }
}

// Depth-first search over propagated grids. Returns a solved grid, or null.
function dfs(grid, p) {
  let st = propagate(grid, p, -1, -1);
  if (st === 'contradiction' || st === 'aborted') return null;
  if (st === 'solved') return grid;
  st = probe(grid, p);
  if (st === 'contradiction' || st === 'aborted') return null;
  if (st === 'solved') return grid;
  if (countUnknown(grid) === 0) return grid;

  const line = mostConstrainedLine(grid, p);
  if (!line) return grid;
  const pos = line.cells[0];
  const r = line.isRow ? line.index : pos;
  const c = line.isRow ? pos : line.index;
  const idx = r * p.width + c;
  for (const value of [FILLED, EMPTY]) {
    if (aborted) return null;
    const child = grid.slice();
    child[idx] = value;
    const res = dfs(child, p);
    if (res) return res;
  }
  return null;
}

function solveInstance(p) {
  const big = Math.max(p.width, p.height) >= 60;
  workDeadline = Math.min(work + (big ? 60000 : INSTANCE_CAP), GLOBAL_CAP);
  aborted = false;
  const grid = new Int8Array(p.width * p.height);
  const solved = dfs(grid, p);
  const finalGrid = solved ?? grid;
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let line = '';
    for (let x = 0; x < p.width; x++) {
      line += finalGrid[y * p.width + x] === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: solve every instance in the input directory.
// ---------------------------------------------------------------------------

for (const id of readdirSync(INPUT_DIR).sort()) {
  const outDir = join(OUTPUT_DIR, id);
  mkdirSync(outDir, { recursive: true });
  let text;
  try {
    text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  const puzzle = parsePuzzle(text);
  const answer = solveInstance(puzzle);
  writeFileSync(join(outDir, 'solution.txt'), answer);
}
