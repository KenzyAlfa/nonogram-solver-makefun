// Nonogram solver — original implementation written for the make.fun
// "Build the best nonogram solver" bounty.
//
// Method: exact line solving by forward/backward dynamic programming to a
// fixed point, then depth-first search branching on the placements of the
// most constrained line (fewest unknown cells; placements enumerated in
// lexicographic order), falling back to branching on a single cell when a
// line has too many placements. Fully deterministic: fixed iteration order,
// no randomness, no clock reads; work is bounded by deterministic counters,
// never by wall time, so two runs produce byte-identical output.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column
//         clues; an empty clue is "0")
// Output: /output/<id>/solution.txt ("#" filled, "." empty, one line a row)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Placement-count saturation: counts above this are all just "many".
const COUNT_CAP = 100000;
// Most placements ever enumerated for one branching line.
const ENUM_CAP = 512;

// ---------------------------------------------------------------- puzzle

export function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    s = s.trim();
    return s === '0' || s === '' ? [] : s.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const { width, height } = puzzle;
  const out = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function lineClueOf(cells, n) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

export function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!same(lineClueOf(line, W), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!same(lineClueOf(line, H), cols[x])) return false;
  }
  return true;
}

// ------------------------------------------------------- line DP solver
//
// Scratch buffers reused for every line solve of one puzzle.
export class LineWork {
  constructor(maxLen, maxBlocks) {
    this.W = maxLen + 1;
    // fwd[j*W+i]: number of ways to place blocks 0..j-1 inside [0,i),
    // saturated at COUNT_CAP+1 (so >0 still means "feasible").
    this.fwd = new Int32Array((maxBlocks + 1) * (maxLen + 1));
    // bwd[j*W+i]: blocks j..k-1 placeable inside [i,L) (0/1).
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.pe = new Int32Array(maxLen + 1); // prefix count of EMPTY
    this.pf = new Int32Array(maxLen + 1); // prefix count of FILLED
    this.canFill = new Uint8Array(maxLen);
    this.canEmpty = new Uint8Array(maxLen);
    this.diff = new Int32Array(maxLen + 1);
    this.out = new Int8Array(maxLen);
  }
}

// Solve one line exactly: `line` (UNKNOWN/FILLED/EMPTY) against `clue`.
// Writes the forced cells into lw.out (UNKNOWN where undecided).
// Returns false on contradiction, true otherwise.
export function solveLine(line, clue, lw) {
  const L = line.length;
  const k = clue.length;
  const W = lw.W;
  const fwd = lw.fwd;
  const bwd = lw.bwd;
  const pe = lw.pe;
  const pf = lw.pf;
  pe[0] = 0;
  pf[0] = 0;
  for (let i = 0; i < L; i++) {
    pe[i + 1] = pe[i] + (line[i] === EMPTY ? 1 : 0);
    pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => pe[b] - pe[a] === 0;
  const noFilled = (a, b) => pf[b] - pf[a] === 0;
  const sat = (v) => (v > COUNT_CAP ? COUNT_CAP + 1 : v);

  // Forward counts: fwd[j*W+i] = ways to place blocks 0..j-1 in [0,i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
      }
      fwd[base + i] = sat(v);
    }
  }
  if (fwd[k * W + L] === 0) return false;

  // Backward feasibility: bwd[j*W+i] = blocks j..k-1 fit in [i,L).
  const kBase = k * W;
  for (let i = 0; i <= L; i++) bwd[kBase + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      else {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[kBase + e] ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  // Cells that may be empty: some split j has j blocks before, rest after.
  const canEmpty = lw.canEmpty;
  const canFill = lw.canFill;
  const diff = lw.diff;
  canEmpty.fill(0, 0, L);
  canFill.fill(0, 0, L);
  diff.fill(0, 0, L + 1);
  for (let c = 0; c < L; c++) {
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] > 0 && bwd[j * W + c + 1] > 0) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Cells that may be filled: covered by some feasible placement of a block.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const jb = j * W;
    const nb = (j + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const e = s + len;
      const left = j === 0 ? fwd[s] > 0 : s >= 1 && line[s - 1] !== FILLED && fwd[jb + s - 1] > 0;
      if (!left) continue;
      const right =
        j === k - 1 ? bwd[kBase + e] > 0 : e < L && line[e] !== FILLED && bwd[nb + e + 1] > 0;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    if (run > 0) canFill[c] = 1;
  }
  const out = lw.out;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      if (!canFill[c]) return false;
      out[c] = FILLED;
    } else if (line[c] === EMPTY) {
      if (!canEmpty[c]) return false;
      out[c] = EMPTY;
    } else {
      if (!canFill[c] && !canEmpty[c]) return false;
      out[c] = canFill[c] && canEmpty[c] ? UNKNOWN : canFill[c] ? FILLED : EMPTY;
    }
  }
  return true;
}

// Count the consistent placements of a line (saturated at COUNT_CAP+1),
// using the forward table solveLine just built. Returns 0 on contradiction.
function placementCount(lw, k, L) {
  return lw.fwd[k * lw.W + L];
}

// Enumerate the consistent placements of a line in lexicographic order
// (by block start positions). Each placement is an Int8Array of the line's
// solved cells (FILLED inside blocks, EMPTY elsewhere). Stops after
// ENUM_CAP placements and returns null when there are more.
export function enumeratePlacements(line, clue, lw, out) {
  const L = line.length;
  const k = clue.length;
  const W = lw.W;
  const fwd = lw.fwd;
  const bwd = lw.bwd;
  const pe = lw.pe;
  const noEmpty = (a, b) => pe[b] - pe[a] === 0;
  const kBase = k * W;
  const starts = new Int32Array(k);
  let yielded = 0;
  let over = false;
  const rec = (j, minS) => {
    if (over) return;
    const len = clue[j];
    for (let s = minS; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const e = s + len;
      const left = j === 0 ? fwd[s] > 0 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] > 0;
      if (!left) continue;
      const right =
        j === k - 1 ? bwd[kBase + e] > 0 : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] > 0;
      if (!right) continue;
      starts[j] = s;
      if (j === k - 1) {
        const cells = new Int8Array(L).fill(EMPTY);
        for (let b = 0; b < k; b++) {
          for (let c = starts[b]; c < starts[b] + clue[b]; c++) cells[c] = FILLED;
        }
        out.push(cells);
        if (++yielded > ENUM_CAP) {
          over = true;
          return;
        }
      } else {
        rec(j + 1, e + 1);
        if (over) return;
      }
    }
  };
  if (k === 0) {
    out.push(new Int8Array(L).fill(EMPTY));
    return true;
  }
  rec(0, 0);
  return !over;
}

// ------------------------------------------------------------ propagation

export class Solver {
  constructor(puzzle, budget) {
    this.p = puzzle;
    this.budget = budget;
    this.work = 0;
    const { width: W, height: H, rows, cols } = puzzle;
    let maxBlocks = 0;
    for (const c of rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.lw = new LineWork(Math.max(W, H), maxBlocks);
    this.rowBuf = new Int8Array(W);
    this.colBuf = new Int8Array(H);
    this.rowDirty = new Uint8Array(H);
    this.colDirty = new Uint8Array(W);
    this.nodes = 0;
    this.lineSolves = 0;
    this.allRows = Array.from({ length: H }, (_, i) => i);
    this.allCols = Array.from({ length: W }, (_, i) => i);
  }

  // Line solving to a fixed point on `grid` (changed in place).
  // `dirty` optionally seeds the dirty rows/cols (incremental propagation
  // from a branch); without it every line is solved. Returns 'solved' |
  // 'stuck' | 'contradiction' | 'budget'.
  propagate(grid, dirty) {
    const { width: W, height: H, rows, cols } = this.p;
    const lw = this.lw;
    if (dirty) {
      this.rowDirty.fill(0);
      this.colDirty.fill(0);
      for (const y of dirty.rows) this.rowDirty[y] = 1;
      for (const x of dirty.cols) this.colDirty[x] = 1;
    } else {
      this.rowDirty.fill(1);
      this.colDirty.fill(1);
    }
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'budget';
        this.lineSolves++;
        if (!solveLine(this.rowBuf, rows[y], lw)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (lw.out[x] !== this.rowBuf[x]) {
            grid[y * W + x] = lw.out[x];
            this.colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'budget';
        this.lineSolves++;
        if (!solveLine(this.colBuf, cols[x], lw)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (lw.out[y] !== this.colBuf[y]) {
            grid[y * W + x] = lw.out[y];
            this.rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verifyGrid(this.p, grid) ? 'solved' : 'contradiction';
  }

  // The line (row or column) with the fewest unknown cells: {isRow, index, n}.
  // Returns null when the grid is full.
  pickLine(grid) {
    const { width: W, height: H } = this.p;
    let best = null;
    let bestN = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestN) {
        bestN = n;
        best = { isRow: true, index: y, n };
        if (n === 1) return best;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestN) {
        bestN = n;
        best = { isRow: false, index: x, n };
        if (n === 1) return best;
      }
    }
    return best;
  }

  // Depth-first search for one solution. Returns the solved grid or null.
  // `dirty` seeds incremental propagation from the parent's branch.
  search(grid, dirty) {
    this.nodes++;
    const status = this.propagate(grid, dirty);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    const pick = this.pickLine(grid);
    if (!pick) return null;
    const { width: W, height: H, rows, cols } = this.p;
    const lw = this.lw;
    // Copy the picked line's cells.
    const len = pick.isRow ? W : H;
    const clue = pick.isRow ? rows[pick.index] : cols[pick.index];
    const line = new Int8Array(len);
    if (pick.isRow) {
      for (let x = 0; x < W; x++) line[x] = grid[pick.index * W + x];
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + pick.index];
    }
    // Try placement branching when the line has few placements.
    if (solveLine(line, clue, lw)) {
      const count = placementCount(lw, clue.length, len);
      if (count > 1 && count <= ENUM_CAP) {
        const placements = [];
        if (enumeratePlacements(line, clue, lw, placements)) {
          for (const cells of placements) {
            if (++this.work > this.budget) return null;
            const g = grid.slice();
            if (pick.isRow) {
              for (let x = 0; x < W; x++) g[pick.index * W + x] = cells[x];
            } else {
              for (let y = 0; y < H; y++) g[y * W + pick.index] = cells[y];
            }
            const childDirty = pick.isRow
              ? { rows: [pick.index], cols: this.allCols }
              : { rows: this.allRows, cols: [pick.index] };
            const found = this.search(g, childDirty);
            if (found) return found;
            if (this.work > this.budget) return null;
          }
          return null;
        }
      }
    }
    // Fallback: branch on the line's first unknown cell, filled then empty.
    let cell = -1;
    if (pick.isRow) {
      for (let x = 0; x < W; x++) {
        if (grid[pick.index * W + x] === UNKNOWN) {
          cell = pick.index * W + x;
          break;
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (grid[y * W + pick.index] === UNKNOWN) {
          cell = y * W + pick.index;
          break;
        }
      }
    }
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      if (++this.work > this.budget) return null;
      const g = grid.slice();
      g[cell] = v;
      const cy = pick.isRow ? pick.index : Math.floor(cell / W);
      const cx = pick.isRow ? cell - pick.index * W : pick.index;
      const found = this.search(g, { rows: [cy], cols: [cx] });
      if (found) return found;
      if (this.work > this.budget) return null;
    }
    return null;
  }
}

// Work budget per puzzle, by size. The easy puzzles solve in a few hundred
// line solves; the hard ones do not solve even at millions, so the budget
// caps the total wall far inside 60 s on any machine. Calibrated so the
// whole set stays near 20 s on this machine.
function budgetFor(puzzle) {
  const cells = puzzle.width * puzzle.height;
  return 25000 + 20 * cells;
}

export function solvePuzzle(puzzle, budgetOverride) {
  const solver = new Solver(puzzle, budgetOverride ?? budgetFor(puzzle));
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const solved = solver.search(grid);
  return {
    grid: solved ?? grid,
    solved: solved !== null,
    work: solver.work,
    nodes: solver.nodes,
    lineSolves: solver.lineSolves,
  };
}

// ------------------------------------------------------------------ main

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  for (const id of readdirSync(INPUT_DIR).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    const { grid } = solvePuzzle(puzzle);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
  }
}
