// Nonogram solver: exact dynamic-programming line solving to a fixed point.
// Written from scratch in this session. Deterministic: no clock, no randomness;
// work budgets scale with puzzle size only.
//
// Usage: node main.ts  (reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt)
// Local run: MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const raw = text.split('\n');
  const [width, height] = raw[0]!.trim().split(/\s+/).map(Number);
  const clue = (line: string | undefined): number[] => {
    const t = (line ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(raw[1 + y]));
  const cols: number[][] = [];
  for (let x = 0; x < width!; x++) cols.push(clue(raw[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

/**
 * Exact line solver. `state` holds one row or column (UNKNOWN/FILLED/EMPTY),
 * `clue` its block lengths. Writes every cell all consistent placements agree
 * on into `forced` (UNKNOWN where placements disagree). Returns false when no
 * placement is consistent with the known cells (contradiction).
 *
 * Two dynamic programs over the line: A[i][j] = the first j blocks fit in the
 * first i cells; B[i][j] = blocks j..k-1 fit in cells [i..n). A cell can be
 * filled iff some block covers it with a fitting prefix before it and suffix
 * after it; it can be empty iff some split of the blocks fits around it.
 * Scratch arrays A, B, fillPref and canFill are caller-owned and reused across calls.
 */
function solveLine(
  state: Int8Array,
  clue: number[],
  forced: Int8Array,
  canFill: Uint8Array,
  A: Uint8Array,
  B: Uint8Array,
  fillPref: Int32Array,
): boolean {
  const n = state.length;
  const k = clue.length;
  const W = k + 1;

  fillPref[0] = 0;
  for (let i = 0; i < n; i++) fillPref[i + 1] = fillPref[i] + (state[i] !== EMPTY ? 1 : 0);
  const rangeFillable = (a: number, b: number): boolean => fillPref[b]! - fillPref[a]! === b - a;

  // A[i][j]: first j blocks in first i cells.
  A.fill(0, 0, (n + 1) * W);
  A[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (state[i - 1] !== FILLED && A[(i - 1) * W + j]) v = 1;
      if (!v && j > 0) {
        const L = clue[j - 1]!;
        // A block starting at cell 0 has no prefix: valid only as the first block.
        const before = i - L - 1 < 0 ? j - 1 === 0 : !!A[(i - L - 1) * W + (j - 1)];
        if (i >= L && rangeFillable(i - L, i) && (i - L === 0 || state[i - L - 1] !== FILLED) && before) {
          v = 1;
        }
      }
      A[i * W + j] = v;
    }
  }
  if (!A[n * W + k]) return false;

  // B[i][j]: blocks j..k-1 in cells [i..n). B has n+2 rows so a block ending
  // exactly at n can look one cell past the end.
  B.fill(0, 0, (n + 2) * W);
  B[n * W + k] = 1;
  B[(n + 1) * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (state[i] !== FILLED && B[(i + 1) * W + j]) v = 1;
      if (!v && j < k) {
        const L = clue[j]!;
        if (
          i + L <= n &&
          rangeFillable(i, i + L) &&
          (i + L === n || state[i + L] !== FILLED) &&
          B[(i + L + 1) * W + (j + 1)]
        ) {
          v = 1;
        }
      }
      B[i * W + j] = v;
    }
  }

  // canEmpty[c]: some split of the blocks fits with c empty.
  // canFill[c]: some block covers c with a fitting prefix and suffix.
  canFill.fill(0, 0, n);
  for (let j = 0; j < k; j++) {
    const L = clue[j]!;
    for (let s = 0; s + L <= n; s++) {
      if (!rangeFillable(s, s + L)) continue;
      if (s > 0 && state[s - 1] === FILLED) continue;
      if (s + L < n && state[s + L] === FILLED) continue;
      const before = s === 0 ? j === 0 : !!A[(s - 1) * W + j];
      if (!before) continue;
      if (!B[(s + L + 1) * W + (j + 1)]) continue;
      for (let c = s; c < s + L; c++) canFill[c] = 1;
    }
  }
  for (let c = 0; c < n; c++) {
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (A[c * W + j] && B[(c + 1) * W + j]) {
        canEmpty = 1;
        break;
      }
    }
    const s = state[c]!;
    if (s === FILLED) {
      forced[c] = FILLED;
      if (!canFill[c]) return false;
    } else if (s === EMPTY) {
      forced[c] = EMPTY;
      if (!canEmpty) return false;
    } else if (canFill[c] && !canEmpty) {
      forced[c] = FILLED;
    } else if (!canFill[c] && canEmpty) {
      forced[c] = EMPTY;
    } else if (!canFill[c] && !canEmpty) {
      return false;
    } else {
      forced[c] = UNKNOWN;
    }
  }
  return true;
}

type PropStatus = 'solved' | 'stuck' | 'contradiction';

/** Queue-based line propagation over one puzzle's grid. */
class Propagator {
  readonly W: number;
  readonly H: number;
  readonly rows: number[][];
  readonly cols: number[][];
  readonly line: Int8Array;
  readonly forced: Int8Array;
  readonly canFill: Uint8Array;
  readonly A: Uint8Array;
  readonly B: Uint8Array;
  readonly fillPref: Int32Array;
  readonly queue: Int32Array;
  readonly inQueue: Uint8Array;
  propagations = 0;
  lineSolves = 0;

  constructor(p: Puzzle) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    const maxLen = Math.max(p.width, p.height);
    const maxBlocks = Math.max(
      1,
      ...p.rows.map((r) => r.length),
      ...p.cols.map((c) => c.length),
    );
    this.line = new Int8Array(maxLen);
    this.forced = new Int8Array(maxLen);
    this.canFill = new Uint8Array(maxLen);
    this.A = new Uint8Array((maxLen + 1) * (maxBlocks + 1));
    this.B = new Uint8Array((maxLen + 2) * (maxBlocks + 1));
    this.fillPref = new Int32Array(maxLen + 1);
    this.queue = new Int32Array(p.width + p.height);
    this.inQueue = new Uint8Array(p.width + p.height);
  }

  /** Solve line `id` (0..H-1 rows, H..H+W-1 columns) of `grid`, applying forced cells. */
  private solveLineInto(grid: Int8Array, id: number): PropStatus | 'ok' {
    this.lineSolves++;
    const isRow = id < this.H;
    const idx = isRow ? id : id - this.H;
    const clue = (isRow ? this.rows[idx] : this.cols[idx])!;
    const n = isRow ? this.W : this.H;
    const line = this.line;
    if (isRow) {
      const base = idx * this.W;
      for (let i = 0; i < n; i++) line[i] = grid[base + i]!;
    } else {
      for (let i = 0; i < n; i++) line[i] = grid[i * this.W + idx]!;
    }
    // A line with no unknown cell was verified consistent when it became
    // full, and cannot change, so there is nothing to solve.
    let hasUnknown = false;
    for (let i = 0; i < n; i++) {
      if (line[i] === UNKNOWN) {
        hasUnknown = true;
        break;
      }
    }
    if (!hasUnknown) return 'ok';
    if (!solveLine(line.subarray(0, n), clue, this.forced, this.canFill, this.A, this.B, this.fillPref)) {
      return 'contradiction';
    }
    let changed = false;
    for (let i = 0; i < n; i++) {
      const f = this.forced[i]!;
      if (f === UNKNOWN) continue;
      const pos = isRow ? idx * this.W + i : i * this.W + idx;
      if (grid[pos] === UNKNOWN) {
        grid[pos] = f;
        changed = true;
        const other = isRow ? this.H + i : i;
        if (!this.inQueue[other]) {
          this.inQueue[other] = 1;
          this.queue[this.qTail++ % this.queue.length] = other;
        }
      } else if (grid[pos] !== f) {
        return 'contradiction';
      }
    }
    return changed ? 'ok' : 'ok';
  }

  private qTail = 0;

  /**
   * Propagate line solving to a fixed point. `seeds` names the lines that may
   * have changed since the grid was last at a fixed point (null = all lines,
   * for a fresh grid); only those lines and the ones their changes touch are
   * solved, so a probe trial that flips one cell costs a few line solves
   * instead of a whole-grid pass.
   */
  propagate(grid: Int8Array, seeds: number[] | null): PropStatus {
    this.propagations++;
    this.inQueue.fill(0);
    let head = 0;
    this.qTail = 0;
    const total = this.H + this.W;
    if (seeds === null) {
      for (let id = 0; id < total; id++) {
        this.queue[this.qTail++] = id;
        this.inQueue[id] = 1;
      }
    } else {
      for (const id of seeds) {
        if (!this.inQueue[id]) {
          this.inQueue[id] = 1;
          this.queue[this.qTail++] = id;
        }
      }
    }
    while (head < this.qTail) {
      const id = this.queue[head++ % this.queue.length]!;
      this.inQueue[id] = 0;
      const r = this.solveLineInto(grid, id);
      if (r === 'contradiction') return 'contradiction';
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// Work budget for one puzzle, in line solves. Scales with puzzle size only,
// never with the clock, so two runs always do the same work. The middle band
// (40-50 a side) is where probing plus a little search finishes puzzles, so
// it gets the most room; the biggest band resists both, so its spend is capped.
function workBudget(p: Puzzle): number {
  const area = p.width * p.height;
  if (area < 1200) return 150_000;
  if (area < 3000) return 250_000;
  return 100_000;
}

const MAX_DEPTH = 2000;
// Probe at most this many unknown cells of the chosen line per search node;
// more than that and branching is cheaper than exhaustive probing.
const MAX_PROBE_CELLS = 8;

/**
 * Full probing: line-solve to a fixed point, then try every unknown cell
 * both ways. A value that contradicts is ruled out (the other value is set,
 * with the whole trial grid's deductions adopted); where neither contradicts,
 * every cell both trials agree on is set. Passes repeat until one moves
 * nothing. Returns 'solved' with the grid filled, 'contradiction', or
 * 'stuck' when probing settles nothing more (or the budget runs out).
 */
function probe(prop: Propagator, grid: Int8Array, budget: number): PropStatus {
  const W = prop.W;
  const H = prop.H;
  const N = grid.length;
  let st = prop.propagate(grid, null);
  if (st !== 'stuck') return st;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < N; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (prop.lineSolves >= budget) return 'stuck';
      const y = Math.floor(cell / W);
      const x = cell % W;
      const seeds = [y, H + x];
      const t1 = grid.slice();
      t1[cell] = FILLED;
      const r1 = prop.propagate(t1, seeds);
      if (r1 === 'solved') {
        grid.set(t1);
        return 'solved';
      }
      const t2 = grid.slice();
      t2[cell] = EMPTY;
      const r2 = prop.propagate(t2, seeds);
      if (r2 === 'solved') {
        grid.set(t2);
        return 'solved';
      }
      if (r1 === 'contradiction' && r2 === 'contradiction') return 'contradiction';
      if (r1 === 'contradiction') {
        // FILLED is impossible: the cell is EMPTY, and the EMPTY trial's
        // whole propagated grid is sound to adopt.
        grid.set(t2);
        moved = true;
        continue;
      }
      if (r2 === 'contradiction') {
        grid.set(t1);
        moved = true;
        continue;
      }
      // Neither trial contradicts: keep what they agree on.
      const changedLines: number[] = [];
      const changedSet = new Set<number>();
      for (let i = 0; i < N; i++) {
        if (grid[i] === UNKNOWN && t1[i] !== UNKNOWN && t1[i] === t2[i]) {
          grid[i] = t1[i];
          const cy = Math.floor(i / W);
          const cx = i % W;
          if (!changedSet.has(cy)) {
            changedSet.add(cy);
            changedLines.push(cy);
          }
          const cc = H + cx;
          if (!changedSet.has(cc)) {
            changedSet.add(cc);
            changedLines.push(cc);
          }
        }
      }
      if (changedLines.length > 0) {
        moved = true;
        const r = prop.propagate(grid, changedLines);
        if (r !== 'stuck') return r;
      }
    }
  }
  return 'stuck';
}

/** The line (row or column) with the fewest unknown cells, and their positions. */
function pickLine(prop: Propagator, grid: Int8Array): { cells: number[] } | null {
  const W = prop.W;
  const H = prop.H;
  let best: number[] | null = null;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    const cells: number[] = [];
    const base = y * W;
    for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) cells.push(base + x);
    if (cells.length > 0 && cells.length < bestCount) {
      bestCount = cells.length;
      best = cells;
      if (bestCount === 1) return { cells: best };
    }
  }
  for (let x = 0; x < W; x++) {
    const cells: number[] = [];
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
    if (cells.length > 0 && cells.length < bestCount) {
      bestCount = cells.length;
      best = cells;
      if (bestCount === 1) return { cells: best };
    }
  }
  return best ? { cells: best } : null;
}

/**
 * Depth-first search over line propagation. At each node: propagate to a
 * fixed point; probe the unknown cells of the most constrained line both
 * ways (a value that contradicts is ruled out, a value that solves wins);
 * if probing settles nothing, branch on one cell, filled first, then empty.
 * Returns a solved grid, or null when the node contradicts or the budget runs out.
 */
/**
 * Depth-first search over line propagation. At each node: propagate to a
 * fixed point; probe the unknown cells of the most constrained line both
 * ways (a value that contradicts is ruled out, a value that solves wins);
 * if probing settles nothing, branch on one cell, filled first, then empty.
 * `seeds` names the lines that may have changed since the last fixed point.
 * Returns a solved grid, or null when the node contradicts or the budget runs out.
 */
function search(
  prop: Propagator,
  grid: Int8Array,
  budget: number,
  depth: number,
  seeds: number[] | null,
): Int8Array | null {
  if (prop.lineSolves >= budget || depth > MAX_DEPTH) return null;
  const st = prop.propagate(grid, seeds);
  if (st === 'solved') return grid;
  if (st === 'contradiction') return null;
  const pick = pickLine(prop, grid);
  if (!pick) return null;
  const cells = pick.cells;
  const W = prop.W;
  const H = prop.H;
  // Probing pass: try every unknown cell of the chosen line both ways and
  // collect every ruling-out, instead of restarting after the first one.
  // `pending` holds the lines of cells forced during this pass; a trial must
  // seed those too, since they are set in the grid but not yet propagated.
  const pending: number[] = [];
  const pendingSet = new Set<number>();
  const markPending = (cell: number): void => {
    const y = Math.floor(cell / W);
    const x = cell % W;
    if (!pendingSet.has(y)) {
      pendingSet.add(y);
      pending.push(y);
    }
    const c = H + x;
    if (!pendingSet.has(c)) {
      pendingSet.add(c);
      pending.push(c);
    }
  };
  let deduced = false;
  const probeCount = Math.min(cells.length, MAX_PROBE_CELLS);
  for (let ci = 0; ci < probeCount; ci++) {
    const cell = cells[ci]!;
    if (grid[cell] !== UNKNOWN) continue;
    if (prop.lineSolves >= budget) return null;
    const y = Math.floor(cell / W);
    const x = cell % W;
    const trialSeeds = [y, H + x, ...pending];
    const t1 = grid.slice();
    t1[cell] = FILLED;
    const r1 = prop.propagate(t1, trialSeeds);
    if (r1 === 'solved') return t1;
    if (r1 === 'contradiction') {
      grid[cell] = EMPTY;
      markPending(cell);
      deduced = true;
      continue;
    }
    if (prop.lineSolves >= budget) return null;
    const t2 = grid.slice();
    t2[cell] = EMPTY;
    const r2 = prop.propagate(t2, trialSeeds);
    if (r2 === 'solved') return t2;
    if (r2 === 'contradiction') {
      grid[cell] = FILLED;
      markPending(cell);
      deduced = true;
    }
  }
  if (deduced) return search(prop, grid, budget, depth, pending);
  const cell = cells.find((c) => grid[c] === UNKNOWN);
  if (cell === undefined) return null;
  const y = Math.floor(cell / W);
  const x = cell % W;
  const branchSeeds = [y, H + x];
  const t1 = grid.slice();
  t1[cell] = FILLED;
  const a = search(prop, t1, budget, depth + 1, branchSeeds);
  if (a) return a;
  const t2 = grid.slice();
  t2[cell] = EMPTY;
  return search(prop, t2, budget, depth + 1, branchSeeds);
}

/** Independent check that a full grid satisfies every row and column clue. */
function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const lineClue = (cells: ArrayLike<number>): number[] => {
    const out: number[] = [];
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    if (!same(lineClue(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y]!)) return false;
  }
  const col = new Int8Array(p.height);
  for (let x = 0; x < p.width; x++) {
    for (let y = 0; y < p.height; y++) col[y] = grid[y * p.width + x]!;
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  const prop = new Propagator(p);
  const budget = workBudget(p);
  const probed = probe(prop, grid, budget);
  let solved: Int8Array | null = null;
  let fallback: Int8Array;
  if (probed === 'solved') {
    solved = grid;
    fallback = grid;
  } else if (probed === 'contradiction') {
    return grid;
  } else {
    // Keep the probed grid: if the search ever handed back a grid that fails
    // the independent check, the probed partial grid is the safe answer.
    fallback = grid.slice();
    solved = search(prop, grid, budget, 0, null);
  }
  // A grid is only trusted as solved when it independently satisfies every clue.
  if (solved && verifyGrid(p, solved)) return solved;
  return fallback;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
