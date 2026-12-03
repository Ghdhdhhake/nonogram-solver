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
 * Scratch arrays A, B and fillPref are caller-owned and reused across calls.
 */
function solveLine(
  state: Int8Array,
  clue: number[],
  forced: Int8Array,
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
        if (
          i >= L &&
          rangeFillable(i - L, i) &&
          (i - L === 0 || state[i - L - 1] !== FILLED) &&
          A[(i - L - 1) * W + (j - 1)]
        ) {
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
  const canFill = new Uint8Array(n);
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
  readonly A: Uint8Array;
  readonly B: Uint8Array;
  readonly fillPref: Int32Array;
  readonly queue: Int32Array;
  readonly inQueue: Uint8Array;
  propagations = 0;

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
    this.A = new Uint8Array((maxLen + 1) * (maxBlocks + 1));
    this.B = new Uint8Array((maxLen + 2) * (maxBlocks + 1));
    this.fillPref = new Int32Array(maxLen + 1);
    this.queue = new Int32Array(p.width + p.height);
    this.inQueue = new Uint8Array(p.width + p.height);
  }

  /** Solve line `id` (0..H-1 rows, H..H+W-1 columns) of `grid`, applying forced cells. */
  private solveLineInto(grid: Int8Array, id: number): PropStatus | 'ok' {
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
    if (!solveLine(line.subarray(0, n), clue, this.forced, this.A, this.B, this.fillPref)) {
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

  propagate(grid: Int8Array): PropStatus {
    this.propagations++;
    this.inQueue.fill(0);
    let head = 0;
    this.qTail = 0;
    const total = this.H + this.W;
    for (let id = 0; id < total; id++) {
      this.queue[this.qTail++] = id;
      this.inQueue[id] = 1;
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

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const prop = new Propagator(puzzle);
  prop.propagate(grid);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
