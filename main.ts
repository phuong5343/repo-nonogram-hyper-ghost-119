// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Strategy (written fresh for this entry):
//   1. Exact line solving by forward/backward dynamic programming: for every
//      row and column, decide which cells are forced filled / forced empty in
//      ALL placements consistent with the cells already known, and iterate
//      rows and columns to a fixed point (dirty-queue propagation).
//   2. Failed-literal probing: for the most constrained line, try each unknown
//      cell as filled and as empty with propagation; a contradiction fixes the
//      opposite value. Repeat to a fixed point.
//   3. Depth-first backtracking on the most constrained unknown cell, with
//      propagation after every guess, under a deterministic node budget that
//      scales with puzzle size (never by wall clock, so repeated runs agree
//      byte for byte).
//   4. If the search budget runs out, the best partial grid is completed with
//      empty cells so every puzzle still gets a well-formed answer.
//
// I/O: reads $MAKEFUN_INPUT_DIR/<id>/puzzle.txt (default /input), writes
// $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output). puzzle.txt is
// "<width> <height>", then one clue line per row, then one per column; an
// empty clue is written as "0". Output is one line per row of '#' / '.'.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---- deterministic work budgets (counts only, never wall clock) ----
const PROBE_ROUNDS = 8; // probing rounds per puzzle before DFS
const PROBE_MAX_LINE_UNKNOWNS = 16; // only probe lines with at most this many unknowns
const PROBE_CAP_PER_PUZZLE = 900; // max single-cell probes per puzzle
const DFS_NODE_CAP_MIN = 500; // node budget floor per puzzle
const DFS_NODE_CAP_MAX = 3000; // node budget ceiling per puzzle
const GLOBAL_NODE_BUDGET = 8000; // total DFS nodes across the whole set

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// First value tried at every DFS branch. Planted grids are dense (~0.5
// filled), so guessing FILLED first reaches a consistent grid sooner than
// guessing EMPTY, and wrong FILLED guesses usually contradict quickly.
const DFS_FIRST_GUESS = FILLED;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((s) => s.trim()).filter((s, i) => i === 0 || s.length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (s: string): number[] => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height!; r++) rows.push(clue(lines[1 + r]!));
  for (let c = 0; c < width!; c++) cols.push(clue(lines[1 + height! + c]!));
  return { width: width!, height: height!, rows, cols };
}

// ---- exact line solver -------------------------------------------------
// Scratch tables reused across calls (solveLine is never re-entrant, so one
// set is enough and avoids a fresh allocation per line solved).
const SCRATCH_N = 80;
const SCRATCH_K = 48;
const SCRATCH_STRIDE = SCRATCH_K + 1;
const preScratch = new Uint8Array((SCRATCH_N + 1) * SCRATCH_STRIDE);
const sufScratch = new Uint8Array((SCRATCH_N + 1) * SCRATCH_STRIDE);
const forcedScratch = new Int8Array(SCRATCH_N);
// For one line (clue + current cell values), returns ok=false when no
// placement is consistent, else the cells forced by this line alone:
// forced[i] is FILLED / EMPTY / UNKNOWN.
function solveLine(clue: number[], v: Int8Array): { ok: boolean; forced: Int8Array } {
  const n = v.length;
  const k = clue.length;
  const forced = forcedScratch.subarray(0, n).fill(UNKNOWN);
  const stride = SCRATCH_STRIDE;
  const at = (i: number, j: number): number => i * stride + j;
  // The scratch tables persist between calls, so reset the boundary rows
  // this call reads but never writes: pre[0][j>0] and suf[n][j>0] are 0,
  // pre[0][0] and suf[n][0] are 1.
  for (let j = 0; j <= k; j++) {
    preScratch[at(0, j)] = j === 0 ? 1 : 0;
    sufScratch[at(n, j)] = j === 0 ? 1 : 0;
  }

  // pre[i][j]: first j blocks fit inside cells [0, i).
  const pre = preScratch;
  pre[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) pre[at(i, 0)] = v[i - 1] !== FILLED && pre[at(i - 1, 0)] === 1 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (v[i - 1] !== FILLED && pre[at(i - 1, j)] === 1) ok = 1;
      if (i >= b) {
        let fit = 1;
        for (let t = i - b; t < i; t++) if (v[t] === EMPTY) { fit = 0; break; }
        if (fit === 1) {
          if (j === 1) {
            if (pre[at(i - b, 0)] === 1) ok = 1;
          } else if (i - b - 1 >= 0 && v[i - b - 1] !== FILLED && pre[at(i - b - 1, j - 1)] === 1) {
            ok = 1;
          }
        }
      }
      pre[at(i, j)] = ok;
    }
  }
  if (pre[at(n, k)] !== 1) return { ok: false, forced };

  // suf[i][j]: last j blocks fit inside cells [i, n).
  const suf = sufScratch;
  suf[at(n, 0)] = 1;
  for (let i = n - 1; i >= 0; i--) suf[at(i, 0)] = v[i] !== FILLED && suf[at(i + 1, 0)] === 1 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[k - j]!;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (v[i] !== FILLED && suf[at(i + 1, j)] === 1) ok = 1;
      if (i + b <= n) {
        let fit = 1;
        for (let t = i; t < i + b; t++) if (v[t] === EMPTY) { fit = 0; break; }
        if (fit === 1) {
          if (j === 1) {
            if (suf[at(i + b, 0)] === 1) ok = 1;
          } else if (i + b < n && v[i + b] !== FILLED && suf[at(i + b + 1, j - 1)] === 1) {
            ok = 1;
          }
        }
      }
      suf[at(i, j)] = ok;
    }
  }

  for (let x = 0; x < n; x++) {
    let canFill = false;
    let canEmpty = false;
    if (v[x] !== EMPTY) {
      outer: for (let j = 0; j < k; j++) {
        const b = clue[j]!;
        for (let s = Math.max(0, x - b + 1); s <= x && s + b <= n; s++) {
          let fit = true;
          for (let t = s; t < s + b; t++) if (v[t] === EMPTY) { fit = false; break; }
          if (!fit) continue;
          let preOk: boolean;
          if (j === 0) preOk = pre[at(s, 0)] === 1;
          else preOk = s >= 1 && v[s - 1] !== FILLED && pre[at(s - 1, j)] === 1;
          if (!preOk) continue;
          const rem = k - j - 1;
          let sufOk: boolean;
          if (rem === 0) sufOk = suf[at(s + b, 0)] === 1;
          else sufOk = s + b < n && v[s + b] !== FILLED && suf[at(s + b + 1, rem)] === 1;
          if (sufOk) { canFill = true; break outer; }
        }
      }
    }
    if (v[x] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (pre[at(x, j)] === 1 && suf[at(x + 1, k - j)] === 1) { canEmpty = true; break; }
      }
    }
    if (!canFill && !canEmpty) return { ok: false, forced };
    if (canFill && !canEmpty) forced[x] = FILLED;
    else if (canEmpty && !canFill) forced[x] = EMPTY;
  }
  return { ok: true, forced };
}

// ---- puzzle solver -----------------------------------------------------
// Grid is a flat Int8Array, row-major, UNKNOWN / EMPTY / FILLED.
// Lines are numbered 0..h-1 for rows, h..h+w-1 for columns.
class Solver {
  puzzle: Puzzle;
  grid: Int8Array;
  lineBuf: Int8Array;
  queue: number[];
  inQueue: Uint8Array;
  nodesLeft: number;

  constructor(puzzle: Puzzle, nodesLeft: number) {
    this.puzzle = puzzle;
    this.grid = new Int8Array(puzzle.width * puzzle.height).fill(UNKNOWN);
    this.lineBuf = new Int8Array(Math.max(puzzle.width, puzzle.height));
    this.queue = [];
    this.inQueue = new Uint8Array(puzzle.width + puzzle.height);
    this.nodesLeft = nodesLeft;
  }

  cellIndex(r: number, c: number): number {
    return r * this.puzzle.width + c;
  }

  enqueue(line: number): void {
    if (this.inQueue[line] !== 1) {
      this.inQueue[line] = 1;
      this.queue.push(line);
    }
  }

  enqueueAll(): void {
    for (let l = 0; l < this.puzzle.width + this.puzzle.height; l++) this.enqueue(l);
  }

  // Extract a line's current values into lineBuf.
  readLine(line: number): Int8Array {
    const { width, height } = this.puzzle;
    if (line < height) {
      const base = line * width;
      for (let c = 0; c < width; c++) this.lineBuf[c] = this.grid[base + c]!;
      return this.lineBuf.subarray(0, width);
    }
    const col = line - height;
    for (let r = 0; r < height; r++) this.lineBuf[r] = this.grid[r * width + col]!;
    return this.lineBuf.subarray(0, height);
  }

  clueOf(line: number): number[] {
    return line < this.puzzle.height ? this.puzzle.rows[line]! : this.puzzle.cols[line - this.puzzle.height]!;
  }

  // Write a solved line back; newly fixed cells dirty the crossing lines.
  writeLine(line: number, forced: Int8Array): void {
    const { width, height } = this.puzzle;
    if (line < height) {
      const base = line * width;
      for (let c = 0; c < width; c++) {
        if (forced[c] !== UNKNOWN && this.grid[base + c] === UNKNOWN) {
          this.grid[base + c] = forced[c]!;
          this.enqueue(height + c);
        }
      }
    } else {
      const col = line - height;
      for (let r = 0; r < height; r++) {
        if (forced[r] !== UNKNOWN && this.grid[r * width + col] === UNKNOWN) {
          this.grid[r * width + col] = forced[r]!;
          this.enqueue(r);
        }
      }
    }
  }

  // Propagate forced cells to a fixed point. Returns false on contradiction.
  propagate(): boolean {
    let head = 0;
    while (head < this.queue.length) {
      const line = this.queue[head++]!;
      this.inQueue[line] = 0;
      const values = this.readLine(line);
      const res = solveLine(this.clueOf(line), values);
      if (!res.ok) return false;
      this.writeLine(line, res.forced);
    }
    this.queue.length = 0;
    return true;
  }

  unknownCount(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }

  // The line (row or column) with the fewest unknown cells (> 0), or -1.
  mostConstrainedLine(maxUnknowns: number): number {
    const { width, height } = this.puzzle;
    let best = -1;
    let bestU = maxUnknowns + 1;
    for (let r = 0; r < height; r++) {
      let u = 0;
      const base = r * width;
      for (let c = 0; c < width; c++) if (this.grid[base + c] === UNKNOWN) u++;
      if (u > 0 && u < bestU) { bestU = u; best = r; if (u === 1) return best; }
    }
    for (let c = 0; c < width; c++) {
      let u = 0;
      for (let r = 0; r < height; r++) if (this.grid[r * width + c] === UNKNOWN) u++;
      if (u > 0 && u < bestU) { bestU = u; best = height + c; if (u === 1) return best; }
    }
    return best;
  }

  // Try assigning cell idx = val on a scratch copy; true when propagation
  // of that copy still succeeds (no contradiction).
  trialHolds(idx: number, val: number): boolean {
    const saved = this.grid;
    const copy = new Solver(this.puzzle, this.nodesLeft);
    copy.grid.set(saved);
    copy.grid[idx] = val;
    const { width, height } = this.puzzle;
    const r = Math.floor(idx / width);
    const c = idx % width;
    copy.enqueue(r);
    copy.enqueue(height + c);
    return copy.propagate();
  }

  // Failed-literal probing on the most constrained line. Returns false if
  // the current grid itself is contradictory (caller treats as unsolved).
  probe(probeBudget: { left: number }): boolean {
    for (let round = 0; round < PROBE_ROUNDS; round++) {
      if (!this.propagate()) return false;
      const line = this.mostConstrainedLine(PROBE_MAX_LINE_UNKNOWNS);
      if (line === -1) return true;
      const { width, height } = this.puzzle;
      const cells: number[] = [];
      if (line < height) {
        const base = line * width;
        for (let c = 0; c < width; c++) if (this.grid[base + c] === UNKNOWN) cells.push(base + c);
      } else {
        const col = line - height;
        for (let r = 0; r < height; r++) if (this.grid[r * width + col] === UNKNOWN) cells.push(r * width + col);
      }
      let fixedAny = false;
      for (const idx of cells) {
        if (this.grid[idx] !== UNKNOWN) continue;
        if (probeBudget.left <= 0) return true;
        probeBudget.left--;
        if (!this.trialHolds(idx, FILLED)) {
          this.grid[idx] = EMPTY;
          const r = Math.floor(idx / width);
          const c = idx % width;
          this.enqueue(r);
          this.enqueue(height + c);
          fixedAny = true;
          continue;
        }
        if (probeBudget.left <= 0) return true;
        probeBudget.left--;
        if (!this.trialHolds(idx, EMPTY)) {
          this.grid[idx] = FILLED;
          const r = Math.floor(idx / width);
          const c = idx % width;
          this.enqueue(r);
          this.enqueue(height + c);
          fixedAny = true;
        }
      }
      if (!fixedAny) return true;
      if (!this.propagate()) return false;
    }
    return true;
  }

  // Depth-first search with propagation after each guess. Returns true when
  // a complete consistent grid is found in this.grid.
  dfs(shared: { left: number }): boolean {
    if (!this.propagate()) return false;
    if (this.unknownCount() === 0) return true;
    if (shared.left <= 0) return false;
    shared.left--;
    const line = this.mostConstrainedLine(Number.MAX_SAFE_INTEGER);
    if (line === -1) return true;
    const { width, height } = this.puzzle;
    let idx = -1;
    if (line < height) {
      const base = line * width;
      for (let c = 0; c < width; c++) if (this.grid[base + c] === UNKNOWN) { idx = base + c; break; }
    } else {
      const col = line - height;
      for (let r = 0; r < height; r++) if (this.grid[r * width + col] === UNKNOWN) { idx = r * width + col; break; }
    }
    // Try the likelier value first (see DFS_FIRST_GUESS), then the other.
    const secondGuess = DFS_FIRST_GUESS === FILLED ? EMPTY : FILLED;
    for (const val of [DFS_FIRST_GUESS, secondGuess]) {
      const child = new Solver(this.puzzle, this.nodesLeft);
      child.grid.set(this.grid);
      child.grid[idx] = val;
      const r = Math.floor(idx / width);
      const c = idx % width;
      child.enqueue(r);
      child.enqueue(height + c);
      if (child.dfs(shared)) {
        this.grid.set(child.grid);
        return true;
      }
      if (shared.left <= 0) return false;
    }
    return false;
  }

  // Solve one puzzle; always leaves a complete grid (unknowns become EMPTY).
  // `shared` is the global node budget; `cap` is this puzzle's own ceiling.
  solve(shared: { left: number }, cap: number): void {
    this.enqueueAll();
    const probeBudget = { left: PROBE_CAP_PER_PUZZLE };
    const ok = this.probe(probeBudget);
    if (ok && this.unknownCount() > 0) {
      this.enqueueAll();
      const local = { left: Math.min(cap, shared.left) };
      const before = local.left;
      this.dfs(local);
      shared.left = Math.max(0, shared.left - (before - local.left));
    }
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) this.grid[i] = EMPTY;
  }

  render(): string {
    const { width, height } = this.puzzle;
    const out: string[] = [];
    for (let r = 0; r < height; r++) {
      let line = '';
      const base = r * width;
      for (let c = 0; c < width; c++) line += this.grid[base + c] === FILLED ? '#' : '.';
      out.push(line);
    }
    return out.join('\n') + '\n';
  }
}

// ---- driver ------------------------------------------------------------
// Node budget per puzzle scales with size; the remainder is shared so the
// whole set stays inside the 60 s wall by work, never by clock.
function nodeCapFor(puzzle: Puzzle): number {
  const cells = puzzle.width * puzzle.height;
  // Medium puzzles (up to ~2000 cells) get a real search budget: they are
  // close to solvable. The 60-70-side puzzles are not cracked by single-cell
  // DFS at any affordable budget, so they get a small cap to keep the whole
  // set well inside the 60 s wall instead of burning it.
  if (cells <= 2000) return Math.min(DFS_NODE_CAP_MAX, Math.max(DFS_NODE_CAP_MIN, cells));
  return 400;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const shared = { left: GLOBAL_NODE_BUDGET };
  for (const id of ids) {
    let puzzle: Puzzle;
    try {
      puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    } catch {
      continue;
    }
    const cap = nodeCapFor(puzzle);
    const solver = new Solver(puzzle, cap);
    solver.solve(shared, cap);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), solver.render());
  }
}

main();
