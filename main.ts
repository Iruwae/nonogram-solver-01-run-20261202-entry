// Nonogram solver: per-line placement DP, constraint propagation to a
// fixpoint, then DFS branching on the most-constrained line.
// Deterministic: no clock, no randomness, no environment-dependent
// behaviour. Work is budgeted by puzzle size (DFS node caps), never by
// wall-clock time, so two runs are byte-identical.
//
// Performance design: propagation is incremental (only lines touching a
// changed cell are re-solved) and DFS backtracks through an undo trail
// instead of copying the grid at every node.
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- parsing
function parsePuzzle(text: string): {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
} {
  const lines = text.split('\n');
  const head = (lines[0] ?? '').trim().split(/\s+/);
  const w = Number(head[0]);
  const h = Number(head[1]);
  const readClue = (s: string): number[] => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let i = 0; i < h; i++) rows.push(readClue(lines[1 + i] ?? ''));
  const cols: number[][] = [];
  for (let j = 0; j < w; j++) cols.push(readClue(lines[1 + h + j] ?? ''));
  return { w, h, rows, cols };
}

// ------------------------------------------------------- line DP (forcing)
// Scratch buffers reused across calls (lineForced is never re-entered).
// Max line length is 70, max block count 35.
const SCRATCH_N = 70;
const SCRATCH_K = 36;
const _pref = new Uint8Array((SCRATCH_N + 1) * SCRATCH_K);
const _suff = new Uint8Array((SCRATCH_N + 1) * SCRATCH_K);
const _z = new Int32Array(SCRATCH_N + 1);
const _diff = new Int32Array(SCRATCH_N + 1);
const _states = new Int8Array(SCRATCH_N);
const _forced = new Int8Array(SCRATCH_N);

// states: -1 unknown, 0 empty, 1 filled, length n. Writes the forced
// cells into _forced (1 / 0 / -1). Returns false when the line has no
// placement consistent with the known cells.
function lineForced(states: Int8Array, n: number, clues: number[]): boolean {
  const k = clues.length;
  const stride = k + 1;
  const pIdx = (i: number, b: number): number => i * stride + b;
  for (let i = 0; i < n; i++) _forced[i] = -1;
  _z[0] = 0;
  for (let i = 0; i < n; i++) _z[i + 1] = _z[i] + (states[i] === 0 ? 1 : 0);
  const fillable = (s: number, e: number): boolean => _z[e] - _z[s] === 0;

  // pref[i][b]: first b blocks fit inside cells [0..i).
  _pref[pIdx(0, 0)] = 1;
  for (let b = 1; b <= k; b++) _pref[pIdx(0, b)] = 0;
  for (let i = 1; i <= n; i++) {
    _pref[pIdx(i, 0)] = _pref[pIdx(i - 1, 0)] && states[i - 1] !== 1 ? 1 : 0;
    for (let b = 1; b <= k; b++) {
      let v = 0;
      if (_pref[pIdx(i - 1, b)] && states[i - 1] !== 1) v = 1;
      const len = clues[b - 1]!;
      if (i >= len) {
        const s = i - len;
        if (fillable(s, i)) {
          if (s === 0) {
            if (_pref[pIdx(0, b - 1)]) v = 1;
          } else if (_pref[pIdx(s - 1, b - 1)] && states[s - 1] !== 1) {
            v = 1;
          }
        }
      }
      _pref[pIdx(i, b)] = v;
    }
  }
  // suff[i][b]: blocks b..k-1 fit inside cells [i..n).
  _suff[pIdx(n, k)] = 1;
  for (let b = 0; b < k; b++) _suff[pIdx(n, b)] = 0;
  for (let i = n - 1; i >= 0; i--) {
    _suff[pIdx(i, k)] = _suff[pIdx(i + 1, k)] && states[i] !== 1 ? 1 : 0;
    for (let b = 0; b < k; b++) {
      let v = 0;
      if (_suff[pIdx(i + 1, b)] && states[i] !== 1) v = 1;
      const len = clues[b]!;
      if (i + len <= n && fillable(i, i + len)) {
        const e = i + len;
        if (e === n) {
          if (_suff[pIdx(n, b + 1)]) v = 1;
        } else if (_suff[pIdx(e + 1, b + 1)] && states[e] !== 1) {
          v = 1;
        }
      }
      _suff[pIdx(i, b)] = v;
    }
  }
  if (!_pref[pIdx(n, k)]) return false;

  // canFilled[i]: some placement fills cell i (difference array over
  // the valid start positions of each block).
  for (let i = 0; i <= n; i++) _diff[i] = 0;
  for (let b = 0; b < k; b++) {
    const len = clues[b]!;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (!fillable(s, e)) continue;
      const preOk = s === 0 ? _pref[pIdx(0, b)] === 1 : _pref[pIdx(s - 1, b)] === 1 && states[s - 1] !== 1;
      if (!preOk) continue;
      const sufOk = e === n ? _suff[pIdx(n, b + 1)] === 1 : _suff[pIdx(e + 1, b + 1)] === 1 && states[e] !== 1;
      if (!sufOk) continue;
      _diff[s]++;
      _diff[e]--;
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += _diff[i];
    const canFilled = run > 0;
    let canEmpty = false;
    for (let b = 0; b <= k; b++) {
      if (_pref[pIdx(i, b)] && _suff[pIdx(i + 1, b)]) {
        canEmpty = true;
        break;
      }
    }
    if (!canFilled && !canEmpty) return false;
    if (canFilled && !canEmpty) _forced[i] = 1;
    else if (canEmpty && !canFilled) _forced[i] = 0;
  }
  return true;
}

// ------------------------------------------------- placement count / list
// Number of placements of `clues` consistent with `states`, capped at
// cap+1 (so "cap+1" means "more than cap").
function countPlacements(states: Int8Array, n: number, clues: number[], cap: number): number {
  const k = clues.length;
  const stride = k + 1;
  const cnt = new Float64Array((n + 1) * stride);
  const cIdx = (i: number, b: number): number => i * stride + b;
  const lim = cap + 1;
  const z = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) z[i + 1] = z[i] + (states[i] === 0 ? 1 : 0);
  cnt[cIdx(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    cnt[cIdx(i, 0)] = states[i - 1] !== 1 ? cnt[cIdx(i - 1, 0)] : 0;
    for (let b = 1; b <= k; b++) {
      let v = states[i - 1] !== 1 ? cnt[cIdx(i - 1, b)] : 0;
      const len = clues[b - 1]!;
      if (i >= len) {
        const s = i - len;
        if (z[i] - z[s] === 0) {
          let add = 0;
          if (s === 0) add = cnt[cIdx(0, b - 1)];
          else if (states[s - 1] !== 1) add = cnt[cIdx(s - 1, b - 1)];
          v += add;
          if (v > lim) v = lim;
        }
      }
      cnt[cIdx(i, b)] = v;
    }
  }
  return cnt[cIdx(n, k)];
}

// Per-cell fill probabilities over the line's placements, from
// forward/backward placement counts (capped, so ratios stay sane).
// Returns null when the line has no placement. p[i] in [0, 1].
function lineMarginals(states: Int8Array, n: number, clues: number[]): Float64Array | null {
  const k = clues.length;
  const stride = k + 1;
  const CAP = 1e15;
  const z = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) z[i + 1] = z[i] + (states[i] === 0 ? 1 : 0);
  const fillable = (s: number, e: number): boolean => z[e] - z[s] === 0;
  // fwd[i][b]: ways to place the first b blocks inside [0..i).
  const fwd = new Float64Array((n + 1) * stride);
  const fIdx = (i: number, b: number): number => i * stride + b;
  fwd[fIdx(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    fwd[fIdx(i, 0)] = states[i - 1] !== 1 ? fwd[fIdx(i - 1, 0)] : 0;
    for (let b = 1; b <= k; b++) {
      let v = states[i - 1] !== 1 ? fwd[fIdx(i - 1, b)] : 0;
      const len = clues[b - 1]!;
      if (i >= len) {
        const s = i - len;
        if (fillable(s, i)) {
          let add = 0;
          if (s === 0) add = fwd[fIdx(0, b - 1)];
          else if (states[s - 1] !== 1) add = fwd[fIdx(s - 1, b - 1)];
          v += add;
          if (v > CAP) v = CAP;
        }
      }
      fwd[fIdx(i, b)] = v;
    }
  }
  const total = fwd[fIdx(n, k)];
  if (total === 0) return null;
  // bwd[i][b]: ways to place blocks b..k-1 inside [i..n).
  const bwd = new Float64Array((n + 1) * stride);
  const bIdx = (i: number, b: number): number => i * stride + b;
  bwd[bIdx(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    bwd[bIdx(i, k)] = states[i] !== 1 ? bwd[bIdx(i + 1, k)] : 0;
    for (let b = 0; b < k; b++) {
      let v = states[i] !== 1 ? bwd[bIdx(i + 1, b)] : 0;
      const len = clues[b]!;
      if (i + len <= n && fillable(i, i + len)) {
        const e = i + len;
        let add = 0;
        if (e === n) add = bwd[bIdx(n, b + 1)];
        else if (states[e] !== 1) add = bwd[bIdx(e + 1, b + 1)];
        v += add;
        if (v > CAP) v = CAP;
      }
      bwd[bIdx(i, b)] = v;
    }
  }
  // Fill counts per cell via a difference array over valid (block, start).
  const diff = new Float64Array(n + 1);
  for (let b = 0; b < k; b++) {
    const len = clues[b]!;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (!fillable(s, e)) continue;
      let pre = 0;
      if (s === 0) pre = fwd[fIdx(0, b)];
      else if (states[s - 1] !== 1) pre = fwd[fIdx(s - 1, b)];
      if (pre === 0) continue;
      let suf = 0;
      if (e === n) suf = bwd[bIdx(n, b + 1)];
      else if (states[e] !== 1) suf = bwd[bIdx(e + 1, b + 1)];
      if (suf === 0) continue;
      const w = pre * suf;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  const p = new Float64Array(n);
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i];
    p[i] = run / total;
  }
  return p;
}

// Per-cell fill probabilities over a line's placements, weighted by
// per-cell weights w1 (P(filled) from the other direction). Validated
// against brute force. Uses module scratch buffers (never re-entered).
const _wP1 = new Float64Array(SCRATCH_N + 1);
const _wW0 = new Float64Array(SCRATCH_N);
const _wFwd = new Float64Array((SCRATCH_N + 1) * SCRATCH_K);
const _wBwd = new Float64Array((SCRATCH_N + 1) * SCRATCH_K);
const _wDiff = new Float64Array(SCRATCH_N + 1);
const _wOut = new Float64Array(SCRATCH_N);
const _w1 = new Float64Array(SCRATCH_N);

function weightedMarginals(w1: Float64Array, n: number, clues: number[]): Float64Array | null {
  const k = clues.length;
  const stride = k + 1;
  for (let i = 0; i < n; i++) {
    const a = Math.min(1 - 1e-6, Math.max(1e-6, w1[i]!));
    w1[i] = a;
    _wW0[i] = 1 - a;
  }
  _wP1[0] = 1;
  for (let i = 0; i < n; i++) _wP1[i + 1] = _wP1[i]! * w1[i]!;
  const fIdx = (i: number, b: number): number => i * stride + b;
  _wFwd[fIdx(0, 0)] = 1;
  for (let b = 1; b <= k; b++) _wFwd[fIdx(0, b)] = 0;
  for (let i = 1; i <= n; i++) {
    _wFwd[fIdx(i, 0)] = _wFwd[fIdx(i - 1, 0)] * _wW0[i - 1]!;
    for (let b = 1; b <= k; b++) {
      let v = _wFwd[fIdx(i - 1, b)] * _wW0[i - 1]!;
      const len = clues[b - 1]!;
      if (i >= len) {
        const s = i - len;
        const blockW = _wP1[i]! / _wP1[s]!;
        if (s === 0) v += _wFwd[fIdx(0, b - 1)] * blockW;
        else v += _wFwd[fIdx(s - 1, b - 1)] * _wW0[s - 1]! * blockW;
      }
      _wFwd[fIdx(i, b)] = v;
    }
  }
  const total = _wFwd[fIdx(n, k)]!;
  if (!(total > 0) || !isFinite(total)) return null;
  const gIdx = (i: number, b: number): number => i * stride + b;
  _wBwd[gIdx(n, k)] = 1;
  for (let b = 0; b < k; b++) _wBwd[gIdx(n, b)] = 0;
  for (let i = n - 1; i >= 0; i--) {
    _wBwd[gIdx(i, k)] = _wBwd[gIdx(i + 1, k)] * _wW0[i]!;
    for (let b = 0; b < k; b++) {
      let v = _wBwd[gIdx(i + 1, b)] * _wW0[i]!;
      const len = clues[b]!;
      if (i + len <= n) {
        const e = i + len;
        const blockW = _wP1[e]! / _wP1[i]!;
        if (e === n) v += _wBwd[gIdx(n, b + 1)] * blockW;
        else v += _wBwd[gIdx(e + 1, b + 1)] * _wW0[e]! * blockW;
      }
      _wBwd[gIdx(i, b)] = v;
    }
  }
  for (let i = 0; i <= n; i++) _wDiff[i] = 0;
  for (let b = 0; b < k; b++) {
    const len = clues[b]!;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      const blockW = _wP1[e]! / _wP1[s]!;
      let pre = 0;
      if (s === 0) pre = _wFwd[fIdx(0, b)];
      else pre = _wFwd[fIdx(s - 1, b)] * _wW0[s - 1]!;
      if (pre === 0) continue;
      let suf = 0;
      if (e === n) suf = _wBwd[gIdx(n, b + 1)];
      else suf = _wBwd[gIdx(e + 1, b + 1)] * _wW0[e]!;
      if (suf === 0) continue;
      const wgt = pre * blockW * suf;
      _wDiff[s] = _wDiff[s]! + wgt;
      _wDiff[e] = _wDiff[e]! - wgt;
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += _wDiff[i]!;
    _wOut[i] = run / total;
  }
  return _wOut;
}

// ---- minFlips (module scratch)
// Minimum cell flips for a line (states 0/1) to satisfy its clues.
// Integer DP with prefix sums; validated against brute force.
const _mfPref = new Int32Array(SCRATCH_N + 1);
const _mfDp = new Int32Array((SCRATCH_N + 1) * SCRATCH_K);

function minFlipsLine(st: Int8Array, n: number, clues: number[]): number {
  const k = clues.length;
  const stride = k + 1;
  _mfPref[0] = 0;
  for (let i = 0; i < n; i++) _mfPref[i + 1] = _mfPref[i]! + (st[i] === 0 ? 1 : 0);
  const INF = 1e9;
  _mfDp[0] = 0;
  for (let b = 1; b <= k; b++) _mfDp[b] = INF;
  for (let i = 1; i <= n; i++) {
    const base = i * stride;
    const prevBase = (i - 1) * stride;
    const emptyCost = st[i - 1] === 1 ? 1 : 0;
    _mfDp[base] = _mfDp[prevBase]! + emptyCost;
    for (let b = 1; b <= k; b++) {
      let v = _mfDp[prevBase + b]! + emptyCost;
      const len = clues[b - 1]!;
      if (i >= len) {
        const s = i - len;
        const fillCost = _mfPref[i]! - _mfPref[s]!;
        let prev: number;
        if (s === 0) prev = _mfDp[b - 1]!;
        else prev = _mfDp[(s - 1) * stride + (b - 1)]! + (st[s - 1] === 1 ? 1 : 0);
        const cand = prev + fillCost;
        if (cand < v) v = cand;
      }
      _mfDp[base + b] = v;
    }
  }
  return _mfDp[n * stride + k]!;
}

// Fixed-seed deterministic PRNG (LCG) for the repair search. Same
// seed every run, so two runs are byte-identical.
let _lcgState = 0x12345678;
function lcgReset(): void {
  _lcgState = 0x12345678;
}
function lcgNext(): number {
  _lcgState = (Math.imul(_lcgState, 1103515245) + 12345) >>> 0;
  return _lcgState / 4294967296;
}
function lcgInt(n: number): number {
  return Math.floor(lcgNext() * n);
}

// All placements as arrays of block start positions, in deterministic
// order (earliest starts first). Returns null when there are more than
// cap placements.
function enumPlacements(states: Int8Array, n: number, clues: number[], cap: number): number[][] | null {
  const k = clues.length;
  const out: number[][] = [];
  const starts: number[] = [];
  const rec = (b: number, minStart: number): void => {
    if (out.length > cap) return;
    // Separator cell after the previous block (minStart-1) must be
    // empty; this also guards the tail after the last block.
    if (b > 0 && states[minStart - 1] === 1) return;
    if (b === k) {
      for (let j = minStart; j < n; j++) if (states[j] === 1) return;
      out.push(starts.slice());
      return;
    }
    const len = clues[b]!;
    let tail = 0;
    for (let j = b + 1; j < k; j++) tail += clues[j]! + 1;
    const maxS = n - len - tail;
    for (let s = minStart; s <= maxS; s++) {
      let ok = true;
      for (let j = minStart; j < s; j++) {
        if (states[j] === 1) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      let fillOk = true;
      for (let j = s; j < s + len; j++) {
        if (states[j] === 0) {
          fillOk = false;
          break;
        }
      }
      if (!fillOk) continue;
      starts.push(s);
      rec(b + 1, s + len + 1, starts);
      starts.pop();
      if (out.length > cap) return;
    }
  };
  rec(0, 0);
  return out.length > cap ? null : out;
}

// ---------------------------------------------------------------- solver
interface Line {
  cells: Int32Array;
  clues: number[];
  isRow: boolean;
}

class Puzzle {
  w: number;
  h: number;
  grid: Int8Array;
  lines: Line[] = [];
  rowOf: Int32Array;
  colOf: Int32Array;
  // Undo trail: cells set since the last mark (each goes -1 -> 0/1).
  trail: number[] = [];
  // Line that last made propagate() fail (for ruin expansion).
  lastBadLine = -1;
  // Queue-generation marker so a line is enqueued at most once per
  // propagate() call without clearing flags.
  qgen: Int32Array;
  gen = 0;
  nodes = 0;
  nodeCap: number;
  exhausted = false;
  // Belief-propagation messages (persist across decimation rounds):
  // row-factor -> cell and column-factor -> cell, P(filled).
  mRow: Float64Array;
  mCol: Float64Array;
  mRowN: Float64Array;
  mColN: Float64Array;
  // Beliefs from the root BP run, used to order DFS branches. A wrong
  // "confident" belief is only a branch choice here, never a baked-in
  // fix, so the DFS backtracks over it naturally.
  bpBeliefs: Float64Array | null = null;
  // Best grid the repair ever reached (and its cost), even on failure.
  repairBest: Int8Array | null = null;
  repairBestCost = 0;

  constructor(w: number, h: number, rows: number[][], cols: number[][]) {
    this.w = w;
    this.h = h;
    this.grid = new Int8Array(w * h).fill(-1);
    for (let r = 0; r < h; r++) {
      const cells = new Int32Array(w);
      for (let c = 0; c < w; c++) cells[c] = r * w + c;
      this.lines.push({ cells, clues: rows[r]!, isRow: true });
    }
    for (let c = 0; c < w; c++) {
      const cells = new Int32Array(h);
      for (let r = 0; r < h; r++) cells[r] = r * w + c;
      this.lines.push({ cells, clues: cols[c]!, isRow: false });
    }
    this.rowOf = new Int32Array(w * h);
    this.colOf = new Int32Array(w * h);
    for (let r = 0; r < h; r++)
      for (let c = 0; c < w; c++) {
        this.rowOf[r * w + c] = r;
        this.colOf[r * w + c] = h + c;
      }
    this.qgen = new Int32Array(this.lines.length);
    this.mRow = new Float64Array(w * h).fill(0.5);
    this.mCol = new Float64Array(w * h).fill(0.5);
    this.mRowN = new Float64Array(w * h);
    this.mColN = new Float64Array(w * h);
    // Work budget by size: a hard bound so a pathological instance can
    // never eat the whole 60 s wall. The DFS is only a fallback behind
    // BP+repair, so its cap is small.
    const cells = w * h;
    this.nodeCap = 2000 + 2 * cells;
  }

  private setCell(cell: number, v: number, queue: number[], skipLine: number): void {
    this.grid[cell] = v;
    this.trail.push(cell);
    const r = this.rowOf[cell]!;
    const c = this.colOf[cell]!;
    // The line that just set this cell needs no re-solving: setting a
    // forced cell eliminates no placement of that line.
    if (r !== skipLine) this.enqueue(r, queue);
    if (c !== skipLine) this.enqueue(c, queue);
  }

  // Set a cell as part of applying a branch decision (outside a
  // propagate call): record it on the trail and collect its two lines
  // into `seed` (deduped by scan; seeds are small).
  private setBranchCell(cell: number, v: number, seed: number[]): void {
    this.grid[cell] = v;
    this.trail.push(cell);
    const r = this.rowOf[cell]!;
    const c = this.colOf[cell]!;
    if (!seed.includes(r)) seed.push(r);
    if (!seed.includes(c)) seed.push(c);
  }

  private enqueue(li: number, queue: number[]): void {
    if (this.qgen[li] !== this.gen) {
      this.qgen[li] = this.gen;
      queue.push(li);
    }
  }

  private undo(mark: number): void {
    for (let i = this.trail.length - 1; i >= mark; i--) {
      this.grid[this.trail[i]!] = -1;
    }
    this.trail.length = mark;
  }

  // Propagate the lines in `seed` (plus anything they force) to a
  // fixpoint. False on contradiction. Cells set are recorded on the
  // trail; the caller undoes to its mark on failure.
  private propagate(seed: number[]): boolean {
    this.gen++;
    const queue = seed.slice();
    for (const li of queue) this.qgen[li] = this.gen;
    let head = 0;
    while (head < queue.length) {
      const li = queue[head++]!;
      this.qgen[li] = 0; // allow re-queueing later in this call
      const line = this.lines[li]!;
      const n = line.cells.length;
      for (let i = 0; i < n; i++) _states[i] = this.grid[line.cells[i]!]!;
      if (!lineForced(_states, n, line.clues)) {
        this.lastBadLine = li;
        return false;
      }
      for (let i = 0; i < n; i++) {
        const v = _forced[i]!;
        if (v === -1) continue;
        const cell = line.cells[i]!;
        if (this.grid[cell] === -1) this.setCell(cell, v, queue, li);
      }
    }
    return true;
  }

  solve(): boolean {
    this.nodes = 0;
    this.exhausted = false;
    this.mRow.fill(0.5);
    this.mCol.fill(0.5);
    const seed: number[] = [];
    for (let i = 0; i < this.lines.length; i++) seed.push(i);
    const mark = this.trail.length;
    if (!this.propagate(seed)) {
      this.undo(mark);
      return false;
    }
    // The propagated partial grid, saved: later stages overwrite
    // this.grid (ruin) and the fallback restores it.
    const savedGrid = Int8Array.from(this.grid);
    // Stage 1: belief propagation -> argmax grid -> local repair.
    this.bpBeliefs = this.runBP(50);
    const argmax = new Int8Array(this.w * this.h);
    for (let i = 0; i < argmax.length; i++) {
      argmax[i] = this.grid[i] !== -1 ? this.grid[i]! : this.bpBeliefs[i]! >= 0.5 ? 1 : 0;
    }
    const cells = this.w * this.h;
    const maxSteps = Math.min(5000, 1500 + 1 * cells);
    if (this.repair(argmax, maxSteps, 6)) return true;
    // Stage 2: ruin & recreate — free the violated lines (and the
    // low-confidence cells) of the repair's best grid and let the
    // exact solver re-solve just that region, where propagation is
    // strong because the rest of the grid stays fixed.
    if (this.ruinAndSolve()) return true;
    // Stage 3: exact DFS (BP-guided) on the propagated grid, small
    // puzzles only — on big puzzles it cannot help and would burn
    // the wall.
    if (cells <= 2500) {
      this.grid.set(savedGrid);
      this.trail.length = 0;
      return this.dfs([], -1);
    }
    return false;
  }

  // Ruin the repair's best grid (free violated lines + uncertain
  // cells) and exact-solve the freed region. True when solved.
  private ruinAndSolve(): boolean {
    const best = this.repairBest;
    if (best === null || this.repairBestCost > 16) return false;
    const { w, h } = this;
    // Violated lines of the best grid.
    const badRow = new Uint8Array(h);
    const badCol = new Uint8Array(w);
    for (let r = 0; r < h; r++) {
      const st = new Int8Array(w);
      for (let c = 0; c < w; c++) st[c] = best[r * w + c]!;
      if (minFlipsLine(st, w, this.lines[r]!.clues) > 0) badRow[r] = 1;
    }
    for (let c = 0; c < w; c++) {
      const st = new Int8Array(h);
      for (let r = 0; r < h; r++) st[r] = best[r * w + c]!;
      if (minFlipsLine(st, h, this.lines[h + c]!.clues) > 0) badCol[c] = 1;
    }
    const bp = this.bpBeliefs;
    const partial = Int8Array.from(best);
    let freed = 0;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const i = r * w + c;
        const uncertain = bp !== null && Math.abs(bp[i]! - 0.5) < 0.3;
        if (badRow[r]! === 1 || badCol[c]! === 1 || uncertain) {
          partial[i] = -1;
          freed++;
        }
      }
    }
    if (freed === 0) return false;
    // Conflict-driven expansion: propagate the partial grid; if a
    // line contradicts, its fixed cells are wrong, so free that whole
    // line too and retry (up to 12 expansions).
    for (let expansion = 0; expansion < 12; expansion++) {
      this.nodes = 0;
      this.exhausted = false;
      this.grid.set(partial);
      this.trail.length = 0;
      const seed: number[] = [];
      for (let i = 0; i < this.lines.length; i++) seed.push(i);
      const mark = this.trail.length;
      if (this.propagate(seed)) break;
      this.undo(mark);
      const bad = this.lastBadLine;
      if (bad === -1) return false;
      for (const cell of this.lines[bad]!.cells) partial[cell] = -1;
      if (expansion === 11) return false;
    }
    let done = true;
    let unk = 0;
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === -1) {
        done = false;
        unk++;
      }
    }
    if (done) return true;
    return this.dfs([], -1);
  }

  private beliefs(): Float64Array {
    const b = new Float64Array(this.w * this.h);
    for (let i = 0; i < b.length; i++) {
      const a = this.mRow[i]!;
      const c = this.mCol[i]!;
      const num = a * c;
      const den = num + (1 - a) * (1 - c);
      b[i] = den > 0 ? num / den : 0.5;
    }
    return b;
  }

  private static clampMsg(v: number): number {
    return Math.min(1 - 1e-3, Math.max(1e-3, v));
  }

  // Factor -> cell message from a line posterior: posterior divided by
  // the incoming weight (so the cell's own message is not double
  // counted), normalized to a probability.
  private static deriveMsg(post: number, wIn: number): number {
    const a = post / Math.max(1e-9, wIn);
    const b = (1 - post) / Math.max(1e-9, 1 - wIn);
    const s = a + b;
    return s > 0 ? a / s : 0.5;
  }

  // Loopy belief propagation over the row/column factors, fixed number
  // of iterations (deterministic). Fixed cells keep certain messages.
  // Returns the per-cell beliefs.
  private runBP(iterations: number): Float64Array {
    const { w, h } = this;
    for (let i = 0; i < w * h; i++) {
      if (this.grid[i] !== -1) {
        const v = this.grid[i] === 1 ? 1 - 1e-3 : 1e-3;
        this.mRow[i] = v;
        this.mCol[i] = v;
      }
    }
    for (let it = 0; it < iterations; it++) {
      // Rows: weights are the column messages.
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) _w1[c] = this.mCol[r * w + c]!;
        const p = weightedMarginals(_w1, w, this.lines[r]!.clues);
        if (p === null) return this.beliefs();
        for (let c = 0; c < w; c++) {
          this.mRowN[r * w + c] = Puzzle.deriveMsg(p[c]!, _w1[c]!);
        }
      }
      // Columns: weights are the (new) row messages.
      for (let c = 0; c < w; c++) {
        for (let r = 0; r < h; r++) _w1[r] = this.mRowN[r * w + c]!;
        const p = weightedMarginals(_w1, h, this.lines[h + c]!.clues);
        if (p === null) return this.beliefs();
        for (let r = 0; r < h; r++) {
          this.mColN[r * w + c] = Puzzle.deriveMsg(p[r]!, _w1[r]!);
        }
      }
      for (let i = 0; i < w * h; i++) {
        if (this.grid[i] !== -1) continue;
        this.mRow[i] = 0.5 * this.mRow[i]! + 0.5 * Puzzle.clampMsg(this.mRowN[i]!);
        this.mCol[i] = 0.5 * this.mCol[i]! + 0.5 * Puzzle.clampMsg(this.mColN[i]!);
      }
    }
    return this.beliefs();
  }

  // Local repair of a fully assigned grid: focused min-conflicts on
  // the minFlips cost, with pair-flip escapes and kicks. Deterministic
  // (fixed-seed LCG, fixed budgets). On success writes the repaired
  // grid into this.grid and returns true; on failure this.grid is
  // untouched.
  private repair(argmax: Int8Array, maxSteps: number, maxKicks: number): boolean {
    const { w, h } = this;
    const repRows: Int8Array[] = [];
    for (let r = 0; r < h; r++) {
      const a = new Int8Array(w);
      for (let c = 0; c < w; c++) a[c] = argmax[r * w + c]!;
      repRows.push(a);
    }
    const repCols: Int8Array[] = [];
    for (let c = 0; c < w; c++) {
      const a = new Int8Array(h);
      for (let r = 0; r < h; r++) a[r] = argmax[r * w + c]!;
      repCols.push(a);
    }
    const rowCost = new Int32Array(h);
    const colCost = new Int32Array(w);
    let total = 0;
    const recomputeAll = (): void => {
      total = 0;
      for (let r = 0; r < h; r++) {
        rowCost[r] = minFlipsLine(repRows[r]!, w, this.lines[r]!.clues);
        total += rowCost[r]!;
      }
      for (let c = 0; c < w; c++) {
        colCost[c] = minFlipsLine(repCols[c]!, h, this.lines[h + c]!.clues);
        total += colCost[c]!;
      }
    };
    recomputeAll();
    if (total === 0) {
      this.grid.set(argmax);
      return true;
    }
    const flipCell = (r: number, c: number): void => {
      repRows[r]![c] = 1 - repRows[r]![c]!;
      repCols[c]![r] = 1 - repCols[c]![r]!;
    };
    const applyFlip = (r: number, c: number): void => {
      flipCell(r, c);
      const nrc = minFlipsLine(repRows[r]!, w, this.lines[r]!.clues);
      const ncc = minFlipsLine(repCols[c]!, h, this.lines[h + c]!.clues);
      total += (nrc - rowCost[r]!) + (ncc - colCost[c]!);
      rowCost[r] = nrc;
      colCost[c] = ncc;
    };
    // Try every pair of flips among cells of violated lines; apply the
    // best pair when it strictly reduces the cost. (Escapes minima
    // that no single flip can leave, e.g. cost 2.)
    const tryPairFlips = (): boolean => {
      const markCells = new Uint8Array(w * h);
      const cand: { r: number; c: number }[] = [];
      for (let r = 0; r < h; r++) {
        if (rowCost[r] === 0) continue;
        for (let c = 0; c < w; c++) {
          if (!markCells[r * w + c]) {
            markCells[r * w + c] = 1;
            cand.push({ r, c });
          }
        }
      }
      for (let c = 0; c < w; c++) {
        if (colCost[c] === 0) continue;
        for (let r = 0; r < h; r++) {
          if (!markCells[r * w + c]) {
            markCells[r * w + c] = 1;
            cand.push({ r, c });
          }
        }
      }
      if (cand.length > 120) cand.length = 120;
      let bestDelta = 0;
      let bestA = -1;
      let bestB = -1;
      for (let a = 0; a < cand.length; a++) {
        for (let b = a + 1; b < cand.length; b++) {
          const ca = cand[a]!;
          const cb = cand[b]!;
          flipCell(ca.r, ca.c);
          flipCell(cb.r, cb.c);
          let d = 0;
          const rowsSeen = ca.r === cb.r ? [ca.r] : [ca.r, cb.r];
          const colsSeen = ca.c === cb.c ? [ca.c] : [ca.c, cb.c];
          for (const rr of rowsSeen) d += minFlipsLine(repRows[rr]!, w, this.lines[rr]!.clues) - rowCost[rr]!;
          for (const cc of colsSeen) d += minFlipsLine(repCols[cc]!, h, this.lines[h + cc]!.clues) - colCost[cc]!;
          flipCell(ca.r, ca.c);
          flipCell(cb.r, cb.c);
          if (d < bestDelta) {
            bestDelta = d;
            bestA = a;
            bestB = b;
          }
        }
      }
      if (bestA < 0) return false;
      applyFlip(cand[bestA]!.r, cand[bestA]!.c);
      applyFlip(cand[bestB]!.r, cand[bestB]!.c);
      return true;
    };
    lcgReset();
    const bestGrid = Int8Array.from(argmax);
    this.repairBest = bestGrid;
    this.repairBestCost = total;
    let best = total;
    let sinceBest = 0;
    let kicks = 0;
    for (let step = 0; step < maxSteps; step++) {
      if (total === 0) {
        for (let r = 0; r < h; r++)
          for (let c = 0; c < w; c++) this.grid[r * w + c] = repRows[r]![c]!;
        return true;
      }
      const violR: number[] = [];
      const violC: number[] = [];
      for (let r = 0; r < h; r++) if (rowCost[r]! > 0) violR.push(r);
      for (let c = 0; c < w; c++) if (colCost[c]! > 0) violC.push(c);
      const useRow = violR.length > 0 && (violC.length === 0 || lcgNext() < 0.5);
      let isRow = true;
      let idx = 0;
      let n = w;
      if (useRow) {
        idx = violR[lcgInt(violR.length)]!;
      } else {
        isRow = false;
        idx = violC[lcgInt(violC.length)]!;
        n = h;
      }
      let bestDelta = Infinity;
      let bestJ = -1;
      for (let j = 0; j < n; j++) {
        const r = isRow ? idx : j;
        const c = isRow ? j : idx;
        flipCell(r, c);
        const d =
          minFlipsLine(repRows[r]!, w, this.lines[r]!.clues) -
          rowCost[r]! +
          (minFlipsLine(repCols[c]!, h, this.lines[h + c]!.clues) - colCost[c]!);
        flipCell(r, c);
        if (d < bestDelta) {
          bestDelta = d;
          bestJ = j;
        }
      }
      let j: number;
      if (bestDelta < 0) j = bestJ;
      else if (lcgNext() < 0.3) j = lcgInt(n);
      else j = bestJ;
      const r = isRow ? idx : j;
      const c = isRow ? j : idx;
      applyFlip(r, c);
      if (total < best) {
        best = total;
        sinceBest = 0;
        this.repairBestCost = best;
        for (let i = 0; i < w * h; i++) bestGrid[i] = repRows[Math.floor(i / w)]![i % w]!;
      } else {
        sinceBest++;
      }
      if (sinceBest > 500) {
        if (tryPairFlips()) {
          sinceBest = 0;
          continue;
        }
        if (kicks >= maxKicks) return false;
        kicks++;
        for (let rr = 0; rr < h; rr++)
          for (let cc = 0; cc < w; cc++) {
            repRows[rr]![cc] = bestGrid[rr * w + cc]!;
            repCols[cc]![rr] = bestGrid[rr * w + cc]!;
          }
        recomputeAll();
        const K = Math.max(2, Math.min(8, best));
        for (let t = 0; t < K; t++) {
          const vR: number[] = [];
          const vC: number[] = [];
          for (let rr = 0; rr < h; rr++) if (rowCost[rr]! > 0) vR.push(rr);
          for (let cc = 0; cc < w; cc++) if (colCost[cc]! > 0) vC.push(cc);
          if (vR.length === 0 && vC.length === 0) break;
          const pickRow = vR.length > 0 && (vC.length === 0 || lcgNext() < 0.5);
          if (pickRow) {
            const rr = vR[lcgInt(vR.length)]!;
            flipCell(rr, lcgInt(w));
          } else {
            const cc = vC[lcgInt(vC.length)]!;
            flipCell(lcgInt(h), cc);
          }
        }
        recomputeAll();
        sinceBest = 0;
      }
    }
    return false;
  }

  // Single-cell probing to a fixpoint. False on contradiction.
  private probe(): boolean {
    let changed = true;
    while (changed) {
      changed = false;
      for (let c = 0; c < this.grid.length; c++) {
        if (this.grid[c] !== -1) continue;
        for (const v of [1, 0]) {
          const mark = this.trail.length;
          const seed: number[] = [];
          this.setBranchCell(c, v, seed);
          const ok = this.propagate(seed);
          this.undo(mark);
          if (!ok) {
            // v is impossible: force the opposite value.
            const m2 = this.trail.length;
            const seed2: number[] = [];
            this.setBranchCell(c, 1 - v, seed2);
            if (!this.propagate(seed2)) return false;
            changed = true;
            break;
          }
        }
      }
    }
    return true;
  }

  // Probe every unknown cell of one line (a few rounds): try both
  // values with propagation; a contradiction forces the other value.
  // False on contradiction (the current node is unsatisfiable).
  private probeLine(li: number): boolean {
    const line = this.lines[li]!;
    for (let round = 0; round < 3; round++) {
      let changed = false;
      for (let i = 0; i < line.cells.length; i++) {
        const c = line.cells[i]!;
        if (this.grid[c] !== -1) continue;
        for (const v of [1, 0]) {
          const mark = this.trail.length;
          const seed: number[] = [];
          this.setBranchCell(c, v, seed);
          const ok = this.propagate(seed);
          this.undo(mark);
          if (!ok) {
            const m2 = this.trail.length;
            const seed2: number[] = [];
            this.setBranchCell(c, 1 - v, seed2);
            if (!this.propagate(seed2)) return false;
            changed = true;
            break;
          }
        }
      }
      if (!changed) break;
    }
    return true;
  }

  // `focus` is the line the search is concentrating on: branching
  // keeps setting cells of the same line until it is decided, so the
  // constraints concentrate and propagation cascades fire. (Branching
  // on a fresh line at every node scatters single cells across the
  // grid and nothing ever propagates.) -1 means "pick a new focus".
  private dfs(seed: number[], focus: number): boolean {
    const mark = this.trail.length;
    if (!this.propagate(seed)) {
      this.undo(mark);
      return false;
    }
    // Solved when no cell is unknown.
    let unknown = -1;
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === -1) {
        unknown = i;
        break;
      }
    }
    if (unknown === -1) return true;
    if (++this.nodes > this.nodeCap) {
      this.exhausted = true;
      this.undo(mark);
      return false;
    }

    // Branch line: keep the focus line while it still has unknown
    // cells; otherwise pick the line with the fewest unknowns.
    let bestLine = focus;
    let bestUnknown = 0;
    if (bestLine >= 0) {
      const line = this.lines[bestLine]!;
      for (let i = 0; i < line.cells.length; i++) {
        if (this.grid[line.cells[i]!] === -1) bestUnknown++;
      }
      if (bestUnknown === 0) bestLine = -1;
    }
    if (bestLine === -1) {
      for (let li = 0; li < this.lines.length; li++) {
        const line = this.lines[li]!;
        let unk = 0;
        for (let i = 0; i < line.cells.length; i++) {
          if (this.grid[line.cells[i]!] === -1) unk++;
        }
        if (unk === 0) continue;
        if (bestLine === -1 || unk < bestUnknown) {
          bestLine = li;
          bestUnknown = unk;
          if (unk === 1) break;
        }
      }
    }
    if (bestLine === -1) {
      this.undo(mark);
      return false;
    }
    const line = this.lines[bestLine]!;
    const n = line.cells.length;
    for (let i = 0; i < n; i++) _states[i] = this.grid[line.cells[i]!]!;

    // Branch on the line's placements when there are few of them.
    const ENUM_CAP = 64;
    const cnt = countPlacements(_states, n, line.clues, ENUM_CAP);
    if (cnt >= 2 && cnt <= ENUM_CAP) {
      const placements = enumPlacements(_states, n, line.clues, ENUM_CAP);
      if (placements !== null) {
        for (const starts of placements) {
          const m2 = this.trail.length;
          const nextSeed: number[] = [];
          for (let i = 0; i < n; i++) {
            const cell = line.cells[i]!;
            if (this.grid[cell] === -1) this.setBranchCell(cell, 0, nextSeed);
          }
          for (let b = 0; b < line.clues.length; b++) {
            const s = starts[b]!;
            const len = line.clues[b]!;
            for (let j = s; j < s + len; j++) {
              const cell = line.cells[j]!;
              // Every cell of the line was trailed once above (as 0);
              // filled ones are corrected to 1 here. Undo resets the
              // trailed cell to -1, so the direct assignment is safe.
              this.grid[cell] = 1;
            }
          }
          if (this.dfs(nextSeed, bestLine)) return true;
          this.undo(m2);
          if (this.exhausted) {
            this.undo(mark);
            return false;
          }
        }
        this.undo(mark);
        return false;
      }
    }
    // Otherwise branch on a single unknown cell of that line: the one
    // BP is most confident about (global marginals, not just this
    // line's), trying its likelier value first. Falls back to the
    // line's own marginals when no BP beliefs exist.
    let cell = -1;
    let cellP = 0.5;
    const bp = this.bpBeliefs;
    if (bp !== null) {
      let bestGap = 2;
      for (let i = 0; i < n; i++) {
        if (this.grid[line.cells[i]!] === -1) {
          const gap = Math.abs(bp[line.cells[i]!]! - 0.5);
          if (gap < bestGap) {
            bestGap = gap;
            cell = line.cells[i]!;
            cellP = bp[line.cells[i]!]!;
          }
        }
      }
    }
    if (cell === -1) {
      const marg = lineMarginals(_states, n, line.clues);
      if (marg !== null) {
        let bestGap = 2;
        for (let i = 0; i < n; i++) {
          if (this.grid[line.cells[i]!] === -1) {
            const gap = Math.abs(marg[i]! - 0.5);
            if (gap < bestGap) {
              bestGap = gap;
              cell = line.cells[i]!;
              cellP = marg[i]!;
            }
          }
        }
      }
    }
    if (cell === -1) {
      for (let i = 0; i < n; i++) {
        if (this.grid[line.cells[i]!] === -1) {
          cell = line.cells[i]!;
          break;
        }
      }
    }
    if (cell === -1) {
      this.undo(mark);
      return false;
    }
    const order = cellP >= 0.5 ? [1, 0] : [0, 1];
    for (const v of order) {
      const m2 = this.trail.length;
      const nextSeed: number[] = [];
      this.setBranchCell(cell, v, nextSeed);
      if (this.dfs(nextSeed, bestLine)) return true;
      this.undo(m2);
      if (this.exhausted) {
        this.undo(mark);
        return false;
      }
    }
    this.undo(mark);
    return false;
  }
}

// Verify a full grid against every clue (cheap final check).
function verifyGrid(w: number, h: number, rows: number[][], cols: number[][], grid: Int8Array): boolean {
  const checkLine = (vals: number[], clues: number[]): boolean => {
    const blocks: number[] = [];
    let run = 0;
    for (const v of vals) {
      if (v === 1) run++;
      else if (run > 0) {
        blocks.push(run);
        run = 0;
      }
    }
    if (run > 0) blocks.push(run);
    if (blocks.length !== clues.length) return false;
    for (let i = 0; i < blocks.length; i++) if (blocks[i] !== clues[i]) return false;
    return true;
  };
  const vals: number[] = [];
  for (let r = 0; r < h; r++) {
    vals.length = 0;
    for (let c = 0; c < w; c++) vals.push(grid[r * w + c]!);
    if (!checkLine(vals, rows[r]!)) return false;
  }
  for (let c = 0; c < w; c++) {
    vals.length = 0;
    for (let r = 0; r < h; r++) vals.push(grid[r * w + c]!);
    if (!checkLine(vals, cols[c]!)) return false;
  }
  return true;
}

// ------------------------------------------------------------------ main
function main(): void {
  const ids = readdirSync(INPUT_DIR)
    .filter((d) => /^i\d{3}$/.test(d))
    .sort();
  for (const id of ids) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const { w, h, rows, cols } = parsePuzzle(text);
    const puzzle = new Puzzle(w, h, rows, cols);
    const solved = puzzle.solve();
    const outDir = join(OUTPUT_DIR, id);
    mkdirSync(outDir, { recursive: true });
    let out: string;
    if (solved && verifyGrid(w, h, rows, cols, puzzle.grid)) {
      const lines: string[] = [];
      for (let r = 0; r < h; r++) {
        let s = '';
        for (let c = 0; c < w; c++) s += puzzle.grid[r * w + c] === 1 ? '#' : '.';
        lines.push(s);
      }
      out = lines.join('\n') + '\n';
    } else {
      // No solution found within the work budget: still answer in
      // the required format (an all-empty grid).
      out = ('.'.repeat(w) + '\n').repeat(h);
    }
    writeFileSync(join(outDir, 'solution.txt'), out, 'utf8');
  }
}

main();
