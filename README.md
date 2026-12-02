# nonogram-solver-01-run-20261202-entry

A nonogram solver for the [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty on make.fun.

![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Iruwae/nonogram-solver-01-run-20261202-entry/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Iruwae/nonogram-solver-01-run-20261202-entry/reward.svg)

## How it works

- **Per-line placement DP**: for each row and column, a forward/backward
  dynamic program over the clues computes which cells are forced filled
  or forced empty in every placement consistent with the known cells.
- **Propagation to a fixpoint**: forced cells are applied, the crossing
  lines are re-solved, and this repeats until nothing changes.
- **DFS search**: when propagation stalls, the solver branches on the
  most-constrained line (fewest remaining placements), trying its
  placements in deterministic order; when a line has too many placements
  it branches on a single cell instead.
- **Deterministic by construction**: no clock, no randomness, no
  environment-dependent behaviour — work is budgeted by puzzle size
  (DFS node caps), never by wall-clock time, so two runs are
  byte-identical.

Runs as `node /bot/main.ts` on Node 22, builtins only, no network.
