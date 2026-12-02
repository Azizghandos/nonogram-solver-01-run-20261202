# Nonogram Solver

A deterministic nonogram (paint-by-numbers) solver written in plain
TypeScript for Node 22. It reads a set of puzzles and writes one solved grid
per puzzle.

## How it works

1. **Exact line solving.** Each row and column is solved exactly with a
   forward/backward dynamic program over the block placements that fit the
   cells already known. Any cell that holds the same value in every
   consistent placement is forced.
2. **Propagation.** Line deductions are applied to a fixed point, with a
   worklist so only rows and columns touched by a new deduction are
   re-solved.
3. **Probing.** When propagation stalls, the solver tries both values of
   every unknown cell: a value that leads to a contradiction on a trial
   copy is ruled out for real, and the other value is fixed. Passes repeat
   until a whole pass forces nothing.
4. **Backtracking search.** If probing stalls too, the solver branches on a
   cell of the most constrained line and searches depth-first, propagating
   and probing at every node.

The search budget is counted in line-solve calls, never in wall-clock time,
and there is no randomness anywhere, so two runs on the same input produce
byte-identical output. If the budget runs out on a puzzle, the best partial
grid found is written out (unknown cells as `.`) so the instance is still
answered in the required format.

## Running it

```sh
node main.ts
```

By default it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt`. The directories can be overridden with the
`MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` environment variables.

A puzzle file holds `<width> <height>`, then one line of block lengths per
row, then one per column (`0` means no blocks). A solution file holds one
line per row of `#` (filled) and `.` (empty).

## Grading locally

With the competition kit unpacked as `kit/`:

```sh
mkdir -p /tmp/nono-out
MAKEFUN_INPUT_DIR=kit/practice/input MAKEFUN_OUTPUT_DIR=/tmp/nono-out node main.ts
MAKEFUN_OUTPUT_DIR=/tmp/nono-out MAKEFUN_REFERENCE_DIR=kit/practice/reference \
  MAKEFUN_SCORES_DIR=/tmp/nono-scores node kit/program/scorer/score.ts
```

## License

MIT — see `LICENSE`.
