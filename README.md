# Nonogram Solver — make.fun bounty entry

Fast, deterministic nonogram (paint-by-numbers) solver in plain JavaScript,
written for make.fun's **"Build the best nonogram solver, 2 December 2026"**
bounty: https://make.fun/bounty/nonogram-solver-01-run-20261202

## How it works

- **Exact line solving** by forward/backward dynamic programming: every
  cell forced by a row's or column's clue is settled, to a fixed point.
- **Depth-first search** over the most constrained line: placement
  branching when a line has few consistent placements, otherwise branching
  on its first unknown cell (filled first).
- **Incremental propagation**: after a branch, only the lines that can have
  new deductions are re-solved.
- **Deterministic**: fixed iteration order, no randomness, no clock reads;
  work is bounded by deterministic counters, never by wall time, so two
  runs produce byte-identical output.

## Usage

```sh
# Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
node main.ts
```

`puzzle.txt` holds `W H`, then the block lengths of every row, then of every
column (`0` for an empty clue). `solution.txt` holds one line a row of `#`
(filled) and `.` (empty).

## Practice-set score

500,000 / 1,000,000 on the kit's practice set (5 of 10 puzzles solved:
i001, i002, i003, i004, i006), in ~19 s of the 60 s wall budget — above the
house baseline's 200,000.

## License

MIT. Original implementation; no code copied from other entries.
