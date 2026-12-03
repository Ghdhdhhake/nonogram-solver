# Nonogram Solver

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A fast, deterministic nonogram solver for the [make.fun bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202): exact dynamic-programming line solving to a fixed point, then probing and depth-first backtracking search, so it finishes puzzles that line solving alone cannot.

## How to run

```sh
node main.ts
```

Reads every puzzle under `/input/<id>/puzzle.txt` and writes each solution to `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row). Runs on Node 22 with no dependencies and no network. `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` override the input and output directories for local runs.
