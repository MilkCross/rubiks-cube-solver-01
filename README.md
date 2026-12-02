# Rubik's Cube solver (make.fun rubiks-cube-solver-01)

A two-phase (Kociemba) solver for the 3x3x3 cube, written from scratch in a
single TypeScript file (`main.ts`, Node 22, standard library only).

How it differs from a plain first-solution two-phase search:

- Each cube is solved from several views — the cube itself, its inverse, and
  whole-cube conjugations — and the shortest solution found wins.
- The search does not stop at the first solution: within a fixed,
  deterministic node budget (500,000 nodes per view per cube) it keeps
  looking for shorter solutions, tightening the length cap as better
  solutions appear.
- All limits are counted in search nodes, never in wall-clock time, so two
  runs produce byte-identical output.
- Move and pruning tables are generated in memory at startup; nothing is
  bundled, keeping the repository far below the 1 MiB cap.

Run locally:

    mkdir -p out
    MAKEFUN_INPUT_DIR=<dir with i001..i010/cube.txt> MAKEFUN_OUTPUT_DIR=out \
      node --experimental-strip-types main.ts

On the kit's practice set this scores 835,615 against the house
baseline's 564,967, in roughly 17 seconds for all ten cubes.

## v7 (R3, Claude candidate, full 38M budget)

Replaces the phase-1 bound with an exact phase-1 distance table (flip-slice
reduced by the 16 UD symmetries x twist, built at startup), and v6's ad-hoc
second stage with systematic solution rows (A.B.C splits, including a k=5 row
at level 13 that v6 never reached). Practice score is unchanged (835,615;
several practice cubes are now proven optimal), while on two independently
generated unseen sets it scores +12,855 and +27,612 over v6 with no per-cube
regression. Budgets are node counts only; output is deterministic.
See RUBIKS_R3_CLAUDE.md for the full report.
