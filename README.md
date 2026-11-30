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

On the kit's practice set this scores about 715k against the house
baseline's about 565k, in roughly 8 seconds for all ten cubes.
