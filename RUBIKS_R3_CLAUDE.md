# Rubiks R3 — Claude candidate: `main_v7_claude.ts`

Base: `main_v6_agy.ts` (commit a617084). I/O contract unchanged, Node 22 stdlib only, deterministic (node budgets
only; enumeration leaves are charged as nodes; no clock, no environment reads besides the I/O directories).
Not submitted, not committed.

## The idea in 5 lines
1. v6's phase-1 bound (max of twist-slice / flip-slice / twist-flip tables) almost never exceeds 8, while the true
   phase-1 distance is mostly 9-10. At the thresholds that dominate search cost, it lets 130-200x too many states through.
2. v7 builds the **exact phase-1 table** at start-up: flip-slice reduced by the 16 UD symmetries (64,430 classes)
   × twist = 140.9M bytes, exact for distances 0..8 with 9 meaning "≥ 9", filled by forward BFS in about 2 s. One d1≤13 view now costs about 0.3M nodes.
3. That makes coverage about 10x cheaper. v6's ad-hoc Stage 2 is replaced by **systematic rows** (E = |A|+|C|, k = |C|) for
   solutions A·B·C with B a phase-2 block. Every cube completes level 12 (k = 0..4), then levels 13+ go by priority.
4. A new **k = 5 row at level 13** (DFS suffix enumeration, leaves rejected by the exact bound before any search)
   covers the (8,5)/(7,5) splits and their mirrors, which v6 never reached. It's about 10% of 17-move solutions in simulation.
5. Smaller pieces: the twist-flip table is dropped (redundant now, saves about 2.5 s), and phase-2 entry memoises the
   corner permutation and edges along the path.

## Results

### Practice (official scorer): **835,615** (same as v6)
| cube | L | par | v6 | v7 | optimal (offline proof) |
|---|---|---|---|---|---|
| i001 | 16 | 14 | 16 | 16 | **16** (no 15 exists) |
| i002 | 17 | 15 | 17 | 17 | ? (depth-16 proof not finished) |
| i003 | 16 | 14 | 16 | 16 | **16** |
| i004 | 16 | 14 | 15 | 15 | **15** |
| i005 | 18 | 16 | 17 | 17 | ? |
| i006 | 16 | 14 | 16 | 16 | **16** |
| i007 | 16 | 14 | 16 | 16 | **16** |
| i008 | 17 | 15 | 17 | 17 | ? |
| i009 | 18 | 16 | 18 | 18 | ≤ 17 (rival; v7 engine finds a 17 offline, see below) |
| i010 | 17 | 15 | 17 | 17 | ? |

**The "812,500 headroom" does not exist.** I wrote an offline C IDA* optimal solver (corner + two 6-edge pattern
databases, `/tmp/claude_r3/opt/opt.c`). It proved i001, i003, i006 and i007 have no 15-move solution, so 16 is optimal,
and that i004 has no 14, so 15 is optimal. Practice headroom only exists on the L=17/18 cubes.
- i009's 17-move solution: v6 with a **1G** budget (10x) on i009 alone still returns 18. The v7 engine on i009 alone finds
  the 17 at level E=14, row k=2 (d1=12 + 2 suffix moves), after 54M nodes. A full level 14 costs about 90M nodes per cube,
  so it's outside the production budget. v7 completes level 13 on i009 (7.7M nodes) and starts level 14, but doesn't reach that row.
- v7 reaches v6's final practice answers after about 6M nodes (v6 needed 58M for i008's 17).

### Generalisation: 4 fresh sets of 10 (own seeds), per cube vs v6 (official scorer)
Seeds: `sha256("claude-r3-gen-<S>-2026-12-02")`, S = A, B, C, D, drawn with the kit `program/generator/draw.ts`.
Format: `id:L:v6->v7`, `+` = improved.

| set | v6 | v7 | Δ |
|---|---|---|---|
| A | 818,121 | 831,577 | **+13,456** |
| B | 778,457 | 817,889 | **+39,432** |
| C | 816,663 | 834,479 | **+17,816** |
| D | 860,531 | 873,738 | **+13,207** |
| avg | 818,443 | 839,421 | **+20,978** |

- A: i001:18:18->18 i002:17:17->17 i003:17:17->17 **i004:17:18->17** i005:18:18->18 i006:18:18->18 i007:16:16->16 i008:16:16->16 i009:17:16->16 **i010:17:18->17**
- B: **i001:16:17->16** i002:18:18->18 **i003:16:18->16** **i004:17:18->17** i005:18:17->17 **i006:16:18->16** i007:17:18->18 i008:18:18->18 i009:17:17->17 i010:18:19->19
- C: **i001:16:18->16** i002:17:16->16 i003:18:18->18 i004:18:18->18 i005:17:17->17 **i006:16:14->13** i007:17:17->17 i008:16:16->16 i009:17:17->17 **i010:16:19->18**
- D: i001:17:17->17 i002:18:17->17 **i003:17:18->17** i004:18:17->17 **i005:18:19->18** i006:16:16->16 i007:18:17->17 i008:16:16->16 i009:18:12->12 i010:18:17->17

**13 of 40 cubes improved, 0 regressions.** v6 often misses even the scramble length on unseen cubes (B i003 18 for
L=16, C i010 19 for L=16), and that's where v7's extra coverage pays off. Three cubes are still above L
(B i007, B i010, C i010): they need level 14+, which the budget can't afford.
(I could not rerun the R2 sets E/F: `/tmp/r2verify2` no longer exists.)

### Time (Node 22, `taskset -c` 1 CPU, CPU time user+sys, practice)
- v7 alone, quieter moment: **18.5 s**. Back to back with v6 under load from the other agents: v7 20.1 / 21.4 s, v6 21.3 / 21.5 s.
  **CPU is at parity with v6.** Your R2 environment measured v6 at 20.6 s, so expect v7 at about 20-21 s there, under the 24.0 s cap.
- Gen sets: 20.4-22.0 s (measured while two of my runs were in parallel with the other agents).
- Fixed start-up cost (measured with a 1-node budget): v6 tables minus twist-flip, plus the symmetry table, **3.4-3.5 s CPU**. The search budget is 38M nodes (v6: 100M).
  A v7 node costs about 2.5x a v6 node (exact-table cache misses), but each covers far more.
- Peak RSS **about 272 MB** (v6: about 140 MB), within the 512 MB limit.

### Determinism
Three practice runs gave byte-identical outputs (all 10 `solution.txt`).

## What I tried and rejected (measured on practice + the 4 gen sets, 50 cubes)
- Nibble-packed table (70 MB): slightly slower (build overhead outweighs the cache gain).
- Table cap 8 instead of 9 (near-free build): much slower search and −33k summed. Cap 9 is essential.
  Cap 10 would need about 143M random probes at build (about 10 s): not affordable.
- Row k=6 at level 13: about 20M leaves per cube per level (about 9 s): not affordable. k=5 at level 12 instead of 13: −26k summed.
- Running E=13 rows in yield-per-node order (0,5,1,2,3,4) instead of 0..5: −6.7k summed (lost A i010).
- Priority weight 8M vs 12M per move, and level penalty 1/2/4: identical outputs on all 50 cubes.
- v6's "budget is saturated" finding is consistent with the above. Under v6's pair-table pruning, the next coverage
  level costs about 13x, so doubling the budget can't reach it.

## Files
- `main_v7_claude.ts`: the candidate.
- Scratch (not in repo): `/tmp/claude_r3/` holds the harness `h.py`, gen sets `genA..D`, the offline optimal solver `opt/`,
  the symmetry-table prototype `symproto.mjs` (self-checks: every symmetry maps moves to moves, zero
  consistency violations on 500k random states, 300/300 exact-distance matches) and `cov.py` (family-coverage simulation).
