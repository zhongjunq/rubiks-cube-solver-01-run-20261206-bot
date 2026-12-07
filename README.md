# Rubik's Cube solver — Kociemba two-phase, written from scratch

One program, `main.ts`, answers all 10 instances of a set. It reads
`/input/<id>/cube.txt` (a 54-letter facelet string, Kociemba order) and writes
`/output/<id>/solution.txt` (space-separated moves, half-turn metric). Node 22
runs it with no dependencies and no network.

## Approach

A from-scratch implementation of Herbert Kociemba's two-phase algorithm:

- **Phase 1** searches (iterative deepening, IDA\*) for a sequence that reaches
  the subgroup G1 = ⟨U, D, R2, L2, F2, B2⟩ — all edges and corners oriented and
  the four middle-slice edges back in the middle slice.
- **Phase 2** solves inside G1 with the ten moves U, U2, U′, D, D2, D′, R2, L2,
  F2, B2.
- For every phase-1 solution found, phase 2 is searched (bounded by the current
  best total, so only strictly shorter totals are accepted) and the best total is
  kept. Phase-1 depth grows from its lower bound up to 12 while the node budget
  lasts, so the search returns the best two-phase decomposition it can find.

### Coordinates and tables

All tables are generated at runtime from the cubie model; the repository ships
no lookup data.

- Phase 1: edge orientation (2048), corner orientation (2187), middle-slice
  edge placement (495). The heuristic is the max of three combined pair
  pruning tables — Slice × Flip, Slice × Twist and Flip × Twist — each built by
  breadth-first search over its product space.
- Phase 2: corner permutation (40320), U/D edge permutation (40320), middle edge
  permutation (24). The heuristic is the max of the two combined tables
  CP × MP and EP × MP, also built by breadth-first search.

Two move-order rules keep the search canonical without losing any shortest
solution: never turn the same face twice in a row, and for a pair of opposite
faces only one order is allowed (U/D, R/L, F/B commute). Every candidate
solution is verified by replaying it on the parsed cube before it is accepted.

### Determinism and budget

The search is budgeted purely by node counts — never the wall clock — with a
fixed move order and no randomness, so two runs on the same set write
byte-identical output. The global node budget (100M nodes) is shared fairly
across the 10 cubes; on the practice set the search completes all phase-1
levels in about 9 seconds on this machine, well inside the 60-second wall.

## Practice-set result

| instance | moves | par |
|----------|------:|----:|
| i001 | 20 | 16 |
| i002 | 20 | 14 |
| i003 | 20 | 15 |
| i004 | 21 | 14 |
| i005 | 19 | 16 |
| i006 | 20 | 14 |
| i007 | 21 | 16 |
| i008 | 18 | 15 |
| i009 | 19 | 15 |
| i010 | 20 | 15 |

Average 19.8 moves. `grade-local` score **663,744**, against the house baseline's
**585,405** on the same practice set (a margin of 78,339). Every practice
solution was verified to solve its cube, and two runs produce byte-identical
output (the grader's L1 regrade also reproduced it byte for byte).
