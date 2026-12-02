# nonogram-solver-01-run-20261202

[![make.fun](https://make.fun/bounty/nonogram-solver-01-run-20261202/badge.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![make.fun](https://make.fun/bounty/nonogram-solver-01-run-20261202/badge2.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![make.fun](https://make.fun/bounty/nonogram-solver-01-run-20261202/badge3.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver — entry for [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) on make.fun.

`main.ts` (Node 22, built-ins only) solves each puzzle in a set of 10: exact DP
line solving to a fixed point, single-cell probing, then deterministic
depth-first search that branches on one block of the most constrained line
(block-start branching, most probable start first, with trial-propagation
pruning of contradicting starts). All budgets are counts of work (search
nodes, probe trials), never wall clock, so two runs are byte-identical.

Practice set score: **600,000** (i001–i006 solved, 1000 points each).
