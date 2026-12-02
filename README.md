# Nonogram Solver — make.fun bounty entry

[![make.fun](https://make.fun/badge.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Bounty: $150](https://img.shields.io/badge/Bounty-%24150-green.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Exact DP line propagation + iterated belief propagation (weighted
arrangement counting) + adaptive probing/decimation DFS. One program answers
a whole set of 10 nonograms in a single deterministic run (no clock reads,
work-budgeted search), each within the 60 s wall for the set.
