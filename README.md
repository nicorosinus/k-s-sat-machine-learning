# Machine Learning for finding (new) unsatisfiable instances of `(k, s)`-SAT

A `(k, s)`-SAT formula is a formula where every clause has exactly `k` literals and every literal occurs at most `s` times.

There are values for `s` (dependent only on k, so we write `s(k)`) where every `(k, s)`-SAT formula is satisfiable if `s <= s(k)`, but the formulas get NP-complete as soon as `s > s(k)`.

# Content of this Repository

I implemented a genetic algorithm, a reinforcement learning pipeline and a graph neural network in order to find (new) unsatisfiable instances for the `(k, s)`-SAT problem.

Moreover, I implemented a script that checks formulas for unsatisfiability.

# Results

For `k = 2`, every implementation found unsatisfiable formulas. For `k = 3` only the genetic algorithm found unsatisfiable formulas (see the `unsat_genetic.txt` file in the folder `genetic`).

# Licence

This repository is licenced by the GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007.