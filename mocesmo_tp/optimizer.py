"""Many-objective optimizer for LMOTP.


Baselines (pymoo 0.6.2): NSGA-II, NSGA-III, MOEA/D (+ weighted sum).
All use a custom binary sampling honoring the budget.

NOTE: pymoo's MOEAD does not support constraints, so for MOEAD we wrap the
problem with an explicit penalty on constraint violation (documented in README).
"""

from __future__ import annotations

import numpy as np
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.optimize import minimize

try:
    from .problem import LMOTP
except ImportError:  # flat layout of individual source files
    from problem import LMOTP


class PymooAdapter(Problem):
    def __init__(self, prob: LMOTP, penalize: bool = False):
        super().__init__(n_var=prob.n, n_obj=5, n_ieq_constr=0 if penalize else 2, xl=0, xu=1, type=np.bool_)
        self.prob = prob
        self.penalize = penalize

    def _evaluate(self, x, out, *args, **kwargs):
        Xf = x.astype(float)
        F = np.zeros((len(x), 5))
        G = np.zeros((len(x), 2))
        for i in range(len(x)):
            F[i], G[i] = self.prob.evaluate(Xf[i])
        if self.penalize:
            viol = np.maximum(G, 0).sum(axis=1)
            F = F + (viol[:, None] * (1e2 + np.abs(F).mean(axis=1, keepdims=True)))
        out["F"] = F
        if not self.penalize:
            out["G"] = G


class SparseSampling(Sampling):
    """Budget-feasible sparse sampling: greedily add cells within budget.

    A dedicated, seeded RNG is used for the random permutation so that the
    initial population is reproducible for a given seed.  pymoo's
    ``minimize(seed=...)`` seeds its own RNG but does not reseed NumPy's
    global stream; relying on ``np.random.permutation`` here made baselines
    irreproducible even when a seed was supplied.
    """

    def __init__(self, frac: float = 0.0015, k_min: int = 5, seed: int | None = None):
        super().__init__()
        self.frac = frac
        self.k_min = k_min
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def _do(self, problem, n_samples, **kwargs):
        prob = problem.prob if hasattr(problem, "prob") else None
        n = problem.n_var
        X = np.zeros((n_samples, n), dtype=bool)
        budget = prob.budget if prob is not None else np.inf
        costs = prob.c if prob is not None else np.ones(n)
        for i in range(n_samples):
            # seeded permutation, add until budget/k_max exhausted
            order = self._rng.permutation(n)
            spent = 0.0
            cnt = 0
            for j in order:
                if spent + costs[j] > budget or cnt >= (prob.cfg.k_max if prob else 60):
                    continue
                X[i, j] = True
                spent += costs[j]
                cnt += 1
        return X


def _common_operators(seed: int | None = None):
    # eliminate_duplicates=True is catastrophic for 28k-dim binary vectors:
    # pymoo hashes full arrays and compares O(N^2) -> 190s+ per short run.
    # Set False; sparsity + bitflip makes exact duplicates very unlikely.
    return dict(
        sampling=SparseSampling(0.0015, 5, seed=seed),
        crossover=SBX(prob=0.9, eta=15),
        mutation=BitflipMutation(prob=1.0 / 2000),
        eliminate_duplicates=False,
    )


def nsga2(prob: LMOTP, pop_size: int = 60, n_gen: int = 100, seed: int = 42):
    alg = NSGA2(pop_size=pop_size, **_common_operators(seed))
    return minimize(PymooAdapter(prob), alg, termination=("n_gen", n_gen), seed=seed, verbose=False)


def nsga3(prob: LMOTP, pop_size: int = 60, n_gen: int = 100, seed: int = 42):
    ref = get_reference_directions("das-dennis", 5, n_partitions=5)
    alg = NSGA3(ref_dirs=ref, pop_size=max(pop_size, len(ref)), **_common_operators(seed))
    return minimize(PymooAdapter(prob), alg, termination=("n_gen", n_gen), seed=seed, verbose=False)


def moead(prob: LMOTP, pop_size: int = 60, n_gen: int = 100, seed: int = 42):
    weights = get_reference_directions("uniform", 5, n_partitions=4)
    alg = MOEAD(
        ref_dirs=weights,
        n_neighbors=int(min(15, max(2, len(weights) / 2))),
        sampling=SparseSampling(0.05, 5, seed=seed),
        prob_neighbor_mating=0.7,
    )
    return minimize(PymooAdapter(prob, penalize=True), alg, termination=("n_gen", n_gen), seed=seed, verbose=False)


def weighted_sum(prob: LMOTP, weights: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    best_x, best_f = None, np.inf
    for _ in range(5):
        k = prob.cfg.k_min
        x = np.zeros(prob.n, dtype=bool)
        x[rng.choice(prob.n, k, replace=False)] = True
        cur, _ = prob.evaluate(x.astype(float))
        cur_s = float(np.dot(weights, (cur - cur.min()) / (np.ptp(cur) + 1e-9)))
        for _ in range(3000):
            i_out = rng.choice(np.flatnonzero(x))
            i_in = rng.integers(prob.n)
            if x[i_in]:
                continue
            x2 = x.copy(); x2[i_out] = False; x2[i_in] = True
            f2, g = prob.evaluate(x2.astype(float))
            s2 = float(np.dot(weights, (f2 - f2.min()) / (np.ptp(f2) + 1e-9)))
            if g.max() <= 0 and s2 < cur_s:
                x, cur, cur_s = x2, f2, s2
        if cur_s < best_f:
            best_f, best_x = cur_s, x.copy()
    return best_x


ALGORITHMS = {"NSGA2": nsga2, "NSGA3": nsga3, "MOEAD": moead}
