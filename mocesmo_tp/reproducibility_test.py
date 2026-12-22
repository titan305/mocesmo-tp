"""Regression test: seeded baselines must be exactly reproducible.

Run from the repository root:
    python -m mocesmo_tp.reproducibility_test

Uses a small generated instance, so it needs no downloaded data.  If a future
edit reintroduces the unseeded global NumPy stream in SparseSampling, this
test fails.
"""
from __future__ import annotations

import numpy as np

try:
    from .optimizer import nsga2, nsga3, moead
except ImportError:  # flat layout of individual source files
    from optimizer import nsga2, nsga3, moead
try:
    from .problem import LMOTP, LMOTPConfig
except ImportError:  # flat layout of individual source files
    from problem import LMOTP, LMOTPConfig


def make_instance(n: int = 80, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    p = rng.beta(2.0, 8.0, size=n)
    return {
        "coords": rng.uniform(0.0, 6000.0, size=(n, 2)),
        "p_i": p,
        "sigma_i": rng.uniform(0.05, 0.25, size=n),
        "v_i": rng.uniform(5.0e6, 5.0e7, size=n),
        "c_i": rng.uniform(400.0, 1600.0, size=n),
        "e_i": rng.uniform(0.0, 1.0, size=n),
        "p_decision": p,
    }


def main() -> None:
    prob = LMOTP(make_instance(), cfg=LMOTPConfig(budget_frac=0.08, k_min=3,
                                                  k_max=12, dom_cells=8))
    for name, fn in (("NSGA-II", nsga2), ("NSGA-III", nsga3), ("MOEA/D", moead)):
        a = np.asarray(fn(prob, pop_size=20, n_gen=8, seed=7).F)
        b = np.asarray(fn(prob, pop_size=20, n_gen=8, seed=7).F)
        assert np.array_equal(a, b), f"{name} is not reproducible for a fixed seed"
        print(f"{name}: identical across two runs with seed=7")
    print("reproducibility test passed")


if __name__ == "__main__":
    main()
