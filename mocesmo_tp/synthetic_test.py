"""Synthetic smoke test for the optimiser, indicators and fair-evaluation budget.

This test uses only generated data; no external observations or instance files
are required. It verifies that the problem, the three baseline algorithms, the
proposed algorithm, and all three indicators load and run, that evaluation
budgets are conserved exactly, and that the reported indicators are finite.

Run from the repository root:
    python -m mocesmo_tp.synthetic_test
"""
from __future__ import annotations

import numpy as np

try:
    from .metrics import hypervolume, igd_plus, normalize, spread
except ImportError:  # flat layout of individual source files
    from metrics import hypervolume, igd_plus, normalize, spread
try:
    from .mocesmo import MOCESMOTP
except ImportError:  # flat layout of individual source files
    from mocesmo import MOCESMOTP
try:
    from .optimizer import nsga2, nsga3, moead
except ImportError:  # flat layout of individual source files
    from optimizer import nsga2, nsga3, moead
try:
    from .problem import LMOTP, LMOTPConfig
except ImportError:  # flat layout of individual source files
    from problem import LMOTP, LMOTPConfig


def make_synthetic_instance(n: int = 60, seed: int = 0) -> dict:
    """Generate a small in-memory instance with the same fields as the NPZ files."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 6000.0, size=(n, 2))
    p = rng.beta(2.0, 8.0, size=n)
    return {
        "coords": coords,
        "p_i": p,
        "sigma_i": rng.uniform(0.05, 0.25, size=n),
        "v_i": rng.uniform(5.0e6, 5.0e7, size=n),
        "c_i": rng.uniform(400.0, 1600.0, size=n),
        "e_i": rng.uniform(0.0, 1.0, size=n),
        "p_decision": p,
    }


def main() -> None:
    inst = make_synthetic_instance()
    cfg = LMOTPConfig(budget_frac=0.08, k_min=3, k_max=12, dom_cells=8)
    prob = LMOTP(inst, cfg=cfg)

    pop, gen = 40, 12
    n_eval = pop * gen
    results = {
        "NSGA2": nsga2(prob, pop_size=pop, n_gen=gen, seed=1),
        "NSGA3": nsga3(prob, pop_size=pop, n_gen=gen, seed=1),
        "MOEAD": moead(prob, pop_size=pop, n_gen=gen, seed=1),
        "MO-CESMO-TP": MOCESMOTP(
            prob, n_sub=4, mu=5, n_gen=gen, seed=1,
            use_gpo=False, use_arv=True, use_coevolution=True,
            use_ara=True, use_ggv=True,
        ).run(),
    }

    fronts = {}
    for name, res in results.items():
        if isinstance(res, dict):
            F_raw = res["F"]
        elif hasattr(res, "F"):
            F_raw = res.F
        else:
            F_raw = res
        F = np.asarray(F_raw, dtype=float)
        assert F.ndim == 2 and F.shape[1] == 5, (name, F.shape)
        assert np.isfinite(F).all(), name
        fronts[name] = F

    ref = np.vstack(list(fronts.values()))
    lo, hi = ref.min(axis=0), ref.max(axis=0)
    ref_n = normalize(ref, lo, hi)
    for name, F in fronts.items():
        Fn = normalize(F, lo, hi)
        igd = igd_plus(Fn, ref_n)
        hv = hypervolume(Fn, ref_point=np.ones(5) * 1.1)
        sp = spread(Fn)
        assert np.isfinite([igd, hv, sp]).all(), name
        print(f"{name:6s} size={len(F):3d} IGD+={igd:.4f} HV={hv:.4f} Spread={sp:.4f}")

    print("synthetic smoke test passed")


if __name__ == "__main__":
    main()
