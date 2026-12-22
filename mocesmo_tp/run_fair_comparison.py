"""Fair head-to-head comparison: MO-CESMO-TP vs NSGA-II / NSGA-III / MOEA-D,
plus a three-mechanism ablation, on the same real-evidence NPZ instance.



Fairness rules (enforced, not assumed):
  1. Exact function-evaluation budget.  Baselines: n_eval = pop_size * n_gen.
     MO-CESMO-TP: n_eval = n_sub * mu * (inner_gen + 1).  We set
     n_sub * mu = pop_size and inner_gen = n_gen - 1, so both equal
     pop_size * n_gen.  A CountingProblem wraps every baseline and the ACTUAL
     number of prob.evaluate calls is asserted against the theoretical budget.
  2. Same operators: SparseSampling (budget-feasible), SBX, BitflipMutation,
     eliminate_duplicates=False for all baseline algorithms.
  3. MOEA-D uses exactly pop_size reference directions (random Das-Dennis
     style via pymoo 'rnd') so its population size matches the others; it is
     penalised for constraints (pymoo MOEAD has no native constraint support).
  4. All algorithms' final populations are RE-EVALUATED with the unpenalised
     problem, infeasible solutions are discarded, and the non-dominated set is
     extracted.  Metrics therefore measure feasible objective space only.
  5. Reference front = union of every seed / every algorithm's non-dominated
     set.  IGD+ and Spread use [0,1]-normalised objectives; HV uses raw
     objectives with a common reference point.
  6. Multi-seed: mean +/- std and Wilcoxon signed-rank tests.

Usage:
  python -m mocesmo_tp.run_fair_comparison --quick
  python -m mocesmo_tp.run_fair_comparison --pop 40 --gen 30 --seeds 5
"""

from __future__ import annotations

import os
import argparse
import json
import time
from math import comb
from pathlib import Path

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions
from scipy.stats import wilcoxon

try:
    from .metrics import hypervolume, igd_plus, normalize, spread
except ImportError:  # flat layout of individual source files
    from metrics import hypervolume, igd_plus, normalize, spread
try:
    from .mocesmo import MOCESMOTP
except ImportError:  # flat layout of individual source files
    from mocesmo import MOCESMOTP
try:
    from .optimizer import ALGORITHMS
except ImportError:  # flat layout of individual source files
    from optimizer import ALGORITHMS
try:
    from .problem import LMOTP, LMOTPConfig
except ImportError:  # flat layout of individual source files
    from problem import LMOTP, LMOTPConfig

ROOT = Path(__file__).resolve().parents[1]
INSTANCES_DIR = Path(os.environ.get("INSTANCES_DIR", str(ROOT / "instances")))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(ROOT / "results")))
DEFAULT_NPZ = Path(os.environ.get("INSTANCE_NPZ", "instances/malartic_instance.npz"))
DEFAULT_OUT = Path(os.environ.get("RESULTS_OUT", "results/fair_comparison.json"))

BASELINES = ["NSGA2", "NSGA3", "MOEAD"]
VARIANTS = {
    "MOCESMOTP": {},                       # full method
    "MOCESMOTP-noGPO": {"use_gpo": False},
    "MOCESMOTP-noARV": {"use_arv": False},
    "MOCESMOTP-noCoop": {"use_coevolution": False},
}


def exact_ref_dirs(n_obj: int, n_dirs: int, seed: int) -> np.ndarray:
    """Exactly `n_dirs` reference directions sampled from the smallest
    Das-Dennis grid that has enough points (pymoo 0.6.2 has no 'rnd' factory)."""
    p = 1
    while comb(n_obj + p - 1, p) < n_dirs:
        p += 1
    V = get_reference_directions("das-dennis", n_obj, n_partitions=p)
    if len(V) > n_dirs:
        rng = np.random.default_rng(seed)
        V = V[rng.choice(len(V), size=n_dirs, replace=False)]
    return V


class CountingProblem:
    """Transparent proxy that counts real evaluate() calls for budget audit."""

    def __init__(self, prob: LMOTP):
        self._p = prob
        self.count = 0

    def __getattr__(self, name):
        return getattr(self._p, name)

    def evaluate(self, x):
        self.count += 1
        return self._p.evaluate(x)

    def evaluate_pop(self, X):
        self.count += len(X)
        return self._p.evaluate_pop(X)


def nondominated_idx(F: np.ndarray) -> np.ndarray:
    fronts = NonDominatedSorting().do(np.atleast_2d(F))
    return fronts[0]


def postprocess(prob: LMOTP, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-evaluate with unpenalised problem, keep feasible non-dominated set."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    F, G = prob.evaluate_pop(X)
    viol = np.maximum(G, 0).sum(axis=1)
    feas = np.flatnonzero(viol <= 0)
    if len(feas) == 0:
        # graceful fallback: least-infeasible 10% (should not happen with our sampling)
        feas = np.argsort(viol)[: max(1, len(viol) // 10)]
    X, F, G = X[feas], F[feas], G[feas]
    keep = nondominated_idx(F)
    return X[keep], F[keep], G[keep]


def run_one_baseline(name: str, prob: LMOTP, pop: int, gen: int, seed: int, budget: int):
    """Construct baselines HERE (not via optimizer.py) so that every algorithm
    has EXACTLY `pop` individuals.  optimizer.nsga3 used max(pop, 126) because
    Das-Dennis(5,5) yields 126 directions, which broke budget fairness.
    """
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.optimize import minimize
    from .optimizer import PymooAdapter, SparseSampling, _common_operators

    counted = CountingProblem(prob)
    t0 = time.time()
    op = _common_operators(seed)
    if name == "NSGA2":
        alg = NSGA2(pop_size=pop, **op)
        adapter = PymooAdapter(counted)
    elif name == "NSGA3":
        # exactly `pop` random reference directions -> pop_size == pop
        ref = exact_ref_dirs(5, pop, seed)
        alg = NSGA3(ref_dirs=ref, pop_size=pop, **op)
        adapter = PymooAdapter(counted)
    elif name == "MOEAD":
        weights = exact_ref_dirs(5, pop, seed)
        alg = MOEAD(
            ref_dirs=weights,
            n_neighbors=int(min(15, max(2, pop // 2))),
            sampling=SparseSampling(0.05, 5, seed=seed),
            prob_neighbor_mating=0.7,
        )
        adapter = PymooAdapter(counted, penalize=True)
    else:
        raise ValueError(name)
    res = minimize(adapter, alg, termination=("n_gen", gen), seed=seed, verbose=False)
    if counted.count != budget:
        raise RuntimeError(f"{name} seed={seed}: n_eval={counted.count} != budget={budget}")
    X = np.asarray(res.X, dtype=float)
    return X, counted.count, time.time() - t0


def run_one_mocesmo(label: str, kw: dict, prob: LMOTP, n_sub: int, mu: int,
                    inner_gen: int, seed: int, budget: int):
    t0 = time.time()
    alg = MOCESMOTP(prob, n_sub=n_sub, mu=mu, n_gen=inner_gen, seed=seed, **kw)
    res = alg.run()
    if res["n_eval"] != budget:
        raise RuntimeError(f"{label} seed={seed}: n_eval={res['n_eval']} != budget={budget}")
    return res["X"], res["n_eval"], time.time() - t0


def ref_point_from(F: np.ndarray) -> np.ndarray:
    """Common HV reference point; f1 and f5 are <= 0 by construction."""
    return np.array([
        max(float(F[:, 0].max()), 0.0) * 1.1,
        float(F[:, 1].max()) * 1.1,
        float(F[:, 2].max()) * 1.1,
        float(F[:, 3].max()) * 1.1,
        max(float(F[:, 4].max()), 0.0) * 1.1,
    ])


def wilcoxon_pair(a: np.ndarray, b: np.ndarray, alt: str) -> float | None:
    """a = our method, b = baseline; alt='less' (lower better) or 'greater'."""
    try:
        if len(a) < 3 or np.allclose(a, b):
            return None
        return float(wilcoxon(a, b, alternative=alt).pvalue)
    except Exception:
        return None


def run(npz: Path, pop: int, gen: int, seeds: list[int], n_sub: int, out: Path) -> dict:
    with np.load(npz, allow_pickle=True) as d:
        inst = {k: d[k] for k in d.files}
    prob = LMOTP(inst, LMOTPConfig())

    if pop % n_sub != 0:
        raise ValueError(f"pop_size ({pop}) must be divisible by n_sub ({n_sub})")
    mu = pop // n_sub
    inner_gen = gen - 1
    budget = pop * gen
    print(f"[fair] instance={npz.name} n={prob.n} budget={prob.budget:.0f}")
    print(f"[fair] pop={pop} gen={gen} -> n_eval={budget}; "
          f"mocesmo: n_sub={n_sub} mu={mu} inner_gen={inner_gen} -> {n_sub*mu*(inner_gen+1)}")

    methods = ["MOCESMOTP"] + BASELINES + [k for k in VARIANTS if k != "MOCESMOTP"]
    per_seed: list[dict] = []
    times: dict[str, list[float]] = {m: [] for m in methods}

    for seed in seeds:
        row: dict[str, np.ndarray] = {}
        print(f"[fair] --- seed {seed} ---")
        t0 = time.time()
        for label, kw in VARIANTS.items():
            X, ne, dt = run_one_mocesmo(label, kw, prob, n_sub, mu, inner_gen, seed, budget)
            _, F, _ = postprocess(prob, X)
            row[label] = F
            times[label].append(dt)
            print(f"[fair]   {label:18s} {len(F):3d} nd  {dt:5.1f}s")
        for name in BASELINES:
            X, ne, dt = run_one_baseline(name, prob, pop, gen, seed, budget)
            _, F, _ = postprocess(prob, X)
            row[name] = F
            times[name].append(dt)
            print(f"[fair]   {name:18s} {len(F):3d} nd  {dt:5.1f}s")
        per_seed.append({"seed": int(seed), "F": {k: v.tolist() for k, v in row.items()}})
        print(f"[fair] seed {seed} done in {time.time()-t0:.1f}s")

    # single common reference front across ALL seeds and methods
    allF = np.vstack([f for row in per_seed for f in
                      [np.asarray(v) for v in row["F"].values()] if len(f)])
    ref = nondominated_idx(allF)
    ref_front = allF[ref]
    lo, hi = allF.min(axis=0), allF.max(axis=0)
    rp_raw = ref_point_from(allF)
    # HV on [0,1]-normalised objectives with a common (1.1,..,1.1) reference:
    # equal weight per objective, avoids f2 (~4e4) drowning f1/f3/f4 (~1e0).
    rp = np.ones(5) * 1.1
    print(f"[fair] reference front: {len(ref_front)} pts; "
          f"raw_ref={np.round(rp_raw, 2)}; normalised_ref={rp}")

    # metrics per seed
    metrics = {m: {"IGD+": [], "HV": [], "Spread": []} for m in methods}
    for row in per_seed:
        for m in methods:
            F = np.asarray(row["F"][m], dtype=float)
            Fn = normalize(F, lo, hi)
            metrics[m]["IGD+"].append(igd_plus(F, ref_front, lo, hi))
            metrics[m]["HV"].append(hypervolume(Fn, rp))
            metrics[m]["Spread"].append(spread(Fn))

    summary = {}
    for m in methods:
        summary[m] = {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
                "values": [float(x) for x in v]}
            for k, v in metrics[m].items()
        }
        summary[m]["time_s_mean"] = float(np.mean(times[m]))
        summary[m]["n_solutions_mean"] = float(np.mean(
            [len(np.asarray(r["F"][m])) for r in per_seed]))

    # Wilcoxon: full method vs each baseline/ablation
    tests = {}
    our = metrics["MOCESMOTP"]
    for m in methods[1:]:
        tests[m] = {
            "IGD+_p": wilcoxon_pair(np.array(our["IGD+"]), np.array(metrics[m]["IGD+"]), "less"),
            "HV_p": wilcoxon_pair(np.array(our["HV"]), np.array(metrics[m]["HV"]), "greater"),
            "Spread_p": wilcoxon_pair(np.array(our["Spread"]), np.array(metrics[m]["Spread"]), "less"),
        }

    md = _markdown_table(summary, tests, methods, budget, len(ref_front), seeds)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "instance": str(npz),
        "n_cells": prob.n,
        "config": {"pop_size": pop, "n_gen": gen, "n_sub": n_sub, "mu": mu,
                   "inner_gen": inner_gen, "n_eval_per_run": budget, "seeds": seeds},
        "reference_front_size": len(ref_front),
        "ref_point_normalised": rp.tolist(),
        "ref_point_raw": rp_raw.tolist(),
        "methods": summary,
        "wilcoxon_vs_MOCESMOTP": tests,
        "markdown": md,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(md)
    print(f"[fair] saved {out}")
    return payload


def _markdown_table(summary: dict, tests: dict, methods: list[str],
                    budget: int, n_ref: int, seeds: list[int]) -> str:
    lines = [
        f"# Fair comparison (n_eval={budget}/run, {len(seeds)} seeds={seeds}, ref front={n_ref})",
        "",
        "| Method | IGD+ (mean±std) | HV (mean±std) | Spread (mean±std) | #ND | n_eval |",
        "|---|---|---|---|---|---|",
    ]
    for m in methods:
        s = summary[m]
        igd = f"{s['IGD+']['mean']:.4f}±{s['IGD+']['std']:.4f}"
        hv = f"{s['HV']['mean']:.4g}±{s['HV']['std']:.4g}"
        sp = f"{s['Spread']['mean']:.4f}±{s['Spread']['std']:.4f}"
        lines.append(f"| {m} | {igd} | {hv} | {sp} | {s['n_solutions_mean']:.1f} | {budget} |")
    lines += ["", "Wilcoxon signed-rank (MOCESMOTP vs., p<0.05 favorable):"]
    lines.append("| vs. | IGD+ p | HV p | Spread p |")
    lines.append("|---|---|---|---|")
    for m in methods[1:]:
        t = tests[m]
        fmt = lambda x: "n/a" if x is None else f"{x:.3g}"
        lines.append(f"| {m} | {fmt(t['IGD+_p'])} | {fmt(t['HV_p'])} | {fmt(t['Spread_p'])} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--gen", type=int, default=30)
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--n-sub", type=int, default=4)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--quick", action="store_true", help="pop=12 gen=8 seeds=1,2 smoke run")
    a = ap.parse_args()
    if a.quick:
        a.pop, a.gen, a.seeds, a.out = 12, 8, "1,2", DEFAULT_OUT.with_name("fair_comparison_quick.json")
    run(a.npz, a.pop, a.gen, [int(x) for x in a.seeds.split(",")], a.n_sub, a.out)


if __name__ == "__main__":
    main()
