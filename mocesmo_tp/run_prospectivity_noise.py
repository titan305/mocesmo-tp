"""Sensitivity of the portfolio optimiser to errors in the prospectivity input.


The decision probability p_dec drives both the expected-return objective f1 and
the geology-guided variation (GGV).  This experiment corrupts p_dec with
multiplicative Gaussian noise (10% and 20% relative, clipped to [0,1]) using a
noise stream independent of the algorithm seed, then re-runs the recommended
configuration and the three baselines on 3 seeds per belt.  It answers the
reviewer concern: "if the predictive layer is weak (AUC ~0.5-0.6), is the
downstream multi-objective optimisation merely optimising noise?"

Outputs: outputs/prospectivity_noise.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

try:
    from .metrics import hypervolume, igd_plus, normalize
except ImportError:  # flat layout of individual source files
    from metrics import hypervolume, igd_plus, normalize
try:
    from .problem import LMOTP, LMOTPConfig
except ImportError:  # flat layout of individual source files
    from problem import LMOTP, LMOTPConfig
try:
    from .run_fair_comparison import BASELINES, postprocess, run_one_baseline
except ImportError:  # flat layout of individual source files
    from run_fair_comparison import BASELINES, postprocess, run_one_baseline
try:
    from .run_final_comparison import (ABLATIONS, BUDGET, GEN, INNER_GEN, MU,
                                       N_SUB, OURS, POP, run_one_ours)
except ImportError:  # flat layout of individual source files
    from run_final_comparison import (ABLATIONS, BUDGET, GEN, INNER_GEN, MU,
                                       N_SUB, OURS, POP, run_one_ours)
try:
    from .mocesmo import MOCESMOTP
except ImportError:  # flat layout of individual source files
    from mocesmo import MOCESMOTP

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = {
    "malartic": ROOT / "outputs" / "malartic_instance.npz",
    "rouyn": ROOT / "outputs" / "rouyn_instance.npz",
    "sturgeon": ROOT / "outputs" / "sturgeon_instance.npz",
}
LEVELS = {"clean": 0.0, "noise_10": 0.10, "noise_20": 0.20}
SEEDS = [1, 2, 3]
METHODS = [OURS] + BASELINES
OUT = ROOT / "outputs" / "prospectivity_noise.json"


def perturb(inst: dict, sigma: float, seed: int) -> dict:
    if sigma == 0.0:
        return inst
    out = dict(inst)
    pd = np.asarray(inst["p_decision"], dtype=float)
    rng = np.random.default_rng(10_000 + seed)  # noise stream independent of algo seed
    noisy = np.clip(pd * (1.0 + sigma * rng.standard_normal(pd.shape)), 0.0, 1.0)
    out["p_decision"] = noisy
    return out


def one_run(method: str, prob: LMOTP, seed: int):
    if method == OURS:
        return run_one_ours_with_x(prob, seed)
    X, ne, dt = run_one_baseline(method, prob, POP, GEN, seed, BUDGET)
    _, F, _ = postprocess(prob, X)
    return F, representative(prob, X), dt


def run_one_ours_with_x(prob: LMOTP, seed: int):
    t0 = time.time()
    alg = MOCESMOTP(prob, n_sub=N_SUB, mu=MU, n_gen=INNER_GEN, seed=seed,
                    **ABLATIONS[OURS])
    res = alg.run()
    if res["n_eval"] != BUDGET:
        raise RuntimeError(f"n_eval={res['n_eval']} != {BUDGET}")
    Xf = np.atleast_2d(np.asarray(res["X"], dtype=float))
    Xc, F, _ = postprocess(prob, Xf)
    dt = time.time() - t0
    return F, representative(prob, Xc), dt


def representative(prob: LMOTP, X: np.ndarray) -> np.ndarray:
    """Reproduce the paper's representative portfolio: argmin f1 among feasible."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    F, G = prob.evaluate_pop(X)
    feas = np.flatnonzero(np.maximum(G, 0).sum(axis=1) <= 0)
    if len(feas) == 0:
        feas = np.arange(len(X))
    j = feas[int(np.argmin(F[feas, 0]))]
    return (X[j] > 0.5).astype(int)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / union if union else 1.0


def metrics_for(Fs: dict, seed: int) -> dict:
    from .run_fair_comparison import nondominated_idx
    arrays = {m: np.atleast_2d(np.asarray(Fs[m], dtype=float)) for m in METHODS}
    union = np.vstack([arrays[m] for m in METHODS if len(arrays[m])])
    ref = union[nondominated_idx(union)]
    lo, hi = union.min(axis=0), union.max(axis=0)
    per_method = {}
    for m in METHODS:
        F = arrays[m]
        if not len(F):
            per_method[m] = None
            continue
        Fn = normalize(F, lo, hi)
        per_method[m] = {
            "IGD+": float(igd_plus(F, ref, lo, hi)),
            "HV": float(hypervolume(Fn, np.ones(5) * 1.1)),
        }
    return per_method


def main():
    report = {"levels": LEVELS, "seeds": SEEDS, "noise_model":
              "p_dec' = clip(p_dec * (1 + sigma * N(0,1)), 0, 1); "
              "noise RNG seed = 10000 + algorithm seed (independent stream)",
              "n_eval_per_run": BUDGET, "regions": {}}
    t_all = time.time()
    for region, path in INSTANCES.items():
        with np.load(path, allow_pickle=True) as d:
            base = {k: d[k] for k in d.files}
        prob_clean = LMOTP(base, LMOTPConfig())
        print(f"[noise] === {region} n={prob_clean.n} ===", flush=True)
        reps_clean = {}
        reg = {}
        for lvl, sigma in LEVELS.items():
            rows = []
            for seed in SEEDS:
                inst = perturb(base, sigma, seed)
                prob = LMOTP(inst, LMOTPConfig())
                Fs, xs, times = {}, {}, {}
                for m in METHODS:
                    F, x, dt = one_run(m, prob, seed)
                    Fs[m], xs[m], times[m] = F, x, dt
                    print(f"[noise] {region} {lvl} seed{seed} {m}: "
                          f"IGD+ set size {len(F)}, {dt:.1f}s", flush=True)
                rows.append({"seed": seed, "met": metrics_for(Fs, seed),
                             "rep": {m: xs[m].tolist() for m in METHODS},
                             "sec": times})
            if lvl == "clean":
                for s in SEEDS:
                    reps_clean[s] = np.asarray(rows[SEEDS.index(s)]["rep"][OURS], dtype=int)
            # per-level summary
            vals = {m: {k: np.array([r["met"][m][k] for r in rows])
                        for k in ("IGD+", "HV")} for m in METHODS}
            comp = {}
            for m in BASELINES:
                d_igd = vals[OURS]["IGD+"] - vals[m]["IGD+"]
                d_hv = vals[OURS]["HV"] - vals[m]["HV"]
                try:
                    p_igd = float(wilcoxon(vals[OURS]["IGD+"], vals[m]["IGD+"],
                                           alternative="less").pvalue)
                except Exception:
                    p_igd = 2.0 ** (-len(SEEDS)) if np.all(d_igd < 0) else 1.0
                try:
                    p_hv = float(wilcoxon(vals[OURS]["HV"], vals[m]["HV"],
                                          alternative="greater").pvalue)
                except Exception:
                    p_hv = 2.0 ** (-len(SEEDS)) if np.all(d_hv > 0) else 1.0
                comp[m] = {
                    "ours_better_IGD_count": int((d_igd < 0).sum()),
                    "mean_dIGD": float(d_igd.mean()), "p_IGD": p_igd,
                    "ours_better_HV_count": int((d_hv > 0).sum()),
                    "mean_dHV": float(d_hv.mean()), "p_HV": p_hv,
                }
            jac = []
            for r in rows:
                s = r["seed"]
                a = np.asarray(r["rep"][OURS], dtype=int)
                jac.append(jaccard(a, reps_clean[s]))
            reg[lvl] = {
                "ours": {k: {"mean": float(vals[OURS][k].mean()),
                             "std": float(vals[OURS][k].std())} for k in ("IGD+", "HV")},
                "vs_baselines": comp,
                "portfolio_jaccard_vs_clean": {"values": [float(x) for x in jac],
                                               "mean": float(np.mean(jac))},
                "mean_seconds_per_run": float(np.mean([r["sec"][OURS] for r in rows])),
                "times_by_method": {m: float(np.mean([r["sec"][m] for r in rows]))
                                    for m in METHODS},
            }
        report["regions"][region] = reg
    report["total_seconds"] = float(time.time() - t_all)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[noise] saved {OUT} in {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
