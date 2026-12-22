"""Twelve-seed fair comparison on the three analysis instances.

Nine methods (proposed algorithm, five ablations and three baselines),
seeds 1-12, one pooled reference front per instance, equal budgets.
"""
from __future__ import annotations

import json
import time
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

try:
    from .metrics import hypervolume, igd_plus, normalize, spread
except ImportError:  # flat layout of individual source files
    from metrics import hypervolume, igd_plus, normalize, spread
try:
    from .problem import LMOTP, LMOTPConfig
except ImportError:  # flat layout of individual source files
    from problem import LMOTP, LMOTPConfig
try:
    from .run_fair_comparison import nondominated_idx, postprocess, run_one_baseline
except ImportError:  # flat layout of individual source files
    from run_fair_comparison import nondominated_idx, postprocess, run_one_baseline
try:
    from .run_final_comparison import (ABLATIONS, BASELINES, BUDGET, METHODS,
                                       OURS, POP, GEN, N_SUB, run_one_ours)
except ImportError:  # flat layout of individual source files
    from run_final_comparison import (ABLATIONS, BASELINES, BUDGET, METHODS,
                                       OURS, POP, GEN, N_SUB, run_one_ours)

ROOT = Path(__file__).resolve().parents[1]
INSTANCES_DIR = Path(os.environ.get("INSTANCES_DIR", str(ROOT / "instances")))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(ROOT / "results")))
INSTANCES = {
    "malartic": INSTANCES_DIR / "malartic_instance.npz",
    "rouyn": INSTANCES_DIR / "rouyn_instance.npz",
    "sturgeon": INSTANCES_DIR / "sturgeon_instance.npz",
}
SEEDS = list(range(1, 13))
OUT = RESULTS_DIR / "corrected_comparison_12seed.json"


def p_one(a, b, metric):
    alt = "greater" if metric == "HV" else "less"
    if np.allclose(a, b):
        return None
    try:
        return float(wilcoxon(a, b, alternative=alt).pvalue)
    except Exception:
        return None


def main():
    t0 = time.time()
    report = {"instances": {k: str(v) for k, v in INSTANCES.items()},
              "seeds": SEEDS, "n_eval_per_run": BUDGET, "regions": {}}
    for name, path in INSTANCES.items():
        with np.load(path, allow_pickle=True) as d:
            inst = {k: d[k] for k in d.files}
        prob = LMOTP(inst, LMOTPConfig())
        print(f"[cmp] === {name} n={prob.n} ===", flush=True)
        rows = []
        for seed in SEEDS:
            Fs = {}
            for label, kw in ABLATIONS.items():
                F, _ = run_one_ours(label, kw, prob, seed)
                Fs[label] = F
            for base in BASELINES:
                X, ne, dt = run_one_baseline(base, prob, POP, GEN, seed, BUDGET)
                _, F, _ = postprocess(prob, X)
                Fs[base] = F
            rows.append({"seed": seed, "F": {k: v.tolist() for k, v in Fs.items()}})
            print(f"[cmp] {name} seed {seed} done", flush=True)
        union = np.vstack([np.asarray(f) for r in rows for f in r["F"].values() if len(f)])
        ref = union[nondominated_idx(union)]
        lo, hi = union.min(axis=0), union.max(axis=0)
        rp = np.ones(5) * 1.1
        met = {m: {"IGD+": [], "HV": [], "Spread": []} for m in METHODS}
        for r in rows:
            for m in METHODS:
                F = np.asarray(r["F"][m], float)
                Fn = normalize(F, lo, hi)
                met[m]["IGD+"].append(igd_plus(F, ref, lo, hi))
                met[m]["HV"].append(hypervolume(Fn, rp))
                met[m]["Spread"].append(spread(Fn))
        summary, tests = {}, {}
        for m in METHODS:
            summary[m] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
                              "values": [float(x) for x in v]} for k, v in met[m].items()}
        for m in METHODS:
            if m == OURS:
                continue
            tests[m] = {k: p_one(np.array(met[OURS][k]), np.array(met[m][k]), k)
                        for k in ("IGD+", "HV", "Spread")}
        pooled = {}
        for m in METHODS:
            if m == OURS:
                continue
            pooled[m] = {}
            for k in ("IGD+", "HV"):
                diff = np.array(met[OURS][k]) - np.array(met[m][k])
                pooled[m][k] = {"mean_diff": float(diff.mean()),
                                "p": p_one(np.array(met[OURS][k]), np.array(met[m][k]), k)}
        report["regions"][name] = {
            "reference_front_size": int(len(ref)),
            "methods": summary, "wilcoxon_ours_vs": tests,
            "pooled_12seed": pooled, "per_seed_F": rows,
        }
        print(f"[cmp] {name} done, ref={len(ref)}", flush=True)

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[cmp] saved {OUT} ({time.time()-t0:.0f}s)")
    for name, r in report["regions"].items():
        print(f"\n=== {name} ===")
        for m in METHODS:
            s = r["methods"][m]
            print(f"  {m:22s} IGD+={s['IGD+']['mean']:.4f}±{s['IGD+']['std']:.4f} "
                  f"HV={s['HV']['mean']:.4f}±{s['HV']['std']:.4f}")


if __name__ == "__main__":
    main()
