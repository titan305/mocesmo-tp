"""Head-to-head comparison on the three analysis instances.

The recommended MO-CESMO-TP configuration (GPO disabled, ARA and GGV
enabled) is compared with five ablations and three baselines under a
fixed evaluation budget, with five seeds on all three instances.



Fairness (enforced, not assumed):
  * n_eval = 1200 for EVERY run.  Baselines: pop*gen = 40*30.  MO-CESMO-TP and all
    ablations: n_sub*mu*(inner_gen+1) = 4*10*30.  CountingProblem audits the
    real number of evaluate() calls; any mismatch raises RuntimeError.
  * Identical initial sampling, SBX/bitflip operators, post-processing,
    feasible-filter and non-dominated extraction for all methods.
  * One common reference front PER INSTANCE, pooled over all methods and all
    5 seeds (no per-seed reference front, which would inflate IGD+).
  * IGD+/Spread on [0,1]-normalised objectives; HV on the same normalised
    scale with reference point (1.1,...,1.1) so f2 (~1e4) cannot drown out
    the other objectives.
  * Wilcoxon signed-rank, one-sided (MO-CESMO-TP better).  With 5 paired seeds the
    smallest attainable one-sided p is 0.03125; this is reported honestly.

Usage:
  python -m mocesmo_tp.run_final_comparison --quick
  python -m mocesmo_tp.run_final_comparison            # 3 instances x 5 seeds
"""
from __future__ import annotations

import argparse
import json
import time
import os
from pathlib import Path

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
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
    from .problem import LMOTP, LMOTPConfig
except ImportError:  # flat layout of individual source files
    from problem import LMOTP, LMOTPConfig
try:
    from .run_fair_comparison import (
        BASELINES,
        nondominated_idx,
        postprocess,
        run_one_baseline,
    )
except ImportError:  # flat layout of individual source files
    from run_fair_comparison import (
        BASELINES,
        nondominated_idx,
        postprocess,
        run_one_baseline,
    )

ROOT = Path(__file__).resolve().parents[1]
INSTANCES_DIR = Path(os.environ.get("INSTANCES_DIR", str(ROOT / "instances")))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(ROOT / "results")))
INSTANCES = {
    "malartic": INSTANCES_DIR / "malartic_instance.npz",
    "rouyn": INSTANCES_DIR / "rouyn_instance.npz",
    "sturgeon": INSTANCES_DIR / "sturgeon_instance.npz",
}

# All keys are MOCESMOTP kwargs.  Non-listed flags keep their defaults
# Defaults now match the recommended configuration.
# (use_gpo=False, use_arv=True, use_ara=True, use_ggv=True,
#  use_coevolution=True).
ABLATIONS: dict[str, dict] = {
    "MO-CESMO-TP": {
        "use_gpo": False, "use_ara": True, "use_ggv": True,
    },
    "MO-CESMO-TP-GGV": {                      # remove the geology-guided variation
        "use_gpo": False, "use_ara": True, "use_ggv": False,
    },
    "MO-CESMO-TP-ARA": {                      # remove adaptive resource allocation
        "use_gpo": False, "use_ara": False, "use_ggv": True,
    },
    "MO-CESMO-TP-Coop": {                     # remove spatial co-evolution
        "use_gpo": False, "use_ara": True, "use_ggv": True,
        "use_coevolution": False,
    },
    "MO-CESMO-TP-ARV": {                      # remove adaptive reference vectors
        "use_gpo": False, "use_ara": True, "use_ggv": True,
        "use_arv": False,
    },
    "Full+GPO": {"use_gpo": True},                     # previous algorithm, kept as reference
}
OURS = "MO-CESMO-TP"
METHODS = list(ABLATIONS) + BASELINES

POP, GEN, N_SUB = 40, 30, 4
MU = POP // N_SUB
INNER_GEN = GEN - 1
BUDGET = POP * GEN
SEEDS = [1, 2, 3, 4, 5]
OUT = RESULTS_DIR / "final_comparison.json"


def run_one_ours(label: str, kw: dict, prob: LMOTP, seed: int) -> tuple[np.ndarray, float]:
    t0 = time.time()
    alg = MOCESMOTP(prob, n_sub=N_SUB, mu=MU, n_gen=INNER_GEN, seed=seed, **kw)
    res = alg.run()
    if res["n_eval"] != BUDGET:
        raise RuntimeError(f"{label} seed={seed}: n_eval={res['n_eval']} != {BUDGET}")
    Xf = np.atleast_2d(np.asarray(res["X"], dtype=float))
    _, F, _ = postprocess(prob, Xf)
    return F, time.time() - t0


def wilcoxon_better(a: np.ndarray, b: np.ndarray, metric: str) -> float | None:
    """a = MO-CESMO-TP, b = comparator.  One-sided: IGD+/Spread 'less', HV 'greater'."""
    alt = "greater" if metric == "HV" else "less"
    try:
        if len(a) < 3 or np.allclose(a, b):
            return None
        return float(wilcoxon(a, b, alternative=alt).pvalue)
    except Exception:
        return None


def run_region(name: str, path: Path, seeds: list[int]) -> dict:
    with np.load(path, allow_pickle=True) as d:
        inst = {k: d[k] for k in d.files}
    prob = LMOTP(inst, LMOTPConfig())
    print(f"[final] === {name}: n={prob.n} budget={prob.budget:.0f} ===", flush=True)

    per_seed: list[dict] = []
    times: dict[str, list[float]] = {m: [] for m in METHODS}
    for seed in seeds:
        Fs: dict[str, np.ndarray] = {}
        t0 = time.time()
        for label, kw in ABLATIONS.items():
            F, dt = run_one_ours(label, kw, prob, seed)
            Fs[label] = F
            times[label].append(dt)
            print(f"[final]   {label:22s} {len(F):3d} ND  {dt:5.1f}s", flush=True)
        for baseline in BASELINES:
            X, ne, dt = run_one_baseline(baseline, prob, POP, GEN, seed, BUDGET)
            _, F, _ = postprocess(prob, X)
            Fs[baseline] = F
            times[baseline].append(dt)
            print(f"[final]   {baseline:22s} {len(F):3d} ND  {dt:5.1f}s", flush=True)
        per_seed.append({"seed": int(seed), "F": {k: v.tolist() for k, v in Fs.items()}})
        print(f"[final] seed {seed} finished in {time.time()-t0:.1f}s", flush=True)

    # ONE pooled reference front for this instance
    union = np.vstack([
        np.asarray(f) for row in per_seed for f in row["F"].values() if len(f)
    ])
    ref = union[nondominated_idx(union)]
    lo, hi = union.min(axis=0), union.max(axis=0)
    rp = np.ones(5) * 1.1
    print(f"[final] {name}: pooled ref front={len(ref)} points", flush=True)

    metrics: dict[str, dict[str, list[float]]] = {
        m: {"IGD+": [], "HV": [], "Spread": []} for m in METHODS
    }
    best_igd = {m: 0 for m in METHODS}
    best_hv = {m: 0 for m in METHODS}
    for row in per_seed:
        igd_row, hv_row = {}, {}
        for m in METHODS:
            F = np.asarray(row["F"][m], dtype=float)
            Fn = normalize(F, lo, hi)
            metrics[m]["IGD+"].append(igd_plus(F, ref, lo, hi))
            metrics[m]["HV"].append(hypervolume(Fn, rp))
            metrics[m]["Spread"].append(spread(Fn))
            igd_row[m] = metrics[m]["IGD+"][-1]
            hv_row[m] = metrics[m]["HV"][-1]
        best_igd[min(igd_row, key=igd_row.get)] += 1
        best_hv[max(hv_row, key=hv_row.get)] += 1

    summary = {}
    for m in METHODS:
        summary[m] = {
            k: {
                "mean": float(np.mean(v)),
                "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "values": [float(x) for x in v],
            }
            for k, v in metrics[m].items()
        }
        summary[m]["time_s_mean"] = float(np.mean(times[m]))
        summary[m]["n_solutions_mean"] = float(np.mean(
            [len(np.asarray(r["F"][m])) for r in per_seed]
        ))
        summary[m]["best_igd_count"] = best_igd[m]
        summary[m]["best_hv_count"] = best_hv[m]

    tests = {}
    for m in METHODS:
        if m == OURS:
            continue
        tests[m] = {
            f"{k}_p": wilcoxon_better(
                np.array(metrics[OURS][k]), np.array(metrics[m][k]), k
            ) for k in ("IGD+", "HV", "Spread")
        }
    return {
        "instance": name,
        "n_cells": prob.n,
        "config": {"pop": POP, "gen": GEN, "n_sub": N_SUB, "mu": MU,
                   "inner_gen": INNER_GEN, "n_eval": BUDGET, "seeds": seeds},
        "reference_front_size": int(len(ref)),
        "methods": summary,
        "wilcoxon_ours_vs": tests,
        "per_seed_F": per_seed,
    }


def markdown(results: dict[str, dict]) -> str:
    lines = [
        "# Final comparison: MO-CESMO-TP vs 5 ablations vs 3 baselines",
        f"n_eval={BUDGET}/run, seeds={SEEDS}, one pooled reference front per instance.",
        "",
        "| Instance | Method | IGD+ mean±std | HV mean±std | Spread mean±std | #ND | best-IGD | best-HV |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for region, r in results.items():
        for m in METHODS:
            s = r["methods"][m]
            lines.append(
                f"| {region} | {m} | "
                f"{s['IGD+']['mean']:.4f}±{s['IGD+']['std']:.4f} | "
                f"{s['HV']['mean']:.4f}±{s['HV']['std']:.4f} | "
                f"{s['Spread']['mean']:.4f}±{s['Spread']['std']:.4f} | "
                f"{s['n_solutions_mean']:.1f} | {s['best_igd_count']} | {s['best_hv_count']} |"
            )
    lines += [
        "",
        "Wilcoxon signed-rank (one-sided, MO-CESMO-TP better; p<0.05 favorable; "
        "minimum attainable p with 5 seeds = 0.03125):",
        "",
        "| Instance | vs. | IGD+ p | HV p | Spread p |",
        "|---|---|---|---|---|",
    ]
    fmt = lambda x: "n/a" if x is None else f"{x:.4g}"
    for region, r in results.items():
        for m, t in r["wilcoxon_ours_vs"].items():
            lines.append(
                f"| {region} | {m} | {fmt(t['IGD+_p'])} | {fmt(t['HV_p'])} | {fmt(t['Spread_p'])} |"
            )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    args = ap.parse_args()
    seeds = [1, 2] if args.quick else [int(x) for x in args.seeds.split(",")]
    t0 = time.time()
    results = {}
    for name, path in INSTANCES.items():
        results[name] = run_region(name, path, seeds)
    md = markdown(results)
    payload = {
        "algorithm": OURS,
        "n_eval_per_run": BUDGET,
        "seeds": seeds,
        "instances": {k: str(v) for k, v in INSTANCES.items()},
        "results": results,
        "markdown": md,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(md)
    print(f"\n[final] saved {OUT} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
