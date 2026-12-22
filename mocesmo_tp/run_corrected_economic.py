"""Sensitivity of the decision model to the explicit economic assumptions.



Economic assumptions:
    v_i = tonnage_i * GRADE_G_T(1.5 g/t) * AU_PRICE_USD_OZ(2300 USD/oz)
    c_i = depth_i * USD_PER_M(150 USD/m)
    B   = budget_frac(0.001) * sum(c_i)

The three perturbations are economically distinct and MUST NOT be collapsed:
  * price scales v_i (asset value) AND the absolute exploration budget B,
    because a higher gold price both raises asset values and makes more
    exploration capital available.  A pure v-rescaling alone would be a
    no-op after the ideal/nadir normalisation (f1 and f3 are homogeneous of
    degree one in v); the budget channel is what makes price consequential.
  * grade scales v_i, raises unit processing cost as gm**(-0.5), and raises
    spatial uncertainty for lower grade; it changes the trade-off structure.
  * cost scales c_i only.
IMPORTANT: for cost and grade scenarios the absolute budget B is FIXED at
its baseline value.  Otherwise scaling c_i would scale B by the same factor
and cost sensitivity would be vacuous (feasibility unchanged).  The price
scenario is the sole exception: price scales B as well as v_i, representing
the extra exploration capital a higher gold price makes available.

For each scenario we run the recommended algorithm (noGPO + ARV + GGV +
co-evolution, ARA off) and NSGA-II with 3 seeds per region, then report:
  * IGD+ / HV means (one pooled reference front per scenario),
  * paired improvement of MO-CESMO-TP over NSGA-II (9 pairs = 3 regions x 3 seeds),
  * Jaccard overlap of the maximum-value representative portfolio against
    the baseline scenario (stability of the actual target recommendation).
"""
from __future__ import annotations

import json
import time
import os
from pathlib import Path

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.stats import wilcoxon

try:
    from .metrics import hypervolume, igd_plus, normalize
except ImportError:  # flat layout of individual source files
    from metrics import hypervolume, igd_plus, normalize
try:
    from .mocesmo import MOCESMOTP
except ImportError:  # flat layout of individual source files
    from mocesmo import MOCESMOTP
try:
    from .problem import LMOTP, LMOTPConfig
except ImportError:  # flat layout of individual source files
    from problem import LMOTP, LMOTPConfig
try:
    from .run_fair_comparison import postprocess, run_one_baseline
except ImportError:  # flat layout of individual source files
    from run_fair_comparison import postprocess, run_one_baseline

ROOT = Path(__file__).resolve().parents[1]
INSTANCES_DIR = Path(os.environ.get("INSTANCES_DIR", str(ROOT / "instances")))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(ROOT / "results")))
SCENARIOS = {
    "baseline":        (1.0, 1.0, 1.0),
    "price_-30%":      (0.7, 1.0, 1.0),
    "price_+30%":      (1.3, 1.0, 1.0),
    "grade_-50%":      (1.0, 0.5, 1.0),
    "grade_+50%":      (1.0, 1.5, 1.0),
    "cost_-50%":       (1.0, 1.0, 0.5),
    "cost_+50%":       (1.0, 1.0, 1.5),
    "pessimistic":     (0.7, 0.5, 1.5),   # low price, low grade, high cost
    "optimistic":      (1.3, 1.5, 0.5),
}
INSTANCES = {
    "malartic": INSTANCES_DIR / "malartic_instance.npz",
    "rouyn": INSTANCES_DIR / "rouyn_instance.npz",
    "sturgeon": INSTANCES_DIR / "sturgeon_instance.npz",
}
SEEDS = [1, 2, 3]
POP, GEN, N_SUB = 40, 30, 4
MU = POP // N_SUB
BUDGET = POP * GEN
OUT = RESULTS_DIR / "economic_sensitivity.json"
RAW = RESULTS_DIR / "economic_sensitivity_raw.json"


def make_prob(base: dict, mult: tuple[float, float, float], fixed_budget: float):
    """Apply three economically distinct perturbations.

    price (pm) : gold price -- scales v_i (asset value) AND the absolute
        exploration budget B (a higher price unlocks more exploration
        capital).  A pure v-rescaling alone would be a no-op after the
        ideal/nadir normalisation because f1 and f3 are homogeneous of
        degree one in v; the budget channel is what makes price consequential.
    grade (gm) : ore grade -- affects value (tonnage x grade), the processing
        cost of lower-grade ore (more waste must be handled), and grade
        uncertainty (lower-grade material is more spatially variable).  It
        therefore changes the trade-off structure, not merely the scale.
    cost  (cm) : unit drilling/handling cost -- scales c_i only, which with
        the absolute budget fixed changes how many cells are affordable.
    """
    pm, gm, cm = mult
    inst = dict(base)
    v0 = np.asarray(base["v_i"], dtype=float)
    s0 = np.asarray(base["sigma_i"], dtype=float)
    c0 = np.asarray(base["c_i"], dtype=float)
    # grade processing-cost elasticity: halving grade raises unit cost by 2^0.5
    grade_cost = gm ** (-0.5)
    # grade uncertainty: lower grade -> higher relative spatial variability
    grade_sigma = 1.0 + 0.5 * (1.0 - gm)
    inst["v_i"] = v0 * pm * gm
    inst["sigma_i"] = s0 * grade_sigma
    inst["c_i"] = c0 * cm * grade_cost
    prob = LMOTP(inst, LMOTPConfig())
    prob.budget = fixed_budget * pm     # price raises available exploration capital
    # (for price-neutral scenarios pm=1, so the budget stays at its baseline value)
    return prob


def representative(X: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Selected cells of the maximum-expected-value non-dominated solution."""
    k = int(np.argmin(F[:, 0]))
    return np.flatnonzero(X[k] > 0.5)


def run_pair(prob: LMOTP, seed: int) -> dict:
    alg = MOCESMOTP(
        prob, n_sub=N_SUB, mu=MU, n_gen=GEN - 1, seed=seed,
        use_gpo=False, use_arv=True, use_ara=False,
        use_ggv=True, ggv_power=2.0, use_coevolution=True,
    )
    res = alg.run()
    assert res["n_eval"] == BUDGET, (res["n_eval"], BUDGET)
    Xo, Fo, _ = postprocess(prob, np.atleast_2d(res["X"]))
    Xb, _, _ = postprocess(prob, np.atleast_2d(
        run_one_baseline("NSGA2", prob, POP, GEN, seed, BUDGET)[0]))
    Fb = prob.evaluate_pop(Xb)[0]
    return {
        "ours": {"X": Xo, "F": Fo, "rep": representative(Xo, Fo)},
        "nsga2": {"X": Xb, "F": Fb, "rep": representative(Xb, Fb)},
        "budget": float(prob.budget),
        "cost_sum": float(prob.c.sum()),
    }


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 and len(b) == 0:
        return 1.0
    return float(len(np.intersect1d(a, b)) / len(np.union1d(a, b)))


def metrics(runs: dict[str, list[dict]]) -> tuple[dict, int]:
    union = np.vstack([r["F"] for m in runs for r in runs[m]])
    nd = union[NonDominatedSorting().do(union)[0]]
    lo, hi = union.min(axis=0), union.max(axis=0)
    rp = np.ones(5) * 1.1
    out = {}
    for m, rs in runs.items():
        out[m] = {
            "IGD+": [igd_plus(r["F"], nd, lo, hi) for r in rs],
            "HV": [hypervolume(normalize(r["F"], lo, hi), rp) for r in rs],
        }
    return out, len(nd)


def _serializable(raw: dict) -> dict:
    out = {}
    for sc, regions in raw.items():
        out[sc] = {}
        for reg, rs in regions.items():
            out[sc][reg] = [
                {m: {"F": r[m]["F"].tolist(), "rep": r[m]["rep"].tolist()}
                 for m in ("ours", "nsga2")}
                for r in rs
            ]
    return out


def main():
    t0 = time.time()
    base_data = {}
    for region, path in INSTANCES.items():
        with np.load(path, allow_pickle=True) as d:
            base_data[region] = {k: d[k] for k in d.files}
    base_prob = LMOTP(base_data["malartic"], LMOTPConfig())
    fixed_budget = float(base_prob.budget)
    print(f"[econ] baseline budget B={fixed_budget:.1f}; fixed for cost/grade scenarios, scaled by price in price scenarios", flush=True)

    raw: dict[str, dict[str, list[dict]]] = {}
    if RAW.exists():
        cached = json.loads(RAW.read_text(encoding="utf-8"))
        for sc, regions in cached.items():
            raw[sc] = {}
            for region, rs in regions.items():
                raw[sc][region] = [{
                    m: {"F": np.asarray(r[m]["F"], dtype=float),
                        "rep": np.asarray(r[m]["rep"], dtype=int),
                        "X": None}
                    for m in ("ours", "nsga2")
                } for r in rs]
        print(f"[econ] resumed {len(raw)} scenarios from {RAW.name}", flush=True)

    for sc, mult in SCENARIOS.items():
        if sc in raw:
            continue
        raw[sc] = {}
        for region, base in base_data.items():
            prob = make_prob(base, mult, fixed_budget)
            rs = []
            for seed in SEEDS:
                rs.append(run_pair(prob, seed))
            raw[sc][region] = rs
            print(f"[econ] {sc:11s} {region:9s} done", flush=True)
        # checkpoint after every completed scenario so a later error never
        # forces recomputation of the whole sweep
        RAW.write_text(json.dumps(_serializable(raw)), encoding="utf-8")

    rows = {}
    for sc in SCENARIOS:
        region_data = {}
        dIGD, dHV = [], []
        for region, rs in raw[sc].items():
            by_method = {
                "ours": [r["ours"] for r in rs],
                "NSGA2": [r["nsga2"] for r in rs],
            }
            met, n_ref = metrics(by_method)
            oi, bi = np.array(met["ours"]["IGD+"]), np.array(met["NSGA2"]["IGD+"])
            oh, bh = np.array(met["ours"]["HV"]), np.array(met["NSGA2"]["HV"])
            dIGD.extend((oi - bi).tolist())
            dHV.extend((oh - bh).tolist())
            reps = [
                jaccard(raw["baseline"][region][i]["ours"]["rep"], rs[i]["ours"]["rep"])
                for i in range(len(SEEDS))
            ]
            region_data[region] = {
                "IGD+_ours": float(oi.mean()),
                "IGD+_nsga2": float(bi.mean()),
                "HV_ours": float(oh.mean()),
                "HV_nsga2": float(bh.mean()),
                "jaccard_vs_baseline_ours": float(np.mean(reps)),
                "n_reference": n_ref,
                "portfolio_size_ours": float(np.mean([len(r["ours"]["rep"]) for r in rs])),
            }
        dIGD, dHV = np.array(dIGD), np.array(dHV)
        try:
            pi = float(wilcoxon(dIGD, alternative="less").pvalue)
        except Exception:
            pi = None
        try:
            ph = float(wilcoxon(dHV, alternative="greater").pvalue)
        except Exception:
            ph = None
        rows[sc] = {
            "multipliers": {"price": SCENARIOS[sc][0], "grade": SCENARIOS[sc][1],
                            "cost": SCENARIOS[sc][2]},
            "regions": region_data,
            "mean_dIGD_ours_minus_nsga2": float(dIGD.mean()),
            "mean_dHV_ours_minus_nsga2": float(dHV.mean()),
            "pooled_9pair_IGD_p": pi,
            "pooled_9pair_HV_p": ph,
            "ours_better_IGD_count": int((dIGD < 0).sum()),
            "ours_better_HV_count": int((dHV > 0).sum()),
            "n_pairs": int(len(dIGD)),
        }

    payload = {
        "fixed_absolute_budget": fixed_budget,
        "seeds": SEEDS,
        "n_eval_per_run": BUDGET,
        "methods": ["recommended(noGPO+ARV+GGV+Coop, ARA off)", "NSGA2"],
        "caveat": "3 seeds per region; per-scenario Wilcoxon pools 3 regions x 3 seeds = 9 pairs. "
                  "Price scales asset value and the absolute exploration budget; grade scales "
                  "value, processing cost (gm^-0.5) and spatial uncertainty; cost scales c_i "
                  "with the budget fixed. Only economic assumptions are perturbed, not the "
                  "underlying observations.",
        "scenarios": rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[econ] saved {OUT} ({time.time()-t0:.0f}s)")
    print(f"\n{'scenario':12s} {'IGD ours':>9s} {'IGD NSGA2':>10s} {'HV ours':>9s} "
          f"{'HV NSGA2':>9s} {'Jac':>6s} {'pIGD':>8s} {'pHV':>8s}")
    for sc, r in rows.items():
        means = {k: np.mean([v[k] for v in r["regions"].values()])
                 for k in ("IGD+_ours", "IGD+_nsga2", "HV_ours", "HV_nsga2",
                           "jaccard_vs_baseline_ours")}
        print(f"{sc:12s} {means['IGD+_ours']:9.4f} {means['IGD+_nsga2']:10.4f} "
              f"{means['HV_ours']:9.4f} {means['HV_nsga2']:9.4f} "
              f"{means['jaccard_vs_baseline_ours']:6.3f} "
              f"{(r['pooled_9pair_IGD_p'] if r['pooled_9pair_IGD_p'] is not None else float('nan')):8.4g} "
              f"{(r['pooled_9pair_HV_p'] if r['pooled_9pair_HV_p'] is not None else float('nan')):8.4g}")


if __name__ == "__main__":
    main()
