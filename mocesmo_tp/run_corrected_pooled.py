"""Pooled 36-pair Wilcoxon tests from the 12-seed experiment.


3 regions x 12 seeds = 36 paired observations per comparator.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
INSTANCES_DIR = Path(os.environ.get("INSTANCES_DIR", str(ROOT / "instances")))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(ROOT / "results")))
SRC = RESULTS_DIR / "corrected_comparison_12seed.json"
OUT = RESULTS_DIR / "pooled_tests_12seed.json"
FULL = "MO-CESMO-TP"
MIN = "MO-CESMO-TP-ARA"
COMPS = {"GGV": "MO-CESMO-TP-GGV", "Coop": "MO-CESMO-TP-Coop", "ARV": "MO-CESMO-TP-ARV",
         "ARA": "MO-CESMO-TP-ARA", "Full+GPO": "Full+GPO", "NSGA2": "NSGA2",
         "NSGA3": "NSGA3", "MOEAD": "MOEAD"}


def pooled(d, ours_key, comp_key, metric):
    diffs = np.concatenate([
        np.array(r["methods"][ours_key][metric]["values"])
        - np.array(r["methods"][comp_key][metric]["values"])
        for r in d["regions"].values()
    ])
    alt = "greater" if metric == "HV" else "less"
    try:
        p = float(wilcoxon(diffs, alternative=alt).pvalue)
    except Exception:
        p = None
    return {
        "mean_diff": float(diffs.mean()),
        "better_count": int((diffs < 0).sum() if metric == "IGD+" else (diffs > 0).sum()),
        "n_pairs": int(len(diffs)),
        "p_one_sided": p,
    }


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    out = {
        "source": str(SRC),
        "seeds": d["seeds"],
        "n_pairs": 36,
        "full_vs": {},
        "recommended_min_vs": {},
    }
    for name, arm in COMPS.items():
        out["full_vs"][name] = {
            "IGD+": pooled(d, FULL, arm, "IGD+"),
            "HV": pooled(d, FULL, arm, "HV"),
        }
        if arm != MIN:
            out["recommended_min_vs"][name] = {
                "IGD+": pooled(d, MIN, arm, "IGD+"),
                "HV": pooled(d, MIN, arm, "HV"),
            }
    out["recommended_min_vs"]["full"] = {
        "IGD+": pooled(d, MIN, FULL, "IGD+"),
        "HV": pooled(d, MIN, FULL, "HV"),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[pooled12] saved {OUT}")
    for name, v in out["full_vs"].items():
        print(f"{name:10s} full dIGD={v['IGD+']['mean_diff']:+.4f} "
              f"{v['IGD+']['better_count']:2d}/36 p={v['IGD+']['p_one_sided']:.4g} | "
              f"dHV={v['HV']['mean_diff']:+.4f} {v['HV']['better_count']:2d}/36 "
              f"p={v['HV']['p_one_sided']:.4g}")


if __name__ == "__main__":
    main()
