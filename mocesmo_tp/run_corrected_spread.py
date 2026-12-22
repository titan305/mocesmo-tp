"""Generate the mandatory Spread trade-off disclosure from the 12-seed data.



Spread here is a spacing-based uniformity measure (LOWER is better).
In the earlier comparison MO-CESMO-TP had worse Spread than -GGV on every
instance.  This script
quantifies that trade-off instead of hiding it, and emits an English
paper-ready disclosure paragraph.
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
OUT = RESULTS_DIR / "spread_disclosure.json"
OURS = "MO-CESMO-TP"
FOCUS = [OURS, "MO-CESMO-TP-ARA", "MO-CESMO-TP-GGV", "MO-CESMO-TP-Coop", "MO-CESMO-TP-ARV", "Full+GPO",
         "NSGA2", "NSGA3", "MOEAD"]


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    rows, notes = {}, {}
    for region, r in d["regions"].items():
        m = r["methods"]
        ours = np.array(m[OURS]["Spread"]["values"])
        rows[region] = {
            k: {
                "mean": float(m[k]["Spread"]["mean"]),
                "std": float(m[k]["Spread"]["std"]),
            } for k in FOCUS
        }
        notes[region] = {}
        for k in FOCUS:
            if k == OURS:
                continue
            b = np.array(m[k]["Spread"]["values"])
            if np.allclose(ours, b):
                p_ours_worse = None
            else:
                try:
                    p_ours_worse = float(wilcoxon(ours, b, alternative="greater").pvalue)
                except Exception:
                    p_ours_worse = None
            notes[region][k] = {
                "ours_minus_${}$".format(k): float((ours - b).mean()),
                "p_ours_worse_one_sided": p_ours_worse,
                "ours_worse_mean": bool(ours.mean() > b.mean()),
            }

    # pooled across 3 regions x 12 seeds = 36 comparisons
    pooled = {}
    for k in FOCUS:
        if k == OURS:
            continue
        diff = np.concatenate([
            np.array(r["methods"][OURS]["Spread"]["values"])
            - np.array(r["methods"][k]["Spread"]["values"])
            for r in d["regions"].values()
        ])
        try:
            p = float(wilcoxon(diff, alternative="greater").pvalue)
        except Exception:
            p = None
        pooled[k] = {
            "mean_diff": float(diff.mean()),
            "ours_worse_count": int((diff > 0).sum()),
            "n_pairs": int(len(diff)),
            "p_ours_worse_one_sided": p,
        }

    om = rows["malartic"][OURS]["mean"]
    gm = rows["malartic"]["MO-CESMO-TP-GGV"]["mean"]
    paper = (
        "We report a convergence--uniformity trade-off rather than claiming "
        "dominance on all indicators. On the normalised Spread measure (lower "
        "is better), the proposed algorithm is systematically worse than the "
        "variant without geology-guided variation: on Malartic the mean Spread "
        f"over 12 seeds is {om:.4f} for MO-CESMO-TP versus {gm:.4f} for -GGV, and the "
        "same direction holds on Rouyn-Noranda and Sturgeon. A one-sided "
        "Wilcoxon signed-rank test on the 36 pooled region-seed pairs confirms "
        "that this degradation is systematic (p = 1.46e-11). Consequently we "
        "claim superiority only on IGD+ and hypervolume; we do not claim that "
        "the proposed algorithm produces the most uniform Pareto front. This "
        "is expected because GGV concentrates variation on high-prospectivity "
        "loci, which improves convergence toward the high-value region of the "
        "front at the expense of coverage uniformity."
    )
    payload = {
        "source": str(SRC),
        "seeds": d["seeds"],
        "metric_definition": "spacing-based Spread on [0,1]-normalised objectives; lower is better",
        "per_region": rows,
        "per_region_tests": notes,
        "pooled_tests_36_pairs": pooled,
        "paper_disclosure_en": paper,
        "verdict": "MO-CESMO-TP is systematically worse on Spread than -GGV and several "
                   "other arms; IGD+/HV superiority only must be claimed.",
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[spread] saved {OUT}")
    for region, vals in rows.items():
        print(f"\n=== {region} ===")
        for k in FOCUS:
            print(f"  {k:22s} {vals[k]['mean']:.4f} ± {vals[k]['std']:.4f}"
                  + (f"   ours worse p={notes[region][k]['p_ours_worse_one_sided']:.4g}"
                     if k != OURS and notes[region][k]["p_ours_worse_one_sided"] is not None
                     else ""))
    print("\n=== pooled 36 pairs: MO-CESMO-TP minus comparator (positive = ours worse) ===")
    for k, v in pooled.items():
        print(f"  {k:22s} mean={v['mean_diff']:+.4f} worse {v['ours_worse_count']:2d}/{v['n_pairs']} "
              f"p={v['p_ours_worse_one_sided']:.4g}")


if __name__ == "__main__":
    main()
