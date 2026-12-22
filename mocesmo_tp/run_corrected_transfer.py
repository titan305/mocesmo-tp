"""Cross-region transfer of the prospectivity model.

Question: does an RF trained on Malartic's structural/lithological proxies
transfer to Rouyn-Noranda and Sturgeon?  This tests whether a single p_dec
model can be shared across transects.

Protocol:
- D3 label fix: showings first (y=-1), then positives (y=+1) win overlap.
- Evaluation: camp-holdout quadrant only, y>=-1 -> positives vs background.
- RF: m=500 trees, n_replicates=5, max_features from config, seed fixed.
- Common features only (4): lithology_code exists in Malartic alone, so the
  transfer uses fault_distance_inv, fault_density, fault_intersection_density,
  contact_density for all three regions.

Two conditions per target region:
- LOCAL  : train on target region's own camp_train, test on its camp_test.
- TRANSFER: train on Malartic's camp_train, test on target region's camp_test.

AUC is computed on the raw ensemble-mean probability (monotone transform =>
prior correction does not change AUC).  All numbers are computed, not asserted.
"""
from __future__ import annotations

import json
import time
import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
INSTANCES_DIR = Path(os.environ.get("INSTANCES_DIR", str(ROOT / "instances")))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(ROOT / "results")))
INST_DIR = INSTANCES_DIR
OUT = RESULTS_DIR / "cross_region_transfer.json"

COMMON = [
    "fault_distance_inv",             # fault proximity
    "fault_density",
    "fault_intersection_density",
    "contact_density",
]
N_EST = 500
N_REP = 5
SEED = 42


def load(region: str) -> dict:
    p = INST_DIR / f"{region}_instance.npz"
    d = np.load(p, allow_pickle=True)
    names = [str(x) for x in d["feature_names"]]
    idx = [names.index(f) for f in COMMON]
    X = np.asarray(d["X"])[:, idx].astype(float)
    pos = np.asarray(d["pos_cells"], dtype=int)
    show = np.asarray(d["show_cells"], dtype=int)
    show_only = np.setdiff1d(show, pos)
    y = np.zeros(len(X), dtype=int)
    y[show_only] = -1
    y[pos] = 1
    return {
        "X": X,
        "y": y,
        "camp_train": np.asarray(d["camp_train"], dtype=bool),
        "camp_test": np.asarray(d["camp_test"], dtype=bool),
        "n_pos": int((y == 1).sum()),
    }


def fit_ensemble(X, y, seed=SEED):
    models = []
    for k in range(N_REP):
        m = RandomForestClassifier(
            n_estimators=N_EST, max_features="sqrt",
            random_state=seed + k, n_jobs=-1,
        )
        m.fit(X, y)
        models.append(m)
    return models


def prob(models, X):
    return np.column_stack([m.predict_proba(X)[:, 1] for m in models]).mean(axis=1)


def evaluate(y_true, score):
    if len(np.unique(y_true)) < 2:
        return {"AUC": None, "PR_AUC": None, "n": len(y_true), "n_pos": int(y_true.sum())}
    return {
        "AUC": float(roc_auc_score(y_true, score)),
        "PR_AUC": float(average_precision_score(y_true, score)),
        "n": len(y_true),
        "n_pos": int(y_true.sum()),
    }


def main():
    t0 = time.time()
    data = {r: load(r) for r in ["malartic", "rouyn", "sturgeon"]}
    for r, d in data.items():
        print(f"[transfer] {r}: n={len(d['y'])} pos={d['n_pos']} "
              f"train={d['camp_train'].sum()} test={d['camp_test'].sum()}")

    print("[transfer] fitting Malartic transfer model ...")
    mal = data["malartic"]
    tr = mal["camp_train"] & (mal["y"] >= 0)
    transfer_models = fit_ensemble(mal["X"][tr], mal["y"][tr])

    results = {"protocol": {
        "common_features": COMMON,
        "n_estimators": N_EST, "n_replicates": N_REP, "seed": SEED,
        "evaluation": "camp-holdout quadrant; showings excluded from negatives",
        "label_fix": "D3: showings first (y=-1), positives win overlap",
    }, "regions": {}}

    for target in ["malartic", "rouyn", "sturgeon"]:
        d = data[target]
        te = d["camp_test"] & (d["y"] >= 0)
        yt = (d["y"][te] == 1).astype(int)

        # LOCAL model
        tr_local = d["camp_train"] & (d["y"] >= 0)
        local_models = fit_ensemble(d["X"][tr_local], d["y"][tr_local])
        local_res = evaluate(yt, prob(local_models, d["X"][te]))

        # TRANSFER model (from Malartic)
        transfer_res = evaluate(yt, prob(transfer_models, d["X"][te]))

        results["regions"][target] = {
            "local": local_res,
            "transfer_from_malartic": transfer_res,
        }
        print(f"[transfer] {target}: LOCAL AUC={local_res['AUC']}, "
              f"TRANSFER AUC={transfer_res['AUC']} (n_pos={int(yt.sum())})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[transfer] saved {OUT} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
