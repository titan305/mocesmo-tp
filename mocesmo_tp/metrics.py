"""Many-objective performance metrics: IGD+, HV, Spread.


IGD+ is Pareto-compliant and is the primary indicator.
HV computed via pymoo indicator for <=5 objectives.
Reference front: union of all algorithm runs' non-dominated solutions.
"""

from __future__ import annotations

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


def nondominated(F: np.ndarray) -> np.ndarray:
    if len(F) == 0:
        return F
    nds = NonDominatedSorting()
    fronts = nds.do(F)
    return F[fronts[0]]


def normalize(F: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Normalize objectives to [0,1] using ideal/nadir bounds."""
    denom = np.where(np.abs(hi - lo) < 1e-12, 1.0, hi - lo)
    return (F - lo) / denom


def igd_plus(F: np.ndarray, ref: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> float:
    """IGD+ : mean over reference points of Pareto-compliant distance.

    CRITICAL: objectives must be normalized first. Raw f1/f2 magnitudes
    (~1e4) would dominate f3/f4 (~1e0) and make the metric meaningless.
    """
    F = np.atleast_2d(F)
    ref = np.atleast_2d(ref)
    if lo is not None and hi is not None:
        F = normalize(F, lo, hi)
        ref = normalize(ref, lo, hi)
    d = np.sqrt(((np.maximum(F[None, :, :] - ref[:, None, :], 0.0)) ** 2).sum(axis=2))
    return float(d.min(axis=1).mean())


def hypervolume(F: np.ndarray, ref_point: np.ndarray) -> float:
    F = np.atleast_2d(F)
    ind = HV(ref_point=ref_point)
    return float(ind.do(F))


def spread(F: np.ndarray) -> float:
    """Simple spacing-based spread metric (lower = more uniform)."""
    F = np.atleast_2d(F)
    if len(F) < 2:
        return 0.0
    d = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    return float((np.abs(nn - nn.mean())).mean())


def compare(results: dict[str, np.ndarray], ref_point: np.ndarray) -> dict:
    """Build reference front from union, then compute all metrics.

    IGD+ and Spread use normalized objectives [0,1]; HV uses raw objectives
    with its own ref_point (standard practice).
    """
    allF = np.vstack([np.atleast_2d(v) for v in results.values()])
    ref = nondominated(allF)
    lo, hi = allF.min(axis=0), allF.max(axis=0)
    out = {}
    for name, F in results.items():
        F = np.atleast_2d(F)
        out[name] = {
            "n_solutions": int(len(F)),
            "IGD+": igd_plus(F, ref, lo, hi),
            "HV": hypervolume(F, ref_point),
            "Spread": spread(normalize(F, lo, hi)),
        }
    return out
