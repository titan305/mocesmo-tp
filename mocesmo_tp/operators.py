"""Core mechanisms for MO-CESMO-TP.


Three mechanisms, each independently testable:
  1. spatial_partition  — graph/kmeans-based co-evolution subregions
  2. generalized_dominance — angle-expanded Pareto dominance (GPO, phi)
  3. AdaptiveReferenceVectors — prune ineffective vectors + add from ND solutions

Design notes:
  - At M=5, plain Pareto dominance loses selection pressure; GPO expands the
    dominance cone by angle phi to restore it.
  - Reference vectors maintain diversity; ADAPTIVE pruning handles irregular
    fronts (degenerate/discontinuous/inverted), which our f1/f5 likely produce.
  - Empirically ARP-MaOEA uses removal frequency fr=0.05, threshold tr=0.5.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

from pymoo.util.ref_dirs import get_reference_directions
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


# ---------------------------------------------------------------------------
# 1. Spatial cooperative co-evolution partition
# ---------------------------------------------------------------------------
def spatial_partition(coords: np.ndarray, n_sub: int = 4, seed: int = 42) -> list[np.ndarray]:
    """Partition cells into n_sub spatially contiguous subregions.

    Uses k-means on normalized coordinates; returns lists of GLOBAL indices.
    Contiguity is approximate (k-means on coords), sufficient for cooperative
    co-evolution where each subpopulation owns a geographic block.
    """
    X = coords / (np.ptp(coords, axis=0) + 1e-12)
    rng = np.random.default_rng(seed)
    # scipy kmeans2 with deterministic init
    centroids, labels = kmeans2(X, n_sub, minit="++", seed=seed)
    return [np.flatnonzero(labels == k) for k in range(n_sub)]


def cooperative_context(
    subpops: list[np.ndarray], global_idx: list[np.ndarray], n_vars: int, reps: list[np.ndarray] | None = None
) -> np.ndarray:
    """Build a full decision vector by concatenating each subpop's representative.

    subpops[s]: (mu, len(global_idx[s])) binary partial genotype
    reps[s]: (len(global_idx[s]),) chosen representative; if None, use best-by-norm
    """
    x = np.zeros(n_vars, dtype=float)
    for s in range(len(subpops)):
        if reps is not None:
            part = reps[s]
        else:
            # representative = individual with most selected cells (cheap proxy
            # before fitness is available); caller should pass real reps later.
            part = subpops[s][np.argmax(subpops[s].sum(axis=1))]
        x[global_idx[s]] = part.astype(float)
    return x


# ---------------------------------------------------------------------------
# 2. Generalized Pareto dominance (angle-expanded)
# ---------------------------------------------------------------------------
def generalized_dominance(F: np.ndarray, phi_deg: float = 60.0) -> np.ndarray:
    """Return boolean dominance matrix D[i,j] = True if i GPO-dominates j.

    GPO (Wang et al.): expand the dominance cone by angle phi around the
    negative-identity direction. Implementation: rotate objective space so
    the reference direction is (1,...,1); an angle-based cone test is applied
    in addition to standard Pareto comparison.

    We use a robust, normalized formulation:
      - normalize F to [0,1] per objective (ideal/nadir from F itself)
      - for each pair, compute the angle between (F_j - F_i) and the unit
        direction vector u = -1/sqrt(M)*ones (direction of improvement)
      - i dominates j if angle <= phi AND at least one component strictly better
    """
    F = np.atleast_2d(F).astype(float)
    m = F.shape[1]
    lo, hi = F.min(axis=0), F.max(axis=0)
    den = np.where(np.abs(hi - lo) < 1e-12, 1.0, hi - lo)
    Z = (F - lo) / den

    u = -np.ones(m) / np.sqrt(m)  # improvement direction in minimization space
    n = len(Z)
    D = np.zeros((n, n), dtype=bool)
    phi = np.deg2rad(phi_deg)
    for i in range(n):
        diff = Z - Z[i]  # (n, m): Z[j] - Z[i]
        norms = np.linalg.norm(diff, axis=1)
        cosang = np.where(norms > 1e-12, (diff @ u) / np.maximum(norms, 1e-12), -np.inf)
        within = cosang >= np.cos(phi)
        strictly_better = np.any(Z < Z[i], axis=1)
        no_worse = np.all(Z <= Z[i] + 1e-12, axis=1)
        D[i] = (strictly_better & (no_worse | within))
        D[i, i] = False
    return D


def gpo_fronts(F: np.ndarray, phi_deg: float = 60.0) -> list[np.ndarray]:
    """Non-dominated fronts under GPO (layered sorting)."""
    D = generalized_dominance(F, phi_deg)
    n = len(F)
    remaining = set(range(n))
    fronts = []
    while remaining:
        layer = [i for i in remaining if not any(D[j, i] for j in remaining if j != i)]
        if not layer:
            layer = list(remaining)
        fronts.append(np.array(sorted(layer)))
        remaining -= set(layer)
    return fronts


def gpo_rank(F: np.ndarray, phi_deg: float = 60.0) -> np.ndarray:
    fronts = gpo_fronts(F, phi_deg)
    r = np.zeros(len(F), dtype=int)
    for k, f in enumerate(fronts):
        r[f] = k
    return r


# ---------------------------------------------------------------------------
# 3. Adaptive reference vectors
# ---------------------------------------------------------------------------
class AdaptiveReferenceVectors:
    """Reference vectors with adaptive pruning and replenishment (ARP idea).

    - initial: Das-Dennis uniform directions
    - each update: count niche occupancy (nearest vector per solution)
    - prune vectors with zero occupancy for `patience` consecutive updates
    - replenish from normalized non-dominated solution directions if count < target
    """

    def __init__(self, n_obj: int = 5, n_partitions: int = 5, patience: int = 3, seed: int = 42):
        self.n_obj = n_obj
        self.V = get_reference_directions("das-dennis", n_obj, n_partitions=n_partitions).astype(float)
        self.V = self.V / np.linalg.norm(self.V, axis=1, keepdims=True)
        self.patience = patience
        self.zero_streak = np.zeros(len(self.V), dtype=int)
        self.rng = np.random.default_rng(seed)
        self.n_pruned = 0
        self.n_added = 0

    def associate(self, F_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Associate each solution to nearest reference vector (perpendicular dist)."""
        F = np.atleast_2d(F_norm)
        proj = F @ self.V.T
        # perpendicular distance = sqrt(||F||^2 - proj^2/||V||^2), V normalized
        d2 = np.maximum(np.sum(F**2, axis=1)[:, None] - proj**2, 0.0)
        idx = np.argmin(d2, axis=1)
        dist = np.sqrt(d2[np.arange(len(F)), idx])
        return idx, dist

    def update(self, F_norm: np.ndarray, nd_solutions: np.ndarray, target_size: int | None = None) -> None:
        target = target_size or len(self.V)
        assign, _ = self.associate(F_norm)
        counts = np.bincount(assign, minlength=len(self.V))
        self.zero_streak[counts == 0] += 1
        self.zero_streak[counts > 0] = 0

        keep = self.zero_streak < self.patience
        # Guard against over-pruning: with only mu occupied niches per update,
        # an unbounded streak rule collapses 126 vectors down to ~5 in a few
        # generations and makes the reference set oscillate.  Keep at least a
        # fifth of the current set (standard ARP-style floor).
        min_keep = max(4, int(0.2 * len(self.V)))
        if keep.sum() < min_keep:
            keep = np.ones(len(self.V), dtype=bool)
        self.V = self.V[keep]
        self.zero_streak = self.zero_streak[keep]
        self.n_pruned += int((~keep).sum())

        # replenish from non-dominated solution directions
        if nd_solutions is not None and len(nd_solutions) and len(self.V) < target:
            nd = np.atleast_2d(nd_solutions)
            dirs = nd / np.maximum(np.linalg.norm(nd, axis=1, keepdims=True), 1e-12)
            existing = self.V @ dirs.T
            novel = np.max(existing, axis=0) < 0.98
            cand = dirs[novel]
            if len(cand):
                take = min(target - len(self.V), len(cand))
                sel = self.rng.choice(len(cand), size=take, replace=False)
                self.V = np.vstack([self.V, cand[sel]])
                self.zero_streak = np.concatenate([self.zero_streak, np.zeros(take, dtype=int)])
                self.n_added += take
        self.V = self.V / np.maximum(np.linalg.norm(self.V, axis=1, keepdims=True), 1e-12)


def normalize_objectives(F: np.ndarray, ideal: np.ndarray | None = None, nadir: np.ndarray | None = None):
    F = np.atleast_2d(F).astype(float)
    lo = F.min(axis=0) if ideal is None else ideal
    hi = F.max(axis=0) if nadir is None else nadir
    den = np.where(np.abs(hi - lo) < 1e-12, 1.0, hi - lo)
    return np.clip((F - lo) / den, 0, 1), lo, hi
