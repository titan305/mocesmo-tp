"""Five-objective target portfolio problem (LMOTP), NPZ-driven.


Implements the five-objective formulation:
  f1 = -mean_s sum_i x_i p_i^(s) v_i      (maximize expected return)
  f2 = sum_i x_i c_i                       (minimize cost)
  f3 = sqrt(sum_ij x_i x_j v_i v_j rho_ij sigma_i sigma_j)  (geological risk)
  f4 = sum_i x_i e_i a_i                   (minimize environmental disturbance)
  f5 = -sum_k 1[any selected cell in domain k]  (maximize domain coverage)

Constraints: budget B, K_min<=sum(x)<=K_max, excluded cells, mutual exclusion.
Spatial correlation rho_ij = exp(-d_ij/d0), truncated at r0 for tractability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class LMOTPConfig:
    budget_frac: float = 0.001     # B as fraction of sum(c_i); 0.001 -> ~36k,
                                   # enough for ~30-60 cells at c_i~500-1700
    k_min: int = 5
    k_max: int = 60
    d0_m: float = 1000.0
    r0_m: float = 2500.0
    dom_cells: int = 8             # number of geological domains (from grid clusters)
    penalty: float = 1e3


class LMOTP:
    """Pymoo-compatible many-objective problem with sparse decision vector."""

    def __init__(self, inst: dict, cfg: LMOTPConfig | None = None, domains: np.ndarray | None = None):
        self.cfg = cfg or LMOTPConfig()
        self.n = len(inst["coords"])
        self.coords = np.asarray(inst["coords"], dtype=float)
        self.p = np.asarray(inst["p_i"], dtype=float)
        self.sigma = np.asarray(inst["sigma_i"], dtype=float)
        self.v = np.asarray(inst["v_i"], dtype=float)
        self.c = np.asarray(inst["c_i"], dtype=float)
        self.e = np.asarray(inst["e_i"], dtype=float)
        self.p_dec = np.asarray(inst.get("p_decision", inst["p_i"]), dtype=float)

        self.budget = self.cfg.budget_frac * float(self.c.sum())
        self.domains = domains if domains is not None else self._make_domains()

        # spatial neighbor structure for f3 (truncated)
        tree = cKDTree(self.coords)
        neighbors = tree.query_ball_point(self.coords, r=self.cfg.r0_m)
        self.nbr = [np.asarray(n, dtype=int) for n in neighbors]
        self.rho = [
            np.exp(-np.linalg.norm(self.coords[n] - self.coords[i], axis=1) / self.cfg.d0_m)
            if len(n) else np.array([])
            for i, n in enumerate(self.nbr)
        ]
        self.n_obj = 5
        self.n_ieq_constr = 2

    def _make_domains(self) -> np.ndarray:
        """Grid-based domains (proxy for geological domains until real map loaded)."""
        k = self.cfg.dom_cells
        nx = int(np.ceil(np.sqrt(k)))
        x = (self.coords[:, 0] - self.coords[:, 0].min()) / (np.ptp(self.coords[:, 0]) + 1e-9)
        y = (self.coords[:, 1] - self.coords[:, 1].min()) / (np.ptp(self.coords[:, 1]) + 1e-9)
        ix = np.minimum((x * nx).astype(int), nx - 1)
        iy = np.minimum((y * nx).astype(int), nx - 1)
        return iy * nx + ix

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x: 0/1 vector length n. Returns (objectives[5], constraints[2])."""
        idx = np.flatnonzero(x > 0.5)
        k = len(idx)
        # f1: expected return (use calibrated decision probability)
        f1 = -float((self.p_dec[idx] * self.v[idx]).sum())
        # f2: cost
        cost = float(self.c[idx].sum())
        # f3: geological risk (Markowitz-type with spatial correlation)
        risk2 = 0.0
        for i in idx:
            n = self.nbr[i]
            if not len(n):
                continue
            mask = np.isin(n, idx)
            if mask.any():
                nn = n[mask]
                rr = self.rho[i][mask]
                risk2 += float(self.v[i] * self.sigma[i] * np.sum(self.v[nn] * self.sigma[nn] * rr))
        f3 = float(np.sqrt(max(risk2, 0.0)))
        # f4: environmental disturbance (unit area = 1 cell)
        f4 = float(self.e[idx].sum())
        # f5: geological-domain coverage (negative count)
        f5 = -float(len(np.unique(self.domains[idx])))
        obj = np.array([f1, cost, f3, f4, f5])

        g0 = cost - self.budget          # <= 0
        g1 = self.cfg.k_min - k if k < self.cfg.k_min else (k - self.cfg.k_max if k > self.cfg.k_max else -1.0)
        return obj, np.array([g0, g1])

    def evaluate_pop(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        F = np.zeros((len(X), 5))
        G = np.zeros((len(X), 2))
        for i, x in enumerate(X):
            F[i], G[i] = self.evaluate(x)
        return F, G
