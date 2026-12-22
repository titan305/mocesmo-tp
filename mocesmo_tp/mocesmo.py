"""MO-CESMO-TP: Multi-Objective Cooperative co-Evolutionary Spider Monkey
Optimization for Target Portfolios.


Combines:
  - spatial cooperative co-evolution (subregions, context from global archive)
  - generalized Pareto dominance (angle phi) for selection pressure at M=5
  - adaptive reference vectors for diversity on irregular fronts
  - sparse binary genotype + budget-feasible operators

Budget fairness: total function evaluations = mu * S * n_gen, matched exactly
to baselines' pop_size * n_gen.
"""

from __future__ import annotations

import numpy as np

try:
    from .operators import (
        AdaptiveReferenceVectors,
        normalize_objectives,
        spatial_partition,
        gpo_rank,
    )
except ImportError:  # flat layout of individual source files
    from operators import (
        AdaptiveReferenceVectors,
        normalize_objectives,
        spatial_partition,
        gpo_rank,
    )
try:
    from .problem import LMOTP
except ImportError:  # flat layout of individual source files
    from problem import LMOTP


class MOCESMOTP:
    def __init__(
        self,
        prob: LMOTP,
        n_sub: int = 4,
        mu: int = 10,
        n_gen: int = 100,
        phi_deg: float = 60.0,
        patience: int = 4,
        seed: int = 42,
        use_gpo: bool = False,
        use_arv: bool = True,
        use_coevolution: bool = True,
        context_cap: int = 120,
        w_niche: float = 0.3,
        w_dist: float = 0.1,
        use_ara: bool = True,
        use_ggv: bool = True,
        ggv_power: float = 2.0,
    ):
        self.prob = prob
        self.n_sub = n_sub
        self.mu = mu
        self.n_gen = n_gen
        self.phi = phi_deg
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.use_gpo = use_gpo
        self.use_arv = use_arv
        self.use_coevolution = use_coevolution
        self.context_cap = context_cap
        self.w_niche = w_niche
        self.w_dist = w_dist
        self.use_ara = use_ara
        self.use_ggv = use_ggv
        self.ggv_power = ggv_power

        self.regions = spatial_partition(prob.coords, n_sub, seed)
        # GGV: per-region sampling weights from geology (RF prospectivity p_dec)
        self.ggw = None
        if self.use_ggv:
            pd = np.asarray(prob.p_dec, dtype=float)
            if self.use_coevolution:
                # cooperative mode: each subpop owns only its region's loci
                self.ggw = [np.maximum(pd[reg], 1e-6) ** self.ggv_power
                            for reg in self.regions]
                self.ggw = [w / w.sum() for w in self.ggw]
            else:
                # non-cooperative ablation: every subpop owns the FULL genome.
                # Using region-length weights here makes rng.choice(size, p=w)
                # fail with "a and p must have same size".  All isolated
                # subpops share the same full-genome prospectivity weights.
                w = np.maximum(pd, 1e-6) ** self.ggv_power
                w = w / w.sum()
                self.ggw = [w.copy() for _ in range(self.n_sub)]
        self.arv = AdaptiveReferenceVectors(5, n_partitions=5, patience=patience, seed=seed)
        self.n_eval = 0

        # global archive: full decision vectors + their F, G
        self.arc_X: list[np.ndarray] = []
        self.arc_F: list[np.ndarray] = []
        self.arc_G: list[np.ndarray] = []

    # ---------- initialization ----------
    def _random_feasible_full(self) -> np.ndarray:
        """Budget-feasible full solution (same logic as SparseSampling)."""
        x = np.zeros(self.prob.n, dtype=bool)
        spent = 0.0
        cnt = 0
        for j in self.rng.permutation(self.prob.n):
            if spent + self.prob.c[j] > self.prob.budget or cnt >= self.prob.cfg.k_max:
                continue
            x[j] = True
            spent += self.prob.c[j]
            cnt += 1
        return x

    def _init_subpops(self) -> list[np.ndarray]:
        if self.use_coevolution:
            full = self._random_feasible_full()
            return [np.tile(full[reg].astype(float), (self.mu, 1)) for reg in self.regions]
        # non-cooperative ablation: keep the SAME number of subpopulations and
        # the same evaluation budget as the full mode; the ONLY difference is
        # that every subpop owns the full-length genome and evolves in isolation
        # (no region partition, no archive context).
        return [
            np.tile(self._random_feasible_full().astype(float), (self.mu, 1))
            for _ in range(self.n_sub)
        ]

    # ---------- feasibility repair ----------
    def _repair_full(self, x: np.ndarray) -> np.ndarray:
        """Project a full genotype onto the feasible region.

        Our initial sampler spends almost the whole budget, so ANY bit-flip
        that adds a cell violates the budget and the offspring is infeasible.
        Without repair the environmental-selection pool collapses to size mu
        and the adaptive reference vectors can never change the outcome.
        Repair-by-projection is standard in constrained EAs: drop the
        lowest-value selected cells until budget/k_max hold, then add back
        highest-value cells up to k_min.
        """
        p = self.prob
        x = x.copy()
        idx = np.flatnonzero(x > 0.5)
        if len(idx) == 0:
            cost = 0.0
            for j in np.argsort(-(p.p_dec * p.v)):
                if cost + p.c[j] <= p.budget:
                    x[j] = 1.0
                    cost += float(p.c[j])
                    idx = np.append(idx, j)
                if len(idx) >= p.cfg.k_min:
                    break
            return x
        cost = float(p.c[idx].sum())
        while cost > p.budget or len(idx) > p.cfg.k_max:
            if len(idx) == 0:
                break
            worst = idx[int(np.argmin(p.p_dec[idx] * p.v[idx]))]
            x[worst] = 0.0
            cost -= float(p.c[worst])
            idx = np.flatnonzero(x > 0.5)
        if len(idx) < p.cfg.k_min:
            for j in np.argsort(-(p.p_dec * p.v)):
                if x[j] > 0.5:
                    continue
                if cost + p.c[j] > p.budget:
                    continue
                x[j] = 1.0
                cost += float(p.c[j])
                idx = np.append(idx, j)
                if len(idx) >= p.cfg.k_min:
                    break
        return x

    # ---------- evaluation with cooperative context ----------
    def _context_vectors(self) -> list[np.ndarray]:
        """Representative partial genotype per subregion from global archive.

        Performance: the archive can grow to `pop*n_gen` (>1000) solutions and
        GPO sorting is O(N^2).  We cap it at `context_cap` recent solutions,
        rank ONCE (not once per region), and use the single best solution as
        the shared context donor for every region.
        """
        if not self.arc_X:
            return [np.zeros(len(reg)) for reg in self.regions]
        cap = getattr(self, "context_cap", 120)
        m = min(len(self.arc_F), cap)
        F = np.vstack(self.arc_F[-m:])
        Z, _, _ = normalize_objectives(F)
        rank = gpo_rank(Z, self.phi) if self.use_gpo else np.zeros(len(F), dtype=int)
        # best = lowest GPO rank; tie-break by coverage (f5 = -n_domains)
        score = rank.astype(float) * 100 + Z[:, 4]
        best = int(np.argmin(score))
        donor = self.arc_X[-m:][best]
        return [donor[reg].astype(float) for reg in self.regions]

    def _evaluate_subpop(self, s: int, subpop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Build full solutions for a subpop and evaluate them.

        Cooperative context is frozen once per generation (not per individual),
        which matches the co-evolutionary semantics and avoids recomputing GPO
        ranks over a growing archive for every single individual.
        """
        F = np.zeros((len(subpop), 5))
        G = np.zeros((len(subpop), 2))
        reps = self._context_vectors() if self.use_coevolution else None
        for i, part in enumerate(subpop):
            if self.use_coevolution:
                x = np.zeros(self.prob.n, dtype=float)
                for t, reg in enumerate(self.regions):
                    x[reg] = part if t == s else reps[t]
            else:
                x = part.astype(float)
            x = self._repair_full(x)
            f, g = self.prob.evaluate(x)
            F[i], G[i] = f, g
            self.arc_X.append(x.copy()); self.arc_F.append(f.copy()); self.arc_G.append(g.copy())
            self.n_eval += 1
        return F, G

    # ---------- environmental selection ----------
    def _select(self, subpop: np.ndarray, F: np.ndarray, G: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """GPO rank + adaptive reference-vector niche density selection."""
        n = len(F)
        keep = np.ones(n, dtype=bool)
        # feasibility first
        viol = np.maximum(G, 0).sum(axis=1)
        feas = viol <= 0
        if feas.sum() >= self.mu:
            keep = feas
        else:
            idx = np.flatnonzero(~feas)[: max(0, n - self.mu)]
            keep[idx] = False
        pool = np.flatnonzero(keep)
        # NOTE: do NOT early-return when len(pool) <= mu.  In cooperative mode
        # partial genomes are small and many mutants violate k_min, so this
        # branch would otherwise be taken almost every generation and the
        # adaptive reference vectors would NEVER be updated (verified bug).
        # The scoring path below degrades gracefully: if len(pool) <= mu,
        # argsort still returns every pool member, while ARV.update still runs.

        Fp = F[pool]
        Z, _, _ = normalize_objectives(Fp)
        if self.use_gpo:
            rank = gpo_rank(Z, self.phi)
        else:
            from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
            fronts = NonDominatedSorting().do(Fp)
            rank = np.zeros(len(Fp), dtype=int)
            for k, f in enumerate(fronts):
                rank[f] = k

        if self.use_arv:
            self.arv.update(Z, Z[rank == 0], target_size=len(self.arv.V))
            assign, dist = self.arv.associate(Z)
            counts = np.bincount(assign, minlength=len(self.arv.V))
            # score: low rank first, then sparse niche, then small perpendicular dist
            score = rank.astype(float) + self.w_niche * counts[assign] / max(counts.max(), 1) + self.w_dist * dist
        else:
            score = rank.astype(float) + self.w_niche * Z.mean(axis=1)

        chosen = pool[np.argsort(score)[: self.mu]]
        return subpop[chosen], F[chosen], G[chosen]

    # ---------- variation ----------
    def _mutate(self, subpop: np.ndarray, gen: int, s: int = 0) -> np.ndarray:
        """Bit-flip mutation. With GGV, loci are sampled proportionally to the
        RF prospectivity p_dec (geology-guided), otherwise uniformly.

        NOTE: flips are always between 0 and 1; feasibility is restored later
        by _repair_full, so GGV only biases WHERE variation happens, never
        breaks the evaluation budget.
        """
        out = subpop.copy()
        size = out.shape[1]
        for i in range(len(out)):
            if self.rng.random() < 0.9:
                for _ in range(self.rng.integers(1, 4)):
                    if self.use_ggv and self.ggw is not None:
                        w = self.ggw[s]
                        # sample without replacement from weighted distribution
                        j = int(self.rng.choice(size, p=w))
                    else:
                        j = int(self.rng.integers(size))
                    out[i, j] = 1.0 - out[i, j]
        return out

    def _allocate(self, contributions: np.ndarray) -> np.ndarray:
        """ARA: distribute a FIXED total of n_sub*mu offspring across regions,
        proportional to each region's contribution to the archive's non-dominated
        set. Total is conserved exactly -> evaluation budget unchanged.
        """
        total = self.n_sub * self.mu
        w = np.maximum(contributions, 0.0) + 0.1  # floor keeps all regions alive
        # Reserve 1 offspring per region FIRST, then distribute the remainder.
        # Clamping after floor() (as in an earlier version) breaks the total
        # and caused n_eval = 1201 in one seed — a fairness violation.
        alloc = np.ones(self.n_sub, dtype=int)
        remaining = total - self.n_sub
        wnorm = w / w.sum()
        extra = np.floor(wnorm * remaining).astype(int)
        alloc += extra
        # fix rounding to conserve total exactly
        while alloc.sum() < total:
            alloc[int(np.argmax(wnorm - alloc / total))] += 1
        while alloc.sum() > total:
            k = int(np.argmax(alloc))
            if alloc[k] > 1:
                alloc[k] -= 1
        assert alloc.sum() == total, (alloc, total)
        return alloc

    def _region_contributions(self) -> np.ndarray:
        """Count, per region, how many archive solutions are non-dominated."""
        if not self.arc_F:
            return np.ones(self.n_sub, dtype=float)
        F = np.vstack(self.arc_F)
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
        nd = NonDominatedSorting().do(F)[0]
        Xnd = np.vstack(self.arc_X)[nd]
        counts = np.zeros(self.n_sub, dtype=float)
        for s, reg in enumerate(self.regions):
            counts[s] = float((Xnd[:, reg] > 0.5).any(axis=1).sum())
        return counts

    def _crossover(self, subpop: np.ndarray) -> np.ndarray:
        out = subpop.copy()
        for i in range(0, len(out) - 1, 2):
            mask = self.rng.random(out.shape[1]) < 0.5
            a, b = out[i].copy(), out[i + 1].copy()
            out[i, mask], out[i + 1, mask] = b[mask], a[mask]
        return out

    # ---------- main loop ----------
    def run(self) -> dict:
        subpops = self._init_subpops()
        # evaluate initial populations
        popF, popG = [], []
        for s in range(self.n_sub):
            F, G = self._evaluate_subpop(s, subpops[s])
            subpops[s], F, G = self._select(subpops[s], F, G)
            popF.append(F); popG.append(G)

        for gen in range(1, self.n_gen + 1):
            # ARA: allocate a FIXED total of n_sub*mu offspring by contribution.
            # Without ARA, every region receives exactly mu offspring.
            if self.use_ara:
                alloc = self._allocate(self._region_contributions())
            else:
                alloc = np.full(self.n_sub, self.mu, dtype=int)
            for s in range(self.n_sub):
                n_off = int(alloc[s])
                # grow/shrink the parent pool to match the allocated offspring count
                if len(subpops[s]) < n_off:
                    extra = self.rng.choice(len(subpops[s]), size=n_off - len(subpops[s]), replace=True)
                    parent_pool = np.vstack([subpops[s], subpops[s][extra]])
                else:
                    parent_pool = subpops[s][:n_off]
                offspring = self._mutate(self._crossover(parent_pool), gen, s)
                F, G = self._evaluate_subpop(s, offspring)
                combined_X = np.vstack([subpops[s], offspring])
                combined_F = np.vstack([popF[s], F])
                combined_G = np.vstack([popG[s], G])
                subpops[s], popF[s], popG[s] = self._select(combined_X, combined_F, combined_G)

        # global archive non-dominated set
        F = np.vstack(self.arc_F)
        G = np.vstack(self.arc_G)
        X = np.vstack(self.arc_X)
        feas = np.maximum(G, 0).sum(axis=1) <= 0
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
        fronts = NonDominatedSorting().do(F[feas])
        best = fronts[0]
        return {
            "F": F[feas][best],
            "X": X[feas][best],
            "G": G[feas][best],
            "n_eval": self.n_eval,
            "n_ref_vectors": len(self.arv.V),
            "n_pruned": self.arv.n_pruned,
            "n_added": self.arv.n_added,
        }
