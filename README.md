# MO-CESMO-TP

This repository contains the **algorithms, indicators and experiment drivers**
for the manuscript *"Spatial cooperative co-evolution for many-objective mineral
exploration target portfolios: method and evidence from the Abitibi greenstone
belt, Canada"*. It accompanies a separate
**data-reconstruction package** (see below).

## Repository layout

The repository contains individual source files (no compressed archives):

- `mocesmo_tp/problem.py` -- the five-objective LMOTP formulation with budget,
  cardinality, exclusion and mutual-exclusion constraints.
- `mocesmo_tp/operators.py` -- spatial partitioning, generalised Pareto
  dominance, adaptive reference vectors and guided variation operators.
- `mocesmo_tp/mocesmo.py` -- the proposed MO-CESMO-TP optimiser, with switchable
  co-evolution, geology-guided variation (GGV), adaptive reference vectors
  (ARV), adaptive resource allocation (ARA) and generalised Pareto dominance
  (GPO).
- `mocesmo_tp/optimizer.py` -- NSGA-II, NSGA-III, MOEA/D and weighted-sum
  baselines.
- `mocesmo_tp/metrics.py` -- IGD+, hypervolume and Spread on normalised
  objectives.
- `mocesmo_tp/run_*.py` -- drivers for the 12-seed fair comparison, pooled
  Wilcoxon tests, economic sensitivity, Spread disclosure and cross-region
  transfer reported in the manuscript.
- `mocesmo_tp/run_prospectivity_noise.py` -- driver for the prospectivity-error
  sensitivity experiment (10% and 20% multiplicative Gaussian noise on the
  decision probability `p_decision`, Table 9 of the manuscript).
- `mocesmo_tp/synthetic_test.py` -- a self-contained smoke test that needs no
  external data.
- `synthetic_test.py` -- top-level quick-test entry point.
- `LICENSE`, `requirements.txt`, `README.md`.

## Relationship to the data-reconstruction package

This repository **does not rebuild the study-area data**. The analysis
instances (`.npz` files with fields `coords`, `p_i`, `sigma_i`, `p_decision`,
`v_i`, `c_i`, `e_i`, labels and camp splits) are reconstructed exactly from the
cached raw observations by the accompanying **data-reconstruction package**,
which contains its own raw data, code and a reviewer-facing README. That
package is distributed separately because of its size. The experiment drivers
here read those `.npz` files from an `instances/` directory and write results
to `results/`. Both directories can be relocated with the `INSTANCES_DIR` and
`RESULTS_DIR` environment variables; the single-instance fair-comparison
driver also accepts `INSTANCE_NPZ` and `RESULTS_OUT`.

Together, the two packages allow an independent reviewer to (i) rebuild the
exact instances used in the paper from the raw observations, and (ii) rerun the
reported algorithms and indicators on those instances.

## Installation

```bash
python -m pip install -r requirements.txt
```

Requirements: Python 3.9+, NumPy, SciPy, scikit-learn and pymoo. The
experiment drivers also use `scipy.stats.wilcoxon`.

## Quick start -- synthetic smoke test

Run either of the following equivalent commands from the repository root:

```bash
python synthetic_test.py
```

or

```bash
python -m mocesmo_tp.synthetic_test
```

This generated-data test verifies module loading, the five-objective problem,
all three baselines, the proposed optimiser, exact evaluation-budget accounting
and finite IGD+/HV/Spread values. It requires no downloaded data.

A second test checks reproducibility of the seeded baselines:

```bash
python -m mocesmo_tp.reproducibility_test
```

It runs each baseline twice with the same seed and asserts bitwise-identical
results; it likewise requires no downloaded data.

## Reproducing the reported comparison

1. Obtain the data-reconstruction package and run its `build_instances.py` to
   produce `malartic_instance.npz`, `rouyn_instance.npz` and
   `sturgeon_instance.npz`; place them in `instances/`.
2. Run the drivers from the repository root, for example:

   ```bash
   python -m mocesmo_tp.run_corrected_comparison
   python -m mocesmo_tp.run_corrected_pooled
   python -m mocesmo_tp.run_corrected_economic
   python -m mocesmo_tp.run_corrected_spread
   python -m mocesmo_tp.run_prospectivity_noise
   ```

   Outputs are JSON whose field names match the tables and figures in the
   manuscript. Method labels are `MO-CESMO-TP`, the five `-GGV/-ARA/-Coop/-ARV`
   ablations, `Full+GPO` (the GPO-enabled variant) and the three baselines.

All algorithms receive the same number of objective evaluations; the drivers
assert budget equality and raise if it is violated. The reference front is the
non-dominated subset of the union of all solutions from all methods and seeds.

## End-to-end reproduction from the two flat Zenodo records

Download the 25 data files into one folder (for example `data_pkg/`) and the
20 code files into another folder (for example `code_pkg/`), then run:

```bash
python -m pip install -r data_pkg/requirements.txt -r code_pkg/requirements.txt
cd data_pkg && python build_instances.py && cd ..
INSTANCES_DIR="$PWD/data_pkg/outputs" RESULTS_DIR="$PWD/code_pkg/results" \
  python code_pkg/run_corrected_comparison.py
```

The instance builder writes `malartic_instance.npz`, `rouyn_instance.npz` and
`sturgeon_instance.npz` into `data_pkg/outputs/`. Substitute any other
`run_*.py` driver in the last command as needed. On Windows, set the two paths
with `$env:INSTANCES_DIR` and `$env:RESULTS_DIR` in PowerShell instead.

## Permanent archive

A permanent archival copy with a DOI is available at
https://doi.org/10.5281/zenodo.25550433 ; the data-reconstruction package is at
https://doi.org/10.5281/zenodo.25550495 .

## Licence

MIT -- see `LICENSE`.

## Citation

Please cite the accompanying manuscript and the underlying data sources listed
in its reference section.
