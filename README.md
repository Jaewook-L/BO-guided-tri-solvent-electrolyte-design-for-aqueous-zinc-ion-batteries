NOTE: For access to the experimental data itself, please contact Jang Wook Choi at jangwookchoi@snu.ac.kr.

The code in this repository shows codes used for paper 'Extended active learning-guided design of multi-component electrolyte with opposing co-solvent properties' by S. H. Jeong, J. Lee, J. Byun et al. You can also find more details about the data.

# Extended Active Learning Framework

Extended Active Learning-guided framework for aqueous zinc-ion battery (AZIB) co-solvent screening, as described in:

> **"Extended active learning-guided design of multi-component electrolyte with opposing co-solvent properties"**

The repository contains two independent tools:

| Tool | Script | Purpose |
|------|--------|---------|
| **Clustering** | `clustering.py` | Group solvent candidates by physicochemical properties (DN, AN, ε_r) to select a diverse screening set |
| **BO** | `main.py` | Run Gaussian-Process Bayesian Optimisation over a binary co-solvent composition space to maximise Coulombic Efficiency |

---

## File structure

```
├── __init__.py        # package public API
├── clustering.py      # K-means clustering + CLI
├── bo_engine.py       # BO core loop
├── plotting.py        # all visualisation functions
├── utils.py           # GP construction, grid, CE ↔ y conversion
├── experiments.py     # per-solvent-pair data and settings
├── main.py            # BO CLI entry point
└── requirements.txt   # dependencies
```

---

## Installation

```bash
pip install -r requirements.txt
```

Python 3.9+ is recommended.

---

## Part 1 — Solvent clustering

Use this if you have a CSV of solvent physicochemical properties and want to cluster them before selecting candidates for experiments.

### Input data format

Prepare a CSV file with at least the following columns:

| Column | Description |
|--------|-------------|
| `Name` | Unique solvent identifier |
| `DN`   | Donor number |
| `AN`   | Acceptor number |
| `εr`   | Relative permittivity (dielectric constant) |

Additional numeric columns are included in the correlation heatmap but are not used for clustering unless specified with `--features`.

### Running the clustering

```bash
# Basic: cluster all solvents on DN, AN, εr into 3 groups
python -m azib_bo.clustering --data solvents.csv

# Custom number of clusters
python -m azib_bo.clustering --data solvents.csv --k 4

# Keep all solvents (no filtering)
python -m azib_bo.clustering --data solvents.csv --no-filter

# Exclude specific solvents and save results to a folder
python -m azib_bo.clustering --data solvents.csv --drop THF DMC H2O --outdir ./cluster_results

# Skip the elbow plot and correlation heatmap
python -m azib_bo.clustering --data solvents.csv --no-elbow --no-corr
```

### Outputs

| File | Description |
|------|-------------|
| `correlation_heatmap.jpg` | Pearson correlation matrix of all numeric properties |
| `elbow_plot.jpg` | WCSS and minimum cluster size vs. *k* |
| `clustering_3d.jpg` | 3D scatter with shadow projections (DN / AN / ε_r) |
| `cluster_assignments.csv` | Full dataframe with 1-based cluster labels |

### CLI reference

```
--data PATH       Path to solvent property CSV (required)
--features F ...  Feature columns for clustering, exactly 3 (default: DN AN εr)
--k INT           Number of clusters (default: 3)
--drop NAME ...   Solvent names to exclude; omit to use built-in exclusion list
--no-filter       Disable filtering entirely
--no-elbow        Skip elbow plot
--no-corr         Skip correlation heatmap
--outdir PATH     Output directory (default: current directory)
--name-col STR    Column name for solvent identifiers (default: Name)
```

---

## Part 2 — Bayesian Optimisation

Use this if you have experimental Coulombic Efficiency (CE) measurements for binary co-solvent mixtures and want BO to suggest the next compositions to test.

### How the BO works

Each experiment is defined by a **binary co-solvent system** (S1 + S2 in water). The two-dimensional search space is:

- **x₁** — water volume fraction
- **x₂** — S1 / (S1 + S2) volume fraction

A Gaussian Process (Matern-2.5 kernel) is fitted to the observed CE values after each round. The acquisition strategy is:

| Round | Strategy |
|-------|----------|
| 0, 1  | 2× EI + 2× LCB (κ = 10 and 50) |
| 2+    | 2× EI + 1× Greedy (GP mean minimum) |

### Running the built-in experiments

```bash
# Run all 8 published experiments
python -m azib_bo.main

# Run specific experiment sets (by nset index)
python -m azib_bo.main --sets 1 2

# Skip per-round contourf plots (faster; saves only final surrogate)
python -m azib_bo.main --no-plot

# Save results to a custom directory
python -m azib_bo.main --outdir ./results
```

### Adding your own experiment

Edit `experiments.py` and append a new entry to the `EXPERIMENTS` list:

```python
{
    "nset": 9,                          # unique index
    "names": ["SolventA", "SolventB"],  # names used in plot titles and filenames
    "space": [(0.4, 0.9), (0.0, 1.0)], # search space [(x1_min, x1_max), (x2_min, x2_max)]
    "max_round": 3,                     # number of BO rounds
    "min_dist": 0.2,                    # minimum distance between EI candidates
    "X_obs": np.array([                 # initial 4-corner observations (n_init × 2)
        [0.4, 0.1], [0.4, 0.9], [0.9, 0.1], [0.9, 0.9]
    ]),
    "CEs": np.array([98.0, 98.5, 97.5, 97.0]),  # initial CE measurements (%)
    "points_per_round": [0, 4, 8, 11],  # cumulative observation count up to each round
    "X_next": np.array([...]),          # compositions measured in subsequent rounds
    "CE_nexts": np.array([...]),        # corresponding CE measurements (%)
    "real_infos": ["EI"]*2 + ["LCB_low"]*1 + ["LCB_high"]*1 + ...,  # acquisition labels
}
```

`points_per_round[ro]` is the cumulative number of `X_next` rows that have been added *before* round `ro`. For example, `[0, 4, 8]` means:
- Round 0 starts with only the initial 4 points.
- Round 1 adds `X_next[0:4]`.
- Round 2 adds `X_next[4:8]`.

### Experiment list (published data)

| nset | Solvent pair | Rounds |
|------|-------------|--------|
| 1 | DMSO / DMF | 3 |
| 2 | DMSO / PEG200 | 6 |
| 3 | DMSO / EC | 3 |
| 4 | DMF / PEG200 | 6 |
| 5 | DMF / EC | 3 |
| 6 | EC / PEG200 | 3 |
| 7 | DMSO / Glycerol | 6 |
| 8 | Glycerol / TEP | 6 |

### BO output files

| File | Description |
|------|-------------|
| `Set_{nset}_{S1}_{S2}_Round_{ro}_mean.jpg` | Per-round GP mean contourf |
| `{S1}_{S2}_final_surrogate_model.jpg` | Final surrogate with colour-coded observations |
| `Fig 2a.jpg` | Best LCE comparison across mono-/bi-/tri-solvent systems |

---

## Dependencies

```
numpy>=1.24
scipy>=1.10
scikit-learn>=1.3
scikit-optimize>=0.9
matplotlib>=3.7
seaborn>=0.12
pandas>=2.0
```

Install with:

```bash
pip install -r requirements.txt
```

---

## Citation

If you use this code, please cite the associated paper (details to be updated upon publication).
