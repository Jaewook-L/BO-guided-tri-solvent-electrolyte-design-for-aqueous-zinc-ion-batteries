"""
main.py
-------
Entry point for the AZIB BO Framework.
Runs all experiments sequentially and saves output figures.

Usage
-----
    python main.py                    # run all experiments
    python main.py --sets 1 2 3       # run specific experiment set(s)
    python main.py --no-plot          # skip per-round contourf plots
    python main.py --outdir ./results # specify output directory
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
matplotlib.use("Agg")  # headless rendering for servers without a display

from azib_bo import (
    EXPERIMENTS,
    bo_run,
    ce_to_y,
    make_gp,
    make_grid,
    plot_final_surrogate,
)


# ---------------------------------------------------------------------------
# Global seaborn style
# ---------------------------------------------------------------------------
sns.set_context("notebook")
sns.set_style("whitegrid")


# ---------------------------------------------------------------------------
# Single experiment runner
# ---------------------------------------------------------------------------

def run_experiment(cfg: dict, plot: bool = True, outdir: Path = Path(".")) -> None:
    """
    Run one experiment configuration and save the output figures.

    Parameters
    ----------
    cfg     : one element of experiments.EXPERIMENTS
    plot    : if True, save per-round contourf plots
    outdir  : directory for output figures
    """
    os.chdir(outdir)  # figures are saved relative to outdir

    names           = cfg["names"]
    space           = cfg["space"]
    nset            = cfg["nset"]
    max_round       = cfg["max_round"]
    min_dist        = cfg["min_dist"]
    points_per_round = cfg["points_per_round"]
    real_infos      = cfg["real_infos"]

    X_obs  = cfg["X_obs"].copy()
    y_obs  = ce_to_y(cfg["CEs"].copy())
    X_next = cfg["X_next"].copy()
    y_next = ce_to_y(cfg["CE_nexts"].copy())

    X_grid = make_grid(space, n_grid=50)
    gp     = make_gp()

    print(f"\n{'='*60}")
    print(f"  Experiment: {names[0]} / {names[1]}  (set {nset})")
    print(f"{'='*60}")

    next_mus, next_stds, next_infos, wrapper, space_out = bo_run(
        nset=nset,
        names=names,
        space=space,
        max_round=max_round,
        min_dist=min_dist,
        points_per_round=points_per_round,
        X_obs=X_obs,
        y_obs=y_obs,
        gp=gp,
        X_grid=X_grid,
        X_next=X_next,
        y_next=y_next,
        plot=plot,
    )

    # final surrogate model figure
    plot_final_surrogate(names, wrapper, space_out, real_infos)

    print(f"  ✓ Done: {names[0]}/{names[1]}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="AZIB Bayesian Optimisation Framework"
    )
    parser.add_argument(
        "--sets", nargs="+", type=int, default=None,
        help="Experiment set numbers (nset) to run. Runs all if omitted."
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Skip per-round contourf plots (saves only the final surrogate)."
    )
    parser.add_argument(
        "--outdir", type=str, default="bo_results",
        help="Output directory for figures (default: ./bo_results)."
    )
    args = parser.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    selected_sets = set(args.sets) if args.sets else None
    do_plot = not args.no_plot

    experiments = [
        cfg for cfg in EXPERIMENTS
        if selected_sets is None or cfg["nset"] in selected_sets
    ]

    if not experiments:
        print("No experiments selected. Check your --sets values.")
        return

    for cfg in experiments:
        run_experiment(cfg, plot=do_plot, outdir=outdir)

    print(f"\nAll experiments complete. Results in: {outdir}")


if __name__ == "__main__":
    main()
