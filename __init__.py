"""
azib_bo
=======
Bayesian Optimisation framework for AZIB solvent screening.
"""

from .bo_engine import bo_run
from .clustering import (
    load_data,
    filter_solvents,
    plot_correlation_heatmap,
    plot_elbow,
    cluster_and_plot_3d,
    save_cluster_assignments,
)
from .plotting import (
    plot_bo_4panel,
    plot_bo_contour_round,
    plot_expected_outputs,
    plot_final_surrogate,
)
from .utils import ce_to_y, y_to_ce, make_grid, make_gp, PlotWrapper
from .experiments import EXPERIMENTS

__all__ = [
    "bo_run",
    "load_data",
    "filter_solvents",
    "plot_correlation_heatmap",
    "plot_elbow",
    "cluster_and_plot_3d",
    "save_cluster_assignments",
    "plot_bo_4panel",
    "plot_bo_contour_round",
    "plot_expected_outputs",
    "plot_final_surrogate",
    "ce_to_y",
    "y_to_ce",
    "make_grid",
    "make_gp",
    "PlotWrapper",
    "EXPERIMENTS",
]
