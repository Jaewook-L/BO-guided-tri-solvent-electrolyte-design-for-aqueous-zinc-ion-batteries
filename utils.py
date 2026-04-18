"""
utils.py
--------
Shared utilities: GP construction, grid generation, CE ↔ y conversion.
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern


# ---------------------------------------------------------------------------
# 변환 함수
# ---------------------------------------------------------------------------

def ce_to_y(ces: np.ndarray) -> np.ndarray:
    """Coulombic Efficiency (%) → negative log scale for GP training."""
    return -np.log10(1.0 / (1.0 - ces / 100.0))


def y_to_ce(y: np.ndarray) -> np.ndarray:
    """GP prediction value → CE (%) inverse transform."""
    return (10.0 ** (-y) - 1.0) * 100.0 * -1.0


# ---------------------------------------------------------------------------
# 그리드 생성
# ---------------------------------------------------------------------------

def make_grid(space: list[tuple[float, float]], n_grid: int = 50) -> np.ndarray:
    """
    Uniform grid over a 2D search space.

    Parameters
    ----------
    space   : [(x1_min, x1_max), (x2_min, x2_max)]
    n_grid  : number of grid points per axis

    Returns
    -------
    X_grid : (n_grid^2, 2) array
    """
    x1 = np.linspace(space[0][0], space[0][1], n_grid)
    x2 = np.linspace(space[1][0], space[1][1], n_grid)
    xx1, xx2 = np.meshgrid(x1, x2)
    return np.vstack([xx1.ravel(), xx2.ravel()]).T


# ---------------------------------------------------------------------------
# GP 생성
# ---------------------------------------------------------------------------

def make_gp(
    alpha: float = 1e-6,
    n_restarts: int = 5,
    length_scale_bounds: tuple = (1e-3, 1e3),
) -> GaussianProcessRegressor:
    """
    Construct a GP regressor with a Matern(nu=2.5) kernel.

    Parameters
    ----------
    alpha               : GP noise term
    n_restarts          : number of restarts for hyperparameter optimisation
    length_scale_bounds : search bounds for Matern length scale

    Returns
    -------
    Unfitted GaussianProcessRegressor instance
    """
    kernel = C(1.0, (1e-3, 1e3)) * Matern(
        nu=2.5, length_scale_bounds=length_scale_bounds
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=alpha,
        normalize_y=False,
        n_restarts_optimizer=n_restarts,
    )


# ---------------------------------------------------------------------------
# PlotWrapper
# ---------------------------------------------------------------------------

class PlotWrapper:
    """Bundles a fitted GP and its observations for use by plotting functions."""

    def __init__(self, X_obs: np.ndarray, y_obs: np.ndarray, gp: GaussianProcessRegressor):
        self.Xi = X_obs.tolist()
        self.yi = y_obs.tolist()
        self.model = gp
