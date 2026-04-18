"""
bo_engine.py
------------
Core Bayesian Optimisation loop.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.gaussian_process import GaussianProcessRegressor
from skopt.acquisition import gaussian_ei, gaussian_lcb

from .utils import PlotWrapper
from .plotting import plot_bo_contour_round


def bo_run(
    nset: int,
    names: list[str],
    space: list[tuple[float, float]],
    max_round: int,
    min_dist: float,
    points_per_round: list[int],
    X_obs: np.ndarray,
    y_obs: np.ndarray,
    gp: GaussianProcessRegressor,
    X_grid: np.ndarray,
    kappas: list[float] = None,
    X_next: np.ndarray = None,
    y_next: np.ndarray = None,
    plot: bool = True,
) -> tuple[list, list, list, PlotWrapper, list]:
    """
    Main Bayesian Optimisation loop.

    Parameters
    ----------
    nset             : experiment set index (used in output filenames)
    names            : solvent name pair [s1, s2]
    space            : search space [(x1_min, x1_max), (x2_min, x2_max)]
    max_round        : number of BO rounds
    min_dist         : minimum distance between EI candidates (prevents duplicates)
    points_per_round : cumulative count of additional observations up to each round
    X_obs            : initial observation inputs (n_init, 2)
    y_obs            : initial observation outputs (n_init,)
    gp               : unfitted GaussianProcessRegressor instance
    X_grid           : search-space grid (n_grid^2, 2)
    kappas           : kappa values for LCB acquisition (default: [10, 50])
    X_next           : additional observation inputs from real experiments
    y_next           : additional observation outputs from real experiments
    plot             : if True, save a contourf plot after each round

    Returns
    -------
    next_mus   : per-round predicted means (LCE scale, sign-flipped)
    next_stds  : per-round predicted standard deviations
    next_infos : per-round acquisition function labels
    wrapper    : PlotWrapper from the final round (fitted GP + observations)
    space      : input space passed through for pipeline compatibility
    """
    if kappas is None:
        kappas = [10, 50]
    if X_next is None:
        X_next = np.empty((0, X_obs.shape[1]))
    if y_next is None:
        y_next = np.array([])

    # track the best observed point
    init_best_idx = int(np.argmin(y_obs))
    trajectory = [X_obs[init_best_idx]]
    best_value = -float(y_obs[init_best_idx])

    next_mus: list[np.ndarray] = []
    next_stds: list[np.ndarray] = []
    infos_all: list[list[str]] = []

    wrapper = None  # initialised here so it is accessible after the loop

    for ro in range(max_round):
        print(f"\n=== Round {ro} ===")

        # ------------------------------------------------------------------
        # Update observations
        # ------------------------------------------------------------------
        n_add = points_per_round[ro]
        if n_add > 0:
            X_obs = np.vstack([X_obs, X_next[:n_add]])
            y_obs = np.concatenate([y_obs, y_next[:n_add]])

        # ------------------------------------------------------------------
        # Fit GP
        # ------------------------------------------------------------------
        gp.fit(X_obs, y_obs)

        # ------------------------------------------------------------------
        # Candidate selection: EI (always) + LCB (early rounds) or Greedy (later)
        # ------------------------------------------------------------------
        ei_vals = gaussian_ei(X_grid, gp, np.min(y_obs))
        ei_sorted = np.argsort(ei_vals)[::-1]

        sel_ei: list[np.ndarray] = []
        for idx in ei_sorted:
            cand = X_grid[idx]
            if not sel_ei or np.all(cdist([cand], sel_ei) >= min_dist):
                sel_ei.append(cand)
            if len(sel_ei) == 2:
                break

        sel_lcb: list[np.ndarray] = []
        sel_gr: list[np.ndarray] = []

        if ro <= 1:
            for k in kappas:
                vals = -gaussian_lcb(X_grid, gp, kappa=k)
                sel_lcb.append(X_grid[np.argmax(vals)])
        else:
            mu_all, _ = gp.predict(X_grid, return_std=True)
            sel_gr.append(X_grid[int(np.argmin(mu_all))])

        # ------------------------------------------------------------------
        # Print candidate predictions
        # ------------------------------------------------------------------
        info = ["EI"] * len(sel_ei) + ["LCB"] * len(sel_lcb) + ["Greedy"] * len(sel_gr)
        next_pts = sel_ei + sel_lcb + sel_gr
        next_mu, next_std = gp.predict(np.array(next_pts), return_std=True)

        print("  Next pts :", [[round(v, 3) for v in p.tolist()] for p in next_pts])
        print("  Pred μ   :", np.round(-next_mu, 3).tolist())
        print("  Pred CE  :", np.round((10 ** (np.round(-next_mu, 3) * -1) - 1) * 100 * -1, 2).tolist())
        print("  Pred std :", np.round(next_std, 3).tolist())

        # global best over the full grid
        mu_all, _ = gp.predict(X_grid, return_std=True)
        best_idx_all = int(np.argmin(mu_all))
        print(
            f"  >>> Best over full space: {-mu_all[best_idx_all]:.4f}"
            f" at {X_grid[best_idx_all].tolist()}"
        )

        # update trajectory if a better point is found
        best_local_mu = float(np.min(next_mu))
        if -best_local_mu > best_value:
            trajectory.append(next_pts[int(np.argmin(next_mu))])
            best_value = -best_local_mu

        # ------------------------------------------------------------------
        # PlotWrapper is created every round regardless of whether we plot
        # ------------------------------------------------------------------
        wrapper = PlotWrapper(X_obs, y_obs, gp)

        # ------------------------------------------------------------------
        # Per-round contourf visualisation
        # ------------------------------------------------------------------
        if plot:
            # pass the real experiment points added in the next round as markers
            next_obs_slice = X_next[points_per_round[ro]: points_per_round[ro + 1]] \
                if ro + 1 < len(points_per_round) else None

            plot_bo_contour_round(
                nset=nset,
                names=names,
                wrapper=wrapper,
                space=space,
                trajectory=trajectory,
                next_points=next_obs_slice,
                ro=ro,
                kap=50,
            )

        next_mus.append(next_mu)
        next_stds.append(next_std)
        infos_all.append(info)

    # The mean-only plot for the final round is handled by the caller
    # because max_round varies per experiment.

    # Convert mu back to positive LCE scale before returning
    next_mus_out = [[-x for x in arr.tolist()] for arr in next_mus]
    next_stds_out = [arr.tolist() for arr in next_stds]

    return next_mus_out, next_stds_out, infos_all, wrapper, space
