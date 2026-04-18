"""
plotting.py
-----------
All visualisation functions: contourf, mean-only surrogate, expected outputs.
"""

from __future__ import annotations

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from skopt.acquisition import gaussian_ei, gaussian_lcb


# ---------------------------------------------------------------------------
# Colour palette (shared across plots)
# ---------------------------------------------------------------------------
INFO_COLORS: dict[str, str] = {
    "Initial":  "black",
    "EI":       "#3a54a4",
    "LCB_low":  "#ec2426",
    "LCB_high": "#724d86",
    "Greedy":   "#6bbe45",
}


# ---------------------------------------------------------------------------
# 1. Per-round 4-panel contourf (Mean / Std / EI acq / LCB acq)
# ---------------------------------------------------------------------------

def plot_bo_4panel(
    names: list[str],
    opt,
    space: list[tuple[float, float]],
    trajectory: list,
    next_points=None,
    resolution: int = 100,
    ro: int = 0,
    kap: float = 1.96,
) -> None:
    """
    Save Mean(LCE), Std, EI acquisition, and LCB acquisition as a 2×2 subplot.

    Parameters
    ----------
    names       : [s1, s2] solvent names
    opt         : PlotWrapper instance
    space       : search space
    trajectory  : list of best-point positions
    next_points : next suggested points (optional)
    resolution  : grid resolution
    ro          : round index (used in filename and title)
    kap         : LCB kappa value
    """
    s1, s2 = names
    X_obs = np.array(opt.Xi)
    y_obs = np.array(opt.yi)

    x1 = np.linspace(space[0][0], space[0][1], resolution)
    x2 = np.linspace(space[1][0], space[1][1], resolution)
    xx1, xx2 = np.meshgrid(x1, x2)
    X_grid = np.vstack([xx1.ravel(), xx2.ravel()]).T

    model = opt.model
    y_mean, y_std = model.predict(X_grid, return_std=True)
    y_mean = y_mean.reshape(xx1.shape)
    y_std  = y_std.reshape(xx1.shape)

    acq_ei  = gaussian_ei(X_grid, model, np.min(y_obs)).reshape(xx1.shape)
    acq_lcb = -gaussian_lcb(X_grid, model, kappa=kap).reshape(xx1.shape)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    axs = axs.flatten()

    panels = [
        (-y_mean, "Mean (LCE)"),
        (y_std,   "Standard Deviation"),
        (acq_ei,  "Acquisition (EI)"),
        (acq_lcb, "Acquisition (LCB)"),
    ]

    for ax, (Z, title) in zip(axs, panels):
        cs = ax.contourf(xx1, xx2, Z, levels=30, cmap="Greys")
        fig.colorbar(cs, ax=ax)
        ax.scatter(*X_obs.T, c="red", s=20, label="Observed")

        if next_points is not None:
            pts = np.array(next_points)
            ax.scatter(*pts.T, c="blue", s=40, marker="o", label="Next Suggested")

        if trajectory:
            ax.plot(*np.array(trajectory).T, c="cyan", marker="x",
                    linestyle="--", label="Best Trajectory")

        ax.set_xlabel("Water Ratio")
        ax.set_ylabel("S1/S1+S2")
        ax.set_title(title)
        ax.legend()
        ax.set_xlim([0.38, 0.92])
        ax.set_ylim([-0.02, 1.02])

    fig.suptitle(f"{s1}/{s2} Round {ro} Results", fontsize=18)
    plt.tight_layout()
    plt.savefig(f"{s1}_{s2}_Round {ro}_EI_LCB.jpg", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Per-round Mean(LCE) single-panel contourf
# ---------------------------------------------------------------------------

def plot_bo_contour_round(
    nset: int,
    names: list[str],
    wrapper,
    space: list[tuple[float, float]],
    trajectory: list,
    next_points=None,
    resolution: int = 100,
    ro: int = 0,
    kap: float = 1.96,
) -> None:
    """
    Save a single GP mean(LCE) contourf after each BO round.

    Parameters
    ----------
    nset        : experiment set index
    names       : [s1, s2]
    wrapper     : PlotWrapper
    space       : search space
    trajectory  : list of best-point positions
    next_points : experiment points to be added in the next round (optional)
    resolution  : grid resolution
    ro          : round index
    kap         : unused; kept for signature compatibility
    """
    s1, s2 = names
    X_obs = np.array(wrapper.Xi)

    x1 = np.linspace(space[0][0], space[0][1], resolution)
    x2 = np.linspace(space[1][0], space[1][1], resolution)
    xx1, xx2 = np.meshgrid(x1, x2)
    X_grid = np.vstack([xx1.ravel(), xx2.ravel()]).T

    y_mean, _ = wrapper.model.predict(X_grid, return_std=True)
    y_mean = y_mean.reshape(xx1.shape)

    fig, ax = plt.subplots(figsize=(6, 5))

    cs = ax.contourf(
        xx1, xx2, -y_mean,
        levels=np.linspace(1.2, 2.5, 30),
        vmin=1.2, vmax=2.5,
        cmap="Greys",
    )
    cbar = fig.colorbar(cs, ticks=np.arange(1.2, 2.6, 0.2))
    cbar.set_label("LCE")

    ax.scatter(*X_obs.T, c="red", s=30, label="Observed")

    if next_points is not None:
        pts = np.array(next_points)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        ax.scatter(pts[:, 0], pts[:, 1], c="blue", s=30, marker="o", label="Next Suggested")

    ax.set_xlabel("Water Ratio")
    ax.set_ylabel("S1/S1+S2")
    ax.set_title(f"{s1}/{s2} Round {ro} Mean (LCE)")
    ax.set_xlim([0.38, 0.92])
    ax.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    plt.savefig(f"Set_{nset}_{s1}_{s2}_Round_{ro}_mean.jpg", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Final surrogate model (with colour-coded observation points)
# ---------------------------------------------------------------------------

def plot_final_surrogate(
    names: list[str],
    opt,
    space: list[tuple[float, float]],
    infos: list[str],
    resolution: int = 100,
) -> None:
    """
    Save the final GP surrogate after all rounds are complete.

    Parameters
    ----------
    names      : [s1, s2]
    opt        : PlotWrapper
    space      : search space
    infos      : acquisition-function labels for observations beyond the initial 4
    resolution : grid resolution
    """
    s1, s2 = names

    flat_labels = ["Initial"] * 4 + infos
    print("Labels:", flat_labels)

    Xi = np.array(opt.Xi)
    X_obs = np.vstack([Xi[:4], Xi[-(len(flat_labels) - 4):]])

    x1 = np.linspace(space[0][0], space[0][1], resolution)
    x2 = np.linspace(space[1][0], space[1][1], resolution)
    xx1, xx2 = np.meshgrid(x1, x2)
    X_grid = np.vstack([xx1.ravel(), xx2.ravel()]).T

    y_mean = opt.model.predict(X_grid)
    print(f"  Min: {y_mean.min():.2f}  Max: {y_mean.max():.2f}")
    y_mean = y_mean.reshape(xx1.shape)

    levels = np.linspace(1.2, 2.5, 30)
    fig, ax = plt.subplots(figsize=(10, 8))

    cs = ax.contourf(xx1, xx2, -y_mean, levels=levels, cmap="Greys")
    ax.grid(False)

    cbar = fig.colorbar(cs, ticks=[1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4])
    cbar.set_label("LCE", fontsize=25)
    cbar.ax.tick_params(labelsize=22)

    colors_list = [INFO_COLORS.get(lbl, "gray") for lbl in flat_labels]
    indices = np.arange(len(X_obs))[::-1]

    ax.scatter(
        X_obs[indices, 0], X_obs[indices, 1],
        c=np.array(colors_list)[indices],
        s=100, marker="o", zorder=5,
    )

    ax.set_xlabel(
        r"$x_1 \left(\dfrac{V_{\mathrm{H_2O}}}{V_{\mathrm{H_2O}} + V_{\mathrm{S1}} + V_{\mathrm{S2}}}\right)$",
        fontsize=28,
    )
    ax.set_ylabel(
        r"$x_2 \left(\dfrac{V_{\mathrm{S_1}}}{V_{\mathrm{S1}} + V_{\mathrm{S2}}}\right)$",
        fontsize=28,
    )
    ax.set_xlim(0.38, 0.92)
    ax.set_ylim(-0.02, 1.02)
    ax.tick_params(axis="both", which="major", labelsize=25)

    plt.tight_layout()
    plt.savefig(f"{s1}_{s2}_final_surrogate_model.jpg", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Predicted output bar chart (Predicted LCE + Uncertainty)
# ---------------------------------------------------------------------------

def _filter_mu_std_priority(
    mus: list[float],
    stds: list[float],
    infos: list[str],
    tol: float = 1e-3,
) -> list[tuple[float, float, str]]:
    """Remove duplicate predictions; keep one per group by priority (Greedy > EI > LCB)."""
    points = list(zip(mus, stds, infos))
    n = len(points)
    keep_flags = [True] * n

    visited: set[int] = set()
    groups: list[list[int]] = []

    for i in range(n):
        if i in visited:
            continue
        group = [i]
        for j in range(i + 1, n):
            if (abs(points[i][0] - points[j][0]) < tol
                    and abs(points[i][1] - points[j][1]) < tol):
                group.append(j)
        for g in group:
            visited.add(g)
        groups.append(group)

    priority = ["Greedy", "EI", "LCB"]

    for group in groups:
        if len(group) <= 1:
            continue
        info_list = [points[i][2] for i in group]
        unique = set(info_list)

        if len(unique) == 1:
            for idx in group[1:]:
                keep_flags[idx] = False
        else:
            chosen = next((p for p in priority if p in unique), None)
            for idx in group:
                if points[idx][2] != chosen:
                    keep_flags[idx] = False

    return [p for p, keep in zip(points, keep_flags) if keep]


def plot_expected_outputs(
    s1: str,
    s2: str,
    next_mus: list[list[float]],
    next_stds: list[list[float]],
    next_infos: list[list[str]],
) -> None:
    """
    Plot predicted LCE (bars) and uncertainty (scatter) for each round in one figure.

    Parameters
    ----------
    s1, s2      : solvent names (used in the output filename)
    next_mus    : per-round predicted means
    next_stds   : per-round predicted standard deviations
    next_infos  : per-round acquisition function labels
    """
    bar_colors = {
        "Initial":  "black",
        "EI":       "#ec2426",
        "LCB_low":  "#3a54a4",
        "LCB_high": "#724d86",
        "Greedy":   "#6bbe45",
    }
    bar_width = 0.35
    plt.rcParams["font.family"] = "Tahoma"

    fig, ax1 = plt.subplots(figsize=(10, 8))
    ax2 = ax1.twinx()

    x_base = 0
    tick_positions: list[float] = []
    tick_labels: list[str] = []
    used_mu: set[str] = set()
    used_std: set[str] = set()

    for round_idx, (mus, stds, infos) in enumerate(
        zip(next_mus[:-1], next_stds[:-1], next_infos[:-1]), start=1
    ):
        filtered = _filter_mu_std_priority(mus, stds, infos, tol=1e-3)
        filtered.sort(key=lambda x: (x[2], -x[0]))

        indices = np.arange(len(filtered)) + x_base

        for x, (mu, std, info) in zip(indices, filtered):
            label_mu = f"Predicted LCE ({info})" if info not in used_mu else None
            ax1.bar(x, mu, width=bar_width,
                    color=bar_colors.get(info, "gray"),
                    label=label_mu, alpha=0.4, hatch="//")
            used_mu.add(info)

            label_std = f"Uncertainty ({info})" if info not in used_std else None
            ax2.scatter(x, std, s=150,
                        color=bar_colors.get(info, "gray"),
                        marker="x", label=label_std, linewidth=2)
            used_std.add(info)

        tick_positions.append(float(indices.mean()) + bar_width / 2)
        tick_labels.append(f"Round {round_idx - 1}")
        x_base += len(filtered) + 1

    ax1.set_ylabel("Predicted LCE", fontsize=28)
    ax2.set_ylabel("Uncertainty (Std Dev)", fontsize=28, color="gray")

    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels(tick_labels, fontsize=22)
    ax1.set_ylim(1.6, 2.4)
    ax2.set_ylim(0, 1.6)

    ax1.grid(axis="y", linestyle="--")
    ax1.grid(axis="x", linestyle="")
    ax2.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    combined = dict(zip(l1 + l2, h1 + h2))
    ax1.legend(combined.values(), combined.keys(), loc="best", ncol=2, fontsize=18)

    ax1.tick_params(axis="y", labelsize=25)
    ax2.tick_params(axis="y", labelsize=25, colors="gray")

    plt.tight_layout()
    plt.savefig(f"{s1}_{s2}_expected_outputs.jpg", dpi=300)
    plt.close(fig)
