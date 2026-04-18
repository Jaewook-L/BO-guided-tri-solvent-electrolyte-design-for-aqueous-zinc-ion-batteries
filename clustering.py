"""
clustering.py
-------------
K-means clustering of solvent candidates based on physicochemical properties
(Donor Number, Acceptor Number, dielectric constant).

Usage
-----
    python -m azib_bo.clustering --data solvents.csv
    python -m azib_bo.clustering --data solvents.csv --k 3 --features DN AN er
    python -m azib_bo.clustering --data solvents.csv --drop THF DMC --outdir ./results
    python -m azib_bo.clustering --data solvents.csv --no-elbow --no-3d
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
matplotlib.use("Agg")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(csv_path: str | Path, name_col: str = "Name") -> pd.DataFrame:
    """Load solvent property CSV and remove duplicate entries by name."""
    df = pd.read_csv(csv_path)
    if name_col in df.columns:
        df = df.drop_duplicates(subset=[name_col], keep="first")
    return df


def filter_solvents(df: pd.DataFrame, drop_list: list[str], name_col: str = "Name") -> pd.DataFrame:
    """Remove solvents in drop_list from the dataframe."""
    if not drop_list or name_col not in df.columns:
        return df
    return df[~df[name_col].isin(drop_list)].copy()


# ---------------------------------------------------------------------------
# Correlation heatmap
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(
    df: pd.DataFrame,
    exclude_cols: list[str] | None = None,
    outdir: Path = Path("."),
    filename: str = "correlation_heatmap.jpg",
) -> None:
    """
    Pearson correlation heatmap for numeric columns.

    Parameters
    ----------
    df           : input dataframe
    exclude_cols : numeric columns to exclude before computing correlation
    outdir       : output directory
    filename     : output filename
    """
    df_num = df.select_dtypes(include=["number"])
    if exclude_cols:
        df_num = df_num.drop(columns=[c for c in exclude_cols if c in df_num.columns])

    corr = df_num.corr(method="pearson")

    mask = np.tril(np.ones_like(corr, dtype=bool), k=-1)  # show upper triangle

    sns.set_theme(style="white", context="talk")
    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        cbar=True,
        square=True,
        vmin=-1,
        vmax=1,
        annot_kws={"size": 15},
        ax=ax,
    )

    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=14)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=14)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.collections[0].colorbar.ax.tick_params(labelsize=14)

    ax.set_title("Pearson Correlation", fontsize=20)
    plt.tight_layout()
    plt.savefig(outdir / filename, dpi=600)
    plt.close(fig)
    print(f"  Saved: {outdir / filename}")


# ---------------------------------------------------------------------------
# Elbow method (WCSS + minimum cluster size)
# ---------------------------------------------------------------------------

def plot_elbow(
    df: pd.DataFrame,
    features: list[str],
    k_max: int = 10,
    random_state: int = 40,
    outdir: Path = Path("."),
    filename: str = "elbow_plot.jpg",
) -> None:
    """
    Dual-axis elbow plot: WCSS and minimum cluster size vs. number of clusters k.

    Parameters
    ----------
    df           : dataframe containing feature columns
    features     : list of column names to cluster on
    k_max        : maximum k to evaluate
    random_state : random seed for KMeans
    outdir       : output directory
    filename     : output filename
    """
    X_scaled = StandardScaler().fit_transform(df[features].to_numpy())
    ks = list(range(1, k_max + 1))
    wcss, min_counts = [], []

    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, max_iter=300, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        wcss.append(km.inertia_)
        counts = np.bincount(labels, minlength=k)
        min_counts.append(int(counts.min()))

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax1 = plt.subplots(figsize=(7.2, 4.6))

    color1 = sns.color_palette()[0]
    sns.lineplot(x=ks, y=wcss, marker="o", linewidth=2, ax=ax1, legend=False, color=color1)
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("WCSS", color=color1)
    ax1.tick_params(axis="y", colors=color1)
    ax1.spines["left"].set_color(color1)
    ax1.set_yticks([30 * i for i in range(4)])
    ax1.set_ylim([0, 105])
    ax1.set_xticks(ks)

    ax2 = ax1.twinx()
    color2 = sns.color_palette()[3]
    sns.lineplot(
        x=ks, y=min_counts, marker="s", linestyle="--",
        linewidth=2, ax=ax2, legend=False, color=color2,
    )
    ax2.set_ylabel("Minimum cluster size", color=color2)
    ax2.tick_params(axis="y", colors=color2)
    ax2.set_yticks([0, 10, 20, 30])
    ax2.set_ylim([0, 35])
    ax2.grid(False)

    legend_elements = [
        Line2D([0], [0], marker="o", linewidth=2, label="WCSS", color=color1),
        Line2D([0], [0], marker="s", linestyle="--", linewidth=2,
               label="Minimum cluster size", color=color2),
    ]
    ax1.legend(handles=legend_elements, loc="best", frameon=True)
    ax1.set_title("Determining number of clusters", fontsize=20)

    plt.tight_layout()
    plt.savefig(outdir / filename, dpi=600)
    plt.close(fig)
    print(f"  Saved: {outdir / filename}")
    print(f"  k: {ks}")
    print(f"  WCSS: {[round(w, 2) for w in wcss]}")
    print(f"  Min cluster size: {min_counts}")


# ---------------------------------------------------------------------------
# 3D clustering scatter
# ---------------------------------------------------------------------------

def cluster_and_plot_3d(
    df: pd.DataFrame,
    features: list[str],
    k: int = 3,
    random_state: int = 40,
    name_col: str = "Name",
    outdir: Path = Path("."),
    filename: str = "clustering results.jpg",
    axis_limits: dict | None = None,
) -> pd.DataFrame:
    """
    Run K-means on three features and produce a 3D scatter with shadow projections.

    Parameters
    ----------
    df           : dataframe containing feature columns
    features     : exactly three column names [f1, f2, f3]
    k            : number of clusters
    random_state : random seed for KMeans
    name_col     : column holding solvent names (used for console output)
    outdir       : output directory
    filename     : output filename
    axis_limits  : dict with keys 'x', 'y', 'z' each as (min, max) tuple;
                   defaults to (0,40), (0,60), (0,100)

    Returns
    -------
    df with a 'cluster' column added (cluster indices are 0-based internally,
    printed as 1-based)
    """
    if len(features) != 3:
        raise ValueError("cluster_and_plot_3d requires exactly three features.")

    fea1, fea2, fea3 = features
    df = df.copy()
    X_scaled = StandardScaler().fit_transform(df[[fea1, fea2, fea3]])
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    df["cluster"] = km.fit_predict(X_scaled)

    x, y, z = df[fea1].values, df[fea2].values, df[fea3].values
    clusters = df["cluster"].values

    custom_colors = ["#ec2426", "#3a54a4", "#6bbe45"]
    palette = [custom_colors[i % len(custom_colors)] for i in range(k)]

    lim = axis_limits or {}
    xlim = lim.get("x", (0, 40))
    ylim = lim.get("y", (0, 60))
    zlim = lim.get("z", (0, 100))

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=25, azim=-45)

    ax.xaxis.set_pane_color((1, 1, 1, 1))
    ax.yaxis.set_pane_color((1, 1, 1, 1))
    ax.zaxis.set_pane_color((1, 1, 1, 1))
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)

    for i in np.sort(np.unique(clusters)):
        m = clusters == i
        ax.scatter(
            x[m], y[m], z[m],
            c=[palette[i]], s=100,
            edgecolor="k", alpha=0.95, linewidths=1,
            label=f"Cluster {i + 1}", depthshade=False,
        )

    alpha_proj = 0.18
    proj_colors = [palette[i] for i in clusters]
    xmin, ymin, zmin = xlim[0], ylim[1], zlim[0]

    ax.scatter(xs=x, ys=y,    zs=zmin, c=proj_colors, s=100, alpha=alpha_proj, edgecolor="none", depthshade=False)
    ax.scatter(xs=x, ys=ymin, zs=z,    c=proj_colors, s=100, alpha=alpha_proj, edgecolor="none", depthshade=False)
    ax.scatter(xs=xmin, ys=y, zs=z,    c=proj_colors, s=100, alpha=alpha_proj, edgecolor="none", depthshade=False)

    ax.set_xlabel(fea1, fontsize=15, labelpad=6)
    ax.set_ylabel(fea2, fontsize=15, labelpad=6)
    ax.set_zlabel(fea3, fontsize=15, labelpad=6)
    ax.tick_params(axis="x", labelsize=13, pad=2)
    ax.tick_params(axis="y", labelsize=13, pad=2)
    ax.tick_params(axis="z", labelsize=13, pad=2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1))
    ax.set_title(f"Clustering results (k={k})")

    plt.subplots_adjust(left=0.05, right=0.8, top=0.9, bottom=0.1)
    plt.savefig(outdir / filename, dpi=600)
    plt.close(fig)
    print(f"  Saved: {outdir / filename}")

    _print_cluster_summary(df, k, name_col)
    return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_cluster_summary(df: pd.DataFrame, k: int, name_col: str) -> None:
    if name_col not in df.columns:
        return
    for c in range(k):
        names = df.loc[df["cluster"] == c, name_col].tolist()
        print(f"  Cluster {c + 1} ({len(names)} solvents): {names}")


def save_cluster_assignments(df: pd.DataFrame, outdir: Path, filename: str = "cluster_assignments.csv") -> None:
    """Save the dataframe (with 'cluster' column) to CSV."""
    out = df.copy()
    out["cluster"] = out["cluster"] + 1  # convert to 1-based for readability
    out.to_csv(outdir / filename, index=False)
    print(f"  Saved: {outdir / filename}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

DEFAULT_DROP = [
    "THF", "DMC", "EF", "MA", "γBL", "H2O", "G2", "G3", "G4", "Act", "iBut", "PN",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="K-means clustering of solvents by physicochemical properties."
    )
    parser.add_argument(
        "--data", type=str, required=True,
        help="Path to the solvent property CSV file. "
             "Must contain a 'Name' column and numeric property columns.",
    )
    parser.add_argument(
        "--features", nargs="+", default=["DN", "AN", "εr"],
        help="Feature columns to cluster on (default: DN AN εr). Must supply exactly 3 columns.",
    )
    parser.add_argument(
        "--k", type=int, default=3,
        help="Number of clusters (default: 3).",
    )
    parser.add_argument(
        "--drop", nargs="*", default=None,
        help="Solvent names to exclude before clustering. "
             "If omitted, a default exclusion list is applied. "
             "Pass --drop '' to keep all solvents.",
    )
    parser.add_argument(
        "--no-filter", action="store_true",
        help="Disable solvent filtering entirely (use all rows in the CSV).",
    )
    parser.add_argument(
        "--no-elbow", action="store_true",
        help="Skip the elbow plot.",
    )
    parser.add_argument(
        "--no-corr", action="store_true",
        help="Skip the Pearson correlation heatmap.",
    )
    parser.add_argument(
        "--outdir", type=str, default="clustering",
        help="Directory for output figures and CSV (default: ./clustering).",
    )
    parser.add_argument(
        "--name-col", type=str, default="Name",
        help="Column name that identifies each solvent (default: Name).",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading data from: {args.data}")
    raw_df = load_data(args.data, name_col=args.name_col)
    print(f"  {len(raw_df)} solvents loaded.")

    if args.no_filter:
        df = raw_df.copy()
    else:
        drop_list = args.drop if args.drop is not None else DEFAULT_DROP
        df = filter_solvents(raw_df, drop_list, name_col=args.name_col)
        print(f"  {len(df)} solvents after filtering.")

    # Correlation heatmap
    if not args.no_corr:
        print("\n[1/3] Pearson correlation heatmap")
        plot_correlation_heatmap(raw_df, outdir=outdir)

    # Elbow plot (always uses the full dataset and the selected features)
    if not args.no_elbow:
        print("\n[2/3] Elbow analysis")
        available = [f for f in args.features if f in raw_df.columns]
        if len(available) < 2:
            print(f"  WARNING: features {args.features} not found in data; skipping elbow plot.")
        else:
            plot_elbow(raw_df, available, outdir=outdir)

    # Clustering
    print(f"\n[3/3] K-means clustering (k={args.k})")
    features = args.features
    if len(features) != 3:
        raise SystemExit("ERROR: --features must specify exactly 3 columns.")
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise SystemExit(f"ERROR: columns {missing} not found in data. Available: {df.columns.tolist()}")

    df_clustered = cluster_and_plot_3d(df, features, k=args.k, outdir=outdir)

    save_cluster_assignments(df_clustered, outdir)
    print(f"\nDone. Results saved to: {outdir}")


if __name__ == "__main__":
    main()
