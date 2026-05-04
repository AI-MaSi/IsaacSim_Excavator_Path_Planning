#!/usr/bin/env python3

from __future__ import annotations

"""
Parametric sensitivity analysis plot generator for the experiment layout:

logs_sim_experiments/
└── B0/
    ├── E0_baseline/
    │   ├── astar/
    │   │   ├── metrics.csv
    │   │   └── ...
    │   ├── rrt/
    │   └── ...
    ├── E1_margin_0.02/
    │   ├── astar/
    │   │   ├── metrics.csv
    │   │   └── ...
    │   └── ...
    ├── E2_speed_0.050/
    └── E3_resolution_0.020/

Outputs:
- figures for each parameter sweep showing key metrics vs. sweep value, with one line per algorithm
- aggregated CSV tables for easy LaTeX table generation

Usage example:
python make_parametric_sensitivity_plots.py ^
  --root "C:/Projects/.../logs_sim_experiments/B0" ^
  --outdir "C:/Projects/.../parametric_sensitivity_out"
"""


import argparse
import re
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd


ALGO_ORDER = [
    "astar",
    "astarplane",
    "rrt",
    "rrtplane",
    "rrtstar",
    "rrtstarplane",
    "prm",
    "prmplane",
]

ALGO_LABELS = {
    "astar": "A*",
    "astarplane": "A* planar",
    "rrt": "RRT",
    "rrtplane": "RRT planar",
    "rrtstar": "RRT*",
    "rrtstarplane": "RRT* planar",
    "prm": "PRM",
    "prmplane": "PRM planar",
}

# Baseline defaults used when sweep value is not encoded in the experiment folder
DEFAULT_SAFETY_MARGIN = 0.04
DEFAULT_SPEED_MPS = 0.030
DEFAULT_GRID_RESOLUTION = 0.02


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        required=True,
        help="Root experiment directory, e.g. .../logs_sim_experiments/B0",
    )
    parser.add_argument(
        "--outdir",
        required=True,
        help="Output directory for generated figures and summary tables",
    )
    return parser.parse_args()


def algo_sort_key(name: str) -> int:
    try:
        return ALGO_ORDER.index(name)
    except ValueError:
        return 999


def extract_metadata_from_path(path: Path) -> dict:
    """
    Example path:
    .../B0/E2_speed_0.050/prm/metrics.csv

    Returns:
      experiment_group = E2_speed_0.050
      algorithm_from_path = prm
      safety_margin / speed_mps / grid_resolution parsed from folder name
    """
    parts = path.parts

    meta = {
        "experiment_group": None,
        "algorithm_from_path": path.parent.name.lower(),
        "safety_margin_from_path": None,
        "speed_mps_from_path": None,
        "grid_resolution_from_path": None,
        "is_baseline": False,
    }

    for part in parts:
        if part.startswith(("E0_", "E1_", "E2_", "E3_")):
            meta["experiment_group"] = part

            if part.startswith("E0_"):
                meta["is_baseline"] = True

            m_margin = re.match(r"E1_margin_([0-9.]+)", part)
            if m_margin:
                meta["safety_margin_from_path"] = float(m_margin.group(1))

            m_speed = re.match(r"E2_speed_([0-9.]+)", part)
            if m_speed:
                meta["speed_mps_from_path"] = float(m_speed.group(1))

            m_res = re.match(r"E3_resolution_([0-9.]+)", part)
            if m_res:
                meta["grid_resolution_from_path"] = float(m_res.group(1))

            break

    return meta


def load_metrics(root: Path) -> pd.DataFrame:
    metric_paths = sorted(root.rglob("metrics.csv"))
    if not metric_paths:
        raise FileNotFoundError(f"No metrics.csv files found under: {root}")

    frames = []
    for path in metric_paths:
        df = pd.read_csv(path)
        meta = extract_metadata_from_path(path)

        # Add source path info
        df["__source_file__"] = str(path)
        df["experiment_group"] = meta["experiment_group"]
        df["algorithm_from_path"] = meta["algorithm_from_path"]

        # Prefer CSV values if present, otherwise infer from path
        if "algorithm" not in df.columns:
            df["algorithm"] = meta["algorithm_from_path"]
        else:
            df["algorithm"] = (
                df["algorithm"]
                .astype(str)
                .str.strip()
                .str.lower()
                .replace({"nan": meta["algorithm_from_path"]})
            )
            df.loc[df["algorithm"].isin(["", "none"]), "algorithm"] = meta["algorithm_from_path"]

        # Safety margin
        if "safety_margin" not in df.columns:
            df["safety_margin"] = meta["safety_margin_from_path"]
        df["safety_margin"] = pd.to_numeric(df["safety_margin"], errors="coerce")
        if meta["safety_margin_from_path"] is not None:
            df["safety_margin"] = df["safety_margin"].fillna(meta["safety_margin_from_path"])

        # Speed
        if "speed_mps" not in df.columns:
            df["speed_mps"] = meta["speed_mps_from_path"]
        df["speed_mps"] = pd.to_numeric(df["speed_mps"], errors="coerce")
        if meta["speed_mps_from_path"] is not None:
            df["speed_mps"] = df["speed_mps"].fillna(meta["speed_mps_from_path"])

        # Grid resolution
        if "grid_resolution" not in df.columns:
            df["grid_resolution"] = meta["grid_resolution_from_path"]
        df["grid_resolution"] = pd.to_numeric(df["grid_resolution"], errors="coerce")
        if meta["grid_resolution_from_path"] is not None:
            df["grid_resolution"] = df["grid_resolution"].fillna(meta["grid_resolution_from_path"])

        # For baseline runs, fill default values if missing
        if meta["is_baseline"]:
            df["safety_margin"] = df["safety_margin"].fillna(DEFAULT_SAFETY_MARGIN)
            df["speed_mps"] = df["speed_mps"].fillna(DEFAULT_SPEED_MPS)
            df["grid_resolution"] = df["grid_resolution"].fillna(DEFAULT_GRID_RESOLUTION)

        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    combined["algorithm"] = combined["algorithm"].astype(str).str.strip().str.lower()
    combined["algorithm_label"] = combined["algorithm"].map(ALGO_LABELS)

    required = [
        "algorithm",
        "planned_distance_m",
        "avg_tracking_error_m",
        "max_tracking_error_m",
        "cumulative_mech_work_J",
        "cumulative_abs_torque_Nms",
        "calculation_time_s",
    ]
    missing = [c for c in required if c not in combined.columns]
    if missing:
        raise ValueError(f"Missing required columns in metrics data: {missing}")

    return combined


def aggregate_sweep(df: pd.DataFrame, sweep_col: str, metrics: list[str]) -> pd.DataFrame:
    agg = (
        df.groupby(["algorithm", "algorithm_label", sweep_col], dropna=False)[metrics]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    flat_cols = []
    for col in agg.columns:
        if isinstance(col, tuple):
            if col[1] == "":
                flat_cols.append(col[0])
            else:
                flat_cols.append(f"{col[0]}__{col[1]}")
        else:
            flat_cols.append(col)
    agg.columns = flat_cols

    agg = agg.sort_values(
        by=["algorithm", sweep_col],
        key=lambda s: s.map(algo_sort_key) if s.name == "algorithm" else s,
    )

    return agg


def style_axes(ax, xlabel: str, ylabel: str, title: Optional[str] = None) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)


def plot_sweep_lines(
    agg: pd.DataFrame,
    sweep_col: str,
    metric: str,
    ax,
    xlabel: str,
    ylabel: str,
    title: Optional[str] = None,
) -> None:
    for algo in sorted(agg["algorithm"].dropna().unique(), key=algo_sort_key):
        sub = agg[agg["algorithm"] == algo].sort_values(sweep_col)
        if sub.empty:
            continue

        x = sub[sweep_col]
        y = sub[f"{metric}__mean"]
        ax.plot(x, y, marker="o", label=ALGO_LABELS.get(algo, algo))

        std_col = f"{metric}__std"
        if std_col in sub.columns:
            ystd = sub[std_col].fillna(0.0)
            ax.fill_between(x, y - ystd, y + ystd, alpha=0.15)

    style_axes(ax, xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend(fontsize=8)


def save_summary(df: pd.DataFrame, outpath: Path) -> None:
    outpath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outpath, index=False)


def make_safety_margin_outputs(df: pd.DataFrame, outdir: Path) -> None:
    # Only E1 + optional baseline if you want default point included
    sub = df[df["experiment_group"].fillna("").str.startswith(("E1_", "E0_"))].copy()
    sub = sub[sub["safety_margin"].notna()].copy()

    metrics = [
        "calculation_time_s",
        "planned_distance_m",
        "avg_tracking_error_m",
        "cumulative_mech_work_J",
        "cumulative_abs_torque_Nms",
    ]
    agg = aggregate_sweep(sub, "safety_margin", metrics)
    save_summary(agg, outdir / "tables" / "safety_margin_summary.csv")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    plot_sweep_lines(
        agg, "safety_margin", "planned_distance_m", axes[0],
        xlabel="Safety margin [m]",
        ylabel="Planned distance [m]",
        title="Safety margin effect on planned distance",
    )
    plot_sweep_lines(
        agg, "safety_margin", "avg_tracking_error_m", axes[1],
        xlabel="Safety margin [m]",
        ylabel="Average tracking error [m]",
        title="Safety margin effect on tracking error",
    )
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "safety_margin_distance_tracking.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    plot_sweep_lines(
        agg, "safety_margin", "cumulative_mech_work_J", axes[0],
        xlabel="Safety margin [m]",
        ylabel="Cum. abs. work [J]",
        title="Safety margin effect on cumulative work",
    )
    plot_sweep_lines(
        agg, "safety_margin", "calculation_time_s", axes[1],
        xlabel="Safety margin [m]",
        ylabel="Calculation time [s]",
        title="Safety margin effect on planning time",
    )
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "safety_margin_work_time.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_execution_speed_outputs(df: pd.DataFrame, outdir: Path) -> None:
    sub = df[df["experiment_group"].fillna("").str.startswith(("E2_", "E0_"))].copy()
    sub = sub[sub["speed_mps"].notna()].copy()

    metrics = [
        "execution_time_s",
        "avg_tracking_error_m",
        "max_tracking_error_m",
        "efficiency_ratio",
        "cumulative_mech_work_J",
        "cumulative_abs_torque_Nms",
    ]
    missing = [m for m in metrics if m not in sub.columns]
    if missing:
        raise ValueError(f"Missing columns needed for speed sweep: {missing}")

    agg = aggregate_sweep(sub, "speed_mps", metrics)
    save_summary(agg, outdir / "tables" / "execution_speed_summary.csv")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    plot_sweep_lines(
        agg, "speed_mps", "avg_tracking_error_m", axes[0],
        xlabel="Commanded speed [m/s]",
        ylabel="Average tracking error [m]",
        title="Execution speed effect on average tracking error",
    )
    plot_sweep_lines(
        agg, "speed_mps", "max_tracking_error_m", axes[1],
        xlabel="Commanded speed [m/s]",
        ylabel="Maximum tracking error [m]",
        title="Execution speed effect on maximum tracking error",
    )
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "execution_speed_tracking.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    plot_sweep_lines(
        agg, "speed_mps", "cumulative_mech_work_J", axes[0],
        xlabel="Commanded speed [m/s]",
        ylabel="Cum. abs. work [J]",
        title="Execution speed effect on cumulative work",
    )
    plot_sweep_lines(
        agg, "speed_mps", "efficiency_ratio", axes[1],
        xlabel="Commanded speed [m/s]",
        ylabel="Efficiency ratio $\eta$",
        title="Execution speed effect on path fidelity",
    )
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "execution_speed_work_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_grid_resolution_outputs(df: pd.DataFrame, outdir: Path) -> None:
    sub = df[df["experiment_group"].fillna("").str.startswith(("E3_", "E0_"))].copy()
    sub = sub[sub["algorithm"].isin(["astar", "astarplane"])].copy()
    sub = sub[sub["grid_resolution"].notna()].copy()

    metrics = [
        "calculation_time_s",
        "planned_distance_m",
        "avg_tracking_error_m",
        "cumulative_mech_work_J",
        "cumulative_abs_torque_Nms",
    ]
    agg = aggregate_sweep(sub, "grid_resolution", metrics)
    save_summary(agg, outdir / "tables" / "grid_resolution_summary.csv")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    plot_sweep_lines(
        agg, "grid_resolution", "calculation_time_s", axes[0],
        xlabel="Grid resolution [m]",
        ylabel="Calculation time [s]",
        title="A* grid resolution effect on planning time",
    )
    plot_sweep_lines(
        agg, "grid_resolution", "planned_distance_m", axes[1],
        xlabel="Grid resolution [m]",
        ylabel="Planned distance [m]",
        title="A* grid resolution effect on planned distance",
    )
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "grid_resolution_time_distance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    plot_sweep_lines(
        agg, "grid_resolution", "avg_tracking_error_m", axes[0],
        xlabel="Grid resolution [m]",
        ylabel="Average tracking error [m]",
        title="A* grid resolution effect on tracking error",
    )
    plot_sweep_lines(
        agg, "grid_resolution", "cumulative_mech_work_J", axes[1],
        xlabel="Grid resolution [m]",
        ylabel="Cum. abs. work [J]",
        title="A* grid resolution effect on cumulative work",
    )
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "grid_resolution_tracking_work.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()

    root = Path(args.root)
    outdir = Path(args.outdir)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    df = load_metrics(root)

    # Keep only recognized algorithms for plotting consistency
    df = df[df["algorithm"].isin(ALGO_ORDER)].copy()

    if df.empty:
        raise ValueError("No recognized algorithm data found after loading.")

    # Save the fully merged raw dataframe for debugging
    df.to_csv(outdir / "tables" / "all_loaded_metrics_merged.csv", index=False)

    make_safety_margin_outputs(df, outdir)
    make_execution_speed_outputs(df, outdir)
    make_grid_resolution_outputs(df, outdir)

    print(f"Done. Outputs saved to: {outdir}")


if __name__ == "__main__":
    main()