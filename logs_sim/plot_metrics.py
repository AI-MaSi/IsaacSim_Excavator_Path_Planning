#!/usr/bin/env python3
"""
Metrics Visualizer for Simulation Paper
=======================================

Generates publication-quality figures from metrics.csv files.
Supports multi-algorithm comparison with grouped bar charts and box plots.

Usage:
    python plot_metrics.py                          # interactive file picker
    python plot_metrics.py --metrics path/to/metrics.csv
    python plot_metrics.py --metrics path/to/metrics.csv --save-dir figures/
    python plot_metrics.py --metrics path/to/metrics.csv --per-step path/to/astar_1_sim.csv
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

# ── Appearance ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Consistent algorithm display names and colors
ALGO_DISPLAY = {
    "astar": "A*", "rrt": "RRT", "rrtstar": "RRT*", "prm": "PRM",
    "astarplane": "A* Plane", "rrtplane": "RRT Plane",
    "rrtstarplane": "RRT* Plane", "prmplane": "PRM Plane",
}
ALGO_ORDER = list(ALGO_DISPLAY.keys())

ALGO_COLORS = {
    "astar": "#2196F3", "rrt": "#FF9800", "rrtstar": "#4CAF50", "prm": "#9C27B0",
    "astarplane": "#90CAF9", "rrtplane": "#FFCC80",
    "rrtstarplane": "#A5D6A7", "prmplane": "#CE93D8",
}


def load_metrics(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Normalize algorithm names (remove underscores)
    df["algorithm"] = df["algorithm"].str.replace("_", "").str.lower()
    return df


def get_algo_order(df: pd.DataFrame) -> list:
    """Return algorithms present in data, in canonical order."""
    present = df["algorithm"].unique()
    return [a for a in ALGO_ORDER if a in present]


def _save_or_show(fig, save_dir, filename):
    if save_dir:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / filename)
        print(f"  Saved: {out / filename}")
        plt.close(fig)
    else:
        plt.show()


# ── Figure generators ─────────────────────────────────────────────────────────

def fig_bar_with_error(df, metric, ylabel, title, filename, save_dir=None, fmt=".2f"):
    """Grouped bar chart with mean ± std error bars."""
    algos = get_algo_order(df)
    if not algos:
        return

    means = [df[df["algorithm"] == a][metric].mean() for a in algos]
    stds = [df[df["algorithm"] == a][metric].std() for a in algos]
    labels = [ALGO_DISPLAY.get(a, a) for a in algos]
    colors = [ALGO_COLORS.get(a, "#888888") for a in algos]

    fig, ax = plt.subplots(figsize=(max(6, len(algos) * 0.9), 4.5))
    x = np.arange(len(algos))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors,
                  edgecolor="black", linewidth=0.5, width=0.6, zorder=3)

    # Value labels on bars
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.01 * max(means),
                f"{m:{fmt}}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save_or_show(fig, save_dir, filename)


def fig_boxplot(df, metric, ylabel, title, filename, save_dir=None):
    """Box plot per algorithm."""
    algos = get_algo_order(df)
    if not algos:
        return

    data = [df[df["algorithm"] == a][metric].dropna().values for a in algos]
    labels = [ALGO_DISPLAY.get(a, a) for a in algos]
    colors = [ALGO_COLORS.get(a, "#888888") for a in algos]

    fig, ax = plt.subplots(figsize=(max(6, len(algos) * 0.9), 4.5))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5,
                    medianprops=dict(color="black", linewidth=1.5))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    if len(algos) > 4:
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    _save_or_show(fig, save_dir, filename)


def fig_multi_metric_bars(df, metrics_info, title, filename, save_dir=None):
    """Side-by-side bars for multiple metrics (normalized to each metric's mean for comparison)."""
    algos = get_algo_order(df)
    if not algos or len(algos) < 2:
        return

    n_metrics = len(metrics_info)
    n_algos = len(algos)
    x = np.arange(n_algos)
    width = 0.8 / n_metrics

    fig, ax = plt.subplots(figsize=(max(8, n_algos * 1.2), 5))

    for i, (metric, label, color) in enumerate(metrics_info):
        vals = [df[df["algorithm"] == a][metric].mean() for a in algos]
        # Normalize to global mean for cross-metric comparison
        global_mean = np.mean(vals) if np.mean(vals) != 0 else 1.0
        norm_vals = [v / global_mean for v in vals]
        ax.bar(x + i * width - 0.4 + width / 2, norm_vals, width,
               label=label, color=color, edgecolor="black", linewidth=0.4, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([ALGO_DISPLAY.get(a, a) for a in algos], rotation=30, ha="right")
    ax.set_ylabel("Relative to mean (1.0 = average)")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, zorder=2)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    fig.tight_layout()
    _save_or_show(fig, save_dir, filename)


def fig_per_step_profiles(csv_path, save_dir=None):
    """Plot per-step joint velocity, acceleration, and reconstructed torque profiles."""
    df = pd.read_csv(csv_path)
    n = len(df)
    progress = df["progress"].values if "progress" in df.columns else np.linspace(0, 1, n)

    joint_names = ["Slew", "Boom", "Arm", "Bucket"]
    joint_colors = ["#D32F2F", "#1976D2", "#388E3C", "#F57C00"]

    # Reconstruct torques
    stiffness = np.array([600.0, 600.0, 600.0, 600.0])
    damping = np.array([40.0, 40.0, 40.0, 40.0])
    tau = np.zeros((n, 4))
    for j in range(4):
        q = df[f"joint_{j+1}"].values
        qd = df[f"pos_des_{j+1}"].values
        vel = df[f"vel_{j+1}"].values
        tau[:, j] = stiffness[j] * (qd - q) - damping[j] * vel

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    stem = Path(csv_path).stem

    # Velocities
    for j in range(4):
        axes[0].plot(progress, df[f"vel_{j+1}"].values, color=joint_colors[j],
                     label=joint_names[j], linewidth=0.8, alpha=0.8)
    axes[0].set_ylabel("Joint velocity (rad/s)")
    axes[0].set_title(f"Per-step profiles: {stem}")
    axes[0].legend(loc="upper right", fontsize=8, ncol=4)
    axes[0].grid(alpha=0.3)

    # Accelerations
    for j in range(4):
        axes[1].plot(progress, df[f"acc_{j+1}"].values, color=joint_colors[j],
                     linewidth=0.8, alpha=0.8)
    axes[1].set_ylabel("Joint accel (rad/s²)")
    axes[1].grid(alpha=0.3)

    # Torques
    for j in range(4):
        axes[2].plot(progress, tau[:, j], color=joint_colors[j],
                     linewidth=0.8, alpha=0.8)
    axes[2].set_ylabel("Approx. torque (N·m)")
    axes[2].set_xlabel("Trajectory progress")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    _save_or_show(fig, save_dir, f"{stem}_profiles.png")


def fig_tracking_error_profile(csv_path, save_dir=None):
    """Plot tracking error over trajectory progress."""
    df = pd.read_csv(csv_path)
    progress = df["progress"].values if "progress" in df.columns else np.linspace(0, 1, len(df))

    err = np.sqrt((df["x_g"] - df["x_e"])**2 +
                  (df["y_g"] - df["y_e"])**2 +
                  (df["z_g"] - df["z_e"])**2) * 1000  # mm

    stem = Path(csv_path).stem
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(progress, err, color="#D32F2F", linewidth=0.8, alpha=0.9)
    ax.fill_between(progress, 0, err, color="#D32F2F", alpha=0.15)
    ax.set_xlabel("Trajectory progress")
    ax.set_ylabel("Tracking error (mm)")
    ax.set_title(f"Tracking error profile: {stem}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_or_show(fig, save_dir, f"{stem}_tracking_error.png")


# ── Main entry ────────────────────────────────────────────────────────────────

def generate_all_figures(metrics_path, save_dir=None, per_step_csv=None):
    """Generate all paper figures from a metrics.csv file."""
    df = load_metrics(metrics_path)
    algos = get_algo_order(df)
    print(f"Loaded {len(df)} trials across {len(algos)} algorithm(s): {', '.join(ALGO_DISPLAY.get(a, a) for a in algos)}")

    # ── Planning phase ──
    print("\nGenerating planning phase figures...")
    fig_bar_with_error(df, "calculation_time_s", "Calculation time (s)",
                       "Path Planning Computation Time", "calc_time.png", save_dir, fmt=".1f")

    fig_bar_with_error(df, "planned_distance_m", "Planned distance (m)",
                       "Planned Path Length", "planned_distance.png", save_dir, fmt=".3f")

    fig_bar_with_error(df, "trajectory_waypoints", "Waypoints",
                       "Trajectory Waypoint Count", "waypoints.png", save_dir, fmt=".0f")

    # ── Execution phase ──
    print("Generating execution phase figures...")
    fig_bar_with_error(df, "execution_time_s", "Execution time (s)",
                       "Trajectory Execution Time", "exec_time.png", save_dir, fmt=".1f")

    fig_bar_with_error(df, "executed_distance_m", "Executed distance (m)",
                       "Executed Path Length", "exec_distance.png", save_dir, fmt=".3f")

    fig_bar_with_error(df, "efficiency_ratio", "Efficiency ratio η",
                       "Path Following Efficiency (η = d_exec / d_plan)",
                       "efficiency_ratio.png", save_dir, fmt=".3f")

    # ── Tracking quality ──
    print("Generating tracking quality figures...")
    fig_bar_with_error(df, "avg_tracking_error_m", "Avg tracking error (m)",
                       "Average Tracking Error", "avg_tracking_error.png", save_dir, fmt=".4f")

    fig_boxplot(df, "avg_tracking_error_m", "Avg tracking error (m)",
                "Tracking Error Distribution", "tracking_error_box.png", save_dir)

    fig_bar_with_error(df, "max_tracking_error_m", "Max tracking error (m)",
                       "Maximum Tracking Error", "max_tracking_error.png", save_dir, fmt=".4f")

    # ── Effort / energy ──
    print("Generating effort/energy figures...")
    fig_bar_with_error(df, "cumulative_mech_work_J", "Mechanical work (J)",
                       "Cumulative Mechanical Work", "mech_work.png", save_dir, fmt=".1f")

    fig_bar_with_error(df, "cumulative_abs_torque_Nms", "Cumulative torque (N·m·s)",
                       "Cumulative Absolute Torque", "cum_torque.png", save_dir, fmt=".1f")

    fig_bar_with_error(df, "cumulative_joint_accel_rads", "Cumulative accel (rad/s)",
                       "Cumulative Joint Acceleration (Smoothness)",
                       "cum_accel.png", save_dir, fmt=".1f")

    fig_bar_with_error(df, "peak_torque_Nm", "Peak torque (N·m)",
                       "Peak Instantaneous Torque", "peak_torque.png", save_dir, fmt=".1f")

    fig_boxplot(df, "cumulative_mech_work_J", "Mechanical work (J)",
                "Mechanical Work Distribution", "mech_work_box.png", save_dir)

    # ── Normalized multi-metric comparison ──
    if len(algos) >= 2:
        print("Generating multi-metric comparison...")
        fig_multi_metric_bars(df, [
            ("planned_distance_m", "Path length", "#42A5F5"),
            ("avg_tracking_error_m", "Tracking error", "#EF5350"),
            ("cumulative_mech_work_J", "Mech. work", "#66BB6A"),
            ("cumulative_joint_accel_rads", "Joint accel", "#FFA726"),
        ], "Normalized Algorithm Comparison", "multi_metric_comparison.png", save_dir)

    # ── Per-step profiles ──
    if per_step_csv:
        print(f"Generating per-step profiles from: {per_step_csv}")
        fig_per_step_profiles(per_step_csv, save_dir)
        fig_tracking_error_profile(per_step_csv, save_dir)

    print("\nDone!")


def main():
    parser = argparse.ArgumentParser(description="Generate paper figures from simulation metrics")
    parser.add_argument("--metrics", type=str, default=None, help="Path to metrics.csv")
    parser.add_argument("--per-step", type=str, default=None, help="Path to per-step trajectory CSV")
    parser.add_argument("--save-dir", type=str, default=None,
                        help="Directory to save figures (if omitted, shows interactively)")
    args = parser.parse_args()

    metrics_path = args.metrics
    if metrics_path is None:
        # Try to find metrics.csv in current directory or ask
        candidates = list(Path(".").rglob("metrics.csv"))
        if candidates:
            print("Found metrics files:")
            for i, c in enumerate(candidates):
                print(f"  [{i}] {c}")
            if len(candidates) == 1:
                metrics_path = str(candidates[0])
                print(f"Using: {metrics_path}")
            else:
                idx = input("Select file index: ").strip()
                metrics_path = str(candidates[int(idx)])
        else:
            print("No metrics.csv found. Use --metrics to specify path.")
            sys.exit(1)

    generate_all_figures(metrics_path, args.save_dir, args.per_step)


if __name__ == "__main__":
    main()
