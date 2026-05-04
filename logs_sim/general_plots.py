#!/usr/bin/env python3

from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt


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

POINT_ORDER = ["B0", "B1", "B2"]


def algo_sort_key(name: str) -> int:
    try:
        return ALGO_ORDER.index(name)
    except ValueError:
        return 999


def load_summary(path: str, point_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["algorithm"] = df["algorithm"].astype(str).str.strip().str.lower()

    # normalize names if needed
    rename_map = {
        "astar_sim_1": "astar",
        "astarplane_sim_1": "astarplane",
        "rrt_sim_1": "rrt",
        "rrtplane_sim_1": "rrtplane",
        "rrtstar_sim_1": "rrtstar",
        "rrtstarplane_sim_1": "rrtstarplane",
        "prm_sim_1": "prm",
        "prmplane_sim_1": "prmplane",
    }
    df["algorithm"] = df["algorithm"].replace(rename_map)

    df = df[df["algorithm"].isin(ALGO_ORDER)].copy()
    df["point"] = point_name
    return df


def make_plot(df: pd.DataFrame, metric: str, ylabel: str, outpath: Path) -> None:
    plt.figure(figsize=(8, 5))

    x_map = {p: i for i, p in enumerate(POINT_ORDER)}

    for algo in sorted(df["algorithm"].unique(), key=algo_sort_key):
        sub = df[df["algorithm"] == algo].copy()
        sub["x"] = sub["point"].map(x_map)
        sub = sub.sort_values("x")

        plt.plot(
            sub["x"],
            sub[metric],
            marker="o",
            label=ALGO_LABELS.get(algo, algo),
        )

    plt.xticks(range(len(POINT_ORDER)), POINT_ORDER)
    plt.xlabel("Point configuration")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b0", required=True)
    parser.add_argument("--b1", required=True)
    parser.add_argument("--b2", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    b0 = load_summary(args.b0, "B0")
    b1 = load_summary(args.b1, "B1")
    b2 = load_summary(args.b2, "B2")

    df = pd.concat([b0, b1, b2], ignore_index=True)

    make_plot(
        df,
        metric="calculation_time_s",
        ylabel="Calc. time [s]",
        outpath=outdir / "generalization_calc_time.png",
    )

    make_plot(
        df,
        metric="avg_tracking_error_m",
        ylabel="Avg. tracking error [m]",
        outpath=outdir / "generalization_tracking_error.png",
    )

    make_plot(
        df,
        metric="cumulative_mech_work_J",
        ylabel="Cum. abs. work [J]",
        outpath=outdir / "generalization_cum_work.png",
    )

    print(f"Saved plots to: {outdir}")


if __name__ == "__main__":
    
    """
    
    python "C:\Projects\Ai-MaSi\IsaacSim-5.1.0\IsaacLab\scripts\isaac_sim_excavator_simulation\Excavator_Pathing--box-in-and-out\logs_sim_experiments\general_plots.py" ^
        --b0 "C:\Projects\Ai-MaSi\IsaacSim-5.1.0\IsaacLab\scripts\isaac_sim_excavator_simulation\Excavator_Pathing--box-in-and-out\logs_sim_experiments\B0\E0_baseline\B0_summary.csv" ^
        --b1 "C:\Projects\Ai-MaSi\IsaacSim-5.1.0\IsaacLab\scripts\isaac_sim_excavator_simulation\Excavator_Pathing--box-in-and-out\logs_sim_experiments\B1\E0_baseline\B1_summary.csv" ^
        --b2 "C:\Projects\Ai-MaSi\IsaacSim-5.1.0\IsaacLab\scripts\isaac_sim_excavator_simulation\Excavator_Pathing--box-in-and-out\logs_sim_experiments\B2\E0_baseline\B2_summary.csv" ^
        --outdir "C:\Projects\Ai-MaSi\IsaacSim-5.1.0\IsaacLab\scripts\isaac_sim_excavator_simulation\Excavator_Pathing--box-in-and-out\logs_sim_experiments\generalization_figures"
    
    """ 
    
    main()