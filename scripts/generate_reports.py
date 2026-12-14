"""Generate plots and a summary of the manifest-based holdout metrics."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def generate_summary():
    df = pd.read_csv("results/metrics/metrics.csv")
    folder = Path("results/plots")
    folder.mkdir(parents=True, exist_ok=True)
    for target, unit in [("power", "W"), ("minutes_left", "min")]:
        sub = df[df.target == target]
        ax = sub.set_index("model").rmse.plot.bar()
        ax.set_ylabel(f"Holdout RMSE ({unit})")
        ax.set_title(target)
        plt.tight_layout()
        plt.savefig(folder / f"rmse_{target}.png")
        plt.close()
    lines = ["# Project Summary", "", "Synthetic telemetry only; not real-world validation.", "",
             f"Holdout rows: {int(df.n.iloc[0])}", "", "## Models selected by training-only group CV", ""]
    for row in df[df.selected].itertuples():
        lines.append(f"- {row.target}: {row.model}; holdout RMSE {row.rmse:.6g}; R² {row.r2:.6g}")
    lines += ["", "Physics baselines are included in metrics.csv; runtime uses a known equation."]
    Path("results/project_summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

if __name__ == "__main__":
    generate_summary()
