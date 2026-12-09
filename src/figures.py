#report figures: difficulty over 2022, solver vs human, green tiles by turn, feature importance
#run after models.py (feature importance reads results/permutation_importance.csv)
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from db import DB
from eda import BLUE, FIGURES, INK, LABELS, MUTED, ORANGE
from models import RESULTS

AQUA = "#00b894"
SOLVER_COLORS = {"random": BLUE, "greedy": ORANGE, "entropy": AQUA}
MAX_TURN = 6


def plot_over_time(df: pd.DataFrame):
    d = df.assign(puzzle_date=pd.to_datetime(df["puzzle_date"])).sort_values("puzzle_date")
    roll = d.set_index("puzzle_date")["avg_tries"].rolling("28D", min_periods=14).mean()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.scatter(d["puzzle_date"], d["avg_tries"], s=10, color=BLUE, alpha=0.45, edgecolor="none", label="daily puzzle")
    ax.plot(roll.index, roll.values, color=INK, linewidth=2, label="28-day rolling mean")
    for _, r in d.nlargest(4, "avg_tries").iterrows():
        ax.annotate(r["word"], (r["puzzle_date"], r["avg_tries"]), xytext=(5, 0), textcoords="offset points",
                    fontsize=8, color=MUTED, va="center")
    r = d.nsmallest(1, "avg_tries").iloc[0]
    ax.annotate(r["word"], (r["puzzle_date"], r["avg_tries"]), xytext=(5, 0), textcoords="offset points",
                fontsize=8, color=MUTED, va="center")
    ax.set(ylabel="average tries (fail = 7)", title=f"Human difficulty of each 2022 puzzle (n = {len(d)})")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGURES / "difficulty_over_2022.png")
    plt.close(fig)


def plot_solver_vs_human(df: pd.DataFrame, disagree: pd.DataFrame | None):
    x, y = df["mean_solver_guesses"], df["avg_tries"]
    r, s = pearsonr(x, y)[0], spearmanr(x, y)[0]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.scatter(x, y, s=16, color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.4)
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, a + b * xs, color=INK, linewidth=1.5)
    words = ["parer"]
    if disagree is not None:
        for direction in ["harder for humans", "harder for solvers"]:
            words += disagree[disagree["direction"] == direction]["word"].head(3).tolist()
    for _, row in df[df["word"].isin(words)].iterrows():
        ax.annotate(row["word"], (row["mean_solver_guesses"], row["avg_tries"]), xytext=(5, 0),
                    textcoords="offset points", fontsize=8, color=MUTED, va="center")
    ax.set(xlabel="solver guesses (mean of random, greedy, entropy)", ylabel="human average tries",
           title=f"Solver vs human difficulty, 2022 (Pearson r = {r:.2f}, Spearman ρ = {s:.2f})")
    fig.savefig(FIGURES / "solver_vs_human.png")
    plt.close(fig)


def plot_green_tiles(runs: pd.DataFrame):
    rows = []
    for _, r in runs.iterrows():
        path = r["guess_path"].split(",")
        for turn in range(1, MAX_TURN + 1):
            g = path[turn - 1] if turn <= len(path) else r["word"]   # a solved game counts as 5 greens after it ends
            rows.append({"solver": r["name"], "turn": turn, "greens": sum(a == b for a, b in zip(g, r["word"]))})
    t = pd.DataFrame(rows).groupby(["solver", "turn"])["greens"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, color in SOLVER_COLORS.items():
        ax.plot(t.index, t[name], color=color, linewidth=2, marker="o", markersize=5, label=name)
    ax.set(xlabel="turn", ylabel="average green tiles", ylim=(0, 5.2),
           xticks=range(1, MAX_TURN + 1),
           title=f"Green tiles by turn, {runs['word'].nunique():,} answers (solved games count as 5)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGURES / "green_tiles_by_turn.png")
    plt.close(fig)
    return t


def plot_importance(imp: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    fig.subplots_adjust(wspace=0.75)
    for ax, target, title in [(axes[0], "avg_tries", "average tries"), (axes[1], "pct_fail", "% failed")]:
        d = imp[imp["target"] == target].sort_values("mean")
        ax.barh([LABELS[f] for f in d["feature"]], d["mean"], xerr=d["std"], color=BLUE, height=0.6,
                error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set(xlabel="RMSE increase when shuffled", title=f"Predicting {title}")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Permutation importance, random forest on all features (mean ± SD over 50 folds)", y=1.02)
    fig.savefig(FIGURES / "feature_importance.png")
    plt.close(fig)


# main func
def main():
    print("1. Reading the database")
    db = DB()
    df = db.query("SELECT * FROM v_model_input ORDER BY puzzle_date")
    if df.empty or df["mean_solver_guesses"].isna().any():
        sys.exit("ERROR: v_model_input is empty or has no solver columns, run etl.py and solvers.py first")
    runs = db.query("""SELECT s.name, w.word, r.guess_path
                       FROM solver_runs r
                       JOIN solvers s ON r.solver_id = s.solver_id
                       JOIN words w ON r.word_id = w.word_id""")
    print(f"  {len(df)} puzzles, {len(runs):,} solver games")

    print("\n2. Figures")
    FIGURES.mkdir(exist_ok=True)
    plot_over_time(df)
    print("  difficulty_over_2022.png")
    disagree_path = RESULTS / "h3_disagreements.csv"
    plot_solver_vs_human(df, pd.read_csv(disagree_path) if disagree_path.exists() else None)
    print("  solver_vs_human.png")
    greens = plot_green_tiles(runs)
    print("  green_tiles_by_turn.png")
    print(greens.round(2).to_string())
    imp_path = RESULTS / "permutation_importance.csv"
    if imp_path.exists():
        plot_importance(pd.read_csv(imp_path))
        print("  feature_importance.png")
    else:
        print("  WARNING: results/permutation_importance.csv not found, run models.py first (skipped feature_importance.png)")
    print(f"\n  wrote to {FIGURES}")
    print("\nDone.")


if __name__ == "__main__":
    main()
