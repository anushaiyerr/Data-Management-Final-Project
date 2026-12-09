#exploratory analysis of human difficulty: reads v_model_input only, prints stats and saves figures/
#run after etl.py and solvers.py
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import mannwhitneyu, spearmanr

from db import DB, ROOT

FIGURES = ROOT / "figures"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"
FEATURES = ["zipf_freq", "n_vowels", "n_unique_letters", "has_repeat", "n_rare_letters",
            "letter_pos_score", "neighbor_count", "hard_mode_share", "puzzle_number"]
SOLVER_COLS = ["random_guesses", "greedy_guesses", "entropy_guesses"]
TARGETS = ["avg_tries", "pct_fail"]
LABELS = {"zipf_freq": "word frequency (Zipf)", "n_vowels": "vowels", "n_unique_letters": "unique letters",
          "has_repeat": "repeated letter", "n_rare_letters": "rare letters (j q x z)",
          "letter_pos_score": "letter-position score", "neighbor_count": "one-letter neighbors",
          "hard_mode_share": "hard-mode share", "puzzle_number": "puzzle number", "day_of_week": "day of week",
          "random_guesses": "random solver", "greedy_guesses": "greedy solver",
          "entropy_guesses": "entropy solver", "avg_tries": "avg tries (human)", "pct_fail": "% failed (human)"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight"})


#figures
def plot_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(df["avg_tries"], bins=np.arange(3.0, 6.1, 0.1), color=BLUE, edgecolor="white", linewidth=1)
    mean, med = df["avg_tries"].mean(), df["avg_tries"].median()
    ax.axvline(mean, color=INK, linewidth=1.2, linestyle="--")
    ax.text(mean + 0.04, ax.get_ylim()[1] * 0.92, f"mean {mean:.2f}", fontsize=9)
    top = df.nlargest(3, "avg_tries")
    for words, x, y in [(top["word"].iloc[0], top["avg_tries"].iloc[0], 1),
                        (", ".join(top["word"].iloc[1:]), top["avg_tries"].iloc[1:].mean(), 2)]:
        ax.annotate(words, (x, y), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=8,
                    color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
    ax.set(xlabel="average tries per puzzle (fail = 7)", ylabel="puzzles",
           title=f"Average tries per 2022 puzzle (n = {len(df)}, median {med:.2f})")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGURES / "avg_tries_distribution.png")
    plt.close(fig)


def plot_vs_features(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, col in [(axes[0], "zipf_freq"), (axes[2], "neighbor_count")]:
        ax.scatter(df[col], df["avg_tries"], s=14, color=BLUE, alpha=0.6, edgecolor="white", linewidth=0.4)
        rho, p = spearmanr(df[col], df["avg_tries"])
        ax.set(xlabel=LABELS[col], title=f"Spearman ρ = {rho:.2f} (p = {p:.1g})")
        for _, r in df.nlargest(2, "avg_tries").iterrows():
            ax.annotate(r["word"], (r[col], r["avg_tries"]), xytext=(4, 0), textcoords="offset points",
                        fontsize=8, color=MUTED, va="center")

    ax = axes[1]
    groups = [df.loc[df["has_repeat"] == v, "avg_tries"] for v in (0, 1)]
    ax.boxplot(groups, positions=[0, 1], widths=0.5, showfliers=False, medianprops={"color": INK},
               boxprops={"color": MUTED}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    rng = np.random.default_rng(210)
    for x, g, c in [(0, groups[0], BLUE), (1, groups[1], ORANGE)]:
        ax.scatter(x + rng.uniform(-0.15, 0.15, len(g)), g, s=12, color=c, alpha=0.6, edgecolor="white",
                   linewidth=0.4, zorder=3)
    p = mannwhitneyu(groups[1], groups[0]).pvalue
    ax.set_xticks([0, 1], [f"no repeat\n(n = {len(groups[0])})", f"repeated letter\n(n = {len(groups[1])})"])
    ax.set(title=f"Mann-Whitney p = {p:.1g}", xlim=(-0.6, 1.6))
    ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("average tries (human)")
    fig.suptitle("Average tries against frequency, repeated letters and one-letter neighbors (2022)", y=1.02)
    fig.savefig(FIGURES / "avg_tries_vs_features.png")
    plt.close(fig)


def plot_spearman(corr: pd.DataFrame):
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#e5e5e5", ORANGE])
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    labels = [LABELS[c] for c in corr.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman ρ")
    ax.set_title("Spearman correlations: word features, solvers and human difficulty (2022, n = 358)")
    fig.savefig(FIGURES / "spearman_matrix.png")
    plt.close(fig)


# main func
def main():
    print("1. Reading v_model_input")
    db = DB()
    df = db.query("SELECT * FROM v_model_input ORDER BY puzzle_date")
    if df.empty:
        sys.exit("ERROR: v_model_input is empty, run etl.py first")
    if df["mean_solver_guesses"].isna().all():
        sys.exit("ERROR: no solver columns in v_model_input, run solvers.py first")
    print(f"  {len(df)} puzzles, {df.puzzle_date.min()} to {df.puzzle_date.max()}")

    print("\n2. Human difficulty")
    print(df[TARGETS].describe().round(2).to_string())
    cols = ["puzzle_date", "word", "avg_tries", "pct_fail", "zipf_freq", "neighbor_count", "has_repeat"]
    print("\n  hardest 5")
    print(df.nlargest(5, "avg_tries")[cols].to_string(index=False))
    print("\n  easiest 5")
    print(df.nsmallest(5, "avg_tries")[cols].to_string(index=False))

    print("\n3. Spearman correlation with avg_tries and pct_fail")
    rows = []
    for col in FEATURES + SOLVER_COLS:
        d = df[[col] + TARGETS].dropna()
        r1, p1 = spearmanr(d[col], d["avg_tries"])
        r2, p2 = spearmanr(d[col], d["pct_fail"])
        rows.append({"feature": col, "rho_avg_tries": r1, "p_avg_tries": p1, "rho_pct_fail": r2,
                     "p_pct_fail": p2, "n": len(d)})
    res = pd.DataFrame(rows).sort_values("rho_avg_tries", key=abs, ascending=False)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    rep = df.groupby("has_repeat")["avg_tries"].agg(["mean", "median", "count"])
    print(f"\n  repeated letter: mean {rep.loc[1, 'mean']:.2f} (n = {rep.loc[1, 'count']}) vs "
          f"no repeat {rep.loc[0, 'mean']:.2f} (n = {rep.loc[0, 'count']}), Mann-Whitney p = "
          f"{mannwhitneyu(df.loc[df.has_repeat == 1, 'avg_tries'], df.loc[df.has_repeat == 0, 'avg_tries']).pvalue:.2g}")

    print("\n4. Figures")
    FIGURES.mkdir(exist_ok=True)
    plot_distribution(df)
    plot_vs_features(df)
    plot_spearman(df[FEATURES + SOLVER_COLS + TARGETS].corr(method="spearman"))
    print(f"  wrote avg_tries_distribution.png, avg_tries_vs_features.png, spearman_matrix.png to {FIGURES}")
    print("\nDone.")


if __name__ == "__main__":
    main()
