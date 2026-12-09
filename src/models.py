#models: predicts human difficulty from v_model_input, k-means tiers, human vs solver (H3), time holdout
#run after etl.py and solvers.py; writes tables to results/
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from db import DB, ROOT

RESULTS = ROOT / "results"
SEED = 210
TARGETS = ["avg_tries", "pct_fail"]
LINGUISTIC = ["zipf_freq", "n_vowels", "has_repeat", "n_rare_letters", "letter_pos_score", "neighbor_count"]
CONTEXT = ["puzzle_number", "day_of_week", "hard_mode_share"]
GROUPS = {"linguistic": LINGUISTIC, "context": CONTEXT, "both": LINGUISTIC + CONTEXT}
SOLVER_COLS = ["random_guesses", "greedy_guesses", "entropy_guesses", "mean_solver_guesses"]
N_SPLITS, N_REPEATS = 5, 10
N_BOOT = 2000
HOLDOUT_FIRST_MONTH = 10   # train Jan-Sep, test Oct-Dec


def make_models() -> dict:
    # n_unique_letters is left out: it carries the same information as has_repeat
    prep = lambda: [SimpleImputer(strategy="median")]   # hard_mode_share is NULL on 2022-11-30
    return {
        "mean baseline": make_pipeline(*prep(), DummyRegressor()),
        "linear regression": make_pipeline(*prep(), StandardScaler(), LinearRegression()),
        "random forest": make_pipeline(*prep(), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, random_state=SEED)),
        "gradient boosting": make_pipeline(*prep(), GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=SEED)),
    }


def scores(y, pred) -> dict:
    return {"rmse": root_mean_squared_error(y, pred), "mae": mean_absolute_error(y, pred), "r2": r2_score(y, pred)}


#cross-validation
def cross_validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    folds, importances = [], []
    for target in TARGETS:
        y = df[target].to_numpy()
        for group, cols in GROUPS.items():
            X = df[cols]
            for name, model in make_models().items():
                t = time.time()
                for k, (tr, te) in enumerate(cv.split(X)):
                    model.fit(X.iloc[tr], y[tr])
                    folds.append({"target": target, "features": group, "model": name, "fold": k,
                                  **scores(y[te], model.predict(X.iloc[te]))})
                    if group == "both" and name == "random forest":
                        imp = permutation_importance(model, X.iloc[te], y[te], n_repeats=10,
                                                     random_state=SEED, scoring="neg_root_mean_squared_error")
                        importances += [{"target": target, "fold": k, "feature": c, "rmse_increase": v}
                                        for c, v in zip(cols, imp.importances_mean)]
                r = pd.DataFrame(folds).query("target == @target and features == @group and model == @name")
                print(f"  {target:<9} {group:<10} {name:<17} RMSE {r.rmse.mean():.3f}  MAE {r.mae.mean():.3f}  "
                      f"R² {r.r2.mean():6.3f} ± {r.r2.std():.3f}  ({time.time() - t:.0f}s)")
    summary = (pd.DataFrame(folds).groupby(["target", "features", "model"], sort=False)
               .agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), mae=("mae", "mean"), mae_sd=("mae", "std"),
                    r2=("r2", "mean"), r2_sd=("r2", "std")).reset_index())
    imp = (pd.DataFrame(importances).groupby(["target", "feature"])["rmse_increase"]
           .agg(["mean", "std"]).reset_index().sort_values(["target", "mean"], ascending=[True, False]))
    return summary, imp


#k-means tiers on the human outcome (standardized avg_tries and pct_fail)
def kmeans_tiers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    Z = StandardScaler().fit_transform(df[TARGETS])
    sil, labels = [], {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
        labels[k] = km.labels_
        sil.append({"k": k, "silhouette": silhouette_score(Z, km.labels_), "inertia": km.inertia_})
    sil = pd.DataFrame(sil)
    best = int(sil.loc[sil.silhouette.idxmax(), "k"])
    # tiers ordered easy -> hard by mean avg_tries
    t = df.assign(cluster=labels[best])
    order = t.groupby("cluster")["avg_tries"].mean().sort_values().index
    t["tier"] = t["cluster"].map({c: i + 1 for i, c in enumerate(order)})
    tiers = (t.groupby("tier").agg(n=("word", "size"), avg_tries=("avg_tries", "mean"),
                                   pct_fail=("pct_fail", "mean"), zipf_freq=("zipf_freq", "mean"),
                                   has_repeat=("has_repeat", "mean"), neighbor_count=("neighbor_count", "mean"),
                                   mean_solver_guesses=("mean_solver_guesses", "mean"),
                                   example_words=("word", lambda w: ", ".join(w.iloc[:5])))
             .reset_index())
    return sil, tiers, best


#H3: human vs solver difficulty
def human_vs_solver(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, len(df), size=(N_BOOT, len(df)))
    rows = []
    for col in SOLVER_COLS:
        x, y = df[col].to_numpy(), df["avg_tries"].to_numpy()
        for method, f in [("pearson", pearsonr), ("spearman", spearmanr)]:
            r, p = f(x, y)
            boot = np.array([f(x[i], y[i])[0] for i in boot_idx])
            rows.append({"solver": col, "method": method, "r": r, "p_value": p,
                         "ci_low": np.nanpercentile(boot, 2.5), "ci_high": np.nanpercentile(boot, 97.5)})
    corr = pd.DataFrame(rows)

    # disagreement = human percentile rank minus solver percentile rank (mean of the three solvers)
    d = df[["puzzle_date", "word", "avg_tries", "pct_fail"] + SOLVER_COLS].copy()
    d["human_pct_rank"] = d["avg_tries"].rank(pct=True)
    d["solver_pct_rank"] = d["mean_solver_guesses"].rank(pct=True)
    d["disagreement"] = d["human_pct_rank"] - d["solver_pct_rank"]
    top = pd.concat([d.nlargest(10, "disagreement").assign(direction="harder for humans"),
                     d.nsmallest(10, "disagreement").assign(direction="harder for solvers")])
    return corr, top


#time holdout
def time_holdout(df: pd.DataFrame) -> pd.DataFrame:
    train, test = df[df.puzzle_month < HOLDOUT_FIRST_MONTH], df[df.puzzle_month >= HOLDOUT_FIRST_MONTH]
    rows = []
    for group, cols in GROUPS.items():
        for name, model in make_models().items():
            model.fit(train[cols], train["avg_tries"])
            rows.append({"features": group, "model": name, "n_train": len(train), "n_test": len(test),
                         **scores(test["avg_tries"], model.predict(test[cols]))})
    return pd.DataFrame(rows)


# main func
def main():
    print("1. Reading v_model_input")
    db = DB()
    df = db.query("SELECT * FROM v_model_input ORDER BY puzzle_date")
    if df.empty:
        sys.exit("ERROR: v_model_input is empty, run etl.py first")
    if df["mean_solver_guesses"].isna().any():
        sys.exit("ERROR: solver columns are missing in v_model_input, run solvers.py first")
    print(f"  {len(df)} puzzles; features: linguistic {LINGUISTIC}, context {CONTEXT}")
    RESULTS.mkdir(exist_ok=True)

    print(f"\n2. Cross-validation ({N_SPLITS}-fold x {N_REPEATS} repeats)")
    cv, imp = cross_validate(df)
    cv.to_csv(RESULTS / "cv_results.csv", index=False)
    imp.to_csv(RESULTS / "permutation_importance.csv", index=False)
    print("\n  permutation importance, random forest on both groups (RMSE increase when shuffled)")
    print(imp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n3. K-means tiers on avg_tries and pct_fail")
    sil, tiers, best = kmeans_tiers(df)
    sil.to_csv(RESULTS / "kmeans_silhouette.csv", index=False)
    tiers.to_csv(RESULTS / "kmeans_tiers.csv", index=False)
    print(sil.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n  best k = {best}")
    print(tiers.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print(f"\n4. Human vs solver difficulty (H3, {N_BOOT} bootstrap resamples)")
    corr, top = human_vs_solver(df)
    corr.to_csv(RESULTS / "h3_correlations.csv", index=False)
    top.to_csv(RESULTS / "h3_disagreements.csv", index=False)
    print(corr.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    cols = ["direction", "puzzle_date", "word", "avg_tries", "random_guesses", "greedy_guesses",
            "entropy_guesses", "disagreement"]
    print("\n" + top[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print(f"\n5. Time holdout (train months 1-{HOLDOUT_FIRST_MONTH - 1}, test {HOLDOUT_FIRST_MONTH}-12)")
    hold = time_holdout(df)
    hold.to_csv(RESULTS / "time_holdout.csv", index=False)
    print(hold.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\n  wrote cv_results, permutation_importance, kmeans_silhouette, kmeans_tiers, h3_correlations, "
          f"h3_disagreements, time_holdout (.csv) to {RESULTS}")
    print("\nDone.")


if __name__ == "__main__":
    main()
