#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Land-cover transitions and linear erosion in urban areas of Sao Paulo State:
interpretable CART models for two spatial units
(HCA = hydrological contributing area; B100 = 100 m buffer).

Reproduces the analyses of the manuscript:
  1. Data preparation (row-normalised proportions of 25 transition classes)
  2. Exploratory analysis (descriptive statistics, Pearson, Spearman, Mann-Whitney U)
  3. CART tuning (RandomizedSearchCV, recall) and hold-out validation
  4. Interpretation (tree plots, Gini importance)
  5. Additional analyses: repeated cross-validation, comparison with a
     2010-only reference model, HCA-area-only model, permutation importance
     and root-split stability

Usage
-----
    python erosion_transition_cart.py \
        --hca data/d_HCA.csv --b100 data/d_B100.csv --out results

Requirements: pandas, numpy, scipy, scikit-learn, matplotlib
All random procedures use fixed seeds (see SEED and the calls below).
"""
import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, randint, spearmanr, t as t_dist, uniform
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore")
SEED = 42

# MapBiomas transition code (initial class x 100 + final class) -> short name
# FO forest, HS shrubland, FA agriculture, NV non-vegetated, WA water
CLASS_NAMES = {
    "VALUE_101": "FO_FO", "VALUE_110": "FO_HS", "VALUE_114": "FO_FA",
    "VALUE_122": "FO_NV", "VALUE_126": "FO_WA",
    "VALUE_1001": "HS_FO", "VALUE_1010": "HS_HS", "VALUE_1014": "HS_FA",
    "VALUE_1022": "HS_NV", "VALUE_1026": "HS_WA",
    "VALUE_1401": "FA_FO", "VALUE_1410": "FA_HS", "VALUE_1414": "FA_FA",
    "VALUE_1422": "FA_NV", "VALUE_1426": "FA_WA",
    "VALUE_2201": "NV_FO", "VALUE_2210": "NV_HS", "VALUE_2214": "NV_FA",
    "VALUE_2222": "NV_NV", "VALUE_2226": "NV_WA",
    "VALUE_2601": "WA_FO", "VALUE_2610": "WA_HS", "VALUE_2614": "WA_FA",
    "VALUE_2622": "WA_NV", "VALUE_2626": "WA_WA",
}
SEARCH_SPACE = {
    "max_depth": randint(5, 10),
    "min_samples_split": randint(25, 50),
    "min_samples_leaf": randint(10, 30),
    "min_impurity_decrease": uniform(0.001, 0.009),
}


# ----------------------------------------------------------------------------
# 1. Data preparation
# ----------------------------------------------------------------------------
def load_dataset(path):
    """Return (X proportions, y, unit area in m2). Rows of X sum to 1."""
    df = pd.read_csv(path).rename(columns=CLASS_NAMES)
    cols = list(CLASS_NAMES.values())
    area = df[cols].sum(axis=1)
    X = df[cols].div(area, axis=0)
    return X, df["Class"].values, area.values


def composition_2010(X):
    """2010-only reference: sum each transition over its initial class."""
    return pd.DataFrame(
        {f"LC2010_{k}": X[[c for c in X if c.endswith("_" + k)]].sum(axis=1)
         for k in ["FO", "HS", "FA", "NV", "WA"]})


def new_tree(params=None):
    p = dict(params or {})
    return DecisionTreeClassifier(random_state=SEED, criterion="gini",
                                  class_weight="balanced", **p)


# ----------------------------------------------------------------------------
# 2. Exploratory analysis
# ----------------------------------------------------------------------------
def exploratory(X, y, unit, out):
    X.describe().T.round(3).to_csv(f"{out}/descriptive_{unit}.csv")
    rows = []
    for c in X.columns:
        x = X[c].values
        if x.std() == 0:  # constant predictor: correlations undefined, no difference between groups
            rows.append((c, np.nan, np.nan, 1.0))
            continue
        rows.append((c, pearsonr(x, y)[0], spearmanr(x, y)[0],
                     mannwhitneyu(x[y == 1], x[y == 0])[1]))
    tab = pd.DataFrame(rows, columns=["class", "pearson", "spearman", "mannwhitney_p"])
    tab.to_csv(f"{out}/correlations_{unit}.csv", index=False)
    # correlation among predictors (supplementary figures)
    for method in ["pearson", "spearman"]:
        corr = X.corr(method=method)
        corr.to_csv(f"{out}/predictor_corr_{method}_{unit}.csv")
    return tab


# ----------------------------------------------------------------------------
# 3. Tuning and hold-out validation
# ----------------------------------------------------------------------------
def tune_and_validate(X, y, unit, out):
    X_tt, X_val, y_tt, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    search = RandomizedSearchCV(
        new_tree(), SEARCH_SPACE, n_iter=50, cv=5, scoring="recall",
        refit="recall", n_jobs=-1, random_state=SEED)
    search.fit(X_tt, y_tt)
    best = search.best_estimator_
    print(f"[{unit}] best params: {search.best_params_}")
    print(f"[{unit}] best CV recall: {search.best_score_:.4f}")

    pred = best.predict(X_val)
    proba = best.predict_proba(X_val)[:, 1]
    cm = confusion_matrix(y_val, pred)
    tn, fp, fn, tp = cm.ravel()
    auc = roc_auc_score(y_val, proba)
    print(f"[{unit}] confusion matrix [[TN FP][FN TP]]:\n{cm}")
    print(classification_report(y_val, pred, target_names=["Non-erosion", "Erosion"]))
    print(f"[{unit}] specificity {tn / (tn + fp):.3f}  ROC AUC {auc:.5f}")

    pd.DataFrame({
        "metric": ["TP", "FN", "FP", "TN", "accuracy", "precision_erosion",
                   "recall_erosion", "specificity", "f1_erosion", "roc_auc",
                   "cv_recall_best", "n_train_test", "n_validation"],
        "value": [tp, fn, fp, tn, (tp + tn) / cm.sum(), tp / (tp + fp),
                  tp / (tp + fn), tn / (tn + fp), 2 * tp / (2 * tp + fp + fn), auc,
                  search.best_score_, len(y_tt), len(y_val)],
    }).to_csv(f"{out}/validation_metrics_{unit}.csv", index=False)
    pd.Series(search.best_params_).to_csv(f"{out}/best_params_{unit}.csv", header=["value"])

    # figures: confusion matrix, ROC, tree, importance
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="coolwarm")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center")
    ax.set_xticks([0, 1], ["No erosion", "Erosion"])
    ax.set_yticks([0, 1], ["No erosion", "Erosion"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"d_{unit}")
    fig.tight_layout(); fig.savefig(f"{out}/confusion_{unit}.png", dpi=300); plt.close(fig)

    fpr, tpr, _ = roc_curve(y_val, proba)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})"); ax.plot([0, 1], [0, 1], "r--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"d_{unit}"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(f"{out}/roc_{unit}.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 7))
    plot_tree(best, feature_names=list(X.columns), class_names=["Non-erosion", "Erosion"],
              filled=True, rounded=True, node_ids=True, ax=ax, fontsize=8)
    fig.savefig(f"{out}/tree_{unit}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    imp = pd.DataFrame({"feature": X.columns, "importance": best.feature_importances_})
    imp["relative_importance"] = imp.importance / imp.importance.max()
    imp = imp.sort_values("importance", ascending=False)
    imp.to_csv(f"{out}/gini_importance_{unit}.csv", index=False)
    top = imp[imp.importance > 0].iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].barh(top.feature, top.importance, color="skyblue"); axes[0].set_xlabel("Importance")
    axes[1].barh(top.feature, top.relative_importance, color="salmon")
    axes[1].set_xlabel("Relative importance")
    fig.tight_layout(); fig.savefig(f"{out}/importance_{unit}.png", dpi=300); plt.close(fig)
    print(imp.head(5).round(3).to_string(index=False))

    return dict(params=search.best_params_, best=best, X_tt=X_tt, X_val=X_val,
                y_tt=y_tt, y_val=y_val)


# ----------------------------------------------------------------------------
# 5. Additional analyses
# ----------------------------------------------------------------------------
def repeated_cv(models, y, params, folds):
    """models: {name: (X, params_key)}. Returns {name: array(n_folds x 5)}"""
    res = {}
    for name, (X, key) in models.items():
        R = []
        for tr, te in folds:
            m = new_tree(params[key]).fit(X.iloc[tr], y[tr])
            pr = m.predict(X.iloc[te]); pb = m.predict_proba(X.iloc[te])[:, 1]
            tn, fp, fn, tp = confusion_matrix(y[te], pr).ravel()
            R.append([roc_auc_score(y[te], pb), tp / (tp + fn), tn / (tn + fp),
                      tp / max(tp + fp, 1), (tp + tn) / len(te)])
        res[name] = np.array(R)
    return res


def corrected_ttest(d, test_train_ratio=0.25):
    """Nadeau & Bengio (2003) corrected resampled t-test on paired differences."""
    var = d.var(ddof=1) * (1 / len(d) + test_train_ratio)
    t = d.mean() / np.sqrt(var)
    return t, 2 * (1 - t_dist.cdf(abs(t), len(d) - 1))


def additional_analyses(Xs, y, area_hca, fits, out):
    params = {"HCA": fits["HCA"]["params"], "B100": fits["B100"]["params"]}
    sets = {
        "HCA_25_transitions": (Xs["HCA"], "HCA"),
        "HCA_2010_only": (composition_2010(Xs["HCA"]), "HCA"),
        "HCA_area_only": (pd.DataFrame({"log_area": np.log(area_hca)}), "HCA"),
        "B100_25_transitions": (Xs["B100"], "B100"),
        "B100_2010_only": (composition_2010(Xs["B100"]), "B100"),
    }

    # 5.1 repeated stratified 5-fold cross-validation (10 repeats = 50 folds)
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=1)
                 .split(Xs["HCA"], y))
    res = repeated_cv(sets, y, params, folds)
    rows = []
    for name, R in res.items():
        rows.append([name, R[:, 0].mean(), R[:, 0].std(), R[:, 1].mean(),
                     R[:, 2].mean(), R[:, 3].mean(), R[:, 4].mean()])
    cv_tab = pd.DataFrame(rows, columns=["model", "auc_mean", "auc_sd", "recall",
                                         "specificity", "precision", "accuracy"]).round(3)
    cv_tab.to_csv(f"{out}/repeated_cv_table.csv", index=False)
    print("\nRepeated cross-validation (10 x 5 folds)\n", cv_tab.to_string(index=False))

    # paired differences, corrected resampled t-test (HCA vs B100, 25 transitions)
    d = res["HCA_25_transitions"] - res["B100_25_transitions"]
    lines = []
    for i, n in enumerate(["AUC", "recall", "specificity", "precision", "accuracy"]):
        t, p = corrected_ttest(d[:, i])
        lines.append(f"HCA - B100 | {n}: diff {d[:, i].mean():+.3f}, corrected t-test p = {p:.3f}")
    print("\n".join(lines))

    # 5.2 bootstrap of AUC differences on out-of-fold predictions (one 5-fold run)
    skf = StratifiedKFold(5, shuffle=True, random_state=7)
    keys = ["HCA_25_transitions", "B100_25_transitions", "HCA_2010_only", "B100_2010_only"]
    oof = {k: cross_val_predict(new_tree(params[sets[k][1]]), sets[k][0], y, cv=skf,
                                method="predict_proba")[:, 1] for k in keys}
    rng = np.random.default_rng(0)
    n = len(y)

    def boot_diff(a, b, reps=2000):
        out_ = []
        for _ in range(reps):
            i = rng.integers(0, n, n)
            if len(set(y[i])) < 2:
                continue
            out_.append(roc_auc_score(y[i], oof[a][i]) - roc_auc_score(y[i], oof[b][i]))
        return np.mean(out_), np.percentile(out_, [2.5, 97.5])

    brows = []
    for a, b in [("HCA_25_transitions", "B100_25_transitions"),
                 ("HCA_25_transitions", "HCA_2010_only"),
                 ("B100_25_transitions", "B100_2010_only")]:
        m, ci = boot_diff(a, b)
        brows.append([a, b, m, ci[0], ci[1]])
    btab = pd.DataFrame(brows, columns=["model_a", "model_b", "auc_diff_mean",
                                        "ci95_low", "ci95_high"]).round(3)
    btab.to_csv(f"{out}/bootstrap_auc_differences.csv", index=False)
    print("\nBootstrap AUC differences (out-of-fold)\n", btab.to_string(index=False))

    # 5.3 permutation importance on the validation set + root-split stability
    prow = []
    for unit in ["HCA", "B100"]:
        f = fits[unit]
        m = new_tree(f["params"]).fit(f["X_tt"], f["y_tt"])
        pi = permutation_importance(m, f["X_val"], f["y_val"], scoring="roc_auc",
                                    n_repeats=50, random_state=0)
        s = pd.Series(pi.importances_mean, f["X_val"].columns).sort_values(ascending=False)
        s.head(10).round(3).to_csv(f"{out}/permutation_importance_{unit}.csv", header=["auc_decrease"])
        roots = []
        for _ in range(200):
            i = rng.integers(0, len(f["X_tt"]), len(f["X_tt"]))
            mm = new_tree(f["params"]).fit(f["X_tt"].iloc[i], f["y_tt"][i])
            roots.append(f["X_tt"].columns[mm.tree_.feature[0]])
        freq = pd.Series(roots).value_counts(normalize=True).round(2)
        freq.to_csv(f"{out}/root_split_frequency_{unit}.csv", header=["frequency"])
        print(f"\n[{unit}] permutation importance (AUC decrease):\n{s.head(5).round(3).to_string()}")
        print(f"[{unit}] root split frequency over 200 bootstrap refits: {freq.to_dict()}")

    # 5.4 HCA size by class
    ha = pd.DataFrame({"area_ha": area_hca / 1e4, "Class": y})
    st = ha.groupby("Class").area_ha.agg(["mean", "median"]).round(2)
    st.to_csv(f"{out}/hca_area_by_class.csv")
    print("\nHCA area by class (ha; 0 = non-erosion, 1 = erosion)\n", st.to_string())


def hca_vs_b100_context(X_hca, X_b100, y, out):
    """Compare the proportion of selected classes between the two units for the same
    sites. Because each site is measured in both units the data are paired:
    Wilcoxon signed-rank test (HCA - B100) within erosion and non-erosion sites, and
    Mann-Whitney U test of the paired differences between erosion and non-erosion
    sites (does the HCA-buffer difference depend on erosion status?)."""
    from scipy.stats import wilcoxon
    rows = []
    for c in ["FO_FO", "FA_FA", "FA_NV", "NV_NV", "WA_WA", "FA_FO"]:
        d = (X_hca[c] - X_b100[c]).values
        r = {"class": c}
        for g, name in [(1, "erosion"), (0, "non_erosion")]:
            dd = d[y == g]
            nz = dd[dd != 0]
            r[f"{name}_mean_HCA"] = X_hca[c].values[y == g].mean()
            r[f"{name}_mean_B100"] = X_b100[c].values[y == g].mean()
            r[f"{name}_mean_diff"] = dd.mean()
            r[f"{name}_n_nonzero_diff"] = len(nz)
            r[f"{name}_wilcoxon_p"] = wilcoxon(nz).pvalue if len(nz) else np.nan
        r["interaction_mannwhitney_p"] = mannwhitneyu(d[y == 1], d[y == 0]).pvalue
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{out}/hca_vs_b100_context.csv", index=False)
    print("\nHCA vs B100 class proportions (paired tests)\n", tab.round(4).to_string(index=False))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hca", default="data/d_HCA.csv")
    ap.add_argument("--b100", default="data/d_B100.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X_hca, y, area_hca = load_dataset(args.hca)
    X_b100, y_b, _ = load_dataset(args.b100)
    assert (y == y_b).all(), "Both datasets must contain the same sites in the same order"
    print(f"Sites: {len(y)} (erosion = {int(y.sum())}, non-erosion = {int((y == 0).sum())})")
    Xs = {"HCA": X_hca, "B100": X_b100}

    for unit, X in Xs.items():
        exploratory(X, y, unit, args.out)

    fits = {}
    for unit, X in Xs.items():
        print(f"\n===== d_{unit} =====")
        fits[unit] = tune_and_validate(X, y, unit, args.out)

    additional_analyses(Xs, y, area_hca, fits, args.out)
    hca_vs_b100_context(X_hca, X_b100, y, args.out)
    print(f"\nAll outputs written to: {args.out}/")


if __name__ == "__main__":
    main()
