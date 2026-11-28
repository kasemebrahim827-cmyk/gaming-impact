"""Exploratory Data Analysis (EDA) statistical and visualization utilities."""

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


def summarize_iqr_outliers(series: pd.Series) -> dict:
    """Compute 1.5xIQR bounds and return an outlier summary dictionary."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = (series < lower) | (series > upper)
    return {
        "Q1": round(float(q1), 4),
        "Q3": round(float(q3), 4),
        "IQR": round(float(iqr), 4),
        "lower_bound": round(float(lower), 4),
        "upper_bound": round(float(upper), 4),
        "n_outliers": int(mask.sum()),
        "pct_outliers": round(float(mask.mean() * 100), 2),
        "outlier_values": sorted(series[mask].tolist())[:15],
    }


def plot_continuous_distribution(data: pd.DataFrame, col: str, bins: int = 20) -> None:
    """Plot histogram + KDE (with mean/median lines) and boxplot side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    sns.histplot(data=data, x=col, bins=bins, kde=True, ax=axes[0], color="#4C72B0")
    axes[0].axvline(
        data[col].mean(),
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean: {data[col].mean():.2f}",
    )
    axes[0].axvline(
        data[col].median(),
        color="darkorange",
        linestyle="-.",
        linewidth=1.5,
        label=f"Median: {data[col].median():.2f}",
    )
    axes[0].set_title(f"{col} — Distribution")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    sns.boxplot(data=data, x=col, ax=axes[1], color="#4C72B0")
    axes[1].set_title(f"{col} — Boxplot")

    plt.tight_layout()
    plt.show()


def plot_discrete_distribution(data: pd.DataFrame, col: str) -> None:
    """Plot an integer-aligned countplot (no artificial gaps) and boxplot."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    order = sorted(data[col].dropna().unique())#whart is mean this line 
    sns.countplot(data=data, x=col, order=order, ax=axes[0], color="#4C72B0")
    axes[0].set_title(f"{col} — Frequency Distribution")
    axes[0].set_ylabel("Count")
    #fiting the size it 
    for p in axes[0].patches:
        h = int(p.get_height())
        if h > 0:
            axes[0].annotate(
                f"{h}",
                (p.get_x() + p.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    #drae the box blot 
    sns.boxplot(data=data, x=col, ax=axes[1], color="#4C72B0")
    axes[1].set_title(f"{col} — Boxplot")

    plt.tight_layout()
    plt.show()


def plot_categorical_grid(
    data: pd.DataFrame, cols: Sequence[str], ncols: int = 3
) -> None:#what is mean ->None
    """Plot annotated horizontal countplots for a sequence of categorical columns."""
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    total = len(data)

    for idx, col in enumerate(cols):
        ax = axes[idx]
        order = data[col].value_counts().index
        sns.countplot(data=data, y=col, order=order, ax=ax, color="#4C72B0")
        ax.set_title(col)
        ax.set_xlabel("Count")
        ax.set_ylabel("")
        for p in ax.patches:
            w = int(p.get_width())
            ax.annotate(
                f"{w} ({w / total:.1%})",
                (w, p.get_y() + p.get_height() / 2),
                ha="left",
                va="center",
                fontsize=8,
                xytext=(3, 0),
                textcoords="offset points",
            )
        ax.set_xlim(right=ax.get_xlim()[1] * 1.22)

    for idx in range(len(cols), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.show()


def compute_numeric_correlations(
    data: pd.DataFrame,
    features: Sequence[str],
    target: str = "cgpa",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute Pearson and Spearman correlations with exact p-values against target."""
    rows = []
    for col in features:
        valid = data[[col, target]].dropna()
        if len(valid) < 3 or valid[col].nunique() < 2:
            rows.append(
                {
                    "feature": col,
                    "n": len(valid),
                    "pearson_r": np.nan,
                    "pearson_p": np.nan,
                    "spearman_r": np.nan,
                    "spearman_p": np.nan,
                }
            )
            continue
        pr, pp = stats.pearsonr(valid[col], valid[target])
        sr, sp = stats.spearmanr(valid[col], valid[target])
        rows.append(
            {
                "feature": col,
                "n": len(valid),
                "pearson_r": pr,
                "pearson_p": pp,
                "spearman_r": sr,
                "spearman_p": sp,
            }
        )

    res = pd.DataFrame(rows)
    res["abs_spearman"] = res["spearman_r"].abs()
    res[f"sig_pearson_{alpha}"] = res["pearson_p"] < alpha
    res[f"sig_spearman_{alpha}"] = res["spearman_p"] < alpha
    return (
        res.sort_values("abs_spearman", ascending=False)
        .drop(columns=["abs_spearman"])
        .reset_index(drop=True)
    )


def test_categorical_vs_target(
    data: pd.DataFrame,
    features: Sequence[str],
    target: str = "cgpa",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run parametric and non-parametric group tests for categorical features vs target."""
    rows = []
    for col in features:
        grouped = [
            g[target].dropna().values
            for _, g in data.groupby(col, observed=False)
            if len(g[target].dropna()) > 0
        ]
        k = len(grouped)
        if k < 2:
            continue

        all_vals = np.concatenate(grouped)
        grand_mean = np.mean(all_vals)
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in grouped)
        ss_total = sum((all_vals - grand_mean) ** 2)
        eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0

        if k == 2:
            param_stat, param_p = stats.ttest_ind(
                grouped[0], grouped[1], equal_var=False
            )
            nonparam_stat, nonparam_p = stats.mannwhitneyu(
                grouped[0], grouped[1], alternative="two-sided"
            )
            test_name = "Welch t / Mann-Whitney U"
        else:
            param_stat, param_p = stats.f_oneway(*grouped)
            nonparam_stat, nonparam_p = stats.kruskal(*grouped)
            test_name = "ANOVA / Kruskal-Wallis"

        rows.append(
            {
                "feature": col,
                "n_groups": k,
                "tests": test_name,
                "param_stat": float(param_stat),
                "param_p": float(param_p),
                "nonparam_stat": float(nonparam_stat),
                "nonparam_p": float(nonparam_p),
                "eta_squared": eta_sq,
                f"sig_nonparam_{alpha}": float(nonparam_p) < alpha,
            }
        )

    return pd.DataFrame(rows).sort_values("nonparam_p").reset_index(drop=True)


def plot_categorical_vs_target_grid(
    data: pd.DataFrame,
    cat_test_df: pd.DataFrame,
    target: str = "cgpa",
    ncols: int = 3,
) -> None:
    """Plot a grid of boxplots (with mean diamonds) ordered by non-parametric p-value."""
    features = cat_test_df["feature"].tolist()
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for idx, col in enumerate(features):
        ax = axes[idx]
        order = (
            data.groupby(col, observed=False)[target]
            .median()
            .sort_values(ascending=False)
            .index
        )
        sns.boxplot(
            data=data,
            x=col,
            y=target,
            order=order,
            ax=ax,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": "crimson",
                "markeredgecolor": "black",
                "markersize": 5,
            },
        )
        p_val = cat_test_df.loc[cat_test_df["feature"] == col, "nonparam_p"].values[0]
        ax.set_title(f"{col} (p = {p_val:.4f})")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)

    for idx in range(len(features), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.show()
