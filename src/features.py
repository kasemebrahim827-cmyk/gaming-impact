"""Leakage-free feature engineering and preprocessing utilities for CGPA prediction."""

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LINEAR_NUM_FEATURES = [
    "age",
    "high_school_result",
    "is_hs_perfect",
    "daily_gaming_hours",
    "family_friends_time",
    "gaming_years",
    "gaming_life_ratio",
    "gaming_to_social_ratio",
    "bedtime_from_midnight",
    "sleep_hour_sin",
    "sleep_hour_cos",
    "is_late_sleeper",
    "plays_mobile",
    "plays_pc",
    "platform_count",
    "is_male",
    "is_masters",
    "attend_morning_class_bin",
    "read_newspaper_bin",
    "fatigue_bin",
    "stress_relief_bin",
    "wears_glasses_bin",
    "plays_paid_games",
    "feeling_complete_excited_bin",
    "feeling_no_gaming_score",
    "academic_habit_score",
    "gaming_dependency_proxy",
]

NOMINAL_CAT_FEATURES = [
    "addicted_game_type",
    "feeling_fail_last_level",
]


def to_binary_flag(
    series: pd.Series,
    positive_values: set[str],
    col_name: str,
    verbose: bool = True,
) -> pd.Series:
    """Case-insensitive binary mapper that warns on unexpected or collapsed values."""
    norm = series.astype(str).str.strip().str.lower()
    pos_norm = {v.strip().lower() for v in positive_values}
    unique_vals = set(norm.dropna().unique())
    if verbose and len(unique_vals) > 2:
        print(
            f"[Notice] '{col_name}' has >2 unique values {sorted(unique_vals)}; "
            f"mapping {pos_norm} -> 1, others -> 0."
        )
    mapped = norm.isin(pos_norm).astype(int)
    if len(unique_vals) > 1 and mapped.nunique() < 2:
        raise ValueError(
            f"Column '{col_name}' collapsed to constant {mapped.iloc[0]}! "
            f"Observed values: {sorted(unique_vals)}, positive_values: {sorted(pos_norm)}"
        )
    return mapped


def engineer_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Create domain-driven, target-leakage-free features from cleaned student gaming data.

    Note: Never uses the target (`cgpa`) in any transformation so it is safe to run
    prior to or inside train/test workflows.
    """
    df_fe = df.copy()

    # 1. Sleep Time (12h + AM/PM -> 24h & Cyclical Encoding)
    period_norm = df_fe["sleep_period"].astype(str).str.strip().str.upper()
    hour_12_mod = df_fe["sleep_time_12h"] % 12
    df_fe["sleep_hour_24"] = np.where(period_norm == "PM", hour_12_mod + 12, hour_12_mod)

    # Center bedtime around midnight: 22:00 -> -2, 23:00 -> -1, 00:00 -> 0, 02:00 -> +2
    df_fe["bedtime_from_midnight"] = np.where(
        df_fe["sleep_hour_24"] >= 18,
        df_fe["sleep_hour_24"] - 24,
        df_fe["sleep_hour_24"],
    )
    df_fe["sleep_hour_sin"] = np.sin(2 * np.pi * df_fe["sleep_hour_24"] / 24.0)
    df_fe["sleep_hour_cos"] = np.cos(2 * np.pi * df_fe["sleep_hour_24"] / 24.0)
    df_fe["is_late_sleeper"] = (df_fe["bedtime_from_midnight"] >= 1).astype(int)

    # 2. Gaming Experience & Lifestyle Balance
    df_fe["gaming_years"] = (df_fe["age"] - df_fe["start_gaming_age"]).clip(lower=0)
    df_fe["gaming_life_ratio"] = df_fe["gaming_years"] / df_fe["age"].replace(0, np.nan)
    df_fe["is_heavy_gamer"] = (df_fe["daily_gaming_hours"] > 3).astype(int)
    df_fe["gaming_to_social_ratio"] = df_fe["daily_gaming_hours"] / (
        df_fe["family_friends_time"] + 1.0
    )
    df_fe["social_minus_gaming"] = (
        df_fe["family_friends_time"] - df_fe["daily_gaming_hours"]
    )

    # 3. Multi-Platform Decomposition
    platform_norm = df_fe["platform"].astype(str).str.lower()
    df_fe["plays_mobile"] = platform_norm.str.contains("mobile", regex=False).astype(int)
    df_fe["plays_pc"] = platform_norm.str.contains("pc", regex=False).astype(int)
    df_fe["platform_count"] = df_fe["plays_mobile"] + df_fe["plays_pc"]

    # 4. Prior Academic Features (strictly from high_school_result)
    df_fe["hs_pct_score"] = df_fe["high_school_result"] / 5.0
    df_fe["high_school_result_sq"] = df_fe["high_school_result"] ** 2
    df_fe["is_hs_perfect"] = (df_fe["high_school_result"] >= 5.0).astype(int)

    # 5. Clean Binary & Ordinal Encodings
    df_fe["is_male"] = to_binary_flag(df_fe["gender"], {"male"}, "gender", verbose)
    df_fe["is_masters"] = to_binary_flag(
        df_fe["education_level"],
        {"master's level", "masters level", "master"},
        "education_level",
        verbose,
    )
    df_fe["attend_morning_class_bin"] = to_binary_flag(
        df_fe["attend_morning_class"],
        {"yes", "y", "1", "true"},
        "attend_morning_class",
        verbose,
    )
    df_fe["read_newspaper_bin"] = to_binary_flag(
        df_fe["read_newspaper"],
        {"regular", "yes", "y", "1", "true"},
        "read_newspaper",
        verbose,
    )
    df_fe["fatigue_bin"] = to_binary_flag(
        df_fe["fatigue"], {"yes", "y", "1", "true"}, "fatigue", verbose
    )
    df_fe["stress_relief_bin"] = to_binary_flag(
        df_fe["stress_relief"], {"yes", "y", "1", "true"}, "stress_relief", verbose
    )
    df_fe["wears_glasses_bin"] = to_binary_flag(
        df_fe["wears_glasses"], {"yes", "y", "1", "true"}, "wears_glasses", verbose
    )
    df_fe["plays_paid_games"] = to_binary_flag(
        df_fe["most_played_game_type"], {"paid"}, "most_played_game_type", verbose
    )
    df_fe["feeling_complete_excited_bin"] = to_binary_flag(
        df_fe["feeling_complete_level"],
        {"excited"},
        "feeling_complete_level",
        verbose,
    )

    feeling_map = {"negative": -1, "neutral": 0, "positive": 1}
    feeling_norm = df_fe["feeling_no_gaming"].astype(str).str.strip().str.lower()
    unknown_feelings = set(feeling_norm.unique()) - set(feeling_map.keys())
    if verbose and unknown_feelings:
        print(
            f"[Notice] Unmapped 'feeling_no_gaming' values found: {unknown_feelings} -> defaulted to 0."
        )
    df_fe["feeling_no_gaming_score"] = feeling_norm.map(feeling_map).fillna(0).astype(int)

    # 6. Composite Behavioral Indices
    df_fe["academic_habit_score"] = (
        df_fe["attend_morning_class_bin"]
        + df_fe["read_newspaper_bin"]
        - df_fe["fatigue_bin"]
        - df_fe["is_late_sleeper"]
    )
    df_fe["gaming_dependency_proxy"] = (
        df_fe["is_heavy_gamer"]
        + df_fe["fatigue_bin"]
        + (1 - df_fe["attend_morning_class_bin"])
        + (df_fe["feeling_no_gaming_score"] == -1).astype(int)
    )

    return df_fe


def audit_multicollinearity(
    df: pd.DataFrame, features: Sequence[str], threshold: float = 0.85
) -> pd.DataFrame:
    """Return pairs of numeric predictors whose absolute Pearson correlation >= threshold."""
    corr_mat = df[list(features)].corr().abs()
    upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
    pairs = [
        {
            "feature_1": col,
            "feature_2": row,
            "abs_pearson_r": round(float(upper.loc[row, col]), 4),
        }
        for col in upper.columns
        for row in upper.index
        if pd.notna(upper.loc[row, col]) and upper.loc[row, col] >= threshold
    ]
    if not pairs:
        return pd.DataFrame(columns=["feature_1", "feature_2", "abs_pearson_r"])
    return pd.DataFrame(pairs).sort_values("abs_pearson_r", ascending=False).reset_index(drop=True)


def build_preprocessor(
    num_features: Optional[Sequence[str]] = None,
    cat_features: Optional[Sequence[str]] = None,
) -> ColumnTransformer:
    """Build an unfitted, leakage-safe ColumnTransformer for regression modeling."""
    num_cols = list(num_features) if num_features is not None else LINEAR_NUM_FEATURES
    cat_cols = list(cat_features) if cat_features is not None else NOMINAL_CAT_FEATURES

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first")),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
