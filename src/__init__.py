"""Reusable modules for EDA, Feature Engineering, and Modeling."""

from .eda_utils import (
    compute_numeric_correlations,
    plot_categorical_grid,
    plot_categorical_vs_target_grid,
    plot_continuous_distribution,
    plot_discrete_distribution,
    summarize_iqr_outliers,
    test_categorical_vs_target,
)
from .features import (
    LINEAR_NUM_FEATURES,
    NOMINAL_CAT_FEATURES,
    audit_multicollinearity,
    build_preprocessor,
    engineer_features,
    to_binary_flag,
)
from .modeling import (
    RAW_CAT_FEATURES,
    RAW_NUM_FEATURES,
    build_raw_preprocessor,
    compare_raw_vs_engineered,
    compute_permutation_importance_df,
    evaluate_models_cv,
    evaluate_train_test,
    get_candidate_models,
    plot_regression_diagnostics,
    stratified_continuous_split,
    tune_candidate_models,
)

__all__ = [
    "summarize_iqr_outliers",
    "plot_continuous_distribution",
    "plot_discrete_distribution",
    "plot_categorical_grid",
    "plot_categorical_vs_target_grid",
    "compute_numeric_correlations",
    "test_categorical_vs_target",
    "to_binary_flag",
    "engineer_features",
    "audit_multicollinearity",
    "build_preprocessor",
    "LINEAR_NUM_FEATURES",
    "NOMINAL_CAT_FEATURES",
    "RAW_NUM_FEATURES",
    "RAW_CAT_FEATURES",
    "build_raw_preprocessor",
    "stratified_continuous_split",
    "get_candidate_models",
    "evaluate_models_cv",
    "compare_raw_vs_engineered",
    "tune_candidate_models",
    "evaluate_train_test",
    "plot_regression_diagnostics",
    "compute_permutation_importance_df",
]
