"""Reusable modules for EDA and Feature Engineering."""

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
]
