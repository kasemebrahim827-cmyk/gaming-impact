import pandas as pd
import numpy as np


def audit_dataframe(df: pd.DataFrame, top_n_categories: int = 5, iqr_multiplier: float = 1.5) -> dict:
    """
    يفحص DataFrame بالكامل من ناحية جودة البيانات واحتياجات التنظيف ويعيد تقريراً منظماً.
    """
    report = {}

    
    report["shape"] = {
        "rows": df.shape[0],
        "columns": df.shape[1],
       
    }

    #duplecated row
    exact_dupes = int(df.duplicated().sum())
    report["duplicates"] = {
        "exact_duplicate_rows": exact_dupes,
        "exact_duplicate_pct": round((exact_dupes / len(df)) * 100, 2) if len(df) > 0 else 0.0,
    }

    #clumn if emputy or same value 
    empty_cols = [col for col in df.columns if df[col].isna().all()]
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    report["structural_issues"] = {
        "completely_empty_columns": empty_cols,
        "constant_or_single_value_columns": constant_cols,
    }

    #cheak coulmns each coulm alone 
    columns_report = {}

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        null_pct = round((null_count / len(df)) * 100, 2) if len(df) > 0 else 0.0

        col_info = {
            "dtype": str(series.dtype),
            "missing_count": null_count,
            "missing_pct": null_pct,
            "unique_values_non_null": int(series.nunique(dropna=True)),
        }

        #cheak the iqr =>outliear 
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            clean_num = series.dropna()
            if len(clean_num) >= 4:
                q1 = clean_num.quantile(0.25)
                q3 = clean_num.quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - iqr_multiplier * iqr
                upper_bound = q3 + iqr_multiplier * iqr
                outliers = clean_num[(clean_num < lower_bound) | (clean_num > upper_bound)]

                col_info["numeric_summary"] = {
                    "min": clean_num.min(),
                    "median": clean_num.median(),
                    "max": clean_num.max(),
                    "iqr_outliers_count": int(len(outliers)),
                    "iqr_lower_bound": lower_bound,
                    "iqr_upper_bound": upper_bound,
                }

        #cheak catigorical columns 
        if series.dtype == "object" or pd.api.types.is_string_dtype(series):
            non_null_str = series.dropna().astype(str)

            whitespace_issues = int((non_null_str != non_null_str.str.strip()).sum())
            blank_strings = int((non_null_str.str.strip() == "").sum())
            case_variants = int(
                non_null_str.nunique() - non_null_str.str.lower().nunique()
            )

            # محاولة اكتشاف أرقام مخزنة كنصوص
            numeric_convertible = pd.to_numeric(non_null_str, errors="coerce").notna().sum()
            numeric_convertible_pct = round(
                (numeric_convertible / len(non_null_str)) * 100, 2
            ) if len(non_null_str) > 0 else 0.0

            col_info["text_quality"] = {
                "leading_or_trailing_whitespace": whitespace_issues,
                "empty_or_space_only_strings": blank_strings,
                "case_mismatch_variants": max(0, case_variants),
                "looks_like_numeric_pct": numeric_convertible_pct,
                "top_values": series.value_counts(dropna=False).head(top_n_categories).to_dict(),
            }

        columns_report[col] = col_info

    report["columns"] = columns_report
    return report