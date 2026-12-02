import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(file_path):
    """Load dataset from CSV file."""
    return pd.read_csv(file_path)


def basic_stats(data):
    """Return basic info about the dataset."""
    return {
        "head": data.head(),
        "tail": data.tail(),
        "sample": data.sample(5, random_state=42),
        "info": data.info(),
        "shape": data.shape,
        "columns": data.columns,
        "dtypes": data.dtypes
    }


def dataset_analysis(data):
    """Analyze dataset column value counts."""
    return data['dataset'].value_counts()


def diagnosis_analysis(data):
    """Analyze diagnosis target (num)."""
    return {
        "counts": data["num"].value_counts(dropna=False),
        "proportions": data["num"].value_counts(normalize=True, dropna=False)
    }


def feature_metadata_target_definitions():
    """Return feature, metadata, and target column definitions."""
    features = [
        "age", "sex", "cp", "trestbps", "chol", "fbs",
        "restecg", "thalch", "exang", "oldpeak",
        "slope", "ca", "thal"
    ]
    metadata = ["id", "dataset"]
    target = "num"
    return features, metadata, target


def categorical_value_counts(data, columns=None):
    """Count distinct categorical values for specified columns."""
    if columns is None:
        columns = ["sex", "cp", "restecg", "slope", "thal"]
    results = {}
    for col in columns:
        results[col] = {
            "nunique": data[col].nunique(),
            "value_counts": data[col].value_counts(dropna=False)
        }
    return results


def numerical_descriptive_stats(data, num_cols=None):
    """Compute numerical descriptive statistics."""
    if num_cols is None:
        num_cols = ["age", "trestbps", "chol", "thalch", "oldpeak"]
    return {
        "describe": data[num_cols].describe(),
        "agg": data[num_cols].agg(["mean", "median", "std"])
    }


def categorical_frequencies_proportions(data, cat_cols=None):
    """Compute categorical frequencies and proportions."""
    if cat_cols is None:
        cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
    results = {}
    for col in cat_cols:
        results[col] = {
            "counts": data[col].value_counts(dropna=False),
            "proportions": data[col].value_counts(normalize=True, dropna=False)
        }
    return results


def correlation_analysis(data, corr_cols=None):
    """Analyze correlations between numerical columns."""
    if corr_cols is None:
        corr_cols = ["age", "trestbps", "chol", "thalch", "oldpeak"]

    corr = data[corr_cols].corr()
    age_thalch_corr = data["age"].corr(data["thalch"])

    # Find strongest absolute correlation (excluding self-correlations)
    abs_corr = corr.abs().copy()
    for col in abs_corr.columns:
        abs_corr.loc[col, col] = 0
    strongest_pair = abs_corr.stack().idxmax()
    strongest_corr = corr.loc[strongest_pair[0], strongest_pair[1]]

    return {
        "correlation_matrix": corr,
        "age_thalch_corr": age_thalch_corr,
        "strongest_pair": strongest_pair,
        "strongest_corr": strongest_corr
    }


def missing_value_analysis(data):
    """Analyze missing values in the dataset."""
    missing_counts = data.isnull().sum()
    missing_pct = data.isnull().mean().mul(100).round(2)

    # Missing percentages by dataset for specific columns
    missing_by_dataset = data.groupby("dataset")[["ca", "thal", "slope"]].apply(
        lambda group: group.isnull().mean().mul(100).round(2)
    )

    return {
        "counts": missing_counts,
        "percentages": missing_pct,
        "by_dataset": missing_by_dataset
    }


def zero_replacement_analysis(data, corr_cols=None):
    """Replace zeros with NaN for chol and trestbps, analyze correlation before/after."""
    if corr_cols is None:
        corr_cols = ["age", "trestbps", "chol", "thalch", "oldpeak"]

    # Save original cholesterol for comparison
    chol_before_zero = data["chol"].copy()

    # Count zeros by dataset
    zero_counts = {}
    for col in ["chol", "trestbps"]:
        zero_counts[col] = data.assign(is_zero=data[col].eq(0)).groupby("dataset")["is_zero"].sum()

    # Correlation before zero replacement
    corr_before = data[corr_cols].corr()

    # Replace zeros with NaN
    data_cleaned = data.copy()
    data_cleaned.loc[data_cleaned["chol"] == 0, "chol"] = np.nan
    data_cleaned.loc[data_cleaned["trestbps"] == 0, "trestbps"] = np.nan

    # Correlation after zero replacement
    corr_after = data_cleaned[corr_cols].corr()

    return {
        "chol_before_zero": chol_before_zero,
        "zero_counts": zero_counts,
        "corr_before": corr_before,
        "corr_after": corr_after,
        "data_cleaned": data_cleaned
    }


def impute_missing_values(data):
    """Impute missing values with median (numerical) and mode (categorical)."""
    data_imputed = data.copy()

    # Impute missing cholesterol with its median
    data_imputed["chol"] = data_imputed["chol"].fillna(data_imputed["chol"].median())

    # Impute missing thal values with the most frequent category
    data_imputed["thal"] = data_imputed["thal"].fillna(data_imputed["thal"].mode()[0])

    # Impute remaining numerical columns with their medians
    for col in data_imputed.select_dtypes(include=np.number).columns:
        if col not in ["id", "num", "target"]:
            data_imputed[col] = data_imputed[col].fillna(data_imputed[col].median())

    # Impute remaining categorical columns with their most frequent values
    for col in data_imputed.select_dtypes(include=["object", "str", "category", "bool"]).columns:
        if data_imputed[col].isnull().any():
            data_imputed[col] = data_imputed[col].fillna(data_imputed[col].mode()[0])

    return data_imputed


def duplicate_analysis(data):
    """Analyze duplicate rows."""
    exact_duplicates = data.duplicated().sum()
    duplicates_excl_id = data.drop(columns=["id"]).duplicated().sum()
    df_no_duplicates = data.drop_duplicates().copy()

    return {
        "exact_duplicates": exact_duplicates,
        "duplicates_excl_id": duplicates_excl_id,
        "original_shape": data.shape,
        "deduped_shape": df_no_duplicates.shape
    }


def outlier_summary(series):
    """Calculate outlier summary using IQR method."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = ((series < lower) | (series > upper)).sum()
    return {
        "Q1": q1, "Q3": q3, "IQR": iqr,
        "Lower": lower, "Upper": upper, "Outliers": count
    }


def cholesterol_outlier_analysis(data, chol_before_zero):
    """Compare cholesterol outliers before and after zero replacement."""
    before = outlier_summary(chol_before_zero)
    after = outlier_summary(chol_before_zero.replace(0, np.nan).dropna())
    return {
        "before_zero_replacement": before,
        "after_zero_replacement": after
    }