import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def encode_and_scale(data):
    """Perform one-hot encoding and scaling."""
    # One-hot encode cp
    cp_encoded = pd.get_dummies(data["cp"], prefix="cp", dtype=int)

    # Scaling
    num_cols = ["age", "trestbps", "chol", "thalch", "oldpeak"]
    minmax_scaler = MinMaxScaler()
    standard_scaler = StandardScaler()

    minmax_data = pd.DataFrame(
        minmax_scaler.fit_transform(data[num_cols]),
        columns=num_cols
    )
    standard_data = pd.DataFrame(
        standard_scaler.fit_transform(data[num_cols]),
        columns=num_cols
    )

    return cp_encoded, minmax_data, standard_data


def scaling_statistics(data, num_cols=None):
    """Compare original and transformed data statistics."""
    if num_cols is None:
        num_cols = ["age", "trestbps", "chol", "thalch", "oldpeak"]

    # Original statistics
    original_stats = data[num_cols].describe()

    # Min-Max scaling
    minmax_scaler = MinMaxScaler()
    minmax_data = pd.DataFrame(
        minmax_scaler.fit_transform(data[num_cols]),
        columns=num_cols
    )
    minmax_stats = minmax_data.describe()

    # Standardization
    standard_scaler = StandardScaler()
    standard_data = pd.DataFrame(
        standard_scaler.fit_transform(data[num_cols]),
        columns=num_cols
    )
    standard_stats = standard_data.describe()

    return {
        "original": original_stats,
        "minmax": minmax_stats,
        "standard": standard_stats,
        "minmax_data": minmax_data,
        "standard_data": standard_data
    }


def one_hot_encode_cp(data):
    """One-hot encode chest pain type column."""
    cp_encoded = pd.get_dummies(data["cp"], prefix="cp", dtype=int)
    return cp_encoded