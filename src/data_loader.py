"""Utilities for loading and validating e-commerce session data."""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
    "Converted",
]


def load_data(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV file and validate its schema."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    validate_schema(df)

    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Check required columns and missing values."""

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    missing_values = df[REQUIRED_COLUMNS].isnull().sum()

    if missing_values.any():
        raise ValueError(
            f"Dataset contains missing values: "
            f"{missing_values[missing_values > 0].to_dict()}"
        )
