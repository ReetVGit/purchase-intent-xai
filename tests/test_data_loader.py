import pandas as pd
import pytest

from src.data_loader import REQUIRED_COLUMNS, load_data, validate_schema


def test_load_real_dataset():
    df = load_data("dataset/ecommerce_sessions.csv")

    assert df.shape == (12000, 18)
    assert all(column in df.columns for column in REQUIRED_COLUMNS)


def test_validate_schema_rejects_missing_column():
    df = pd.DataFrame({"Administrative": [1]})

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_schema(df)


def test_validate_schema_rejects_missing_values():
    df = pd.DataFrame(
        {column: [None if column == "Month" else 1] for column in REQUIRED_COLUMNS}
    )

    with pytest.raises(ValueError, match="missing values"):
        validate_schema(df)


def test_load_data_rejects_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("dataset/not_found.csv")
