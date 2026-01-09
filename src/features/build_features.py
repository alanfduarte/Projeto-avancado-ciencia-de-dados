import argparse
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DEFAULT_PARAMS_PATH, PROCESSED_DIR, RAW_DIR, load_params
from src.data.ingestion import ingest_raw_data, validate_raw_data

ID_COLS = ["customer_id"]


def add_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["avg_monthly_spend"] = df["total_charges"] / (df["tenure_months"] + 1)
    df["tenure_bucket"] = pd.cut(
        df["tenure_months"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"],
    ).astype(str)
    return df


def prepare_processed_dataset(
    raw_path: Path,
    processed_path: Path,
    target_col: str,
    positive_label: str,
    strict_categories: bool = True,
) -> Path:
    df = pd.read_csv(raw_path)
    validate_raw_data(df, strict_categories=strict_categories)
    df = add_feature_columns(df)
    df[target_col] = df[target_col].map({positive_label: 1, "No": 0})
    if df[target_col].isna().any():
        raise ValueError("Target mapping failed. Check churn labels.")
    df[target_col] = df[target_col].astype(int)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)
    return processed_path


def split_features_target(
    df: pd.DataFrame, target_col: str, id_cols: List[str] = ID_COLS
) -> Tuple[pd.DataFrame, pd.Series]:
    features_df = df.drop(columns=[target_col] + id_cols)
    return features_df, df[target_col]


def infer_feature_types(
    df: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    categorical_cols = [
        col
        for col in df.columns
        if pd.api.types.is_object_dtype(df[col])
        or isinstance(df[col].dtype, pd.CategoricalDtype)
    ]
    numeric_cols = [col for col in df.columns if col not in categorical_cols]
    return numeric_cols, categorical_cols


def build_preprocessor(
    categorical_cols: List[str], numeric_cols: List[str]
) -> ColumnTransformer:
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_pipeline = build_numeric_pipeline()
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )


class FeatureBuilder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            df = pd.DataFrame(X)
        return add_feature_columns(df)


def build_numeric_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def ensure_raw_data(
    raw_path: Path, params: dict, source_path: Path = None, strict_categories: bool = True
) -> Path:
    if raw_path.exists():
        return raw_path
    return ingest_raw_data(
        output_path=raw_path,
        dataset_size=params["data"]["dataset_size"],
        random_seed=params["split"]["random_seed"],
        source_path=source_path,
        strict_categories=strict_categories,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed churn dataset.")
    parser.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAMS_PATH,
        help="Path to params.yaml.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional CSV file to use as raw data source.",
    )
    parser.add_argument(
        "--allow-new-categories",
        action="store_true",
        help="Disable strict category validation to allow new values.",
    )
    args = parser.parse_args()
    params = load_params(args.params)

    raw_path = RAW_DIR / params["data"]["raw_filename"]
    processed_path = PROCESSED_DIR / params["data"]["processed_filename"]

    ensure_raw_data(
        raw_path,
        params,
        source_path=args.source,
        strict_categories=not args.allow_new_categories,
    )
    prepare_processed_dataset(
        raw_path=raw_path,
        processed_path=processed_path,
        target_col=params["data"]["target_col"],
        positive_label=params["data"]["churn_positive_label"],
        strict_categories=not args.allow_new_categories,
    )
    print(f"Processed data saved to {processed_path}")


if __name__ == "__main__":
    main()
