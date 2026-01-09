import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_PARAMS_PATH,
    PROCESSED_DIR,
    RAW_DIR,
    load_params,
)
from src.evaluation.metrics import compute_classification_metrics, threshold_report
from src.features.build_features import (
    build_preprocessor,
    ensure_raw_data,
    FeatureBuilder,
    infer_feature_types,
    prepare_processed_dataset,
    split_features_target,
)


def load_or_prepare_dataset(
    params: dict, source_path: Path = None, strict_categories: bool = True
) -> pd.DataFrame:
    raw_path = RAW_DIR / params["data"]["raw_filename"]
    processed_path = PROCESSED_DIR / params["data"]["processed_filename"]
    ensure_raw_data(
        raw_path, params, source_path=source_path, strict_categories=strict_categories
    )

    if not processed_path.exists():
        prepare_processed_dataset(
            raw_path=raw_path,
            processed_path=processed_path,
            target_col=params["data"]["target_col"],
            positive_label=params["data"]["churn_positive_label"],
            strict_categories=strict_categories,
        )
    return pd.read_csv(processed_path)


def build_model(name: str, params: dict):
    if name == "logistic_regression":
        return LogisticRegression(**params)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(**params)
    raise ValueError(f"Unsupported model name: {name}")


def get_feature_names(preprocessor, numeric_cols, categorical_cols):
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = ohe.get_feature_names_out(categorical_cols)
    return np.concatenate([numeric_cols, cat_feature_names])


def build_feature_importance(
    pipeline: Pipeline, numeric_cols: list, categorical_cols: list
) -> pd.DataFrame:
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocess"]
    feature_names = get_feature_names(preprocessor, numeric_cols, categorical_cols)

    if hasattr(model, "coef_"):
        importance = model.coef_[0]
    elif hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    else:
        return pd.DataFrame(columns=["feature", "importance", "importance_abs"])

    importance_abs = np.abs(importance)
    return (
        pd.DataFrame(
            {"feature": feature_names, "importance": importance, "importance_abs": importance_abs}
        )
        .sort_values("importance_abs", ascending=False)
        .reset_index(drop=True)
    )


def train_and_select_model(
    df: pd.DataFrame,
    target_col: str,
    params: dict,
) -> Tuple[Pipeline, Dict, pd.DataFrame]:
    features_df, target = split_features_target(df, target_col)
    feature_sample = FeatureBuilder().transform(features_df)
    numeric_cols, categorical_cols = infer_feature_types(feature_sample)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        features_df,
        target,
        test_size=params["split"]["test_size"],
        random_state=params["split"]["random_seed"],
        stratify=target,
    )
    val_relative = params["split"]["val_size"] / (1 - params["split"]["test_size"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_relative,
        random_state=params["split"]["random_seed"],
        stratify=y_train_val,
    )

    results: Dict[str, dict] = {}
    best_model_name = None
    best_auc = -1.0

    for model_name, model_params in params["models"].items():
        preprocessor = build_preprocessor(categorical_cols, numeric_cols)
        model = build_model(model_name, model_params)
        pipeline = Pipeline(
            steps=[
                ("features", FeatureBuilder()),
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)

        y_val_proba = pipeline.predict_proba(X_val)[:, 1]
        y_val_pred = (y_val_proba >= 0.5).astype(int)
        metrics = compute_classification_metrics(y_val.values, y_val_pred, y_val_proba)
        results[model_name] = metrics

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_model_name = model_name

    best_preprocessor = build_preprocessor(categorical_cols, numeric_cols)
    best_model = build_model(best_model_name, params["models"][best_model_name])
    best_pipeline = Pipeline(
        steps=[
            ("features", FeatureBuilder()),
            ("preprocess", best_preprocessor),
            ("model", best_model),
        ]
    )
    best_pipeline.fit(X_train_val, y_train_val)

    y_test_proba = best_pipeline.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_proba >= 0.5).astype(int)
    test_metrics = compute_classification_metrics(y_test.values, y_test_pred, y_test_proba)

    threshold_table = threshold_report(
        y_test.values, y_test_proba, params["evaluation"]["thresholds"]
    )
    metrics_bundle = {
        "validation": results,
        "test": test_metrics,
        "best_model": best_model_name,
        "threshold_report": threshold_table.to_dict(orient="records"),
    }

    feature_importance = build_feature_importance(
        best_pipeline, numeric_cols, categorical_cols
    )
    return best_pipeline, metrics_bundle, feature_importance


def save_artifacts(
    artifacts_dir: Path,
    pipeline: Pipeline,
    metrics: dict,
    feature_importance: pd.DataFrame,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "churn_model.joblib"
    metrics_path = artifacts_dir / "metrics.json"
    importance_path = artifacts_dir / "feature_importance.csv"

    joblib.dump(pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    feature_importance.to_csv(importance_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train churn prediction models.")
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
        "--artifacts",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Directory to store model artifacts.",
    )
    parser.add_argument(
        "--allow-new-categories",
        action="store_true",
        help="Disable strict category validation to allow new values.",
    )
    args = parser.parse_args()
    params = load_params(args.params)

    df = load_or_prepare_dataset(
        params,
        source_path=args.source,
        strict_categories=not args.allow_new_categories,
    )
    pipeline, metrics, feature_importance = train_and_select_model(
        df, params["data"]["target_col"], params
    )
    save_artifacts(args.artifacts, pipeline, metrics, feature_importance)
    print(f"Model artifacts saved to {args.artifacts}")


if __name__ == "__main__":
    main()
