import pandas as pd

from src.data.ingestion import simulate_churn_dataset
from src.features.build_features import prepare_processed_dataset
from src.models.predict import predict_proba
from src.models.train import train_and_select_model


def test_pipeline_end_to_end(tmp_path):
    raw_path = tmp_path / "data" / "raw" / "churn_raw.csv"
    processed_path = tmp_path / "data" / "processed" / "churn_processed.csv"

    df = simulate_churn_dataset(n_samples=300, random_seed=7)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    prepare_processed_dataset(
        raw_path=raw_path,
        processed_path=processed_path,
        target_col="churn",
        positive_label="Yes",
    )

    processed_df = pd.read_csv(processed_path)
    params = {
        "data": {"target_col": "churn"},
        "split": {"test_size": 0.2, "val_size": 0.2, "random_seed": 7},
        "models": {
            "logistic_regression": {"C": 1.0, "max_iter": 200, "class_weight": "balanced"},
            "gradient_boosting": {
                "n_estimators": 50,
                "learning_rate": 0.1,
                "max_depth": 3,
                "random_state": 7,
            },
        },
        "evaluation": {"thresholds": [0.3, 0.5]},
    }

    model, metrics, feature_importance = train_and_select_model(
        processed_df, "churn", params
    )
    assert metrics["best_model"] in {"logistic_regression", "gradient_boosting"}
    assert "test" in metrics
    assert not feature_importance.empty

    sample_rows = df.drop(columns=["churn"]).head(5)
    proba = predict_proba(model, sample_rows)
    assert len(proba) == 5
    assert proba.between(0, 1).all()
