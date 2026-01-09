import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import DEFAULT_PARAMS_PATH, RAW_DIR, load_params

REQUIRED_COLUMNS = [
    "customer_id",
    "gender",
    "senior_citizen",
    "partner",
    "dependents",
    "tenure_months",
    "phone_service",
    "internet_service",
    "contract",
    "payment_method",
    "monthly_charges",
    "total_charges",
    "churn",
]

ALLOWED_VALUES = {
    "gender": ["Male", "Female"],
    "partner": ["Yes", "No"],
    "dependents": ["Yes", "No"],
    "phone_service": ["Yes", "No"],
    "internet_service": ["DSL", "Fiber optic", "No"],
    "contract": ["Month-to-month", "One year", "Two year"],
    "payment_method": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
    "churn": ["Yes", "No"],
}


def simulate_churn_dataset(n_samples: int, random_seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    customer_id = [f"C{idx:05d}" for idx in range(1, n_samples + 1)]
    gender = rng.choice(["Male", "Female"], size=n_samples)
    senior_citizen = rng.choice([0, 1], size=n_samples, p=[0.85, 0.15])
    partner = rng.choice(["Yes", "No"], size=n_samples, p=[0.45, 0.55])
    dependents = rng.choice(["Yes", "No"], size=n_samples, p=[0.3, 0.7])
    tenure_months = rng.integers(0, 73, size=n_samples)
    phone_service = rng.choice(["Yes", "No"], size=n_samples, p=[0.9, 0.1])
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_samples, p=[0.35, 0.45, 0.2]
    )
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.25, 0.2]
    )
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_samples,
        p=[0.35, 0.15, 0.25, 0.25],
    )

    base_charges = rng.normal(65, 18, size=n_samples)
    monthly_charges = (
        base_charges
        + np.where(internet_service == "Fiber optic", 20, 0)
        - np.where(internet_service == "No", 25, 0)
    )
    monthly_charges = np.clip(monthly_charges, 18, 130)
    total_charges = np.clip(
        monthly_charges * tenure_months + rng.normal(0, 50, size=n_samples), 0, None
    )

    logit = -1.0
    logit += 0.8 * (contract == "Month-to-month")
    logit += 0.4 * (payment_method == "Electronic check")
    logit += 0.6 * (tenure_months < 12)
    logit += 0.5 * (internet_service == "Fiber optic")
    logit += 0.3 * (senior_citizen == 1)
    logit += 0.2 * (monthly_charges > 90)
    logit -= 0.4 * (partner == "Yes")
    logit -= 0.3 * (dependents == "Yes")
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = np.where(rng.random(n_samples) < churn_prob, "Yes", "No")

    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "gender": gender,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure_months": tenure_months,
            "phone_service": phone_service,
            "internet_service": internet_service,
            "contract": contract,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "churn": churn,
        }
    )


def validate_raw_data(df: pd.DataFrame, strict_categories: bool = True) -> None:
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Null values detected in required columns.")

    numeric_cols = ["senior_citizen", "tenure_months", "monthly_charges", "total_charges"]
    for col in numeric_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' must be numeric.")

    if (df["tenure_months"] < 0).any() or (df["tenure_months"] > 72).any():
        raise ValueError("tenure_months out of expected range (0-72).")
    if (df["monthly_charges"] < 0).any():
        raise ValueError("monthly_charges has negative values.")
    if (df["total_charges"] < 0).any():
        raise ValueError("total_charges has negative values.")

    if strict_categories:
        for col, allowed in ALLOWED_VALUES.items():
            invalid_mask = ~df[col].isin(allowed)
            if invalid_mask.any():
                raise ValueError(f"Invalid values in column '{col}'.")


def ingest_raw_data(
    output_path: Path,
    dataset_size: int,
    random_seed: int,
    source_path: Optional[Path] = None,
    strict_categories: bool = True,
) -> Path:
    if source_path:
        if not source_path.exists():
            raise FileNotFoundError(f"Source data not found: {source_path}")
        df = pd.read_csv(source_path)
    else:
        df = simulate_churn_dataset(dataset_size, random_seed)

    validate_raw_data(df, strict_categories=strict_categories)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw churn data.")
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

    output_path = RAW_DIR / params["data"]["raw_filename"]
    ingest_raw_data(
        output_path=output_path,
        dataset_size=params["data"]["dataset_size"],
        random_seed=params["split"]["random_seed"],
        source_path=args.source,
        strict_categories=not args.allow_new_categories,
    )
    print(f"Raw data saved to {output_path}")


if __name__ == "__main__":
    main()
