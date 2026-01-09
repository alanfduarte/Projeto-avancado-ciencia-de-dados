from pathlib import Path
from typing import Iterable, Union

import joblib
import pandas as pd

from src.config import ARTIFACTS_DIR


def load_model(model_path: Path = ARTIFACTS_DIR / "churn_model.joblib"):
    return joblib.load(model_path)


def predict_proba(model, rows: Union[pd.DataFrame, Iterable[dict]]) -> pd.Series:
    if isinstance(rows, pd.DataFrame):
        input_df = rows
    else:
        input_df = pd.DataFrame(list(rows))
    return pd.Series(model.predict_proba(input_df)[:, 1])
