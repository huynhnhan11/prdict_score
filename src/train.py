from __future__ import annotations

import pandas as pd

from src.config import FEATURE_COLUMN, LEARNING_RATE, RECORD_EVERY, TARGET_COLUMN
from src.metrics import regression_metrics
from src.model import LinearRegressionGD


def train_model(
    df: pd.DataFrame,
    epochs: int,
    learning_rate: float = LEARNING_RATE,
    record_every: int = RECORD_EVERY,
) -> tuple[LinearRegressionGD, pd.DataFrame, dict[str, float], pd.DataFrame]:
    x = df[FEATURE_COLUMN].to_numpy(dtype=float)
    y = df[TARGET_COLUMN].to_numpy(dtype=float)

    model = LinearRegressionGD(
        learning_rate=learning_rate,
        epochs=epochs,
        record_every=record_every,
        w=0.0,
        b=0.0,
    ).fit(x, y)

    y_pred = model.predict(x)
    metrics = regression_metrics(y, y_pred)

    result_df = df.copy()
    result_df["predicted_final"] = y_pred
    result_df["error"] = result_df["predicted_final"] - result_df[TARGET_COLUMN]
    result_df["abs_error"] = result_df["error"].abs()

    return model, model.history_, metrics, result_df
