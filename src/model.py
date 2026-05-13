from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class LinearRegressionGD:
    """Linear regression trained from scratch by batch gradient descent.

    Model:
        y_hat = w*x + b

    Loss:
        L = 1/(2N) * sum((y_hat_i - y_i)^2)
    """

    learning_rate: float = 0.01
    epochs: int = 5000
    record_every: int = 25
    w: float = 0.0
    b: float = 0.0
    history_: pd.DataFrame = field(default_factory=pd.DataFrame, init=False)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.w * x + self.b

    def predict(self, x) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float).reshape(-1)
        return self.forward(x_arr)

    @staticmethod
    def loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        error = y_pred - y_true
        return float(np.mean(error**2) / 2.0)

    def fit(self, x, y) -> "LinearRegressionGD":
        x_arr = np.asarray(x, dtype=float).reshape(-1)
        y_arr = np.asarray(y, dtype=float).reshape(-1)

        if x_arr.size != y_arr.size:
            raise ValueError("x và y phải có cùng số lượng mẫu.")
        if x_arr.size == 0:
            raise ValueError("Dữ liệu huấn luyện rỗng.")

        records: list[dict[str, float | int]] = []
        n = x_arr.size

        for epoch in range(1, self.epochs + 1):
            y_pred = self.forward(x_arr)
            error = y_pred - y_arr

            current_loss = float(np.mean(error**2) / 2.0)
            grad_w = float(np.sum(error * x_arr) / n)
            grad_b = float(np.sum(error) / n)

            self.w -= self.learning_rate * grad_w
            self.b -= self.learning_rate * grad_b

            if epoch == 1 or epoch % self.record_every == 0 or epoch == self.epochs:
                records.append(
                    {
                        "epoch": epoch,
                        "w": self.w,
                        "b": self.b,
                        "loss": current_loss,
                        "grad_w": grad_w,
                        "grad_b": grad_b,
                    }
                )

        self.history_ = pd.DataFrame.from_records(records)
        return self

    @property
    def formula(self) -> str:
        sign = "+" if self.b >= 0 else "-"
        return f"ŷ = {self.w:.6f} × midterm {sign} {abs(self.b):.6f}"
