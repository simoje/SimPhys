"""TabICLv2-based tabular regressor with dual-scale conditional median estimation."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from tabicl import TabICLRegressor


class SimPhysRegressor:
    """Lightweight TabICLv2 regressor for small-sample alloy property prediction.

    Fits two independent TabICLv2 estimators per call—on the raw target scale and,
    when all training targets are non-negative and ``use_dual_scale=True``, on the
    ``log1p`` scale (inverted via ``expm1``)—and returns their arithmetic average.
    Each ``fit`` call instantiates fresh TabICLv2 models to prevent cross-fold state
    carry-over.
    """

    def __init__(
        self,
        *,
        device: str = "cuda",
        n_estimators: int = 32,
        output_type: str = "median",
        use_dual_scale: bool = True,
        random_state: int = 42,
    ) -> None:
        if output_type not in ("median", "mean"):
            raise ValueError(f"output_type must be 'median' or 'mean', got {output_type!r}")
        self.device = device
        self.n_estimators = int(n_estimators)
        self.output_type = output_type
        self.use_dual_scale = bool(use_dual_scale)
        self.random_state = int(random_state)

        self._raw_model: Optional[TabICLRegressor] = None
        self._log_model: Optional[TabICLRegressor] = None

    @staticmethod
    def _to_float32(X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def fit(self, X: pd.DataFrame | np.ndarray, y: Sequence[float]) -> "SimPhysRegressor":
        X_arr = self._to_float32(X)
        y_arr = np.asarray(y, dtype=float).ravel()

        self._raw_model = TabICLRegressor(
            device=self.device,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        self._raw_model.fit(X_arr, y_arr)

        if self.use_dual_scale and bool(np.all(y_arr >= 0.0)):
            self._log_model = TabICLRegressor(
                device=self.device,
                n_estimators=self.n_estimators,
                random_state=self.random_state + 100,
            )
            self._log_model.fit(X_arr, np.log1p(y_arr))
        else:
            self._log_model = None
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self._raw_model is None:
            raise RuntimeError("SimPhysRegressor must be fitted before calling predict().")

        X_arr = self._to_float32(X)
        pred_raw = np.asarray(
            self._raw_model.predict(X_arr, output_type=self.output_type), dtype=float
        ).ravel()
        if self._log_model is None:
            return pred_raw

        pred_log = np.expm1(
            np.asarray(
                self._log_model.predict(X_arr, output_type=self.output_type), dtype=float
            ).ravel()
        )
        return 0.5 * (pred_raw + pred_log)

    def fit_predict(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: Sequence[float],
        X_test: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        return self.fit(X_train, y_train).predict(X_test)
