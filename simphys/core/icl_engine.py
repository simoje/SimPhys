"""TabICLv2-based tabular regressor and classifier for SimPhys."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from tabicl import TabICLClassifier, TabICLRegressor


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


class SimPhysClassifier:
    """Lightweight TabICLv2 binary classifier emitting calibrated positive-class probabilities.

    Instantiates a fresh ``TabICLClassifier`` on every ``fit`` call to guarantee
    strict cross-fold isolation. Designed for probability-first scientific
    classification benchmarks (ROC-AUC and thresholded balanced accuracy).
    """

    def __init__(
        self,
        *,
        device: str = "cuda",
        n_estimators: int = 32,
        softmax_temperature: float = 0.9,
        average_logits: bool = True,
        batch_size: Optional[int] = 8,
        random_state: int = 42,
    ) -> None:
        self.device = device
        self.n_estimators = int(n_estimators)
        self.softmax_temperature = float(softmax_temperature)
        self.average_logits = bool(average_logits)
        self.batch_size = batch_size
        self.random_state = int(random_state)

        self._model: Optional[TabICLClassifier] = None
        self._pos_idx: int = 1

    @staticmethod
    def _to_float32(X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def fit(self, X: pd.DataFrame | np.ndarray, y: Sequence[bool | int]) -> "SimPhysClassifier":
        X_arr = self._to_float32(X)
        y_arr = np.asarray(y, dtype=bool).astype(np.int64).ravel()

        self._model = TabICLClassifier(
            device=self.device,
            n_estimators=self.n_estimators,
            softmax_temperature=self.softmax_temperature,
            average_logits=self.average_logits,
            batch_size=self.batch_size,
            random_state=self.random_state,
        )
        self._model.fit(X_arr, y_arr)
        classes = list(self._model.classes_)
        if 1 not in classes:
            raise ValueError(f"Positive class (1/True) missing from fitted classes: {classes}")
        self._pos_idx = classes.index(1)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("SimPhysClassifier must be fitted before calling predict_proba().")
        X_arr = self._to_float32(X)
        probs = np.asarray(self._model.predict_proba(X_arr), dtype=np.float64)
        if not np.all(np.isfinite(probs)):
            raise ValueError("TabICLClassifier produced non-finite probabilities.")
        return np.clip(probs, 0.0, 1.0)

    def predict_positive_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return 1D finite float64 probabilities for target=True in [0, 1]."""
        return self.predict_proba(X)[:, self._pos_idx].copy()

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return self.predict_positive_proba(X) > float(threshold)

    def fit_predict_proba(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: Sequence[bool | int],
        X_test: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        return self.fit(X_train, y_train).predict_positive_proba(X_test)
