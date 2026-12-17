"""Predictive modelling on the structured delivery table (spec sections 53, 54).

Two models, both trained on the table produced by ``statistics.py``:

* ``ShotOutcomeModel`` — predicts the run outcome (dot / 1-3 / boundary) from
  ball speed, line, length and shot type. Gradient boosting via XGBoost when
  available, scikit-learn's ``HistGradientBoosting`` otherwise.
* ``ShotRecommendationModel`` — predicts which shot is likely given the ball's
  characteristics and the batsman's recent shots. Spec section 54 is explicit
  that this is an experimental analytics feature, not coaching advice, and the
  model refuses to serve predictions it cannot support.

Both guard hard against the real constraint: one video yields tens of
deliveries, not thousands. A gradient-boosted model on 30 rows will fit the
noise perfectly and generalise not at all. So training refuses below a minimum
row count, cross-validates rather than reporting training accuracy, and
compares itself against a majority-class baseline — a model that cannot beat
"always predict the most common outcome" is reported as not useful.
"""

from __future__ import annotations

import json
import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cricketvision.analytics.rows import runs_of, shot_of
from cricketvision.constants import SHOT_CLASSES
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

#: Below this many labelled rows, any fitted model is overfitting noise.
MIN_ROWS_FOR_TRAINING = 60

OUTCOME_BUCKETS = ["dot", "1-3", "boundary"]


@dataclass
class ModelReport:
    trained: bool
    reason: str = ""
    n_rows: int = 0
    n_features: int = 0
    cv_accuracy: float | None = None
    cv_std: float | None = None
    baseline_accuracy: float | None = None
    beats_baseline: bool = False
    feature_importance: dict[str, float] = field(default_factory=dict)
    class_distribution: dict[str, int] = field(default_factory=dict)
    backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "trained": self.trained,
            "reason": self.reason,
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "cv_accuracy": round(self.cv_accuracy, 4) if self.cv_accuracy is not None else None,
            "cv_std": round(self.cv_std, 4) if self.cv_std is not None else None,
            "baseline_accuracy": (
                round(self.baseline_accuracy, 4) if self.baseline_accuracy is not None else None
            ),
            "beats_baseline": self.beats_baseline,
            "feature_importance": {
                k: round(v, 4) for k, v in sorted(
                    self.feature_importance.items(), key=lambda kv: kv[1], reverse=True
                )
            },
            "class_distribution": self.class_distribution,
            "backend": self.backend,
            "caveat": (
                "Trained on deliveries extracted from analysed video. Cross-validated "
                "accuracy on a small single-source sample does not transfer to new "
                "conditions; treat as exploratory."
            ),
        }


def _bucket_outcome(runs: int) -> str:
    if runs == 0:
        return "dot"
    return "boundary" if runs >= 4 else "1-3"


def _encode_features(
    rows: list[dict[str, Any]], feature_spec: dict[str, list[str]]
) -> tuple[list[list[float]], list[str]]:
    """One-hot encode categoricals and pass numerics through.

    Hand-rolled rather than using sklearn's ColumnTransformer so the encoder
    can be pickled alongside the model with no version coupling, and so the
    feature names in the importance report are readable.
    """
    numeric = feature_spec.get("numeric", [])
    categorical = feature_spec.get("categorical", [])

    categories: dict[str, list[str]] = {}
    for column in categorical:
        values = sorted({str(r.get(column)) for r in rows if r.get(column) is not None})
        categories[column] = values

    names = list(numeric) + [f"{c}={v}" for c in categorical for v in categories[c]]

    matrix: list[list[float]] = []
    for row in rows:
        vector: list[float] = []
        for column in numeric:
            value = row.get(column)
            # Missing numerics become 0.0 after the median-centred fill below.
            vector.append(float(value) if isinstance(value, (int, float)) else float("nan"))
        for column in categorical:
            current = str(row.get(column))
            vector.extend(1.0 if current == value else 0.0 for value in categories[column])
        matrix.append(vector)

    # Median-impute the numeric columns; NaN is fine for XGBoost but not for
    # every sklearn estimator, so it is handled once here.
    for j in range(len(numeric)):
        column_values = [m[j] for m in matrix if m[j] == m[j]]
        median = sorted(column_values)[len(column_values) // 2] if column_values else 0.0
        for m in matrix:
            if m[j] != m[j]:
                m[j] = median

    return matrix, names


class _BaseTableModel:
    """Shared training/evaluation logic for the two tabular models."""

    feature_spec: dict[str, list[str]] = {}
    target_name: str = ""

    def __init__(self) -> None:
        self.model: Any = None
        self.feature_names: list[str] = []
        self.classes: list[str] = []
        self.report = ModelReport(trained=False, reason="Not trained")
        self.categories: dict[str, list[str]] = {}

    # --- training -----------------------------------------------------------
    def _fit(self, rows: list[dict[str, Any]], labels: list[str]) -> ModelReport:
        import numpy as np

        if len(rows) < MIN_ROWS_FOR_TRAINING:
            self.report = ModelReport(
                trained=False,
                n_rows=len(rows),
                reason=(
                    f"Only {len(rows)} labelled deliveries; at least "
                    f"{MIN_ROWS_FOR_TRAINING} are needed before a fitted model says "
                    f"anything beyond noise. Analyse more footage."
                ),
                class_distribution=dict(Counter(labels)),
            )
            log.warning(self.report.reason)
            return self.report

        distribution = Counter(labels)
        if len(distribution) < 2:
            self.report = ModelReport(
                trained=False,
                n_rows=len(rows),
                reason=f"All rows have the same {self.target_name}; nothing to learn.",
                class_distribution=dict(distribution),
            )
            return self.report

        matrix, names = _encode_features(rows, self.feature_spec)
        self.feature_names = names
        self.classes = sorted(distribution)
        label_index = {c: i for i, c in enumerate(self.classes)}

        X = np.asarray(matrix, dtype=float)
        y = np.asarray([label_index[label] for label in labels], dtype=int)

        model, backend = self._build_estimator(len(self.classes))
        cv_mean, cv_std = self._cross_validate(model, X, y)

        model.fit(X, y)
        self.model = model

        baseline = max(distribution.values()) / len(labels)
        importance = self._feature_importance(model, names)

        self.report = ModelReport(
            trained=True,
            n_rows=len(rows),
            n_features=len(names),
            cv_accuracy=cv_mean,
            cv_std=cv_std,
            baseline_accuracy=baseline,
            # A margin, not a tie: matching the majority class is not learning.
            beats_baseline=cv_mean > baseline + 0.02,
            feature_importance=importance,
            class_distribution=dict(distribution),
            backend=backend,
        )
        log.info(
            "%s: CV accuracy %.3f (+/-%.3f) vs %.3f majority baseline — %s",
            type(self).__name__, cv_mean, cv_std, baseline,
            "useful" if self.report.beats_baseline else "no better than the baseline",
        )
        return self.report

    def _build_estimator(self, n_classes: int) -> tuple[Any, str]:
        try:
            from xgboost import XGBClassifier

            return (
                XGBClassifier(
                    n_estimators=180,
                    max_depth=3,          # shallow: the sample is small
                    learning_rate=0.08,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=2.0,
                    objective="multi:softprob" if n_classes > 2 else "binary:logistic",
                    num_class=n_classes if n_classes > 2 else None,
                    eval_metric="mlogloss" if n_classes > 2 else "logloss",
                    tree_method="hist",
                    n_jobs=4,
                    random_state=42,
                ),
                "xgboost",
            )
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier

            return (
                HistGradientBoostingClassifier(
                    max_depth=3, max_iter=180, learning_rate=0.08, random_state=42
                ),
                "sklearn",
            )

    def _cross_validate(self, model, X, y) -> tuple[float, float]:
        import numpy as np
        from sklearn.base import clone
        from sklearn.model_selection import StratifiedKFold

        counts = Counter(y.tolist())
        # Folds cannot exceed the smallest class's size, and 5 is the ceiling.
        n_splits = max(2, min(5, min(counts.values())))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        scores = []
        for train_index, test_index in splitter.split(X, y):
            fold_model = clone(model)
            fold_model.fit(X[train_index], y[train_index])
            predictions = fold_model.predict(X[test_index])
            scores.append(float(np.mean(predictions == y[test_index])))
        return float(np.mean(scores)), float(np.std(scores))

    def _feature_importance(self, model, names: list[str]) -> dict[str, float]:
        importances = getattr(model, "feature_importances_", None)
        if importances is None or len(importances) != len(names):
            return {}
        total = float(sum(importances)) or 1.0
        return {name: float(v) / total for name, v in zip(names, importances, strict=True)}

    # --- prediction ---------------------------------------------------------
    def _predict(self, row: dict[str, Any]) -> dict[str, Any]:
        import numpy as np

        if not self.report.trained or self.model is None:
            return {"available": False, "reason": self.report.reason}

        matrix, _ = _encode_features([row], self.feature_spec)
        # The single-row encoding must line up with the training encoding; pad
        # or truncate rather than raising, since a new category can appear.
        vector = matrix[0]
        if len(vector) < len(self.feature_names):
            vector = vector + [0.0] * (len(self.feature_names) - len(vector))
        vector = vector[: len(self.feature_names)]

        probabilities = self.model.predict_proba(np.asarray([vector], dtype=float))[0]
        ranked = sorted(
            zip(self.classes, probabilities, strict=True), key=lambda kv: kv[1], reverse=True
        )
        return {
            "available": True,
            "prediction": ranked[0][0],
            "confidence": round(float(ranked[0][1]), 4),
            "probabilities": {k: round(float(v), 4) for k, v in ranked},
            "beats_baseline": self.report.beats_baseline,
            "caveat": (
                "Experimental. "
                + (
                    ""
                    if self.report.beats_baseline
                    else "This model does not outperform a majority-class baseline "
                         "on cross-validation; its output is not informative."
                )
            ),
        }

    # --- persistence --------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(
                {
                    "model": self.model,
                    "feature_names": self.feature_names,
                    "classes": self.classes,
                    "report": self.report.to_dict(),
                    "feature_spec": self.feature_spec,
                },
                fh,
            )
        path.with_suffix(".json").write_text(
            json.dumps(self.report.to_dict(), indent=2), encoding="utf-8"
        )
        log.info("Saved %s -> %s", type(self).__name__, path)
        return path

    def load(self, path: str | Path) -> None:
        with Path(path).open("rb") as fh:
            payload = pickle.load(fh)  # noqa: S301 - our own artefact
        self.model = payload["model"]
        self.feature_names = payload["feature_names"]
        self.classes = payload["classes"]
        self.feature_spec = payload.get("feature_spec", self.feature_spec)
        report = payload.get("report", {})
        self.report = ModelReport(
            trained=report.get("trained", True),
            reason=report.get("reason", ""),
            n_rows=report.get("n_rows", 0),
            cv_accuracy=report.get("cv_accuracy"),
            baseline_accuracy=report.get("baseline_accuracy"),
            beats_baseline=report.get("beats_baseline", False),
            backend=report.get("backend", ""),
        )


class ShotOutcomeModel(_BaseTableModel):
    """Predict the run outcome of a delivery (spec section 53)."""

    feature_spec = {
        "numeric": ["ball_speed_px_s", "ball_speed_kmh", "bounce_x", "bounce_y",
                    "shot_confidence", "front_elbow_angle", "front_knee_angle"],
        "categorical": ["shot_type", "length", "line"],
    }
    target_name = "outcome"

    def fit(self, rows: list[dict[str, Any]]) -> ModelReport:
        # `runs_of` rather than `r["runs"]`: a row that came back from pandas
        # carries NaN for a missing score, which is not None and cannot be
        # made an integer.
        scored = [(r, runs_of(r)) for r in rows]
        scored = [(r, value) for r, value in scored if value is not None]
        usable = [r for r, _ in scored]
        labels = [_bucket_outcome(value) for _, value in scored]
        if not usable:
            self.report = ModelReport(
                trained=False,
                reason=(
                    "No deliveries have run data. This system does not infer runs "
                    "from video; supply ball-by-ball runs to train an outcome model."
                ),
            )
            log.warning(self.report.reason)
            return self.report
        return self._fit(usable, labels)

    def predict(self, delivery: dict[str, Any]) -> dict[str, Any]:
        return self._predict(delivery)


class ShotRecommendationModel(_BaseTableModel):
    """Predict the likely shot given the delivery (spec section 54).

    Framed carefully: this predicts what shot *was* played given similar
    deliveries, which is a description of the batsman's habits, not a
    recommendation of what they *should* play.
    """

    feature_spec = {
        "numeric": ["ball_speed_px_s", "ball_speed_kmh", "bounce_x", "bounce_y"],
        "categorical": ["length", "line", "previous_shot"],
    }
    target_name = "shot_type"

    def fit(self, rows: list[dict[str, Any]]) -> ModelReport:
        enriched: list[dict[str, Any]] = []
        labels: list[str] = []
        previous: str | None = None
        for row in sorted(rows, key=lambda r: r.get("delivery_id", 0)):
            shot = shot_of(row)
            if shot in SHOT_CLASSES:
                enriched.append({**row, "previous_shot": previous or "none"})
                labels.append(shot)
                previous = shot
        if not enriched:
            self.report = ModelReport(
                trained=False, reason="No classified shots available to learn from."
            )
            return self.report
        return self._fit(enriched, labels)

    def predict(self, delivery: dict[str, Any], previous_shot: str | None = None) -> dict[str, Any]:
        result = self._predict({**delivery, "previous_shot": previous_shot or "none"})
        if result.get("available"):
            result["framing"] = (
                "Describes which shot this batsman has historically played to similar "
                "deliveries. It is not coaching advice about which shot to play."
            )
        return result
