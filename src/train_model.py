"""Model training, cross-validation comparison, and export pipeline for SentinelNOC."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_SEED = 42
STATUS_LABELS = {0: "Normal", 1: "Warning", 2: "Critical"}
FEATURE_COLUMNS = [
    "cpu_usage_pct",
    "memory_usage_pct",
    "server_temp_c",
    "bandwidth_util_pct",
    "packet_loss_pct",
    "network_latency_ms",
    "active_camera_streams",
    "ups_load_pct",
]


def critical_recall_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute recall specifically for the Critical class (status == 2)."""
    return float(recall_score(y_true, y_pred, labels=[2], average=None, zero_division=0)[0])


def build_candidate_pipelines(seed: int = RANDOM_SEED) -> dict[str, Pipeline]:
    """Create the three candidate scikit-learn Pipeline models for comparison."""
    return {
        "RandomForestClassifier": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=160,
                        max_depth=14,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "ExtraTreesClassifier": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=180,
                        max_depth=16,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "HistGradientBoostingClassifier": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        max_depth=8,
                        learning_rate=0.06,
                        l2_regularization=0.1,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def extract_feature_importances(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
) -> dict[str, float]:
    """Return normalized feature importances from tree attributes or permutation importance."""
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        raw = np.asarray(clf.feature_importances_, dtype=float)
    else:
        perm = permutation_importance(
            pipeline,
            X_test,
            y_test,
            n_repeats=8,
            random_state=RANDOM_SEED,
            scoring="f1_macro",
        )
        raw = np.maximum(0.0, perm.importances_mean)

    total = float(raw.sum())
    normalized = raw / total if total > 0 else np.full(len(feature_names), 1.0 / len(feature_names))
    ordered = sorted(
        zip(feature_names, normalized.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return {name: round(float(score), 4) for name, score in ordered}


def print_comparison_table(results: list[dict[str, Any]]) -> None:
    """Print a clean, readable model comparison table to stdout."""
    header = (
        f"{'Model':<32} | {'CV Acc':>8} | {'CV Macro F1':>11} | "
        f"{'CV Crit Rec':>11} | {'Test Acc':>8} | {'Test Macro F1':>13} | {'Test Crit Rec':>13}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print("SentinelNOC — 5-Fold Stratified CV & Holdout Test Comparison")
    print(sep)
    print(header)
    print(sep)
    for row in results:
        print(
            f"{row['model']:<32} | "
            f"{row['cv_accuracy']:>8.4f} | "
            f"{row['cv_macro_f1']:>11.4f} | "
            f"{row['cv_critical_recall']:>11.4f} | "
            f"{row['test_accuracy']:>8.4f} | "
            f"{row['test_macro_f1']:>13.4f} | "
            f"{row['test_critical_recall']:>13.4f}"
        )
    print(sep + "\n")


def train_and_evaluate(
    data_path: Path | None = None,
    model_output_path: Path | None = None,
    metrics_output_path: Path | None = None,
) -> dict[str, Any]:
    """Train, cross-validate, select, and export the best SentinelNOC pipeline."""
    project_root = Path(__file__).resolve().parent.parent
    data_path = data_path or (project_root / "data" / "telemetry_data.csv")
    model_output_path = model_output_path or (project_root / "models" / "downtime_model.joblib")
    metrics_output_path = metrics_output_path or (project_root / "models" / "metrics.json")

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS]
    y = df["status"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "critical_recall": make_scorer(critical_recall_score),
    }

    candidates = build_candidate_pipelines(seed=RANDOM_SEED)
    comparison_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}

    for name, pipeline in candidates.items():
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

        y_pred = pipeline.predict(X_test)
        test_acc = float(accuracy_score(y_test, y_pred))
        test_f1 = float(f1_score(y_test, y_pred, average="macro"))
        test_crit_rec = critical_recall_score(y_test.to_numpy(), y_pred)

        cv_acc = float(np.mean(cv_scores["test_accuracy"]))
        cv_f1 = float(np.mean(cv_scores["test_macro_f1"]))
        cv_crit_rec = float(np.mean(cv_scores["test_critical_recall"]))

        # Prioritize Macro F1-Score and Critical-Class Recall equally via CV composite score
        selection_score = 0.50 * cv_f1 + 0.50 * cv_crit_rec

        comparison_rows.append(
            {
                "model": name,
                "cv_accuracy": round(cv_acc, 4),
                "cv_macro_f1": round(cv_f1, 4),
                "cv_critical_recall": round(cv_crit_rec, 4),
                "cv_selection_score": round(selection_score, 4),
                "test_accuracy": round(test_acc, 4),
                "test_macro_f1": round(test_f1, 4),
                "test_critical_recall": round(test_crit_rec, 4),
            }
        )

    print_comparison_table(comparison_rows)

    best_row = max(
        comparison_rows,
        key=lambda r: (r["cv_selection_score"], r["cv_critical_recall"], r["cv_macro_f1"]),
    )
    best_model_name = best_row["model"]
    best_pipeline = fitted_models[best_model_name]

    y_pred_best = best_pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred_best))
    precision_macro = float(precision_score(y_test, y_pred_best, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred_best, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_pred_best, average="macro", zero_division=0))
    crit_recall = critical_recall_score(y_test.to_numpy(), y_pred_best)

    cls_report = classification_report(
        y_test,
        y_pred_best,
        target_names=[STATUS_LABELS[i] for i in sorted(STATUS_LABELS)],
        output_dict=True,
        zero_division=0,
    )
    conf_matrix = confusion_matrix(y_test, y_pred_best, labels=[0, 1, 2]).tolist()
    feature_importances = extract_feature_importances(best_pipeline, X_test, y_test, FEATURE_COLUMNS)

    joblib.dump(best_pipeline, model_output_path, compress=3)
    model_size_mb = round(model_output_path.stat().st_size / (1024 * 1024), 3)

    metrics_payload: dict[str, Any] = {
        "winning_model": best_model_name,
        "model_size_mb": model_size_mb,
        "feature_columns": FEATURE_COLUMNS,
        "status_labels": {str(k): v for k, v in STATUS_LABELS.items()},
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(accuracy, 4),
        "precision_macro": round(precision_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "macro_f1": round(macro_f1, 4),
        "critical_recall": round(crit_recall, 4),
        "classification_report": cls_report,
        "confusion_matrix": conf_matrix,
        "feature_importances": feature_importances,
        "model_comparison": comparison_rows,
    }

    with metrics_output_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    print(f"Selected winning model: {best_model_name}")
    print(f"Test Accuracy:   {accuracy:.4f}")
    print(f"Macro F1-Score:  {macro_f1:.4f}")
    print(f"Critical Recall: {crit_recall:.4f}")
    print(f"Saved model to:  {model_output_path} ({model_size_mb:.3f} MB)")
    print(f"Saved metrics to:{metrics_output_path}")

    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
