"""Task 1: PFAS total-risk classification based on the paper's methods.

Default model: CatBoost + SMOTE, stratified 80/20 holdout, 5-fold grid search.
Default features: non-PFAS operational/water-quality/socioeconomic features only.
Optional feature set 'phase_aware' allows upstream PFAS measurements as inputs:
  influent: no PFAS inputs; effluent: influent PFAS; biosolids: influent + effluent PFAS.

This script is a reproducible implementation of the described workflow, not a
claim of bit-for-bit reproduction of the authors' original source code.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WWTP-PFAS-CA.csv"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"

PFAS_COMPOUNDS = {
    "PFBA", "PFPeA", "PFHxA", "PFHpA", "PFOA", "PFNA", "PFDA", "PFUnA",
    "PFDoA", "PFTrDA", "PFTA", "PFHxDA", "PFODA", "FTCA_33", "FTCA_53",
    "FTCA_73", "FTS_42", "FTS_62", "FTS_82", "FTS_102", "PFBS", "PFPeS",
    "PFHxS", "PFHpS", "PFOS", "PFNS", "PFDS", "PFDoS", "FOSA", "MeFOSA",
    "EtFOSA", "MeFOSE", "EtFOSE", "NMeFOSAA", "NEtFOSAA", "ADONA", "HFPO_DA",
    "ClPF3OUDS_11", "ClPF3ONS_9",
}

PHASES = {
    "INF": {"display": "influent", "target": "PFAS_total_INF", "allowed_upstream": []},
    "EFF": {"display": "effluent", "target": "PFAS_total_EFF", "allowed_upstream": ["INF"]},
    "BIO": {"display": "biosolids", "target": "PFAS_total_BIO", "allowed_upstream": ["INF", "EFF"]},
}

# Columns that identify a facility, a location, or a sample rather than a
# generalizable predictor. The paper excludes geospatial features.
IDENTIFIER_OR_GEO = {
    "Global_ID", "Latitude", "Longitude", "City", "County", "Date",
}


def pfas_measurement_columns(columns: Iterable[str]) -> list[str]:
    """Return the 39 known compound columns ending in _INF, _EFF or _BIO."""
    out = []
    for col in columns:
        name = str(col)
        match = re.fullmatch(r"(.+)_(INF|EFF|BIO)", name, flags=re.IGNORECASE)
        if match and match.group(1).upper() in {x.upper() for x in PFAS_COMPOUNDS}:
            out.append(name)
    return out


def phase_pfas_columns(columns: Iterable[str], phase: str) -> list[str]:
    suffix = f"_{phase}"
    return [c for c in pfas_measurement_columns(columns)
            if c.upper().endswith(suffix)]


def get_target(df: pd.DataFrame, phase: str) -> pd.Series:
    """Use supplied total column where present; otherwise sum compound columns."""
    target_col = PHASES[phase]["target"]
    if target_col in df.columns:
        total = pd.to_numeric(df[target_col], errors="coerce")
    else:
        compounds = phase_pfas_columns(df.columns, phase)
        if not compounds:
            raise ValueError(
                f"Cannot find {target_col} or compound columns ending in _{phase}. "
                "Check outputs/dataset_columns.txt and the original CSV."
            )
        total = df[compounds].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    labels = pd.Series(pd.NA, index=total.index, dtype="Int64")
    observed = total.notna()
    if phase in ("INF", "EFF"):
        # Paper's total-PFAS risk threshold: above 70 ng/L is high risk.
        labels.loc[observed] = (total.loc[observed] > 70).astype(int)
    else:
        # Biosolids: any detected amount is classed as high risk.
        labels.loc[observed] = (total.loc[observed] > 0).astype(int)
    return labels


def select_features(df: pd.DataFrame, phase: str, feature_set: str) -> pd.DataFrame:
    cols = list(df.columns)
    pfas_cols = pfas_measurement_columns(cols)
    total_cols = [c for c in cols if str(c).upper().startswith("PFAS_TOTAL_")]
    excluded = set(total_cols) | set(IDENTIFIER_OR_GEO)
    # Exclude all PFAS concentration columns in operational-only experiment.
    if feature_set == "operational":
        excluded.update(pfas_cols)
    elif feature_set == "phase_aware":
        # Only measurements available upstream of the target phase are allowed.
        allowed = set()
        for upstream in PHASES[phase]["allowed_upstream"]:
            allowed.update(phase_pfas_columns(cols, upstream))
        excluded.update(set(pfas_cols) - allowed)
    else:
        raise ValueError("feature_set must be 'operational' or 'phase_aware'")
    selected = [c for c in cols if c not in excluded]
    if not selected:
        raise ValueError("No predictor columns remain after exclusions.")
    return df[selected].copy()


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    # Treat object/string/category/bool fields as categorical. Numeric columns
    # ending in _INF/_EFF/_BIO that are not PFAS are treated as water-quality
    # fields and mean-imputed; other numeric missing values are filled with zero.
    categorical = [c for c in X.columns if
                   (pd.api.types.is_object_dtype(X[c]) or
                    pd.api.types.is_string_dtype(X[c]) or
                    pd.api.types.is_categorical_dtype(X[c]) or
                    pd.api.types.is_bool_dtype(X[c]))]
    numeric = [c for c in X.columns if c not in categorical]
    water_quality_numeric = [c for c in numeric if
                             str(c).upper().endswith(("_INF", "_EFF"))]
    other_numeric = [c for c in numeric if c not in water_quality_numeric]

    transformers = []
    if water_quality_numeric:
        transformers.append(("water_quality", SimpleImputer(strategy="mean"), water_quality_numeric))
    if other_numeric:
        transformers.append(("numeric_zero", SimpleImputer(strategy="constant", fill_value=0), other_numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
        transformers.append(("categorical", cat_pipe, categorical))
    return ColumnTransformer(transformers=transformers, remainder="drop"), categorical, numeric


def safe_smote(X_train: np.ndarray, y_train: pd.Series, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    counts = pd.Series(y_train).value_counts()
    if len(counts) < 2:
        raise ValueError("Risk target has only one class after labeling; cannot train classifier.")
    minority_count = int(counts.min())
    if minority_count < 2:
        return X_train, np.asarray(y_train), "SMOTE skipped: minority class has fewer than 2 rows."
    k_neighbors = min(5, minority_count - 1)
    sampler = SMOTE(random_state=seed, k_neighbors=k_neighbors)
    X_res, y_res = sampler.fit_resample(X_train, y_train)
    return X_res, y_res, f"SMOTE applied (k_neighbors={k_neighbors})."


def train_one(df: pd.DataFrame, phase: str, feature_set: str, seed: int, quick: bool) -> dict:
    display = PHASES[phase]["display"]
    y_all = get_target(df, phase)
    valid = y_all.notna()
    y = y_all.loc[valid].astype(int)
    X_raw = select_features(df.loc[valid], phase, feature_set)

    # Drop columns with no observed values, and water-quality columns with <10%
    # observations, as described in the paper.
    X_raw = X_raw.dropna(axis=1, how="all")
    low_observation_water_quality = [
        c for c in X_raw.columns
        if str(c).upper().endswith(("_INF", "_EFF")) and X_raw[c].notna().mean() < 0.10
    ]
    X_raw = X_raw.drop(columns=low_observation_water_quality, errors="ignore")
    if X_raw.shape[1] == 0:
        raise ValueError(f"No usable features for {display} / {feature_set}.")

    # Split before fitting imputation/encoding to avoid validation leakage.
    try:
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_raw, y, test_size=0.20, random_state=seed, stratify=y
        )
    except ValueError as exc:
        raise ValueError(
            f"Could not make stratified train/test split for {display}. "
            f"Class counts: {y.value_counts().to_dict()}. Details: {exc}"
        ) from exc

    preprocessor, categorical, numeric = build_preprocessor(X_train_raw)
    base = ImbPipeline([
        ("preprocess", preprocessor),
        ("smote", SMOTE(random_state=seed)),
        ("model", CatBoostClassifier(
            loss_function="Logloss", eval_metric="F1", verbose=False,
            random_seed=seed, allow_writing_files=False, thread_count=-1,
        )),
    ])
    if quick:
        grid = {"model__depth": [5], "model__learning_rate": [0.05], "model__iterations": [250]}
        requested_cv_splits = 3
    else:
        grid = {"model__depth": [4, 6], "model__learning_rate": [0.03, 0.1], "model__iterations": [300]}
        requested_cv_splits = 5
    min_class_count = int(y_train.value_counts().min())
    cv_splits = min(requested_cv_splits, min_class_count)
    if cv_splits < 2:
        raise ValueError("Not enough samples per class for cross-validation in the training split.")
    # SMOTE is inside the imbalanced-learn pipeline, so it is fit only on each
    # CV training fold and never sees that fold's validation rows.
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(
        estimator=base, param_grid=grid, scoring="f1", cv=cv,
        n_jobs=1, refit=True, error_score="raise", verbose=1,
    )
    search.fit(X_train_raw, y_train)
    model = search.best_estimator_

    pred = model.predict(X_test_raw).astype(int).ravel()
    try:
        prob = model.predict_proba(X_test_raw)[:, 1]
        auc = float(roc_auc_score(y_test, prob)) if y_test.nunique() == 2 else None
    except Exception:
        auc = None
    smote_note = "SMOTE is applied within each training fold and the final training fit."

    metrics = {
        "phase": display,
        "phase_code": phase,
        "feature_set": feature_set,
        "rows_used": int(len(y)),
        "features_used": int(X_raw.shape[1]),
        "class_counts_before_split": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "best_params": search.best_params_,
        "best_cv_f1_after_smote": float(search.best_score_),
        "holdout_accuracy": float(accuracy_score(y_test, pred)),
        "holdout_precision": float(precision_score(y_test, pred, zero_division=0)),
        "holdout_recall": float(recall_score(y_test, pred, zero_division=0)),
        "holdout_f1": float(f1_score(y_test, pred, zero_division=0)),
        "holdout_roc_auc": auc,
        "smote": smote_note,
        "excluded_low_observation_water_quality_columns": low_observation_water_quality,
        "confusion_matrix_labels_0_then_1": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(y_test, pred, labels=[0, 1], output_dict=True, zero_division=0),
        "features": list(X_raw.columns),
    }

    stem = f"task1_{phase.lower()}_{feature_set}"
    MODELS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model,
                 "features": list(X_raw.columns), "phase": phase,
                 "feature_set": feature_set}, MODELS / f"{stem}.joblib")
    (OUTPUTS / f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"actual": y_test, "predicted": pred,
                  "probability_high_risk": prob if auc is not None else np.nan},
                 index=y_test.index).to_csv(OUTPUTS / f"{stem}_predictions.csv", index_label="row_index")

    print(f"\n=== {display.upper()} | {feature_set.upper()} ===")
    print(f"Rows: {len(y)} | Features: {X_raw.shape[1]} | {smote_note}")
    print(f"Best parameters: {search.best_params_}")
    print(f"{cv_splits}-fold CV F1: {search.best_score_:.4f}")
    print(f"Holdout accuracy: {metrics['holdout_accuracy']:.4f}")
    print(f"Holdout precision: {metrics['holdout_precision']:.4f}")
    print(f"Holdout recall: {metrics['holdout_recall']:.4f}")
    print(f"Holdout F1: {metrics['holdout_f1']:.4f}")
    print(f"Holdout ROC-AUC: {auc if auc is not None else 'not available'}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix_labels_0_then_1']}")
    print(f"Saved: outputs/{stem}_metrics.json, outputs/{stem}_predictions.csv, models/{stem}.joblib")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train paper-inspired Task 1 PFAS risk classifiers")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to WWTP-PFAS-CA.csv")
    parser.add_argument("--feature-set", choices=["operational", "phase_aware", "both"], default="operational")
    parser.add_argument("--quick", action="store_true", help="Use a smaller 3-fold search for a first smoke test")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.data.exists():
        print(f"Dataset not found: {args.data}\nSave the original CSV to {DATA_PATH} or pass --data PATH", file=sys.stderr)
        return 2
    df = pd.read_csv(args.data, low_memory=False)
    print(f"Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Targets: PFAS_total_INF / PFAS_total_EFF / PFAS_total_BIO (or sums of compound columns)")
    feature_sets = ["operational", "phase_aware"] if args.feature_set == "both" else [args.feature_set]
    all_metrics = []
    for phase in PHASES:
        for feature_set in feature_sets:
            all_metrics.append(train_one(df, phase, feature_set, args.seed, args.quick))
    summary = [{k: m[k] for k in ["phase", "feature_set", "rows_used", "features_used", "holdout_accuracy",
                                     "holdout_precision", "holdout_recall", "holdout_f1", "holdout_roc_auc",
                                     "best_cv_f1_after_smote", "best_params"]} for m in all_metrics]
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(OUTPUTS / "task1_summary.csv", index=False)
    print("\nSummary saved to outputs/task1_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
