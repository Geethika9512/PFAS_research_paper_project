"""Task 2: predict detection/non-detection for each of 39 PFAS compounds.

Paper-inspired clean-room implementation:
- Influent: XGBoost, operational/context predictors only.
- Effluent: LightGBM, operational/context + influent PFAS predictors.
- Biosolids: XGBoost, operational/context + influent and effluent PFAS predictors.
- Detection labels: concentration > 2 ng/L for INF/EFF; concentration > 0 ng/L for BIO.
- Stratified 80/20 holdout. SMOTE is applied to training data only when feasible.

This trains one binary classifier per compound and phase (up to 117 models), which
is a one-vs-rest implementation of the multi-label detection task. It is not the
authors' original source code and does not claim exact reproduction.
"""
from __future__ import annotations
import argparse, json, re, sys, warnings
from pathlib import Path
from typing import Iterable
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WWTP-PFAS-CA.csv"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"

COMPOUNDS = [
    "PFBA", "PFPeA", "PFHxA", "PFHpA", "PFOA", "PFNA", "PFDA", "PFUnA",
    "PFDoA", "PFTrDA", "PFTA", "PFHxDA", "PFODA", "FTCA_33", "FTCA_53",
    "FTCA_73", "FTS_42", "FTS_62", "FTS_82", "FTS_102", "PFBS", "PFPeS",
    "PFHxS", "PFHpS", "PFOS", "PFNS", "PFDS", "PFDoS", "FOSA", "MeFOSA",
    "EtFOSA", "MeFOSE", "EtFOSE", "NMeFOSAA", "NEtFOSAA", "ADONA", "HFPO_DA",
    "ClPF3OUDS_11", "ClPF3ONS_9",
]
PHASES = ["INF", "EFF", "BIO"]
PHASE_ALGORITHM = {"INF": "XGBoost", "EFF": "LightGBM", "BIO": "XGBoost"}
THRESHOLD = {"INF": 2.0, "EFF": 2.0, "BIO": 0.0}
IDENTIFIER_OR_GEO = {"Global_ID", "Latitude", "Longitude", "City", "County", "Date"}

def is_pfas_column(col: str) -> bool:
    m = re.fullmatch(r"(.+)_(INF|EFF|BIO)", str(col), flags=re.I)
    return bool(m and m.group(1).upper() in {x.upper() for x in COMPOUNDS})

def compound_column(df: pd.DataFrame, compound: str, phase: str) -> str | None:
    target = f"{compound}_{phase}"
    return target if target in df.columns else None

def select_features(df: pd.DataFrame, phase: str) -> pd.DataFrame:
    pfas_cols = [c for c in df.columns if is_pfas_column(c)]
    total_cols = [c for c in df.columns if str(c).upper().startswith("PFAS_TOTAL_")]
    allowed_pfas = set()
    if phase in ("EFF", "BIO"):
        allowed_pfas.update(c for c in pfas_cols if str(c).upper().endswith("_INF"))
    if phase == "BIO":
        allowed_pfas.update(c for c in pfas_cols if str(c).upper().endswith("_EFF"))
    excluded = set(total_cols) | IDENTIFIER_OR_GEO | (set(pfas_cols) - allowed_pfas)
    return df[[c for c in df.columns if c not in excluded]].copy()

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = [c for c in X.columns if (
        pd.api.types.is_object_dtype(X[c]) or pd.api.types.is_string_dtype(X[c]) or
        isinstance(X[c].dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(X[c]))]
    numeric = [c for c in X.columns if c not in categorical]
    water_quality = [c for c in numeric if str(c).upper().endswith(("_INF", "_EFF"))]
    other_numeric = [c for c in numeric if c not in water_quality]
    transformers = []
    if water_quality:
        transformers.append(("water_quality", SimpleImputer(strategy="mean"), water_quality))
    if other_numeric:
        transformers.append(("numeric_zero", SimpleImputer(strategy="constant", fill_value=0), other_numeric))
    if categorical:
        cat = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
        transformers.append(("categorical", cat, categorical))
    return ColumnTransformer(transformers=transformers, remainder="drop")

def make_estimator(phase: str, quick: bool, seed: int):
    n_estimators = 80 if quick else 250
    if PHASE_ALGORITHM[phase] == "LightGBM":
        return LGBMClassifier(n_estimators=n_estimators, learning_rate=0.05, num_leaves=31,
                              verbosity=-1, random_state=seed, n_jobs=2, class_weight=None)
    return XGBClassifier(n_estimators=n_estimators, max_depth=3 if quick else 4,
                         learning_rate=0.05, subsample=0.9, colsample_bytree=0.8,
                         objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                         random_state=seed, n_jobs=2)

def train_one(df: pd.DataFrame, compound: str, phase: str, seed: int, quick: bool) -> dict | None:
    target_col = compound_column(df, compound, phase)
    if target_col is None:
        return None
    concentration = pd.to_numeric(df[target_col], errors="coerce")
    observed = concentration.notna()
    y_all = (concentration.loc[observed] > THRESHOLD[phase]).astype(int)
    X_all = select_features(df.loc[observed], phase)
    # Apply paper's low-observation rule to water-quality variables and remove all-empty columns.
    X_all = X_all.dropna(axis=1, how="all")
    low_obs = [c for c in X_all.columns if str(c).upper().endswith(("_INF", "_EFF")) and X_all[c].notna().mean() < 0.10]
    X_all = X_all.drop(columns=low_obs, errors="ignore")
    if X_all.empty or y_all.nunique() < 2:
        print(f"SKIP {phase}/{compound}: insufficient features or only one target class.")
        return None
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=0.20, random_state=seed, stratify=y_all)
    except ValueError as exc:
        print(f"SKIP {phase}/{compound}: stratified split failed: {exc}")
        return None
    preprocessor = build_preprocessor(X_train)
    class_counts = y_train.value_counts()
    minority = int(class_counts.min())
    steps = [("preprocess", preprocessor)]
    smote_note = "SMOTE skipped: minority class count below 2."
    if minority >= 2:
        steps.append(("smote", SMOTE(random_state=seed, k_neighbors=min(5, minority - 1))))
        smote_note = f"SMOTE applied with k_neighbors={min(5, minority - 1)}."
    steps.append(("model", make_estimator(phase, quick, seed)))
    pipeline = ImbPipeline(steps)
    pipeline.fit(X_train, y_train)
    pred = np.asarray(pipeline.predict(X_test)).astype(int).ravel()
    prob = None
    try:
        classes = list(pipeline.classes_) if hasattr(pipeline, "classes_") else list(pipeline.named_steps["model"].classes_)
        p = pipeline.predict_proba(X_test)
        if 1 in classes:
            prob = np.asarray(p)[:, classes.index(1)]
    except Exception:
        pass
    auc = float(roc_auc_score(y_test, prob)) if prob is not None and y_test.nunique() == 2 else None
    metrics = {
        "task": 2, "phase": phase, "compound": compound, "target_column": target_col,
        "algorithm": PHASE_ALGORITHM[phase], "detection_threshold_ng_l": THRESHOLD[phase],
        "rows_used": int(len(y_all)), "features_used": int(X_all.shape[1]),
        "detected_count": int(y_all.sum()), "non_detected_count": int((y_all == 0).sum()),
        "smote": smote_note, "holdout_accuracy": float(accuracy_score(y_test, pred)),
        "holdout_precision": float(precision_score(y_test, pred, zero_division=0)),
        "holdout_recall": float(recall_score(y_test, pred, zero_division=0)),
        "holdout_f1": float(f1_score(y_test, pred, zero_division=0)), "holdout_roc_auc": auc,
        "confusion_matrix_labels_0_then_1": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
        "features": list(X_all.columns),
    }
    stem = f"task2_{phase}_{compound}"
    MODELS.mkdir(parents=True, exist_ok=True); OUTPUTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "features": list(X_all.columns), "phase": phase,
                 "compound": compound, "algorithm": PHASE_ALGORITHM[phase],
                 "threshold": THRESHOLD[phase]}, MODELS / f"{stem}.joblib")
    (OUTPUTS / f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pred_df = pd.DataFrame({"row_index": y_test.index, "actual_detection": y_test.to_numpy(),
                            "predicted_detection": pred,
                            "probability_detected": prob if prob is not None else np.nan})
    pred_df.to_csv(OUTPUTS / f"{stem}_predictions.csv", index=False)
    print(f"{phase}/{compound}: {PHASE_ALGORITHM[phase]} | F1={metrics['holdout_f1']:.3f} | Acc={metrics['holdout_accuracy']:.3f}")
    return metrics

def main() -> int:
    parser = argparse.ArgumentParser(description="Train Task 2 per-compound PFAS detection classifiers")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--quick", action="store_true", help="Use 80 trees for a faster initial test; full mode uses 250 trees")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=PHASES)
    parser.add_argument("--compounds", nargs="+", default=COMPOUNDS, help="Optional compound subset for smoke tests")
    args = parser.parse_args()
    if not args.data.exists():
        print(f"Dataset not found: {args.data}", file=sys.stderr); return 2
    df = pd.read_csv(args.data, low_memory=False)
    print(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns")
    print("Task 2: per-compound detection; thresholds INF/EFF >2 ng/L, BIO >0 ng/L")
    print("Algorithms: INF=XGBoost, EFF=LightGBM, BIO=XGBoost; SMOTE on training data where feasible")
    all_metrics = []
    for phase in args.phases:
        for compound in args.compounds:
            result = train_one(df, compound, phase, args.seed, args.quick)
            if result is not None: all_metrics.append(result)
    if not all_metrics:
        print("No Task 2 models were trained. Check compound column names and class balance.", file=sys.stderr)
        return 1
    summary = pd.DataFrame([{k: m.get(k) for k in ["phase", "compound", "algorithm", "detection_threshold_ng_l", "rows_used", "features_used", "detected_count", "non_detected_count", "holdout_accuracy", "holdout_precision", "holdout_recall", "holdout_f1", "holdout_roc_auc"]} for m in all_metrics])
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUTS / "task2_summary.csv", index=False)
    print(f"\nSaved {len(all_metrics)} models; summary: outputs/task2_summary.csv")
    print("Run the full command after the quick smoke test to train all 39 compounds x 3 phases:")
    print("python src/train_task2.py")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
