"""Task 3: XGBoost regression for 11 PFAS concentrations in INF/EFF/BIO.

Paper-based design: XGBoost concentration regression; 11 compounds; phase-aware
predictors (INF: operational/context only, EFF: plus influent PFAS, BIO: plus
influent and effluent PFAS); 80/20 holdout; RMSE and R2. Random Forest feature
importance is also exported as described in the paper. This is a clean-room
implementation, not the authors' original source code.
"""
from __future__ import annotations
import argparse, json, re, sys, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WWTP-PFAS-CA.csv"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
COMPOUNDS = ["PFBA", "PFPeA", "PFHxA", "PFHpA", "PFOA", "PFNA", "PFDA", "PFBS", "PFHxS", "PFOS", "HFPO_DA"]
PHASES = ["INF", "EFF", "BIO"]
IDENTIFIER_OR_GEO = {"Global_ID", "Latitude", "Longitude", "City", "County", "Date"}

def is_pfas_column(col: str) -> bool:
    m = re.fullmatch(r"(.+)_(INF|EFF|BIO)", str(col), flags=re.I)
    return bool(m and m.group(1).upper() in {x.upper() for x in COMPOUNDS + [
        "PFUnA", "PFDoA", "PFTrDA", "PFTA", "PFHxDA", "PFODA", "FTCA_33", "FTCA_53", "FTCA_73",
        "FTS_42", "FTS_62", "FTS_82", "FTS_102", "PFPeS", "PFHpS", "PFNS", "PFDS", "PFDoS",
        "FOSA", "MeFOSA", "EtFOSA", "MeFOSE", "EtFOSE", "NMeFOSAA", "NEtFOSAA", "ADONA",
        "ClPF3OUDS_11", "ClPF3ONS_9"]})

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
    categorical = [c for c in X.columns if (pd.api.types.is_object_dtype(X[c]) or
        pd.api.types.is_string_dtype(X[c]) or isinstance(X[c].dtype, pd.CategoricalDtype) or
        pd.api.types.is_bool_dtype(X[c]))]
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

def train_one(df: pd.DataFrame, compound: str, phase: str, seed: int, quick: bool):
    target_col = f"{compound}_{phase}"
    if target_col not in df.columns:
        print(f"SKIP {phase}/{compound}: missing target column {target_col}")
        return None
    y_num = pd.to_numeric(df[target_col], errors="coerce")
    observed = y_num.notna()
    y = y_num.loc[observed].clip(lower=0).astype(float)
    X = select_features(df.loc[observed], phase).dropna(axis=1, how="all")
    low_obs = [c for c in X.columns if str(c).upper().endswith(("_INF", "_EFF")) and X[c].notna().mean() < 0.10]
    X = X.drop(columns=low_obs, errors="ignore")
    if X.empty or len(y) < 10:
        print(f"SKIP {phase}/{compound}: insufficient rows or features")
        return None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=seed)
    preprocessor = build_preprocessor(X_train)
    base = XGBRegressor(objective="reg:squarederror", eval_metric="rmse", random_state=seed,
                        n_jobs=2, tree_method="hist", verbosity=0, subsample=0.9, colsample_bytree=0.8)
    pipeline = Pipeline([("preprocess", preprocessor), ("model", base)])
    if quick:
        pipeline.set_params(model__n_estimators=80, model__max_depth=3, model__learning_rate=0.05)
        pipeline.fit(X_train, y_train)
        best_params = {"model__n_estimators": 80, "model__max_depth": 3, "model__learning_rate": 0.05}
        cv_rmse = None
    else:
        grid = {"model__n_estimators": [200], "model__max_depth": [3, 5], "model__learning_rate": [0.03, 0.1]}
        cv = KFold(n_splits=3, shuffle=True, random_state=seed)
        search = GridSearchCV(pipeline, grid, scoring="neg_root_mean_squared_error", cv=cv,
                              n_jobs=1, refit=True, verbose=0, error_score="raise")
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        best_params = search.best_params_
        cv_rmse = float(-search.best_score_)
    pred_raw = np.asarray(pipeline.predict(X_test)).reshape(-1)
    # Concentrations cannot be negative; clamp model estimates at zero for reporting.
    pred = np.clip(pred_raw, 0, None)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mae = float(mean_absolute_error(y_test, pred))
    r2 = float(r2_score(y_test, pred)) if len(y_test) > 1 and y_test.nunique() > 1 else None
    metrics = {"task": 3, "phase": phase, "compound": compound, "target_column": target_col,
        "algorithm": "XGBoostRegressor", "rows_used": int(len(y)), "features_used": int(X.shape[1]),
        "target_mean_ng_l": float(y.mean()), "target_median_ng_l": float(y.median()),
        "holdout_rmse_ng_l": rmse, "holdout_mae_ng_l": mae, "holdout_r2": r2,
        "best_cv_rmse_ng_l": cv_rmse, "best_params": best_params, "features": list(X.columns)}
    MODELS.mkdir(parents=True, exist_ok=True); OUTPUTS.mkdir(parents=True, exist_ok=True)
    stem = f"task3_{phase}_{compound}"
    joblib.dump({"pipeline": pipeline, "features": list(X.columns), "phase": phase,
                 "compound": compound, "algorithm": "XGBoostRegressor", "target_units": "ng/L"},
                MODELS / f"{stem}.joblib")
    (OUTPUTS / f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"row_index": y_test.index, "actual_concentration_ng_l": y_test.to_numpy(),
                  "predicted_concentration_ng_l": pred}).to_csv(OUTPUTS / f"{stem}_predictions.csv", index=False)
    # The paper reports Random Forest-based feature importance for Task 3.
    try:
        Xtr_transformed = pipeline.named_steps["preprocess"].transform(X_train)
        rf = RandomForestRegressor(n_estimators=100 if quick else 200, random_state=seed, n_jobs=2,
                                   min_samples_leaf=2)
        rf.fit(Xtr_transformed, y_train)
        try:
            names = pipeline.named_steps["preprocess"].get_feature_names_out()
        except Exception:
            names = [f"feature_{i}" for i in range(Xtr_transformed.shape[1])]
        importance = pd.DataFrame({"feature": list(names), "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
        importance.to_csv(OUTPUTS / f"{stem}_rf_feature_importance.csv", index=False)
    except Exception as exc:
        warnings.warn(f"Could not calculate Random Forest feature importance for {stem}: {exc}")
    print(f"{phase}/{compound}: XGBoostRegressor | RMSE={rmse:.3f} ng/L | R2={r2 if r2 is not None else 'NA'}")
    return metrics

def main() -> int:
    parser = argparse.ArgumentParser(description="Train Task 3 XGBoost PFAS concentration regressors")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--quick", action="store_true", help="Use 80 trees without grid search for a quick test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=PHASES)
    parser.add_argument("--compounds", nargs="+", default=COMPOUNDS, help="Optional compound subset for testing")
    args = parser.parse_args()
    if not args.data.exists():
        print(f"Dataset not found: {args.data}", file=sys.stderr); return 2
    df = pd.read_csv(args.data, low_memory=False)
    print(f"Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Task 3: XGBoost regression for 11 PFAS concentrations; metrics RMSE, MAE, R2")
    print("INF uses operational/context predictors; EFF adds INF PFAS; BIO adds INF and EFF PFAS.")
    all_metrics = []
    for phase in args.phases:
        for compound in args.compounds:
            result = train_one(df, compound, phase, args.seed, args.quick)
            if result is not None: all_metrics.append(result)
    if not all_metrics:
        print("No Task 3 models were trained. Check target column names and missing values.", file=sys.stderr)
        return 1
    summary_cols = ["phase", "compound", "algorithm", "rows_used", "features_used", "holdout_rmse_ng_l", "holdout_mae_ng_l", "holdout_r2", "best_cv_rmse_ng_l"]
    summary = pd.DataFrame([{k: m.get(k) for k in summary_cols} for m in all_metrics])
    summary.to_csv(OUTPUTS / "task3_summary.csv", index=False)
    print(f"\nSaved {len(all_metrics)} Task 3 models; summary: outputs/task3_summary.csv")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
