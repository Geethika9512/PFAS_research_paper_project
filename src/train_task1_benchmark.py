"""Task 1: benchmark the 13 algorithms discussed in the PFAS paper.

Run from project root:
  python src/train_task1_benchmark.py --quick --feature-set operational
  python src/train_task1_benchmark.py --feature-set both

Outputs: outputs/task1_benchmark_summary.csv, outputs/task1_benchmark_skipped.csv
This is an independent reproduction attempt, not the authors' original code.
"""
from __future__ import annotations
import argparse, json, re, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
#metrics importing
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'WWTP-PFAS-CA.csv'
OUTPUTS = ROOT / 'outputs'
MODELS = ROOT / 'models'
PHASES = ['INF', 'EFF', 'BIO']


def optional_model(name, quick, seed):
    """Return estimator, or None when an optional package is not installed."""
    if name == 'GaussianNB': return GaussianNB()
    if name == 'Logistic Regression': return LogisticRegression(max_iter=1500, class_weight=None, random_state=seed)
    if name == 'SVC': return SVC(probability=True, random_state=seed)
    if name == 'XGBoost':
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=80 if quick else 250, max_depth=4, learning_rate=.05,
                subsample=.9, colsample_bytree=.9, eval_metric='logloss', random_state=seed,
                n_jobs=-1, verbosity=0)
        except ImportError: return None
    if name == 'LightGBM':
        try:
            from lightgbm import LGBMClassifier
            return LGBMClassifier(n_estimators=80 if quick else 250, learning_rate=.05,
                class_weight=None, random_state=seed, n_jobs=-1, verbosity=-1)
        except ImportError: return None
    if name == 'CatBoost':
        try:
            from catboost import CatBoostClassifier
            return CatBoostClassifier(iterations=80 if quick else 250, depth=5, learning_rate=.05,
                verbose=False, random_seed=seed, allow_writing_files=False, thread_count=-1)
        except ImportError: return None
    if name == 'TabNet':
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier
            # Wrapper to preserve sklearn fit/predict API.
            from sklearn.base import BaseEstimator, ClassifierMixin
            class TabNetWrapper(ClassifierMixin, BaseEstimator):
                def __init__(self, seed=42, epochs=10): self.seed=seed; self.epochs=epochs
                def fit(self, X, y):
                    self.model = TabNetClassifier(seed=self.seed, verbose=0)
                    self.model.fit(np.asarray(X, dtype=np.float32), np.asarray(y),
                        max_epochs=self.epochs, patience=5, batch_size=256, virtual_batch_size=128)
                    self.classes_ = np.unique(y); return self
                def predict(self, X): return self.model.predict(np.asarray(X, dtype=np.float32))
                def predict_proba(self, X): return self.model.predict_proba(np.asarray(X, dtype=np.float32))
            return TabNetWrapper(seed=seed, epochs=10 if quick else 50)
        except ImportError: return None
    if name == 'Random Forest': 
        return RandomForestClassifier(n_estimators=100 if quick else 300, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    if name == 'LDA': 
        return LinearDiscriminantAnalysis()
    if name == 'QDA': 
        return QuadraticDiscriminantAnalysis(reg_param=.1)
    if name == 'KNN': 
        return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    if name == 'Gaussian Process': 
        return GaussianProcessClassifier(kernel=1.0 * RBF(1.0), optimizer=None, random_state=seed, n_jobs=-1)
    if name == 'AdaBoost': 
        return AdaBoostClassifier(n_estimators=50 if quick else 150, learning_rate=.5, random_state=seed)
    return None

ALGORITHMS = ['GaussianNB', 'Logistic Regression', 'SVC', 'XGBoost', 'LightGBM', 'CatBoost',
              'TabNet', 'Random Forest', 'LDA', 'QDA', 'KNN', 'Gaussian Process', 'AdaBoost']


def is_pfas_concentration_col(col):
    c = str(col)
    return bool(re.fullmatch(r'.+_(INF|EFF|BIO)', c, flags=re.I)) and not c.upper().startswith('PFAS_TOTAL_')


def make_X(df, phase, feature_set):
    excluded = {
        'PFAS_total_INF',
        'PFAS_total_EFF',
        'PFAS_total_BIO',
        'Global_ID',
        'Date'
    }

    concentration_cols = [
        c for c in df.columns
        if is_pfas_concentration_col(c)
    ]

    if feature_set == 'operational':
        # No individual PFAS concentration inputs
        excluded.update(concentration_cols)

    else:
        # Phase-aware inputs: only previous-phase PFAS measurements
        allowed_phases = {
            'INF': [],
            'EFF': ['INF'],
            'BIO': ['INF', 'EFF']
        }[phase]

        for col in concentration_cols:
            col_phase = col.rsplit('_', 1)[-1].upper()

            if col_phase not in allowed_phases:
                excluded.add(col)

    return df[
        [c for c in df.columns if c not in excluded]
    ].copy()
def make_pipeline(model, X, use_smote, seed):
    numeric = X.select_dtypes(include=[np.number, 'bool']).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numeric))
    if categorical:
        transformers.append(('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical))
    pre = ColumnTransformer(transformers, remainder='drop', verbose_feature_names_out=False)
    if use_smote:
        try:
            from imblearn.pipeline import Pipeline as ImbPipeline
            from imblearn.over_sampling import SMOTE
            return ImbPipeline([('preprocess', pre), ('smote', SMOTE(random_state=seed)), ('model', model)])
        except ImportError:
            pass
    return Pipeline([('preprocess', pre), ('model', model)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=DATA_PATH)
    ap.add_argument('--quick', action='store_true', help='Use a smaller sample and faster model settings for a smoke test')
    ap.add_argument('--feature-set', choices=['operational', 'full', 'both'], default='both')
    ap.add_argument('--phases', nargs='+', choices=PHASES, default=PHASES)
    ap.add_argument('--algorithms', nargs='+', choices=ALGORITHMS, default=ALGORITHMS)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smote', action='store_true', help='Apply SMOTE to training folds; default is no SMOTE for fair baseline comparison')
    args = ap.parse_args()
    if not args.data.exists():
        raise SystemExit(f'Dataset not found: {args.data}. Put WWTP-PFAS-CA.csv in data/ or pass --data.')
    df = pd.read_csv(args.data, low_memory=False)
    print(f'Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns')
    feature_sets = ['operational', 'full'] if args.feature_set == 'both' else [args.feature_set]
    OUTPUTS.mkdir(parents=True, exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True)
    results, skipped = [], []
    for phase in args.phases:
        target_col = f'PFAS_total_{phase}'
        if target_col not in df.columns:
            skipped.append({'phase': phase, 'feature_set': '', 'algorithm': '', 'reason': f'Missing target {target_col}'})
            continue
        target_values = pd.to_numeric(df[target_col], errors='coerce')
        threshold = 0 if phase == 'BIO' else 70
        y_all = (target_values > threshold).astype('Int64')
        valid = target_values.notna()
        y = y_all[valid].astype(int)
        if y.nunique() < 2 or y.value_counts().min() < 3:
            skipped.append({'phase': phase, 'feature_set': '', 'algorithm': '', 'reason': 'Insufficient target class counts'})
            continue
        for fs in feature_sets:
            X = make_X(df.loc[valid].reset_index(drop=True), phase, fs)
            X = X.replace([np.inf, -np.inf], np.nan)
            # Quick mode keeps a stratified subset to make all-algorithm smoke tests practical.
            if args.quick and len(X) > 500:
                _, X, _, y = train_test_split(X, y, test_size=500, random_state=args.seed, stratify=y)
                X = X.reset_index(drop=True); y = y.reset_index(drop=True)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=args.seed, stratify=y)
            for name in args.algorithms:
                model = optional_model(name, args.quick, args.seed)
                if model is None:
                    skipped.append({'phase': phase, 'feature_set': fs, 'algorithm': name, 'reason': 'Optional dependency not installed'})
                    print(f'SKIP {phase}/{fs}/{name}: optional dependency missing')
                    continue
                start = time.time()
                try:
                    pipe = make_pipeline(model, X_train, args.smote, args.seed)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', category=Warning)
                        pipe.fit(X_train, y_train)
                        pred = np.asarray(pipe.predict(X_test)).astype(int)
                        try:
                            probs = np.asarray(pipe.predict_proba(X_test))[:, list(pipe.classes_).index(1)]
                        except Exception:
                            probs = None
                    row = {'phase': phase, 'target': target_col, 'threshold_ng_l': threshold,
                        'feature_set': fs, 'algorithm': name, 'rows_used': len(X), 'features_before_encoding': X.shape[1],
                        'positive_count': int(y.sum()), 'positive_rate': float(y.mean()),
                        'accuracy': accuracy_score(y_test, pred),
                        'precision': precision_score(y_test, pred, zero_division=0),
                        'recall': recall_score(y_test, pred, zero_division=0),
                        'f1': f1_score(y_test, pred, zero_division=0),
                        'roc_auc': roc_auc_score(y_test, probs) if probs is not None and len(np.unique(y_test)) == 2 else np.nan,
                        'smote': args.smote, 'fit_seconds': round(time.time()-start, 2), 'error': ''}
                    results.append(row)
                    print(f"{phase:3s} | {fs:11s} | {name:20s} | acc={row['accuracy']:.3f} f1={row['f1']:.3f} auc={row['roc_auc']:.3f}")
                except Exception as exc:
                    skipped.append({'phase': phase, 'feature_set': fs, 'algorithm': name, 'reason': f'{type(exc).__name__}: {exc}'})
                    print(f'SKIP {phase}/{fs}/{name}: {type(exc).__name__}: {exc}')
    result_path = OUTPUTS / 'task1_benchmark_summary.csv'
    skipped_path = OUTPUTS / 'task1_benchmark_skipped_new.csv'
    pd.DataFrame(results).to_csv(result_path, index=False)
    pd.DataFrame(skipped).to_csv(skipped_path, index=False)
    print(f'\nSaved benchmark results: {result_path}')
    print(f'Saved skipped/errors: {skipped_path}')
    if results:
        summary = pd.DataFrame(results).sort_values(['phase', 'feature_set', 'f1'], ascending=[True, True, False])
        print('\nTop algorithms by F1 for each phase/feature set:')
        print(summary.groupby(['phase', 'feature_set'], as_index=False).head(3)[['phase','feature_set','algorithm','accuracy','precision','recall','f1','roc_auc']].to_string(index=False))

if __name__ == '__main__':
    main()
