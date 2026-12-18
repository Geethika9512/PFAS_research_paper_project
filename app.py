"""Streamlit interface for Task 1 risk classification and Task 2 PFAS detection."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "WWTP-PFAS-CA.csv"
MODELS_DIR = ROOT / "models"
TASK1_FILES = {
    "Influent": MODELS_DIR / "task1_inf_operational.joblib",
    "Effluent": MODELS_DIR / "task1_eff_operational.joblib",
    "Biosolids": MODELS_DIR / "task1_bio_operational.joblib",
}
PHASE_CODE = {"Influent": "INF", "Effluent": "EFF", "Biosolids": "BIO"}
PHASE_DISPLAY = {"INF": "Influent", "EFF": "Effluent", "BIO": "Biosolids"}
COMPOUNDS = [
    "PFBA", "PFPeA", "PFHxA", "PFHpA", "PFOA", "PFNA", "PFDA", "PFUnA",
    "PFDoA", "PFTrDA", "PFTA", "PFHxDA", "PFODA", "FTCA_33", "FTCA_53",
    "FTCA_73", "FTS_42", "FTS_62", "FTS_82", "FTS_102", "PFBS", "PFPeS",
    "PFHxS", "PFHpS", "PFOS", "PFNS", "PFDS", "PFDoS", "FOSA", "MeFOSA",
    "EtFOSA", "MeFOSE", "EtFOSE", "NMeFOSAA", "NEtFOSAA", "ADONA", "HFPO_DA",
    "ClPF3OUDS_11", "ClPF3ONS_9",
]
USER_INPUT_CANDIDATES = [
    "Year", "Month", "TREATMENT LEVEL", "DISCHARGE VOLUME", "INFLUENT VOLUME",
    "FAC PRODUCE REC WATER", "1a_Avg_Annual_Flow", "1b_JuneSep_2019_Avg_Flow",
    "2a_Residential_Commercial_Wastewater_Percentage", "2a_Industrial_WW_Percentage",
    "Industrial_Total", "Treatment Level Simple", "Population BIN group",
    "Service Area Population", "Service Area Median Household Income", "CountyPop",
    "CountyMedianIncome", "All industry total", "Private_total",
]
RISK_LABELS = {
    "Influent": {0: "Low risk (0)", 1: "High risk (1)"},
    "Effluent": {0: "Low risk (0)", 1: "High risk (1)"},
    "Biosolids": {0: "No detectable PFAS / Low risk (0)", 1: "PFAS detected / High risk (1)"},
}

st.set_page_config(page_title="PFAS Wastewater ML", page_icon="🧪", layout="wide")
st.title("PFAS Wastewater Prediction")
st.write("Task 1 predicts overall PFAS risk, Task 2 predicts individual PFAS detection, and Task 3 estimates PFAS concentrations.")
if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}. Keep data/WWTP-PFAS-CA.csv inside the project.")
    st.stop()

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)

@st.cache_data
def defaults_for_data(df: pd.DataFrame) -> dict:
    defaults = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            values = pd.to_numeric(s, errors="coerce").dropna()
            defaults[col] = float(values.median()) if len(values) else 0.0
        else:
            values = s.dropna().astype(str)
            defaults[col] = values.mode().iloc[0] if len(values) else "Unknown"
    return defaults

@st.cache_resource
def load_task1_models():
    loaded, missing = {}, []
    for phase, path in TASK1_FILES.items():
        if path.exists(): loaded[phase] = joblib.load(path)
        else: missing.append(str(path.relative_to(ROOT)))
    return loaded, missing

@st.cache_resource
def load_task2_models():
    loaded = {}
    for phase in ["INF", "EFF", "BIO"]:
        for compound in COMPOUNDS:
            path = MODELS_DIR / f"task2_{phase}_{compound}.joblib"
            if path.exists():
                try: loaded[(phase, compound)] = joblib.load(path)
                except Exception: pass
    return loaded

df = load_data(str(DATA_PATH))
defaults = defaults_for_data(df)
task1_models, missing_task1 = load_task1_models()
if missing_task1:
    st.warning("Some Task 1 models are missing. Train them with: python src/train_task1.py --feature-set operational --quick")
    st.code("\n".join(missing_task1))

# The Task 1 form and Task 2 form use the same operational/context input controls.
visible_inputs = [c for c in USER_INPUT_CANDIDATES if c in df.columns]
tab1, tab2, tab3, tab4 = st.tabs([
    "Task 1 — Overall risk (0/1)",
    "Task 2 — Individual PFAS detection (0/1)",
    "Task 3 — Concentration regression (ng/L)",
    "Model Comparison Dashboard"
])

with tab1:
    st.subheader("Predict influent, effluent and biosolids risk")
    st.caption("Influent/effluent: total PFAS >70 ng/L is class 1. Biosolids: total PFAS >0 is class 1.")
    entered = {}
    with st.form("task1_input_form"):
        cols = st.columns(3)
        for i, col in enumerate(visible_inputs):
            series = df[col]
            default = defaults.get(col, 0)
            with cols[i % 3]:
                if not pd.api.types.is_numeric_dtype(series):
                    choices = series.dropna().astype(str).value_counts().head(30).index.tolist()
                    text_default = str(default)
                    if text_default not in choices: choices = [text_default] + choices
                    if not choices: choices = ["Unknown"]
                    entered[col] = st.selectbox(col, choices, index=choices.index(text_default), key=f"t1_{i}")
                else:
                    vals = set(pd.to_numeric(series, errors="coerce").dropna().unique().tolist())
                    if vals and vals.issubset({0, 1}) and len(vals) <= 2:
                        cur = int(round(float(default))) if pd.notna(default) else 0
                        entered[col] = st.selectbox(col, [0, 1], index=0 if cur == 0 else 1,
                                                    format_func=lambda x: "No / 0" if x == 0 else "Yes / 1", key=f"t1_{i}")
                    else:
                        is_int = pd.api.types.is_integer_dtype(series)
                        val = float(default) if pd.notna(default) else 0.0
                        entered[col] = st.number_input(col, value=int(round(val)) if is_int else val,
                                                       step=1 if is_int else 0.1, key=f"t1_{i}")
        task1_submit = st.form_submit_button("Predict all three risks", type="primary", use_container_width=True)
    if task1_submit:
        if len(task1_models) != 3:
            st.error("Task 1 models are not all available. Train them using src/train_task1.py first.")
        else:
            result_rows = []
            for phase, model_obj in task1_models.items():
                feature_names = model_obj["features"]
                row = {feature: defaults.get(feature, 0) for feature in feature_names}
                row.update({k: v for k, v in entered.items() if k in row})
                frame = pd.DataFrame([row], columns=feature_names)
                pipeline = model_obj["pipeline"]
                prediction = int(np.asarray(pipeline.predict(frame)).reshape(-1)[0])
                try: probability = float(np.asarray(pipeline.predict_proba(frame))[0, 1])
                except Exception: probability = np.nan
                result_rows.append({"phase": phase, "prediction": prediction, "label": RISK_LABELS[phase][prediction],
                                    "probability_high_risk": probability})
            st.subheader("Task 1 risk classification")
            cards = st.columns(3)
            for card, result in zip(cards, result_rows):
                with card:
                    card.metric(result["phase"], f"Class {result['prediction']}")
                    if result["prediction"]: st.error(result["label"])
                    else: st.success(result["label"])
                    if np.isfinite(result["probability_high_risk"]): card.write(f"P(class 1): **{result['probability_high_risk']:.1%}**")
            result_df = pd.DataFrame(result_rows)
            st.dataframe(result_df, use_container_width=True, hide_index=True)
            st.download_button("Download Task 1 results CSV", result_df.to_csv(index=False).encode(),
                               "pfas_task1_risk_predictions.csv", "text/csv")
            st.warning("Prototype limitation: fields not edited are filled with dataset median/mode defaults.")

with tab2:
    st.subheader("Predict detection/non-detection for individual PFAS compounds")
    st.markdown("The model returns **0 = not detected by the implemented threshold** and **1 = detected** for each compound in each phase.")
    st.caption("Task 2 algorithms: XGBoost for influent, LightGBM for effluent, XGBoost for biosolids. Detection threshold: >2 ng/L for influent/effluent; >0 ng/L for biosolids.")
    task2_models = load_task2_models()
    if not task2_models:
        st.info("Task 2 models have not been trained in this project folder yet. First run the quick test below, then train all compounds:")
        st.code("python src/train_task2.py --quick --compounds PFBA PFPeA --phases INF EFF BIO\npython src/train_task2.py")
    task2_inputs = {}
    with st.form("task2_input_form"):
        st.markdown("**Operational and plant context**")
        cols = st.columns(3)
        for i, col in enumerate(visible_inputs):
            series = df[col]
            default = defaults.get(col, 0)
            with cols[i % 3]:
                if not pd.api.types.is_numeric_dtype(series):
                    choices = series.dropna().astype(str).value_counts().head(30).index.tolist()
                    text_default = str(default)
                    if text_default not in choices: choices = [text_default] + choices
                    if not choices: choices = ["Unknown"]
                    task2_inputs[col] = st.selectbox(col, choices, index=choices.index(text_default), key=f"t2_context_{i}")
                else:
                    vals = set(pd.to_numeric(series, errors="coerce").dropna().unique().tolist())
                    if vals and vals.issubset({0, 1}) and len(vals) <= 2:
                        cur = int(round(float(default))) if pd.notna(default) else 0
                        task2_inputs[col] = st.selectbox(col, [0, 1], index=0 if cur == 0 else 1,
                                                         format_func=lambda x: "No / 0" if x == 0 else "Yes / 1", key=f"t2_context_{i}")
                    else:
                        is_int = pd.api.types.is_integer_dtype(series)
                        val = float(default) if pd.notna(default) else 0.0
                        task2_inputs[col] = st.number_input(col, value=int(round(val)) if is_int else val,
                                                            step=1 if is_int else 0.1, key=f"t2_context_{i}")
        with st.expander("Optional upstream PFAS concentration inputs (important for effluent/biosolids)"):
            st.caption("For effluent predictions, enter influent concentrations. For biosolids predictions, enter influent and effluent concentrations. Empty/untouched fields use dataset medians.")
            st.markdown("**Influent concentrations (ng/L)**")
            inf_cols = st.columns(3)
            for i, compound in enumerate(COMPOUNDS):
                colname = f"{compound}_INF"
                if colname not in df.columns: continue
                with inf_cols[i % 3]:
                    task2_inputs[colname] = st.number_input(colname, min_value=0.0, value=float(defaults.get(colname, 0.0)), step=0.1, key=f"t2_pfas_inf_{compound}")
            st.markdown("**Effluent concentrations (ng/L), for biosolids predictions**")
            eff_cols = st.columns(3)
            for i, compound in enumerate(COMPOUNDS):
                colname = f"{compound}_EFF"
                if colname not in df.columns: continue
                with eff_cols[i % 3]:
                    task2_inputs[colname] = st.number_input(colname, min_value=0.0, value=float(defaults.get(colname, 0.0)), step=0.1, key=f"t2_pfas_eff_{compound}")
        task2_submit = st.form_submit_button("Predict individual PFAS detection", type="primary", use_container_width=True)
    if task2_submit:
        if not task2_models:
            st.error("No Task 2 models found. Train them with python src/train_task2.py --quick first.")
        else:
            all_rows = []
            for phase in ["INF", "EFF", "BIO"]:
                phase_rows = []
                for compound in COMPOUNDS:
                    model_obj = task2_models.get((phase, compound))
                    if model_obj is None: continue
                    features = model_obj["features"]
                    row = {feature: defaults.get(feature, 0) for feature in features}
                    row.update({k: v for k, v in task2_inputs.items() if k in row})
                    frame = pd.DataFrame([row], columns=features)
                    pipeline = model_obj["pipeline"]
                    try:
                        prediction = int(np.asarray(pipeline.predict(frame)).reshape(-1)[0])
                        probability = np.nan
                        try:
                            class_list = list(pipeline.classes_) if hasattr(pipeline, "classes_") else list(pipeline.named_steps["model"].classes_)
                            proba = np.asarray(pipeline.predict_proba(frame))[0]
                            if 1 in class_list: probability = float(proba[class_list.index(1)])
                        except Exception: pass
                        result = {"phase": phase, "compound": compound, "prediction": prediction,
                                  "detection_label": "Detected (1)" if prediction else "Not detected (0)",
                                  "probability_detected": probability}
                        phase_rows.append(result); all_rows.append(result)
                    except Exception as exc:
                        st.error(f"Prediction failed for {phase}/{compound}: {exc}")
            if all_rows:
                st.subheader("Task 2 detection results")
                summary_counts = pd.DataFrame(all_rows).groupby(["phase", "prediction"]).size().unstack(fill_value=0)
                st.markdown("**Predicted detections by phase**")
                st.dataframe(summary_counts.rename(columns={0: "Predicted 0 / not detected", 1: "Predicted 1 / detected"}), use_container_width=True)
                for phase in ["INF", "EFF", "BIO"]:
                    phase_df = pd.DataFrame([r for r in all_rows if r["phase"] == phase])
                    if not phase_df.empty:
                        with st.expander(f"{PHASE_DISPLAY[phase]} — {len(phase_df)} compounds", expanded=(phase == "INF")):
                            st.dataframe(phase_df, use_container_width=True, hide_index=True)
                result_df = pd.DataFrame(all_rows)
                st.download_button("Download Task 2 results CSV", result_df.to_csv(index=False).encode(),
                                   "pfas_task2_detection_predictions.csv", "text/csv")
                st.warning("Unedited predictors use dataset median/mode defaults. For valid facility-specific predictions, provide reliable values for all relevant features and validate models on independent data.")


# Task 3 concentration regression: XGBoost models for the 11 paper-selected compounds.
TASK3_COMPOUNDS = ["PFBA", "PFPeA", "PFHxA", "PFHpA", "PFOA", "PFNA", "PFDA", "PFBS", "PFHxS", "PFOS", "HFPO_DA"]

@st.cache_resource
def load_task3_models():
    loaded = {}
    for phase in ["INF", "EFF", "BIO"]:
        for compound in TASK3_COMPOUNDS:
            path = MODELS_DIR / f"task3_{phase}_{compound}.joblib"
            if path.exists():
                try:
                    loaded[(phase, compound)] = joblib.load(path)
                except Exception:
                    pass
    return loaded

with tab3:
    st.subheader("Predict concentrations of 11 selected PFAS compounds")
    st.write("Task 3 estimates concentration in ng/L for influent, effluent and biosolids using trained XGBoost regression models.")
    st.caption("Paper method: XGBoost regression; evaluation with RMSE and R². Random Forest feature importance is exported by the training script.")
    task3_models = load_task3_models()
    if not task3_models:
        st.info("Task 3 models are not trained yet. Run the quick smoke test, then train all 33 phase-compound models:")
        st.code("python src/train_task3.py --quick --compounds PFBA PFPeA --phases INF EFF BIO\npython src/train_task3.py")
    task3_inputs = {}
    with st.form("task3_input_form"):
        st.markdown("**Operational and plant-context inputs**")
        cols = st.columns(3)
        for i, col in enumerate(visible_inputs):
            series = df[col]
            default = defaults.get(col, 0)
            with cols[i % 3]:
                if not pd.api.types.is_numeric_dtype(series):
                    choices = series.dropna().astype(str).value_counts().head(30).index.tolist()
                    text_default = str(default)
                    if text_default not in choices: choices = [text_default] + choices
                    if not choices: choices = ["Unknown"]
                    task3_inputs[col] = st.selectbox(col, choices, index=choices.index(text_default), key=f"t3_context_{i}")
                else:
                    vals = set(pd.to_numeric(series, errors="coerce").dropna().unique().tolist())
                    if vals and vals.issubset({0, 1}) and len(vals) <= 2:
                        cur = int(round(float(default))) if pd.notna(default) else 0
                        task3_inputs[col] = st.selectbox(col, [0, 1], index=0 if cur == 0 else 1,
                            format_func=lambda x: "No / 0" if x == 0 else "Yes / 1", key=f"t3_context_{i}")
                    else:
                        is_int = pd.api.types.is_integer_dtype(series)
                        val = float(default) if pd.notna(default) else 0.0
                        task3_inputs[col] = st.number_input(col, value=int(round(val)) if is_int else val,
                            step=1 if is_int else 0.1, key=f"t3_context_{i}")
        with st.expander("Upstream PFAS concentrations (used for effluent and biosolids estimates)"):
            st.caption("Influent estimates use non-PFAS predictors only. Effluent estimates can use influent PFAS. Biosolids estimates can use influent and effluent PFAS.")
            st.markdown("**Influent PFAS (ng/L)**")
            inf_cols = st.columns(3)
            for i, compound in enumerate(COMPOUNDS):
                colname = f"{compound}_INF"
                if colname not in df.columns: continue
                with inf_cols[i % 3]:
                    task3_inputs[colname] = st.number_input(colname, min_value=0.0,
                        value=float(defaults.get(colname, 0.0)), step=0.1, key=f"t3_pfas_inf_{compound}")
            st.markdown("**Effluent PFAS (ng/L), for biosolids estimates**")
            eff_cols = st.columns(3)
            for i, compound in enumerate(COMPOUNDS):
                colname = f"{compound}_EFF"
                if colname not in df.columns: continue
                with eff_cols[i % 3]:
                    task3_inputs[colname] = st.number_input(colname, min_value=0.0,
                        value=float(defaults.get(colname, 0.0)), step=0.1, key=f"t3_pfas_eff_{compound}")
        task3_submit = st.form_submit_button("Predict all Task 3 concentrations", type="primary", use_container_width=True)
    if task3_submit:
        if not task3_models:
            st.error("No Task 3 models are available. Train them using src/train_task3.py first.")
        else:
            all_rows = []
            for phase in ["INF", "EFF", "BIO"]:
                for compound in TASK3_COMPOUNDS:
                    model_obj = task3_models.get((phase, compound))
                    if model_obj is None: continue
                    features = model_obj["features"]
                    row = {feature: defaults.get(feature, 0) for feature in features}
                    row.update({k: v for k, v in task3_inputs.items() if k in row})
                    frame = pd.DataFrame([row], columns=features)
                    try:
                        estimate = float(np.asarray(model_obj["pipeline"].predict(frame)).reshape(-1)[0])
                        estimate = max(0.0, estimate)
                        all_rows.append({"phase": phase, "compound": compound,
                            "predicted_concentration_ng_l": estimate, "algorithm": "XGBoostRegressor"})
                    except Exception as exc:
                        st.error(f"Prediction failed for {phase}/{compound}: {exc}")
            if all_rows:
                result_df = pd.DataFrame(all_rows)
                st.subheader("Task 3 predicted concentrations")
                st.caption("Each value is a model prediction in ng/L. The sum below is the sum of the available predictions for the 11 selected compounds in that phase; it is not the dataset's PFAS_total measurement.")

                # Sum predictions separately for each phase (INF, EFF, BIO).
                summary_rows = []
                for phase in ["INF", "EFF", "BIO"]:
                    phase_df = result_df[result_df["phase"] == phase].copy()
                    if not phase_df.empty:
                        predicted_sum = float(phase_df["predicted_concentration_ng_l"].sum())
                        summary_rows.append({
                            "phase": phase,
                            "phase_name": PHASE_DISPLAY[phase],
                            "predicted_sum_11_compounds_ng_l": predicted_sum,
                            "number_of_compounds_predicted": int(phase_df["compound"].nunique()),
                        })
                        with st.expander(f"{PHASE_DISPLAY[phase]} — {len(phase_df)} estimates", expanded=(phase == "INF")):
                            st.dataframe(phase_df[["compound", "predicted_concentration_ng_l", "algorithm"]],
                                         use_container_width=True, hide_index=True)
                            st.metric("Sum of predicted selected PFAS", f"{predicted_sum:.3f} ng/L")
                            if phase_df["compound"].nunique() < len(TASK3_COMPOUNDS):
                                st.warning(f"This sum includes only {phase_df['compound'].nunique()} available compound predictions, not all 11.")

                summary_df = pd.DataFrame(summary_rows)
                st.subheader("Summary: sum of 11 selected PFAS predictions")
                if not summary_df.empty:
                    st.dataframe(summary_df, use_container_width=True, hide_index=True)
                    st.download_button("Download Task 3 phase sums CSV",
                        summary_df.to_csv(index=False).encode(), "pfas_task3_phase_sums.csv", "text/csv")
                st.download_button("Download Task 3 concentration predictions CSV",
                    result_df.to_csv(index=False).encode(), "pfas_task3_concentration_predictions.csv", "text/csv")
                st.warning("Prototype limitation: unedited predictors use dataset median/mode defaults. Predictions are research estimates, not laboratory measurements or regulatory determinations.")

# ============================================================
# MODEL COMPARISON DASHBOARD
# Reads existing CSV results only. Does not retrain models.
# ============================================================

OUTPUTS_DIR = ROOT / "outputs"


@st.cache_data
def load_result_csv(filename):
    path = OUTPUTS_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


with tab4:
    st.header("Model Comparison Dashboard")
    st.caption("Compare the saved results from Task 1, Task 2 and Task 3.")

    # ---------------- TASK 1 ----------------
    st.subheader("Task 1 — Overall PFAS risk classification")

    task1_results = load_result_csv("task1_benchmark_summary.csv")

    if task1_results.empty:
        st.warning("Task 1 benchmark results not found. Run the Task 1 benchmark first.")
    else:
        required = {"phase", "algorithm"}
        if required.issubset(task1_results.columns):
            phase = st.selectbox(
                "Select Task 1 phase",
                sorted(task1_results["phase"].dropna().unique()),
                key="dashboard_t1_phase"
            )

            filtered = task1_results[
                task1_results["phase"] == phase
            ].copy()

            if "feature_set" in filtered.columns:
                feature_sets = sorted(
                    filtered["feature_set"].dropna().unique()
                )
                if feature_sets:
                    selected_set = st.selectbox(
                        "Feature set",
                        feature_sets,
                        key="dashboard_t1_features"
                    )
                    filtered = filtered[
                        filtered["feature_set"] == selected_set
                    ]

            metrics = [
                c for c in [
                    "accuracy", "precision", "recall",
                    "f1", "roc_auc"
                ]
                if c in filtered.columns
            ]

            if metrics:
                metric = st.selectbox(
                    "Select comparison metric",
                    metrics,
                    index=metrics.index("f1") if "f1" in metrics else 0,
                    key="dashboard_t1_metric"
                )

                chart_data = filtered[
                    ["algorithm", metric]
                ].dropna().set_index("algorithm")

                st.bar_chart(chart_data)
                st.dataframe(filtered, use_container_width=True, hide_index=True)
            else:
                st.warning("Task 1 metric columns were not recognized.")
        else:
            st.warning("Task 1 CSV is missing phase or algorithm columns.")

    st.divider()

    # ---------------- TASK 2 ----------------
    st.subheader("Task 2 — Individual PFAS detection")

    task2_results = load_result_csv("task2_summary.csv")

    if task2_results.empty:
        st.warning("Task 2 results not found.")
    else:
        task2_phase = st.selectbox(
            "Select Task 2 phase",
            sorted(task2_results["phase"].dropna().unique()),
            key="dashboard_t2_phase"
        )

        t2_filtered = task2_results[
            task2_results["phase"] == task2_phase
        ].copy()

        t2_metrics = [
            "holdout_accuracy",
            "holdout_precision",
            "holdout_recall",
            "holdout_f1",
            "holdout_roc_auc"
        ]

        t2_metrics = [
            m for m in t2_metrics if m in t2_filtered.columns
        ]

        if t2_metrics:
            t2_metric = st.selectbox(
                "Select Task 2 metric",
                t2_metrics,
                index=t2_metrics.index("holdout_f1")
                if "holdout_f1" in t2_metrics else 0,
                key="dashboard_t2_metric"
            )

            t2_chart = t2_filtered[
                ["compound", t2_metric]
            ].dropna().set_index("compound")

            st.bar_chart(t2_chart)
            st.dataframe(
                t2_filtered,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("Task 2 metric columns were not recognized.")

    st.divider()

    # ---------------- TASK 3 ----------------
    st.subheader("Task 3 — PFAS concentration regression")

    task3_results = load_result_csv("task3_summary.csv")

    if task3_results.empty:
        st.warning("Task 3 results not found.")
    else:
        task3_phase = st.selectbox(
            "Select Task 3 phase",
            sorted(task3_results["phase"].dropna().unique()),
            key="dashboard_t3_phase"
        )

        t3_filtered = task3_results[
            task3_results["phase"] == task3_phase
        ].copy()

        t3_metrics = [
            "holdout_rmse_ng_l",
            "holdout_mae_ng_l",
            "holdout_r2"
        ]

        t3_metrics = [
            m for m in t3_metrics if m in t3_filtered.columns
        ]

        if t3_metrics:
            t3_metric = st.selectbox(
                "Select Task 3 metric",
                t3_metrics,
                index=t3_metrics.index("holdout_rmse_ng_l")
                if "holdout_rmse_ng_l" in t3_metrics else 0,
                key="dashboard_t3_metric"
            )

            t3_chart = t3_filtered[
                ["compound", t3_metric]
            ].dropna().set_index("compound")

            st.bar_chart(t3_chart)
            st.dataframe(
                t3_filtered,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("Task 3 metric columns were not recognized.")
