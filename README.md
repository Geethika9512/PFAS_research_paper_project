# PFAS Prediction in Wastewater Treatment Plants Using Machine Learning

## 1. Project Overview

This project develops a machine learning framework to analyze and predict Per- and Polyfluoroalkyl Substances (PFAS) in wastewater treatment plants (WWTPs).

The system performs three major machine learning tasks:

1. Overall PFAS Risk Classification.
2. Individual PFAS Compound Detection.
3. Individual PFAS Concentration Prediction.

The project also includes:
- Machine Learning Model Comparison Dashboard.
- SHAP-based Explainability.
- Interactive Streamlit Application.
- Phase-wise PFAS prediction for INF, EFF, and BIO.

## 2. Research Objectives

- Analyze PFAS contamination in wastewater treatment plants.
- Predict overall PFAS risk.
- Identify the presence or absence of individual PFAS compounds.
- Predict individual PFAS concentrations in ng/L.
- Compare different machine learning algorithms.
- Identify important predictive features using SHAP.
- Develop an interactive prediction application.
- Investigate PFAS concentration changes across treatment phases.

## 3. Dataset Description

Dataset: `WWTP-PFAS-CA.csv`

| Attribute | Description |
|---|---|
| Observations | 930 rows |
| Features/columns | 380 |
| Data type | Wastewater treatment plant and PFAS measurements |
| Prediction | Classification and Regression |

Target variables:

- `PFAS_total_INF`
- `PFAS_total_EFF`
- `PFAS_total_BIO`

### Wastewater Treatment Phases

| Phase | Description |
|---|---|
| INF | Influent wastewater |
| EFF | Effluent wastewater |
| BIO | Biosolids |

### PFAS Compounds

1. PFBA
2. PFPeA
3. PFHxA
4. PFHpA
5. PFOA
6. PFNA
7. PFDA
8. PFBS
9. PFHxS
10. PFOS
11. HFPO_DA

Dataset location:

`data/WWTP-PFAS-CA.csv`

Note: The original dataset is not included in this repository. Obtain the dataset separately and place it inside the `data` directory.

## 4. System Architecture

The proposed system consists of dataset loading, preprocessing, feature selection, model training, evaluation, explainability, and deployment.

### 4.1 Overall System Architecture

```mermaid
flowchart TD
    A["WWTP-PFAS-CA.csv Dataset"] --> B["Data Loading and Validation"]
    B --> C["Data Preprocessing"]
    C --> D["Phase-wise Feature Selection"]

    D --> E["Task 1: Overall PFAS Risk Classification"]
    D --> F["Task 2: Individual PFAS Detection"]
    D --> G["Task 3: PFAS Concentration Prediction"]

    E --> H["Model Training and Evaluation"]
    F --> H
    G --> H

    H --> I["Trained Machine Learning Models"]
    H --> J["Performance Summary CSV Files"]

    I --> K["SHAP Explainability"]
    I --> L["Streamlit Application"]
    J --> L

    L --> M["Prediction Results"]
    L --> N["Model Comparison Dashboard"]
    K --> O["Feature Importance"]
```

### 4.2 Machine Learning Workflow

```mermaid
flowchart TD
    A["Start"] --> B["Load Dataset"]
    B --> C["Data Inspection"]
    C --> D["Missing Value Handling"]
    D --> E["Categorical Encoding"]
    E --> F["Numerical Scaling"]
    F --> G["Feature Selection"]
    G --> H["Train-Test Split"]

    H --> I["Train ML Algorithms"]
    I --> J["Model Evaluation"]

    J --> K["Save Trained Models"]
    J --> L["Generate Evaluation Reports"]

    K --> M["SHAP Analysis"]
    K --> N["Streamlit Deployment"]
    L --> N

    M --> O["Interpret Predictions"]
    N --> P["Display Results"]
```

### 4.3 Architecture Components

1. Data Input: Loads wastewater treatment plant and PFAS measurements.
2. Data Preprocessing: Handles missing values, categorical encoding, and numerical scaling.
3. Feature Selection: Selects relevant phase-specific input features.
4. Task 1: Performs overall PFAS risk classification.
5. Task 2: Predicts individual PFAS compound detection.
6. Task 3: Predicts individual PFAS compound concentrations.
7. Model Evaluation: Calculates classification and regression metrics.
8. Model Storage: Saves trained models using Joblib.
9. SHAP Explainability: Identifies important predictive features.
10. Streamlit Application: Provides interactive predictions and visualizations.

## 5. Task 1 - Overall PFAS Risk Classification

Task 1 is a binary classification problem that predicts whether the overall PFAS concentration exceeds a predefined threshold.

### Classification Thresholds

| Phase | Threshold |
|---|---|
| INF | Greater than 70 ng/L |
| EFF | Greater than 70 ng/L |
| BIO | Greater than 0 ng/L |

### Prediction Output

- 0: At or below the selected threshold.
- 1: Above the selected threshold.

### Algorithms

The benchmark includes 13 algorithms:

1. Gaussian Naive Bayes
2. Logistic Regression
3. Support Vector Classifier (SVC)
4. XGBoost
5. LightGBM
6. CatBoost
7. TabNet
8. Random Forest
9. Linear Discriminant Analysis (LDA)
10. Quadratic Discriminant Analysis (QDA)
11. K-Nearest Neighbors (KNN)
12. Gaussian Process
13. AdaBoost

Some algorithms may be skipped because of optional dependency or dataset limitations.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### Output Files

- `outputs/task1_benchmark_summary.csv`
- `outputs/task1_benchmark_skipped.csv`

## 6. Task 2 - Individual PFAS Compound Detection

Task 2 predicts whether individual PFAS compounds are detected above the selected threshold.

This is a binary classification task.

### Detection Thresholds

| Phase | Threshold |
|---|---|
| INF | Greater than 2 ng/L |
| EFF | Greater than 2 ng/L |
| BIO | Greater than 0 ng/L |

### Output

- 0: Not detected above the selected threshold.
- 1: Detected above the selected threshold.

### Compounds

PFBA, PFPeA, PFHxA, PFHpA, PFOA, PFNA, PFDA, PFBS, PFHxS, PFOS, HFPO_DA.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### Output File

`outputs/task2_summary.csv`

## 7. Task 3 - PFAS Concentration Prediction

Task 3 predicts individual PFAS compound concentrations across INF, EFF, and BIO phases.

This is a regression problem.

### Algorithm

XGBoost Regressor.

### Prediction Unit

ng/L (nanograms per litre).

### Compounds

PFBA, PFPeA, PFHxA, PFHpA, PFOA, PFNA, PFDA, PFBS, PFHxS, PFOS, HFPO_DA.

### Evaluation Metrics

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared (R2)

### Combined PFAS Concentration

The Streamlit application calculates the combined predicted concentration by summing the available individual compound predictions within each phase.

This is the sum of the included compound predictions and may not represent every PFAS compound in the sample.

### Output File

`outputs/task3_summary.csv`

## 8. Model Comparison Dashboard

The Streamlit application includes a Model Comparison Dashboard.

Features:

- Algorithm performance comparison.
- Classification metric comparison.
- Regression metric comparison.
- Phase-wise performance analysis.
- Compound-wise results.
- Identification of better-performing models.

The dashboard reads existing CSV evaluation results and does not retrain models.

## 9. SHAP Explainability

SHAP (SHapley Additive exPlanations) is used to interpret machine learning predictions.

### Features

- Feature importance.
- Mean absolute SHAP values.
- Top predictive features.
- Model-specific explanations.
- Interpretation of prediction contributions.

### SHAP Workflow

```mermaid
flowchart TD
    A["Load Trained Model"] --> B["Load Input Data"]
    B --> C["Apply Fitted Preprocessing"]
    C --> D["Extract Model Estimator"]
    D --> E["Calculate SHAP Values"]
    E --> F["Calculate Mean Absolute SHAP"]
    F --> G["Rank Important Features"]
    G --> H["Display Feature Importance"]
```

Run SHAP:

```powershell
python src/shap_explainer.py
```

Important: SHAP importance describes model contributions. It does not establish causality.

## 10. Streamlit Application

The project includes an interactive application named `app.py`.

### Application Modules

| Module | Function |
|---|---|
| Task 1 | Overall PFAS risk prediction |
| Task 2 | Individual PFAS detection |
| Task 3 | PFAS concentration prediction |
| Model Comparison | Compare algorithm performance |
| SHAP Explainability | Explain model predictions |

### Application Workflow

1. Open the Streamlit application.
2. Select the required task.
3. Select the wastewater treatment phase.
4. Select a compound when required.
5. Enter the required input values.
6. Generate the prediction.
7. View the prediction and explanation.

Run the application:

```powershell
streamlit run app.py
```

## 11. Project Directory Structure

```text
pfas_research_project/
|
|-- app.py
|
|-- data/
|   |-- WWTP-PFAS-CA.csv
|
|-- models/
|   |-- task1_bio_operational.joblib
|   |-- task1_bio_phase_aware.joblib
|   |-- task1_eff_operational.joblib
|   |-- task1_eff_phase_aware.joblib
|   |-- task1_inf_operational.joblib
|   |-- task1_inf_phase_aware.joblib
|   |-- task2_<PHASE>_<COMPOUND>.joblib
|   |-- task3_<PHASE>_<COMPOUND>.joblib
|
|-- outputs/
|   |-- task1_benchmark_summary.csv
|   |-- task1_benchmark_skipped.csv
|   |-- task2_summary.csv
|   |-- task3_summary.csv
|
|-- src/
|   |-- train_task1.py
|   |-- train_task1_benchmark.py
|   |-- train_task2.py
|   |-- train_task3.py
|   |-- shap_explainer.py
|
|-- requirements.txt
|-- .gitignore
|-- README.md
```

Note: The actual directory contents may vary. The listed model files represent the expected naming convention.

## 12. Installation and Setup

### Step 1: Clone Repository

```powershell
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### Step 2: Navigate to Project

```powershell
cd YOUR_REPOSITORY
```

### Step 3: Create Virtual Environment

```powershell
python -m venv .venv
```

### Step 4: Activate Virtual Environment

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 6: Add Dataset

Place the dataset here:

`data/WWTP-PFAS-CA.csv`

## 13. Running the Project

Run all commands from the project root directory.

### Task 1

```powershell
python src/train_task1.py
```

Run the 13-algorithm benchmark:

```powershell
python src/train_task1_benchmark.py --feature-set both
```

### Task 2

```powershell
python src/train_task2.py
```

### Task 3

```powershell
python src/train_task3.py
```

### SHAP Explainability

```powershell
python src/shap_explainer.py
```

### Streamlit Application

```powershell
streamlit run app.py
```

Training scripts generate model files in `models/` and evaluation summaries in `outputs/`.

If model files are not included in the repository, run the relevant training scripts before launching the application.

## 14. Data Preprocessing and Model Validation

The project uses:

- Median imputation for missing numerical values.
- Most-frequent imputation for missing categorical values.
- Numerical feature scaling.
- Categorical feature encoding.
- Phase-aware feature selection.
- SMOTE for handling class imbalance in configured training pipelines.

### Validation Strategy

The training workflows use:

- 80% training data.
- 20% testing data.
- Random seed: 42.
- Stratified splitting for classification where applicable.

Model performance is evaluated on held-out test data.

Plant-wise validation can be considered as a future improvement to evaluate generalization to unseen treatment plants.

## 15. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| XGBoost | Classification and regression |
| LightGBM | Machine learning |
| CatBoost | Machine learning |
| Imbalanced-learn | SMOTE |
| SHAP | Explainability |
| Streamlit | Interactive application |
| Matplotlib | Visualization |
| Seaborn | Statistical visualization |
| Joblib | Model serialization |

## 16. Important Notes and Limitations

- The original dataset is not included in this repository.
- Obtain the dataset separately before running the project.
- Trained model files may be excluded from GitHub because of file size.
- Training scripts can regenerate the model files.
- Some algorithms may be skipped because of optional dependencies or data limitations.
- Model performance depends on data quality, preprocessing, and training configuration.
- Predictions are research outputs and should not be treated as direct regulatory or public-health decisions.
- Reproduction results may differ from the original research paper.
- The combined PFAS prediction represents only the sum of the included compound predictions.

## 17. Future Improvements

- Compare reproduced results with the original research paper.
- Implement plant-wise validation.
- Improve hyperparameter optimization.
- Investigate alternative imbalance-handling techniques.
- Add INF versus EFF PFAS removal-efficiency analysis.
- Extend SHAP model interpretation.
- Improve the Streamlit interface.
- Add further evaluation visualizations.

## 18. Research Significance

This project demonstrates the application of machine learning methods to PFAS analysis in wastewater treatment plants.

By integrating classification, regression, model comparison, and explainability, the system provides a framework for analyzing PFAS contamination patterns across wastewater treatment phases.

The interactive application makes model predictions and interpretations accessible to users.

## 19. Author

PFAS Wastewater Treatment Prediction - Machine Learning Research Project.

## 20. Acknowledgements

Developed for research and educational purposes to investigate machine learning applications in PFAS contamination analysis and wastewater treatment.

## 21. License

No license has currently been specified. An appropriate open-source license should be selected before redistribution or reuse.
