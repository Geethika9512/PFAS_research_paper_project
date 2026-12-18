# PFAS wastewater prediction project

This is a clean-room starter project based on the methods described in:
Dong et al. (2025), “Machine learning for monitoring per- and polyfluoroalkyl substance (PFAS) in California’s wastewater treatment plants: An assessment of occurrence and fate”, Journal of Hazardous Materials 492, 138090.

## 1. Dataset
Download the paper's supplementary CSV dataset (WWTP-PFAS-CA) from:
https://www.sciencedirect.com/science/article/pii/S0304389425010052
Save it as `data/WWTP-PFAS-CA.csv`.

## 2. Setup (Windows PowerShell in VS Code terminal)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal and activate again.

## 3. Inspect dataset before modeling
```powershell
python src/inspect_dataset.py
```
This reports shape, missingness, column names and likely PFAS columns. Do not guess column names: inspect this output and configure the exact target/input columns from the supplementary data dictionary before training.

## 4. Research tasks
- Task 1: total PFAS risk classification in influent, effluent and biosolids. Influent/effluent threshold: total PFAS > 70 ng/L is class 1, otherwise class 0. Biosolids: detectable PFAS is class 1; non-detect is class 0.
- Task 2: multi-label detection of 39 individual PFAS. Paper threshold: 2 ng/L for influent/effluent and 0 ng/L for biosolids. Use a classifier-chain approach.
- Task 3: concentration regression for PFBA, PFPeA, PFHxA, PFHpA, PFOA, PFNA, PFDA, PFBS, PFHxS, PFOS and HFPO-DA (GenX), separately by wastewater phase.

Preprocessing described by the paper: remove water-quality features with less than 10% observations; mean-impute remaining missing water-quality values; replace other missing values with zero; label-encode categorical variables. Apply learned preprocessing only after splitting the data to avoid validation leakage where possible. The paper describes an 80/20 train/validation split, grid search and five-fold stratified CV for classification, and SMOTE to address class imbalance.

Important: exact column names and some implementation details must be mapped using the official data dictionary. This starter intentionally does not fabricate column names or claim exact paper metrics before the dataset is inspected.

## 5. Task 1: train total-PFAS risk models
After saving the **original CSV** at `data/WWTP-PFAS-CA.csv` and installing requirements:

```powershell
# First run: faster smoke test
python src/train_task1.py --quick

# Paper-style grid search and 5-fold CV, operational/non-PFAS predictors only
python src/train_task1.py

# Compare operational-only with phase-aware upstream PFAS predictors
python src/train_task1.py --feature-set both
```

The script trains a separate CatBoost model for influent, effluent and biosolids. It applies the paper's stated risk labels, an 80/20 stratified holdout, SMOTE on the training portion, and grid search with stratified cross-validation. It saves metrics JSON, holdout predictions CSV, a summary CSV and model/preprocessor files under `outputs/` and `models/`.

**Interpretation notes:**
- For influent/effluent, high risk is total PFAS **greater than 70 ng/L**; otherwise low risk. For biosolids, any value above zero is high risk.
- `operational` excludes PFAS concentration inputs and location identifiers/coordinates. `phase_aware` permits only upstream PFAS concentration columns for effluent and biosolids.
- The script uses the provided `PFAS_total_*` column if present; otherwise it sums the phase's individual PFAS columns. Confirm units and total-column construction against the supplementary data dictionary before reporting results.
- Do not expect exact published scores from a different split, random seed, software version, feature mapping or preprocessing implementation. Report the metrics actually produced by your run.
- If the installed scikit-learn version reports a compatibility error, share the full terminal traceback before changing package versions.

## 6. Next tasks
After Task 1 runs successfully, Task 2 will build the 39-compound detection targets and Task 3 will train concentration regressors for the 11 compounds described above.
