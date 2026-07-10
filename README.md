# Machine and deep learning models do not distinguish concussion history from clinical and robotic assessments in youth ice hockey players

This repository contains the analysis code accompanying the manuscript:

"Machine learning and deep learning models do not distinguish concussion history in clinically asymptomatic youth ice hockey players using clinical and robotic data."

The code trains and evaluates five machine learning (ML) classifiers and one deep learning (DL) classifier to predict prior concussion history (yes / no) in Under-13 ice hockey players, using parameters derived from five upper-limb Kinarm robotic tasks and clinical assessments (pre-season questionnaire and SCAT3).


## 1. Study summary

Youth ice hockey players in the Under-13 age group were recruited from a longitudinal cohort. All participants were clinically asymptomatic at the time of testing. Each participant completed a set of clinical assessments and a battery of upper-limb robotic tasks, from which a multivariate set of robotic and clinical features was extracted.

The features were used as inputs to several classification models tasked with distinguishing participants with a history of concussion from those without. Model performance was evaluated using stratified cross-validation with hyperparameter tuning, and results were summarized using standard classification metrics together with receiver operating characteristic (ROC) and precision-recall (PR) curve analyses.

This code is published to support transparency and reproducibility of the analysis reported in the manuscript.


## 2. Repository contents

| File | Description |
| --- | --- |
| `Reviewer_Tyler_CombinedData_Models_Stratified-CV01_Metrices_ROC_PR-Curve_AfterImputation_02_Hyperparameter_Optimize_ForPaper_Office_PC_onlyOptimizedCode.ipynb` | Main analysis notebook. Trains and evaluates the six classifiers with stratified 10-fold cross-validation and hyperparameter tuning. Generates ROC and Precision-Recall curves and reports per-model accuracy, precision, recall, and F1. |
| `Reviewer_Tyler_CombinedData_Models_Stratified-CV01_Metrices_ROC_PR-Curve_AfterImputation_02_H.html` | Rendered HTML of the main notebook (read-only view of code, output, and figures; no Python environment required). |
| `FeatureImportance_Startified_K-Fold_All_Combined20052026.ipynb` | Feature-importance notebook. Computes per-feature SHAP-based importances across stratified folds for each classical ML model and exports per-model CSV summaries (mean and standard deviation across folds, plus the total variation explained by the top features). |
| `FeatureImportance_Startified_K-Fold_All_Combined20052026.html` | Rendered HTML of the feature-importance notebook. |
| `cliffs_delta.m` | Function to compute Cliff's delta |
| `Code for descriptives_EffectSizes_ROC_AUC_PR_AUC.m` | Script that calculates the reported descriptives |

Matlab function to calculate Cliff's delta, Cohen's d, and ROC/PR AUC for the individual clinical and robotic parameters

## 3. Models evaluated

The main notebook trains and tunes the following classifiers (one section per model). Each is fit inside a stratified 10-fold cross-validation loop, and hyperparameters are selected with `GridSearchCV`.

| # | Model | Library | Key tuned hyperparameters |
| --- | --- | --- | --- |
| 1 | Logistic Regression | `sklearn.linear_model.LogisticRegression` | `C`, `penalty` (l1/l2), `solver` |
| 2 | Decision Tree | `sklearn.tree.DecisionTreeClassifier` | `max_depth`, `min_samples_split`, `criterion` |
| 3 | Random Forest | `sklearn.ensemble.RandomForestClassifier` | `n_estimators`, `max_depth`, `min_samples_split` |
| 4 | Support Vector Machine | `sklearn.svm.SVC` (with `probability=True`) | `C`, `gamma`, `kernel` |
| 5 | K-Nearest Neighbors | `sklearn.neighbors.KNeighborsClassifier` | `n_neighbors`, `weights`, `metric` |
| 6 | Deep Learning (MLP) | `tensorflow.keras` `Sequential` | hidden units per layer, optimizer (Adam / RMSprop), early stopping |

For each model the notebook produces:

* Mean and standard deviation of accuracy, precision, recall, and F1 across folds.
* Per-fold and mean ROC curves with the area under the curve.
* Per-fold and mean Precision-Recall curves with the area under the curve.

The feature-importance notebook uses SHAP to estimate per-feature contributions across the same stratified folds for the classical ML models and writes the results to `Feature_Importance_CSVs/`.


## 4. Data

The notebooks expect two CSV files in the working directory:

| File | Contents |
| --- | --- |
| `S2P_Combined_WithHistory.csv` | participants with a history of concussion. One row per participant; columns are the robotic and clinical features. |
| `S2P_Combined_NoHistory.csv` | participants without a history of concussion. Same column schema. |

The notebook concatenates the two files, appends a `data_type` label (1 = concussion history, 0 = no concussion history), standardizes all features with `StandardScaler`, and feeds them into the cross-validation loop. Missing values were imputed prior to model fitting (the filename suffix `_AfterImputation_` reflects that the input CSVs already contain the imputed values).

Note on data availability: participant-level data are not included in this repository because of privacy restrictions associated with the pediatric cohort. De-identified data may be made available from the corresponding author upon reasonable request and subject to institutional approval. Anyone wishing to re-run the notebooks should place equivalently structured CSV files (same column names and dtypes) in the repository root.


## 5. Requirements

The code was developed and run in a Jupyter environment with:

* Python 3.9 or later
* `numpy`
* `pandas`
* `scipy`
* `scikit-learn` (1.0 or later)
* `matplotlib`
* `tensorflow` (2.10 or later, which provides `tensorflow.keras`)
* `shap` (feature-importance notebook only)
* `jupyter` / `notebook` or JupyterLab

A minimal install in a fresh environment:

```bash
pip install numpy pandas scipy scikit-learn matplotlib tensorflow shap jupyter
```


## 6. How to run

1. Clone or download this repository.
2. Place the two data files (`S2P_Combined_WithHistory_20260111_TC.csv` and `S2P_Combined_NoHistory_20260111_TC.csv`) in the repository root.
3. Launch Jupyter:

   ```bash
   jupyter notebook
   ```
4. Open and run the notebooks top to bottom:

   * First, `Reviewer_Tyler_CombinedData_Models_Stratified-CV01_Metrices_ROC_PR-Curve_AfterImputation_02_Hyperparameter_Optimize_ForPaper_Office_PC_onlyOptimizedCode.ipynb` to reproduce the classification metrics and ROC / PR curves.
   * Then, `FeatureImportance_Startified_K-Fold_All_Combined20052026.ipynb` to reproduce the per-model SHAP feature-importance rankings. CSV outputs are written to `Feature_Importance_CSVs/`.

If you only want to inspect the analysis without re-running it, open the `.html` files in any browser.

Cross-validation splits are randomized per run, so small fold-to-fold variation in metrics is expected. Set a fixed `random_state` on `StratifiedKFold` and on each estimator to obtain fully reproducible results.


## 7. Citation

If you use this code, please cite the accompanying article (citation to be added upon publication).


## 8. Contact

For questions about the code or requests for access to the underlying de-identified data, please contact the corresponding author of the manuscript.
