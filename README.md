# Traffic Accident Severity Prediction (Applied Machine Learning)

Applied machine learning project to predict **traffic accident severity** using Brazilian Federal Highway Police (PRF) accident records (2014–2024). The work evaluates classical supervised classification models and a **Hard Voting Ensemble**, combining data preprocessing, embedded feature selection, and hyperparameter optimization.

---

## Paper / Project title

**“How can Machine Learning classification techniques help prevent traffic accidents?”**  
Academic project developed at **PUCPR (Pontifícia Universidade Católica do Paraná)**.

---

## Motivation

Road traffic accidents remain a major public health and safety challenge. This project investigates whether **non-visual descriptive variables** (e.g., weather conditions, road type, time, direction) can support accurate severity classification and help identify patterns useful for preventive strategies and resource allocation.

---

## Dataset

- **Source:** *Federal Highway Accidents Dataset* (Kaggle), based on open PRF data (Brazil), covering **2014–2024**.
- **Size:** **947,863 rows** and **30 columns** (original dataset).
- **Target (original):** `classificacao_acidente` with categories:
  - *Sem Vítimas* (No victims)
  - *Com Vítimas Feridas* (Injured victims)
  - *Com Vítimas Fatais* (Fatal victims)
  - *Ignorado* (Unknown)

### Cleaning and preparation (from the paper)
- Removed non-modeling columns such as identifiers and detailed victim counts:
  `id`, `mortos`, `feridos_leves`, `feridos_graves`, `ilesos`, `ignorados`, `feridos`, and `tipo_acidente`.
- Converted textual nulls `"(null)"` to `NaN` and removed records with missing values.
- Mapped the target to ordinal numeric labels and **discarded “Ignorado”**:
  - 1: *Sem Vítimas*
  - 2: *Com Vítimas Feridas*
  - 3: *Com Vítimas Fatais*

### Class distribution (stratified subset)
On the stratified subset used for modeling:
- ~61.6%: *Com Vítimas Feridas* (class 2)
- ~32.5%: *Sem Vítimas* (class 1)
- ~5.9%: *Com Vítimas Fatais* (class 3)

A naive classifier predicting always the majority class would reach approximately **F1-micro ≈ 0.616** (reference baseline).

---

## Experimental setup (paper)

### Sampling and split
To reduce computational cost:
- Stratified sampling of **10%** of the original dataset using `StratifiedShuffleSplit`.
- Split strategy (stratified):
  - 80% train/validation + 20% test  
  - then train/validation split into 75% train + 25% validation  
  - resulting in ~64% train / 16% validation / 20% test

### Environment (paper)
- Intel Core i5-10400 @ 2.90 GHz, 16 GB RAM
- NVIDIA GTX 1650 (4 GB), 1.14 TB storage
- Python 3.11

### Libraries (paper)
- pandas, numpy
- scikit-learn (pipelines, preprocessing, models, GridSearchCV, metrics)
- dython (mixed correlation analysis)
- scipy.sparse (sparse matrices support)

---

## Feature selection (paper)

1. **Correlation-based screening:**  
   Mixed-type correlation matrix using `dython.associations()`.  
   Selected the **top 10 features most correlated** with the target.

2. **Embedded feature selection:**  
   `SelectFromModel` with a `RandomForestClassifier` (`class_weight='balanced'`, `threshold="median"`) after preprocessing, to keep the most informative transformed features.

---

## Preprocessing pipeline (paper)

A `ColumnTransformer` applies transformations by feature type:

- **Numeric features:** `StandardScaler` (most models)
- **Numeric for MultinomialNB:** `MinMaxScaler` (ensures non-negative values)
- **Categorical features:** `OneHotEncoder` with:
  - `handle_unknown='ignore'`
  - `min_frequency=5`
  - `drop='if_binary'`
  - sparse output enabled

A `FunctionTransformer` converts sparse matrices to dense when required for subsequent steps (feature selection and model compatibility).

General pipeline structure:
`(preprocessing) → (dense conversion) → (embedded feature selection) → (classifier)`

---

## Models evaluated (paper)

Six supervised classifiers + an ensemble:
- Decision Tree (DT)
- K-Nearest Neighbors (KNN)
- Multinomial Naive Bayes (NB)
- Random Forest (RF)
- LinearSVC (SVM)
- Logistic Regression (LR)
- **Hard Voting Ensemble (HV)**

### Hyperparameter tuning (paper)
- `GridSearchCV` with **5-fold stratified CV**
- Optimization metric: **F1-micro**

---

## Evaluation metrics (paper)

Computed for both **Validation** and **Test**:
- F1-score (micro, macro)
- Precision (micro, macro)
- Recall (micro, macro)

**F1-micro** was the primary selection metric.  
Macro metrics were used to analyze performance on minority classes.

---

## Results summary (from the paper)

### Baseline (before embedded feature selection + systematic tuning)
- F1-micro around **0.59–0.62**, close to the naive majority baseline (~0.616).

### Final experiment (with feature selection + hyperparameter tuning)
**Best overall:** Hard Voting Ensemble (HV)  
- **Test F1-micro = 0.7030** (best)

Top individual models (Test F1-micro):
- Random Forest: **0.7023**
- Decision Tree: **0.7008**
- Logistic Regression: **0.6970**

Macro performance remained lower (F1-macro around **0.44–0.48**), indicating difficulty maintaining balanced performance across classes, especially for the minority **fatal** class.

### Selected hyperparameters (paper)
- DT: `criterion='entropy'`, `max_depth=10`, `min_samples_split=5`
- KNN: `n_neighbors=7`, `metric='euclidean'`, `weights='distance'`
- NB: `alpha=1.0`
- RF: `n_estimators=200`, `max_depth=None`, `min_samples_leaf=1`
- LinearSVC: `C=0.1`, `tol=0.001`, `max_iter=2000`
- LR: `C=0.1`, `penalty='l1'`, `solver='saga'`, `multi_class='multinomial'`, `max_iter=2000`
- HV: hard voting with **weights (2, 1, 1)** combining DT + LR + RF

---

## Repository structure

This repo separates code from experiment artifacts:

- `src/` — source code (baseline and extended pipelines)
- `reports/` — experiment outputs (CSV results, analysis tables)

> The dataset is not committed to the repository.

---

## Limitations and future work (paper)

- Class imbalance affects minority-class performance (macro metrics).
- Future improvements include:
  - exploring additional feature selection strategies,
  - evaluating preprocessing contributions with ablation studies,
  - applying imbalance handling techniques (re-sampling, cost-sensitive learning, thresholding),
  - exploring alternative ensemble configurations and joint tuning of base models inside the ensemble.

---

## Credits

Authors: Ana Flávia Martins Dos Santos; Fabrício Góes Pinterich; Isabella Vanderlinde Berkembrock; Leonardo Min Woo Chung; Michele Cristina Otta; Phillip Wan Tcha Yan  
Affiliation: PUCPR — Pontifícia Universidade Católica do Paraná (Curitiba, Brazil)
