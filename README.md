# Diabetes Prediction (Supervised ML)

Healthcare-style binary classification: predict diabetes from clinical measurements using the **Kaggle Pima Indians Diabetes Database** (supervised learning).

**Dataset source:** [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

| Column | Description |
|--------|-------------|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose (mg/dL) |
| BloodPressure | Diastolic BP (mm Hg) |
| SkinThickness | Triceps skinfold (mm) |
| Insulin | 2-h serum insulin |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Genetic risk score |
| Age | Age (years) |
| **Outcome** | **Target: 0 = no diabetes, 1 = diabetes** |

## Project structure

```
diabetes-prediction/
├── data/
│   ├── raw/diabetes.csv          # Kaggle dataset
│   └── processed/
│       ├── train.csv             # 70%
│       ├── val.csv               # 15%
│       └── test.csv              # 15%
├── models/                       # Trained models + tuning JSON
├── outputs/
│   ├── figures/                  # Confusion matrices, ROC curves
│   └── metrics/                  # CSV/NPY matrices, JSON metrics
├── src/                          # Package modules
├── main.py                       # Run full pipeline
└── requirements.txt
```

## Setup & run

```bash
cd ~/diabetes-prediction
pip install -r requirements.txt
python main.py
```

## What the pipeline does

1. **Load** supervised CSV from `data/raw/`
2. **Split** stratified train / validation / test (70 / 15 / 15)
3. **Preprocess** — zeros treated as missing, median imputation, scaling
4. **Train** 3 classifiers with **GridSearchCV** hyperparameter tuning:
   - Logistic Regression
   - Random Forest
   - SVM
5. **Evaluate** on held-out **test** set:
   - Confusion matrices (CSV + `.npy` + PNG)
   - Model comparison matrix (`model_comparison_matrix.csv`)
   - Accuracy, precision, recall, F1, ROC-AUC

## Download dataset from Kaggle (if needed)

1. Create a Kaggle account and API token.
2. Download: `kaggle datasets download -d uciml/pima-indians-diabetes-database`
3. Unzip and place `diabetes.csv` in `data/raw/`

The project already includes a copy of this dataset.
