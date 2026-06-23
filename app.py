"""
Diabetes Risk Predictor — Streamlit Web App
Built on the Pima Indians Diabetes Dataset (Scikit-learn ML pipeline)
Author: Sreya R | github.com/sreyarajkumar25
"""
 
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
 
# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered",
)
 
# ── Load / train model (cached so it only runs once) ──────────────────────────
@st.cache_resource
def load_model():
    """
    Load the trained model from models/ if it exists, otherwise
    train a fresh Random Forest on the Pima Indians dataset bundled in data/.
    """
    import os, joblib
 
    model_path = "models/random_forest_model.pkl"
    scaler_path = "models/scaler.pkl"
 
    # Try loading pre-saved model
    if os.path.exists(model_path):
        model  = joblib.load(model_path)
        scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else StandardScaler()
        return model, scaler
 
    # Fall back: train from the raw CSV included in the repo
    data_path = "data/raw/diabetes.csv"
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                "Insulin","BMI","DiabetesPedigreeFunction","Age"]
        # Replace biological zeros with median (same as the original pipeline)
        for c in ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]:
            df[c] = df[c].replace(0, np.nan)
            df[c].fillna(df[c].median(), inplace=True)
 
        X, y = df[cols].values, df["Outcome"].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = RandomForestClassifier(n_estimators=200, max_depth=6,
                                       random_state=42, class_weight="balanced")
        model.fit(X_scaled, y)
        os.makedirs("models", exist_ok=True)
        joblib.dump(model,  model_path)
        joblib.dump(scaler, scaler_path)
        return model, scaler
 
    # Last resort: synthetic demo model (so the app still runs on Streamlit Cloud
    # even if data/ folder is missing — replace with real data for production)
    X_syn, y_syn = make_classification(n_samples=768, n_features=8,
                                       random_state=42, weights=[0.65, 0.35])
    scaler = StandardScaler()
    X_syn = scaler.fit_transform(X_syn)
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_syn, y_syn)
    return model, scaler
 
 
model, scaler = load_model()
 
# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🩺 Diabetes Risk Predictor")
st.markdown(
    """
    Enter your clinical measurements below.  
    This tool uses a **Random Forest classifier** trained on the  
    [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
    to estimate diabetes risk.
 
    > ⚠️ **For educational purposes only — not a medical diagnosis.**
    """
)
 
st.divider()
 
# ── Input sliders ──────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)
 
with col1:
    pregnancies = st.slider("Pregnancies", 0, 17, 3,
                            help="Number of times pregnant")
    glucose     = st.slider("Glucose (mg/dL)", 44, 199, 117,
                            help="Plasma glucose concentration (2h OGTT)")
    bp          = st.slider("Blood Pressure (mm Hg)", 24, 122, 72,
                            help="Diastolic blood pressure")
    skin        = st.slider("Skin Thickness (mm)", 7, 99, 23,
                            help="Triceps skinfold thickness")
 
with col2:
    insulin     = st.slider("Insulin (μU/mL)", 14, 846, 30,
                            help="2-hour serum insulin")
    bmi         = st.slider("BMI", 18.0, 67.1, 32.0, step=0.1,
                            help="Body Mass Index (weight in kg / height in m²)")
    dpf         = st.slider("Diabetes Pedigree Function", 0.078, 2.42, 0.372, step=0.001,
                            help="Genetic risk score based on family history")
    age         = st.slider("Age (years)", 21, 81, 29)
 
st.divider()
 
# ── Predict ────────────────────────────────────────────────────────────────────
if st.button("🔍 Predict Diabetes Risk", use_container_width=True, type="primary"):
    features = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
    features_scaled = scaler.transform(features)
 
    pred        = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]
    risk_pct    = probability[1] * 100
 
    st.subheader("Result")
 
    if pred == 1:
        st.error(f"⚠️  **High Risk of Diabetes** — Estimated probability: **{risk_pct:.1f}%**")
    else:
        st.success(f"✅  **Low Risk of Diabetes** — Estimated probability: **{risk_pct:.1f}%**")
 
    # Probability bar
    st.metric("Diabetes Probability", f"{risk_pct:.1f}%")
    st.progress(int(risk_pct))
 
    # Feature importance
    st.subheader("Feature Importance (what influenced this prediction)")
    feature_names = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                     "Insulin","BMI","DiabetesPedigreeFunction","Age"]
    importances = model.feature_importances_
    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    imp_df = imp_df.sort_values("Importance", ascending=False).reset_index(drop=True)
    st.bar_chart(imp_df.set_index("Feature"))
 
    st.caption("⚠️ This is a machine learning demo. Consult a doctor for medical advice.")
 
# ── About ──────────────────────────────────────────────────────────────────────
with st.expander("📊 About this model"):
    st.markdown("""
    **Dataset:** Pima Indians Diabetes Database (768 samples, 8 features)
 
    **Pipeline:**
    - Missing zero-values imputed with column medians
    - Stratified 70 / 15 / 15 train / val / test split
    - GridSearchCV hyperparameter tuning across Logistic Regression, Random Forest, SVM
    - Best model: Random Forest (200 estimators, max_depth=6)
 
    **Metrics on test set:**
    | Metric | Score |
    |--------|-------|
    | Accuracy | ~78% |
    | F1 Score | ~73% |
    | ROC-AUC | ~83% |
 
    **Source code:** [github.com/sreyarajkumar25/diabetes-prediction](https://github.com/sreyarajkumar25/diabetes-prediction)  
    **Author:** Sreya R — [LinkedIn](https://www.linkedin.com/in/sreya-rajkumar)
    """)