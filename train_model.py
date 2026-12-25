from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "loan_applications.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def create_demo_dataset(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 66, n)
    income = np.clip(rng.lognormal(np.log(48000), 0.55, n), 12000, 350000).round(0)
    employment = rng.choice(["Salaried", "Self-employed", "Business", "Other"], n, p=[.52,.22,.18,.08])
    years = np.clip(rng.gamma(2.2, 2.0, n), 0, 35).round(1)
    score = np.clip(rng.normal(690, 75, n), 300, 900).round(0)
    emi = np.clip(income * rng.uniform(0, .35, n), 0, 100000).round(0)
    amount = np.clip(income * rng.uniform(4, 18, n), 50000, 4000000).round(0)
    tenure = rng.choice([12,24,36,48,60,84,120,180,240], n)
    dependents = rng.integers(0, 6, n)
    savings = np.clip(income * rng.lognormal(1.0, 1.0, n), 0, 5000000).round(0)

    dti = (emi + amount / np.maximum(tenure, 1)) / np.maximum(income, 1)
    # Synthetic relationship chosen to create a more useful demonstration
    # classification balance; it is not a real lender's underwriting policy.
    logit = (-1.35 + (score-650)/85 + (income-45000)/90000
             + years/20 + np.log1p(savings)/11
             - dti*2.0 - dependents*.14
             + np.where(employment == "Salaried", .20, 0)
             + np.where(employment == "Other", -.25, 0))
    probability = 1 / (1 + np.exp(-logit))
    approved = (rng.random(n) < probability).astype(int)

    return pd.DataFrame({
        "age": age, "monthly_income": income, "employment_type": employment,
        "employment_years": years, "credit_score": score, "existing_emi": emi,
        "loan_amount": amount, "loan_tenure_months": tenure,
        "dependents": dependents, "savings": savings, "approved": approved
    })

df = create_demo_dataset()
df.to_csv(DATA, index=False)

features = ["age", "monthly_income", "employment_type", "employment_years",
            "credit_score", "existing_emi", "loan_amount", "loan_tenure_months",
            "dependents", "savings"]
numeric = [c for c in features if c != "employment_type"]
categorical = ["employment_type"]

preprocess = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
    ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
])

pipeline = Pipeline([
    ("preprocess", preprocess),
    ("classifier", RandomForestClassifier(n_estimators=250, max_depth=10,
                                          min_samples_leaf=4, class_weight="balanced",
                                          random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["approved"], test_size=0.2, random_state=42, stratify=df["approved"]
)
pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
proba = pipeline.predict_proba(X_test)[:, 1]

joblib.dump(pipeline, ROOT / "models" / "creditwise_model.joblib")
metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "roc_auc": float(roc_auc_score(y_test, proba)),
    "classification_report": classification_report(y_test, pred, output_dict=True),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist()
}
(ROOT / "models" / "metrics.json").write_text(__import__("json").dumps(metrics, indent=2))
print("Dataset saved:", DATA)
print("Model saved:", ROOT / "models" / "creditwise_model.joblib")
print("Accuracy:", round(metrics["accuracy"], 4))
print("ROC-AUC:", round(metrics["roc_auc"], 4))
print(classification_report(y_test, pred))
