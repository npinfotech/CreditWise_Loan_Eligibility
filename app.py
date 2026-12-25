import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sqlite3
from pathlib import Path
from datetime import datetime
import plotly.express as px
from fpdf import FPDF

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "creditwise_model.joblib"
DB_PATH = BASE / "creditwise.db"

st.set_page_config(page_title="CreditWise Loan Prediction System", page_icon="💳", layout="wide")

FEATURES = [
    "age", "monthly_income", "employment_type", "employment_years",
    "credit_score", "existing_emi", "loan_amount", "loan_tenure_months",
    "dependents", "savings"
]

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model not found. Run: python train_model.py")
        st.stop()
    return joblib.load(MODEL_PATH)

def db_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            applicant_name TEXT,
            age INTEGER,
            monthly_income REAL,
            credit_score INTEGER,
            loan_amount REAL,
            tenure_months INTEGER,
            prediction TEXT,
            probability REAL,
            emi REAL
        )
    """)
    conn.commit()
    return conn

def calculate_emi(principal, annual_rate, months):
    if months <= 0:
        return 0.0
    r = annual_rate / 12 / 100
    if r == 0:
        return principal / months
    return principal * r * (1 + r)**months / ((1 + r)**months - 1)

def make_pdf(name, decision, probability, emi, amount, tenure, credit_score):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 18)
    pdf.cell(0, 12, "CreditWise - Eligibility Assessment", ln=True)
    pdf.ln(5)
    pdf.set_font("Arial", size=11)
    rows = [
        ("Applicant", name), ("Assessment date", datetime.now().strftime("%d-%m-%Y %H:%M")),
        ("Indicative result", decision), ("Model score", f"{probability:.1%}"),
        ("Requested loan", f"INR {amount:,.0f}"), ("Tenure", f"{tenure} months"),
        ("Estimated EMI at 12% p.a.", f"INR {emi:,.0f}"), ("Credit score entered", str(credit_score))
    ]
    for label, value in rows:
        pdf.cell(58, 9, label, border=1)
        pdf.cell(0, 9, value, border=1, ln=True)
    pdf.ln(8)
    pdf.multi_cell(0, 8, "Disclaimer: This is an educational machine-learning estimate, not a bank sanction, credit bureau score, or lending offer. A real lender must independently verify information and apply its own policies.")
    return bytes(pdf.output())

model = load_model()
conn = db_conn()

st.sidebar.title("💳 CreditWise")
page = st.sidebar.radio("Navigation", ["Loan Predictor", "EMI Calculator", "Admin Dashboard", "About"])
st.sidebar.caption("Educational ML demonstration")

if page == "Loan Predictor":
    st.title("CreditWise Loan Eligibility")
    st.write("Enter applicant details to receive an indicative machine-learning assessment.")
    with st.form("applicant_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            applicant_name = st.text_input("Applicant name", "Demo Applicant")
            age = st.number_input("Age", 18, 75, 29)
            monthly_income = st.number_input("Monthly income (INR)", 0, 10000000, 50000, step=1000)
            employment_type = st.selectbox("Employment type", ["Salaried", "Self-employed", "Business", "Other"])
        with c2:
            employment_years = st.number_input("Years in current work", 0.0, 50.0, 3.0, step=0.5)
            credit_score = st.number_input("Credit score (300–900)", 300, 900, 720)
            existing_emi = st.number_input("Existing monthly EMI (INR)", 0, 10000000, 5000, step=500)
            dependents = st.number_input("Number of dependents", 0, 15, 1)
        with c3:
            loan_amount = st.number_input("Requested loan amount (INR)", 10000, 100000000, 500000, step=10000)
            tenure = st.selectbox("Loan tenure", [12, 24, 36, 48, 60, 84, 120, 180, 240], index=4)
            savings = st.number_input("Savings / liquid assets (INR)", 0, 100000000, 100000, step=5000)
            st.caption("All figures are illustrative inputs.")
        submitted = st.form_submit_button("Check eligibility", type="primary", use_container_width=True)

    if submitted:
        if not applicant_name.strip():
            st.warning("Please enter an applicant name.")
        else:
            row = pd.DataFrame([{
                "age": age, "monthly_income": monthly_income,
                "employment_type": employment_type, "employment_years": employment_years,
                "credit_score": credit_score, "existing_emi": existing_emi,
                "loan_amount": loan_amount, "loan_tenure_months": tenure,
                "dependents": dependents, "savings": savings
            }], columns=FEATURES)
            pred = int(model.predict(row)[0])
            prob = float(model.predict_proba(row)[0][1])
            decision = "Likely eligible" if pred == 1 else "Needs review / higher risk"
            estimated_emi = calculate_emi(loan_amount, 12.0, tenure)
            st.divider()
            st.subheader("Assessment result")
            a, b, c = st.columns(3)
            a.metric("Indicative outcome", "Likely eligible" if pred == 1 else "Needs review")
            b.metric("Model score", f"{prob:.1%}")
            c.metric("Estimated EMI", f"₹{estimated_emi:,.0f}")
            if pred == 1:
                st.success("The model classifies this application as likely eligible. This is not an approval.")
            else:
                st.warning("The model flags this application for further review. This is not a rejection by a lender.")
            st.progress(max(0.0, min(1.0, prob)))
            conn.execute("""INSERT INTO predictions
                (created_at, applicant_name, age, monthly_income, credit_score, loan_amount, tenure_months, prediction, probability, emi)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (datetime.now().isoformat(timespec="seconds"), applicant_name, age, monthly_income,
                 credit_score, loan_amount, tenure, decision, prob, estimated_emi))
            conn.commit()
            pdf_bytes = make_pdf(applicant_name, decision, prob, estimated_emi, loan_amount, tenure, credit_score)
            st.download_button("Download assessment PDF", data=pdf_bytes,
                file_name="creditwise_assessment.pdf", mime="application/pdf")
            st.caption("Model score is not a calibrated probability of actual bank approval.")

elif page == "EMI Calculator":
    st.title("Loan EMI Calculator")
    x, y, z = st.columns(3)
    principal = x.number_input("Loan amount (₹)", 10000, 100000000, 500000, step=10000)
    rate = y.number_input("Annual interest rate (%)", 0.0, 40.0, 12.0, step=0.25)
    months = z.number_input("Tenure (months)", 1, 360, 60)
    emi = calculate_emi(principal, rate, months)
    total = emi * months
    st.metric("Monthly EMI", f"₹{emi:,.2f}")
    st.metric("Total interest", f"₹{total-principal:,.2f}")
    st.metric("Total repayment", f"₹{total:,.2f}")
    schedule = pd.DataFrame({"Component": ["Principal", "Interest"], "Amount": [principal, max(0, total-principal)]})
    st.plotly_chart(px.pie(schedule, names="Component", values="Amount", title="Repayment composition"), use_container_width=True)

elif page == "Admin Dashboard":
    st.title("Admin Dashboard")
    df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
    if df.empty:
        st.info("No predictions have been recorded yet. Submit an application in Loan Predictor.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total assessments", len(df))
        m2.metric("Likely eligible", int((df["prediction"] == "Likely eligible").sum()))
        m3.metric("Average model score", f"{df['probability'].mean():.1%}")
        st.plotly_chart(px.histogram(df, x="prediction", title="Assessment outcomes"), use_container_width=True)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download history CSV", df.to_csv(index=False).encode("utf-8"),
                           "creditwise_prediction_history.csv", "text/csv")

else:
    st.title("About CreditWise")
    st.markdown("""
    **CreditWise** is an educational loan eligibility prediction prototype.

    - Interface: Streamlit
    - Data processing: Pandas / NumPy
    - Model: Scikit-learn Random Forest classifier
    - Model persistence: Joblib
    - Local history: SQLite
    - Charts: Plotly
    - Assessment export: PDF

    The included dataset is synthetically generated for learning and demonstration.
    Do not use this model for real lending decisions. It is not trained on verified
    lender outcomes, has not been validated for fairness or regulatory compliance,
    and does not connect to a credit bureau or bank.
    """)
    st.info("For production deployment, implement secure authentication, role-based access, encryption, consent, audit logging, model validation and a compliant data-retention policy.")
