
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "Logistic_model.pkl")


model = load_model()

# Same codes LabelEncoder gave during training (alphabetical order)
GENDER = {"Female": 0, "Male": 1}
YES_NO = {"No": 0, "Yes": 1}
DEPENDENTS = {"0": 0, "1": 1, "2": 2, "3+": 3}
EDUCATION = {"Graduate": 0, "Not Graduate": 1}
AREA = {"Rural": 0, "Semiurban": 1, "Urban": 2}

st.title("Loan Approval Predictor")
st.write("Enter the applicant's details to see what the model predicts.")

with st.form("loan_form"):
    left, right = st.columns(2)

    with left:
        st.subheader("Applicant")
        gender = st.selectbox("Gender", list(GENDER), index=1)
        married = st.selectbox("Married", list(YES_NO))
        dependents = st.selectbox("Dependents", list(DEPENDENTS))
        education = st.selectbox("Education", list(EDUCATION))
        self_employed = st.selectbox("Self-employed", list(YES_NO))
        area = st.selectbox("Property area", list(AREA), index=1)

    with right:
        st.subheader("Income and loan")
        income = st.number_input("Applicant income (monthly)", min_value=0, value=3800, step=100)
        co_income = st.number_input("Co-applicant income (monthly)", min_value=0, value=1200, step=100)
        loan_amount = st.number_input("Loan amount (in thousands)", min_value=1, value=128, step=1)
        term = st.selectbox("Loan term (months)", [60, 120, 180, 240, 300, 360, 480], index=5)
        history = st.selectbox("Credit history meets guidelines", list(YES_NO), index=1)

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "Gender": GENDER[gender],
        "Married": YES_NO[married],
        "Dependents": DEPENDENTS[dependents],
        "Education": EDUCATION[education],
        "Self_Employed": YES_NO[self_employed],
        "ApplicantIncome": income,
        "CoapplicantIncome": co_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": term,
        "Credit_History": YES_NO[history],
        "Property_Area": AREA[area],
    }])[list(model.feature_names_in_)]

    approved = model.predict(row)[0] == 1
    probability = model.predict_proba(row)[0][1]

    if approved:
        st.success("Prediction: loan approved")
    else:
        st.error("Prediction: loan not approved")

    st.metric("Estimated approval probability", f"{probability:.1%}")
    st.progress(float(probability))
    st.caption("This is a model estimate, not a lending decision.")