import numpy as np
import streamlit as st
import joblib 
model=joblib.load("Logistic_model.pkl")
# config
st.set_page_config(page_title="Loan Prediction",layout="centered")
st.title("Loan Prediction")
st.write("Predict loan status based on the applicant's information.")
st.sidebar.header("Applicant Information")
exp=st.sidebar.number_input("Years of Experience",min_value=1,max_value=20,step=1)
income=st.sidebar.number_input("Applicant Income")

# prediction button
if st.sidebar.button("Predict"):
    input=np.array([[exp,income]])
    pred=model.predict(input)
    # display the result
    st.success(f"The predicted loan status is: {pred}")