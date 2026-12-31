# Updated Streamlit Salary Prediction App (India Ready)
import re
import prediction
from time import sleep
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import streamlit as st
from streamlit_option_menu import option_menu
import warnings

USD_TO_INR = 83


def run():

    st.set_page_config(
        page_title="Salary Prediction",
        page_icon="📊",
        layout="wide"
    )

    warnings.simplefilter(action='ignore', category=FutureWarning)

    @st.cache_data
    def load_data(the_file_path):
        return pd.read_csv(the_file_path)

    @st.cache_resource
    def train_model(dataframe):
        feature_columns = ["Age", "Years of Experience", "Gender", "Education Level", "Job Title"]
        cleaned_df = dataframe.dropna(subset=feature_columns + ["Salary"]).copy()
        x = pd.get_dummies(cleaned_df[feature_columns], columns=["Gender", "Education Level", "Job Title"])
        y = cleaned_df["Salary"]

        trained_model = RandomForestRegressor(n_estimators=200, random_state=42)
        trained_model.fit(x, y)

        return trained_model, x.columns.tolist()

    df = load_data("Salary Data.csv")

    model, model_columns = train_model(df)

    st.title("Employee Salary Prediction (India)")

    with st.sidebar:
        page = option_menu(
            menu_title=None,
            options=['Home', 'Prediction'],
            icons=['house', 'bar-chart', 'graph-up'],
            default_index=0
        )

    if page == "Home":
        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        st.subheader("Dataset Statistics")
        st.write(df.describe())

    if page == "Prediction":

        st.subheader("Predict Salary")

        with st.form("prediction_form"):

            col1, col2 = st.columns(2)

            with col1:
                age = st.number_input("Age", 20, 60, 25)
                experience = st.number_input("Years of Experience", 0, 40, 2)

            with col2:
                gender = st.selectbox("Gender", ["Male", "Female"])
                education = st.selectbox("Education", ["Bachelor's", "Master's", "PhD"])
                job_title = st.selectbox("Job Title", sorted(df["Job Title"].dropna().unique()))

            submit = st.form_submit_button("Predict Salary")

        if submit:

            input_data = pd.DataFrame([{
                "Age": age,
                "Years of Experience": experience,
                "Gender": gender,
                "Education Level": education,
                "Job Title": job_title
            }])
            encoded_input = pd.get_dummies(input_data, columns=["Gender", "Education Level", "Job Title"])
            encoded_input = encoded_input.reindex(columns=model_columns, fill_value=0)

            prediction_value = model.predict(encoded_input)[0]

            # scale US salary to India market
            india_adjustment = 0.25

            salary_usd_adjusted = prediction_value * india_adjustment
            salary_inr_year = salary_usd_adjusted * 83
            salary_inr_month = salary_inr_year / 12
            salary_lpa = salary_inr_year / 100000

            st.success("Prediction Complete")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Yearly Salary (INR)", f"₹{salary_inr_year:,.0f}")

            with col2:
                st.metric("Monthly Salary (INR)", f"₹{salary_inr_month:,.0f}")
                
            with col3:
                st.metric("Salary (LPA)", f"{salary_lpa:,.0f} LPA")


run()
