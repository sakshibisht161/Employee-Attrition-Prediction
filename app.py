import streamlit as st
import pandas as pd
import joblib

# Load trained model bundle
bundle = joblib.load("model.pkl")

model = bundle["model"]
feature_columns = bundle["feature_columns"]
defaults = bundle["defaults"]
categories = bundle["categories"]

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="📊",
    layout="wide"
)

# Title
st.title("📊 Employee Attrition Prediction")
st.write(
    "Predict whether an employee is likely to leave "
    "or stay in the organization."
)

st.divider()

st.subheader("Enter Employee Details")

input_data = {}

# Dynamic input form
with st.form("employee_form"):

    cols = st.columns(2)

    for i, col_name in enumerate(feature_columns):

        with cols[i % 2]:

            if col_name in categories:

                options = categories[col_name]

                input_data[col_name] = st.selectbox(
                    col_name,
                    options=options,
                    index=0,
                    key=col_name
                )

            else:

                input_data[col_name] = st.number_input(
                    col_name,
                    value=float(defaults[col_name]),
                    key=col_name
                )

    submitted = st.form_submit_button(
        "Predict Attrition",
        use_container_width=True
    )

# Prediction
if submitted:

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    # Find probability for class 1 (Attrition = Yes)
    class_index = list(model.classes_).index(1)

    attrition_probability = probabilities[class_index] * 100

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:

        st.error("⚠️ Employee is likely to LEAVE")

    else:

        st.success("✅ Employee is likely to STAY")

    st.metric(
        "Attrition Probability",
        f"{attrition_probability:.2f}%"
    )

    st.progress(
        int(round(attrition_probability))
    )

    st.caption(
        "Prediction is based on the trained Random Forest model."
    )