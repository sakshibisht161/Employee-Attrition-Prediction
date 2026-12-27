from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Employee Attrition Prediction", page_icon="👥")
st.title("👥 Employee Attrition Prediction")
st.write("Enter the employee details to predict whether they are likely to leave.")

# Use the .xlsx file in the same folder (skip Excel's temporary ~$ files)
DATA_FILE = next((f for f in Path(__file__).parent.glob("*.xlsx")
                  if not f.name.startswith("~$")), None)

if DATA_FILE is None:
    st.error("Please put the Excel (.xlsx) file in the same folder as app.py.")
    st.stop()

# Columns not used by the model
DROP = ["Attrition", "EmployeeNumber", "EmployeeCount", "Over18", "StandardHours",
        "AgeGroup", "TenureGroup", "MonthlyIncomeBracket", "OverallSatisfactionIndex"]

# Main fields shown at the top of the form
MAIN = ["Age", "Department", "JobRole", "MonthlyIncome", "OverTime", "BusinessTravel",
        "JobSatisfaction", "WorkLifeBalance", "YearsAtCompany", "TotalWorkingYears"]


@st.cache_resource
def train_model():
    data = pd.read_excel(DATA_FILE)
    X = data.drop(columns=DROP, errors="ignore")
    y = data["Attrition"].map({"Yes": 1, "No": 0})
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    model = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    model.fit(X, y)
    return model, X


def field(X, col, box):
    """Create an input box for one column."""
    s = X[col]
    if pd.api.types.is_numeric_dtype(s):
        return box.number_input(col, int(s.min()), int(s.max()), int(s.median()))
    return box.selectbox(col, sorted(s.unique()))


model, X = train_model()

with st.form("employee"):
    values = {}
    left, right = st.columns(2)
    main = [c for c in MAIN if c in X.columns]
    for i, col in enumerate(main):
        values[col] = field(X, col, left if i % 2 == 0 else right)
    with st.expander("More details (default values are filled in)"):
        for col in X.columns:
            if col not in main:
                values[col] = field(X, col, st)
    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([values])[X.columns]
    score = model.predict_proba(row)[0, 1]
    if score >= 0.5:
        st.error("Prediction: Yes, the employee is likely to leave.")
    else:
        st.success("Prediction: No, the employee is likely to stay.")
    st.metric("Model risk score", f"{score:.0%}")
    st.caption("This is a score from a class-balanced model, not a true probability.")

    # Attrition summary: how many employees stayed and how many left
status = pd.read_excel(DATA_FILE, usecols=["Attrition"])["Attrition"]
total = len(status)
left_count = int((status == "Yes").sum())
stayed_count = total - left_count

st.subheader("Attrition Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Total Employees", total)
c2.metric("Stayed", f"{stayed_count / total:.2%}")
c2.write(f"{stayed_count} employees")
c3.metric("Left", f"{left_count / total:.2%}")
c3.write(f"{left_count} employees")

st.bar_chart(pd.DataFrame({"Employees": [stayed_count, left_count]},
                          index=["Stayed", "Left"]))

st.subheader("Predict for One Employee")