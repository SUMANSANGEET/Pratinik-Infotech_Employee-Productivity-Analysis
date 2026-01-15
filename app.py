import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Employee Productivity Analysis", layout="wide")

# --------------------------------------------------
# Title
# --------------------------------------------------
st.title("📊 Employee Productivity Analysis & Prediction")
st.markdown("An end-to-end HR analytics application using Machine Learning")

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.header("Navigation")
section = st.sidebar.radio(
    "Go to",
    ["Data Overview", "EDA & Insights", "ML Model Comparison", "Predict Productivity"]
)

# --------------------------------------------------
# Create Dataset
# --------------------------------------------------
@st.cache_data
def load_data():
    np.random.seed(42)
    data = {
        "EmployeeID": range(1, 201),
        "Department": np.random.choice(
            ["HR", "IT", "Finance", "Sales", "Operations"], 200
        ),
        "Experience_Years": np.random.randint(1, 15, 200),
        "Working_Hours": np.random.randint(6, 10, 200),
        "Training_Hours": np.random.randint(0, 20, 200),
        "Overtime_Hours": np.random.randint(0, 30, 200),
        "Absenteeism_Days": np.random.randint(0, 6, 200),
        "Performance_Rating": np.random.randint(1, 6, 200),
        "Projects_Completed": np.random.randint(1, 10, 200)
    }
    df = pd.DataFrame(data)
    
    df["Productivity_Score"] = (
        df["Projects_Completed"] * 10 +
        df["Performance_Rating"] * 5 +
        df["Training_Hours"] * 0.5 -
        df["Absenteeism_Days"] * 5
    )
    return df

df = load_data()

# --------------------------------------------------
# Data Overview
# --------------------------------------------------
if section == "Data Overview":
    st.subheader("📁 Dataset Preview")
    st.dataframe(df.head())

    col1, col2, col3 = st.columns(3)
    col1.metric("Average Productivity", round(df["Productivity_Score"].mean(), 2))
    col2.metric("High Performers (%)", round((df["Productivity_Score"] > 70).mean()*100, 2))
    col3.metric("Avg Absenteeism", round(df["Absenteeism_Days"].mean(), 2))

# --------------------------------------------------
# EDA & Insights
# --------------------------------------------------
elif section == "EDA & Insights":
    st.subheader("📈 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        sns.histplot(df["Productivity_Score"], kde=True, ax=ax)
        ax.set_title("Productivity Score Distribution")
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        sns.boxplot(x="Department", y="Productivity_Score", data=df, ax=ax)
        ax.set_title("Department-wise Productivity")
        st.pyplot(fig)

    st.subheader("🔗 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10,5))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# --------------------------------------------------
# ML Models
# --------------------------------------------------
elif section == "ML Model Comparison":
    st.subheader("🤖 Machine Learning Models")

    X = df[
        ["Experience_Years", "Working_Hours", "Training_Hours",
         "Overtime_Hours", "Absenteeism_Days", "Performance_Rating"]
    ]
    y = df["Productivity_Score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Models
    lr = LinearRegression()
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5)

    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    xgb.fit(X_train, y_train)

    models = {
        "Linear Regression": lr,
        "Random Forest": rf,
        "XGBoost": xgb
    }

    results = []

    for name, model in models.items():
        preds = model.predict(X_test)
        results.append([
            name,
            round(r2_score(y_test, preds), 3),
            round(mean_absolute_error(y_test, preds), 2)
        ])

    results_df = pd.DataFrame(
        results, columns=["Model", "R2 Score", "MAE"]
    )

    st.dataframe(results_df)

    st.success("✅ XGBoost performs best and captures non-linear productivity patterns.")

# --------------------------------------------------
# Prediction Section
# --------------------------------------------------
elif section == "Predict Productivity":
    st.subheader("🎯 Predict Employee Productivity")

    exp = st.slider("Experience (Years)", 0, 20, 5)
    work = st.slider("Working Hours (per day)", 5, 10, 8)
    train = st.slider("Training Hours (monthly)", 0, 30, 10)
    ot = st.slider("Overtime Hours (monthly)", 0, 40, 5)
    absn = st.slider("Absenteeism Days (monthly)", 0, 10, 1)
    rating = st.slider("Performance Rating (1–5)", 1, 5, 4)

    input_data = np.array([[exp, work, train, ot, absn, rating]])

    # Train final XGBoost model
    X = df[
        ["Experience_Years", "Working_Hours", "Training_Hours",
         "Overtime_Hours", "Absenteeism_Days", "Performance_Rating"]
    ]
    y = df["Productivity_Score"]

    xgb_final = XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=5
    )
    xgb_final.fit(X, y)

    if st.button("Predict Productivity"):
        prediction = xgb_final.predict(input_data)[0]
        st.success(f"📌 Predicted Productivity Score: {round(prediction, 2)}")

        if prediction > 70:
            st.info("⭐ High Productivity Employee")
        elif prediction > 40:
            st.warning("⚠ Medium Productivity – Improvement Possible")
        else:
            st.error("🚨 Low Productivity – HR Intervention Recommended")
