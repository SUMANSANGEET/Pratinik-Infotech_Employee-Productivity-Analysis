# Pratinik-Infotech_Employee-Productivity-Analysis
End-to-end HR analytics and machine learning project that analyzes employee productivity, identifies key performance drivers, and predicts productivity scores using Random Forest and XGBoost. Includes EDA, explainable AI (SHAP), and an interactive Streamlit web application for data-driven HR decision-making.


📊 Employee Productivity Analysis using Advanced Machine Learning

An end-to-end HR Analytics & Machine Learning project that analyzes employee productivity, identifies key performance drivers, and predicts productivity using Random Forest, XGBoost, and Explainable AI (SHAP).
The project is deployed as an interactive Streamlit web application and follows research-oriented internship standards.

📌 Project Overview

Employee productivity plays a critical role in organizational success. Traditional evaluation methods often lack data-driven insights and predictive capabilities.
This project leverages data analytics and advanced machine learning to:

Measure employee productivity

Identify key factors influencing performance

Predict productivity scores

Provide transparent, explainable insights for HR decision-making

🎯 Objectives

Analyze employee performance data

Define and compute productivity metrics

Identify key productivity drivers

Build and compare ML models

Provide actionable HR recommendations

Deploy an interactive analytics application

🗂 Project Structure
employee-productivity-analysis/
│
├── app.py                          # Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── data/
│   └── employee_data.csv           # Sample / uploaded dataset
│
├── notebooks/
│   └── Employee_Productivity.ipynb # EDA & ML experiments
│
├── reports/
│   ├── Employee_Productivity_Analysis_Report.pdf
│   └── Employee_Productivity_Analysis_Research_Report.docx
│
├── api/
│   └── flask_api.py                # Flask ML API (optional)
│
└── frontend/
    └── react_app/                  # React UI (optional)

📊 Dataset Description

The dataset contains employee-level information such as:

Experience Years

Working Hours

Training Hours

Overtime Hours

Absenteeism Days

Performance Rating

Projects Completed

A composite productivity score is engineered to reflect realistic workplace performance.

🧮 Productivity Metric
Productivity Score =
(Projects Completed × 10)
+ (Performance Rating × 5)
+ (Training Hours × 0.5)
− (Absenteeism Days × 5)


This metric balances output, quality, learning, and discipline.

🤖 Machine Learning Models
Model	Purpose
Linear Regression	Baseline model
Random Forest	Non-linear pattern learning
XGBoost	High-performance gradient boosting

Evaluation Metrics

R² Score

Mean Absolute Error (MAE)

Best Model: ⭐ XGBoost

🔍 Explainable AI (SHAP)

SHAP (SHapley Additive exPlanations) is used to:

Interpret model predictions

Identify feature importance

Ensure transparency for HR decisions

Key Drivers Identified

Performance Rating

Training Hours

Absenteeism (negative impact)

Overtime (diminishing returns)

🖥 Web Application (Streamlit)
Features

Dataset upload (CSV)

Interactive EDA visualizations

ML model comparison

Real-time productivity prediction

Explainability dashboard (SHAP)

Run Locally
pip install -r requirements.txt
streamlit run app.py

☁️ Deployment

The app can be deployed on:

Streamlit Cloud

Docker

AWS / Azure / GCP

🧠 Key Insights

Productivity is skill-driven, not time-driven

Training significantly improves performance

Excess overtime reduces productivity

Absenteeism has a strong negative effect

ML enables proactive HR interventions

📈 Business Recommendations

Invest in continuous training programs

Monitor absenteeism patterns

Promote optimal working hours (7–8/day)

Use predictive analytics for workforce planning

Encourage knowledge sharing from high performers

🔮 Future Scope

Real-time HR data integration

NLP-based employee feedback analysis

Time-series productivity forecasting

Enterprise-scale deployment

Role-based HR dashboards

📚 References

Breiman, L. (2001). Random Forests

Chen, T., & Guestrin, C. (2016). XGBoost

Lundberg, S., & Lee, S. (2017). SHAP

👨‍💻 Author

Suman Sangeet
Data Analytics & Machine Learning Research Project

⭐ Acknowledgments

This project was developed as part of an internship-level research initiative focused on applying machine learning to real-world HR analytics problems.
