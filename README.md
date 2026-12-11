# RetailPulse (etailpulse-ml)

End-to-end supervised and unsupervised machine learning system for online retail customer intelligence using the **UCI Online Retail II** dataset.

## Core ML Tasks
1. **Repeat Purchase Classification (will_purchase_next_month):** GradientBoostingClassifier, XGBClassifier, SVC
2. **Next-Month Revenue Forecasting (
ext_month_revenue):** GradientBoostingRegressor, XGBRegressor, SVR, and Two-Stage Hurdle Model
3. **Customer Segmentation:** KMeans & MiniBatchKMeans on log-transformed RFM and cadence features
4. **Interactive BI Application:** Multi-page Streamlit dashboard (pp/streamlit_app.py)