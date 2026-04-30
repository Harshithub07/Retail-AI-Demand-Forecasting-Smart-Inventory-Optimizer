# 🛒 Retail AI: Demand Forecasting & Smart Inventory Optimizer

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Flask](https://img.shields.io/badge/Web-Flask-lightgrey.svg)](https://flask.palletsprojects.com/)

A comprehensive, production-ready Machine Learning system designed to predict retail product demand and optimize inventory levels. This project acts as a **Strategic Decision-Support System**, combining a powerful XGBoost backend with a stunning, interactive Glassmorphism web dashboard.

---

## 📌 Problem Statement

Retail businesses face two critical, expensive challenges:
- **Stockouts**: Running out of products leads to lost revenue, diminished brand loyalty, and unhappy customers.
- **Overstocking**: Excess inventory ties up vital capital and drastically increases waste.

This project solves these issues by providing a web-based AI assistant that predicts exact demand and calculates safe inventory levels while allowing users to simulate different market conditions (Pricing, Discounts, Promotions).

---

## 🗄️ The Data Strategy (Hybrid Approach)

To make this a true business application, the project uses a hybrid data strategy:

1.  **Real Core Data**: The foundational historical sales volume (5 years of daily data across stores and products) is sourced from the famous **Kaggle Store Item Demand Forecasting** dataset.
2.  **Synthetic Business Features**: Public datasets rarely include internal pricing data. To train the AI on business logic, we algorithmically injected realistic **Base Prices, Inflation Trends, Promotional Discounts, and Holidays**.
3.  **Price Elasticity Injection**: We applied mathematical elasticity rules to historical sales (e.g., lower prices = higher sales) so the Machine Learning model could discover and learn these relationships.

This approach creates a robust "Digital Twin" of a retail environment, perfect for rigorous **Backtesting**.

---

## 🤖 The ML Backend (XGBoost & Feature Engineering)

The "brain" of the application is a highly tuned **XGBoost Regressor**, chosen for its ability to handle complex, non-linear relationships in retail data (e.g., a discount might cause a huge spike on a weekend, but not on a Tuesday). A Random Forest model is also trained as a baseline comparison.

### ⚙️ Feature Engineering (30+ Features)
To achieve high accuracy (Low RMSE), raw dates and sales aren't enough. We engineer 37 features:
- **Time/Calendar Data**: Day of week, month, seasonality, holidays.
- **Autoregressive Lags**: Sales from 1, 7, 14, and 30 days ago to capture momentum.
- **Rolling Windows**: 7-day, 14-day, and 30-day moving averages and standard deviations to capture volatility and trend.
- **Business Interactions**: Price Ratios, Effective Prices (Price minus Discount).

### 🛡️ Preventing Data Leakage
The model uses a strict **Time-Based Split** for training and testing. It is trained on older data and validated on the final 90 days to simulate real-world forecasting accurately.

---

## 🖥️ The Web Dashboard (Frontend)

The frontend is a dynamic, premium web application built with HTML, CSS (Glassmorphism), JavaScript, and Chart.js.

### 🎛️ Interactive Market Simulation ("What-If" Analysis)
Users aren't just looking at static data. They can interact with the AI:
- **Store & Product Selectors**: Switch between combinations to see localized forecasts.
- **Price & Discount Sliders**: Change the price or apply a discount and click "Run Forecast". The dashboard sends these inputs to the Flask backend, which runs them through the XGBoost model to instantly return a new prediction.

### 📊 Live KPI Cards & Smart Logic
- **Predicted Demand**: The AI's forecast.
- **Recommended Stock**: Prediction + User-defined Safety Buffer.
- **AI Confidence Score (%)**: A dynamic "trust meter." It drops if a product has **High Historical Volatility** or if the user sets extreme sliders (e.g., a 60% discount) causing **Extrapolation Risk** (asking the model to guess outside its training experience).
- **Stockout Risk**: Dynamically calculates risk based on demand volatility.

### 🧠 Explainable AI (Decision Factors)
To break open the "Black Box," the dashboard uses **Perturbation Analysis**. When you run a forecast, the backend "wiggles" every feature by 10% and measures the impact on the prediction. The features that cause the biggest change are listed as the **Top Decision Factors**, providing localized, context-aware explanations for every single forecast.

---

## 🏗️ System Architecture & Tech Stack

```text
┌─────────────────────────────────────────────────────────────┐
│                    ML LAYER (Google Colab)                  │
│  Data Prep → Feature Eng (Lags/Rolls) → Train XGBoost       │
│  (Pandas/Numpy)                         (Export .joblib)    │
├─────────────────────────────────────────────────────────────┤
│                      BACKEND (Flask)                        │
│  Load .joblib → /api/predict (Inference & Perturbation XAI) │
│  (Python)       /api/what-if (Iterative Elasticity Curves)  │
├─────────────────────────────────────────────────────────────┤
│                    FRONTEND (Web Dashboard)                 │
│  Glassmorphism UI → Live Sliders → Dynamic Chart.js         │
│  (HTML/CSS/Vanilla JS)                                      │
└─────────────────────────────────────────────────────────────┘
```

**Key Technologies:**
*   **Machine Learning**: Python, XGBoost, Scikit-Learn, Pandas, NumPy
*   **Backend API**: Flask
*   **Frontend**: HTML5, CSS3, JavaScript (ES6), Chart.js
*   **Persistence**: Joblib (Model serialization)

---

## 📂 Project Structure

```text
retail-ai-demand-forecasting/
│
├── data/                               # Contains CSV data and metrics
│   ├── dashboard_data.csv
│   └── metrics.json
│
├── models/                             # Serialized ML models
│   ├── best_model.joblib
│   ├── feature_cols.joblib
│   ├── xgboost_model.joblib
│   └── random_forest_model.joblib
│
├── frontend/                           # Web application assets
│   ├── index.html
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
│
├── app.py                              # Flask Web Server & API
├── retail_forecasting_colab.py         # Data Prep & EDA (Colab)
├── retail_forecasting_colab_part2.py   # Model Training (Colab)
├── requirements.txt                    # Python dependencies
└── README.md                           # Documentation
```

---

## 🚀 How to Run Locally

### Step 1: Install Dependencies
Ensure you have Python 3.8+ installed. Open a terminal in the project directory and run:
```bash
pip install -r requirements.txt
```
*(Or install manually: `pip install flask pandas numpy xgboost joblib scikit-learn`)*

### Step 2: Start the Server
Run the Flask application:
```bash
python app.py
```

### Step 3: Access the Dashboard
Open your web browser and navigate to:
`http://localhost:5001`

*(Note: The `models/` and `data/` directories must contain the exported artifacts from the Colab training scripts for the dashboard to function fully.)*

---

## 👨‍💻 Author
**Harshit** 
*Advanced Machine Learning & Full-Stack AI Integration Project*

---
*Built with ❤️ using Python, XGBoost, Flask, and Chart.js*
