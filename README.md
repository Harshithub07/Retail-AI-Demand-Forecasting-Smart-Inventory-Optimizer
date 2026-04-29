# 🛒 Retail AI: Demand Forecasting & Smart Inventory Optimizer

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Flask](https://img.shields.io/badge/Web-Flask-lightgrey.svg)](https://flask.palletsprojects.com/)

A comprehensive, production-ready Machine Learning system designed to predict retail product demand and optimize inventory levels. This project combines a powerful XGBoost backend with a stunning, interactive Glassmorphism web dashboard.

---

## 📌 Problem Statement

Retail businesses face two critical, expensive challenges:
- **Stockouts**: Running out of products leads to lost revenue, diminished brand loyalty, and unhappy customers.
- **Overstocking**: Excess inventory ties up vital capital and drastically increases waste.

This project solves these issues by providing a web-based AI assistant that predicts exact demand and calculates safe inventory levels while allowing users to simulate different market conditions.

---

## 🖥️ Web Dashboard Features (What You See)

The frontend is a dynamic, premium web application built with HTML, CSS (Glassmorphism), JavaScript, and Chart.js. It features several interactive sections:

### 1. 🎛️ Interactive Market Controls
- **Store & Product Selectors**: Switch between 5 different stores and 10 products to see unique predictions for each.
- **Price Adjustment Slider (-50% to +50%)**: See how raising or lowering the price affects demand.
- **Discount Depth Slider (0% to 50%)**: Simulate promotional discounts.
- **Safety Buffer Slider (0% to 50%)**: Adjust how conservative your inventory ordering should be.
- **Run Forecast Button**: Applies your slider adjustments and forces the XGBoost model to recalculate predictions in real-time.

### 2. 📊 Live KPI Cards
- **Predicted Demand**: The exact number of units the AI expects to sell today.
- **Recommended Stock**: The optimal amount to order (Prediction + Safety Buffer).
- **Safety Stock**: The buffer amount specifically calculated to prevent stockouts.
- **Stockout Risk (LOW/MEDIUM/HIGH)**: Dynamically calculated based on the product's historical volatility vs. your safety buffer.
- **AI Confidence Score**: A percentage showing how confident the model is, based on the statistical stability of the product.

### 3. 📈 Advanced Visualizations
- **30-Day Demand Trend (Line Chart)**: Compares historical actual sales against the model's predictions over the last month.
- **Inventory Health Overview (Doughnut Chart)**: Shows the 30-day risk profile (Probability of Stockouts vs. Optimal vs. Overstock).
- **Model Error Profile (Histogram)**: Visualizes the distribution of the AI's prediction errors (Under-predicted vs. Over-predicted).

### 4. 🧠 AI Decision Factors (Explainability)
A live ranking of the top factors driving the current prediction (e.g., *Sales Momentum*, *Price x Discount*, *Demand Volatility*). This breaks open the "black box" of the AI.

### 5. 🔮 "What-If" Analysis Engine
A dedicated popup screen that runs multiple background predictions through the XGBoost model to plot out entire **Demand Elasticity Curves** for Price and Discount, and calculates specific **Holiday** and **Promotion** percentage effects.

---

## 🤖 The ML Backend (How It Works Under the Hood)

While the web dashboard is what the user interacts with, the "brain" is an **XGBoost Regressor** trained in Google Colab. 

To achieve a **>90% R² Score**, the model was trained on **37 engineered data columns** (which are processed in the background, not shown as UI elements):
- **Time/Calendar Data**: Day of week, month, seasonality, holidays.
- **Autoregressive Lags**: Yesterday's sales, last week's sales.
- **Rolling Windows**: 7-day, 14-day, and 30-day moving averages and standard deviations (used to calculate volatility).
- **Economic Injections**: Custom elasticity logic applied during training so the model naturally understands price elasticity and discount spikes.

---

## 🏗️ System Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                    ML LAYER (Google Colab)                  │
│  Kaggle Dataset → Feature Engineering → Train XGBoost Model │
│  (Real Sales)     (Lags/Averages)       (Export .joblib)    │
├─────────────────────────────────────────────────────────────┤
│                      BACKEND (Flask)                        │
│  Load .joblib → Expose /api/predict → Expose /api/what-if   │
│  (Memory Cache) (Real-time inference) (Iterative simulation)│
├─────────────────────────────────────────────────────────────┤
│                    FRONTEND (Web Dashboard)                 │
│  Glassmorphism UI → Dynamic Chart.js → Live Sliders & KPIs  │
│  (Lucide Icons)     (Trend & Risk)     (Instant updates)    │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 How to Run (Step-by-Step)

### Step 1: Train the Model (Google Colab)
1. Open [Google Colab](https://colab.research.google.com).
2. Copy the code from `retail_forecasting_colab.py` into the first cell (This generates your dataset and features).
3. Copy the code from `retail_forecasting_colab_part2.py` into the next cell (This trains the model).
4. Run all cells sequentially. 
5. Download the exported `retail_forecasting_export.zip` file.

### Step 2: Run the Web Dashboard Locally
1. Extract the downloaded zip into your project folder (overwriting the `models/` and `data/` directories).
2. Install the required Python dependencies:
   ```bash
   pip install flask pandas numpy xgboost joblib scikit-learn
   ```
3. Start the Flask server:
   ```bash
   python app.py
   ```
4. Open your browser and navigate to: `http://localhost:5001`

---

## 👨‍💻 Author
**Harshit** — Advanced Machine Learning & Full-Stack AI Integration Project

---

*Built with ❤️ using Python, XGBoost, Flask, and Plotly/Chart.js*
