# Sales & Demand Forecasting using Machine Learning

## Project Overview

This project builds a **machine learning model to forecast retail sales demand** using historical transaction data.
The goal is to help businesses **predict future revenue, optimize staffing, and improve inventory planning**.

The system analyzes historical sales patterns and produces a **7-day future sales forecast** using a Random Forest regression model.

---

# Business Problem

Retail businesses often struggle with:

* Unpredictable customer demand
* Overstocking or understocking inventory
* Inefficient staffing schedules
* Revenue uncertainty

This project solves this problem by **predicting daily sales trends based on historical transaction patterns**.

---

# Dataset

Dataset used: **Online Retail Dataset**

Key attributes include:

| Feature     | Description           |
| ----------- | --------------------- |
| InvoiceNo   | Unique transaction ID |
| InvoiceDate | Date of purchase      |
| Quantity    | Number of items sold  |
| UnitPrice   | Price per item        |

A new feature **TotalSales** is created:

TotalSales = Quantity × UnitPrice

Sales are then **aggregated by day** to produce a daily revenue time series.

---

# Feature Engineering

To improve forecasting accuracy, several **time-aware features** were created:

### Calendar Features

* Month
* Day
* Day of Week

### Lag Features

These help the model learn temporal patterns:

* Sales_Yesterday
* Sales_Last_Week

### Rolling Statistics

* Rolling_7_Day_Avg

These features allow the model to **capture weekly retail patterns and trends**.

---

# Machine Learning Model

Model Used:

Random Forest Regressor

Reasons for choosing Random Forest:

* Handles non-linear relationships
* Robust to noise
* Performs well on tabular business data
* Requires minimal preprocessing

### Train-Test Split

The dataset is split chronologically:

* **80% Training Data** (past)
* **20% Testing Data** (future)

---

# Model Evaluation

The model performance is evaluated using:

Mean Absolute Error (MAE)

This measures the **average difference between predicted sales and actual sales**.

---

# Future Sales Forecast

The model produces a **7-day recursive forecast**.

Each predicted day becomes input for the next day's prediction.

This allows the model to simulate **future business conditions even without real data**.

Output example:

| Date  | Predicted Sales |
| ----- | --------------- |
| Day 1 | Forecast value  |
| Day 2 | Forecast value  |
| ...   | ...             |

---

# Business Insights Generated

The project goes beyond prediction and produces **actionable business insights**.

Example insights include:

### Weekly Revenue Forecast

Total predicted revenue for the upcoming week.

### Weekly Sales Cycle

Detection of patterns such as:

* Sunday demand dip
* Monday sales surge

### Operational Recommendations

Staffing:
Increase staff capacity on high-demand days.

Inventory:
Ensure sufficient stock to match predicted demand.

Marketing:
Introduce promotions during stable mid-week periods.

---

# Visualization

The project produces a final chart showing:

* Recent historical sales
* Future 7-day forecast

This provides a **clear decision-making view for business stakeholders**.

---

# Technologies Used

Python
Pandas
NumPy
Scikit-Learn
Matplotlib
Joblib

---

# Project Structure

```
FUTURE_ML_01
│
├── Forecast ML.py
├── online_retail.csv
├── retail_sales_forecast_model.pkl
└── README.md
```

---

# Model Output

The trained model is saved as:

```
retail_sales_forecast_model.pkl
```

This allows the model to be **reused later for predictions without retraining**.

---

# Key Skills Demonstrated

Data Cleaning
Feature Engineering
Time-Series Forecasting
Machine Learning Regression
Business Analytics
Data Visualization
Model Deployment Preparation

---

# Future Improvements

Possible enhancements for this project:

* Use advanced time-series models (Prophet / LSTM)
* Build a dashboard for forecasts
* Automate daily forecasting pipelines
* Deploy as an API for real-time predictions

---

# Author

Engineer Anthony Kangogo

Machine Learning • Data Engineering • AI Systems
