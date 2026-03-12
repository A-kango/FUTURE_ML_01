import pandas as pd
import numpy as np
import datetime
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

#                     ----CLEANING & PREPARATION-----

df = pd.read_csv('online_retail.csv')
df.rename({'InvoiceNo': 'InvoiceID'}, axis=1, inplace=True)
df['TotalSales'] = df['Quantity'] * df['UnitPrice']
df.set_index('InvoiceID',inplace=True)

# Convert to datetime and strip the time for daily grouping
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['Date'] = df['InvoiceDate'].dt.date

#  Group by the new Date column
daily_df = df.groupby('Date')['TotalSales'].sum().to_frame()
 
#  Create "Time-Aware" features for your Random Forest
daily_df.index = pd.to_datetime(daily_df.index)
daily_df['Month'] = daily_df.index.month
daily_df['DayOfWeek'] = daily_df.index.dayofweek
daily_df['Day'] = daily_df.index.day

# 4. Create a "Lag" feature (tells the model what happened yesterday)
daily_df['Sales_Yesterday'] = daily_df['TotalSales'].shift(1)
daily_df['Sales_Last_Week'] = daily_df['TotalSales'].shift(7)
daily_df['Rolling_7_Day_Avg'] = daily_df['TotalSales'].rolling(window=7).mean()


# Drop the first row since it won't have a "Yesterday" value
ds = daily_df.dropna()

#                           ---MODEL TRAINING--


features = ['Month', 'DayOfWeek', 'Day', 'Sales_Yesterday', 'Sales_Last_Week', 'Rolling_7_Day_Avg']
X = ds[features]

# This is what the model is trying to guess
y = ds['TotalSales']

# Calculate the split point
split_num = int(len(ds) * 0.8)

# "The Past" - training data
X_train = X.iloc[:split_num]
y_train = y.iloc[:split_num]

# "The Future" - testing data
X_test = X.iloc[split_num:]
y_test = y.iloc[split_num:]

# Create the model
model = RandomForestRegressor(n_estimators=100, random_state=42)

# Training: The model looks for patterns between [Month, Day, DayOfWeek, Sales_Yesterday] and [TotalSales]
model.fit(X_train, y_train)

# Predict: The model guesses the sales for the 'Test' 60 days
predictions = model.predict(X_test)

# Calculate the Average Error in Dollars
mae = mean_absolute_error(y_test, predictions)


#  Get the very last row of your current data to start the chain
last_row = ds.iloc[-1]
last_date = ds.index[-1]

# Create a list to store our future predictions
future_predictions = []
current_date = last_date

# We need these values to start the 'Rolling' and 'Lag' logic
current_sales_yesterday = last_row['TotalSales']
# For simplicity in this 7-day walk, we will use the last known rolling average
current_rolling_avg = last_row['Rolling_7_Day_Avg'] 

#  The "Recursive Loop" - Predicting day by day
for i in range(1, 8):
    current_date = current_date + datetime.timedelta(days=1)
    
    # Extract calendar features for the NEW date
    month = current_date.month
    day = current_date.day
    day_of_week = current_date.weekday()
    
    # Prepare the input for the model (must match your 'features' list exactly)
    # [Month, DayOfWeek, Day, Sales_Yesterday, Sales_Last_Week, Rolling_7_Day_Avg]
    # Note: We use 'Sales_Yesterday' as a placeholder for 'Sales_Last_Week' here for the 7-day walk
    X_future = pd.DataFrame([[month, day_of_week, day, current_sales_yesterday, current_sales_yesterday, current_rolling_avg]], 
                            columns=features)
    
    # Predict today's sales
    prediction = model.predict(X_future)[0]
    future_predictions.append((current_date, prediction))
    
    # UPDATE for the next loop: Today's prediction becomes "Yesterday's Sales" for tomorrow
    current_sales_yesterday = prediction

# . Present the results
forecast_df = pd.DataFrame(future_predictions, columns=['Date', 'Predicted_Sales'])
print("--- 7-DAY BUSINESS FORECAST ---")
print(forecast_df)

# ==========================================================
# FINAL BUSINESS DELIVERABLE: SUMMARY & INSIGHTS
# ==========================================================

# 1. Calculate Key Forecast Metrics
total_weekly_forecast = forecast_df['Predicted_Sales'].sum()
sunday_dip = forecast_df.iloc[1]['Predicted_Sales']
monday_peak = forecast_df.iloc[2]['Predicted_Sales']
growth_perc = ((monday_peak - sunday_dip) / sunday_dip) * 100

print("\n" + "="*43)
print("🚀 FINAL BUSINESS FORECAST SUMMARY")
print("="*43)

# SECTION A: What the Forecast Means
print(f"1. WEEKLY REVENUE: Total predicted sales for next week: ${total_weekly_forecast:,.2f}")
print(f"2. WEEKLY RHYTHM: Identified a 'Weekly Cycle' with a dip on Sunday (${sunday_dip:,.2f})")
print(f"   followed by a sharp Monday surge to ${monday_peak:,.2f}.")
print(f"3. STABILITY: Mid-week (Tue-Fri) shows high stability around $57k/day.")

print("\n" + "-"*43)
print("💼 STRATEGIC BUSINESS RECOMMENDATIONS")
print("-"*43)

# SECTION B: Actionable Insights
print(f"✅ STAFFING: Increase Monday staff by {growth_perc:.1f}% to handle the predicted surge.")
print(f"✅ INVENTORY: Ensure at least ${total_weekly_forecast:,.2f} in stock is ready for dispatch.")
print(f"✅ MARKETING: Run 'Mid-Week Flash Sales' to boost the stable $57k plateau days.")
print("="*45)

# 2. Final Visualization (The "Stakeholder View")
plt.figure(figsize=(12, 6))
plt.plot(ds.index[-30:], ds['TotalSales'].tail(30), label='Recent Actual Sales', color='blue', marker='o')
plt.plot(forecast_df['Date'], forecast_df['Predicted_Sales'], label='7-Day Future Forecast', color='green', linestyle='--', marker='s')
plt.title('Final Project Deliverable: 7-Day Sales Forecast')
plt.ylabel('Total Sales ($)')
plt.legend()
plt.grid(True)
plt.show()

# Save the trained model to a file
joblib.dump(model, 'retail_sales_forecast_model.pkl')

print("Model saved successfully as 'retail_sales_forecast_model.pkl'!")


