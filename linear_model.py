
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
df = pd.read_csv('TCS.NS.csv')
df = df.dropna()

# Use 'Date' and 'Close' columns
df['Date'] = pd.to_datetime(df['Date'])
df['Date_ordinal'] = df['Date'].map(pd.Timestamp.toordinal)

X = df[['Date_ordinal']]
y = df['Close']

# Split data
train_size = int(len(df) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Plot
plt.figure(figsize=(10,6))
plt.plot(df['Date'], df['Close'], label='Actual')
plt.plot(df['Date'][train_size:], y_pred, label='Predicted', linestyle='--')
plt.xlabel('Date')
plt.ylabel('Price')
plt.title('TCS Stock Price Prediction (Linear Regression)')
plt.legend()
plt.grid()
plt.show()
