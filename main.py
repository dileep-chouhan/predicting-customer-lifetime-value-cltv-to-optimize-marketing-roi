import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
num_customers = 500
data = {
    'Age': np.random.randint(18, 65, num_customers),
    'Income': np.random.randint(20000, 150000, num_customers),
    'Campaign_Response': np.random.choice([0, 1], size=num_customers, p=[0.7, 0.3]), # 30% response rate
    'Spending': np.random.randint(100, 5000, num_customers),
    'CLTV': np.random.randint(1000, 100000, num_customers) # Placeholder CLTV, to be predicted
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Feature Engineering ---
# No significant cleaning needed for synthetic data.  
# Feature Engineering:  Let's create a simple interaction term.
df['Income_Response'] = df['Income'] * df['Campaign_Response']
# --- 3.  Model Training ---
# Separate features (X) and target (y)
X = df[['Age', 'Income', 'Campaign_Response', 'Income_Response']]
y = df['CLTV']
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Train a linear regression model (simple model for demonstration)
model = LinearRegression()
model.fit(X_train, y_train)
# --- 4. Model Evaluation ---
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")
# --- 5. Visualization ---
plt.figure(figsize=(8, 6))
sns.regplot(x=y_test, y=y_pred)
plt.xlabel("Actual CLTV")
plt.ylabel("Predicted CLTV")
plt.title("Actual vs. Predicted CLTV")
output_filename = 'cltv_prediction.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
# --- 6. Customer Segmentation (Example) ---
#  Simple segmentation based on predicted CLTV (could be improved with clustering)
df['Predicted_CLTV'] = model.predict(X)
high_cltv = df[df['Predicted_CLTV'] > df['Predicted_CLTV'].quantile(0.75)]
print("\nHigh CLTV Customer Segment (Top 25%):")
print(high_cltv[['Age', 'Income', 'Campaign_Response', 'Spending', 'Predicted_CLTV']].head())