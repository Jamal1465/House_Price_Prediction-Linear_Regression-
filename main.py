import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df=pd.read_csv("AmesHousing.csv")
# print(data.head()

# print(data.isnull().sum())
# data.fillna(method='ffill',inplace=True)


# data.drop(columns=['Pool QC', 'Misc Feature', 'Alley', 'Fence'], inplace=True)
# print(data.isnull().sum())
# print(data.columns)

# Heatmap
# sns.heatmap(data.corr(numeric_only=True), annot=True, cmap='coolwarm')
# plt.show()


# show Columns
# print(data.columns)



# Initial inspection
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nSummary Statistics:")
print(df.describe())

#
# x=df.drop(columns=["Order",'SalePrice'])
# y=df["SalePrice"]
# model = LinearRegression()
# X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# model.fit(X_train, y_train)



df_filled=df.fillna(0)


df_encoded = pd.get_dummies(df_filled, drop_first=True)

X = df_encoded.drop('SalePrice', axis=1)
y = df_encoded['SalePrice']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Evaluate model performance
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"\n=== MODEL PERFORMANCE ===")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"Mean Squared Error (MSE): ${mse:,.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print(f"R-squared (R²) Score: {r2:.4f}")


# Plot actual vs predicted values
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Sale Price')
plt.ylabel('Predicted Sale Price')
plt.title('Actual vs Predicted Sale Prices')
plt.show()

# Plot residuals
residuals = y_test - y_pred
plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Sale Price')
plt.ylabel('Residuals (Actual - Predicted)')
plt.title('Residual Plot')
plt.show()


# Show some example predictions vs actual values
results_df = pd.DataFrame({
    'Actual_Price': y_test.values,
    'Predicted_Price': y_pred,
    'Difference': y_test.values - y_pred
}).head(10)

print(f"\n=== SAMPLE PREDICTIONS ===")
print(results_df)