# train_model.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import pickle
import os

# -------------------- 1. Generate Dataset --------------------
def generate_dataset():
    """Generate a synthetic housing dataset with 500 records."""
    np.random.seed(42)
    n = 500

    # Features
    area = np.random.randint(500, 3500, n)
    bedrooms = np.random.randint(1, 6, n)
    bathrooms = np.random.randint(1, 4, n)
    age = np.random.randint(0, 50, n)
    parking = np.random.randint(0, 4, n)
    
    # Locations with associated price multipliers
    locations = ['Downtown', 'Suburb', 'Rural', 'Uptown', 'Lakeside']
    location_multiplier = {'Downtown': 1.4, 'Suburb': 1.0, 'Rural': 0.7, 'Uptown': 1.2, 'Lakeside': 1.5}
    location = np.random.choice(locations, n, p=[0.2, 0.3, 0.2, 0.2, 0.1])
    
    # Base price = area * 200 + bedrooms * 5000 + bathrooms * 3000 - age * 200 + parking * 2000
    # Then multiply by location factor and add noise
    base_price = (area * 200 + bedrooms * 5000 + bathrooms * 3000 - age * 200 + parking * 2000)
    location_factor = np.array([location_multiplier[loc] for loc in location])
    price = base_price * location_factor + np.random.normal(0, 20000, n)
    price = np.maximum(price, 50000)  # minimum price
    
    # Create DataFrame
    df = pd.DataFrame({
        'Area': area,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Age': age,
        'Parking': parking,
        'Location': location,
        'Price': price
    })
    return df

# -------------------- 2. Load or Generate Dataset --------------------
dataset_path = 'dataset/housing.csv'
os.makedirs('dataset', exist_ok=True)
if os.path.exists(dataset_path):
    df = pd.read_csv(dataset_path)
    print("Dataset loaded from", dataset_path)
else:
    df = generate_dataset()
    df.to_csv(dataset_path, index=False)
    print("Dataset generated and saved to", dataset_path)

print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nDataset Statistics:")
print(df.describe())

# -------------------- 3. Data Preprocessing --------------------
# Check missing values
if df.isnull().sum().sum() > 0:
    df = df.dropna()
    print("Dropped rows with missing values.")

# Remove duplicates
df = df.drop_duplicates()
print(f"Records after cleaning: {len(df)}")

# Encode categorical 'Location'
le = LabelEncoder()
df['Location_Encoded'] = le.fit_transform(df['Location'])

# Features and target
X = df[['Area', 'Bedrooms', 'Bathrooms', 'Age', 'Parking', 'Location_Encoded']]
y = df['Price']

# Feature scaling (StandardScaler)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# -------------------- 4. Data Visualization --------------------
os.makedirs('graphs', exist_ok=True)

# 4.1 Area vs Price
plt.figure(figsize=(8,5))
sns.scatterplot(x='Area', y='Price', data=df)
plt.title('Area vs Price')
plt.savefig('graphs/area_vs_price.png')
plt.close()

# 4.2 Bedrooms vs Price
plt.figure(figsize=(8,5))
sns.boxplot(x='Bedrooms', y='Price', data=df)
plt.title('Bedrooms vs Price')
plt.savefig('graphs/bedrooms_vs_price.png')
plt.close()

# 4.3 Location-wise average prices
plt.figure(figsize=(8,5))
avg_price_loc = df.groupby('Location')['Price'].mean().sort_values()
avg_price_loc.plot(kind='bar')
plt.title('Location-wise Average Prices')
plt.ylabel('Average Price')
plt.savefig('graphs/location_avg_price.png')
plt.close()

# 4.4 Correlation Heatmap
plt.figure(figsize=(8,6))
corr = df[['Area', 'Bedrooms', 'Bathrooms', 'Age', 'Parking', 'Price']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.savefig('graphs/correlation_heatmap.png')
plt.close()

# 4.5 Price Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Price'], kde=True, bins=30)
plt.title('Price Distribution')
plt.savefig('graphs/price_distribution.png')
plt.close()

print("\nGraphs saved in 'graphs/' folder.")

# -------------------- 5. Model Training --------------------
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"R² Score: {r2:.4f}")
print(f"Mean Absolute Error: {mae:.2f}")
print(f"Mean Squared Error: {mse:.2f}")

# -------------------- 6. Save Model and Preprocessors --------------------
os.makedirs('model', exist_ok=True)
with open('model/house_model.pkl', 'wb') as f:
    pickle.dump({
        'model': model,
        'scaler': scaler,
        'label_encoder': le,
        'feature_columns': X.columns.tolist()
    }, f)
print("\nModel and preprocessors saved to 'model/house_model.pkl'")