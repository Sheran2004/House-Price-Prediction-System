"""
Train House Price Prediction Model and save it as .pkl
This generates the dataset, trains a Gradient Boosting model,
and saves the model + scaler for use in the Flask app.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

print("🔄 Generating dataset...")

# ---- Generate the same dataset as before ----
np.random.seed(42)
n = 1000

areas        = np.random.randint(500, 5000, n)
bedrooms     = np.random.randint(1, 6, n)
bathrooms    = np.random.randint(1, 4, n)
floors       = np.random.randint(1, 4, n)
age          = np.random.randint(0, 50, n)
garage       = np.random.randint(0, 3, n)
location     = np.random.choice(['Urban', 'Suburban', 'Rural'], n, p=[0.4, 0.4, 0.2])
condition    = np.random.choice(['Excellent', 'Good', 'Fair', 'Poor'], n, p=[0.2, 0.4, 0.3, 0.1])

loc_mult  = {'Urban': 1.5, 'Suburban': 1.0, 'Rural': 0.6}
cond_mult = {'Excellent': 1.3, 'Good': 1.0, 'Fair': 0.8, 'Poor': 0.6}

base_price = (
    areas * 120
    + bedrooms * 15000
    + bathrooms * 10000
    + garage * 8000
    - age * 500
)

price = (
    base_price
    * np.array([loc_mult[l] for l in location])
    * np.array([cond_mult[c] for c in condition])
    + np.random.normal(0, 20000, n)
).clip(50000, 1500000).astype(int)

df = pd.DataFrame({
    'Area_sqft':  areas,
    'Bedrooms':   bedrooms,
    'Bathrooms':  bathrooms,
    'Floors':     floors,
    'Age_years':  age,
    'Garage':     garage,
    'Location':   location,
    'Condition':  condition,
    'Price':      price
})

print(f"✅ Dataset generated: {df.shape}")

# ---- Encode categorical columns (FIXED mapping for consistency) ----
loc_map  = {'Rural': 0, 'Suburban': 1, 'Urban': 2}
cond_map = {'Excellent': 0, 'Fair': 1, 'Good': 2, 'Poor': 3}

df['Location_enc']  = df['Location'].map(loc_map)
df['Condition_enc'] = df['Condition'].map(cond_map)

feature_cols = ['Area_sqft', 'Bedrooms', 'Bathrooms', 'Floors',
                'Age_years', 'Garage', 'Location_enc', 'Condition_enc']

X = df[feature_cols]
y = df['Price']

# ---- Train-test split ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---- Scale ----
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ---- Train Gradient Boosting (best model from notebook) ----
print("🔄 Training Gradient Boosting Regressor...")
model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(X_train_scaled, y_train)

# ---- Evaluate ----
y_pred = model.predict(X_test_scaled)
r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"✅ Model trained!")
print(f"   R² Score: {r2:.4f}")
print(f"   MAE: ${mae:,.0f}")

# ---- Save model and scaler ----
with open('model/house_price_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save dataset too (optional, for reference)
df.to_csv('model/housing_data.csv', index=False)

print("\n✅ Saved: model/house_price_model.pkl")
print("✅ Saved: model/scaler.pkl")
print("✅ Saved: model/housing_data.csv")
print("\n🎉 Ready to use in Flask app!")
