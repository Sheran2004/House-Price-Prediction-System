"""
House Price Prediction - Flask Web Application
Author: Mohammad Sheran Asgar
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# ---- Load trained model and scaler ----
with open('model/house_price_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Encoding maps (must match train_model.py)
LOCATION_MAP  = {'Rural': 0, 'Suburban': 1, 'Urban': 2}
CONDITION_MAP = {'Excellent': 0, 'Fair': 1, 'Good': 2, 'Poor': 3}
FEATURE_COLS  = ['Area_sqft', 'Bedrooms', 'Bathrooms', 'Floors',
                 'Age_years', 'Garage', 'Location_enc', 'Condition_enc']


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        area      = float(request.form['area'])
        bedrooms  = int(request.form['bedrooms'])
        bathrooms = int(request.form['bathrooms'])
        floors    = int(request.form['floors'])
        age       = int(request.form['age'])
        garage    = int(request.form['garage'])
        location  = request.form['location']
        condition = request.form['condition']

        # Encode categorical
        location_enc  = LOCATION_MAP[location]
        condition_enc = CONDITION_MAP[condition]

        # Prepare features (same order as training)
        features = pd.DataFrame([[area, bedrooms, bathrooms, floors,
                              age, garage, location_enc, condition_enc]],
                              columns=FEATURE_COLS)

        # Scale and predict
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        prediction = max(prediction, 50000)  # floor value

        return render_template('index.html',
                               prediction=f"₹ {prediction:,.0f}",
                               form_data=request.form)

    except Exception as e:
        return render_template('index.html', error=str(e))


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """JSON API endpoint for predictions"""
    try:
        data = request.get_json()

        area      = float(data['area'])
        bedrooms  = int(data['bedrooms'])
        bathrooms = int(data['bathrooms'])
        floors    = int(data['floors'])
        age       = int(data['age'])
        garage    = int(data['garage'])
        location  = data['location']
        condition = data['condition']

        location_enc  = LOCATION_MAP[location]
        condition_enc = CONDITION_MAP[condition]

        features = pd.DataFrame([[area, bedrooms, bathrooms, floors,
                              age, garage, location_enc, condition_enc]],
                              columns=FEATURE_COLS)

        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        prediction = max(prediction, 50000)

        return jsonify({
            'success': True,
            'predicted_price': round(float(prediction), 2),
            'formatted_price': f"₹ {prediction:,.0f}"
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
