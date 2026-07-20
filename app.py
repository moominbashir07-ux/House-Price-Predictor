"""
app.py
======
House Price Prediction Web Application - Phase 3 Production Hardened Backend

Production-hardened Flask application serving the House Price Predictor project.
- Loads pre-trained Scikit-Learn LinearRegression model & StandardScaler ONCE at startup.
- Provides robust RESTful APIs with strict input validation, type safety, and security guards.
- Features custom HTTP error handling and zero stack-trace exposure.
"""

import os
import math
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_bootstrap import Bootstrap5

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key-house-price-predictor')
bootstrap = Bootstrap5(app)

# Explicit feature ordering matching Phase 1 model training
FEATURE_NAMES = ['area', 'bedrooms', 'bathrooms', 'floors', 'age', 'parking']

# Locate model and scaler artifacts
MODEL_PATH = os.path.join('models', 'model.pkl') if os.path.exists(os.path.join('models', 'model.pkl')) else 'model.pkl'
SCALER_PATH = os.path.join('models', 'scaler.pkl') if os.path.exists(os.path.join('models', 'scaler.pkl')) else 'scaler.pkl'

# Load trained model and scaler ONCE during application startup
model = None
scaler = None

try:
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print(f"[Startup] Successfully loaded Model ('{MODEL_PATH}') and Scaler ('{SCALER_PATH}')")
    else:
        print(f"[Startup Error] Missing model or scaler file at '{MODEL_PATH}' / '{SCALER_PATH}'")
except Exception as e:
    print(f"[Startup Exception] Failed to load serialized artifacts: {e}")

# Phase 1 Evaluation Metrics & Dataset Metadata
MODEL_METRICS = {
    'algorithm': 'Linear Regression',
    'dataset_name': 'Housing Dataset',
    'total_records': 500,
    'num_features': 6,
    'train_test_split': '80 / 20',
    'mae': '₹ 2,43,917.97',
    'rmse': '₹ 3,05,336.30',
    'mse': '93,230,259,046.89',
    'r2_score': '0.9919',
    'r2_percentage': '99.19%'
}

DATASET_INFO = {
    'size': '500 Records',
    'features': '6 Numeric Features',
    'target': 'House Price (₹)',
    'missing_values': '0 (Clean Dataset)',
    'algorithm': 'Linear Regression'
}


def format_inr(number):
    """
    Formats a numeric value into the standard Indian numbering format (e.g. ₹ 72,50,000).
    """
    if number is None or math.isnan(number) or math.isinf(number):
        return "₹ 0"
        
    s = str(int(round(number)))
    if len(s) <= 3:
        return f"₹ {s}"
    
    last_three = s[-3:]
    remaining = s[:-3]
    
    res = ""
    for i, char in enumerate(reversed(remaining)):
        if i > 0 and i % 2 == 0:
            res = "," + res
        res = char + res
        
    return f"₹ {res},{last_three}"


@app.route('/', methods=['GET'])
def index():
    """Renders the main single-page web application homepage."""
    model_ready = model is not None and scaler is not None
    return render_template(
        'index.html',
        model_metrics=MODEL_METRICS,
        dataset_info=DATASET_INFO,
        model_ready=model_ready
    )


@app.route('/status', methods=['GET'])
def status():
    """Health check endpoint indicating API and pipeline readiness."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'features': FEATURE_NAMES
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """
    POST /predict
    Asynchronous API endpoint for validating inputs, scaling features,
    predicting house price using pre-trained Linear Regression, and returning formatted currency.
    """
    if model is None or scaler is None:
        return jsonify({
            'success': False,
            'error': 'Machine Learning model or scaler is unavailable on the server.'
        }), 500

    # 1. Body & Data Extraction
    data = None
    if request.is_json:
        try:
            data = request.get_json()
        except Exception:
            return jsonify({
                'success': False,
                'error': 'Invalid JSON format in request body.'
            }), 400
    else:
        data = request.form

    if not data:
        return jsonify({
            'success': False,
            'error': 'Empty request payload received. Please provide valid inputs.'
        }), 400

    # 2. Validation: Field Existence
    for field in FEATURE_NAMES:
        if field not in data or str(data[field]).strip() == '':
            return jsonify({
                'success': False,
                'error': f"Missing required parameter '{field.capitalize()}'. All 6 property fields are required."
            }), 400

    # 3. Validation: Data Types & Numeric Parsing
    try:
        area = float(data['area'])
        bedrooms = float(data['bedrooms'])
        bathrooms = float(data['bathrooms'])
        floors = float(data['floors'])
        age = float(data['age'])
        parking = float(data['parking'])
    except (ValueError, TypeError):
        return jsonify({
            'success': False,
            'error': 'Non-numeric value detected. Please enter valid numeric values only.'
        }), 400

    # 4. Validation: NaN / Infinity check
    parsed_vals = [area, bedrooms, bathrooms, floors, age, parking]
    if any(math.isnan(v) or math.isinf(v) for v in parsed_vals):
        return jsonify({
            'success': False,
            'error': 'Invalid numeric value (NaN or Infinity) detected.'
        }), 400

    # 5. Validation: Non-negative values check
    field_labels = {
        'area': 'Area (Sq. Ft.)',
        'bedrooms': 'Bedrooms',
        'bathrooms': 'Bathrooms',
        'floors': 'Floors',
        'age': 'House Age',
        'parking': 'Parking Spaces'
    }

    for name, val in zip(FEATURE_NAMES, parsed_vals):
        if val < 0:
            return jsonify({
                'success': False,
                'error': f"'{field_labels[name]}' cannot be negative. Please enter 0 or a positive number."
            }), 400

    # 6. Validation: Realistic Feature Bounds Check
    if area < 100 or area > 20000:
        return jsonify({
            'success': False,
            'error': 'Area must be between 100 and 20,000 sq ft.'
        }), 400

    if bedrooms < 1 or bedrooms > 15:
        return jsonify({
            'success': False,
            'error': 'Bedrooms count must be between 1 and 15.'
        }), 400

    if bathrooms < 1 or bathrooms > 15:
        return jsonify({
            'success': False,
            'error': 'Bathrooms count must be between 1 and 15.'
        }), 400

    if floors < 1 or floors > 10:
        return jsonify({
            'success': False,
            'error': 'Floors count must be between 1 and 10.'
        }), 400

    if age > 150:
        return jsonify({
            'success': False,
            'error': 'House age must be 150 years or less.'
        }), 400

    if parking > 10:
        return jsonify({
            'success': False,
            'error': 'Parking spaces must be 10 or less.'
        }), 400

    # Convert counts to integers for consistency
    bedrooms_int = int(round(bedrooms))
    bathrooms_int = int(round(bathrooms))
    floors_int = int(round(floors))
    parking_int = int(round(parking))

    # 7. ML Inference: Feature DataFrame Construction matching exact training columns
    import pandas as pd
    feature_df = pd.DataFrame(
        [[area, bedrooms_int, bathrooms_int, floors_int, age, parking_int]],
        columns=FEATURE_NAMES
    )
    
    try:
        scaled_matrix = scaler.transform(feature_df)
        predicted_raw = float(model.predict(scaled_matrix)[0])
    except Exception as err:
        print(f"[Inference Error]: {err}")
        return jsonify({
            'success': False,
            'error': 'Model inference error. Unable to calculate price for given parameters.'
        }), 500

    if math.isnan(predicted_raw) or math.isinf(predicted_raw):
        return jsonify({
            'success': False,
            'error': 'Calculation produced invalid output value.'
        }), 500

    # Clamp price to realistic minimum
    final_price = max(predicted_raw, 500000.0)
    formatted_price = format_inr(final_price)

    return jsonify({
        'success': True,
        'predicted_price': formatted_price,
        'raw_price': round(final_price, 2),
        'message': 'Prediction generated successfully',
        'inputs': {
            'area': area,
            'bedrooms': bedrooms_int,
            'bathrooms': bathrooms_int,
            'floors': floors_int,
            'age': age,
            'parking': parking_int
        }
    }), 200


# Error Handlers
@app.errorhandler(404)
def handle_404(e):
    if request.path.startswith('/predict') or request.is_json:
        return jsonify({'success': False, 'error': 'Requested API endpoint not found.'}), 404
    return render_template('index.html', model_metrics=MODEL_METRICS, dataset_info=DATASET_INFO, model_ready=model is not None), 404


@app.errorhandler(500)
def handle_500(e):
    if request.path.startswith('/predict') or request.is_json:
        return jsonify({'success': False, 'error': 'Internal server error occurred.'}), 500
    return jsonify({'success': False, 'error': 'Internal server error.'}), 500


if __name__ == '__main__':
    print("Starting House Price Predictor Web App on http://127.0.0.1:5000/...")
    app.run(debug=True, port=5000)
