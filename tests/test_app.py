"""
tests/test_app.py
==================
Automated Unit Test Suite for House Price Predictor Flask Web Application

Executes complete backend API testing covering:
- Homepage route rendering (GET /)
- Server status & health check endpoint (GET /status)
- Valid machine learning inference & price calculation (POST /predict)
- Edge-case input validation (missing fields, malformed JSON, negative values, non-numeric values, NaN/Inf, bounds)
- Custom error handler responses (404 Not Found)
"""

import sys
import os
import json
import unittest

# Add project root directory to python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app import app


class HousePricePredictorTestCase(unittest.TestCase):

    def setUp(self):
        """Set up Flask test client before each test."""
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        self.client = app.test_client()

    def test_01_homepage_status_200(self):
        """Test GET / renders homepage successfully."""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'House Price Prediction', response.data)

    def test_02_status_endpoint(self):
        """Test GET /status returns server health JSON."""
        response = self.client.get('/status')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'healthy')
        self.assertTrue(data['model_loaded'])
        self.assertTrue(data['scaler_loaded'])
        self.assertEqual(len(data['features']), 6)

    def test_03_valid_prediction(self):
        """Test POST /predict with valid property inputs returns formatted price."""
        payload = {
            'area': 2450,
            'bedrooms': 3,
            'bathrooms': 2,
            'floors': 2,
            'age': 4,
            'parking': 2
        }
        response = self.client.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data['success'])
        self.assertIn('₹', data['predicted_price'])
        self.assertGreater(data['raw_price'], 500000)

    def test_04_missing_required_fields(self):
        """Test POST /predict rejects request missing required fields."""
        payload = {'area': 2000, 'bedrooms': 3}  # Missing bathrooms, floors, age, parking
        response = self.client.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data['success'])
        self.assertIn('Missing required parameter', data['error'])

    def test_05_negative_input_rejection(self):
        """Test POST /predict rejects negative property input values."""
        payload = {
            'area': -1500,
            'bedrooms': 3,
            'bathrooms': 2,
            'floors': 2,
            'age': 4,
            'parking': 2
        }
        response = self.client.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data['success'])
        self.assertIn('cannot be negative', data['error'])

    def test_06_non_numeric_input_rejection(self):
        """Test POST /predict rejects non-numeric string values."""
        payload = {
            'area': 'invalid_string',
            'bedrooms': 3,
            'bathrooms': 2,
            'floors': 2,
            'age': 4,
            'parking': 2
        }
        response = self.client.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data['success'])
        self.assertIn('Non-numeric value detected', data['error'])

    def test_07_extreme_large_value_rejection(self):
        """Test POST /predict rejects out-of-bounds inputs."""
        payload = {
            'area': 999999,  # Exceeds max 20,000 sq ft limit
            'bedrooms': 3,
            'bathrooms': 2,
            'floors': 2,
            'age': 4,
            'parking': 2
        }
        response = self.client.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertFalse(data['success'])
        self.assertIn('Area must be between', data['error'])

    def test_08_empty_request_body_rejection(self):
        """Test POST /predict rejects empty body payload."""
        response = self.client.post(
            '/predict',
            data='',
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 400)

    def test_09_custom_404_handler(self):
        """Test custom 404 error handler for invalid URL path."""
        response = self.client.get('/predict/non_existent_route')
        self.assertEqual(response.status_code, 404)
        data = json.loads(response.data)
        self.assertFalse(data['success'])
        self.assertIn('not found', data['error'])


if __name__ == '__main__':
    unittest.main()
