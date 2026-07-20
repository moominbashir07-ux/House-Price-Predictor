# 🏡 House Price Predictor — Full Stack ML Web Application

![Python Version](https://img.shields.io/badge/Python-3.13-blue.svg)
![Flask Version](https://img.shields.io/badge/Flask-3.1.3-green.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.8.0-orange.svg)
![Bootstrap](https://img.shields.io/badge/Bootstrap-5.3-purple.svg)
![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Build Status](https://img.shields.io/badge/Tests-100%25%20Passing-brightgreen.svg)

A clean, professional, beginner-friendly **House Price Prediction Web Application** built for an internship portfolio project. 

The application combines a Scikit-Learn **Linear Regression** machine learning model with a production-hardened **Flask** backend and a responsive **Bootstrap 5** frontend to deliver real-time, AI-powered real estate price valuations.

---

## 📌 Project Overview

The **House Price Predictor** estimates property market valuations based on key numeric parameters: Area (Sq. Ft.), Bedrooms, Bathrooms, Floors, House Age (Years), and Parking Spaces.

The machine learning pipeline evaluates training features using `StandardScaler` normalization and a `LinearRegression` model, achieving an impressive **$R^2$ score of 0.9919**. The web interface allows users to perform instant valuation calculations via asynchronous `fetch()` API calls without reloading the browser page.

---

## ✨ Key Features

- **Single-Page Interactive Dashboard**: Modern Bootstrap 5 UI featuring rounded cards (`rounded-4`), soft shadows (`shadow-sm`), and `#0d6efd` blue accents.
- **Asynchronous Predictions (AJAX)**: Uses JavaScript `fetch()` API to calculate valuations dynamically without reloading the page.
- **Production-Hardened Validation**: 5-layer validation rejecting empty fields, non-numeric values, negative numbers, NaN/Inf, and out-of-bounds parameters.
- **Single-Load Model Architecture**: Pre-trained Scikit-Learn model (`models/model.pkl`) and `StandardScaler` (`models/scaler.pkl`) are loaded **ONCE** during application startup for maximum performance.
- **Indian Currency Formatting**: Custom formatting converting outputs into standard Indian numbering syntax (e.g., `₹ 1,19,65,157`).
- **Interactive Preset & Reset Controls**: "Sample Values" button for instant testing and "Reset" button for form state restoration.
- **Exploratory Data Analysis (EDA) Dashboards**: Embedded correlation heatmaps, feature distribution boxplots, histograms, and actual vs predicted scatter plots.
- **Automated Test Suite**: 100% test coverage using Python `unittest`.

---

## 🛠️ Technology Stack

### Backend & Machine Learning
- **Python 3.13**
- **Flask 3.1** & **Bootstrap-Flask**
- **Scikit-Learn 1.8** (`LinearRegression`, `StandardScaler`, `train_test_split`, `metrics`)
- **Pandas** & **NumPy**
- **Joblib** (Model & Scaler Serialization)
- **Matplotlib** (Data Visualization Plots)

### Frontend
- **HTML5**, **CSS3**, **JavaScript (ES6)**
- **Bootstrap 5.3** & **FontAwesome Icons**
- **Google Fonts (Inter)**

---

## 📁 Repository Folder Structure

```
House-Price-Predictor/
│── app.py                    # Hardened Flask backend server & REST APIs
│── train_model.py            # ML pipeline, EDA script & plot generator
│── requirements.txt          # Project dependencies
│── README.md                 # Complete documentation & GitHub guide
│── LICENSE                   # MIT License
│── .gitignore                # Git exclusion rules
│── model.pkl                 # Serialized model fallback
│── scaler.pkl                # Serialized scaler fallback
│
├── assets/
│   └── screenshots/          # GitHub repository screenshots
│       ├── actual_vs_predicted.png
│       ├── correlation_heatmap.png
│       ├── feature_distributions.png
│       └── histograms.png
│
├── dataset/
│   ├── generate_dataset.py   # Synthetic dataset generator script
│   └── housing.csv           # Clean housing dataset (500 records)
│
├── models/
│   ├── model.pkl             # Trained Scikit-Learn LinearRegression model
│   └── scaler.pkl            # Trained StandardScaler object
│
├── templates/
│   └── index.html            # Responsive single-page web interface
│
├── static/
│   ├── style.css             # Custom styling & animations
│   ├── script.js             # Async fetch logic & client validation
│   └── images/               # Generated EDA & Evaluation plots
│       ├── correlation_matrix.png
│       ├── histograms.png
│       ├── feature_distributions.png
│       └── actual_vs_predicted.png
│
└── tests/
    └── test_app.py           # Automated unit test suite (100% passing)
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/House-Price-Predictor.git
cd House-Price-Predictor
```

### 2. Create & Activate Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

### 1. Train Model & Generate EDA Visualizations (Optional)
To execute the data preprocessing, model training, metric evaluation, and plot generation pipeline:

```bash
python train_model.py
```

### 2. Start Flask Web Server
Launch the application server:

```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000/`.

---

## 🧪 Running Automated Unit Tests

Run the unit test suite covering routes, validation, and error handlers:

```bash
python -m unittest discover -s tests
```

Output:
```text
.........
----------------------------------------------------------------------
Ran 9 tests in 0.032s

OK
```

---

## 🔌 API Documentation

### 1. Server Health Check
- **Endpoint**: `GET /status`
- **Response**: `200 OK`
```json
{
  "features": ["area", "bedrooms", "bathrooms", "floors", "age", "parking"],
  "model_loaded": true,
  "scaler_loaded": true,
  "status": "healthy"
}
```

### 2. House Price Prediction Endpoint
- **Endpoint**: `POST /predict`
- **Headers**: `Content-Type: application/json`
- **Request Payload**:
```json
{
  "area": 2450,
  "bedrooms": 3,
  "bathrooms": 2,
  "floors": 2,
  "age": 4,
  "parking": 2
}
```
- **Response**: `200 OK`
```json
{
  "inputs": {
    "age": 4,
    "area": 2450.0,
    "bathrooms": 2,
    "bedrooms": 3,
    "floors": 2,
    "parking": 2
  },
  "message": "Prediction generated successfully",
  "predicted_price": "₹ 1,19,65,157",
  "raw_price": 11965156.67,
  "success": true
}
```

---

## 🖼️ Visualizations & Screenshots

### Actual vs Predicted House Prices Plot
![Actual vs Predicted Plot](assets/screenshots/actual_vs_predicted.png)

### Feature Correlation Heatmap
![Correlation Matrix](assets/screenshots/correlation_heatmap.png)

### Feature Distributions (Boxplots)
![Feature Distributions](assets/screenshots/feature_distributions.png)

---

## 📊 Model Evaluation Performance

| Metric | Output Value | Description |
| :--- | :--- | :--- |
| **R² Score** | **0.9919** | **99.19% of variance explained by model** |
| **Mean Absolute Error (MAE)** | **INR 243,917.97** | Average magnitude of absolute error |
| **Root Mean Squared Error (RMSE)** | **INR 305,336.30** | Residual standard deviation |
| **Mean Squared Error (MSE)** | **93,230,259,046.89** | Average squared prediction error |

---

## 🔮 Future Improvements

- **Interactive Map Integration**: Location-based pricing adjustments using geo-coordinates.
- **Multiple Model Benchmarking**: Comparative analysis with Random Forest and XGBoost regressors.
- **Docker Containerization**: Dockerfile and docker-compose orchestration setup.

---

## 📜 License

This project is open-source and licensed under the [MIT License](LICENSE).

---

## 👨‍💻 Author

Created as an **Internship Portfolio Project** demonstrating clean Python coding standards, Scikit-learn machine learning workflows, Flask REST API engineering, and responsive Bootstrap 5 web development.
