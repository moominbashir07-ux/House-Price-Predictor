"""
train_model.py
==============
House Price Prediction - Phase 1: ML Pipeline & Data Foundation

This script handles:
1. Dataset loading and inspection
2. Exploratory Data Analysis (EDA) & Plot generation
3. Data cleaning (missing values, duplicates, verification)
4. Feature engineering & scaling with StandardScaler
5. Train/Test split (80/20)
6. Linear Regression model training
7. Model evaluation (MAE, MSE, RMSE, R² Score)
8. Artifact serialization (model.pkl, scaler.pkl)
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
# Using pure matplotlib for clean visuals
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def ensure_dataset():
    """Generates synthetic realistic dataset if housing.csv is missing."""
    os.makedirs('dataset', exist_ok=True)
    csv_path = os.path.join('dataset', 'housing.csv')
    
    if not os.path.exists(csv_path):
        from dataset.generate_dataset import generate_housing_data
        generate_housing_data()
    return csv_path


def run_eda(df, img_dir):
    """Performs Exploratory Data Analysis and saves visual plots."""
    os.makedirs(img_dir, exist_ok=True)
    plt.style.use('ggplot')

    # 1. Correlation Matrix Plot
    plt.figure(figsize=(8, 6), dpi=300)
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    cax = ax.matshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    fig.colorbar(cax)
    ticks = np.arange(0, len(df.columns), 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(df.columns, rotation=45, ha='left')
    ax.set_yticklabels(df.columns)
    
    for i in range(len(df.columns)):
        for j in range(len(df.columns)):
            val = corr.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                    color='white' if abs(val) > 0.5 else 'black', fontweight='bold')

    plt.title('Correlation Matrix Heatmap', pad=25, fontsize=14, fontweight='bold')
    plt.tight_layout()
    corr_img_path = os.path.join(img_dir, 'correlation_matrix.png')
    plt.savefig(corr_img_path)
    plt.close('all')

    # 2. Histograms Plot
    df.hist(figsize=(10, 8), bins=20, color='#0d6efd', edgecolor='black', alpha=0.7)
    plt.suptitle('Feature Histograms', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    hist_img_path = os.path.join(img_dir, 'histograms.png')
    plt.savefig(hist_img_path)
    plt.close('all')

    # 3. Feature Distributions (Boxplots)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=300)
    axes = axes.flatten()
    feature_cols = ['area', 'bedrooms', 'bathrooms', 'floors', 'age', 'parking']
    
    for idx, col in enumerate(feature_cols):
        axes[idx].boxplot(df[col], patch_artist=True,
                          boxprops=dict(facecolor='#0d6efd', color='black'),
                          medianprops=dict(color='yellow', linewidth=2))
        axes[idx].set_title(f'{col.capitalize()} Distribution', fontsize=11, fontweight='bold')
        axes[idx].grid(True, linestyle=':', alpha=0.6)

    plt.suptitle('Feature Boxplot Distributions', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    box_img_path = os.path.join(img_dir, 'feature_distributions.png')
    plt.savefig(box_img_path)
    plt.close('all')

    print(f"\n[EDA Plots Saved in '{img_dir}']")
    print(f"  - Correlation Matrix   : {corr_img_path}")
    print(f"  - Feature Histograms   : {hist_img_path}")
    print(f"  - Feature Distributions: {box_img_path}")


def train_pipeline():
    """Executes the full machine learning training and evaluation pipeline."""
    print("\n" + "=" * 65)
    print(" HOUSE PRICE PREDICTOR - PHASE 1 MACHINE LEARNING PIPELINE ".center(65, "="))
    print("=" * 65)

    # 1. Dataset Preparation & Loading
    csv_path = ensure_dataset()
    df = pd.read_csv(csv_path)
    print(f"\n[Step 1] Dataset Loaded Successfully from: {csv_path}")

    # 2. Display Dataset Information
    print("\n[Step 2] Dataset Information:")
    print(f"  - Shape       : {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"  - Columns     : {list(df.columns)}")
    print(f"  - Data Types  :\n{df.dtypes.to_string()}")
    print(f"  - Missing Values per Column:\n{df.isnull().sum().to_string()}")

    # 3. Exploratory Data Analysis
    img_dir = os.path.join('static', 'images')
    run_eda(df, img_dir)

    # 4. Data Cleaning
    initial_len = len(df)
    # Handle missing values
    if df.isnull().sum().sum() > 0:
        df = df.dropna()
        print(f"  - Handled missing values (dropped rows).")

    # Remove duplicates
    df = df.drop_duplicates()
    duplicates_removed = initial_len - len(df)
    print(f"\n[Step 4] Data Cleaning:")
    print(f"  - Duplicate Rows Removed : {duplicates_removed}")
    print(f"  - Clean Dataset Shape   : {df.shape}")

    # Verify numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    assert numeric_df.shape[1] == df.shape[1], "All columns must be numeric!"
    print("  - Numeric Column Verification Passed: 100% numeric features.")

    # 5. Feature Engineering (Separate X and y)
    feature_cols = ['area', 'bedrooms', 'bathrooms', 'floors', 'age', 'parking']
    target_col = 'price'

    X = df[feature_cols]
    y = df[target_col]
    print(f"\n[Step 5] Feature Separation:")
    print(f"  - Features (X) [{len(feature_cols)}]: {feature_cols}")
    print(f"  - Target   (y)    : {target_col}")

    # 7. Train/Test Split (80% Train, 20% Test, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"\n[Step 7] Train/Test Split (80/20, random_state=42):")
    print(f"  - Training set size : {len(X_train)} samples")
    print(f"  - Testing set size  : {len(X_test)} samples")

    # 6. Data Scaling using StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"\n[Step 6] Feature Scaling:")
    print("  - StandardScaler fitted on training set and transformed test set.")

    # 8. Train Model (LinearRegression)
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    print(f"\n[Step 8] Model Training:")
    print("  - Linear Regression model successfully trained.")

    # 9. Evaluate Model Performance
    y_pred = model.predict(X_test_scaled)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n" + "=" * 65)
    print(" PHASE 1 MODEL EVALUATION METRICS ".center(65, "="))
    print("=" * 65)
    print(f"  > Mean Absolute Error (MAE)     : INR {mae:,.2f}")
    print(f"  > Mean Squared Error (MSE)      : {mse:,.2f}")
    print(f"  > Root Mean Squared Error (RMSE): INR {rmse:,.2f}")
    print(f"  > R2 Score                      : {r2:.4f} ({r2 * 100:.2f}% Variance Explained)")
    print("=" * 65)

    # 10. Save Model and Scaler using Joblib
    os.makedirs('models', exist_ok=True)
    
    scaler_path = os.path.join('models', 'scaler.pkl')
    model_path = os.path.join('models', 'model.pkl')

    joblib.dump(scaler, scaler_path)
    joblib.dump(model, model_path)
    
    # Save copies in root for folder structure fallback
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(model, 'model.pkl')

    print(f"\n[Step 10] Serialized Artifacts Saved:")
    print(f"  - Scaler saved to : '{scaler_path}' and 'scaler.pkl'")
    print(f"  - Model saved to  : '{model_path}' and 'model.pkl'")

    # Actual vs Predicted plot
    plt.figure(figsize=(8, 5), dpi=300)
    plt.scatter(y_test / 1e5, y_pred / 1e5, color='#0d6efd', alpha=0.7, edgecolors='b', s=50, label='Predictions')
    min_val = min(y_test.min(), y_pred.min()) / 1e5
    max_val = max(y_test.max(), y_pred.max()) / 1e5
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal Perfect Fit Line')
    plt.title('Actual vs Predicted House Prices (in Lakhs INR)', fontsize=13, fontweight='bold')
    plt.xlabel('Actual Price (INR Lakhs)')
    plt.ylabel('Predicted Price (INR Lakhs)')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    plot_path = os.path.join(img_dir, 'actual_vs_predicted.png')
    plt.savefig(plot_path)
    plt.close('all')
    print(f"  - Evaluation Plot : '{plot_path}'")
    print("=" * 65 + "\n")


if __name__ == '__main__':
    train_pipeline()
