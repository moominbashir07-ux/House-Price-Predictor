import numpy as np
import pandas as pd
import os

def generate_housing_data(n_samples=500, random_seed=42):
    np.random.seed(random_seed)
    
    # Generate realistic features
    area = np.random.randint(600, 4500, size=n_samples) # Square feet
    bedrooms = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.1, 0.35, 0.35, 0.15, 0.05])
    bathrooms = np.array([min(b, np.random.choice([1, 2, 3, 4], p=[0.3, 0.45, 0.2, 0.05])) for b in bedrooms + 1])
    floors = np.random.choice([1, 2, 3, 4], size=n_samples, p=[0.5, 0.35, 0.1, 0.05])
    age = np.random.randint(0, 35, size=n_samples) # Age in years
    parking = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.2, 0.5, 0.25, 0.05])

    # Formula with base price, realistic feature weights and random Gaussian noise
    base_price = 1500000 # Base 15 Lakhs
    price = (
        base_price + 
        (area * 3200) +               # ~3200 per sq ft
        (bedrooms * 350000) +         # 3.5 Lakhs per bedroom
        (bathrooms * 250000) +        # 2.5 Lakhs per bathroom
        (floors * 400000) +           # 4 Lakhs per floor
        (parking * 200000) -          # 2 Lakhs per parking spot
        (age * 35000) +               # Depreciation of 35k/year age
        np.random.normal(0, 300000, size=n_samples) # Noise
    )
    
    # Ensure all prices are positive integers
    price = np.maximum(price, 1200000).round(-3).astype(int)

    df = pd.DataFrame({
        'area': area,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'floors': floors,
        'age': age,
        'parking': parking,
        'price': price
    })

    os.makedirs('dataset', exist_ok=True)
    csv_path = os.path.join('dataset', 'housing.csv')
    df.to_csv(csv_path, index=False)
    print(f"Generated {n_samples} housing dataset records at {csv_path}")

if __name__ == "__main__":
    generate_housing_data()
