"""
Script to create a sample diabetes dataset for Indian population
"""
import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Create sample data for Indian population
n_samples = 1000

# Generate features with Indian population characteristics
data = {
    'Pregnancies': np.random.poisson(2, n_samples),
    'Glucose': np.random.normal(120, 30, n_samples),
    'BloodPressure': np.random.normal(80, 15, n_samples),
    'SkinThickness': np.random.normal(25, 8, n_samples),
    'Insulin': np.random.normal(150, 50, n_samples),
    'BMI': np.random.normal(26, 5, n_samples),
    'DiabetesPedigreeFunction': np.random.uniform(0.1, 2.0, n_samples),
    'Age': np.random.randint(18, 80, n_samples)
}

# Create DataFrame
df = pd.DataFrame(data)

# Ensure positive values and realistic ranges
df['Glucose'] = np.clip(df['Glucose'], 60, 200)
df['BloodPressure'] = np.clip(df['BloodPressure'], 40, 140)
df['SkinThickness'] = np.clip(df['SkinThickness'], 10, 50)
df['Insulin'] = np.clip(df['Insulin'], 50, 400)
df['BMI'] = np.clip(df['BMI'], 15, 45)

# Add some missing values (zeros) to simulate real data
for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
    mask = np.random.random(n_samples) < 0.05  # 5% missing
    df.loc[mask, col] = 0

# Create target variable based on risk factors
risk_score = (
    (df['Glucose'] > 140) * 0.3 +
    (df['BMI'] > 30) * 0.2 +
    (df['Age'] > 50) * 0.2 +
    (df['DiabetesPedigreeFunction'] > 1.0) * 0.15 +
    (df['BloodPressure'] > 90) * 0.1 +
    np.random.normal(0, 0.1, n_samples)
)

# Convert to binary outcome (diabetes: 1, no diabetes: 0)
df['Outcome'] = (risk_score > 0.4).astype(int)

# Save dataset
df.to_csv('indian_diabetes.csv', index=False)
print(f"Dataset created with {len(df)} samples")
print(f"Diabetes prevalence: {df['Outcome'].mean():.2%}")
print(f"Features: {list(df.columns[:-1])}")
print("\nFirst 5 rows:")
print(df.head())
