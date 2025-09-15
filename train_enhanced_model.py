#!/usr/bin/env python3
"""
Train the enhanced diabetes model on the new dataset
"""

import os

# Create required directories
os.makedirs('models', exist_ok=True)
os.makedirs('visualizations', exist_ok=True)
os.makedirs('visualizations/metrics', exist_ok=True)
os.makedirs('visualizations/feature_importance', exist_ok=True)
os.makedirs('templates', exist_ok=True)

# Import the enhanced model
from enhanced_diabetes_model import EnhancedDiabetesModel

print("=" * 80)
print("ENHANCED DIABETES PREDICTION MODEL TRAINING")
print("=" * 80)
print("\n[1] Starting model training with new Indian diabetes dataset...")

# Create model instance
model = EnhancedDiabetesModel()

# Train and evaluate model
print("\n[2] Training and evaluating model...")
best_model, preprocessor, feature_importance = model.train_and_evaluate()

print("\n[3] Training complete. Models and artifacts saved to the 'models' directory.")
print("    Visualizations saved to the 'visualizations' directory.")
print("\n[4] To run the application with the new model, execute:")
print("    python improved_app.py")
print("\n" + "=" * 80)
