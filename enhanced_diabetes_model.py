#!/usr/bin/env python3
"""
Advanced Diabetes Prediction Model
Enhanced version based on clinical insights and improved feature engineering
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, BatchNormalization, Input, 
    Concatenate, Add, LeakyReLU
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, 
    ModelCheckpoint
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l1_l2
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Create directories for saving models and visualizations
os.makedirs('models', exist_ok=True)
os.makedirs('visualizations', exist_ok=True)
os.makedirs('visualizations/metrics', exist_ok=True)
os.makedirs('visualizations/feature_importance', exist_ok=True)

class EnhancedDiabetesModel:
    """
    Enhanced diabetes prediction model with clinical thresholds and advanced features
    """
    
    def __init__(self):
        self.models = {}
        self.preprocessing = {}
        self.metrics = {}
        self.feature_importances = {}
        self.feature_names = None
        self.clinical_thresholds = {
            'glucose': 126,   # mg/dL, diabetes threshold
            'bmi': {
                'underweight': 18.5,
                'normal': 25.0,
                'overweight': 30.0,
                'obese': 35.0,
                'severely_obese': 40.0
            },
            'blood_pressure': {
                'normal': 120,
                'elevated': 130,
                'stage1': 140,
                'stage2': 160,
                'crisis': 180
            }
        }
        
    def load_data(self, filepath='indian_diabetes.csv'):
        """Load and preprocess dataset"""
        print("📊 Loading and preprocessing data...")
        
        # Load data
        df = pd.read_csv(filepath)
        print(f"Dataset shape: {df.shape}")
        
        # Convert target to binary
        le = LabelEncoder()
        df['Diabetes_Binary'] = le.fit_transform(df['Diabetes_Status'])
        
        # Create engineered features
        df = self.engineer_features(df)
        
        # Split features and target
        X = df.drop(['Diabetes_Status', 'Diabetes_Binary', 'Patient_ID'], axis=1)
        y = df['Diabetes_Binary']
        
        # Save feature names
        self.feature_names = X.columns.tolist()
        
        # Create train and test sets with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Save column information for preprocessing pipeline
        self.cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        self.num_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        print(f"Categorical features: {self.cat_features}")
        print(f"Numerical features: {self.num_features}")
        
        return X_train, X_test, y_train, y_test, X, y
    
    def engineer_features(self, df):
        """Create enhanced features based on clinical knowledge"""
        # Convert gender to binary
        df['Gender_Binary'] = df['Gender'].map({'Male': 1, 'Female': 0})
        
        # Encode physical activity
        df['Activity_Level'] = df['Physical_Activity_Level'].map({'Low': 0, 'Moderate': 1, 'High': 2})
        
        # Create clinical threshold indicators
        df['Glucose_Critical'] = (df['Glucose_mg/dL'] >= self.clinical_thresholds['glucose']).astype(int)
        
        # BMI categories based on clinical thresholds
        df['BMI_Category'] = pd.cut(
            df['BMI'],
            bins=[0, 18.5, 25, 30, 35, 40, 100],
            labels=['Underweight', 'Normal', 'Overweight', 'Obese', 'Severely_Obese', 'Morbidly_Obese']
        )
        
        # Blood pressure categories
        df['BP_Category'] = pd.cut(
            df['BloodPressure_mmHg'],
            bins=[0, 120, 130, 140, 160, 300],
            labels=['Normal', 'Elevated', 'Stage1', 'Stage2', 'Crisis']
        )
        
        # Interaction features (shown to be clinically relevant)
        df['Glucose_BMI'] = df['Glucose_mg/dL'] * df['BMI'] / 100  # Scaled for numerical stability
        df['Age_Glucose'] = df['Age'] * df['Glucose_mg/dL'] / 100
        df['BP_BMI'] = df['BloodPressure_mmHg'] * df['BMI'] / 100
        
        # Age groups with clinical relevance
        df['Age_Group'] = pd.cut(
            df['Age'],
            bins=[0, 30, 45, 60, 75, 120],
            labels=['Young', 'Middle_Age', 'Senior', 'Elderly', 'Very_Elderly']
        )
        
        # Risk score based on multiple factors (clinical approach)
        df['Risk_Score'] = (
            (df['Glucose_mg/dL'] > 126).astype(int) * 5 +  # Diabetes threshold
            (df['BMI'] > 30).astype(int) * 3 +             # Obesity threshold
            (df['Age'] > 45).astype(int) * 2 +             # Age risk
            (df['BloodPressure_mmHg'] > 140).astype(int) * 2 +  # Hypertension
            (df['Family_History'] == 1).astype(int) * 3 +   # Genetic component
            (df['Activity_Level'] < 1).astype(int) * 2      # Low activity
        )
        
        return df
    
    def create_preprocessing_pipeline(self):
        """Create a preprocessing pipeline with proper handling of mixed data types"""
        # Numerical pipeline with imputation and scaling
        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical pipeline with imputation and one-hot encoding
        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine both pipelines
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', num_transformer, self.num_features),
                ('cat', cat_transformer, self.cat_features)
            ]
        )
        
        return preprocessor
    
    def build_deep_neural_network(self, input_shape):
        """Build a deep neural network optimized for clinical prediction"""
        inputs = Input(shape=(input_shape,))
        
        # First branch - deep pathway
        x1 = Dense(256, kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(inputs)
        x1 = BatchNormalization()(x1)
        x1 = LeakyReLU(0.1)(x1)
        x1 = Dropout(0.3)(x1)
        
        x1 = Dense(128, kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(x1)
        x1 = BatchNormalization()(x1)
        x1 = LeakyReLU(0.1)(x1)
        x1 = Dropout(0.3)(x1)
        
        # Second branch - wide pathway for important clinical features
        x2 = Dense(64, activation='relu')(inputs)
        x2 = BatchNormalization()(x2)
        x2 = Dropout(0.2)(x2)
        
        # Merge branches
        merged = Concatenate()([x1, x2])
        
        # Final layers with clinical threshold awareness
        x = Dense(64, kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(merged)
        x = BatchNormalization()(x)
        x = LeakyReLU(0.1)(x)
        x = Dropout(0.2)(x)
        
        x = Dense(32, kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(0.1)(x)
        x = Dropout(0.2)(x)
        
        # Output layer
        outputs = Dense(1, activation='sigmoid')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        # Use Adam optimizer with learning rate schedule
        optimizer = Adam(learning_rate=0.001)
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )
        
        return model
    
    def build_residual_network(self, input_shape):
        """Build a residual network for robust learning"""
        inputs = Input(shape=(input_shape,))
        
        # Initial processing
        x = Dense(128, kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(inputs)
        x = BatchNormalization()(x)
        x = LeakyReLU(0.1)(x)
        x = Dropout(0.3)(x)
        
        # Residual block 1
        block_input = x
        x = Dense(128, kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(0.1)(x)
        x = Dropout(0.3)(x)
        x = Dense(128, kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(x)
        x = BatchNormalization()(x)
        x = Add()([x, block_input])  # Skip connection
        x = LeakyReLU(0.1)(x)
        
        # Residual block 2
        block_input = x
        x = Dense(64, kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(0.1)(x)
        x = Dropout(0.3)(x)
        x = Dense(64, kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4))(x)
        x = BatchNormalization()(x)
        # Projection for different dimensions
        block_input = Dense(64)(block_input)
        x = Add()([x, block_input])  # Skip connection
        x = LeakyReLU(0.1)(x)
        
        # Output layers
        x = Dropout(0.3)(x)
        x = Dense(32, activation='relu')(x)
        outputs = Dense(1, activation='sigmoid')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        optimizer = Adam(learning_rate=0.001)
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )
        
        return model
    
    def train_models(self, X_train, y_train, X_test, y_test):
        """Train multiple models with cross-validation"""
        print("\n🏋️‍♀️ Training models with clinical knowledge integration...")
        
        # Create preprocessing pipeline
        preprocessor = self.create_preprocessing_pipeline()
        
        # Fit preprocessor on training data
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)
        
        # Save preprocessing pipeline
        joblib.dump(preprocessor, 'models/preprocessor.joblib')
        self.preprocessing['preprocessor'] = preprocessor
        
        # Get input shape after preprocessing
        input_shape = X_train_processed.shape[1]
        
        # Define models to train
        models_to_train = {
            'deep_neural_network': self.build_deep_neural_network(input_shape),
            'residual_network': self.build_residual_network(input_shape)
        }
        
        # Define callbacks for training
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            ),
            ModelCheckpoint(
                filepath='models/best_model_checkpoint.h5',
                monitor='val_auc',
                mode='max',
                save_best_only=True
            )
        ]
        
        # Train each model
        for name, model in models_to_train.items():
            print(f"\n🔄 Training {name}...")
            
            # Train model
            history = model.fit(
                X_train_processed, y_train,
                epochs=50,
                batch_size=64,
                validation_split=0.2,
                callbacks=callbacks,
                verbose=1
            )
            
            # Evaluate model
            evaluation = model.evaluate(X_test_processed, y_test, verbose=0)
            
            # Get predictions
            y_pred_prob = model.predict(X_test_processed).flatten()
            y_pred = (y_pred_prob > 0.5).astype(int)
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_pred_prob)
            }
            
            print(f"📊 {name} metrics:")
            print(f"   Accuracy: {metrics['accuracy']:.4f}")
            print(f"   Precision: {metrics['precision']:.4f}")
            print(f"   Recall: {metrics['recall']:.4f}")
            print(f"   F1 Score: {metrics['f1']:.4f}")
            print(f"   ROC AUC: {metrics['roc_auc']:.4f}")
            
            # Save model and metrics
            model.save(f'models/{name}.h5')
            self.models[name] = model
            self.metrics[name] = metrics
            
            # Plot training history
            self.plot_training_history(history, name)
        
        # Select best model based on AUC
        best_model_name = max(self.metrics, key=lambda k: self.metrics[k]['roc_auc'])
        best_model = self.models[best_model_name]
        
        print(f"\n🏆 Best model: {best_model_name}")
        print(f"   ROC AUC: {self.metrics[best_model_name]['roc_auc']:.4f}")
        
        # Save best model as the main diabetes model
        best_model.save('models/diabetes_model.h5')
        joblib.dump(self.feature_names, 'models/feature_names.joblib')
        
        return best_model, preprocessor
    
    def plot_training_history(self, history, model_name):
        """Plot and save training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Training')
        axes[0, 0].plot(history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Training')
        axes[0, 1].plot(history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].legend()
        
        # Precision/Recall
        axes[1, 0].plot(history.history['precision'], label='Precision')
        axes[1, 0].plot(history.history['recall'], label='Recall')
        axes[1, 0].set_title('Precision and Recall')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].legend()
        
        # AUC
        axes[1, 1].plot(history.history['auc'], label='Training')
        axes[1, 1].plot(history.history['val_auc'], label='Validation')
        axes[1, 1].set_title('ROC AUC')
        axes[1, 1].set_ylabel('AUC')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(f'visualizations/metrics/{model_name}_training_history.png')
        plt.close()
    
    def calculate_feature_importance(self, X, y):
        """Calculate feature importance using permutation importance"""
        print("\n🔍 Calculating feature importance...")
        
        from sklearn.inspection import permutation_importance
        import shap
        
        # Get best model and preprocessor
        best_model = self.models[max(self.metrics, key=lambda k: self.metrics[k]['roc_auc'])]
        preprocessor = self.preprocessing['preprocessor']
        
        # Process data
        X_processed = preprocessor.transform(X)
        
        # Create a wrapper function for the model
        def model_predict(X):
            return best_model.predict(X).flatten()
        
        # Calculate permutation importance
        perm_importance = permutation_importance(
            best_model, X_processed, y,
            n_repeats=10,
            random_state=42,
            n_jobs=-1
        )
        
        # Get feature names after preprocessing (this is approximate)
        feature_names = self.num_features.copy()
        
        for cat_feature in self.cat_features:
            cat_values = X[cat_feature].unique()
            for val in cat_values:
                feature_names.append(f"{cat_feature}_{val}")
        
        # Match length to actual features
        if len(feature_names) > X_processed.shape[1]:
            feature_names = feature_names[:X_processed.shape[1]]
        while len(feature_names) < X_processed.shape[1]:
            feature_names.append(f"feature_{len(feature_names)}")
        
        # Create a DataFrame of importance scores
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': perm_importance.importances_mean
        })
        
        # Sort by importance
        importance_df = importance_df.sort_values('Importance', ascending=False)
        
        # Calculate SHAP values for more accurate feature importance
        # Using a sample of data for speed
        sample_size = min(1000, X.shape[0])
        X_sample = X.sample(sample_size, random_state=42)
        X_sample_processed = preprocessor.transform(X_sample)
        
        # Create explainer
        explainer = shap.DeepExplainer(best_model, X_sample_processed)
        
        # Calculate SHAP values
        shap_values = explainer.shap_values(X_sample_processed)
        
        # Plot SHAP summary
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values[0], 
            X_sample_processed,
            feature_names=feature_names,
            plot_type="bar",
            show=False
        )
        plt.tight_layout()
        plt.savefig('visualizations/feature_importance/shap_summary.png')
        plt.close()
        
        # Save feature importance
        importance_df.to_csv('visualizations/feature_importance/feature_importance.csv', index=False)
        
        # Convert to dictionary for usage in the app
        importance_dict = {row['Feature']: row['Importance'] for _, row in importance_df.head(10).iterrows()}
        joblib.dump(importance_dict, 'models/feature_importance.joblib')
        self.feature_importances = importance_dict
        
        # Print top features
        print("\n🔝 Top 10 features by importance:")
        for i, (feature, importance) in enumerate(importance_dict.items(), 1):
            print(f"   {i}. {feature}: {importance:.4f}")
        
        return importance_df
    
    def plot_confusion_matrix(self, X_test, y_test):
        """Plot confusion matrix for the best model"""
        # Get best model and preprocessor
        best_model = self.models[max(self.metrics, key=lambda k: self.metrics[k]['roc_auc'])]
        preprocessor = self.preprocessing['preprocessor']
        
        # Process data and get predictions
        X_test_processed = preprocessor.transform(X_test)
        y_pred_prob = best_model.predict(X_test_processed).flatten()
        y_pred = (y_pred_prob > 0.5).astype(int)
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Plot
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('visualizations/metrics/confusion_matrix.png')
        plt.close()
        
        # Calculate and print classification report
        report = classification_report(y_test, y_pred)
        print("\n📋 Classification Report:")
        print(report)
        
        # Save report
        with open('visualizations/metrics/classification_report.txt', 'w') as f:
            f.write(report)
    
    def plot_roc_curve(self, X_test, y_test):
        """Plot ROC curve for all models"""
        plt.figure(figsize=(10, 8))
        
        for name, model in self.models.items():
            # Process data and get predictions
            X_test_processed = self.preprocessing['preprocessor'].transform(X_test)
            y_pred_prob = model.predict(X_test_processed).flatten()
            
            # Calculate ROC curve
            fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
            auc = roc_auc_score(y_test, y_pred_prob)
            
            # Plot ROC curve
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')
        
        # Add random classifier line
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves for All Models')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('visualizations/metrics/roc_curves.png')
        plt.close()
    
    def analyze_clinical_thresholds(self, X_test, y_test):
        """Analyze model performance with clinical thresholds"""
        # Get best model and preprocessor
        best_model = self.models[max(self.metrics, key=lambda k: self.metrics[k]['roc_auc'])]
        preprocessor = self.preprocessing['preprocessor']
        
        # Process data and get predictions
        X_test_processed = preprocessor.transform(X_test)
        y_pred_prob = best_model.predict(X_test_processed).flatten()
        
        # Calculate metrics at different thresholds
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        results = []
        
        for threshold in thresholds:
            y_pred = (y_pred_prob >= threshold).astype(int)
            
            results.append({
                'threshold': threshold,
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred)
            })
        
        # Convert to DataFrame
        results_df = pd.DataFrame(results)
        
        # Plot metrics vs threshold
        plt.figure(figsize=(12, 8))
        
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            plt.plot(results_df['threshold'], results_df[metric], marker='o', label=metric)
        
        plt.axvline(x=0.5, color='r', linestyle='--', label='Standard threshold (0.5)')
        
        # Find optimal threshold for F1 score
        optimal_threshold_idx = results_df['f1'].idxmax()
        optimal_threshold = results_df.loc[optimal_threshold_idx, 'threshold']
        
        plt.axvline(x=optimal_threshold, color='g', linestyle='--', 
                   label=f'Optimal threshold ({optimal_threshold:.1f})')
        
        plt.xlabel('Threshold')
        plt.ylabel('Score')
        plt.title('Model Performance at Different Thresholds')
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig('visualizations/metrics/threshold_analysis.png')
        plt.close()
        
        # Save optimal threshold
        joblib.dump(optimal_threshold, 'models/optimal_threshold.joblib')
        
        print(f"\n⚖️ Threshold Analysis:")
        print(f"   Standard threshold (0.5): Accuracy={results_df.loc[4, 'accuracy']:.3f}, "
              f"Precision={results_df.loc[4, 'precision']:.3f}, "
              f"Recall={results_df.loc[4, 'recall']:.3f}, "
              f"F1={results_df.loc[4, 'f1']:.3f}")
        print(f"   Optimal threshold ({optimal_threshold:.1f}): Accuracy={results_df.loc[optimal_threshold_idx, 'accuracy']:.3f}, "
              f"Precision={results_df.loc[optimal_threshold_idx, 'precision']:.3f}, "
              f"Recall={results_df.loc[optimal_threshold_idx, 'recall']:.3f}, "
              f"F1={results_df.loc[optimal_threshold_idx, 'f1']:.3f}")
    
    def train_and_evaluate(self):
        """Main method to train and evaluate the model"""
        print("🚀 Starting Enhanced Diabetes Prediction Model Training")
        print("=" * 70)
        
        # Load and preprocess data
        X_train, X_test, y_train, y_test, X, y = self.load_data()
        
        # Train models
        best_model, preprocessor = self.train_models(X_train, y_train, X_test, y_test)
        
        # Calculate feature importance
        feature_importance = self.calculate_feature_importance(X, y)
        
        # Plot confusion matrix
        self.plot_confusion_matrix(X_test, y_test)
        
        # Plot ROC curve
        self.plot_roc_curve(X_test, y_test)
        
        # Analyze clinical thresholds
        self.analyze_clinical_thresholds(X_test, y_test)
        
        print("\n✅ Model training and evaluation complete!")
        print("=" * 70)
        
        return best_model, preprocessor, feature_importance

if __name__ == "__main__":
    # Create model instance
    model = EnhancedDiabetesModel()
    
    # Train and evaluate
    best_model, preprocessor, feature_importance = model.train_and_evaluate()
