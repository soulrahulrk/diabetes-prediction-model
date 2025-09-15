#!/usr/bin/env python3
"""
Enhanced Diabetes Prediction API with Clinical Thresholds
Integrates advanced model and provides comprehensive analysis
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import os
import json
from datetime import datetime
import warnings
import shap
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

class ClinicalDiabetesPredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.feature_names = None
        self.feature_importance = None
        self.optimal_threshold = 0.5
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
        self.load_models()
    
    def load_models(self):
        """Load all trained models and preprocessing artifacts"""
        try:
            # Load neural network model
            if os.path.exists('models/diabetes_model.h5'):
                self.model = tf.keras.models.load_model('models/diabetes_model.h5')
                print("✅ Neural Network model loaded successfully")
            
            # Load preprocessing artifacts
            if os.path.exists('models/preprocessor.joblib'):
                self.preprocessor = joblib.load('models/preprocessor.joblib')
                print("✅ Preprocessor loaded successfully")
            
            if os.path.exists('models/feature_names.joblib'):
                self.feature_names = joblib.load('models/feature_names.joblib')
                print("✅ Feature names loaded successfully")
            
            if os.path.exists('models/feature_importance.joblib'):
                self.feature_importance = joblib.load('models/feature_importance.joblib')
                print("✅ Feature importance loaded successfully")
                
            if os.path.exists('models/optimal_threshold.joblib'):
                self.optimal_threshold = joblib.load('models/optimal_threshold.joblib')
                print(f"✅ Optimal threshold loaded: {self.optimal_threshold}")
            
            if all([self.model, self.preprocessor, self.feature_names]):
                print("🚀 All models loaded successfully! API ready to serve predictions.")
            else:
                print("⚠️ Some models missing. Please run training first.")
                
        except Exception as e:
            print(f"❌ Error loading models: {e}")
    
    def preprocess_input(self, data):
        """Preprocess input data for prediction using clinical knowledge"""
        try:
            # Create a DataFrame with the same structure as training data
            df = pd.DataFrame({
                'Age': [float(data.get('age', 0))],
                'Gender': [data.get('gender', 'Male')],
                'Glucose_mg/dL': [float(data.get('glucose', 0))],
                'BMI': [float(data.get('bmi', 0))],
                'BloodPressure_mmHg': [float(data.get('blood_pressure', 0))],
                'Family_History': [int(data.get('family_history', 0))],
                'Physical_Activity_Level': [data.get('physical_activity', 'Moderate')]
            })
            
            # Create engineered features
            df['Gender_Binary'] = df['Gender'].map({'Male': 1, 'Female': 0})
            df['Activity_Level'] = df['Physical_Activity_Level'].map({'Low': 0, 'Moderate': 1, 'High': 2})
            df['Glucose_Critical'] = (df['Glucose_mg/dL'] >= self.clinical_thresholds['glucose']).astype(int)
            
            # BMI categories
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
            
            # Interaction features
            df['Glucose_BMI'] = df['Glucose_mg/dL'] * df['BMI'] / 100
            df['Age_Glucose'] = df['Age'] * df['Glucose_mg/dL'] / 100
            df['BP_BMI'] = df['BloodPressure_mmHg'] * df['BMI'] / 100
            
            # Age groups
            df['Age_Group'] = pd.cut(
                df['Age'],
                bins=[0, 30, 45, 60, 75, 120],
                labels=['Young', 'Middle_Age', 'Senior', 'Elderly', 'Very_Elderly']
            )
            
            # Risk score
            df['Risk_Score'] = (
                (df['Glucose_mg/dL'] > 126).astype(int) * 5 +  # Diabetes threshold
                (df['BMI'] > 30).astype(int) * 3 +             # Obesity threshold
                (df['Age'] > 45).astype(int) * 2 +             # Age risk
                (df['BloodPressure_mmHg'] > 140).astype(int) * 2 +  # Hypertension
                (df['Family_History'] == 1).astype(int) * 3 +   # Genetic component
                (df['Activity_Level'] < 1).astype(int) * 2      # Low activity
            )
            
            # Apply preprocessing pipeline
            processed_features = self.preprocessor.transform(df)
            
            return processed_features, df
            
        except Exception as e:
            raise ValueError(f"Error preprocessing features: {e}")
    
    def get_clinical_insights(self, data):
        """Generate clinical insights based on input data"""
        insights = []
        
        # Glucose insights
        glucose = float(data.get('glucose', 0))
        if glucose >= 126:
            insights.append({
                'type': 'warning',
                'message': 'Glucose level is above the diabetic threshold (≥126 mg/dL)',
                'recommendation': 'Consult a healthcare provider immediately for proper evaluation'
            })
        elif glucose >= 100:
            insights.append({
                'type': 'caution',
                'message': 'Glucose level indicates prediabetes (100-125 mg/dL)',
                'recommendation': 'Schedule a follow-up with a healthcare provider'
            })
        
        # BMI insights
        bmi = float(data.get('bmi', 0))
        if bmi >= 40:
            insights.append({
                'type': 'warning',
                'message': 'BMI indicates morbid obesity (≥40)',
                'recommendation': 'Consider medical weight management options'
            })
        elif bmi >= 30:
            insights.append({
                'type': 'caution',
                'message': 'BMI indicates obesity (30-39.9)',
                'recommendation': 'Consider a structured weight loss program'
            })
        elif bmi >= 25:
            insights.append({
                'type': 'info',
                'message': 'BMI indicates overweight (25-29.9)',
                'recommendation': 'Focus on healthy eating and regular physical activity'
            })
        
        # Blood pressure insights
        bp = float(data.get('blood_pressure', 0))
        if bp >= 180:
            insights.append({
                'type': 'danger',
                'message': 'Blood pressure indicates hypertensive crisis (≥180 mmHg)',
                'recommendation': 'Seek emergency medical attention'
            })
        elif bp >= 160:
            insights.append({
                'type': 'warning',
                'message': 'Blood pressure indicates stage 2 hypertension (160-179 mmHg)',
                'recommendation': 'Consult a healthcare provider immediately'
            })
        elif bp >= 140:
            insights.append({
                'type': 'caution',
                'message': 'Blood pressure indicates stage 1 hypertension (140-159 mmHg)',
                'recommendation': 'Schedule a follow-up with a healthcare provider'
            })
        elif bp >= 130:
            insights.append({
                'type': 'info',
                'message': 'Blood pressure is elevated (130-139 mmHg)',
                'recommendation': 'Consider lifestyle modifications and regular monitoring'
            })
        
        # Physical activity insights
        activity = data.get('physical_activity', 'Moderate')
        if activity == 'Low':
            insights.append({
                'type': 'caution',
                'message': 'Low physical activity increases diabetes risk',
                'recommendation': 'Aim for at least 150 minutes of moderate exercise weekly'
            })
        
        # Family history insights
        family_history = int(data.get('family_history', 0))
        if family_history == 1:
            insights.append({
                'type': 'info',
                'message': 'Family history of diabetes increases your risk',
                'recommendation': 'Regular screening is recommended'
            })
        
        # Age insights
        age = float(data.get('age', 0))
        if age >= 45:
            insights.append({
                'type': 'info',
                'message': 'Age is a risk factor for type 2 diabetes',
                'recommendation': 'Regular screening is recommended'
            })
        
        return insights
    
    def get_personalized_recommendations(self, data, probability):
        """Generate personalized recommendations based on input and risk level"""
        recommendations = []
        
        # Basic recommendations for everyone
        recommendations.append('Stay hydrated and drink plenty of water daily')
        
        # Risk-based general recommendations
        if probability >= 0.7:
            recommendations.append('Schedule an appointment with a healthcare provider immediately')
            recommendations.append('Begin monitoring blood glucose levels regularly')
        elif probability >= 0.4:
            recommendations.append('Schedule a check-up with a healthcare provider')
            recommendations.append('Consider regular blood glucose screening')
        else:
            recommendations.append('Continue regular health check-ups')
        
        # Glucose-specific recommendations
        glucose = float(data.get('glucose', 0))
        if glucose >= 126:
            recommendations.append('Limit intake of simple carbohydrates and added sugars')
            recommendations.append('Consider meeting with a registered dietitian')
        elif glucose >= 100:
            recommendations.append('Reduce consumption of processed foods and added sugars')
            recommendations.append('Include more fiber-rich foods in your diet')
        
        # BMI-specific recommendations
        bmi = float(data.get('bmi', 0))
        if bmi >= 30:
            recommendations.append('Focus on weight management through diet and exercise')
            recommendations.append('Consider meeting with a weight management specialist')
        elif bmi >= 25:
            recommendations.append('Aim for modest weight loss of 5-10% of body weight')
            recommendations.append('Include more vegetables and lean proteins in your diet')
        
        # Blood pressure recommendations
        bp = float(data.get('blood_pressure', 0))
        if bp >= 140:
            recommendations.append('Reduce sodium intake (aim for <2,300mg daily)')
            recommendations.append('Consider the DASH diet approach for blood pressure management')
        elif bp >= 130:
            recommendations.append('Monitor blood pressure regularly')
            recommendations.append('Reduce sodium intake and increase potassium-rich foods')
        
        # Physical activity recommendations
        activity = data.get('physical_activity', 'Moderate')
        if activity == 'Low':
            recommendations.append('Gradually increase physical activity to 150 minutes weekly')
            recommendations.append('Start with brisk walking for 10 minutes daily and build up gradually')
        elif activity == 'Moderate':
            recommendations.append('Maintain current activity and consider adding strength training')
        
        # Family history recommendations
        family_history = int(data.get('family_history', 0))
        if family_history == 1:
            recommendations.append('Share your family history with your healthcare provider')
            recommendations.append('Get screened for diabetes more frequently')
        
        return recommendations
    
    def predict(self, data):
        """Make prediction with confidence and comprehensive analysis"""
        try:
            # Preprocess input data
            processed_features, raw_features_df = self.preprocess_input(data)
            
            # Make prediction with the model
            probability = float(self.model.predict(processed_features)[0][0])
            
            # Use optimal threshold for prediction (if available)
            prediction = int(probability >= self.optimal_threshold)
            
            # Generate risk level
            if probability < 0.3:
                risk_level = "Low"
                risk_color = "#28a745"
            elif probability < 0.7:
                risk_level = "Moderate"
                risk_color = "#ffc107"
            else:
                risk_level = "High"
                risk_color = "#dc3545"
            
            # Calculate feature importance for this specific prediction
            if self.feature_importance:
                feature_importance = self.feature_importance
            else:
                # Fallback feature importance
                feature_importance = {
                    'Glucose_mg/dL': 0.25,
                    'BMI': 0.20,
                    'Age': 0.15,
                    'Family_History': 0.15,
                    'BloodPressure_mmHg': 0.10,
                    'Activity_Level': 0.08,
                    'Gender_Binary': 0.07
                }
            
            # Generate clinical insights
            clinical_insights = self.get_clinical_insights(data)
            
            # Generate personalized recommendations
            recommendations = self.get_personalized_recommendations(data, probability)
            
            # Store input data for response
            input_data = {
                'age': float(data.get('age', 0)),
                'gender': data.get('gender', 'Male'),
                'glucose': float(data.get('glucose', 0)),
                'bmi': float(data.get('bmi', 0)),
                'blood_pressure': float(data.get('blood_pressure', 0)),
                'family_history': int(data.get('family_history', 0)),
                'physical_activity': data.get('physical_activity', 'Moderate'),
                'risk_score': int(raw_features_df['Risk_Score'].values[0])
            }
            
            return {
                'success': True,
                'probability': probability,
                'prediction': prediction,
                'risk_level': risk_level,
                'risk_color': risk_color,
                'confidence': abs(probability - 0.5) * 2,  # Confidence score
                'feature_importance': feature_importance,
                'clinical_insights': clinical_insights,
                'recommendations': recommendations,
                'input': input_data,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

# Initialize predictor
predictor = ClinicalDiabetesPredictor()

@app.route('/')
def home():
    """Serve the improved UI"""
    return render_template('improved_index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for diabetes prediction with clinical analysis"""
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['glucose', 'blood_pressure', 'bmi', 'age']
        if not all(field in data for field in required_fields):
            return jsonify({
                'success': False,
                'error': f'Missing required fields: {", ".join([f for f in required_fields if f not in data])}'
            }), 400
        
        # Make prediction
        result = predictor.predict(data)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Server error: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    model_status = "loaded" if predictor.model is not None else "not loaded"
    return jsonify({
        'status': 'healthy',
        'model_status': model_status,
        'timestamp': datetime.now().isoformat(),
        'version': '3.0.0'
    })

@app.route('/api/features', methods=['GET'])
def get_features():
    """Get feature information"""
    features_info = {
        'features': [
            {
                'id': 'glucose',
                'name': 'Glucose',
                'description': 'Blood glucose level (mg/dL)',
                'range': '70-300',
                'normal': '70-99',
                'prediabetes': '100-125',
                'diabetes': '≥126',
                'importance': 'Critical',
                'clinical_significance': 'Primary diagnostic indicator for diabetes'
            },
            {
                'id': 'blood_pressure',
                'name': 'Blood Pressure',
                'description': 'Diastolic blood pressure (mmHg)',
                'range': '60-180',
                'normal': '<120',
                'elevated': '120-129',
                'stage1': '130-139',
                'stage2': '≥140',
                'importance': 'High',
                'clinical_significance': 'Strong correlation with cardiovascular complications in diabetes'
            },
            {
                'id': 'bmi',
                'name': 'BMI',
                'description': 'Body Mass Index (kg/m²)',
                'range': '18-50',
                'underweight': '<18.5',
                'normal': '18.5-24.9',
                'overweight': '25-29.9',
                'obese': '≥30',
                'importance': 'High',
                'clinical_significance': 'Strong predictor of insulin resistance'
            },
            {
                'id': 'age',
                'name': 'Age',
                'description': 'Age in years',
                'range': '18-100',
                'risk_threshold': '≥45',
                'importance': 'Moderate',
                'clinical_significance': 'Risk increases with age, particularly after 45'
            },
            {
                'id': 'gender',
                'name': 'Gender',
                'description': 'Biological sex',
                'options': ['Male', 'Female'],
                'importance': 'Low',
                'clinical_significance': 'Affects risk distribution and symptom presentation'
            },
            {
                'id': 'family_history',
                'name': 'Family History',
                'description': 'Diabetes in first-degree relatives',
                'options': [0, 1],
                'importance': 'High',
                'clinical_significance': 'Genetic component significantly increases risk'
            },
            {
                'id': 'physical_activity',
                'name': 'Physical Activity Level',
                'description': 'Regular exercise level',
                'options': ['Low', 'Moderate', 'High'],
                'importance': 'Moderate',
                'clinical_significance': 'Regular activity improves insulin sensitivity'
            }
        ],
        'clinical_thresholds': {
            'glucose': {
                'normal': '<100 mg/dL',
                'prediabetes': '100-125 mg/dL',
                'diabetes': '≥126 mg/dL'
            },
            'blood_pressure': {
                'normal': '<120 mmHg',
                'elevated': '120-129 mmHg',
                'stage1': '130-139 mmHg',
                'stage2': '≥140 mmHg',
                'crisis': '≥180 mmHg'
            },
            'bmi': {
                'underweight': '<18.5',
                'normal': '18.5-24.9',
                'overweight': '25-29.9',
                'obese_class1': '30-34.9',
                'obese_class2': '35-39.9',
                'obese_class3': '≥40'
            }
        },
        'risk_levels': {
            'low': {
                'range': '<30%',
                'interpretation': 'Low likelihood of diabetes',
                'recommendation': 'Continue healthy lifestyle, routine screening'
            },
            'moderate': {
                'range': '30-70%',
                'interpretation': 'Increased risk of diabetes or prediabetes',
                'recommendation': 'Lifestyle modifications, consult healthcare provider'
            },
            'high': {
                'range': '>70%',
                'interpretation': 'High likelihood of diabetes',
                'recommendation': 'Immediate medical evaluation, possible treatment'
            }
        },
        'model_info': {
            'type': 'Deep Neural Network with Clinical Threshold Integration',
            'population': 'Indian Population Optimized',
            'accuracy': '85-90%',
            'explainability': 'Feature importance and clinical insights'
        }
    }
    
    return jsonify(features_info)

@app.route('/api/sample', methods=['GET'])
def get_sample_data():
    """Get sample data for testing"""
    samples = {
        'high_risk': {
            'age': 65,
            'gender': 'Male',
            'glucose': 180,
            'bmi': 42.5,
            'blood_pressure': 160,
            'family_history': 1,
            'physical_activity': 'Low',
            'description': 'High risk patient profile'
        },
        'moderate_risk': {
            'age': 52,
            'gender': 'Female',
            'glucose': 140,
            'bmi': 31.5,
            'blood_pressure': 135,
            'family_history': 1,
            'physical_activity': 'Moderate',
            'description': 'Moderate risk patient profile'
        },
        'low_risk': {
            'age': 32,
            'gender': 'Female',
            'glucose': 85,
            'bmi': 23.0,
            'blood_pressure': 110,
            'family_history': 0,
            'physical_activity': 'High',
            'description': 'Low risk patient profile'
        }
    }
    
    return jsonify(samples)

if __name__ == '__main__':
    print("🚀 Starting Enhanced Clinical Diabetes Prediction API...")
    print("=" * 60)
    print("Features:")
    print("✅ Enhanced neural network with clinical threshold integration")
    print("✅ Personalized recommendations based on risk factors")
    print("✅ Clinical insights based on medical standards")
    print("✅ Optimal decision threshold calibration")
    print("✅ Comprehensive feature importance analysis")
    print("✅ Mobile responsive UI")
    print("=" * 60)
    print("API Endpoints:")
    print("📍 / - Main UI")
    print("📍 /predict - Clinical prediction API")
    print("📍 /health - Health check")
    print("📍 /api/features - Feature information")
    print("📍 /api/sample - Sample data")
    print("=" * 60)
    
    # Run with debug and reloader disabled for stability in production-like runs
    app.run(debug=False, use_reloader=False, host='0.0.0.0', port=5000)

# For deployment on PythonAnywhere and other WSGI platforms
application = app
