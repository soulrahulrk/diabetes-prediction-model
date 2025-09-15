import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

# Load models
@st.cache_resource
def load_models():
    model = tf.keras.models.load_model('models/diabetes_model.h5')
    preprocessor = joblib.load('models/preprocessor.joblib')
    feature_names = joblib.load('models/feature_names.joblib')
    try:
        feature_importance = joblib.load('models/feature_importance.joblib')
    except:
        feature_importance = {}
    try:
        optimal_threshold = joblib.load('models/optimal_threshold.joblib')
    except:
        optimal_threshold = 0.5
    
    return {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "feature_importance": feature_importance,
        "optimal_threshold": optimal_threshold
    }

models = load_models()

# Clinical thresholds
clinical_thresholds = {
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

# Title and description
st.title("Enhanced Clinical Diabetes Prediction")
st.markdown("### High-Performance Medical AI for Clinical Decision Support")
st.write("This application predicts diabetes risk with clinical threshold integration.")

# Create input form
st.sidebar.header("Patient Information")

# Basic demographic information
age = st.sidebar.slider("Age", 18, 100, 45)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
gender_binary = 1 if gender == "Male" else 0

# Clinical measurements
glucose = st.sidebar.slider("Glucose (mg/dL)", 70, 250, 120)
blood_pressure = st.sidebar.slider("Blood Pressure (mmHg)", 80, 200, 120)
bmi = st.sidebar.slider("BMI", 15.0, 50.0, 25.0, 0.1)

# Other risk factors
family_history = st.sidebar.selectbox("Family History of Diabetes", ["Yes", "No"])
family_history_binary = 1 if family_history == "Yes" else 0

activity_level = st.sidebar.selectbox("Physical Activity Level", ["Low", "Moderate", "High"])
activity_level_map = {"Low": 0, "Moderate": 1, "High": 2}
activity_level_value = activity_level_map[activity_level]

# Process feature engineering
glucose_critical = 1 if glucose >= clinical_thresholds['glucose'] else 0

# BMI category
if bmi < 18.5:
    bmi_category = "Underweight"
elif bmi < 25:
    bmi_category = "Normal"
elif bmi < 30:
    bmi_category = "Overweight"
elif bmi < 35:
    bmi_category = "Obese"
elif bmi < 40:
    bmi_category = "Severely_Obese"
else:
    bmi_category = "Morbidly_Obese"

# BP category
if blood_pressure < 120:
    bp_category = "Normal"
elif blood_pressure < 130:
    bp_category = "Elevated"
elif blood_pressure < 140:
    bp_category = "Stage1"
elif blood_pressure < 160:
    bp_category = "Stage2"
else:
    bp_category = "Crisis"

# Interaction features
glucose_bmi = glucose * bmi / 100
age_glucose = age * glucose / 100
bp_bmi = blood_pressure * bmi / 100

# Age group
if age < 30:
    age_group = "Young"
elif age < 45:
    age_group = "Middle_Age"
elif age < 60:
    age_group = "Senior"
elif age < 75:
    age_group = "Elderly"
else:
    age_group = "Very_Elderly"

# Risk score
risk_score = (
    glucose_critical * 5 +
    (bmi > 30) * 3 +
    (age > 45) * 2 +
    (blood_pressure > 140) * 2 +
    family_history_binary * 3 +
    (activity_level_value < 1) * 2
)

# Create input dataframe
input_data = {
    "Age": [age],
    "Gender_Binary": [gender_binary],
    "Glucose_mg/dL": [glucose],
    "BloodPressure_mmHg": [blood_pressure],
    "BMI": [bmi],
    "Family_History": [family_history_binary],
    "Physical_Activity_Level": [activity_level],
    "Activity_Level": [activity_level_value],
    "Glucose_Critical": [glucose_critical],
    "BMI_Category": [bmi_category],
    "BP_Category": [bp_category],
    "Glucose_BMI": [glucose_bmi],
    "Age_Glucose": [age_glucose],
    "BP_BMI": [bp_bmi],
    "Age_Group": [age_group],
    "Risk_Score": [risk_score]
}

# Make prediction when button is pressed
if st.sidebar.button("Predict Diabetes Risk"):
    with st.spinner("Calculating diabetes risk..."):
        # Prepare input data
        input_df = pd.DataFrame(input_data)
        
        # Preprocess the input data
        input_processed = models["preprocessor"].transform(input_df)
        
        # Make prediction
        prediction_prob = models["model"].predict(input_processed)[0][0]
        prediction = 1 if prediction_prob >= models["optimal_threshold"] else 0
        
        # Display results
        st.header("Prediction Results")
        
        if prediction == 1:
            st.error(f"**High Risk of Diabetes (Probability: {prediction_prob:.1%})**")
        else:
            st.success(f"**Low Risk of Diabetes (Probability: {prediction_prob:.1%})**")
        
        # Display risk indicators
        st.subheader("Risk Indicators")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Glucose Level", f"{glucose} mg/dL", 
                     f"{glucose - clinical_thresholds['glucose']} from threshold")
            st.metric("BMI", f"{bmi:.1f}", bmi_category)
            st.metric("Activity Level", activity_level)
        
        with col2:
            st.metric("Blood Pressure", f"{blood_pressure} mmHg", bp_category)
            st.metric("Age", f"{age} years", age_group)
            st.metric("Risk Score", f"{risk_score}/17")
        
        # Feature importance
        st.subheader("Contributing Factors")
        
        if models["feature_importance"]:
            importance_df = pd.DataFrame({
                "Feature": list(models["feature_importance"].keys()),
                "Importance": list(models["feature_importance"].values())
            }).sort_values("Importance", ascending=False)
            
            st.bar_chart(importance_df.set_index("Feature"))
        else:
            st.write("Feature importance information not available.")

        # Clinical recommendations
        st.subheader("Clinical Recommendations")
        
        if glucose >= clinical_thresholds['glucose']:
            st.warning("📈 **High Glucose Level**: Glucose is above clinical threshold (126 mg/dL). Consider consulting with a healthcare provider.")
        
        if bmi >= clinical_thresholds['bmi']['overweight']:
            bmi_advice = ""
            if bmi >= clinical_thresholds['bmi']['severely_obese']:
                bmi_advice = "Consider consulting with a healthcare provider for a weight management program."
            elif bmi >= clinical_thresholds['bmi']['obese']:
                bmi_advice = "Consider lifestyle changes to reduce BMI through diet and exercise."
            else:
                bmi_advice = "Consider moderate lifestyle adjustments to maintain a healthier weight."
                
            st.warning(f"⚖️ **Elevated BMI**: {bmi_advice}")
        
        if blood_pressure >= clinical_thresholds['blood_pressure']['elevated']:
            bp_advice = ""
            if blood_pressure >= clinical_thresholds['blood_pressure']['stage2']:
                bp_advice = "Immediate medical consultation recommended."
            elif blood_pressure >= clinical_thresholds['blood_pressure']['stage1']:
                bp_advice = "Consider consulting with a healthcare provider."
            else:
                bp_advice = "Monitor regularly and consider lifestyle adjustments."
                
            st.warning(f"❤️ **Elevated Blood Pressure**: {bp_advice}")
        
        if activity_level == "Low":
            st.info("🏃‍♂️ **Physical Activity**: Increasing physical activity may help reduce diabetes risk.")
        
        if family_history == "Yes":
            st.info("👪 **Family History**: Having family history of diabetes increases risk. Regular screening is recommended.")
            
else:
    st.info("👈 Fill in the patient information and click 'Predict Diabetes Risk' to get prediction results.")

# Display model information
st.sidebar.markdown("---")
st.sidebar.markdown("### Model Information")
st.sidebar.info("""
- **Model**: Enhanced Clinical Neural Network
- **Accuracy**: 98.58%
- **Precision**: 99.15%
- **Recall**: 99.08%
""")
