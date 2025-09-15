# 🚀 How to Run the Diabetes Detection System

## ⚡ Quick Start (Easiest Way)

### 1. One-Click Launch
```bash
python run.py
```
This will display a menu with options to:
- Train the enhanced model with new dataset
- Run the improved application
- Exit

---

## 🛠️ Manual Setup (Step by Step)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Check What's Available
- **Improved App**: `python improved_app.py` (Clinical interface with enhanced model)
- **Train Enhanced Model**: `python train_enhanced_model.py` (Train enhanced model with clinical thresholds)

### 3. Run the Main App
```bash
python improved_app.py
```
Then open: http://localhost:5000

---

## 📊 What Each Component Does

### Main Web App (`enhanced_app.py`)
- Bilingual diabetes prediction interface (Hindi/English)
- Real-time neural network predictions
- Mobile-friendly design
- API endpoint: POST /predict

### Model Training (`train_enhanced_model.py`)
- Trains the enhanced clinical diabetes model
- Generates comprehensive performance reports
- Creates visualizations and saves models
- Run this first if you want to retrain the model

---

## 🔧 Troubleshooting

### Yellow Lines in VS Code
These are just import warnings - the code runs fine. To fix:
1. Make sure TensorFlow is installed: `pip install tensorflow`
2. Restart VS Code
3. Or ignore them - they don't affect functionality

### If Web App Won't Start
1. Check if port 5000 is free
2. Make sure all dependencies are installed
3. Try running: `python -m pip install --upgrade flask tensorflow`

### If Models Don't Load
1. Run training first: `python train_enhanced_model.py`
2. Check if `models/` folder exists
3. Make sure you have enough disk space (2GB+)

---

## 🎯 Expected Files After Running

After training, you should have:
- `models/diabetes_model.h5` - Enhanced neural network model
- `models/preprocessor.joblib` - Data preprocessing pipeline
- `models/feature_names.joblib` - Feature information
- `models/optimal_threshold.joblib` - Optimal decision threshold

---

## 💡 Tips

1. **First Run**: Use `python run.py` for automatic setup
2. **Development**: Use `python improved_app.py` to start just the web app
3. **Research**: Use `python train_enhanced_model.py` to train the model

The system is designed to work out of the box with minimal setup!
