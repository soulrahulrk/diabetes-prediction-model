# Deployment Guide

This document provides detailed instructions for deploying the Enhanced Clinical Diabetes Prediction Model to various cloud platforms.

## GitHub Deployment

### Prerequisites
- GitHub account
- Git installed on your system

### Steps

1. **Create a new repository on GitHub**
   - Go to [GitHub](https://github.com/new)
   - Repository name: `diabetes-prediction-model`
   - Set to Public or Private as desired
   - Click "Create repository"

2. **Push your code to GitHub**

```bash
# Initialize Git (if not already done)
git init

# Add all files to the repository
git add .

# Commit the changes
git commit -m "Initial commit: Enhanced Clinical Diabetes Prediction Model"

# Add the remote repository URL
git remote add origin https://github.com/soulrahulrk/diabetes-prediction-model.git

# Push to GitHub
git push -u origin main
```

3. **Verify your repository**
   - Visit https://github.com/soulrahulrk/diabetes-prediction-model
   - Ensure all files are correctly uploaded

## Render.com Deployment

### Prerequisites
- GitHub repository with your project
- Render.com account

### Steps

1. **Sign up for Render.com**
   - Go to [Render.com](https://render.com/) and sign up

2. **Create a new Web Service**
   - Click "New +" and select "Web Service"
   - Connect to your GitHub repository
   - Configure your service:
     - Name: `diabetes-prediction`
     - Runtime: Python
     - Build Command: `pip install -r requirements.txt`
     - Start Command: `gunicorn improved_app:app`
   - Choose the free plan
   - Click "Create Web Service"

3. **Access your deployed app**
   - Render will provide a URL for your application
   - Example: https://diabetes-prediction.onrender.com

## PythonAnywhere Deployment

### Prerequisites
- PythonAnywhere account

### Steps

1. **Sign up for PythonAnywhere**
   - Go to [PythonAnywhere.com](https://www.pythonanywhere.com/) and sign up

2. **Upload your project files**
   - Create a ZIP archive of your project
   - Upload it to PythonAnywhere
   - Extract the files

3. **Set up a virtual environment**
   ```bash
   mkvirtualenv --python=python3.10 diabetes_env
   cd diabetes_app
   pip install -r requirements.txt
   ```

4. **Configure a web app**
   - Go to the Web tab
   - Add a new web app
   - Choose "Manual configuration" and Python 3.10
   - Set the path to your app

5. **Configure the WSGI file**
   - Edit the WSGI file to import your app
   - Ensure it points to the correct directory

6. **Reload your web app**

## Hugging Face Spaces Deployment

### Prerequisites
- Hugging Face account

### Steps

1. **Sign up for Hugging Face**
   - Go to [Hugging Face](https://huggingface.co/) and create an account

2. **Create a new Space**
   - Go to https://huggingface.co/spaces
   - Click "Create new Space"
   - Configure your Space:
     - Name: `diabetes-prediction-app`
     - License: Choose appropriate license
     - SDK: Streamlit
     - Hardware: CPU

3. **Upload your files**
   - Upload app_streamlit.py (rename to app.py)
   - Upload requirements.txt
   - Upload models/ directory
   - Upload README.md

4. **Access your app**
   - Hugging Face will build and deploy your app
   - Access it at https://huggingface.co/spaces/yourusername/diabetes-prediction-app

## Google Cloud Run Deployment

### Prerequisites
- Google Cloud account
- Google Cloud SDK installed

### Steps

1. **Sign up for Google Cloud**
   - Go to [Google Cloud](https://cloud.google.com/)

2. **Install Google Cloud SDK**
   - Download from https://cloud.google.com/sdk/docs/install

3. **Authenticate with Google Cloud**
   ```bash
   gcloud auth login
   ```

4. **Create a new project**
   ```bash
   gcloud projects create diabetes-prediction-app
   gcloud config set project diabetes-prediction-app
   ```

5. **Enable Cloud Run API**
   ```bash
   gcloud services enable run.googleapis.com
   ```

6. **Build and deploy your container**
   ```bash
   gcloud builds submit --tag gcr.io/diabetes-prediction-app/diabetes-app
   gcloud run deploy diabetes-app --image gcr.io/diabetes-prediction-app/diabetes-app --platform managed --region us-central1 --allow-unauthenticated
   ```

7. **Access your app**
   - Google will provide a URL for your deployed application
