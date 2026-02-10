# 🎓 Graduation Class Prediction Model - Deployment Guide

Complete guide to deploy your graduation class prediction machine learning model with Flask backend and React frontend.

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Project Structure](#project-structure)
4. [Step 1: Train the Model](#step-1-train-the-model)
5. [Step 2: Setup Backend (Flask)](#step-2-setup-backend-flask)
6. [Step 3: Setup Frontend (React)](#step-3-setup-frontend-react)
7. [Step 4: Testing](#step-4-testing)
8. [API Documentation](#api-documentation)
9. [Troubleshooting](#troubleshooting)
10. [Production Deployment](#production-deployment)

---

## Overview

This system predicts graduation class (First Class, Second Upper, Second Lower, Pass) based on:
- **Academic Scores**: Math, Physics, Chemistry, Programming, Statistics, Machine Learning, Database, Communication, Ethics, Final Project
- **Program**: Business Management, Civil Engineering, Computer Science, Mechanical Engineering, Public Health

**Model**: Random Forest Classifier (trained with GridSearchCV for hyperparameter tuning)

---

## Prerequisites

### Software Requirements
- **Python 3.8+**
- **Node.js 14+** and **npm**
- **pip** (Python package manager)

### Python Libraries
```bash
pip install pandas numpy scikit-learn joblib flask flask-cors
```

### React Dependencies
```bash
npm install axios
```

---

## Project Structure

```
graduation-prediction/
│
├── backend/
│   ├── graduation_app.py          # Flask API server
│   ├── train_model.py              # Model training script
│   ├── graduation_all_values_with_missing.csv  # Training data
│   ├── RandomForest_best_model.pkl # Saved model (generated)
│   ├── scaler.pkl                  # Saved scaler (generated)
│   ├── label_encoder.pkl           # Saved encoder (generated)
│   └── requirements.txt            # Python dependencies
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── GraduationPrediction.jsx
│   │   │   └── GraduationPrediction.css
│   │   └── services/
│   │       └── api.js
│   └── package.json
│
└── README.md
```

---

## Step 1: Train the Model

### 1.1 Prepare Your Data

Ensure you have `graduation_all_values_with_missing.csv` with columns:
```
student_id, program, avg_score, class_label, Math, Physics, Chemistry, 
Programming, Statistics, Machine_Learning, Database, Communication, 
Ethics, Final_Project
```

### 1.2 Run Training Script

```bash
cd backend
python train_model.py
```

**This will generate:**
- `RandomForest_best_model.pkl` - The trained model
- `scaler.pkl` - Feature scaler
- `label_encoder.pkl` - Label encoder
- `feature_names.pkl` - Feature names

**Expected Output:**
```
====================================================================
🎓 GRADUATION CLASS PREDICTION MODEL TRAINING
====================================================================

[1/7] Loading dataset...
✅ Dataset loaded: 10000 rows, 14 columns

[2/7] Preprocessing data...
  - Filled missing values in Math with median: 65.50
  - Filled missing values in Physics with median: 68.20
  ...

[3/7] Preparing features and target...
✅ Features shape: (10000, 14)
✅ Target shape: (10000,)
✅ Classes: ['First Class' 'Pass' 'Second Lower Class' 'Second Upper Class']

[4/7] Splitting data...
✅ Training set: 8000 samples
✅ Testing set: 2000 samples

[5/7] Scaling features...
✅ Features scaled using StandardScaler

[6/7] Training models with hyperparameter tuning...
This may take a few minutes...

  Training RandomForest...
    Best Params: {'max_depth': 20, 'min_samples_split': 2, 'n_estimators': 200}
    CV Accuracy: 0.9625
    Test Accuracy: 0.9650

====================================================================
📊 MODEL COMPARISON RESULTS
====================================================================
         Model  CV_Accuracy  Test_Accuracy
 RandomForest       0.9625         0.9650
          ANN       0.9250         0.9200
          SVM       0.9100         0.9050
          KNN       0.8850         0.8800

🏆 Best Model: RandomForest
   CV Accuracy: 0.9625

[7/7] Saving model and scaler...
✅ Model saved as: RandomForest_best_model.pkl
✅ Scaler saved as: scaler.pkl
✅ Label encoder saved as: label_encoder.pkl
✅ Feature names saved as: feature_names.pkl

✅ TRAINING COMPLETE!
```

---

## Step 2: Setup Backend (Flask)

### 2.1 Install Dependencies

```bash
cd backend
pip install flask flask-cors joblib scikit-learn pandas numpy
```

Or use requirements.txt:

```bash
# Create requirements.txt
cat > requirements.txt << EOL
flask==3.0.0
flask-cors==4.0.0
joblib==1.3.2
scikit-learn==1.3.2
pandas==2.1.3
numpy==1.26.2
EOL

# Install
pip install -r requirements.txt
```

### 2.2 Start Flask Server

```bash
python graduation_app.py
```

**Expected Output:**
```
====================================================================
🎓 Graduation Class Prediction API Server
====================================================================
Model Status: ✅ Loaded
Scaler Status: ✅ Loaded
====================================================================

Available Endpoints:
  GET  /                    - Health check
  POST /api/predict         - Single prediction
  POST /api/predict-batch   - Batch predictions
  GET  /api/model-info      - Model information
  GET  /api/statistics      - Prediction statistics
====================================================================

 * Running on http://0.0.0.0:5000
```

### 2.3 Test Backend

Open browser: `http://localhost:5000`

You should see:
```json
{
  "status": "online",
  "message": "Graduation Class Prediction API",
  "model_loaded": true,
  "timestamp": "2025-01-18T10:30:00"
}
```

---

## Step 3: Setup Frontend (React)

### 3.1 Create React App (if new project)

```bash
npx create-react-app graduation-frontend
cd graduation-frontend
npm install axios
```

### 3.2 Add Component Files

Copy the following files to your React project:

```
src/
├── components/
│   ├── GraduationPrediction.jsx
│   └── GraduationPrediction.css
```

### 3.3 Update App.js

```javascript
// src/App.js
import React from 'react';
import GraduationPrediction from './components/GraduationPrediction';
import './App.css';

function App() {
  return (
    <div className="App">
      <GraduationPrediction />
    </div>
  );
}

export default App;
```

### 3.4 Update Package.json (Add Proxy)

```json
{
  "name": "graduation-frontend",
  "version": "0.1.0",
  "private": true,
  "proxy": "http://localhost:5000",
  "dependencies": {
    "react": "^18.2.0",
    "react-dom": "^18.2.0",
    "axios": "^1.6.0"
  }
}
```

### 3.5 Start React App

```bash
npm start
```

App will open at `http://localhost:3000`

---

## Step 4: Testing

### 4.1 Test with Sample Data

**Sample Student 1 (Expected: First Class)**
```
Name: John Doe
Program: Computer Science
Math: 85
Physics: 88
Chemistry: 82
Programming: 90
Statistics: 87
Machine Learning: 89
Database: 86
Communication: 84
Ethics: 85
Final Project: 92
```

**Sample Student 2 (Expected: Second Lower Class)**
```
Name: Jane Smith
Program: Civil Engineering
Math: 55
Physics: 58
Chemistry: 52
Programming: 60
Statistics: 57
Machine Learning: 54
Database: 59
Communication: 61
Ethics: 56
Final Project: 58
```

### 4.2 Test API with curl

```bash
# Single Prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "name": "John Doe",
    "program": "Computer Science",
    "Math": 85,
    "Physics": 88,
    "Chemistry": 82,
    "Programming": 90,
    "Statistics": 87,
    "Machine_Learning": 89,
    "Database": 86,
    "Communication": 84,
    "Ethics": 85,
    "Final_Project": 92
  }'
```

**Expected Response:**
```json
{
  "success": true,
  "student_name": "John Doe",
  "program": "Computer Science",
  "predicted_class": "First Class",
  "confidence": 0.985,
  "probabilities": {
    "First Class": 0.985,
    "Pass": 0.005,
    "Second Lower Class": 0.005,
    "Second Upper Class": 0.005
  }
}
```

---

## API Documentation

### Endpoints

#### 1. Health Check
```
GET /
```
Response:
```json
{
  "status": "online",
  "message": "Graduation Class Prediction API",
  "model_loaded": true,
  "timestamp": "2025-01-18T10:30:00"
}
```

#### 2. Single Prediction
```
POST /api/predict
```
Request Body:
```json
{
  "name": "John Doe",
  "program": "Computer Science",
  "Math": 85,
  "Physics": 88,
  "Chemistry": 82,
  "Programming": 90,
  "Statistics": 87,
  "Machine_Learning": 89,
  "Database": 86,
  "Communication": 84,
  "Ethics": 85,
  "Final_Project": 92
}
```

#### 3. Batch Predictions
```
POST /api/predict-batch
```
Request Body:
```json
{
  "students": [
    {
      "name": "Student 1",
      "program": "Computer Science",
      "Math": 85,
      ...
    },
    {
      "name": "Student 2",
      "program": "Civil Engineering",
      "Math": 65,
      ...
    }
  ]
}
```

#### 4. Model Information
```
GET /api/model-info
```
Response includes model type, features, classes, and feature importance.

---

## Troubleshooting

### Problem: Model file not found

**Error:** `FileNotFoundError: RandomForest_best_model.pkl`

**Solution:**
```bash
cd backend
python train_model.py
```

### Problem: CORS Error

**Error:** `Access to XMLHttpRequest has been blocked by CORS policy`

**Solution:** Ensure Flask app has:
```python
from flask_cors import CORS
CORS(app)
```

### Problem: Port already in use

**Error:** `Address already in use`

**Solution:**
```bash
# Find process using port 5000
lsof -i :5000

# Kill process
kill -9 <PID>
```

### Problem: Low prediction accuracy

**Solution:**
1. Check if data is preprocessed correctly
2. Verify feature scaling
3. Retrain with more data
4. Tune hyperparameters

---

## Production Deployment

### Backend (Flask)

**Option 1: Gunicorn**
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 graduation_app:app
```

**Option 2: Docker**
```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "graduation_app.py"]
```

### Frontend (React)

```bash
# Build for production
npm run build

# Serve with nginx or deploy to:
# - Vercel
# - Netlify
# - AWS S3 + CloudFront
```

### Cloud Platforms

- **Heroku**: Easy deployment for Flask
- **AWS Elastic Beanstalk**: Scalable deployment
- **Google Cloud Run**: Serverless containers
- **Azure App Service**: Windows/Linux hosting

---

## Additional Features

### To Add:
1. **Authentication**: User login/registration
2. **Database**: Store predictions in PostgreSQL/MongoDB
3. **Batch Upload**: CSV file upload for bulk predictions
4. **Analytics Dashboard**: View prediction statistics
5. **Export Results**: Download predictions as PDF/Excel
6. **Email Notifications**: Send results via email

---

## Support

For issues or questions:
- Check logs in Flask console
- Verify all dependencies are installed
- Ensure model files exist in backend directory
- Test API endpoints with Postman/curl

---

## License

MIT License - Feel free to use and modify

---

**Happy Predicting! 🎓**
