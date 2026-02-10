# app.py - Flask Backend for Graduation Class Prediction
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os
from datetime import datetime

app = Flask(__name__)
CORS(app)

# ===== LOAD MODEL AND SCALER =====
MODEL_PATH = "RandomForest_best_model.pkl"
SCALER_PATH = "scaler.pkl"

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print(f"✅ Model loaded successfully from {MODEL_PATH}")
    print(f"✅ Scaler loaded successfully from {SCALER_PATH}")
except FileNotFoundError as e:
    print(f"❌ Error: Model or scaler file not found - {e}")
    print("Please ensure you have trained the model and saved it!")
    model = None
    scaler = None

# ===== CLASS MAPPING =====
CLASS_MAPPING = {
    0: "First Class",
    1: "Pass",
    2: "Second Lower Class",
    3: "Second Upper Class"
}

# ===== FEATURE NAMES (Must match training order) =====
FEATURE_NAMES = [
    'Math', 'Physics', 'Chemistry', 'Programming', 'Statistics',
    'Machine_Learning', 'Database', 'Communication', 'Ethics', 'Final_Project',
    'Civil Engineering', 'Computer Science', 'Mechanical Engineering', 'Public Health'
]

# Programs mapping for one-hot encoding
PROGRAMS = ['Business Management', 'Civil Engineering', 'Computer Science', 
            'Mechanical Engineering', 'Public Health']

# ===== HELPER FUNCTIONS =====

def validate_input(data):
    """Validate input data"""
    required_fields = ['Math', 'Physics', 'Chemistry', 'Programming', 'Statistics',
                      'Machine_Learning', 'Database', 'Communication', 'Ethics', 'Final_Project']
    
    missing = [field for field in required_fields if field not in data or data[field] is None]
    if missing:
        return False, f"Missing required fields: {', '.join(missing)}"
    
    # Validate score ranges (0-100)
    for field in required_fields:
        try:
            score = float(data[field])
            if score < 0 or score > 100:
                return False, f"{field} must be between 0 and 100"
        except (ValueError, TypeError):
            return False, f"{field} must be a valid number"
    
    return True, "Valid"

def encode_program(program_name):
    """One-hot encode program"""
    encoded = [0, 0, 0, 0]  # [Civil, Computer, Mechanical, Public Health]
    program_map = {
        'Civil Engineering': 0,
        'Computer Science': 1,
        'Mechanical Engineering': 2,
        'Public Health': 3
    }
    if program_name in program_map:
        encoded[program_map[program_name]] = 1
    return encoded

def prepare_features(data):
    """Prepare features in correct order"""
    features = []
    
    # Academic scores (10 features)
    for field in ['Math', 'Physics', 'Chemistry', 'Programming', 'Statistics',
                  'Machine_Learning', 'Database', 'Communication', 'Ethics', 'Final_Project']:
        features.append(float(data.get(field, 0)))
    
    # Program one-hot encoding (4 features)
    program_encoded = encode_program(data.get('program', ''))
    features.extend(program_encoded)
    
    return np.array(features).reshape(1, -1)

# ===== API ROUTES =====

@app.route('/', methods=['GET'])
def home():
    """Health check endpoint"""
    return jsonify({
        'status': 'online',
        'message': 'Graduation Class Prediction API',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/favicon.ico')
def favicon():
    """Serve favicon to prevent 404 errors"""
    return '', 204  # No content response

@app.route('/api/predict', methods=['POST'])
def predict_single():
    """Single student prediction"""
    try:
        if model is None or scaler is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train and save the model first.'
            }), 500
        
        data = request.json
        
        # Validate input
        is_valid, message = validate_input(data)
        if not is_valid:
            return jsonify({
                'success': False,
                'error': message
            }), 400
        
        # Prepare features
        features = prepare_features(data)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction_encoded = model.predict(features_scaled)[0]
        prediction_label = CLASS_MAPPING[prediction_encoded]
        
        # Get probabilities
        probabilities = model.predict_proba(features_scaled)[0]
        
        # Build response
        response = {
            'success': True,
            'student_name': data.get('name', 'Unknown'),
            'program': data.get('program', 'Unknown'),
            'predicted_class': prediction_label,
            'predicted_class_encoded': int(prediction_encoded),
            'confidence': float(probabilities[prediction_encoded]),
            'probabilities': {
                'First Class': float(probabilities[0]),
                'Pass': float(probabilities[1]),
                'Second Lower Class': float(probabilities[2]),
                'Second Upper Class': float(probabilities[3])
            },
            'scores': {
                'Math': float(data['Math']),
                'Physics': float(data['Physics']),
                'Chemistry': float(data['Chemistry']),
                'Programming': float(data['Programming']),
                'Statistics': float(data['Statistics']),
                'Machine_Learning': float(data['Machine_Learning']),
                'Database': float(data['Database']),
                'Communication': float(data['Communication']),
                'Ethics': float(data['Ethics']),
                'Final_Project': float(data['Final_Project'])
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error in predict_single: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Prediction failed: {str(e)}'
        }), 500

@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    """Batch predictions"""
    try:
        if model is None or scaler is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded'
            }), 500
        
        data = request.json
        students = data.get('students', [])
        
        if not students:
            return jsonify({
                'success': False,
                'error': 'No students provided'
            }), 400
        
        predictions = []
        
        for student in students:
            # Validate
            is_valid, message = validate_input(student)
            if not is_valid:
                predictions.append({
                    'success': False,
                    'name': student.get('name', 'Unknown'),
                    'error': message
                })
                continue
            
            # Prepare and predict
            features = prepare_features(student)
            features_scaled = scaler.transform(features)
            
            pred_encoded = model.predict(features_scaled)[0]
            pred_label = CLASS_MAPPING[pred_encoded]
            proba = model.predict_proba(features_scaled)[0]
            
            predictions.append({
                'success': True,
                'name': student.get('name', 'Unknown'),
                'program': student.get('program', 'Unknown'),
                'predicted_class': pred_label,
                'confidence': float(proba[pred_encoded]),
                'probabilities': {
                    'First Class': float(proba[0]),
                    'Pass': float(proba[1]),
                    'Second Lower Class': float(proba[2]),
                    'Second Upper Class': float(proba[3])
                }
            })
        
        # Calculate summary
        successful = [p for p in predictions if p.get('success', False)]
        summary = {
            'total': len(students),
            'successful': len(successful),
            'failed': len(students) - len(successful),
            'class_distribution': {}
        }
        
        # Count predictions by class
        for class_name in CLASS_MAPPING.values():
            count = sum(1 for p in successful if p['predicted_class'] == class_name)
            summary['class_distribution'][class_name] = count
        
        return jsonify({
            'success': True,
            'predictions': predictions,
            'summary': summary,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        print(f"Error in predict_batch: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Batch prediction failed: {str(e)}'
        }), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded'
        }), 500
    
    info = {
        'success': True,
        'model_type': type(model).__name__,
        'classes': list(CLASS_MAPPING.values()),
        'features': FEATURE_NAMES,
        'n_features': len(FEATURE_NAMES),
        'programs': PROGRAMS
    }
    
    # Add feature importance if available
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_importance = {
            FEATURE_NAMES[i]: float(importances[i]) 
            for i in range(len(FEATURE_NAMES))
        }
        # Sort by importance
        sorted_importance = dict(sorted(feature_importance.items(), 
                                       key=lambda x: x[1], reverse=True))
        info['feature_importance'] = sorted_importance
    
    return jsonify(info)

@app.route('/api/statistics', methods=['GET'])
def statistics():
    """Get prediction statistics (mock data for now)"""
    return jsonify({
        'success': True,
        'statistics': {
            'total_predictions': 1250,
            'first_class': 350,
            'second_upper_class': 420,
            'second_lower_class': 280,
            'pass': 200,
            'average_confidence': 0.87
        }
    })

# ===== ERROR HANDLERS =====

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500

# ===== RUN SERVER =====

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🎓 Graduation Class Prediction API Server")
    print("="*60)
    print(f"Model Status: {'✅ Loaded' if model else '❌ Not Loaded'}")
    print(f"Scaler Status: {'✅ Loaded' if scaler else '❌ Not Loaded'}")
    print("="*60)
    print("\nAvailable Endpoints:")
    print("  GET  /                    - Health check")
    print("  POST /api/predict         - Single prediction")
    print("  POST /api/predict-batch   - Batch predictions")
    print("  GET  /api/model-info      - Model information")
    print("  GET  /api/statistics      - Prediction statistics")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=3000)