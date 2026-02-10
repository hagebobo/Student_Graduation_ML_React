# train_model.py - Train and Save Graduation Class Prediction Model
"""
This script trains a Random Forest model for graduation class prediction
and saves it for deployment.

Run this script first to generate:
- RandomForest_best_model.pkl
- scaler.pkl
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🎓 GRADUATION CLASS PREDICTION MODEL TRAINING")
print("="*70)

# ===== STEP 1: LOAD DATA =====
print("\n[1/7] Loading dataset...")
df = pd.read_csv('graduation_all_values_with_missing.csv')
print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ===== STEP 2: DATA PREPROCESSING =====
print("\n[2/7] Preprocessing data...")

# Drop unnecessary columns
df_clean = df.drop(columns=['student_id', 'avg_score'], errors='ignore')

# Handle missing values - fill with median
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if df_clean[col].isnull().any():
        median_val = df_clean[col].median()
        df_clean[col].fillna(median_val, inplace=True)
        print(f"  - Filled missing values in {col} with median: {median_val:.2f}")

# One-hot encode 'program' column
df_encoded = pd.get_dummies(df_clean, columns=['program'], drop_first=True)
print(f"✅ One-hot encoding completed. New shape: {df_encoded.shape}")

# ===== STEP 3: PREPARE FEATURES AND TARGET =====
print("\n[3/7] Preparing features and target...")

# Separate features and target
X = df_encoded.drop(columns=['class_label'])
y = df_encoded['class_label']

# Encode target labels
from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print(f"✅ Features shape: {X.shape}")
print(f"✅ Target shape: {y_encoded.shape}")
print(f"✅ Classes: {label_encoder.classes_}")

# ===== STEP 4: TRAIN-TEST SPLIT =====
print("\n[4/7] Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"✅ Training set: {X_train.shape[0]} samples")
print(f"✅ Testing set: {X_test.shape[0]} samples")

# ===== STEP 5: FEATURE SCALING =====
print("\n[5/7] Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Features scaled using StandardScaler")

# ===== STEP 6: MODEL TRAINING WITH HYPERPARAMETER TUNING =====
print("\n[6/7] Training models with hyperparameter tuning...")
print("This may take a few minutes...")

# Define models and their hyperparameters
models = {
    "RandomForest": RandomForestClassifier(random_state=42),
    "ANN": MLPClassifier(max_iter=2000, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier()
}

param_grids = {
    "RandomForest": {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5]
    },
    "ANN": {
        "hidden_layer_sizes": [(50,), (100,), (100, 50)],
        "activation": ["relu", "tanh"],
        "alpha": [0.0001, 0.001]
    },
    "SVM": {
        "C": [0.1, 1, 10],
        "kernel": ["rbf", "linear"]
    },
    "KNN": {
        "n_neighbors": [3, 5, 7],
        "weights": ["uniform", "distance"]
    }
}

# Train and evaluate all models
results = []
best_model = None
best_model_name = None
best_cv_acc = 0

for name, model in models.items():
    print(f"\n  Training {name}...")
    
    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )
    
    grid.fit(X_train_scaled, y_train)
    
    # Best model from grid search
    tuned_model = grid.best_estimator_
    
    # Evaluate on test set
    y_pred = tuned_model.predict(X_test_scaled)
    test_acc = accuracy_score(y_test, y_pred)
    cv_acc = grid.best_score_
    
    print(f"    Best Params: {grid.best_params_}")
    print(f"    CV Accuracy: {cv_acc:.4f}")
    print(f"    Test Accuracy: {test_acc:.4f}")
    
    results.append({
        'Model': name,
        'CV_Accuracy': cv_acc,
        'Test_Accuracy': test_acc,
        'Best_Params': grid.best_params_
    })
    
    # Track best model
    if cv_acc > best_cv_acc:
        best_cv_acc = cv_acc
        best_model = tuned_model
        best_model_name = name

# ===== RESULTS SUMMARY =====
print("\n" + "="*70)
print("📊 MODEL COMPARISON RESULTS")
print("="*70)
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

print(f"\n🏆 Best Model: {best_model_name}")
print(f"   CV Accuracy: {best_cv_acc:.4f}")

# ===== DETAILED EVALUATION OF BEST MODEL =====
print("\n" + "="*70)
print(f"📈 DETAILED EVALUATION OF {best_model_name}")
print("="*70)

y_pred_best = best_model.predict(X_test_scaled)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, 
                          target_names=label_encoder.classes_))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred_best)
print(cm)

# Feature Importance (if available)
if hasattr(best_model, 'feature_importances_'):
    print("\n" + "="*70)
    print("🎯 FEATURE IMPORTANCE (Top 10)")
    print("="*70)
    
    importances = best_model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    print(importance_df.head(10).to_string(index=False))

# ===== STEP 7: SAVE MODEL AND SCALER =====
print("\n[7/7] Saving model and scaler...")

# Save model
model_filename = f"{best_model_name}_best_model.pkl"
joblib.dump(best_model, model_filename)
print(f"✅ Model saved as: {model_filename}")

# Save scaler
scaler_filename = "scaler.pkl"
joblib.dump(scaler, scaler_filename)
print(f"✅ Scaler saved as: {scaler_filename}")

# Save label encoder
label_encoder_filename = "label_encoder.pkl"
joblib.dump(label_encoder, label_encoder_filename)
print(f"✅ Label encoder saved as: {label_encoder_filename}")

# Save feature names
feature_names_filename = "feature_names.pkl"
joblib.dump(list(X.columns), feature_names_filename)
print(f"✅ Feature names saved as: {feature_names_filename}")

# ===== TEST PREDICTIONS =====
print("\n" + "="*70)
print("🧪 TEST PREDICTIONS ON SAMPLE DATA")
print("="*70)

# Class mapping
class_map = {
    0: "First Class",
    1: "Pass",
    2: "Second Lower Class",
    3: "Second Upper Class"
}

# Sample test data
test_samples = pd.DataFrame([
    {
        'Math': 78, 'Physics': 82, 'Chemistry': 75, 'Programming': 88, 'Statistics': 80,
        'Machine_Learning': 85, 'Database': 79, 'Communication': 90, 'Ethics': 70, 
        'Final_Project': 92, 'program_Civil Engineering': 0, 'program_Computer Science': 1,
        'program_Mechanical Engineering': 0, 'program_Public Health': 0
    },
    {
        'Math': 55, 'Physics': 58, 'Chemistry': 52, 'Programming': 60, 'Statistics': 57,
        'Machine_Learning': 54, 'Database': 59, 'Communication': 61, 'Ethics': 56, 
        'Final_Project': 58, 'program_Civil Engineering': 1, 'program_Computer Science': 0,
        'program_Mechanical Engineering': 0, 'program_Public Health': 0
    }
])

# Ensure test samples have same columns as training data
for col in X.columns:
    if col not in test_samples.columns:
        test_samples[col] = 0

test_samples = test_samples[X.columns]  # Reorder columns

# Make predictions
test_scaled = scaler.transform(test_samples)
predictions = best_model.predict(test_scaled)
probabilities = best_model.predict_proba(test_scaled)

print("\nSample 1 (High Scores):")
print(f"  Predicted Class: {class_map[predictions[0]]}")
print(f"  Confidence: {probabilities[0][predictions[0]]:.2%}")

print("\nSample 2 (Low Scores):")
print(f"  Predicted Class: {class_map[predictions[1]]}")
print(f"  Confidence: {probabilities[1][predictions[1]]:.2%}")

print("\n" + "="*70)
print("✅ TRAINING COMPLETE!")
print("="*70)
print("\nNext Steps:")
print("1. Run 'python graduation_app.py' to start the Flask API")
print("2. Use the React frontend to make predictions")
print("3. Test the API with curl or Postman")
print("="*70 + "\n")
