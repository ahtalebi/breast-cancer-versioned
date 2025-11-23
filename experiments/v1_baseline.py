"""
Version 1.0 - Baseline Model
Logistic Regression with all 30 features
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

# REPRODUCIBILITY: Fixed random seed
RANDOM_STATE = 42
VERSION = "v1.0"

np.random.seed(RANDOM_STATE)

def load_data():
    """Load breast cancer dataset"""
    print("📊 Loading Breast Cancer dataset...")
    df = pd.read_csv('data/breast_cancer.csv')
    
    # Features and target
    X = df.drop(['target', 'target_name'], axis=1)
    y = df['target']
    
    print(f"✅ Loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"   Classes: 0=malignant ({(y==0).sum()}), 1=benign ({(y==1).sum()})")
    
    return X, y

def split_data(X, y):
    """Split data with stratification"""
    print("\n✂️ Splitting data (80% train, 20% test)...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=RANDOM_STATE,
        stratify=y  # Maintain class distribution
    )
    
    print(f"  Train: {len(X_train)} samples")
    print(f"  Test:  {len(X_test)} samples")
    
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    """Train Logistic Regression model"""
    print(f"\n🚀 Training {VERSION} - Logistic Regression...")
    
    # Scale features (important for logistic regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Train model
    model = LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=10000  # Ensure convergence
    )
    model.fit(X_train_scaled, y_train)
    
    print("✅ Training complete!")
    
    return model, scaler

def evaluate_model(model, scaler, X, y, dataset_name):
    """Evaluate model performance"""
    # Scale and predict
    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)
    y_proba = model.predict_proba(X_scaled)[:, 1]
    
    # Calculate metrics
    metrics = {
        'accuracy': float(accuracy_score(y, y_pred)),
        'precision': float(precision_score(y, y_pred)),
        'recall': float(recall_score(y, y_pred)),
        'f1_score': float(f1_score(y, y_pred)),
        'roc_auc': float(roc_auc_score(y, y_proba))
    }
    
    print(f"\n📊 {dataset_name} Metrics:")
    print(f"   Accuracy:  {metrics['accuracy']:.4f}")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall:    {metrics['recall']:.4f}")
    print(f"   F1-Score:  {metrics['f1_score']:.4f}")
    print(f"   ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    return metrics, y_pred

def plot_confusion_matrix(y_true, y_pred, version):
    """Create confusion matrix plot"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Malignant', 'Benign'],
                yticklabels=['Malignant', 'Benign'])
    plt.title(f'Confusion Matrix - {version}', fontsize=14, fontweight='bold')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    # Save
    os.makedirs(f'results/{version}', exist_ok=True)
    plt.savefig(f'results/{version}/confusion_matrix.png', dpi=150, bbox_inches='tight')
    print(f"  ✅ Saved confusion matrix plot")
    plt.close()

def save_results(model, scaler, train_metrics, test_metrics, version):
    """Save model and results"""
    print(f"\n💾 Saving {version} artifacts...")
    
    # Create version directories
    os.makedirs(f'models/{version}', exist_ok=True)
    os.makedirs(f'results/{version}', exist_ok=True)
    
    # Save model and scaler
    joblib.dump(model, f'models/{version}/model.pkl')
    joblib.dump(scaler, f'models/{version}/scaler.pkl')
    print(f"  ✅ Saved model to models/{version}/")
    
    # Save results
    results = {
        'version': version,
        'model': 'LogisticRegression',
        'features': 30,
        'random_state': RANDOM_STATE,
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(f'results/{version}/results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  ✅ Saved results to results/{version}/")
    
    return results

def main():
    """Main execution"""
    print("="*70)
    print(f"🎗️  BREAST CANCER PREDICTION - {VERSION}")
    print("="*70)
    
    # Load and split data
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Train model
    model, scaler = train_model(X_train, y_train)
    
    # Evaluate
    train_metrics, _ = evaluate_model(model, scaler, X_train, y_train, "TRAIN")
    test_metrics, y_pred = evaluate_model(model, scaler, X_test, y_test, "TEST")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, VERSION)
    
    # Save everything
    results = save_results(model, scaler, train_metrics, test_metrics, VERSION)
    
    print("\n" + "="*70)
    print(f"✅ {VERSION} COMPLETE!")
    print("="*70)
    print(f"\n🏆 Test Accuracy: {test_metrics['accuracy']:.2%}")
    print(f"📁 Artifacts saved in models/{VERSION}/ and results/{VERSION}/")
    
    return results

if __name__ == "__main__":
    main()
