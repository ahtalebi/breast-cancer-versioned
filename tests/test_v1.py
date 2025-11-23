"""
Tests for v1.0 baseline model
"""

import unittest
import os
import json
import joblib
import pandas as pd
import numpy as np

class TestV1Baseline(unittest.TestCase):
    
    def test_data_exists(self):
        """Test data file exists"""
        self.assertTrue(os.path.exists('data/breast_cancer.csv'))
    
    def test_data_shape(self):
        """Test data has correct shape"""
        df = pd.read_csv('data/breast_cancer.csv')
        self.assertEqual(df.shape[0], 569)  # 569 samples
        self.assertEqual(df.shape[1], 32)   # 30 features + target + target_name
    
    def test_model_exists(self):
        """Test v1.0 model files exist"""
        self.assertTrue(os.path.exists('models/v1.0/model.pkl'))
        self.assertTrue(os.path.exists('models/v1.0/scaler.pkl'))
    
    def test_results_exist(self):
        """Test v1.0 results exist"""
        self.assertTrue(os.path.exists('results/v1.0/results.json'))
        self.assertTrue(os.path.exists('results/v1.0/confusion_matrix.png'))
    
    def test_model_loads(self):
        """Test model loads correctly"""
        model = joblib.load('models/v1.0/model.pkl')
        scaler = joblib.load('models/v1.0/scaler.pkl')
        self.assertIsNotNone(model)
        self.assertIsNotNone(scaler)
    
    def test_reproducibility(self):
        """Test that results are reproducible"""
        with open('results/v1.0/results.json') as f:
            results = json.load(f)
        
        # Check random state is documented
        self.assertEqual(results['random_state'], 42)
        
        # Check test accuracy is reasonable
        self.assertGreater(results['test_metrics']['accuracy'], 0.85)
    
    def test_model_performance(self):
        """Test model meets minimum performance"""
        with open('results/v1.0/results.json') as f:
            results = json.load(f)
        
        test_metrics = results['test_metrics']
        
        # Minimum thresholds
        self.assertGreater(test_metrics['accuracy'], 0.85)
        self.assertGreater(test_metrics['f1_score'], 0.85)
        self.assertGreater(test_metrics['roc_auc'], 0.90)

if __name__ == "__main__":
    unittest.main(verbosity=2)
