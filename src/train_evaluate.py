import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns

class ModelEvaluator:
    def __init__(self, label_encoders):
        """Initialize the evaluator with label encoders."""
        self.label_encoders = label_encoders
        self.results = {}
        
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model and return metrics."""
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision_macro = precision_score(y_test, y_pred, average='macro')
        recall_macro = recall_score(y_test, y_pred, average='macro')
        f1_macro = f1_score(y_test, y_pred, average='macro')
        
        precision_weighted = precision_score(y_test, y_pred, average='weighted')
        recall_weighted = recall_score(y_test, y_pred, average='weighted')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Classification report
        target_names = self.label_encoders['Score_Category'].classes_
        report = classification_report(y_test, y_pred, target_names=target_names)
        
        # Store results
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
            'confusion_matrix': cm,
            'classification_report': report,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        self.results[model_name] = results
        
        # Print results
        print("\n" + "=" * 50)
        print(f"EVALUATION RESULTS - {model_name}")
        print("=" * 50)
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision (macro): {precision_macro:.4f}")
        print(f"Recall (macro): {recall_macro:.4f}")
        print(f"F1-Score (macro): {f1_macro:.4f}")
        print(f"\nClassification Report:")
        print(report)
        
        return results