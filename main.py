import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from src.data_preprocessing import DataPreprocessor
from src.models import ModelBuilder
from src.train_evaluate import ModelEvaluator
from src.visualizations import DataVisualizer, TrainingCurvesVisualizer, ROCPRVisualizer, ComparisonVisualizer

def main():
    """Main execution function."""
    print("\n" + "=" * 70)
    print("STUDENT PERFORMANCE PREDICTION SYSTEM (7 FEATURES)")
    print("=" * 70)
    
    # Step 1: Load and preprocess data
    print("\n STEP 1: DATA PREPROCESSING")
    print("-" * 40)
    preprocessor = DataPreprocessor('data/StudentPerformanceFactors.csv')
    X_train, X_test, y_train, y_test = preprocessor.run_pipeline()
    
    # Step 2: Data Visualization
    print("\n STEP 2: DATA VISUALIZATION")
    print("-" * 40)
    visualizer = DataVisualizer(preprocessor.df, preprocessor.label_encoders)
    
    # Plot class distribution
    visualizer.plot_class_distribution()
    
    # Plot correlation heatmap (only numerical features)
    numerical_features = ['Hours_Studied', 'Attendance', 'Sleep_Hours', 
                         'Previous_Scores', 'Tutoring_Sessions', 'Physical_Activity']
    visualizer.plot_correlation_heatmap(numerical_features)
    
    # Step 3: Build Model - ONLY RANDOM FOREST
    print("\n STEP 3: MODEL BUILDING")
    print("-" * 40)
    builder = ModelBuilder()
    
    # Create ONLY Random Forest model
    rf_model = builder.create_random_forest_model(X_train, y_train, optimize=True)
    
    # Save model
    builder.save_models()
    
    # Step 4: Evaluate Model
    print("\n STEP 4: MODEL EVALUATION")
    print("-" * 40)
    evaluator = ModelEvaluator(preprocessor.label_encoders)
    
    # Evaluate ONLY Random Forest
    evaluator.evaluate_model(builder.models['RandomForest'], X_test, y_test, 'RandomForest')
    
    # Step 5: Visualization of Results
    print("\n STEP 5: RESULTS VISUALIZATION")
    print("-" * 40)
    
    # Plot confusion matrix for Random Forest
    visualizer.plot_confusion_matrices(evaluator)
    
    # Plot feature importance for Random Forest
    feature_names = preprocessor.get_feature_names()
    visualizer.plot_feature_importance(builder.models['RandomForest'], 
                                     feature_names, 'RandomForest')
    
    # Step 5a: Learning Curves (Requirement 1)
    print("\n STEP 5a: LEARNING CURVES")
    print("-" * 40)
    curve_visualizer = TrainingCurvesVisualizer()
    curve_visualizer.plot_learning_curves(builder.models['RandomForest'], X_train, y_train)

    # Step 5b: ROC and PR Curves (Requirement 2)
    print("\n STEP 5b: ROC AND PRECISION-RECALL CURVES")
    print("-" * 40)
    roc_pr_visualizer = ROCPRVisualizer(preprocessor.label_encoders)
    roc_pr_visualizer.plot_roc_curves(builder.models['RandomForest'], X_test, y_test)
    roc_pr_visualizer.plot_precision_recall_curves(builder.models['RandomForest'], X_test, y_test)

    # Step 5c: Metrics Comparison Chart (Requirement 4)
    print("\n STEP 5c: METRICS COMPARISON CHART")
    print("-" * 40)
    comparison_visualizer = ComparisonVisualizer()
    comparison_visualizer.plot_metrics_comparison(evaluator)
    
    # Step 6: Save Classification Report
    print("\n STEP 6: SAVING RESULTS")
    print("-" * 40)
    
    with open('results/classification_report.txt', 'w') as f:
        f.write("STUDENT PERFORMANCE PREDICTION - CLASSIFICATION REPORT (7 FEATURES)\n")
        f.write("=" * 60 + "\n\n")
        
        # Only Random Forest results
        for model_name, results in evaluator.results.items():
            f.write(f"\n{model_name} MODEL\n")
            f.write("-" * 40 + "\n")
            f.write(f"Accuracy: {results['accuracy']:.4f}\n")
            f.write(f"Precision (macro): {results['precision_macro']:.4f}\n")
            f.write(f"Recall (macro): {results['recall_macro']:.4f}\n")
            f.write(f"F1-Score (macro): {results['f1_macro']:.4f}\n\n")
            f.write("Classification Report:\n")
            f.write(results['classification_report'])
            f.write("\n" + "=" * 60 + "\n")
    
    print("Results saved to 'results/' directory")
    
    # Step 7: Final Summary
    print("\n" + "=" * 70)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\n Generated Files:")
    print("  - results/class_distribution.png")
    print("  - results/correlation_heatmap.png")
    print("  - results/confusion_matrices.png")
    print("  - results/feature_importance_randomforest.png")
    print("  - results/learning_curves.png")              # NEW
    print("  - results/roc_curves.png")                    # NEW
    print("  - results/precision_recall_curves.png")       # NEW
    print("  - results/metrics_comparison.png")            # NEW
    print("  - results/classification_report.txt")
    print("  - models/randomforest_model.pkl")
    
    print("\n To run the interactive predictor:")
    print("  python interface/app.py")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()