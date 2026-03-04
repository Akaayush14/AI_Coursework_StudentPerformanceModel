import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib
from src.data_preprocessing import DataPreprocessor

class StudentPerformancePredictor:
    def __init__(self, models_dir='models', preprocessor=None):
        """Initialize the predictor with trained model."""
        self.model = None
        self.models_dir = models_dir
        self.preprocessor = preprocessor
        
        # Load model
        self.load_model()
        
    def load_model(self):
        """Load trained Random Forest model."""
        filename = f"{self.models_dir}/randomforest_model.pkl"
        if os.path.exists(filename):
            self.model = joblib.load(filename)
            print(f"Loaded Random Forest model")
        else:
            print(f"Warning: {filename} not found")
    
    def predict_single_student(self, student_data):
        """Predict performance category for a single student using only 7 features."""
        if self.model is None:
            print("No model loaded!")
            return None, None
        
        # Define the EXACT 7 feature names and order from training
        feature_names = [
            'Hours_Studied',
            'Attendance',
            'Previous_Scores',
            'Sleep_Hours',
            'Tutoring_Sessions',
            'Physical_Activity',
            'Motivation_Level'
        ]
        
        # Create DataFrame with features in the CORRECT ORDER
        input_dict = {}
        for feature in feature_names:
            if feature in student_data:
                input_dict[feature] = [student_data[feature]]
            else:
                # Default values if feature is missing
                if feature in ['Hours_Studied', 'Attendance', 'Sleep_Hours', 
                              'Previous_Scores', 'Tutoring_Sessions', 'Physical_Activity']:
                    input_dict[feature] = [0]  # Default numerical
                else:
                    input_dict[feature] = ['Medium']  # Default categorical
        
        input_df = pd.DataFrame(input_dict)
        
        # Ensure correct data types for numerical features
        numerical_features = ['Hours_Studied', 'Attendance', 'Sleep_Hours', 
                             'Previous_Scores', 'Tutoring_Sessions', 'Physical_Activity']
        for col in numerical_features:
            input_df[col] = pd.to_numeric(input_df[col])
        
        # Encode categorical feature (Motivation_Level)
        if self.preprocessor and 'Motivation_Level' in self.preprocessor.label_encoders:
            le = self.preprocessor.label_encoders['Motivation_Level']
            try:
                input_df['Motivation_Level'] = le.transform(input_df['Motivation_Level'])
            except Exception as e:
                print(f"Warning: Unseen category in Motivation_Level, using default")
                input_df['Motivation_Level'] = 1  # Default to Medium (usually encoded as 1)
        
        # Scale features
        input_scaled = self.preprocessor.scaler.transform(input_df)
        
        # Get prediction
        pred = self.model.predict(input_scaled)[0]
        proba = self.model.predict_proba(input_scaled)[0]
        
        # Convert back to original labels
        pred_label = self.preprocessor.label_encoders['Score_Category'].inverse_transform([pred])[0]
        
        return pred_label, proba
    
    def run_cli(self):
        """Run the command-line interface with only 7 features."""
        print("\n" + "=" * 60)
        print("🎓 STUDENT PERFORMANCE PREDICTOR (7 FEATURES)")
        print("=" * 60)
        print("\nThis tool predicts student performance category (Low/Medium/High)")
        print("using Random Forest algorithm with the 7 most important features.\n")
        
        while True:
            print("\n" + "-" * 40)
            print("Enter student details (7 key features):")
            print("-" * 40)
            
            # Dictionary to store all input data
            student_data = {}
            
            # NUMERICAL FEATURES
            print("\n--- NUMERICAL FEATURES ---")
            student_data['Hours_Studied'] = float(input("Hours Studied (1-50): "))
            student_data['Attendance'] = float(input("Attendance % (0-100): "))
            student_data['Previous_Scores'] = float(input("Previous Scores (0-100): "))
            student_data['Sleep_Hours'] = float(input("Sleep Hours (0-12): "))
            student_data['Tutoring_Sessions'] = int(input("Tutoring Sessions (0-10): "))
            student_data['Physical_Activity'] = int(input("Physical Activity (0-10): "))
            
            # CATEGORICAL FEATURE
            print("\n--- MOTIVATION LEVEL ---")
            print("Motivation Level (Low/Medium/High): ")
            student_data['Motivation_Level'] = input().capitalize()
            
            # Make prediction
            print("\n🔮 Predicting...")
            prediction, probabilities = self.predict_single_student(student_data)
            
            if prediction:
                print("\n" + "=" * 40)
                print("📊 PREDICTION RESULT")
                print("=" * 40)
                
                print(f"\n🎯 Predicted Category: **{prediction}**")
                print("\n📈 Probabilities:")
                target_names = self.preprocessor.label_encoders['Score_Category'].classes_
                for i, name in enumerate(target_names):
                    print(f"  {name}: {probabilities[i]:.2%}")
            
            print("\n" + "-" * 40)
            again = input("Predict another student? (y/n): ").lower()
            if again != 'y':
                print("\nThank you for using the Student Performance Predictor!")
                break

if __name__ == "__main__":
    # Load preprocessor
    preprocessor = DataPreprocessor('data/StudentPerformanceFactors.csv')
    preprocessor.load_and_explore_data()
    preprocessor.handle_missing_values()
    preprocessor.create_score_categories()
    preprocessor.encode_categorical_features()
    X, y = preprocessor.prepare_features()
    X_train, X_test, y_train, y_test = preprocessor.split_and_scale(X, y)
    
    # Run CLI
    predictor = StudentPerformancePredictor(preprocessor=preprocessor)
    predictor.run_cli()