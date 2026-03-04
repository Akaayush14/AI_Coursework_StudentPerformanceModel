import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self, data_path):
        """Initialize the data preprocessor with the dataset path."""
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
        # Define the 7 key features to use
        self.selected_features = [
            'Hours_Studied',           # Numerical
            'Attendance',              # Numerical
            'Previous_Scores',         # Numerical
            'Sleep_Hours',             # Numerical
            'Tutoring_Sessions',       # Numerical
            'Physical_Activity',       # Numerical
            'Motivation_Level'         # Categorical
        ]
        
    def load_and_explore_data(self):
        """Load the dataset and perform initial exploration."""
        self.df = pd.read_csv(self.data_path)
        print("=" * 50)
        print("DATASET OVERVIEW")
        print("=" * 50)
        print(f"Shape: {self.df.shape}")
        print(f"\nSelected Features: {self.selected_features}")
        print(f"\nData Types:\n{self.df[self.selected_features].dtypes}")
        print(f"\nMissing Values:\n{self.df[self.selected_features].isnull().sum()}")
        print(f"\nBasic Statistics:\n{self.df[self.selected_features].describe()}")
        
        return self.df
    
    def handle_missing_values(self):
        """Handle missing values in the dataset."""
        print("\n" + "=" * 50)
        print("HANDLING MISSING VALUES")
        print("=" * 50)
        
        # Check for missing values in selected features
        missing_cols = [col for col in self.selected_features if self.df[col].isnull().any()]
        
        for col in missing_cols:
            if self.df[col].dtype == 'object':
                # For categorical columns, fill with mode
                mode_val = self.df[col].mode()[0]
                self.df[col].fillna(mode_val, inplace=True)
                print(f"Filled missing values in '{col}' with mode: {mode_val}")
            else:
                # For numerical columns, fill with median
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
                print(f"Filled missing values in '{col}' with median: {median_val}")
        
        print(f"\nMissing values after handling:\n{self.df[self.selected_features].isnull().sum()}")
        return self.df
    
    def create_score_categories(self):
        """Convert exam scores into categorical classes (Low, Medium, High)."""
        print("\n" + "=" * 50)
        print("CREATING EXAM SCORE CATEGORIES")
        print("=" * 50)
        
        # Define score categories based on distribution
        score_col = 'Exam_Score'
        
        # Calculate percentiles
        low_threshold = self.df[score_col].quantile(0.33)
        medium_threshold = self.df[score_col].quantile(0.67)
        
        print(f"Score thresholds:")
        print(f"  Low: < {low_threshold:.1f}")
        print(f"  Medium: {low_threshold:.1f} - {medium_threshold:.1f}")
        print(f"  High: > {medium_threshold:.1f}")
        
        # Create category column
        categories = []
        for score in self.df[score_col]:
            if score < low_threshold:
                categories.append('Low')
            elif score < medium_threshold:
                categories.append('Medium')
            else:
                categories.append('High')
        
        self.df['Score_Category'] = categories
        
        # Print class distribution
        print(f"\nClass Distribution:")
        print(self.df['Score_Category'].value_counts())
        print(f"\nPercentage Distribution:")
        print(self.df['Score_Category'].value_counts(normalize=True) * 100)
        
        return self.df
    
    def encode_categorical_features(self):
        """Encode categorical features using Label Encoding."""
        print("\n" + "=" * 50)
        print("ENCODING CATEGORICAL FEATURES")
        print("=" * 50)
        
        # Identify categorical columns in selected features (excluding the target)
        categorical_cols = [col for col in self.selected_features 
                           if self.df[col].dtype == 'object']
        
        print(f"Categorical columns to encode: {categorical_cols}")
        
        # Encode each categorical column
        for col in categorical_cols:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col])
            self.label_encoders[col] = le
            print(f"Encoded '{col}' - Unique values: {len(le.classes_)}")
        
        # Encode target variable
        target_le = LabelEncoder()
        self.df['Score_Category_Encoded'] = target_le.fit_transform(self.df['Score_Category'])
        self.label_encoders['Score_Category'] = target_le
        print(f"\nTarget encoding mapping: {dict(zip(target_le.classes_, target_le.transform(target_le.classes_)))}")
        
        return self.df
    
    def prepare_features(self):
        """Prepare features for model training."""
        X = self.df[self.selected_features]
        y = self.df['Score_Category_Encoded']
        
        print("\n" + "=" * 50)
        print("FEATURE PREPARATION")
        print("=" * 50)
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        print(f"\nSelected Features: {list(X.columns)}")
        
        return X, y
    
    def get_feature_names(self):
        """Return the names of selected features."""
        return self.selected_features
    
    def split_and_scale(self, X, y, test_size=0.2, random_state=42):
        """Split data into train/test sets and scale features."""
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print("\n" + "=" * 50)
        print("TRAIN-TEST SPLIT")
        print("=" * 50)
        print(f"Training set size: {len(self.X_train)}")
        print(f"Test set size: {len(self.X_test)}")
        print(f"\nTraining set class distribution:")
        train_dist = pd.Series(self.y_train).value_counts().sort_index()
        for i, count in train_dist.items():
            label = self.label_encoders['Score_Category'].inverse_transform([i])[0]
            print(f"  {label}: {count} ({count/len(self.y_train)*100:.1f}%)")
        
        # Scale features (numerical only)
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"\nFeature scaling completed using StandardScaler")
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def run_pipeline(self):
        """Run the complete preprocessing pipeline."""
        self.load_and_explore_data()
        self.handle_missing_values()
        self.create_score_categories()
        self.encode_categorical_features()
        X, y = self.prepare_features()
        X_train, X_test, y_train, y_test = self.split_and_scale(X, y)
        
        return X_train, X_test, y_train, y_test