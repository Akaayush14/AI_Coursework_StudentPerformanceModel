from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
import numpy as np
import joblib
import os

class ModelBuilder:
    def __init__(self):
        """Initialize the model builder."""
        self.models = {}
        self.best_params = {}
        self.cv_scores = {}
    
    def create_random_forest_model(self, X_train, y_train, optimize=True):
        """Create and optionally optimize Random Forest model."""
        print("\n" + "=" * 50)
        print("RANDOM FOREST MODEL")
        print("=" * 50)
        
        if optimize:
            # Hyperparameter tuning for Random Forest
            print("Performing hyperparameter tuning...")
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            rf = RandomForestClassifier(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            
            self.models['RandomForest'] = grid_search.best_estimator_
            self.best_params['RandomForest'] = grid_search.best_params_
            
            print(f"Best parameters: {grid_search.best_params_}")
            print(f"Best cross-validation accuracy: {grid_search.best_score_:.4f}")
        else:
            # Default Random Forest
            self.models['RandomForest'] = RandomForestClassifier(n_estimators=100, random_state=42)
            self.models['RandomForest'].fit(X_train, y_train)
            print("Default Random Forest model created with n_estimators=100")
        
        # Perform cross-validation
        cv_scores = cross_val_score(self.models['RandomForest'], X_train, y_train, cv=5)
        self.cv_scores['RandomForest'] = cv_scores
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return self.models['RandomForest']
    
    def save_models(self, save_dir='models'):
        """Save trained model to disk."""
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        if 'RandomForest' in self.models:
            filename = f"{save_dir}/randomforest_model.pkl"
            joblib.dump(self.models['RandomForest'], filename)
            print(f"Saved Random Forest model to {filename}")
    
    def load_model(self, load_dir='models'):
        """Load trained model from disk."""
        filename = f"{load_dir}/randomforest_model.pkl"
        if os.path.exists(filename):
            model = joblib.load(filename)
            self.models['RandomForest'] = model
            print(f"Loaded Random Forest model from {filename}")
            return model
        else:
            print(f"Model file {filename} not found!")
            return None