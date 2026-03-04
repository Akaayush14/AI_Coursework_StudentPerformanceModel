import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from sklearn.model_selection import learning_curve
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize

class TrainingCurvesVisualizer:
    def __init__(self, save_dir='results'):
        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
    
    def plot_learning_curves(self, model, X_train, y_train, cv=5):
        """Plot learning curves showing training vs cross-validation scores."""
        print("\n" + "=" * 50)
        print("PLOTTING LEARNING CURVES")
        print("=" * 50)
        
        # Calculate learning curves
        train_sizes, train_scores, test_scores = learning_curve(
            model, X_train, y_train, cv=cv, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='accuracy'
        )
        
        # Calculate means and standard deviations
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)
        
        # Create the plot
        plt.figure(figsize=(10, 6))
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='orange')
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        plt.plot(train_sizes, test_mean, 'o-', color='orange', label='Cross-validation Score')
        
        plt.title('Learning Curves - Random Forest', fontsize=16, fontweight='bold')
        plt.xlabel('Training Examples', fontsize=12)
        plt.ylabel('Accuracy Score', fontsize=12)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save the plot
        filename = f"{self.save_dir}/learning_curves.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ Learning curves saved to {filename}")
        
        # Print final scores
        print(f"\nFinal Training Score: {train_mean[-1]:.4f} ± {train_std[-1]:.4f}")
        print(f"Final CV Score: {test_mean[-1]:.4f} ± {test_std[-1]:.4f}")


class ROCPRVisualizer:
    def __init__(self, label_encoders, save_dir='results'):
        self.label_encoders = label_encoders
        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
    
    def plot_roc_curves(self, model, X_test, y_test, model_name='RandomForest'):
        """Plot ROC curves for multi-class classification."""
        print("\n" + "=" * 50)
        print("PLOTTING ROC CURVES")
        print("=" * 50)
        
        # Get class names
        class_names = self.label_encoders['Score_Category'].classes_
        n_classes = len(class_names)
        
        # Binarize the labels for ROC curve
        y_test_bin = label_binarize(y_test, classes=range(n_classes))
        
        # Get prediction probabilities
        y_score = model.predict_proba(X_test)
        
        # Compute ROC curve and ROC area for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        plt.figure(figsize=(10, 8))
        
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
            plt.plot(fpr[i], tpr[i], lw=2, label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
        
        # Plot diagonal line (random classifier)
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curves - {model_name}', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save the plot
        filename = f"{self.save_dir}/roc_curves.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ ROC curves saved to {filename}")
        
        # Print AUC scores
        print("\nAUC Scores by Class:")
        for i, name in enumerate(class_names):
            print(f"  {name}: {roc_auc[i]:.4f}")
        print(f"  Macro-average AUC: {np.mean(list(roc_auc.values())):.4f}")
    
    def plot_precision_recall_curves(self, model, X_test, y_test, model_name='RandomForest'):
        """Plot Precision-Recall curves for multi-class classification."""
        print("\n" + "=" * 50)
        print("PLOTTING PRECISION-RECALL CURVES")
        print("=" * 50)
        
        # Get class names
        class_names = self.label_encoders['Score_Category'].classes_
        n_classes = len(class_names)
        
        # Binarize the labels
        y_test_bin = label_binarize(y_test, classes=range(n_classes))
        
        # Get prediction probabilities
        y_score = model.predict_proba(X_test)
        
        # Compute Precision-Recall curve for each class
        plt.figure(figsize=(10, 8))
        
        for i in range(n_classes):
            precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_score[:, i])
            avg_precision = average_precision_score(y_test_bin[:, i], y_score[:, i])
            plt.plot(recall, precision, lw=2, 
                    label=f'{class_names[i]} (AP = {avg_precision:.2f})')
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(f'Precision-Recall Curves - {model_name}', fontsize=16, fontweight='bold')
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save the plot
        filename = f"{self.save_dir}/precision_recall_curves.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ Precision-Recall curves saved to {filename}")


class ComparisonVisualizer:
    def __init__(self, save_dir='results'):
        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
    
    def plot_metrics_comparison(self, evaluator):
        """Plot bar chart comparing different metrics."""
        print("\n" + "=" * 50)
        print("PLOTTING METRICS COMPARISON")
        print("=" * 50)
        
        # Extract metrics from evaluator results
        models = list(evaluator.results.keys())
        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        x = np.arange(len(metrics))
        width = 0.25
        multiplier = 0
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for model_name in models:
            values = [evaluator.results[model_name][m] for m in metrics]
            offset = width * multiplier
            rects = ax.bar(x + offset, values, width, label=model_name)
            multiplier += 1
        
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Metrics Comparison', fontsize=16, fontweight='bold')
        ax.set_xticks(x + width)
        ax.set_xticklabels(metric_labels)
        ax.legend(loc='lower right')
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, model_name in enumerate(models):
            values = [evaluator.results[model_name][m] for m in metrics]
            for j, v in enumerate(values):
                ax.text(j + i*width, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        # Save the plot
        filename = f"{self.save_dir}/metrics_comparison.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ Metrics comparison chart saved to {filename}")


# Original DataVisualizer class (kept as is)
class DataVisualizer:
    def __init__(self, df, label_encoders, save_dir='results'):
        """Initialize the visualizer with data and save directory."""
        self.df = df
        self.label_encoders = label_encoders
        self.save_dir = save_dir
        
        # Create save directory if it doesn't exist
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
    
    def plot_class_distribution(self):
        """Plot the distribution of score categories."""
        plt.figure(figsize=(10, 6))
        
        # Count plot
        ax = sns.countplot(data=self.df, x='Score_Category', order=['Low', 'Medium', 'High'])
        plt.title('Distribution of Student Performance Categories', fontsize=16, fontweight='bold')
        plt.xlabel('Performance Category', fontsize=12)
        plt.ylabel('Number of Students', fontsize=12)
        
        # Add value labels on bars
        for p in ax.patches:
            ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width()/2., p.get_height()), 
                       ha='center', va='bottom', fontsize=11)
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_correlation_heatmap(self, features):
        """Plot correlation heatmap of numerical features."""
        plt.figure(figsize=(10, 8))
        
        # Select numerical features for correlation (including Exam_Score)
        numerical_features = features + ['Exam_Score']
        corr_df = self.df[numerical_features]
        
        # Calculate correlation matrix
        corr_matrix = corr_df.corr()
        
        # Create heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=1, fmt='.2f', annot_kws={'size': 10})
        
        plt.title('Correlation Heatmap of Numerical Features', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrices(self, evaluator):
        """Plot confusion matrices for models."""
        n_models = len(evaluator.results)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        
        if n_models == 1:
            axes = [axes]  # Handle single model case
        
        target_names = self.label_encoders['Score_Category'].classes_
        
        for idx, (model_name, results) in enumerate(evaluator.results.items()):
            ax = axes[idx]
            cm = results['confusion_matrix']
            
            # Create heatmap
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=target_names, yticklabels=target_names)
            
            ax.set_title(f'{model_name}\nConfusion Matrix', fontsize=12, fontweight='bold')
            ax.set_xlabel('Predicted', fontsize=10)
            ax.set_ylabel('Actual', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, model, feature_names, model_name):
        """Plot feature importance for tree-based models."""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            plt.figure(figsize=(10, 6))
            
            # Plot all 7 features
            plt.bar(range(len(feature_names)), importances[indices])
            plt.xticks(range(len(feature_names)), [feature_names[i] for i in indices], rotation=45, ha='right')
            
            plt.xlabel('Features', fontsize=12)
            plt.ylabel('Importance', fontsize=12)
            plt.title(f'Feature Importances - {model_name} (7 Features)', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(f'{self.save_dir}/feature_importance_{model_name.lower()}.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            # Print feature importance values
            print("\nFeature Importance Rankings:")
            for i, idx in enumerate(indices):
                print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
            
            return indices
        else:
            print(f"Model {model_name} does not have feature_importances_ attribute")
            return None