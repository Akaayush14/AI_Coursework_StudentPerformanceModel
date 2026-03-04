# Student Performance Prediction System (7 Features)

## 🎓 Overview
This project implements a machine learning system to predict student performance categories (Low/Medium/High) using **Random Forest classification algorithm** with only the **7 most important features** identified through feature importance analysis.

## 📊 Key Features Used
The model uses only 7 key features that have the highest impact on student performance:

1. **Hours_Studied** - Number of hours spent studying (Numerical)
2. **Attendance** - Attendance percentage (Numerical)
3. **Previous_Scores** - Previous exam scores (Numerical)
4. **Sleep_Hours** - Average sleep hours per night (Numerical)
5. **Tutoring_Sessions** - Number of tutoring sessions attended (Numerical)
6. **Physical_Activity** - Hours of physical activity per week (Numerical)
7. **Motivation_Level** - Student's motivation level (Categorical: Low/Medium/High)

## 🚀 Features
- Data preprocessing and cleaning with focus on 7 key features
- Exploratory data analysis with visualizations
- **Random Forest classifier** with hyperparameter tuning
- Comprehensive model evaluation metrics
- Interactive CLI for making predictions
- Beautiful visualizations of results

## 🛠️ Installation
```bash
pip install -r requirements.txt