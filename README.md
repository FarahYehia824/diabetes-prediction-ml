# 🏥 Diabetes Prediction Project

A machine learning project to predict diabetes using the Pima Indians Diabetes Dataset with multiple algorithms comparison.

## 📊 Dataset Overview

- **Total Patients**: 768
- **Features**: 8 medical measurements
- **Target**: Diabetes (0: No, 1: Yes)
- **Class Distribution**: 65% No Diabetes, 35% Diabetes

### Features
- Pregnancies, Glucose, BloodPressure, SkinThickness
- Insulin, BMI, DiabetesPedigreeFunction, Age

## 🔧 Data Preprocessing

1. **Missing Values**: Replaced zeros with median values in medical features
2. **Outlier Handling**: Used IQR method to cap extreme values
3. **Feature Engineering**: 
   - BMI Categories (Underweight, Normal, Overweight, Obese)
   - Age Groups (Young, Middle-aged, Older)
   - Glucose Categories (Normal, Prediabetic, Diabetic)
4. **Class Balancing**: Applied SMOTE to balance the dataset
5. **Feature Scaling**: StandardScaler for normalization

## 🏆 Model Performance Results

| Model | CV AUC | Test Accuracy | Test AUC |
|-------|--------|---------------|----------|
| **🥇 Random Forest** | **0.8946** | **0.845** | **0.9124** |
| **🥈 KNN** | 0.8697 | 0.810 | 0.9086 |
| **🥉 XGBoost** | 0.8818 | 0.830 | 0.9072 |
| Gradient Boosting | 0.8891 | 0.810 | 0.9042 |
| SVM | 0.8683 | 0.825 | 0.8660 |
| Decision Tree | 0.8210 | 0.820 | 0.8426 |
| Logistic Regression | 0.8420 | 0.745 | 0.8316 |

## 🎯 Best Model: Random Forest

- **Test Accuracy**: 84.5%
- **AUC Score**: 0.9124
- **Cross-Validation AUC**: 0.8946

### Key Features (Most Important):
1. Glucose Level
2. BMI (Body Mass Index)
3. Age
4. Diabetes Pedigree Function
5. Blood Pressure

## 🚀 Installation & Usage

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn xgboost
```

### Quick Start
```python
# Load the data
import pandas as pd
df = pd.read_csv('diabetes.csv')

# Run the preprocessing pipeline
from diabetes_prediction import preprocess_data
X_train, X_test, y_train, y_test = preprocess_data(df)

# Train the best model (Random Forest)
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)
```

## 📁 Project Structure
```
diabetes-prediction/
├── diabetes.csv                 # Original dataset
├── preprocessing.py             # Data cleaning and feature engineering
├── model_training.py           # Model training with GridSearchCV
├── evaluation.py              # Model evaluation and comparison
├── requirements.txt           # Dependencies
└── README.md                 # This file
```

## 💡 Key Insights

- **Random Forest** achieved the best performance with 84.5% accuracy
- **Glucose level** is the most important predictor
- **Class balancing** with SMOTE improved minority class detection
- **Feature engineering** helped create meaningful categorical variables
- **AUC scores above 0.9** indicate excellent discrimination ability

## 🎯 Model Interpretation

The Random Forest model shows that:
- Patients with glucose > 126 have high diabetes risk
- BMI > 30 (obesity) significantly increases risk
- Age and family history (pedigree function) are important factors
- The model can identify diabetes cases with 91.2% AUC score

## 📊 Performance Metrics

For the winning Random Forest model:
- **Accuracy**: 84.5%
- **AUC Score**: 91.2%
- **Sensitivity**: ~82% (diabetes detection)
- **Specificity**: ~86% (non-diabetes detection)

## 🛠️ Technical Details

- **Cross-Validation**: 5-fold CV for reliable performance estimation
- **Hyperparameter Tuning**: GridSearchCV for optimal parameters
- **Evaluation Metrics**: Accuracy, AUC, Precision, Recall, F1-score
- **Class Balancing**: SMOTE (Synthetic Minority Oversampling)

## 📝 Files Description

- `preprocessing.py`: Data cleaning, outlier handling, feature engineering
- `model_training.py`: GridSearchCV implementation for all models
- `evaluation.py`: Model comparison and performance visualization
- `diabetes.csv`: Original Pima Indians Diabetes Dataset

## 🤝 How to Use

1. Clone the repository
2. Install requirements: `pip install -r requirements.txt`
3. Run `python model_training.py` to train all models
4. Check results in the output for model comparison
5. Use the best model for new predictions

## 📧 Contact

For questions or improvements, please open an issue on:
Email:faraahyehia@gmail.com
Github:https://github.com/FarahYehia824
ُةشه

---

**Note**: This project demonstrates the complete machine learning pipeline from data preprocessing to model deployment for medical prediction tasks.

⭐ **Star this repository if it helped you!**
