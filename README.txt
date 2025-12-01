# Diabetes Prediction Project

This project builds a Machine Learning model to predict whether a person is
diabetic based on medical features such as glucose level, BMI, age, and more.

## Dataset
The dataset contains the following columns:
- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age
- Outcome (0 = Non-Diabetic, 1 = Diabetic)

## Steps Performed
1. Loaded dataset using pandas
2. Handled missing values
3. Separated features (X) and target (y)
4. Standardized the feature values using StandardScaler
5. Split data into training and testing sets
6. Trained Logistic Regression / SVM model
7. Evaluated model accuracy

## How to Run
1. Install required libraries:
