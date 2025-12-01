# Import libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn import svm

# Load dataset
df = pd.read_csv('data.csv')

print(df.isnull().sum())
print(df.shape)

x = df[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]
y = df['Outcome']


print(y)

# Data Standardization 
scaler = StandardScaler()

# Fit and transform the data
scaler_transform = scaler.fit_transform(x)

print(scaler_transform)

# Input and output 
x = scaler_transform
y = df['Outcome']

print(x)
print(y)

# Train test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=2)

print(x.shape, x_test.shape, x_train.shape)

classifier = LogisticRegression()

classifier.fit(x_train, y_train)

# Evaluating on training data
model_prediction = classifier.predict(x_train)
accuracy = accuracy_score(model_prediction, y_train)

print(f'Training Accuracy: {accuracy}')

# Evaluating on test data
model_predict = classifier.predict(x_test)
accuracy_test = accuracy_score(model_predict, y_test)

print(f'Test Accuracy: {accuracy_test}')

# Making predictions on new data
input_data = (0,137,40,35,168,43.1,2.288,33)  

np_conversion = np.array(input_data)
np_conversion_reshaped = np_conversion.reshape(1, -1)


np_conversion_reshaped_final = scaler.transform(np_conversion_reshaped)

predicted_value = classifier.predict(np_conversion_reshaped_final)

if predicted_value[0] == 0:
    print("The Respective Person Is Not Suffering From Diabities")
else:
    print("The Respective Person Is Suffering From Diabities")


