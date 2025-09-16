def warn(*args, **kwargs):
    pass
import warnings
warnings.warn = warn

import pickle
import pandas as pd
from sklearn import preprocessing
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import sklearn.metrics as metrics
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.feature_selection import chi2, SelectPercentile

df = pd.read_csv('D:\DL_learning\Weather_Data.csv')
target = 'RainTomorrow'
x = df.drop([target, 'Date'], axis = 1)
y = df[target]
y = y.map({'Yes' : 1, 'No' : 0})
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=2025, stratify=y)

preprocesser = ColumnTransformer(transformers=[
    ('WindGustDir', OrdinalEncoder(dtype=int), ['WindGustDir', 'WindDir9am', 'WindDir3pm']),
    ('RainToday', OrdinalEncoder(categories=[['No', 'Yes']], dtype=int), ['RainToday'])
], remainder='passthrough')

cls = Pipeline(steps=[
    ('preprocesser', preprocesser),
    ('feature_selection', SelectPercentile(chi2, percentile=5)),
    ('model', RandomForestClassifier())
])

param_grid = {
    'model__n_estimators' : [50, 100, 200],
    'model__criterion' : ['gini', 'entropy', 'log_loss'],
    'model__max_depth' : [None, 5, 10],
    'feature_selection__percentile' : [1, 5, 10]
}

# random_search = GridSearchCV(cls, param_grid=param_grid, cv = 5, scoring='f1_weighted', n_jobs=10)
# random_search.fit(x_train, y_train)

file_name = "D:/DL_learning/best_model.pkl"
# pickle.dump(random_search, open(file_name, 'wb'))
model = pickle.load(open(file_name, 'rb'))
y_predict = model.predict(x_test)
print(classification_report(y_test, y_predict))
