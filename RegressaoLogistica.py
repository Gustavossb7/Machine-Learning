import numpy as np
import pandas as ps
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

base = ps.read_csv('titanic_train.csv')

#tratando coluna age
base['Title'] = base['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
medians_by_title = base.groupby('Title')['Age'].median()
base['Age'] = base['Age'].fillna(base.groupby('Title')['Age'].transform('median'))

x_features = ["Pclass", "Age"]
x = base[x_features]
y = base.Survived
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model2 = LogisticRegression(random_state=16)

model2.fit(x_train, y_train)
y_pred= model2.predict(x_test)

acuracia = accuracy_score(y_pred,y_test)
print(f"Accuracia regressão logistica: {acuracia * 100:.2f}%")