import numpy as np
import pandas as ps
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

#regressão linear

x = np.array([2,4,6,8,10,12,14,16,18,20]).reshape(-1,1)
y = np.array([6,12,18,24,30,36,42,48,54,60])

model = LinearRegression()

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model.fit(x_train,y_train)

y_pred = model.predict(x_test)

print("b0: ", model.intercept_)
print("b1: ", model.coef_[0])
print("y_pred: ", y_pred)
acuracia = accuracy_score(y_pred,y_test)
print(f"Accuracia: {acuracia * 100:.2f}%")

#regressão logistica

base = ps.read_csv('titanic_train.csv')

# Extrai o título que vem antes do ponto final no nome
base['Title'] = base['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)

# Agrupa por título e calcula a mediana da idade
medians_by_title = base.groupby('Title')['Age'].median()

# Preenche os NaNs da idade com a mediana do seu respectivo título
base['Age'] = base['Age'].fillna(base.groupby('Title')['Age'].transform('median'))

x_features = ["Pclass", "Age"]
x = base[x_features]
y = base.Survived
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model2 = LogisticRegression(random_state=16)

model2.fit(x_train, y_train)
y_pred= model2.predict(x_test)

acuracia = accuracy_score(y_pred,y_test)
print(f"Accuracia: {acuracia * 100:.2f}%")











