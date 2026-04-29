import numpy as np
import pandas as ps
from sklearn.linear_model import LinearRegression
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
print(f"Accuracia regressão linear: {acuracia * 100:.2f}%")
