import numpy as np
import pandas as ps
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score # Métricas para Regressão

base = ps.read_csv('housing.csv')

base = base.dropna()

x_features = ["longitude", "latitude", "housing_median_age","total_rooms","total_bedrooms","population","households","median_income"]
x = base[x_features]
y = base.median_house_value
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()

model.fit(x_train, y_train)
y_pred= model.predict(x_test)

score = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"R² (Coeficiente de Determinação): {score:.2f}")
print(f"Erro Médio Absoluto (MAE): ${mae:.2f}")