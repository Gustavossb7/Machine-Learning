import numpy as np
import pandas as ps
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler

base = ps.read_csv('titanic_train.csv')


#tratando coluna age
def transformation_age(base):
    base['Title'] = base['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    base['Age'] = base['Age'].fillna(base.groupby('Title')['Age'].transform('median'))
    
transformation_age(base)

#aplicando transformação nas colunas
preparacao = ColumnTransformer(transformers=[
    ('cat', OrdinalEncoder(), ['Sex']),
    ('num', StandardScaler(), ['Age', 'Fare']),
    ('ohe', OneHotEncoder(handle_unknown='ignore'), ['Embarked', 'Title']),
], remainder='passthrough')

#criando pipeline
model = Pipeline(steps=[
    ('pre-processamento', preparacao),
    ('regressao', LogisticRegression())
])

base.drop(['Name', 'Ticket', 'Cabin', 'PassengerId'], axis=1, inplace=True, errors='ignore') # Removendo o que sobrou de "lixo" (colunas que não são números)



y = base.Survived
x = base.drop('Survived', axis=1)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

scores = cross_val_score(model, x, y, cv=5) #aplicando validação cruzada
print(f"Acurácia : {scores.mean() * 100:.2f}%")


model.fit(x_train, y_train)
y_pred= model.predict(x_test)

acuracia = accuracy_score(y_pred,y_test)
print(f"Accuracia regressão logistica: {acuracia * 100:.2f}%")