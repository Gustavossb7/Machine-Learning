import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import preprocessing, metrics
from sklearn.cluster import KMeans


#lendo dados

home_data = pd.read_csv('housing.csv', usecols = ['longitude', 'latitude', 'median_house_value'])

#dividindo em dados de treino e teste

X_train, X_test, y_train, y_test = train_test_split(home_data[['latitude', 'longitude']], home_data[['median_house_value']], test_size=0.33, random_state=0)

#normalizando dados

X_train_norm = preprocessing.normalize(X_train)
X_test_norm = preprocessing.normalize(X_test)

valores_k = []
inercias = []
s = [] #coeficiente de silhueta

#testeando diferentes Ks e coletando valores de k e inercia pro metodo do cotovelo
for c in range(2,8):
    kmeans = KMeans(n_clusters = c, random_state = 0, n_init='auto')
    kmeans.fit(X_train_norm)
    valores_k.append(c)
    inercias.append(kmeans.inertia_)
    s.append(metrics.silhouette_score(X_train, kmeans.labels_))
    

   # plt.figure(figsize=(7, 5))
    #sns.scatterplot(data = X_train, x = 'longitude', y = 'latitude', hue = kmeans.labels_)
   # plt.show()


#plotando gráfico metódo do cotovelo
fig,ax =plt.subplots()
ax.plot(valores_k,inercias)
plt.show()

#plotando gráfico coeficiente de silhueta
fig,ax =plt.subplots()
ax.plot(valores_k,s)
plt.show()


