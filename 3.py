# -*- coding: utf-8 -*-
"""
Created on Sun Oct 19 17:56:32 2025

@author: BeyzaGedik
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Veri seti
iris = load_iris()
X = iris.data[:, :2]  # Sepal Length ve Sepal Width
y = iris.target

# Eğitim ve test verisi
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# KNN ve SVM modelleri
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

svm = SVC(kernel='linear')
svm.fit(X_train, y_train)

# Karar sınırları için grid oluştur
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

# KNN karar sınırları
Z_knn = knn.predict(np.c_[xx.ravel(), yy.ravel()])
Z_knn = Z_knn.reshape(xx.shape)

# SVM karar sınırları
Z_svm = svm.predict(np.c_[xx.ravel(), yy.ravel()])
Z_svm = Z_svm.reshape(xx.shape)

# Görselleştirme
plt.figure(figsize=(12,5))

# KNN
plt.subplot(1,2,1)
plt.contourf(xx, yy, Z_knn, alpha=0.3, cmap=plt.cm.coolwarm)
for species, color in zip([0,1,2], ['red','green','blue']):
    plt.scatter(X[y==species,0], X[y==species,1], color=color, edgecolor='k', label=iris.target_names[species])
plt.title("KNN Karar Sınırları")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.legend()

# SVM
plt.subplot(1,2,2)
plt.contourf(xx, yy, Z_svm, alpha=0.3, cmap=plt.cm.coolwarm)
for species, color in zip([0,1,2], ['red','green','blue']):
    plt.scatter(X[y==species,0], X[y==species,1], color=color, edgecolor='k', label=iris.target_names[species])
plt.title("SVM Karar Sınırları")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.legend()

plt.tight_layout()
plt.show()
