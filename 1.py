# -*- coding: utf-8 -*-
"""
Created on Thu Oct 16 17:22:43 2025
Machine Learning
@author: BeyzaGedik
"""
#pandas → CSV gibi dosyaları okumak, tablo (DataFrame) oluşturmak, veri analizi yapmak için.

#numpy → Matematiksel işlemler, diziler (arrays) ile çalışmak için.

#matplotlib.pyplot → Grafikler, çizimler oluşturmak için.

#tabulate → Komut satırında daha şık tablo görünümü oluşturur.

import pandas as pd      # Veri analizi kütüphanesi
import numpy as np       # Dizi işlemleri
import matplotlib.pyplot as plt   # Görselleştirme
from tabulate import tabulate     # Tablo biçiminde çıktı

# --- CSV verisini oku ---
#reads data and upload to memory as df like dataframe 
df = pd.read_csv("veri.csv")

# --- Temel istatistiksel analiz ---
print("\n📊 TEMEL İSTATİSTİKLER")
#describe() calculate columns main statics-> mean,std,count,min-max
print(tabulate(df.describe(), headers="keys", tablefmt="grid", floatfmt=".2f"))

print("\n🔗 KORELASYON MATRİSİ")
#Measures the relationship (correlation) between all numerical columns.
print(tabulate(df.corr(), headers="keys", tablefmt="grid", floatfmt=".2f"))

# --- Visulizations ---
plt.figure(figsize=(6,4))
plt.scatter(df["Yaş"], df["Gelir"], c=df["Evli"], cmap="coolwarm", s=80, edgecolor="k")
plt.xlabel("Yaş", fontsize=11)
plt.ylabel("Gelir (₺)", fontsize=11)
plt.title("Yaş - Gelir İlişkisi (Renk: Evli Durumu)", fontsize=13)
plt.colorbar(label="Evli (1=Evet, 0=Hayır)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()

#-------lojistik regresyon ile yaş gelir e göre evli olma ilişkisi-------#
# Özellikler ve hedef
X = df[["Yaş", "Gelir"]]
y = df["Evli"]

from sklearn.linear_model import LogisticRegression

# Modeli oluştur ve eğit
model = LogisticRegression()
model.fit(X, y)

# Yaş ve Gelir için grid oluştur
yas_range = np.linspace(df["Yaş"].min()-2, df["Yaş"].max()+2, 100)
gelir_range = np.linspace(df["Gelir"].min()-200, df["Gelir"].max()+200, 100)
YAS, GELIR = np.meshgrid(yas_range, gelir_range)
grid = np.c_[YAS.ravel(), GELIR.ravel()]

# Olasılık tahmini
prob = model.predict_proba(grid)[:,1]  # Evli olma olasılığı
prob = prob.reshape(YAS.shape)

# Heatmap
plt.figure(figsize=(8,6))
plt.contourf(YAS, GELIR, prob, 20, cmap="coolwarm", alpha=0.8)
plt.colorbar(label="Evli Olma Olasılığı")
plt.scatter(df["Yaş"], df["Gelir"], c=df["Evli"], edgecolor="k", cmap="coolwarm", s=80)
plt.xlabel("Yaş")
plt.ylabel("Gelir (₺)")
plt.title("Yaş ve Gelire Göre Evli Olma Olasılığı")
plt.show()

