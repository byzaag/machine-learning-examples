import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Örnek veri X ev metrakaresi, y gercek ev fiyati
X = np.array([1000, 1200, 1500, 1800, 2000, 2300]).reshape(-1, 1)
y = np.array([180000, 200000, 240000, 280000, 300000, 340000])

# Model oluştur ve tüm veriyle eğit
model = LinearRegression()
model.fit(X, y)

# Tüm veri için tahmin yap
y_pred = model.predict(X)

# Hata (MSE)
mse = mean_squared_error(y, y_pred)

# Tablo oluştur
results = pd.DataFrame({
    "Metrekare": X.flatten(),
    "Gerçek Fiyat": y,
    "Tahmin Fiyat": y_pred,
    "Fark (Tahmin Fiyat-Gerçek Fiyat)": y_pred - y
})
print("\n📊 Tüm Veri Noktaları için Sonuçlar")
print(tabulate(results, headers='keys', tablefmt='grid', floatfmt=".2f"))
print(f"\nOrtalama Kare Hatası (MSE): {mse:.2f}")

# Görselleştirme
plt.figure(figsize=(8,5))
plt.scatter(X, y, color='blue', label="Gerçek Fiyat", s=80, edgecolor='k')
plt.plot(X, y_pred, color='red', linestyle='--', label="Tahmin Fiyat")
# Farkları çizgiyle göster
for i in range(len(X)):
    plt.plot([X[i], X[i]], [y[i], y_pred[i]], color='gray', linestyle=':', alpha=0.7)
plt.xlabel("Metrekare", fontsize=12)
plt.ylabel("Fiyat", fontsize=12)
plt.title("Lineer Regresyon - Gerçek ve Tahmin Fiyat Karşılaştırması", fontsize=14)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
