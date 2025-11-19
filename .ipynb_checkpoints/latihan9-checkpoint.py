# =====================================================
# ANALISIS DATASET TITANIC
# 1. Rata-rata age, fare, survived, pclass
# 2. Min & max age dan fare
# 3. Deteksi outlier fare (record & visual)
# =====================================================

import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------------------------
# 0. Load Dataset
# -----------------------------------------------------
df = pd.read_csv("titanic.csv")  # sesuaikan nama/path file kamu

print("=== 5 Data Teratas ===")
print(df.head(), "\n")

print("=== Info Kolom ===")
print(df.dtypes, "\n")

# -----------------------------------------------------
# 1. Rata-rata age, fare, survived, pclass
# -----------------------------------------------------
mean_age = df['age'].mean()
mean_fare = df['fare'].mean()
mean_survived = df['survived'].mean()
mean_pclass = df['pclass'].mean()

print("=== 1. Rata-rata ===")
print(f"Rata-rata age      : {mean_age:.2f}")
print(f"Rata-rata fare     : {mean_fare:.2f}")
print(f"Rata-rata survived : {mean_survived:.3f}")
print(f"Rata-rata pclass   : {mean_pclass:.2f}")
print()

# -----------------------------------------------------
# 2. Min dan Max Age dan Fare
# -----------------------------------------------------
min_age = df['age'].min()
max_age = df['age'].max()
min_fare = df['fare'].min()
max_fare = df['fare'].max()

print("=== 2. Nilai Minimum dan Maksimum ===")
print(f"Usia minimum (age) : {min_age}")
print(f"Usia maksimum (age): {max_age}")
print(f"Fare minimum       : {min_fare}")
print(f"Fare maksimum      : {max_fare}")
print()

# -----------------------------------------------------
# 3. Outlier Fare (Record dan Visual) - Metode IQR
# -----------------------------------------------------
Q1 = df['fare'].quantile(0.25)
Q3 = df['fare'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print("=== 3. Perhitungan IQR Fare ===")
print(f"Q1 (25%)         : {Q1}")
print(f"Q3 (75%)         : {Q3}")
print(f"IQR              : {IQR}")
print(f"Lower bound      : {lower_bound}")
print(f"Upper bound      : {upper_bound}")
print()

outliers = df[(df['fare'] < lower_bound) | (df['fare'] > upper_bound)]

print("Jumlah outlier fare :", len(outliers))
print("\n=== Contoh 10 Record Outlier Fare ===")
print(outliers.head(10))
print()

# -----------------------------------------------------
# 3b. Visualisasi Outlier Fare dengan Boxplot
# -----------------------------------------------------
plt.figure(figsize=(5, 6))
df['fare'].plot(kind='box')
plt.title('Boxplot Fare (Outliers Included)')
plt.ylabel('Fare')
plt.show()

# -----------------------------------------------------
# (Opsional) Visualisasi Distribusi Fare
# -----------------------------------------------------
plt.figure(figsize=(8, 5))
df['fare'].hist(bins=50)
plt.title('Distribusi Fare')
plt.xlabel('Fare')
plt.ylabel('Frekuensi')
plt.show()
