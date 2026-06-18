import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# ==========================
# MEMBACA DATASET
# ==========================
df = pd.read_excel("Dataset_Penjualan_Kayu.xlsx")

print("=== 5 DATA PERTAMA ===")
print(df.head())

# ==========================
# MENGUBAH JENIS KAYU MENJADI ANGKA
# ==========================
le = LabelEncoder()
df["Jenis_Kayu"] = le.fit_transform(df["Jenis_Kayu"])

# ==========================
# REGRESI
# Memprediksi Total Penjualan
# ==========================
X_reg = df[["Jenis_Kayu", "Volume_m3", "Harga_per_m3", "Biaya_Transport"]]
y_reg = df["Total_Penjualan"]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

model_regresi = LinearRegression()
model_regresi.fit(X_train_reg, y_train_reg)

prediksi_regresi = model_regresi.predict(X_test_reg)

print("\n=== HASIL REGRESI ===")
print("Contoh prediksi total penjualan:")
print(round(prediksi_regresi[0]))

# ==========================
# SVC
# Mengklasifikasikan Tinggi/Rendah
# ==========================
X_cls = df[["Jenis_Kayu", "Volume_m3", "Harga_per_m3", "Biaya_Transport"]]
y_cls = df["Kategori"]

X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42
)

model_svc = SVC()
model_svc.fit(X_train_cls, y_train_cls)

prediksi_svc = model_svc.predict(X_test_cls)

akurasi = accuracy_score(y_test_cls, prediksi_svc)

print("\n=== HASIL SVC ===")
print("Akurasi Model:", round(akurasi * 100, 2), "%")