import pandas as pd
import numpy as np
import time
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from tabulate import tabulate
import matplotlib.pyplot as plt
import seaborn as sns

# Veri Setlerini Yükle
train_data = pd.read_csv("poker-hand-training-true.data", header=None)
test_data = pd.read_csv("poker-hand-testing.data", header=None)

# Sütun İsimlerini Belirle
target_column = 10
columns = [f"feature_{i}" for i in range(10)] + ["target"]
train_data.columns = columns
test_data.columns = columns

# Eksik Veri Kontrolü
print("Eksik veri kontrolü:")
if train_data.isnull().sum().sum() == 0 and test_data.isnull().sum().sum() == 0:
    print("Eğitim ve test veri setlerinde eksik veri bulunmamaktadır.\n")
else:
    print("Eksik veri bulunmaktadır. Lütfen kontrol ediniz.\n")

# Normalizasyon Fonksiyonu
def normalize_data(data):
    scaler = MinMaxScaler()
    features = data.iloc[:, :-1]
    normalized_features = scaler.fit_transform(features)
    normalized_data = pd.DataFrame(normalized_features, columns=columns[:-1])
    normalized_data["target"] = data["target"].values
    return normalized_data

# Modelleri Değerlendirme Fonksiyonu
def evaluate_model(model, X_train, y_train, X_test, y_test):
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train

    start_test = time.time()
    y_pred = model.predict(X_test)
    test_time = time.time() - start_test

    accuracy = accuracy_score(y_test, y_pred)
    class_report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    conf_matrix = confusion_matrix(y_test, y_pred)

    return {
        "accuracy": accuracy,
        "train_time": train_time,
        "test_time": test_time,
        "classification_report": class_report,
        "confusion_matrix": conf_matrix,
    }

# Modelleri Tanımla
models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
}

# Veri Setlerini Ayır
X_train = train_data.iloc[:, :-1]
y_train = train_data.iloc[:, -1]
X_test = test_data.iloc[:, :-1]
y_test = test_data.iloc[:, -1]

# Normalizasyon Uygula
normalized_train_data = normalize_data(train_data)
normalized_test_data = normalize_data(test_data)

X_train_normalized = normalized_train_data.iloc[:, :-1]
y_train_normalized = normalized_train_data.iloc[:, -1]
X_test_normalized = normalized_test_data.iloc[:, :-1]
y_test_normalized = normalized_test_data.iloc[:, -1]

# Normalizasyonsuz ve Normalizasyonlu Sonuçları Hesapla
results = []
for model_name, model in models.items():
    print(f"{model_name} modeli değerlendiriliyor (Normalizasyonsuz)...")
    result_no_norm = evaluate_model(model, X_train, y_train, X_test, y_test)

    print(f"{model_name} modeli değerlendiriliyor (Normalizasyonlu)...")
    result_norm = evaluate_model(model, X_train_normalized, y_train_normalized, X_test_normalized, y_test_normalized)

    results.append({
        "model": model_name,
        "normalizasyonsuz": result_no_norm,
        "normalizasyonlu": result_norm,
    })

# Sonuçları Tablo Halinde Yazdır
for result in results:
    model_name = result["model"]
    no_norm = result["normalizasyonsuz"]
    norm = result["normalizasyonlu"]

    print(f"=== {model_name} Sonuçları ===")
    print("\nNormalizasyonsuz Sonuçlar:")
    print(tabulate([
        ["Doğruluk (Accuracy)", f"{no_norm['accuracy'] * 100:.2f}%"],
        ["Eğitim Süresi", f"{no_norm['train_time']:.7f} saniye"],
        ["Tahmin Süresi", f"{no_norm['test_time']:.7f} saniye"],
    ], headers=["Metrik", "Değer"]))

    print("\nNormalizasyonlu Sonuçlar:")
    print(tabulate([
        ["Doğruluk (Accuracy)", f"{norm['accuracy'] * 100:.2f}%"],
        ["Eğitim Süresi", f"{norm['train_time']:.7f} saniye"],
        ["Tahmin Süresi", f"{norm['test_time']:.7f} saniye"],
    ], headers=["Metrik", "Değer"]))

    print("\nNormalizasyonsuz Sınıflandırma Raporu:")
    print(tabulate(
        [[k, f"{v['precision']:.2f}", f"{v['recall']:.7f}", f"{v['f1-score']:.7f}", f"{v['support']}"] for k, v in no_norm["classification_report"].items() if k != 'accuracy'],
        headers=["Class", "Precision", "Recall", "F1-Score", "Support"]))

    print("\nNormalizasyonlu Sınıflandırma Raporu:")
    print(tabulate(
        [[k, f"{v['precision']:.2f}", f"{v['recall']:.7f}", f"{v['f1-score']:.7f}", f"{v['support']}"] for k, v in norm["classification_report"].items() if k != 'accuracy'],
        headers=["Class", "Precision", "Recall", "F1-Score", "Support"]))

# Confusion Matrix Görselleştirme
for result in results:
    model_name = result["model"]
    no_norm_cm = result["normalizasyonsuz"]["confusion_matrix"]
    norm_cm = result["normalizasyonlu"]["confusion_matrix"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    sns.heatmap(no_norm_cm, annot=True, fmt='d', ax=axes[0], cmap="Blues")
    axes[0].set_title(f"{model_name} (Normalizasyonsuz)")
    sns.heatmap(norm_cm, annot=True, fmt='d', ax=axes[1], cmap="Greens")
    axes[1].set_title(f"{model_name} (Normalizasyonlu)")

    plt.tight_layout()

# Tüm Grafikleri Göster
plt.show()