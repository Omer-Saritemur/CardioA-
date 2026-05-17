import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score
)

BASE_DIR = Path(__file__).resolve().parent

print("\n" + "=" * 60)
print("GÖREV 1: VERİ ÖN İŞLEME VE TEMİZLİK")
print("=" * 60)

column_names = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

df = pd.read_csv(
    BASE_DIR / "processed.cleveland.data",
    names=column_names,
    na_values="?"
)

print("\nVeri seti seçimi gerekçesi:")
print(
    "Heart Disease Cleveland veri seti, kalp hastalığı risk tahmini için "
    "yaş, tansiyon, kolesterol, EKG ve efor testi gibi klinik değişkenler içerdiği "
    "için seçilmiştir."
)

print("\nEksik değerler - temizlik öncesi:")
print(df.isnull().sum())

plt.figure(figsize=(6, 4))
sns.boxplot(y=df["chol"], color="salmon")
plt.title("Görev 1: Temizlik Öncesi Kolesterol Aykırı Değerleri")
plt.ylabel("Kolesterol")
plt.tight_layout()
plt.show()

df["target"] = df["target"].apply(lambda x: 1 if x > 0 else 0)

df.dropna(inplace=True)

def remove_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    return data[
        (data[column] >= lower_limit) &
        (data[column] <= upper_limit)
    ]

df = remove_outliers_iqr(df, "chol")
df = remove_outliers_iqr(df, "trestbps")

print("\nTemizlik sonrası veri boyutu:")
print(df.shape)

print("\nSınıf dağılımı:")
print(df["target"].value_counts())

print("\n" + "=" * 60)
print("GÖREV 2: ÖZELLİK SEÇİMİ VE NORMALİZASYON")
print("=" * 60)

X = df.drop("target", axis=1)
y = df["target"]

X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print(f"\nEğitim seti: {X_train.shape[0]} hasta")
print(f"Doğrulama seti: {X_val.shape[0]} hasta")
print(f"Test seti: {X_test.shape[0]} hasta")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

X_train_scaled_df = pd.DataFrame(
    X_train_scaled,
    columns=X.columns,
    index=X_train.index
)

print("\nNormalizasyon tamamlandı.")
print("StandardScaler sadece eğitim verisine fit edildi.")

# 1. Özellik Seçimi: SelectKBest ANOVA F-test
selector_f = SelectKBest(score_func=f_classif, k=8)
selector_f.fit(X_train_scaled, y_train)

selectkbest_features = X.columns[selector_f.get_support()].tolist()

print("\n1. Özellik Seçimi Yöntemi: SelectKBest - ANOVA F-test")
print(selectkbest_features)

f_scores = pd.Series(
    selector_f.scores_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(8, 5))
f_scores.sort_values().plot(kind="barh", color="steelblue")
plt.title("Özellik Seçimi 1: SelectKBest ANOVA F-test Skorları")
plt.xlabel("F Skoru")
plt.tight_layout()
plt.show()

# 2. Özellik Seçimi: Mutual Information
selector_mi = SelectKBest(score_func=mutual_info_classif, k=8)
selector_mi.fit(X_train_scaled, y_train)

mutual_info_features = X.columns[selector_mi.get_support()].tolist()

print("\n2. Özellik Seçimi Yöntemi: Mutual Information")
print(mutual_info_features)

mi_scores = pd.Series(
    selector_mi.scores_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(8, 5))
mi_scores.sort_values().plot(kind="barh", color="orange")
plt.title("Özellik Seçimi 2: Mutual Information Skorları")
plt.xlabel("MI Skoru")
plt.tight_layout()
plt.show()

# 3. Özellik Seçimi: ExtraTrees Feature Importance
importance_model = ExtraTreesClassifier(random_state=42)
importance_model.fit(X_train, y_train)

feature_importances = pd.Series(
    importance_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

extratrees_features = feature_importances.head(8).index.tolist()

print("\n3. Özellik Seçimi Yöntemi: ExtraTrees Feature Importance")
print(extratrees_features)

plt.figure(figsize=(8, 5))
feature_importances.head(10).sort_values().plot(
    kind="barh",
    color="teal"
)
plt.title("Özellik Seçimi 3: ExtraTrees En Önemli Özellikler")
plt.xlabel("Özellik Önemi")
plt.tight_layout()
plt.show()

# Ek açıklayıcı analiz: Korelasyon matrisi
plt.figure(figsize=(11, 8))
sns.heatmap(df.corr(), annot=True, cmap="RdYlGn", fmt=".2f")
plt.title("Özellikler Arası Korelasyon Matrisi")
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("GÖREV 3: MODELLEME")
print("=" * 60)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "SVM": SVC(
        probability=True,
        random_state=42
    )
}

results = {}

for name, model in models.items():
    print(f"\n{name} eğitiliyor...")
    model.fit(X_train_scaled, y_train)

    y_val_pred = model.predict(X_val_scaled)
    y_val_prob = model.predict_proba(X_val_scaled)[:, 1]

    fpr, tpr, _ = roc_curve(y_val, y_val_prob)

    val_auc = auc(fpr, tpr)
    val_accuracy = accuracy_score(y_val, y_val_pred)
    val_precision = precision_score(y_val, y_val_pred)
    val_recall = recall_score(y_val, y_val_pred)

    results[name] = {
        "model": model,
        "validation_auc": val_auc,
        "validation_accuracy": val_accuracy,
        "validation_precision": val_precision,
        "validation_recall": val_recall
    }

    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Precision: {val_precision:.4f}")
    print(f"Validation Recall: {val_recall:.4f}")
    print(f"Validation ROC-AUC: {val_auc:.4f}")

best_model_name = max(
    results,
    key=lambda model_name: results[model_name]["validation_auc"]
)

best_model = results[best_model_name]["model"]

print("\n" + "=" * 60)
print("EN İYİ MODEL SEÇİMİ")
print("=" * 60)

print(f"En iyi model: {best_model_name}")
print(f"Validation ROC-AUC: {results[best_model_name]['validation_auc']:.4f}")
print(f"Validation Accuracy: {results[best_model_name]['validation_accuracy']:.4f}")
print(f"Validation Precision: {results[best_model_name]['validation_precision']:.4f}")
print(f"Validation Recall: {results[best_model_name]['validation_recall']:.4f}")

print("\n" + "=" * 60)
print("CONFUSION MATRIX - TEST SETİ")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, (name, model) in enumerate(models.items()):
    y_test_pred = model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_test_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Sağlıklı", "Hasta"]
    )

    disp.plot(ax=axes[i], cmap="Blues", colorbar=False)
    axes[i].set_title(f"{name}\nTest Seti")

plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("GÖREV 4: MODEL DEĞERLENDİRME")
print("=" * 60)

metric_rows = []

for name, model in models.items():
    datasets = {
        "Train": (X_train_scaled, y_train),
        "Validation": (X_val_scaled, y_val),
        "Test": (X_test_scaled, y_test)
    }

    print("\n" + "-" * 60)
    print(f"{name} Modeli")
    print("-" * 60)

    for dataset_name, (X_data, y_data) in datasets.items():
        y_pred = model.predict(X_data)

        acc = accuracy_score(y_data, y_pred)
        prec = precision_score(y_data, y_pred)
        rec = recall_score(y_data, y_pred)

        metric_rows.append({
            "Model": name,
            "Set": dataset_name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec
        })

        print(f"\n{dataset_name} Seti:")
        print(f"Accuracy: {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall: {rec:.4f}")

        print(classification_report(
            y_data,
            y_pred,
            target_names=["Sağlıklı", "Hasta"]
        ))

metrics_df = pd.DataFrame(metric_rows)

print("\nTüm metriklerin tablo hali:")
print(metrics_df)

# Recall Analizi - Eğitim ve Doğrulama
recall_plot_df = metrics_df[
    metrics_df["Set"].isin(["Train", "Validation"])
]

plt.figure(figsize=(9, 5))
sns.barplot(
    data=recall_plot_df,
    x="Model",
    y="Recall",
    hue="Set"
)
plt.title("Recall Analizi - Eğitim ve Doğrulama Seti")
plt.ylim(0, 1)
plt.ylabel("Recall")
plt.xlabel("Model")
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("ROC ANALİZİ - EĞİTİM VE DOĞRULAMA")
print("=" * 60)

plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)

for name, model in models.items():
    y_train_prob = model.predict_proba(X_train_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_train, y_train_prob)
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"{name} AUC = {roc_auc:.2f}")

plt.plot([0, 1], [0, 1], "k--")
plt.title("ROC Eğrisi - Eğitim Seti")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.subplot(1, 2, 2)

for name, model in models.items():
    y_val_prob = model.predict_proba(X_val_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_val, y_val_prob)
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"{name} AUC = {roc_auc:.2f}")

plt.plot([0, 1], [0, 1], "k--")
plt.title("ROC Eğrisi - Doğrulama Seti")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("KARA KUTU MODEL AÇIKLANABİLİRLİĞİ")
print("=" * 60)

print(
    "Kara kutu model açıklanabilirliği için ExtraTreesClassifier ile "
    "özellik önem skorları incelenmiştir."
)

print("\nEn etkili özellikler:")
print(feature_importances.head(10))

print(
    "\nBu analiz, modelin karar verirken hangi klinik değişkenlere daha fazla "
    "ağırlık verdiğini göstermektedir. Böylece modelin güvenilirliği ve "
    "yorumlanabilirliği artırılmıştır."
)

print("\n" + "=" * 60)
print("EN İYİ MODELİN TEST SETİ PERFORMANSI")
print("=" * 60)

best_test_pred = best_model.predict(X_test_scaled)
best_test_prob = best_model.predict_proba(X_test_scaled)[:, 1]

best_fpr, best_tpr, _ = roc_curve(y_test, best_test_prob)
best_test_auc = auc(best_fpr, best_tpr)

best_test_accuracy = accuracy_score(y_test, best_test_pred)
best_test_precision = precision_score(y_test, best_test_pred)
best_test_recall = recall_score(y_test, best_test_pred)

print(f"Seçilen model: {best_model_name}")
print(f"Test Accuracy: {best_test_accuracy:.4f}")
print(f"Test Precision: {best_test_precision:.4f}")
print(f"Test Recall: {best_test_recall:.4f}")
print(f"Test ROC-AUC: {best_test_auc:.4f}")

plt.figure(figsize=(6, 5))
plt.plot(
    best_fpr,
    best_tpr,
    label=f"{best_model_name} AUC = {best_test_auc:.2f}"
)
plt.plot([0, 1], [0, 1], "k--")
plt.title("En İyi Model - Test ROC Eğrisi")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("MODEL VE SCALER KAYDETME")
print("=" * 60)

with open(BASE_DIR / "model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open(BASE_DIR / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open(BASE_DIR / "model_info.pkl", "wb") as f:
    pickle.dump(
        {
            "best_model_name": best_model_name,
            "validation_auc": results[best_model_name]["validation_auc"],
            "validation_accuracy": results[best_model_name]["validation_accuracy"],
            "validation_precision": results[best_model_name]["validation_precision"],
            "validation_recall": results[best_model_name]["validation_recall"],
            "test_auc": best_test_auc,
            "test_accuracy": best_test_accuracy,
            "test_precision": best_test_precision,
            "test_recall": best_test_recall,
            "selected_features_selectkbest": selectkbest_features,
            "selected_features_mutual_info": mutual_info_features,
            "selected_features_extratrees": extratrees_features,
            "features": list(X.columns)
        },
        f
    )

print("model.pkl kaydedildi.")
print("scaler.pkl kaydedildi.")
print("model_info.pkl kaydedildi.")

print("\n" + "=" * 60)
print("İŞLEM TAMAMLANDI")
print("=" * 60)

print(f"Seçilen en iyi model: {best_model_name}")
print("Streamlit uygulamasını başlatmak için:")
print("streamlit run app.py")