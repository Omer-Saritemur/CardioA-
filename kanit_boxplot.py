import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Dosya yolunu belirle
BASE_DIR = Path(__file__).resolve().parent
column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']

# Ham veriyi oku
df = pd.read_csv(BASE_DIR / 'processed.cleveland.data', names=column_names, na_values='?')

# Grafik alanını hazırla (Yan yana iki grafik: Temizlik öncesi ve sonrası)
plt.figure(figsize=(12, 6))

# 1. Grafik: Temizlik ÖNCESİ (Ham Veri)
plt.subplot(1, 2, 1)
sns.boxplot(y=df['chol'], color='salmon')
plt.title("TEMİZLİK ÖNCESİ\nKolesterol Aykırı Değerler")

# Veriyi temizleyelim (IQR Yöntemi)
Q1 = df['chol'].quantile(0.25)
Q3 = df['chol'].quantile(0.75)
IQR = Q3 - Q1
df_cleaned = df[(df['chol'] >= Q1 - 1.5 * IQR) & (df['chol'] <= Q3 + 1.5 * IQR)]

# 2. Grafik: Temizlik SONRASI (Temiz Veri)
plt.subplot(1, 2, 2)
sns.boxplot(y=df_cleaned['chol'], color='lightgreen')
plt.title("TEMİZLİK SONRASI\nKolesterol Temizlenmiş Hali")

plt.tight_layout()
plt.show()