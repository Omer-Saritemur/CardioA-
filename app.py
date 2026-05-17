import streamlit as st
import numpy as np
import pickle
from pathlib import Path

st.set_page_config(
    page_title="CardioAI | Kalp Risk Analizi",
    page_icon="🫀",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: #F6F8FC;
}

.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(135deg, #0F172A, #2563EB);
    padding: 34px;
    border-radius: 28px;
    color: white;
    margin-bottom: 26px;
}

.hero h1 {
    font-size: 40px;
    font-weight: 900;
    margin-bottom: 8px;
}

.hero p {
    color: #DBEAFE;
    font-size: 17px;
    margin-bottom: 0;
}

.info-strip {
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #1E3A8A;
    padding: 16px 20px;
    border-radius: 18px;
    margin-bottom: 22px;
    font-size: 15px;
}

.section-card {
    background: white;
    padding: 24px;
    border-radius: 24px;
    border: 1px solid #E5E7EB;
    box-shadow: 0 8px 22px rgba(16, 24, 40, 0.06);
    margin-bottom: 18px;
}

.section-title {
    font-size: 22px;
    font-weight: 850;
    color: #101828;
    margin-bottom: 4px;
}

.section-subtitle {
    font-size: 15px;
    color: #667085;
    margin-bottom: 18px;
}

.summary-card {
    background: white;
    padding: 24px;
    border-radius: 26px;
    border: 1px solid #E5E7EB;
    box-shadow: 0 8px 22px rgba(16, 24, 40, 0.06);
    position: sticky;
    top: 20px;
}

.summary-title {
    font-size: 23px;
    font-weight: 850;
    color: #101828;
    margin-bottom: 8px;
}

.summary-desc {
    color: #667085;
    font-size: 14px;
    margin-bottom: 14px;
}

.summary-row {
    display: flex;
    justify-content: space-between;
    padding: 11px 0;
    border-bottom: 1px solid #EEF2F6;
    color: #475467;
    font-size: 15px;
}

.summary-row b {
    color: #101828;
}

.action-card {
    background: linear-gradient(135deg, #EFF6FF, #FFFFFF);
    padding: 22px;
    border-radius: 24px;
    border: 1px solid #BFDBFE;
    margin-top: 16px;
}

.result-high {
    background: linear-gradient(135deg, #FFF1F2, #FFFFFF);
    border: 2px solid #FDA4AF;
}

.result-low {
    background: linear-gradient(135deg, #ECFDF5, #FFFFFF);
    border: 2px solid #86EFAC;
}

.result-title-high {
    font-size: 32px;
    font-weight: 900;
    color: #BE123C;
}

.result-title-low {
    font-size: 32px;
    font-weight: 900;
    color: #047857;
}

.percent-high {
    font-size: 54px;
    font-weight: 900;
    color: #BE123C;
    text-align: center;
}

.percent-low {
    font-size: 54px;
    font-weight: 900;
    color: #047857;
    text-align: center;
}

.note-box {
    background: #F8FAFC;
    padding: 17px;
    border-radius: 18px;
    border-left: 6px solid #2563EB;
    color: #334155;
    margin-top: 12px;
}

.warning-box {
    background: #FFFBEB;
    padding: 16px;
    border-radius: 18px;
    border-left: 6px solid #F59E0B;
    color: #92400E;
    margin-top: 18px;
}

.help-text {
    color: #667085;
    font-size: 13px;
    margin-top: -8px;
    margin-bottom: 8px;
}

div.stButton > button:first-child {
    background: linear-gradient(135deg, #2563EB, #1E40AF);
    color: white;
    border: none;
    border-radius: 16px;
    height: 58px;
    font-size: 17px;
    font-weight: 850;
    box-shadow: 0 10px 22px rgba(37, 99, 235, 0.32);
}

div.stButton > button:first-child:hover {
    background: linear-gradient(135deg, #1D4ED8, #1E3A8A);
    color: white;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E5E7EB;
    border-radius: 18px;
    padding: 16px;
    box-shadow: 0 8px 18px rgba(16, 24, 40, 0.05);
}
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    with open(BASE_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)

    with open(BASE_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler

model, scaler = load_model()

st.markdown("""
<div class="hero">
    <h1>🫀 CardioAI Kalp Risk Analizi</h1>
    <p>Hasta bilgilerini girerek kalp hastalığı riskini kullanıcı dostu bir panel üzerinden analiz edin.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-strip">
    ℹ️ Bu panel, girilen hasta değerlerini makine öğrenmesi modeliyle değerlendirir. 
    Sonuçlar eğitim ve karar destek amacıyla sunulur.
</div>
""", unsafe_allow_html=True)

left, right = st.columns([2.1, 1])

with left:
    st.markdown("""
    <div class="section-card">
        <div class="section-title">1. Hasta Bilgileri</div>
        <div class="section-subtitle">Hastanın temel bilgilerini girin.</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        age = st.slider("Yaş", 20, 100, 52)
        st.markdown('<div class="help-text">Hastanın yaş aralığını seçin.</div>', unsafe_allow_html=True)

    with c2:
        sex = st.radio(
            "Cinsiyet",
            options=[1, 0],
            format_func=lambda x: "Erkek" if x == 1 else "Kadın",
            horizontal=True
        )
        st.markdown('<div class="help-text">Modelin kullandığı cinsiyet bilgisidir.</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="section-card">
        <div class="section-title">2. Temel Sağlık Değerleri</div>
        <div class="section-subtitle">Tansiyon, kolesterol ve kan şekeri bilgilerini girin.</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        trestbps = st.number_input("Tansiyon", 90, 200, 120)
        st.markdown('<div class="help-text">İstirahat halindeki kan basıncı.</div>', unsafe_allow_html=True)

    with c2:
        chol = st.number_input("Kolesterol", 100, 600, 325)
        st.markdown('<div class="help-text">Serum kolesterol değeri.</div>', unsafe_allow_html=True)

    with c3:
        fbs = st.toggle("Kan şekeri yüksek mi?")
        fbs_val = 1 if fbs else 0
        st.markdown('<div class="help-text">Açlık kan şekeri 120 mg/dl üzerindeyse açın.</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="section-card">
        <div class="section-title">3. Kalp Bulguları</div>
        <div class="section-subtitle">Göğüs ağrısı ve EKG bilgilerini seçin.</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        cp = st.selectbox(
            "Göğüs ağrısı tipi",
            [0, 1, 2, 3],
            format_func=lambda x: {
                0: "0 - Tipik angina",
                1: "1 - Atipik angina",
                2: "2 - Angina dışı ağrı",
                3: "3 - Belirti yok"
            }[x],
            index=2
        )

    with c2:
        restecg = st.selectbox(
            "EKG sonucu",
            [0, 1, 2],
            format_func=lambda x: {
                0: "0 - Normal",
                1: "1 - Hafif anormallik",
                2: "2 - Belirgin anormallik"
            }[x]
        )

    st.markdown("""
    <div class="section-card">
        <div class="section-title">4. Efor Testi</div>
        <div class="section-subtitle">Egzersiz sırasında oluşan bulguları girin.</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        thalach = st.slider("Maksimum kalp hızı", 70, 220, 172)

    with c2:
        exang = st.toggle("Egzersizde ağrı oldu mu?")
        exang_val = 1 if exang else 0

    with c3:
        oldpeak = st.number_input("ST depresyonu", 0.0, 6.0, 0.2, step=0.1)

    st.markdown("""
    <div class="section-card">
        <div class="section-title">5. Ek Klinik Bilgiler</div>
        <div class="section-subtitle">Son klinik parametreleri seçin.</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        slope = st.selectbox(
            "ST eğimi",
            [0, 1, 2],
            format_func=lambda x: {
                0: "0 - Yükselen",
                1: "1 - Düz",
                2: "2 - Aşağı eğimli"
            }[x],
            index=1
        )

    with c2:
        ca = st.selectbox("Damar sayısı", [0, 1, 2, 3])

    with c3:
        thal = st.selectbox(
            "Thal değeri",
            [1, 2, 3],
            format_func=lambda x: {
                1: "1 - Normal",
                2: "2 - Sabit defekt",
                3: "3 - Geri döndürülebilir defekt"
            }[x],
            index=1
        )

with right:
    st.markdown(f"""
    <div class="summary-card">
        <div class="summary-title">Hasta Özeti</div>
        <div class="summary-desc">Analiz öncesi girilen değerlerin kısa özeti.</div>
        <div class="summary-row"><span>Yaş</span><b>{age}</b></div>
        <div class="summary-row"><span>Cinsiyet</span><b>{"Erkek" if sex == 1 else "Kadın"}</b></div>
        <div class="summary-row"><span>Tansiyon</span><b>{trestbps}</b></div>
        <div class="summary-row"><span>Kolesterol</span><b>{chol}</b></div>
        <div class="summary-row"><span>Maks. kalp hızı</span><b>{thalach}</b></div>
        <div class="summary-row"><span>Egzersiz ağrısı</span><b>{"Var" if exang_val == 1 else "Yok"}</b></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="action-card">
        <h3 style="margin-bottom:8px;">Analiz Hazır</h3>
        <p style="color:#475467; font-size:15px;">
            Bilgiler girildikten sonra aşağıdaki buton ile risk değerlendirmesini başlatabilirsiniz.
        </p>
    </div>
    """, unsafe_allow_html=True)

    analyze_button = st.button("🧠 Kalp Riskini Analiz Et", use_container_width=True)

st.divider()

if not analyze_button:
    c1, c2, c3 = st.columns(3)

    c1.metric("Girilen Parametre", "13")
    c2.metric("Model Durumu", "Hazır")
    c3.metric("Sonuç", "Bekleniyor")

    st.markdown("""
    <div class="warning-box">
        ⚠️ Bu uygulama doktor yerine geçmez. Sonuçlar yalnızca eğitim ve karar destek amacıyla kullanılmalıdır.
    </div>
    """, unsafe_allow_html=True)

else:
    input_data = np.array([[
        age, sex, cp, trestbps, chol, fbs_val,
        restecg, thalach, exang_val, oldpeak,
        slope, ca, thal
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    risk_percent = probability * 100
    healthy_percent = (1 - probability) * 100

    st.markdown("## 📊 Analiz Sonucu")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Yaş", age)
    m2.metric("Kolesterol", chol)
    m3.metric("Tansiyon", trestbps)
    m4.metric("Maks. Nabız", thalach)

    if prediction == 1:
        col1, col2 = st.columns([1.4, 1])

        with col1:
            st.markdown("""
            <div class="section-card result-high">
                <div class="result-title-high">🚨 Yüksek Risk Görünüyor</div>
                <p style="color:#475467; font-size:17px;">
                    Girilen değerlere göre model kalp hastalığı riskiyle ilişkili bulgular tespit etti.
                </p>
                <div class="note-box">
                    Hastanın kardiyoloji uzmanı tarafından değerlendirilmesi önerilir.
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="section-card">
                <p style="text-align:center; color:#64748B; font-weight:700;">Risk Olasılığı</p>
                <div class="percent-high">% {risk_percent:.1f}</div>
            </div>
            """, unsafe_allow_html=True)
            st.progress(int(risk_percent))

    else:
        col1, col2 = st.columns([1.4, 1])

        with col1:
            st.markdown("""
            <div class="section-card result-low">
                <div class="result-title-low">✅ Düşük Risk Görünüyor</div>
                <p style="color:#475467; font-size:17px;">
                    Girilen değerlere göre model belirgin bir kalp hastalığı riski tespit etmedi.
                </p>
                <div class="note-box">
                    Sonuç olumlu görünse de nihai değerlendirme doktor tarafından yapılmalıdır.
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="section-card">
                <p style="text-align:center; color:#64748B; font-weight:700;">Sağlıklı Görünme Olasılığı</p>
                <div class="percent-low">% {healthy_percent:.1f}</div>
            </div>
            """, unsafe_allow_html=True)
            st.progress(int(healthy_percent))

    st.markdown("""
    <div class="warning-box">
        ⚠️ Bu sonuç kesin tanı değildir. Gerçek klinik karar için doktor değerlendirmesi gerekir.
    </div>
    """, unsafe_allow_html=True)