import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Prediksi Bunga Iris",
    page_icon="🌸",
    layout="centered",
)

# CSS tambahan biar tampilan lebih rapi & clean
st.markdown(
    """
    <style>
        .main .block-container {
            max-width: 720px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .hero-box {
            background: linear-gradient(135deg, #f0fdf4 0%, #eff6ff 100%);
            border: 1px solid #dbeafe;
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 20px;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 4px 0;
        }
        .hero-sub {
            font-size: 0.92rem;
            color: #475569;
            margin: 0;
        }
        div.stButton > button[kind="primary"] {
            border-radius: 10px;
            padding: 0.6rem 1rem;
            font-weight: 600;
        }
        .result-card {
            background-color: #f8fafc;
            border: 1px solid #cbd5e1;
            border-left: 5px solid #16a34a;
            border-radius: 12px;
            padding: 16px 20px;
            margin-top: 14px;
            margin-bottom: 14px;
        }
        .result-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748b;
            margin-bottom: 2px;
        }
        .result-species {
            font-size: 1.45rem;
            font-weight: 700;
            color: #15803d;
            margin: 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load("model_iris.pkl")


model = load_model()

st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🌸 Klasifikasi Bunga Iris</p>
        <p class="hero-sub">Model: Gaussian Naive Bayes (Skenario 70:30) • Input ukuran sepal & petal dalam cm</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2, gap="medium")

with col1:
    sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=15.0, value=5.1, step=0.1)
    petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=15.0, value=1.4, step=0.1)

with col2:
    sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=15.0, value=3.5, step=0.1)
    petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=15.0, value=0.2, step=0.1)

st.write("")

if st.button("Prediksi Spesies", type="primary", use_container_width=True):
    fitur = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediksi = model.predict(fitur)[0]

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Hasil Prediksi</div>
            <p class="result-species">{prediksi}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(fitur)[0]
        kelas = getattr(model, "classes_", ["Iris-setosa", "Iris-versicolor", "Iris-virginica"])
        st.markdown("**Probabilitas tiap kelas:**")
        for nama_kelas, skor in zip(kelas, proba):
            persen = float(skor)
            st.progress(min(max(persen, 0.0), 1.0), text=f"{nama_kelas} — {persen * 100:.2f}%")