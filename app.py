"""Web hanya MEMUAT model yang sudah jadi (.pkl). Tidak ada training di sini."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
FITUR = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
LABEL_FITUR = {
    'SepalLengthCm': 'Panjang Sepal (cm)',
    'SepalWidthCm': 'Lebar Sepal (cm)',
    'PetalLengthCm': 'Panjang Petal (cm)',
    'PetalWidthCm': 'Lebar Petal (cm)',
}
# emoji, gradien, warna batang per spesies
TEMA = {
    'Iris-setosa': ('🌸', 'linear-gradient(135deg,#ec4899,#8b5cf6)', '#ec4899'),
    'Iris-versicolor': ('🌼', 'linear-gradient(135deg,#3b82f6,#06b6d4)', '#3b82f6'),
    'Iris-virginica': ('🌺', 'linear-gradient(135deg,#10b981,#84cc16)', '#10b981'),
}

st.set_page_config(page_title="Klasifikasi Iris Naive Bayes", page_icon="🌸", layout="centered")

st.markdown("""
<style>
.block-container { padding-top: 2rem; max-width: 820px; }
.hero { background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
        border-radius: 20px; padding: 2rem 1.5rem; text-align: center; color: #fff;
        margin-bottom: 1.5rem; box-shadow: 0 10px 30px rgba(99,102,241,.35); }
.hero h1 { color: #fff; margin: 0; font-size: 2.1rem; font-weight: 800; }
.hero p  { margin: .4rem 0 0; opacity: .92; font-size: .95rem; }
.badges { display:flex; gap:.5rem; justify-content:center; flex-wrap:wrap; margin-top:.9rem; }
.badge  { background: rgba(255,255,255,.22); border-radius: 999px;
          padding: .25rem .8rem; font-size: .78rem; font-weight: 600; }
.stat-row { display:flex; gap:.8rem; margin: .5rem 0 1rem; }
.stat { flex:1; border-radius: 14px; padding: .9rem 1rem; text-align:center;
        background: rgba(99,102,241,.10); border: 1px solid rgba(99,102,241,.25); }
.stat .v { font-size: 1.6rem; font-weight: 800; color: #6366f1; line-height: 1.1; }
.stat .l { font-size: .75rem; opacity: .75; margin-top: .15rem; }
.hasil { border-radius: 18px; padding: 1.6rem; text-align:center; color:#fff;
         margin: 1rem 0 .5rem; box-shadow: 0 8px 24px rgba(0,0,0,.18); }
.hasil .emoji { font-size: 3rem; line-height: 1; }
.hasil .judul { font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; opacity:.85; margin-top:.4rem; }
.hasil .nama  { font-size: 1.9rem; font-weight: 800; margin-top: .1rem; }
.prob { margin: .55rem 0; }
.prob .baris { display:flex; justify-content:space-between; font-size:.85rem; font-weight:600; margin-bottom:.2rem; }
.prob .track { background: rgba(128,128,128,.2); border-radius: 999px; height: 12px; overflow:hidden; }
.prob .isi   { height: 100%; border-radius: 999px; }
div.stButton > button { width: 100%; border: none; border-radius: 12px; padding: .7rem 1rem;
    font-weight: 700; font-size: 1rem; color: #fff;
    background: linear-gradient(135deg,#6366f1,#8b5cf6); box-shadow: 0 4px 14px rgba(99,102,241,.4); }
div.stButton > button:hover { color:#fff; }
.stTabs [data-baseweb="tab"] { font-weight: 700; }
.footer { text-align:center; font-size:.78rem; opacity:.6; margin-top:2rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def muat_semua():
    hasil = json.loads((BASE / 'hasil_eksperimen.json').read_text())
    rentang = hasil.pop('_rentang_fitur')
    model = {nama: joblib.load(BASE / info['file_model']) for nama, info in hasil.items()}
    return model, hasil, rentang


try:
    model_per_skenario, hasil, rentang = muat_semua()
except FileNotFoundError:
    st.error("File model tidak ditemukan. Jalankan train_model.py dulu, "
             "lalu taruh semua file .pkl dan hasil_eksperimen.json di folder yang sama dengan app.py.")
    st.stop()

st.markdown("""
<div class="hero">
    <h1>🌸 Klasifikasi Bunga Iris</h1>
    <p>Prediksi spesies bunga dari ukuran sepal dan petal</p>
    <div class="badges">
        <span class="badge">Gaussian Naive Bayes</span>
        <span class="badge">3 Skenario Split</span>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🔮 Prediksi", "📊 Hasil Eksperimen"])

with tab1:
    skenario = st.selectbox("Pilih model (rasio Train : Test)", list(hasil))
    info = hasil[skenario]
    model = model_per_skenario[skenario]

    st.markdown(f"""
    <div class="stat-row">
        <div class="stat"><div class="v">{skenario}</div><div class="l">Rasio Train:Test</div></div>
        <div class="stat"><div class="v">Gaussian</div><div class="l">Jenis Naive Bayes</div></div>
        <div class="stat"><div class="v">{info['akurasi']['Gaussian']:.1%}</div><div class="l">Akurasi data uji</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("##### Masukkan ukuran bunga")
    c1, c2 = st.columns(2)
    nilai = []
    for i, f in enumerate(FITUR):
        lo, hi = rentang[f]
        kolom = c1 if i % 2 == 0 else c2
        nilai.append(kolom.slider(LABEL_FITUR[f], lo, hi, round((lo + hi) / 2, 1), 0.1))

    if st.button("Prediksi Sekarang"):
        data = pd.DataFrame([nilai], columns=FITUR)
        prediksi = model.predict(data)[0]
        proba = model.predict_proba(data)[0]

        emoji, gradien, _ = TEMA.get(prediksi, ('🌷', 'linear-gradient(135deg,#6366f1,#8b5cf6)', '#6366f1'))
        st.markdown(f"""
        <div class="hasil" style="background:{gradien}">
            <div class="emoji">{emoji}</div>
            <div class="judul">Hasil prediksi</div>
            <div class="nama">{prediksi.replace('Iris-', '').capitalize()}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("##### Probabilitas tiap kelas")
        bar = ""
        for kelas, p in zip(model.classes_, proba):
            warna = TEMA.get(kelas, ('', '', '#6366f1'))[2]
            bar += f"""
            <div class="prob">
                <div class="baris"><span>{kelas.replace('Iris-', '').capitalize()}</span><span>{p:.1%}</span></div>
                <div class="track"><div class="isi" style="width:{p*100:.1f}%;background:{warna}"></div></div>
            </div>"""
        st.markdown(bar, unsafe_allow_html=True)

with tab2:
    st.markdown("##### Akurasi tiap jenis Naive Bayes per skenario")
    tabel = pd.DataFrame([
        {'Skenario': i + 1, 'Rasio Train:Test': nama,
         'Gaussian': round(h['akurasi']['Gaussian'], 4),
         'Multinomial': round(h['akurasi']['Multinomial'], 4),
         'Bernoulli': round(h['akurasi']['Bernoulli'], 4)}
        for i, (nama, h) in enumerate(hasil.items())
    ])
    st.dataframe(tabel, hide_index=True, width='stretch')
    st.caption("Hasil dihitung saat training (train_model.py), bukan di web. "
               "Web memakai Gaussian karena akurasinya paling tinggi.")

    st.markdown("##### Perbandingan akurasi")
    grafik = tabel.set_index('Rasio Train:Test')[['Gaussian', 'Multinomial', 'Bernoulli']]
    grafik.index.name = 'Rasio'  # nama dengan titik dua bikin grafik error
    st.bar_chart(grafik)

st.markdown('<div class="footer">Dibuat dengan Streamlit & scikit-learn</div>', unsafe_allow_html=True)
