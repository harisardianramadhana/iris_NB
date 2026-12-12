"""
Jalankan SEKALI di laptop (bukan di web):  python train_model.py
Hasil: 3 model GaussianNB (satu per skenario split) + hasil_eksperimen.json.
Multinomial dan Bernoulli ikut dihitung hanya untuk tabel perbandingan di web.
File-file ini yang di-upload ke GitHub bersama app.py.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB

FITUR = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
SKENARIO = {'80:20': 0.2, '70:30': 0.3, '60:40': 0.4}
JENIS = {'Gaussian': GaussianNB, 'Multinomial': MultinomialNB, 'Bernoulli': BernoulliNB}

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'Iris.csv')
x, y = df[FITUR], df['Species']  # sama seperti notebook: tanpa scaling

hasil = {}
for nama, ts in SKENARIO.items():
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=ts, random_state=0)

    akurasi = {}
    for jenis, kelas in JENIS.items():
        model = kelas().fit(x_train, y_train)
        akurasi[jenis] = accuracy_score(y_test, model.predict(x_test))
        if jenis == 'Gaussian':  # model inilah yang dipakai di web
            file_model = f"nb_{nama.replace(':', '_')}.pkl"
            joblib.dump(model, file_model)

    hasil[nama] = {'akurasi': akurasi, 'file_model': file_model}
    print(nama, {k: round(v, 4) for k, v in akurasi.items()}, '->', file_model)

hasil['_rentang_fitur'] = {f: [float(x[f].min()), float(x[f].max())] for f in FITUR}
Path('hasil_eksperimen.json').write_text(json.dumps(hasil, indent=2))
print("Selesai. Upload semua file .pkl dan hasil_eksperimen.json ke repo.")
