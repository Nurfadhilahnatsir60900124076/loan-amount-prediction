
from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

# ==============================
# KONFIGURASI APLIKASI
# ==============================

st.set_page_config(
    page_title="Loan Amount Prediction",
    page_icon="💰",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "loan_amount_pipeline.pkl"


# ==============================
# MEMUAT MODEL
# ==============================

@st.cache_resource
def load_model(path):
    return joblib.load(path)


try:
    paket = load_model(MODEL_PATH)

    model = paket["pipeline"]
    model_name = paket["model_name"]
    metrics = paket["metrics"]
    features = paket["features"]
    numeric_ranges = paket["numeric_ranges"]

except FileNotFoundError:
    st.error(
        "File model loan_amount_pipeline.pkl "
        "tidak ditemukan. Pastikan file berada "
        "satu folder dengan aplikasi."
    )
    st.stop()

except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()


# ==============================
# TAMPILAN APLIKASI
# ==============================

st.title("💰 Loan Amount Prediction")

st.write(
    "Aplikasi prediksi jumlah pinjaman berdasarkan "
    "karakteristik dan informasi pemohon."
)

st.divider()

st.subheader("Data Pemohon")

# Input kategorikal
gender = st.selectbox(
    "Jenis Kelamin",
    ["Male", "Female"]
)

married = st.selectbox(
    "Status Pernikahan",
    ["Yes", "No"]
)

dependents = st.selectbox(
    "Jumlah Tanggungan",
    ["0", "1", "2", "3+"]
)

education = st.selectbox(
    "Pendidikan",
    ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Status Pekerjaan Mandiri",
    ["Yes", "No"]
)

# Input numerik
applicant_income = st.number_input(
    "Penghasilan Pemohon",
    min_value=0,
    value=5000,
    step=100
)

coapplicant_income = st.number_input(
    "Penghasilan Pemohon Bersama",
    min_value=0.0,
    value=1500.0,
    step=100.0
)

loan_term = st.number_input(
    "Jangka Waktu Pinjaman",
    min_value=1.0,
    max_value=480.0,
    value=360.0,
    step=12.0
)

credit_history = st.selectbox(
    "Riwayat Kredit",
    [1.0, 0.0],
    format_func=lambda x: (
        "Memiliki riwayat kredit baik"
        if x == 1.0
        else "Tidak memiliki riwayat kredit baik"
    )
)

property_area = st.selectbox(
    "Wilayah Properti",
    ["Urban", "Semiurban", "Rural"]
)


# ==============================
# PREDIKSI
# ==============================

if st.button("Prediksi Jumlah Pinjaman"):

    if applicant_income < 0 or coapplicant_income < 0:
        st.error("Penghasilan tidak boleh negatif.")

    elif loan_term <= 0:
        st.error("Jangka waktu pinjaman harus lebih dari 0.")

    else:

        input_data = pd.DataFrame(
            [{
                "Gender": gender,
                "Married": married,
                "Dependents": dependents,
                "Education": education,
                "Self_Employed": self_employed,
                "ApplicantIncome": applicant_income,
                "CoapplicantIncome": coapplicant_income,
                "Loan_Amount_Term": loan_term,
                "Credit_History": credit_history,
                "Property_Area": property_area
            }],
            columns=features
        )

        # Memeriksa rentang data numerik
        luar_rentang = []

        for kolom, rentang in numeric_ranges.items():

            nilai = float(input_data.iloc[0][kolom])

            if not rentang["min"] <= nilai <= rentang["max"]:
                luar_rentang.append(kolom)

        if luar_rentang:
            st.warning(
                "Nilai berikut berada di luar rentang "
                "data pelatihan: "
                + ", ".join(luar_rentang)
                + ". Prediksi perlu ditafsirkan dengan hati-hati."
            )

        try:

            hasil = float(model.predict(input_data)[0])

            hasil = max(0.0, hasil)

            st.divider()
            st.subheader("Hasil Prediksi")

            st.metric(
                "Estimasi Jumlah Pinjaman",
                f"{hasil:.2f}"
            )

            st.success(
                "Prediksi jumlah pinjaman berhasil dilakukan."
            )

            st.caption(
                "Satuan mengikuti skala LoanAmount "
                "pada dataset yang digunakan."
            )

            # Visualisasi penghasilan pemohon
            grafik = pd.DataFrame(
                {
                    "Penghasilan": [
                        applicant_income,
                        coapplicant_income
                    ]
                },
                index=[
                    "Pemohon",
                    "Pemohon Bersama"
                ]
            )

            st.subheader("Grafik Penghasilan Pemohon")
            st.bar_chart(grafik)

        except Exception as e:

            st.error(
                f"Prediksi gagal dilakukan: {e}"
            )


# ==============================
# INFORMASI MODEL
# ==============================

st.divider()

st.subheader("Informasi Model")

st.write(f"**Algoritma:** {model_name}")
st.write("**Dataset:** Loan Prediction Problem Dataset")
st.write("**Target:** LoanAmount")
st.write(f"**Jumlah fitur:** {len(features)}")

st.write("**Evaluasi Model:**")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{metrics['MAE']:.2f}")
col2.metric("RMSE", f"{metrics['RMSE']:.2f}")
col3.metric("R²", f"{metrics['R2']:.3f}")

st.caption(
    "Model menggunakan preprocessing pipeline "
    "yang telah disimpan menggunakan Joblib."
)
