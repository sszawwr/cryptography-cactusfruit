import streamlit as st
import tensorflow as tf
import numpy as np
import hashlib
import io
import os

from PIL import Image
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from tensorflow.keras.applications.densenet import preprocess_input

st.set_page_config(
    page_title="Cactus Fruit Cryptography",
    page_icon="🔐",
    layout="wide"
)

MODEL_PATH = "best_cactus_densenet201_balanced.keras"

CLASS_NAMES = [
    "Cactus fruit 1",
    "Cactus fruit green 1",
    "Cactus fruit red 1"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

st.title("🔐 Cactus Fruit Cryptography")
st.write("Secure Image Encryption and Classification")
st.divider()

uploaded_file = st.file_uploader(
    "Upload gambar Cactus Fruit",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    original_data = uploaded_file.getvalue()
    image = Image.open(io.BytesIO(original_data)).convert("RGB")

    st.subheader("Gambar asli")
    st.image(image, width=300)

    if st.button("Enkripsi dan Klasifikasi", type="primary"):
        try:
            key = get_random_bytes(32)

            cipher = AES.new(key, AES.MODE_GCM)
            ciphertext, tag = cipher.encrypt_and_digest(original_data)

            decipher = AES.new(
                key, AES.MODE_GCM, nonce=cipher.nonce
            )
            decrypted_data = decipher.decrypt_and_verify(
                ciphertext, tag
            )

            hash_original = hashlib.sha256(original_data).hexdigest()
            hash_decrypted = hashlib.sha256(decrypted_data).hexdigest()

            restored = Image.open(
                io.BytesIO(decrypted_data)
            ).convert("RGB")

            img = restored.resize((224, 224))
            arr = np.array(img, dtype=np.float32)
            arr = np.expand_dims(arr, axis=0)
            arr = preprocess_input(arr)

            model = load_model()
            prediction = model.predict(arr, verbose=0)

            predicted_class = CLASS_NAMES[np.argmax(prediction)]
            confidence = float(np.max(prediction)) * 100

            st.success("Enkripsi dan dekripsi berhasil!")

            st.subheader("Hasil Kriptografi")
            st.write("Ciphertext berbeda:", ciphertext != original_data)
            st.write("Dekripsi berhasil:", decrypted_data == original_data)
            st.write("SHA-256 cocok:", hash_original == hash_decrypted)
            st.write("SHA-256:", hash_original)

            st.subheader("Hasil Klasifikasi")
            st.success(f"Prediksi: {predicted_class}")
            st.metric("Confidence", f"{confidence:.2f}%")

            st.download_button(
                "Download gambar terenkripsi",
                data=cipher.nonce + tag + ciphertext,
                file_name="encrypted_cactus.bin",
                mime="application/octet-stream"
            )

            st.download_button(
                "Download gambar hasil dekripsi",
                data=decrypted_data,
                file_name="decrypted_cactus.png",
                mime="image/png"
            )

            st.info(
                "Kunci AES dibuat secara acak untuk setiap proses. "
                "Simpan kunci dan nonce secara aman jika ingin "
                "melakukan dekripsi kembali di luar sesi ini."
            )

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")
