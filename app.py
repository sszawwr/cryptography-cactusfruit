
import streamlit as st
import tensorflow as tf
import numpy as np
import hashlib
import io
import json

from PIL import Image
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from huggingface_hub import hf_hub_download
from tensorflow.keras.applications.densenet import preprocess_input

st.set_page_config(
    page_title="Cactus Fruit Cryptography",
    page_icon="🔐",
    layout="wide"
)

# Konfigurasi model Hugging Face
MODEL_REPO = "sszawwr/cactusfruit-cryptography"
MODEL_FILE = "best_cactus_densenet201_balanced.keras"

CLASS_NAMES = [
    "Cactus fruit 1",
    "Cactus fruit green 1",
    "Cactus fruit red 1"
]

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE
    )
    return tf.keras.models.load_model(model_path)

# Inisialisasi session
if "crypto_data" not in st.session_state:
    st.session_state.crypto_data = None

st.title("🔐 Cactus Fruit Cryptography")
st.caption("AES-256-GCM | SHA-256 | DenseNet201")
st.divider()

st.subheader("1. Upload gambar")

uploaded_file = st.file_uploader(
    "Pilih gambar Cactus Fruit",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    original_data = uploaded_file.getvalue()
    image = Image.open(io.BytesIO(original_data)).convert("RGB")

    st.image(image, caption="Gambar asli", width=300)

    st.divider()
    st.subheader("2. Enkripsi gambar")

    if st.button("Enkripsi dengan AES-256-GCM"):
        key = get_random_bytes(32)
        cipher = AES.new(key, AES.MODE_GCM)

        ciphertext, tag = cipher.encrypt_and_digest(
            original_data
        )

        st.session_state.crypto_data = {
            "key": key,
            "nonce": cipher.nonce,
            "tag": tag,
            "ciphertext": ciphertext,
            "original_hash": hashlib.sha256(
                original_data
            ).hexdigest()
        }

        st.success("Enkripsi berhasil!")

    data = st.session_state.crypto_data

    if data:
        st.write("Ciphertext berbeda:", data["ciphertext"] != original_data)
        st.write("Ukuran ciphertext:", len(data["ciphertext"]), "byte")

        st.download_button(
            "Download ciphertext",
            data=data["nonce"] + data["tag"] + data["ciphertext"],
            file_name="encrypted_cactus.bin",
            mime="application/octet-stream"
        )

        # Kunci disimpan terpisah dari ciphertext
        key_info = {
            "key": data["key"].hex(),
            "nonce": data["nonce"].hex(),
            "tag": data["tag"].hex()
        }

        st.download_button(
            "Download kunci dan metadata AES",
            data=json.dumps(key_info, indent=4),
            file_name="aes_key_metadata.json",
            mime="application/json"
        )

        st.warning(
            "Simpan file kunci dengan aman. "
            "Jangan membagikannya bersama ciphertext."
        )

        st.divider()
        st.subheader("3. Dekripsi dan verifikasi SHA-256")

        if st.button("Dekripsi dan Verifikasi"):
            try:
                decipher = AES.new(
                    data["key"],
                    AES.MODE_GCM,
                    nonce=data["nonce"]
                )

                decrypted_data = decipher.decrypt_and_verify(
                    data["ciphertext"],
                    data["tag"]
                )

                hash_decrypted = hashlib.sha256(
                    decrypted_data
                ).hexdigest()

                hash_match = (
                    data["original_hash"] == hash_decrypted
                )

                st.success("Dekripsi berhasil!")
                st.write("SHA-256 cocok:", hash_match)
                st.code(hash_decrypted)

                restored = Image.open(
                    io.BytesIO(decrypted_data)
                ).convert("RGB")

                st.image(
                    restored,
                    caption="Gambar hasil dekripsi",
                    width=300
                )

                st.download_button(
                    "Download gambar hasil dekripsi",
                    data=decrypted_data,
                    file_name="decrypted_cactus.png",
                    mime="image/png"
                )

                st.divider()
                st.subheader("4. Klasifikasi DenseNet201")

                with st.spinner("Memuat model dan melakukan prediksi..."):
                    img = restored.resize((224, 224))
                    arr = np.array(img, dtype=np.float32)
                    arr = np.expand_dims(arr, axis=0)
                    arr = preprocess_input(arr)

                    model = load_model()
                    prediction = model.predict(
                        arr, verbose=0
                    )

                predicted_class = CLASS_NAMES[
                    np.argmax(prediction)
                ]

                confidence = float(
                    np.max(prediction)
                ) * 100

                st.success(
                    f"Hasil klasifikasi: {predicted_class}"
                )

                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

            except ValueError:
                st.error(
                    "Dekripsi gagal! Integritas ciphertext "
                    "tidak valid."
                )
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

