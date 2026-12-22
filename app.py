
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


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Cactus Fruit Cryptography",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# CUSTOM CSS - DARK NAVY CYBERSECURITY
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #142c52 0%, transparent 40%),
        radial-gradient(ellipse at 90% 10%, #102b42 0%, transparent 35%),
        #080f1e;
    color: #e7efff;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1200px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}

h1, h2, h3, p, label {
    font-family: 'Inter', sans-serif !important;
}

.hero {
    background: linear-gradient(120deg, #142b50, #10233c 65%, #123d55);
    border: 1px solid #29476b;
    border-radius: 22px;
    padding: 38px 40px;
    margin-bottom: 28px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.25);
}

.hero-tag {
    color: #5ddcff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    color: #ffffff;
    font-size: 35px;
    font-weight: 800;
    margin: 12px 0 8px 0;
}

.hero p {
    color: #b6c8e3;
    font-size: 14px;
    margin-bottom: 0;
}

.section-title {
    color: #f1f6ff;
    font-size: 21px;
    font-weight: 700;
    margin-top: 18px;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #91a6c5;
    font-size: 13px;
    margin-bottom: 18px;
}

.info-card {
    background: linear-gradient(145deg, #14233b, #101c30);
    border: 1px solid #263c5c;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 14px;
}

.info-label {
    color: #91a8c9;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 8px;
}

.info-value {
    color: #f4f8ff;
    font-size: 21px;
    font-weight: 700;
}

.info-caption {
    color: #8298b8;
    font-size: 12px;
    margin-top: 5px;
}

.status-card {
    background: #102d35;
    border: 1px solid #176b69;
    border-radius: 12px;
    padding: 15px 18px;
    color: #77f0d2;
    margin: 12px 0;
}

.step-number {
    display: inline-block;
    background: #173d68;
    color: #65d9ff;
    border: 1px solid #28618e;
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 10px;
}

div.stButton > button {
    background: linear-gradient(100deg, #1676d2, #13a6c5);
    color: white;
    border: 0;
    border-radius: 10px;
    padding: 11px 22px;
    font-weight: 700;
    min-height: 44px;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: linear-gradient(100deg, #238be9, #20c2dc);
    color: white;
    border: 0;
    box-shadow: 0 0 20px rgba(31,166,220,0.25);
}

div.stDownloadButton > button {
    background: #172b47;
    color: #bcecff;
    border: 1px solid #315477;
    border-radius: 9px;
    font-weight: 600;
}

div.stDownloadButton > button:hover {
    background: #203c60;
    color: white;
    border-color: #50c9ee;
}

[data-testid="stFileUploader"] {
    background: #111f35;
    border: 1px dashed #39729c;
    border-radius: 14px;
    padding: 14px;
}

[data-testid="stMetric"] {
    background: #14243c;
    border: 1px solid #294365;
    border-radius: 13px;
    padding: 17px;
}

[data-testid="stMetricLabel"] {
    color: #9db2d0;
}

[data-testid="stMetricValue"] {
    color: #ffffff;
}

hr {
    border-color: #263b58;
    margin: 30px 0;
}

.footer {
    text-align: center;
    color: #6f86a7;
    font-size: 12px;
    border-top: 1px solid #233650;
    padding-top: 22px;
    margin-top: 45px;
}

div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #1676d2, #25c5df);
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL CONFIGURATION
# =========================================================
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


# =========================================================
# SESSION STATE
# =========================================================
if "crypto_data" not in st.session_state:
    st.session_state.crypto_data = None

if "upload_hash" not in st.session_state:
    st.session_state.upload_hash = None

if "decryption_result" not in st.session_state:
    st.session_state.decryption_result = None


# =========================================================
# HERO HEADER
# =========================================================
st.markdown("""
<div class="hero">
    <div class="hero-tag">SECURE IMAGE PROCESSING SYSTEM</div>
    <h1>🔐 Cactus Fruit Cryptography</h1>
    <p>
        Secure image encryption, integrity verification, and
        intelligent cactus fruit classification.
    </p>
    <br>
    <span style="color:#68dcff;font-size:13px;font-weight:700;">
        AES-256-GCM &nbsp; • &nbsp; SHA-256 &nbsp; • &nbsp; DenseNet201
    </span>
</div>
""", unsafe_allow_html=True)


# =========================================================
# ALGORITHM OVERVIEW
# =========================================================
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">ENCRYPTION</div>
        <div class="info-value">AES-256-GCM</div>
        <div class="info-caption">Image confidentiality and authentication</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">INTEGRITY</div>
        <div class="info-value">SHA-256</div>
        <div class="info-caption">Digital fingerprint verification</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">CLASSIFICATION</div>
        <div class="info-value">DenseNet201</div>
        <div class="info-caption">Three-class cactus fruit recognition</div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# STEP 1 - UPLOAD
# =========================================================
st.markdown('<div class="step-number">STEP 01</div>',
            unsafe_allow_html=True)

st.markdown('<div class="section-title">Upload Image</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-subtitle">Upload a cactus fruit image to begin the security process.</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose cactus fruit image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG, PNG"
)


if uploaded_file:
    original_data = uploaded_file.getvalue()

    current_hash = hashlib.sha256(original_data).hexdigest()

    # Reset previous result when a different image is uploaded
    if current_hash != st.session_state.upload_hash:
        st.session_state.crypto_data = None
        st.session_state.decryption_result = None
        st.session_state.upload_hash = current_hash

    image = Image.open(
        io.BytesIO(original_data)
    ).convert("RGB")

    col_image, col_details = st.columns([1, 1.5], gap="large")

    with col_image:
        st.image(
            image,
            caption="Original Image",
            use_container_width=True
        )

    with col_details:
        st.markdown("""
        <div class="info-card">
            <div class="info-label">IMAGE INFORMATION</div>
            <div class="info-value">Image Ready</div>
            <div class="info-caption">
                Your image has been successfully uploaded.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.metric("File name", uploaded_file.name)
        st.metric("Image size", f"{len(original_data):,} bytes")
        st.metric("Image dimensions", f"{image.width} × {image.height}")


    # =====================================================
    # STEP 2 - ENCRYPTION
    # =====================================================
    st.divider()

    st.markdown('<div class="step-number">STEP 02</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="section-title">AES-256-GCM Encryption</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<div class="section-subtitle">Encrypt the uploaded image using authenticated encryption.</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "🔒 Encrypt Image",
        use_container_width=True
    ):
        key = get_random_bytes(32)

        cipher = AES.new(
            key,
            AES.MODE_GCM
        )

        ciphertext, tag = cipher.encrypt_and_digest(
            original_data
        )

        st.session_state.crypto_data = {
            "key": key,
            "nonce": cipher.nonce,
            "tag": tag,
            "ciphertext": ciphertext,
            "original_hash": current_hash
        }

        st.session_state.decryption_result = None

    data = st.session_state.crypto_data

    if data and data["original_hash"] == current_hash:

        st.markdown("""
        <div class="status-card">
            ✓ Encryption completed successfully.
            The original image has been transformed into ciphertext.
        </div>
        """, unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)

        with m1:
            st.metric("Encryption", "Successful")

        with m2:
            st.metric("Ciphertext size", f"{len(data['ciphertext']):,} bytes")

        with m3:
            st.metric(
                "Ciphertext changed",
                "Yes" if data["ciphertext"] != original_data else "No"
            )

        st.markdown("**Download encrypted data**")

        d1, d2 = st.columns(2)

        with d1:
            st.download_button(
                "⬇ Download Ciphertext",
                data=(
                    data["nonce"]
                    + data["tag"]
                    + data["ciphertext"]
                ),
                file_name="encrypted_cactus.bin",
                mime="application/octet-stream",
                use_container_width=True
            )

        key_info = {
            "key": data["key"].hex(),
            "nonce": data["nonce"].hex(),
            "tag": data["tag"].hex()
        }

        with d2:
            st.download_button(
                "⬇ Download AES Key & Metadata",
                data=json.dumps(key_info, indent=4),
                file_name="aes_key_metadata.json",
                mime="application/json",
                use_container_width=True
            )

        st.warning(
            "Keep your AES key and metadata secure. "
            "Do not share them together with the ciphertext."
        )


        # =================================================
        # STEP 3 - DECRYPTION AND SHA-256
        # =================================================
        st.divider()

        st.markdown('<div class="step-number">STEP 03</div>',
                    unsafe_allow_html=True)

        st.markdown(
            '<div class="section-title">Decryption & Integrity Verification</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-subtitle">Restore the encrypted image and compare its SHA-256 fingerprint.</div>',
            unsafe_allow_html=True
        )

        if st.button(
            "🔓 Decrypt & Verify Integrity",
            use_container_width=True
        ):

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

                st.session_state.decryption_result = {
                    "decrypted_data": decrypted_data,
                    "hash": hash_decrypted,
                    "hash_match": hash_match
                }

            except ValueError:
                st.session_state.decryption_result = None
                st.error(
                    "Decryption failed! Ciphertext authentication "
                    "is invalid or the data has been modified."
                )

        result = st.session_state.decryption_result

        if result:

            if result["hash_match"]:
                st.markdown("""
                <div class="status-card">
                    ✓ Decryption successful.
                    ✓ SHA-256 verification passed.
                    Image integrity is verified.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.error("SHA-256 verification failed!")

            hash_col1, hash_col2 = st.columns(2)

            with hash_col1:
                st.markdown("**Original SHA-256**")
                st.code(data["original_hash"])

            with hash_col2:
                st.markdown("**Decrypted SHA-256**")
                st.code(result["hash"])

            restored = Image.open(
                io.BytesIO(result["decrypted_data"])
            ).convert("RGB")

            st.image(
                restored,
                caption="Successfully Decrypted Image",
                width=320
            )

            st.download_button(
                "⬇ Download Decrypted Image",
                data=result["decrypted_data"],
                file_name="decrypted_cactus.png",
                mime="image/png"
            )


            # =============================================
            # STEP 4 - CLASSIFICATION
            # =============================================
            st.divider()

            st.markdown(
                '<div class="step-number">STEP 04</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-title">DenseNet201 Classification</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-subtitle">Identify the cactus fruit category using the pretrained DenseNet201 model.</div>',
                unsafe_allow_html=True
            )

            if not result["hash_match"]:
                st.error(
                    "Classification is stopped because image integrity "
                    "verification failed."
                )

            else:
                with st.spinner(
                    "Loading DenseNet201 and analyzing image..."
                ):

                    img = restored.resize((224, 224))

                    arr = np.array(
                        img,
                        dtype=np.float32
                    )

                    arr = np.expand_dims(
                        arr,
                        axis=0
                    )

                    arr = preprocess_input(arr)

                    model = load_model()

                    prediction = model.predict(
                        arr,
                        verbose=0
                    )

                predicted_index = int(
                    np.argmax(prediction)
                )

                predicted_class = CLASS_NAMES[
                    predicted_index
                ]

                confidence = float(
                    np.max(prediction)
                ) * 100

                st.markdown("""
                <div class="status-card">
                    ✓ Classification completed successfully.
                </div>
                """, unsafe_allow_html=True)

                result_col1, result_col2 = st.columns([1.3, 1])

                with result_col1:
                    st.markdown("""
                    <div class="info-card">
                        <div class="info-label">PREDICTED CLASS</div>
                    """, unsafe_allow_html=True)

                    st.markdown(
                        f'<div class="info-value">{predicted_class}</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown("""
                        <div class="info-caption">
                            Classification result from DenseNet201
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                with result_col2:
                    st.metric(
                        "Confidence Score",
                        f"{confidence:.2f}%"
                    )

                    st.progress(
                        min(confidence / 100, 1.0)
                    )

                st.markdown("**Prediction probabilities**")

                for i, class_name in enumerate(CLASS_NAMES):
                    score = float(prediction[0][i]) * 100

                    st.write(
                        f"{class_name}: {score:.2f}%"
                    )

                    st.progress(
                        min(score / 100, 1.0)
                    )

else:
    st.markdown("""
    <div class="info-card">
        <div class="info-value">Ready to Secure Your Image?</div>
        <div class="info-caption">
            Upload a cactus fruit image to start encryption,
            integrity verification, and image classification.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# FOOTER
# =========================================================
st.markdown("""
<div class="footer">
    <b>CACTUS FRUIT CRYPTOGRAPHY</b><br>
    AES-256-GCM • SHA-256 • DenseNet201<br>
    Secure Image Processing & Classification System
</div>
""", unsafe_allow_html=True)
