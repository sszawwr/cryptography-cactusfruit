import textwrap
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
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Cactus Fruit Cryptography",
    page_icon="🌵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_REPO = "sszawwr/cactusfruit-cryptography"
MODEL_FILE = "best_cactus_densenet201_balanced.keras"

CLASS_NAMES = [
    "Cactus fruit 1",
    "Cactus fruit green 1",
    "Cactus fruit red 1"
]


# =========================================================
# 2. LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE
    )
    return tf.keras.models.load_model(model_path)


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown(textwrap.dedent("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 5% 5%, #172d53 0%, transparent 35%),
        radial-gradient(ellipse at 95% 15%, #10394c 0%, transparent 30%),
        #080f1e;
    color: #eaf2ff;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

h1, h2, h3, p, label {
    font-family: 'Inter', sans-serif !important;
}

.hero {
    background: linear-gradient(125deg, #152d52, #10243d 55%, #124052);
    border: 1px solid #315577;
    border-radius: 24px;
    padding: 38px;
    margin-bottom: 25px;
    box-shadow: 0 15px 45px rgba(0,0,0,0.25);
    position: relative;
}

.hero-tag {
    color: #65dcff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero h1 {
    color: #ffffff;
    font-size: 36px;
    font-weight: 800;
    margin-top: 16px;
    margin-bottom: 10px;
}

.hero-desc {
    color: #b6c9e4;
    font-size: 14px;
    line-height: 1.8;
}

.hero-decoration {
    font-size: 34px;
    margin-top: 16px;
}

.algorithm-card {
    background: linear-gradient(145deg, #162944, #101d32);
    border: 1px solid #2b4566;
    border-radius: 16px;
    padding: 21px;
    min-height: 135px;
}

.algorithm-icon {
    font-size: 25px;
    margin-bottom: 12px;
}

.algorithm-name {
    color: #f4f8ff;
    font-size: 17px;
    font-weight: 800;
}

.algorithm-label {
    color: #64d8fa;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 6px;
}

.algorithm-desc {
    color: #93a9c8;
    font-size: 11px;
    margin-top: 7px;
}

.section-header {
    margin-top: 18px;
    margin-bottom: 20px;
}

.section-tag {
    color: #65dafa;
    background: #15375b;
    border: 1px solid #28618d;
    display: inline-block;
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 10px;
}

.section-title {
    color: #f3f7ff;
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 5px;
}

.section-desc {
    color: #94a9c7;
    font-size: 13px;
    line-height: 1.7;
}

.panel {
    background: linear-gradient(145deg, #142640, #101c30);
    border: 1px solid #2b4565;
    border-radius: 17px;
    padding: 22px;
    margin: 12px 0;
}

.panel-label {
    color: #8fa9ca;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 9px;
}

.panel-value {
    color: #ffffff;
    font-size: 21px;
    font-weight: 800;
}

.panel-desc {
    color: #8fa6c7;
    font-size: 12px;
    margin-top: 7px;
    line-height: 1.6;
}

.status-success {
    background: linear-gradient(100deg, #103b3b, #123b48);
    border: 1px solid #227c79;
    border-radius: 12px;
    padding: 16px 18px;
    color: #8df4d8;
    margin: 14px 0;
    font-size: 13px;
    font-weight: 600;
}

.status-warning {
    background: #352d1a;
    border: 1px solid #806a32;
    border-radius: 12px;
    padding: 15px;
    color: #f5d98a;
    font-size: 12px;
    margin: 12px 0;
}

.result-box {
    background: linear-gradient(135deg, #163c62, #14334b);
    border: 1px solid #39749c;
    border-radius: 17px;
    padding: 23px;
    margin: 12px 0;
}

.result-name {
    color: #ffffff;
    font-size: 23px;
    font-weight: 800;
    margin-top: 8px;
}

.result-label {
    color: #75dfff;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
}

div.stButton > button {
    background: linear-gradient(100deg, #1676d2, #13a9c8);
    color: white;
    border: 1px solid #328ec4;
    border-radius: 11px;
    padding: 12px 20px;
    font-weight: 700;
    min-height: 46px;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: linear-gradient(100deg, #238de8, #20c7df);
    color: white;
    border-color: #65ddff;
    box-shadow: 0 0 20px rgba(35,166,220,0.25);
}

div.stDownloadButton > button {
    background: #172d49;
    color: #bdeaff;
    border: 1px solid #355779;
    border-radius: 10px;
    font-weight: 600;
    min-height: 42px;
}

div.stDownloadButton > button:hover {
    background: #21466a;
    color: white;
    border-color: #5bd5f5;
}

[data-testid="stFileUploader"] {
    background: #12233b;
    border: 1px dashed #4b83a8;
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stMetric"] {
    background: #142640;
    border: 1px solid #2c496a;
    border-radius: 13px;
    padding: 17px;
}

[data-testid="stMetricLabel"] {
    color: #a1b6d2;
}

[data-testid="stMetricValue"] {
    color: #ffffff;
}

div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #1676d2, #26c6df);
}

hr {
    border-color: #293e59;
    margin: 32px 0;
}

.footer {
    text-align: center;
    border-top: 1px solid #2a405c;
    margin-top: 45px;
    padding: 28px 10px;
    color: #839ab8;
    font-size: 12px;
    line-height: 2;
}

.footer-title {
    color: #70dfff;
    font-size: 15px;
    font-weight: 800;
    letter-spacing: 1px;
}

.stCaption {
    color: #94a9c7;
}

</style>
"""), unsafe_allow_html=True)


# =========================================================
# 4. SESSION STATE
# =========================================================

if "crypto_data" not in st.session_state:
    st.session_state.crypto_data = None

if "upload_hash" not in st.session_state:
    st.session_state.upload_hash = None

if "decryption_result" not in st.session_state:
    st.session_state.decryption_result = None


# =========================================================
# 5. HERO HEADER
# =========================================================

st.markdown(textwrap.dedent("""
<div class="hero">

    <div class="hero-tag">
        ✦ SMART SECURITY & IMAGE INTELLIGENCE ✦
    </div>

    <h1>🔐 Cactus Fruit Cryptography 🌵</h1>

    <div class="hero-desc">
        Protect your images. Verify their integrity.
        Discover the power of intelligent classification.
        <br>
        An integrated image security and recognition system.
    </div>

    <div class="hero-decoration">
        🌵 &nbsp; 🍈 &nbsp; ✨ &nbsp; 🔐
    </div>

    <div style="margin-top:15px;">
        <span style="background:#173e65;padding:9px 13px;border-radius:9px;color:#80dcff;font-size:11px;font-weight:700;">
            🔒 AES-256-GCM
        </span>
        &nbsp;
        <span style="background:#173e65;padding:9px 13px;border-radius:9px;color:#80dcff;font-size:11px;font-weight:700;">
            🛡️ SHA-256
        </span>
        &nbsp;
        <span style="background:#173e65;padding:9px 13px;border-radius:9px;color:#80dcff;font-size:11px;font-weight:700;">
            🧠 DenseNet201
        </span>
    </div>

</div>
"""), unsafe_allow_html=True)


# =========================================================
# 6. ALGORITHM OVERVIEW
# =========================================================

st.markdown("### ✨ Technology Behind This System")

a1, a2, a3 = st.columns(3)

with a1:
    st.markdown(textwrap.dedent("""
    <div class="algorithm-card">
        <div class="algorithm-icon">🔐</div>
        <div class="algorithm-label">ENCRYPTION</div>
        <div class="algorithm-name">AES-256-GCM</div>
        <div class="algorithm-desc">
            Image confidentiality and authenticated encryption.
        </div>
    </div>
    """), unsafe_allow_html=True)

with a2:
    st.markdown(textwrap.dedent("""
    <div class="algorithm-card">
        <div class="algorithm-icon">🛡️</div>
        <div class="algorithm-label">INTEGRITY</div>
        <div class="algorithm-name">SHA-256</div>
        <div class="algorithm-desc">
            Digital fingerprint and image integrity comparison.
        </div>
    </div>
    """), unsafe_allow_html=True)

with a3:
    st.markdown(textwrap.dedent("""
    <div class="algorithm-card">
        <div class="algorithm-icon">🧠</div>
        <div class="algorithm-label">CLASSIFICATION</div>
        <div class="algorithm-name">DenseNet201</div>
        <div class="algorithm-desc">
            Intelligent recognition of three cactus fruit classes.
        </div>
    </div>
    """), unsafe_allow_html=True)


# =========================================================
# 7. STEP 01 - UPLOAD IMAGE
# =========================================================

st.markdown("---")

st.markdown(textwrap.dedent("""
<div class="section-header">
    <div class="section-tag">STEP 01 · IMAGE INPUT</div>
    <div class="section-title">📤 Upload Your Image</div>
    <div class="section-desc">
        Select a cactus fruit image to begin the security process.
        Supported formats: JPG, JPEG, and PNG.
    </div>
</div>
"""), unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose your cactus fruit image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG, or PNG image."
)


if uploaded_file:

    original_data = uploaded_file.getvalue()

    current_hash = hashlib.sha256(
        original_data
    ).hexdigest()

    # Reset old results if uploaded image changes
    if current_hash != st.session_state.upload_hash:

        st.session_state.crypto_data = None
        st.session_state.decryption_result = None
        st.session_state.upload_hash = current_hash

    image = Image.open(
        io.BytesIO(original_data)
    ).convert("RGB")

    image_col, info_col = st.columns([1, 1.3], gap="large")

    with image_col:

        st.markdown("#### 🖼️ Original Image")

        st.image(
            image,
            use_container_width=True
        )

    with info_col:

        st.markdown("#### 📋 Image Information")

        st.markdown(textwrap.dedent(f"""
        <div class="panel">
            <div class="panel-label">FILE NAME</div>
            <div class="panel-value" style="font-size:17px;">
                📄 {uploaded_file.name}
            </div>
            <div class="panel-desc">
                Uploaded successfully and ready for processing.
            </div>
        </div>
        """), unsafe_allow_html=True)

        i1, i2 = st.columns(2)

        with i1:
            st.metric(
                "📦 File Size",
                f"{len(original_data):,} bytes"
            )

        with i2:
            st.metric(
                "📐 Dimensions",
                f"{image.width} × {image.height}"
            )

    st.markdown(textwrap.dedent("""
    <div class="status-success">
        ✓ Image uploaded successfully! Ready for secure processing.
    </div>
    """), unsafe_allow_html=True)


    # =====================================================
    # STEP 02 - ENCRYPTION
    # =====================================================

    st.markdown("---")

    st.markdown(textwrap.dedent("""
    <div class="section-header">
        <div class="section-tag">STEP 02 · DATA PROTECTION</div>
        <div class="section-title">🔐 Secure Image Encryption</div>
        <div class="section-desc">
            Encrypt your image using AES-256-GCM to protect
            its confidentiality and authenticity.
        </div>
    </div>
    """), unsafe_allow_html=True)

    if st.button(
        "🔒 Encrypt Image Now",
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

        st.markdown(textwrap.dedent("""
        <div class="status-success">
            ✓ Encryption completed successfully!
            Your original image has been transformed into ciphertext.
        </div>
        """), unsafe_allow_html=True)

        e1, e2, e3 = st.columns(3)

        with e1:
            st.metric("🔐 Encryption", "Successful")

        with e2:
            st.metric(
                "📦 Ciphertext",
                f"{len(data['ciphertext']):,} bytes"
            )

        with e3:
            st.metric(
                "🔄 Data Changed",
                "Yes" if data["ciphertext"] != original_data else "No"
            )

        st.markdown("#### 📥 Download Encrypted Files")

        d1, d2 = st.columns(2)

        with d1:

            st.download_button(
                "⬇️ Download Ciphertext",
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
                "🔑 Download AES Key & Metadata",
                data=json.dumps(
                    key_info,
                    indent=4
                ),
                file_name="aes_key_metadata.json",
                mime="application/json",
                use_container_width=True
            )

        st.markdown(textwrap.dedent("""
        <div class="status-warning">
            ⚠️ SECURITY REMINDER<br>
            Keep your AES key and metadata in a secure location.
            Never share the key together with the ciphertext.
        </div>
        """), unsafe_allow_html=True)


        # =================================================
        # STEP 03 - DECRYPTION AND SHA-256
        # =================================================

        st.markdown("---")

        st.markdown(textwrap.dedent("""
        <div class="section-header">
            <div class="section-tag">STEP 03 · INTEGRITY CHECK</div>
            <div class="section-title">🛡️ Decryption & SHA-256 Verification</div>
            <div class="section-desc">
                Restore the encrypted image and compare
                its original and decrypted SHA-256 fingerprints.
            </div>
        </div>
        """), unsafe_allow_html=True)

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
                    "❌ Decryption failed! Ciphertext authentication "
                    "is invalid or the data has been modified."
                )

        result = st.session_state.decryption_result

        if result:

            if result["hash_match"]:

                st.markdown(textwrap.dedent("""
                <div class="status-success">
                    ✓ Decryption successful!<br>
                    ✓ SHA-256 fingerprints match!<br>
                    ✓ Image integrity successfully verified.
                </div>
                """), unsafe_allow_html=True)

            else:

                st.error(
                    "❌ SHA-256 verification failed. "
                    "Image integrity could not be confirmed."
                )

            h1, h2 = st.columns(2)

            with h1:

                st.markdown("#### 🔹 Original SHA-256")

                st.code(data["original_hash"])

            with h2:

                st.markdown("#### 🔹 Decrypted SHA-256")

                st.code(result["hash"])

            restored = Image.open(
                io.BytesIO(result["decrypted_data"])
            ).convert("RGB")

            restored_col, restored_info = st.columns([1, 1.3])

            with restored_col:

                st.markdown("#### 🖼️ Restored Image")

                st.image(
                    restored,
                    use_container_width=True
                )

            with restored_info:

                st.markdown(textwrap.dedent("""
                <div class="panel">
                    <div class="panel-label">DECRYPTION STATUS</div>
                    <div class="panel-value">✅ Verified</div>
                    <div class="panel-desc">
                        The decrypted image has been successfully
                        restored and its SHA-256 fingerprint matches
                        the original image.
                    </div>
                </div>
                """), unsafe_allow_html=True)

                st.download_button(
                    "⬇️ Download Decrypted Image",
                    data=result["decrypted_data"],
                    file_name="decrypted_cactus.png",
                    mime="image/png",
                    use_container_width=True
                )


            # =================================================
            # STEP 04 - DENSENET201 CLASSIFICATION
            # =================================================

            st.markdown("---")

            st.markdown(textwrap.dedent("""
            <div class="section-header">
                <div class="section-tag">STEP 04 · ARTIFICIAL INTELLIGENCE</div>
                <div class="section-title">🧠 AI Image Classification</div>
                <div class="section-desc">
                    Identify the cactus fruit category using
                    the pretrained DenseNet201 deep learning model.
                </div>
            </div>
            """), unsafe_allow_html=True)

            if not result["hash_match"]:

                st.error(
                    "Classification stopped because image integrity "
                    "verification failed."
                )

            else:

                with st.spinner(
                    "🧠 Loading DenseNet201 and analyzing image..."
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

                st.markdown(textwrap.dedent("""
                <div class="status-success">
                    ✓ Classification completed successfully!
                    DenseNet201 has generated a prediction.
                </div>
                """), unsafe_allow_html=True)

                r1, r2 = st.columns([1.2, 1])

                with r1:

                    st.markdown(textwrap.dedent(f"""
                    <div class="result-box">
                        <div class="result-label">
                            🏆 PREDICTED CACTUS FRUIT
                        </div>
                        <div class="result-name">
                            🍈 {predicted_class}
                        </div>
                        <div style="color:#a9c5e1;font-size:12px;margin-top:12px;">
                            Recognition result generated by DenseNet201.
                        </div>
                    </div>
                    """), unsafe_allow_html=True)

                with r2:

                    st.markdown(textwrap.dedent("""
                    <div class="panel">
                        <div class="panel-label">
                            🎯 MODEL CONFIDENCE
                        </div>
                    """), unsafe_allow_html=True)

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.progress(
                        min(confidence / 100, 1.0)
                    )

                    st.markdown(textwrap.dedent("""
                    </div>
                    """), unsafe_allow_html=True)

                st.markdown("#### 📊 Prediction Probability by Class")

                for i, class_name in enumerate(CLASS_NAMES):

                    score = float(
                        prediction[0][i]
                    ) * 100

                    st.write(
                        f"🍃 **{class_name}** — {score:.2f}%"
                    )

                    st.progress(
                        min(score / 100, 1.0)
                    )

                st.markdown(textwrap.dedent("""
                <div class="status-success">
                    🌟 All processing stages completed!<br>
                    Image encryption, decryption, integrity
                    verification, and classification are finished.
                </div>
                """), unsafe_allow_html=True)


# =========================================================
# 8. EMPTY STATE
# =========================================================

else:

    st.markdown("---")

    st.markdown(textwrap.dedent("""
    <div class="panel" style="text-align:center;padding:35px 20px;">
        <div style="font-size:45px;">🌵 🍈 🔐</div>
        <div style="font-size:21px;font-weight:800;color:#ffffff;margin-top:15px;">
            Ready to Secure Your Image?
        </div>
        <div style="color:#91a8c8;font-size:13px;margin-top:10px;">
            Upload your cactus fruit image and explore
            the power of cryptography and artificial intelligence.
        </div>
        <div style="color:#64dafa;font-size:12px;margin-top:20px;">
            ✨ Secure · Verify · Classify ✨
        </div>
    </div>
    """), unsafe_allow_html=True)


# =========================================================
# 9. FOOTER
# =========================================================

st.markdown(textwrap.dedent("""
<div class="footer">

    <div style="font-size:30px;margin-bottom:12px;">
        🌵 🔐 🍈
    </div>

    <div class="footer-title">
        CACTUS FRUIT CRYPTOGRAPHY
    </div>

    <div style="margin-top:8px;">
        Securing Images · Protecting Integrity · Empowering AI
    </div>

    <div style="margin-top:12px;color:#65dafa;">
        AES-256-GCM &nbsp; | &nbsp; SHA-256 &nbsp; | &nbsp; DenseNet201
    </div>

    <div style="margin-top:15px;font-size:11px;">
        ✨ Secure. Verify. Classify. ✨
    </div>

</div>
"""), unsafe_allow_html=True)
