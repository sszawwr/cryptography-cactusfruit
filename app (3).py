import io
import json
import hashlib
import textwrap

import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from huggingface_hub import hf_hub_download
from tensorflow.keras.applications.densenet import preprocess_input


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Cactus Fruit Cryptography",
    page_icon="🌵",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_REPO = "sszawwr/cactusfruit-cryptography"
MODEL_FILE = "best_cactus_densenet201_balanced.keras"
CLASS_NAMES = [
    "Cactus fruit 1",
    "Cactus fruit green 1",
    "Cactus fruit red 1",
]


# =========================================================
# MODEL LOADING
# =========================================================
@st.cache_resource(show_spinner=False)
def load_model():
    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
    )
    return tf.keras.models.load_model(model_path)


# =========================================================
# SESSION STATE
# =========================================================
DEFAULTS = {
    "crypto_data": None,
    "upload_hash": None,
    "decryption_result": None,
    "classification_result": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# CYBER UI STYLES
# =========================================================
st.markdown(
    textwrap.dedent(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --navy: #080f1e;
            --panel: #111f35;
            --panel2: #142943;
            --line: #294867;
            --cyan: #55dfff;
            --blue: #238be8;
            --muted: #9bb0cc;
        }

        .stApp {
            background:
                radial-gradient(ellipse at 8% 3%, rgba(27, 75, 139, .30), transparent 34%),
                radial-gradient(ellipse at 92% 12%, rgba(0, 177, 210, .16), transparent 30%),
                var(--navy);
            color: #edf5ff;
            font-family: 'Inter', sans-serif;
        }
        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 0;
            opacity: .20;
            background-image: radial-gradient(#65dfff 1px, transparent 1px);
            background-size: 54px 54px;
            animation: particleDrift 28s linear infinite;
        }
        @keyframes particleDrift {
            from { background-position: 0 0; }
            to { background-position: 108px 108px; }
        }
        @keyframes softPulse {
            0%, 100% { box-shadow: 0 0 12px rgba(63, 193, 255, .10); }
            50% { box-shadow: 0 0 25px rgba(63, 193, 255, .24); }
        }
        @keyframes scan {
            0% { transform: translateY(-120%); opacity: 0; }
            15% { opacity: .9; }
            85% { opacity: .9; }
            100% { transform: translateY(420%); opacity: 0; }
        }
        @keyframes floatUp {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-7px); }
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3.5rem;
            position: relative;
            z-index: 1;
        }
        header[data-testid="stHeader"] { background: transparent; }
        h1, h2, h3, p, label { font-family: 'Inter', sans-serif !important; }

        .hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(120deg, rgba(20, 48, 85, .97), rgba(13, 34, 58, .97) 58%, rgba(13, 65, 82, .95));
            border: 1px solid #315b7c;
            border-radius: 24px;
            padding: 38px;
            margin-bottom: 25px;
            animation: softPulse 5s ease-in-out infinite;
        }
        .hero::after {
            content: "";
            position: absolute;
            width: 240px;
            height: 240px;
            right: -65px;
            top: -90px;
            border: 1px solid rgba(91, 220, 255, .22);
            border-radius: 50%;
            box-shadow: 0 0 0 22px rgba(91,220,255,.035), 0 0 0 46px rgba(91,220,255,.025);
        }
        .eyebrow { color: var(--cyan); font-size: 11px; font-weight: 800; letter-spacing: 3px; }
        .hero-title { color: #fff; font-size: clamp(27px, 4vw, 39px); font-weight: 800; margin: 14px 0 9px; }
        .hero-copy { color: #bfd0e5; font-size: 14px; line-height: 1.8; max-width: 720px; }
        .hero-mascot { display: inline-block; font-size: 31px; margin-top: 16px; animation: floatUp 3.2s ease-in-out infinite; }
        .tech-chip {
            display: inline-block;
            margin: 14px 7px 0 0;
            padding: 8px 12px;
            color: #a9edff;
            background: rgba(22, 75, 112, .58);
            border: 1px solid rgba(93, 207, 245, .30);
            border-radius: 9px;
            font-size: 11px;
            font-weight: 700;
        }
        .section-kicker { display: inline-block; padding: 6px 11px; border-radius: 8px; color: #75e2ff; background: #123456; border: 1px solid #285b80; font-size: 10px; font-weight: 800; letter-spacing: 1.2px; }
        .section-heading { color: #f2f7ff; font-size: 23px; font-weight: 800; margin: 10px 0 4px; }
        .section-copy { color: var(--muted); font-size: 13px; line-height: 1.7; margin-bottom: 18px; }
        .algo-card, .panel-card {
            background: linear-gradient(145deg, rgba(21, 43, 69, .98), rgba(13, 28, 48, .98));
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 20px;
            transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
        }
        .algo-card:hover, .panel-card:hover {
            transform: translateY(-6px) scale(1.015);
            border-color: #55cffa;
            box-shadow: 0 12px 28px rgba(0, 157, 220, .17);
        }
        .algo-card { min-height: 145px; }
        .algo-icon { font-size: 25px; margin-bottom: 11px; }
        .algo-label { color: #70dfff; font-size: 10px; font-weight: 800; letter-spacing: 1.5px; }
        .algo-name { color: white; font-size: 17px; font-weight: 800; margin-top: 5px; }
        .algo-desc { color: #9db2ce; font-size: 11px; line-height: 1.6; margin-top: 7px; }
        .panel-label { color: #91aaca; font-size: 10px; font-weight: 800; letter-spacing: 1.2px; }
        .panel-value { color: white; font-size: 20px; font-weight: 800; margin-top: 7px; overflow-wrap: anywhere; }
        .panel-desc { color: #9bb0ca; font-size: 12px; line-height: 1.6; margin-top: 7px; }
        .status-ok { padding: 14px 17px; margin: 12px 0; border-radius: 12px; color: #9af4dd; background: linear-gradient(100deg, rgba(14, 66, 62, .9), rgba(14, 52, 66, .9)); border: 1px solid #267d79; font-size: 13px; font-weight: 600; }
        .status-warn { padding: 14px 17px; margin: 12px 0; border-radius: 12px; color: #f5dc96; background: rgba(75, 57, 20, .45); border: 1px solid #806b36; font-size: 12px; line-height: 1.6; }
        .result-card { padding: 23px; border-radius: 17px; border: 1px solid #367ca5; background: linear-gradient(130deg, #153e65, #12344d); transition: transform .2s ease, box-shadow .2s ease; }
        .result-card:hover { transform: translateY(-4px); box-shadow: 0 10px 30px rgba(32, 174, 225, .20); }
        .result-label { color: #7ce2ff; font-size: 10px; font-weight: 800; letter-spacing: 1.5px; }
        .result-name { color: #fff; font-size: 22px; font-weight: 800; margin-top: 9px; }
        .timeline { display: flex; gap: 8px; flex-wrap: wrap; margin: 4px 0 20px; }
        .timeline-step { flex: 1; min-width: 130px; text-align: center; border: 1px solid #294765; background: #101f34; color: #8da5c2; border-radius: 11px; padding: 11px 8px; font-size: 11px; font-weight: 700; }
        .timeline-step.done { color: #8ff3db; border-color: #268c83; background: #10353a; box-shadow: 0 0 14px rgba(48, 212, 184, .10); }
        .scan-frame { position: relative; overflow: hidden; border-radius: 14px; border: 1px solid #3c83a8; }
        .scan-frame::after { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 3px; background: #5de6ff; box-shadow: 0 0 14px #45dfff; animation: scan 2.4s ease-in-out infinite; }
        .footer { text-align: center; border-top: 1px solid #263f5b; margin-top: 42px; padding: 26px 10px; color: #8ba2bf; font-size: 12px; line-height: 2; }
        .footer-title { color: #72dfff; font-size: 14px; font-weight: 800; letter-spacing: 1px; }

        div.stButton > button {
            min-height: 45px;
            border: 1px solid #328bc1;
            border-radius: 11px;
            color: white;
            background: linear-gradient(100deg, #176fca, #119fbd);
            font-weight: 700;
            transition: transform .2s ease, box-shadow .2s ease, filter .2s ease;
        }
        div.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 7px 20px rgba(25, 164, 220, .24); filter: brightness(1.12); color: white; border-color: #6ce2ff; }
        div.stDownloadButton > button { min-height: 42px; border-radius: 10px; color: #c2efff; background: #172d49; border: 1px solid #355779; font-weight: 600; transition: all .2s ease; }
        div.stDownloadButton > button:hover { transform: translateY(-2px); background: #21466a; color: white; border-color: #5bd5f5; }
        [data-testid="stFileUploader"] { background: rgba(17, 34, 56, .92); border: 1px dashed #4b83a8; border-radius: 15px; padding: 13px; }
        [data-testid="stMetric"] { background: #142640; border: 1px solid #2c496a; border-radius: 13px; padding: 15px; }
        [data-testid="stMetricLabel"] { color: #a1b6d2; }
        [data-testid="stMetricValue"] { color: #fff; }
        div[data-testid="stProgress"] > div > div { background: linear-gradient(90deg, #1676d2, #26c6df); }
        hr { border-color: #293e59; margin: 29px 0; }
        </style>
        """
    ),
    unsafe_allow_html=True,
)


# =========================================================
# SMALL UI HELPERS
# =========================================================
def section_header(step, title, description):
    st.markdown(
        f'<div class="section-kicker">{step}</div>'
        f'<div class="section-heading">{title}</div>'
        f'<div class="section-copy">{description}</div>',
        unsafe_allow_html=True,
    )


def render_timeline(uploaded, encrypted, verified, classified):
    items = [
        ("📤", "Upload", uploaded),
        ("🔐", "Encryption", encrypted),
        ("🛡️", "Verification", verified),
        ("🧠", "Classification", classified),
    ]
    html = '<div class="timeline">'
    for icon, label, done in items:
        css = "timeline-step done" if done else "timeline-step"
        mark = "✓ " if done else ""
        html += f'<div class="{css}">{icon} {mark}{label}</div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


# =========================================================
# HERO HEADER
# =========================================================
st.markdown(
    textwrap.dedent(
        """
        <div class="hero">
            <div class="eyebrow">✦ SMART SECURITY & IMAGE INTELLIGENCE ✦</div>
            <div class="hero-title">🔐 Cactus Fruit Cryptography 🌵</div>
            <div class="hero-copy">
                Protect your images. Verify their integrity. Discover the power of intelligent classification.<br>
                An integrated image security and recognition system.
            </div>
            <div class="hero-mascot">🌵 &nbsp; 🍈 &nbsp; ✨ &nbsp; 🔐</div><br>
            <span class="tech-chip">🔒 AES-256-GCM</span>
            <span class="tech-chip">🛡️ SHA-256</span>
            <span class="tech-chip">🧠 DenseNet201</span>
        </div>
        """
    ),
    unsafe_allow_html=True,
)


# =========================================================
# TECHNOLOGY CARDS
# =========================================================
st.markdown("### ✨ Technology Behind This System")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('<div class="algo-card"><div class="algo-icon">🔐</div><div class="algo-label">ENCRYPTION</div><div class="algo-name">AES-256-GCM</div><div class="algo-desc">Image confidentiality and authenticated encryption.</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="algo-card"><div class="algo-icon">🛡️</div><div class="algo-label">INTEGRITY</div><div class="algo-name">SHA-256</div><div class="algo-desc">Digital fingerprint and image integrity comparison.</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="algo-card"><div class="algo-icon">🧠</div><div class="algo-label">CLASSIFICATION</div><div class="algo-name">DenseNet201</div><div class="algo-desc">Recognition of three cactus fruit image classes.</div></div>', unsafe_allow_html=True)

st.markdown("---")
section_header("STEP 01 · IMAGE INPUT", "📤 Upload Your Image", "Select a cactus fruit image to begin. Supported formats: JPG, JPEG, and PNG.")

uploaded_file = st.file_uploader(
    "Choose your cactus fruit image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG, or PNG image.",
)

if uploaded_file is not None:
    original_data = uploaded_file.getvalue()
    current_hash = hashlib.sha256(original_data).hexdigest()

    # Clear all previous processing results if the uploaded image changes.
    if current_hash != st.session_state.upload_hash:
        st.session_state.crypto_data = None
        st.session_state.decryption_result = None
        st.session_state.classification_result = None
        st.session_state.upload_hash = current_hash

    image = Image.open(io.BytesIO(original_data)).convert("RGB")
    render_timeline(True, st.session_state.crypto_data is not None, st.session_state.decryption_result is not None, st.session_state.classification_result is not None)

    image_col, info_col = st.columns([1, 1.25], gap="large")
    with image_col:
        st.markdown("#### 🖼️ Original Image")
        st.image(image, use_container_width=True)
    with info_col:
        st.markdown('<div class="panel-card"><div class="panel-label">IMAGE STATUS</div><div class="panel-value">🟢 Image Ready</div><div class="panel-desc">Your image has been uploaded successfully and is ready for secure processing.</div></div>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        with m1:
            st.metric("📦 File Size", f"{len(original_data):,} bytes")
        with m2:
            st.metric("📐 Dimensions", f"{image.width} × {image.height}")
        st.caption(f"File: {uploaded_file.name}")

    st.markdown('<div class="status-ok">✓ Image uploaded successfully. The security workflow is ready to start.</div>', unsafe_allow_html=True)

    # =====================================================
    # STEP 02 - AES-256-GCM ENCRYPTION
    # =====================================================
    st.markdown("---")
    section_header("STEP 02 · DATA PROTECTION", "🔐 Secure Image Encryption", "Encrypt the uploaded image with AES-256-GCM authenticated encryption.")

    if st.button("🔒 Encrypt Image Now", use_container_width=True):
        key = get_random_bytes(32)  # 256-bit AES key
        cipher = AES.new(key, AES.MODE_GCM)
        ciphertext, tag = cipher.encrypt_and_digest(original_data)
        st.session_state.crypto_data = {
            "key": key,
            "nonce": cipher.nonce,
            "tag": tag,
            "ciphertext": ciphertext,
            "original_hash": current_hash,
        }
        st.session_state.decryption_result = None
        st.session_state.classification_result = None

    data = st.session_state.crypto_data
    if data is not None and data["original_hash"] == current_hash:
        st.markdown('<div class="status-ok">✓ Encryption completed. The original image has been transformed into ciphertext.</div>', unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        with e1:
            st.metric("🔐 Encryption", "Successful")
        with e2:
            st.metric("📦 Ciphertext", f"{len(data['ciphertext']):,} bytes")
        with e3:
            st.metric("🔄 Ciphertext changed", "Yes" if data["ciphertext"] != original_data else "No")

        st.markdown("#### 📥 Download Encrypted Files")
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "⬇️ Download Ciphertext",
                data=data["nonce"] + data["tag"] + data["ciphertext"],
                file_name="encrypted_cactus.bin",
                mime="application/octet-stream",
                use_container_width=True,
            )
        key_info = {
            "key": data["key"].hex(),
            "nonce": data["nonce"].hex(),
            "tag": data["tag"].hex(),
        }
        with d2:
            st.download_button(
                "🔑 Download AES Key & Metadata",
                data=json.dumps(key_info, indent=4),
                file_name="aes_key_metadata.json",
                mime="application/json",
                use_container_width=True,
            )
        st.markdown('<div class="status-warn">⚠️ Keep the AES key and metadata in a secure location. Do not share them together with the ciphertext.</div>', unsafe_allow_html=True)

        # =================================================
        # STEP 03 - DECRYPTION AND SHA-256 VERIFICATION
        # =================================================
        st.markdown("---")
        section_header("STEP 03 · INTEGRITY CHECK", "🛡️ Decryption & SHA-256 Verification", "Restore the encrypted image and compare its original and decrypted SHA-256 fingerprints.")

        if st.button("🔓 Decrypt & Verify Integrity", use_container_width=True):
            try:
                decipher = AES.new(data["key"], AES.MODE_GCM, nonce=data["nonce"])
                decrypted_data = decipher.decrypt_and_verify(data["ciphertext"], data["tag"])
                decrypted_hash = hashlib.sha256(decrypted_data).hexdigest()
                hash_match = data["original_hash"] == decrypted_hash
                st.session_state.decryption_result = {
                    "decrypted_data": decrypted_data,
                    "hash": decrypted_hash,
                    "hash_match": hash_match,
                }
                st.session_state.classification_result = None
            except (ValueError, KeyError) as exc:
                st.session_state.decryption_result = None
                st.session_state.classification_result = None
                st.error(f"❌ Decryption/authentication failed: {exc}")

        result = st.session_state.decryption_result
        if result is not None:
            if result["hash_match"]:
                st.markdown('<div class="status-ok">✓ Decryption successful.<br>✓ SHA-256 fingerprints match.<br>✓ Image integrity verified.</div>', unsafe_allow_html=True)
            else:
                st.error("❌ SHA-256 verification failed. Image integrity could not be confirmed.")

            h1, h2 = st.columns(2)
            with h1:
                st.markdown("**🔹 Original SHA-256**")
                st.code(data["original_hash"])
            with h2:
                st.markdown("**🔹 Decrypted SHA-256**")
                st.code(result["hash"])

            restored = Image.open(io.BytesIO(result["decrypted_data"])).convert("RGB")
            restored_col, restored_info = st.columns([1, 1.25], gap="large")
            with restored_col:
                st.markdown("#### 🖼️ Restored Image")
                st.image(restored, use_container_width=True)
            with restored_info:
                st.markdown('<div class="panel-card"><div class="panel-label">DECRYPTION STATUS</div><div class="panel-value">✅ Verified</div><div class="panel-desc">The decrypted image has been restored. Its SHA-256 fingerprint is compared with the original image fingerprint.</div></div>', unsafe_allow_html=True)
                st.download_button(
                    "⬇️ Download Decrypted Image",
                    data=result["decrypted_data"],
                    file_name="decrypted_cactus.png",
                    mime="image/png",
                    use_container_width=True,
                )

            # =================================================
            # STEP 04 - DENSENET201 CLASSIFICATION
            # =================================================
            st.markdown("---")
            section_header("STEP 04 · ARTIFICIAL INTELLIGENCE", "🧠 AI Image Classification", "Identify the cactus fruit category using the pretrained DenseNet201 model.")

            if not result["hash_match"]:
                st.error("Classification stopped because image integrity verification failed.")
            else:
                if st.button("🧠 Classify Decrypted Image", use_container_width=True):
                    try:
                        with st.spinner("🔎 Scanning image and loading DenseNet201..."):
                            # Animated scanner overlay is shown while inference runs.
                            st.markdown('<div class="status-ok">✨ Scanning image features and preparing AI prediction...</div>', unsafe_allow_html=True)
                            model = load_model()
                            resized = restored.resize((224, 224))
                            array = np.asarray(resized, dtype=np.float32)
                            array = np.expand_dims(array, axis=0)
                            array = preprocess_input(array)
                            prediction = model.predict(array, verbose=0)

                        predicted_index = int(np.argmax(prediction[0]))
                        confidence = float(np.max(prediction[0])) * 100
                        st.session_state.classification_result = {
                            "class": CLASS_NAMES[predicted_index],
                            "confidence": confidence,
                            "probabilities": [float(x) * 100 for x in prediction[0]],
                        }
                    except Exception as exc:
                        st.session_state.classification_result = None
                        st.error(f"Classification error: {exc}")

                classification = st.session_state.classification_result
                if classification is not None:
                    st.markdown('<div class="status-ok">✓ Classification completed successfully. DenseNet201 generated a prediction.</div>', unsafe_allow_html=True)
                    r1, r2 = st.columns([1.2, 1], gap="large")
                    with r1:
                        st.markdown(
                            f'<div class="result-card"><div class="result-label">🏆 PREDICTED CACTUS FRUIT</div><div class="result-name">🍈 {classification["class"]}</div><div class="panel-desc">Recognition result generated by DenseNet201.</div></div>',
                            unsafe_allow_html=True,
                        )
                    with r2:
                        st.metric("🎯 Model Confidence", f"{classification['confidence']:.2f}%")
                        st.progress(min(classification["confidence"] / 100, 1.0))

                    st.markdown("#### 📊 Prediction Probability by Class")
                    for class_name, score in zip(CLASS_NAMES, classification["probabilities"]):
                        st.write(f"🍃 **{class_name}** — {score:.2f}%")
                        st.progress(min(score / 100, 1.0))

                    st.markdown('<div class="status-ok">🌟 All processing stages completed: encryption, decryption, SHA-256 verification, and image classification.</div>', unsafe_allow_html=True)
                    render_timeline(True, True, True, True)

else:
    st.markdown("---")
    st.markdown('<div class="panel-card" style="text-align:center;padding:34px 20px;"><div style="font-size:42px;animation:floatUp 3s ease-in-out infinite;">🌵 🔐 🍈</div><div class="panel-value">Ready to Secure Your Image?</div><div class="panel-desc">Upload a cactus fruit image and explore the power of cryptography and artificial intelligence.</div><div style="color:#6edfff;font-size:12px;margin-top:15px;">✨ Secure · Verify · Classify ✨</div></div>', unsafe_allow_html=True)


# =========================================================
# FOOTER
# =========================================================
st.markdown(
    '<div class="footer"><div style="font-size:29px;margin-bottom:10px;">🌵 🔐 🍈</div><div class="footer-title">CACTUS FRUIT CRYPTOGRAPHY</div><div>Securing Images · Protecting Integrity · Empowering AI</div><div style="color:#65dafa;margin-top:9px;">AES-256-GCM &nbsp; | &nbsp; SHA-256 &nbsp; | &nbsp; DenseNet201</div><div style="font-size:11px;margin-top:9px;">✨ Secure. Verify. Classify. ✨</div></div>',
    unsafe_allow_html=True,
)
