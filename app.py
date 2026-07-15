"""
app.py
------
Streamlit web application for the Cat / Dog / Duck CNN classifier.

Run with:
    streamlit run app.py
"""

import os

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

import config
import utils

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Cat / Dog / Duck Classifier",
    page_icon="🐾",
    layout="centered",
)

CLASS_EMOJI = {"cat": "🐱", "dog": "🐶", "duck": "🦆"}


# ---------------------------------------------------------------------------
# MODEL LOADING (cached so it only loads once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model():
    if not os.path.exists(config.MODEL_SAVE_PATH):
        return None
    return load_model(config.MODEL_SAVE_PATH)


# ---------------------------------------------------------------------------
# STYLING
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        text-align: center;
        color: #1E2761;
        margin-bottom: 0px;
    }
    .subtitle {
        text-align: center;
        color: #555;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .result-card {
        padding: 1.2rem;
        border-radius: 12px;
        background-color: #F0F9FB;
        text-align: center;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
st.markdown('<p class="main-title">🐾 Cat · Dog · Duck Classifier</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">A Convolutional Neural Network (CNN) built with TensorFlow/Keras '
    "that classifies images into Cat, Dog, or Duck.</p>",
    unsafe_allow_html=True,
)

with st.expander("ℹ️ About this project"):
    st.write(
        """
        This project demonstrates a complete deep learning image-classification
        pipeline: data augmentation, a custom CNN architecture (Conv2D →
        BatchNorm → ReLU → MaxPooling, repeated, followed by Dense + Dropout +
        Softmax), training with EarlyStopping/ModelCheckpoint/ReduceLROnPlateau,
        and full evaluation (confusion matrix, precision/recall/F1).

        **Model input:** 128×128 RGB images
        **Classes:** Cat, Dog, Duck
        **Framework:** TensorFlow / Keras
        """
    )

model = get_model()

if model is None:
    st.warning(
        f"⚠️ No trained model found at `{config.MODEL_SAVE_PATH}`. "
        "Please run `python train.py` first to train and save a model."
    )
    st.stop()

# ---------------------------------------------------------------------------
# IMAGE UPLOAD
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload an image (JPG or PNG)", type=["jpg", "jpeg", "png"]
)

col1, col2 = st.columns(2)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing image..."):
        label, confidence, probs = utils.predict_single_image(model, image)

    emoji = CLASS_EMOJI.get(label, "🔍")

    with col2:
        st.markdown(
            f"""
            <div class="result-card">
                <h2>{emoji} {label.capitalize()}</h2>
                <h4>Confidence: {confidence:.1f}%</h4>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(int(confidence), 100))

    st.subheader("Class Probabilities")
    prob_data = {cls.capitalize(): float(p) for cls, p in zip(config.CLASS_NAMES, probs)}
    st.bar_chart(prob_data)

else:
    st.info("👆 Upload an image above to get a prediction.")

st.markdown("---")
st.caption("Built with TensorFlow, Keras, and Streamlit · Multi-Class CNN Image Classification Project")
