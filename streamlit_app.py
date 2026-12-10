from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path(__file__).parent / "best_waste_model.keras"

# CHECK 1: must be the same order as your training classes
CLASS_NAMES = ["cardboard", "metal", "paper", "plastic"]

# Edit to match your original recycling logic
BIN_ADVICE = {
    "cardboard": "Blue bin (paper/cardboard). Flatten boxes and keep them dry.",
    "metal": "Yellow bin (metal/cans). Rinse before recycling.",
    "paper": "Blue bin (paper/cardboard). Keep clean and dry.",
    "plastic": "Yellow bin (plastic). Empty and rinse containers.",
}

IMG_SIZE = (224, 224)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    # CHECK 2: must match training preprocessing.
    # Option A (MobileNetV2 standard):
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    # Option B (if you trained with rescaling): replace the line above with
    # arr = arr / 255.0
    return np.expand_dims(arr, 0)


st.set_page_config(page_title="Smart Waste Sorting", page_icon="♻️")
st.title("♻️ AI-Assisted Smart Waste Sorting")
st.write("Upload a photo of waste. The model classifies it and recommends a bin.")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file)
    st.image(image, caption="Uploaded image", use_container_width=True)
    with st.spinner("Classifying..."):
        probs = load_model().predict(preprocess(image), verbose=0)[0]
    idx = int(np.argmax(probs))
    label = CLASS_NAMES[idx]
    st.subheader(f"Prediction: {label.capitalize()} ({probs[idx]:.1%})")
    st.success(BIN_ADVICE[label])
    st.bar_chart({n: float(p) for n, p in zip(CLASS_NAMES, probs)})
