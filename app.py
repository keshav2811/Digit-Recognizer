import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from preprocess import preprocess_image

st.set_page_config(page_title="Handwritten Digit Recognizer", page_icon="🔢")

st.title("🔢 Handwritten Digit Recognizer")
st.markdown(
    "Upload an image of a single handwritten digit (0-9). Dark ink on light "
    "paper and light digits on a dark background both work."
)

# .keras is the current format; .h5 is kept for models trained with the old script.
MODEL_PATHS = ["models/digit_recognizer_model.keras", "models/digit_recognizer_model.h5"]


@st.cache_resource
def load_digit_model():
    for path in MODEL_PATHS:
        if os.path.exists(path):
            try:
                return tf.keras.models.load_model(path)
            except Exception as e:  # noqa: BLE001
                st.error(f"Error loading {path}: {e}")
                return None
    st.warning("⚠️ Model not found! Run `python train.py` first to train the model.")
    return None


model = load_digit_model()

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    processed = preprocess_image(image)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded image", use_container_width=True)
        st.image(processed[0, :, :, 0], caption="What the model sees (28×28)",
                 width=140, clamp=True)

    if model is not None:
        prediction = model.predict(processed, verbose=0)[0]
        digit = int(np.argmax(prediction))
        confidence = float(prediction[digit]) * 100

        with col2:
            st.subheader("Prediction")
            st.markdown(f"### Predicted digit: **{digit}**")
            st.markdown(f"**Confidence:** {confidence:.2f}%")
            if confidence < 60:
                st.info("Low confidence: try a tighter crop or a thicker stroke.")
            st.bar_chart(prediction)
            st.caption("Probability for each digit 0-9")
    else:
        st.error("Model is not loaded. Make sure you've trained it first.")

st.sidebar.title("About")
st.sidebar.info(
    "A convolutional neural network trained on the MNIST dataset of 70,000 "
    "handwritten digits, built with TensorFlow/Keras. Uploads are converted to "
    "MNIST format (cropped, scaled to 20 px, centred by centre of mass) before "
    "prediction."
)
