
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

@st.cache_resource
def load_model():

    with open("config.json", "r") as f:
        config = json.load(f)

    model = tf.keras.models.model_from_json(
        json.dumps(config)
    )

    model.load_weights("model.weights.h5")

    return model

model = load_model()

st.title("🐱 Cats vs Dogs Classifier")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    img = Image.open(uploaded_file).convert("L")
    st.image(img)

    img = img.resize((224, 224))

    img = np.array(img, dtype="float32") / 255.0
    img = np.expand_dims(img, axis=(0, -1))

    prediction = model.predict(img)

    if prediction[0][0] >= 0.5:
        st.success("Prediction: Dog 🐶")
    else:
        st.success("Prediction: Cat 🐱")
