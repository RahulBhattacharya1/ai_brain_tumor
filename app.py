
import os, io, numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

IMG_SIZE = 224

st.set_page_config(page_title="Brain Tumor Classifier", layout="centered")
st.title("Brain Tumor Classifier")
st.write("Upload a brain MRI image. The model predicts Tumor vs No Tumor.")

@st.cache_resource(show_spinner=False)
def load_interpreter():
    model_path = os.path.join("model", "model.tflite")
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter, interpreter.get_input_details(), interpreter.get_output_details()

interpreter, input_details, output_details = load_interpreter()

def preprocess(img):
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

def predict(img):
    x = preprocess(img)
    interpreter.set_tensor(input_details[0]['index'], x)
    interpreter.invoke()
    return float(interpreter.get_tensor(output_details[0]['index']).squeeze())

uploaded = st.file_uploader("Upload MRI image", type=["jpg","jpeg","png"])
if uploaded:
    image = Image.open(io.BytesIO(uploaded.read()))
    st.image(image, caption="Input image", use_column_width=True)
    with st.spinner("Predicting..."):
        p = predict(image)
    st.success(f"Probability of Tumor: {p:.3f}")
    st.write("Prediction:", "Tumor" if p >= 0.5 else "No Tumor")
else:
    st.info("Upload an image to start.")
