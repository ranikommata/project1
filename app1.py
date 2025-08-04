import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np
from PIL import Image

# Load model and class names
model = tf.keras.models.load_model('waste_classifier_model.h5')
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

def predict_waste(img):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)
    return class_names[class_index], confidence

# Streamlit UI
st.title("Waste Classifier")
st.write("Upload an image of waste, and the model will classify it.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_column_width=True)

    if st.button("Classify"):
        label, confidence = predict_waste(img)
        st.success(f"Predicted: **{label}** with {confidence*100:.2f}% confidence.")