from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import tensorflow as tf
from PIL import Image
import numpy as np
import io

app = FastAPI()

# Load the model once when the server starts
model = tf.keras.models.load_model("waste_classifier_model.h5")

# Labels should match the model training
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read uploaded image
        image_bytes = await file.read()
        image_array = preprocess_image(image_bytes)

        # Predict
        prediction = model.predict(image_array)
        predicted_index = np.argmax(prediction)
        predicted_label = class_names[predicted_index]
        confidence = float(np.max(prediction)) * 100

        return JSONResponse({
            "predicted_class": predicted_label,
            "confidence": round(confidence, 2)
        })

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})