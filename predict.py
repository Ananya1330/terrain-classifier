import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import os

# Load model once (can cache in Streamlit)
MODEL_PATH = os.path.join("models", "model.h5")
model = load_model(MODEL_PATH)

# Class labels must match the training order
CLASS_LABELS = ['Forest', 'River', 'Residential', 'SeaLake']  # ← Update this as per your data

def predict_image_class(image_path):
    """
    Takes an image path and returns the predicted class label.
    """
    try:
        # Load and preprocess the image
        img = load_img(image_path, target_size=(64, 64))
        img_array = img_to_array(img) / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

        # Predict
        prediction = model.predict(img_array)
        predicted_class_index = np.argmax(prediction[0])
        predicted_label = CLASS_LABELS[predicted_class_index]

        return predicted_label
    except Exception as e:
        return f"❌ Error: {str(e)}"

