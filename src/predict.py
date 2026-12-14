
import tensorflow as tf
import numpy as np

from pathlib import Path
from PIL import Image


# Project Configuration
MODEL_PATH = Path("models/best_cnn.keras")

IMAGE_SIZE = (180, 180)

CLASS_NAMES = ["Cat", "Dog"]


# Load Trained Model
def load_model():

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Model loaded successfully!")

    return model


# Preprocess Image
def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32)

    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# Make Prediction
def predict_image(image_path):

    model = load_model()

    image_array = preprocess_image(image_path)

    prediction = model.predict(image_array, verbose=0)[0][0]

    predicted_class = 1 if prediction >= 0.5 else 0

    confidence = (
        prediction if predicted_class == 1
        else 1 - prediction
    )

    print("\n========== PREDICTION ==========")

    print("Predicted Class:", CLASS_NAMES[predicted_class])

    print("Confidence:", f"{confidence * 100:.2f}%")

    print("================================")

    return CLASS_NAMES[predicted_class], confidence


if __name__ == "__main__":

    image_path = r"C:\Users\HP\Downloads\download.jpeg"

    predict_image(image_path)
