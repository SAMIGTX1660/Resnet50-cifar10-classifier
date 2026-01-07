from flask import Flask, render_template, request
import numpy as np
from PIL import Image
import tensorflow as tf
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model("resnet50_cifar10.keras")

class_names = [
    'Airplane✈️','Automobile🚗','Bird🐦','Cat🐈','Deer',
    'Dog🐶','Frog🐸','Horse🐴','Ship🚢','Truck🚚'
]

def preprocess(image):
    image = image.resize((32, 32))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    image_path = None

    if request.method == "POST":
        file = request.files["image"]

        image_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(image_path)

        img = Image.open(image_path).convert("RGB")
        img = preprocess(img)

        preds = model.predict(img)
        prediction = class_names[np.argmax(preds)]

    return render_template(
        "index.html",
        prediction=prediction,
        image_path=image_path
    )

if __name__ == "__main__":
    app.run(debug=True)
