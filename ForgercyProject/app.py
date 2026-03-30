from flask import Flask, render_template, request
import cv2
import numpy as np
from PIL import Image, ImageChops
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def detect_forgery(img_path):
    original = Image.open(img_path)

    # ELA
    original.save("temp.jpg", quality=90)
    compressed = Image.open("temp.jpg")
    ela = ImageChops.difference(original, compressed)
    ela.save("ela.jpg")

    ela_gray = Image.open("ela.jpg").convert("L")
    gray_np = np.array(ela_gray, "uint8")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trained/model.yml")

    label, confidence = recognizer.predict(gray_np)
    confidence_score = round(100 - confidence, 2)

    result = "REAL IMAGE" if label == 1 else "FAKE IMAGE"

    return result, confidence_score

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    image_path = None

    if request.method == "POST":
        file = request.files["image"]
        if file:
            path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(path)

            result, confidence = detect_forgery(path)
            image_path = path

    return render_template("index.html", result=result,
                           confidence=confidence, image_path=image_path)

if __name__ == "__main__":
    app.run(debug=True, port=5002)