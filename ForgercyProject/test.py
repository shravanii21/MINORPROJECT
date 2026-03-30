import cv2
import numpy as np
from PIL import Image, ImageChops, UnidentifiedImageError
from tkinter import Tk
from tkinter.filedialog import askopenfilename
import sys
import os

# -------------------------------
# 📂 HIDE ROOT WINDOW
# -------------------------------
Tk().withdraw()

# -------------------------------
# 📂 SELECT IMAGE
# -------------------------------
img_path = askopenfilename(title="Select Image")

if not img_path:
    print("❌ No image selected. Exiting.")
    sys.exit()

# -------------------------------
# 📸 LOAD IMAGE SAFELY
# -------------------------------
try:
    original = Image.open(img_path)
except UnidentifiedImageError:
    print("❌ Invalid image file!")
    sys.exit()

# -------------------------------
# 🔍 ELA (Error Level Analysis)
# -------------------------------
temp_path = "temp.jpg"
ela_path = "ela.jpg"

original.save(temp_path, quality=90)
compressed = Image.open(temp_path)

ela = ImageChops.difference(original, compressed)
ela.save(ela_path)

# Convert to grayscale
ela_gray = Image.open(ela_path).convert("L")
gray_np = np.array(ela_gray, "uint8")

cv2.imshow("ELA Image", gray_np)
cv2.waitKey(0)
cv2.destroyAllWindows()

# -------------------------------
# 🤖 LOAD TRAINED MODEL
# -------------------------------
model_path = "trained/model.yml"

if not os.path.exists(model_path):
    print("❌ Model not found! Please run train.py first.")
    sys.exit()

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(model_path)

# -------------------------------
# 🔮 PREDICTION
# -------------------------------
try:
    label, confidence = recognizer.predict(gray_np)
except Exception as e:
    print("❌ Prediction error:", e)
    sys.exit()

# -------------------------------
# 📊 RESULT DISPLAY
# -------------------------------
confidence_score = round(100 - confidence, 2)

print("\n📊 -------- RESULT --------")
print("🖼 Image:", os.path.basename(img_path))
print("🔍 Confidence Score:", confidence_score, "%")

if label == 1:
    print("✅ RESULT: REAL IMAGE")
else:
    print("❌ RESULT: FAKE IMAGE")

print("--------------------------\n")

# -------------------------------
# 🧹 CLEAN TEMP FILES
# -------------------------------
if os.path.exists(temp_path):
    os.remove(temp_path)

# (optional) keep ELA image for report
# os.remove(ela_path)