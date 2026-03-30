import cv2
import os
import numpy as np
from PIL import Image, ImageChops, UnidentifiedImageError

# -------------------------------
# 🤖 CREATE MODEL
# -------------------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()

data_path = "Data"

faces = []
labels = []

# -------------------------------
# 📂 CHECK DATA FOLDER
# -------------------------------
if not os.path.exists(data_path):
    print("❌ Data folder not found!")
    exit()

# -------------------------------
# 📸 LOAD IMAGES + APPLY ELA
# -------------------------------
for file in os.listdir(data_path):

    if not file.lower().endswith(".jpg"):
        continue

    img_path = os.path.join(data_path, file)

    try:
        original = Image.open(img_path)

        # 🔍 ELA PROCESS
        original.save("temp.jpg", quality=90)
        compressed = Image.open("temp.jpg")

        ela = ImageChops.difference(original, compressed)

        # Convert to grayscale
        img = ela.convert("L")

        # Resize (VERY IMPORTANT)
        img = img.resize((100, 100))

    except UnidentifiedImageError:
        print("⚠ Skipping invalid image:", file)
        continue

    img_np = np.array(img, "uint8")

    try:
        label = int(file.split("_")[0])  # 1 = REAL, 2 = FAKE
    except:
        print("⚠ Invalid filename format:", file)
        continue

    faces.append(img_np)
    labels.append(label)

# -------------------------------
# ❌ CHECK EMPTY DATA
# -------------------------------
if len(faces) == 0:
    print("❌ No valid images found for training!")
    exit()

# -------------------------------
# 🧠 TRAIN MODEL
# -------------------------------
print("🔄 Training started...")

recognizer.train(faces, np.array(labels))

# -------------------------------
# 💾 SAVE MODEL
# -------------------------------
if not os.path.exists("trained"):
    os.makedirs("trained")

recognizer.save("trained/model.yml")

# -------------------------------
# 🧹 CLEAN TEMP FILE
# -------------------------------
if os.path.exists("temp.jpg"):
    os.remove("temp.jpg")

# -------------------------------
# ✅ DONE
# -------------------------------
print("✅ Training completed successfully!")
print("📊 Total images used:", len(faces))