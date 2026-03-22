# app.py
from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import base64
import os
from scipy.ndimage import interpolation

# -----------------------------
# 1) Flask App
# -----------------------------
app = Flask(__name__, template_folder="templates", static_folder="static")

# -----------------------------
# 2) Load trained models
# -----------------------------
ANN_MODEL_PATH = os.path.join("models", "ann_model.h5")
CNN_MODEL_PATH = os.path.join("models", "cnn_model.h5")

try:
    ann_model = load_model(ANN_MODEL_PATH)
    cnn_model = load_model(CNN_MODEL_PATH)
    print("Models loaded successfully!")
except Exception as e:
    print("Error loading models:", e)
    exit(1)

# -----------------------------
# 3) Preprocessing function
# -----------------------------
def preprocess_image(img_data):
    """
    Converts a base64 canvas image into MNIST-style 28x28 digit.
    Includes:
      - grayscale
      - invert
      - crop to bounding box
      - resize to 20x20
      - center via center-of-mass
      - pad to 28x28
      - normalize
    Returns:
        ann_input: (1,784)
        cnn_input: (1,28,28,1)
    """
    # 1️⃣ Decode base64 → OpenCV
    img_bytes = base64.b64decode(img_data.split(",")[1])
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # 2️⃣ Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3️⃣ Invert colors (white digit, black background)
    gray = cv2.bitwise_not(gray)

    # 4️⃣ Threshold
    _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)

    # 5️⃣ Crop to bounding box
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        digit = thresh[y:y+h, x:x+w]
    else:
        digit = thresh

    # 6️⃣ Resize to 20x20 keeping aspect ratio
    h, w = digit.shape
    if h > w:
        new_h = 20
        new_w = max(1, int(w * 20 / h))
    else:
        new_w = 20
        new_h = max(1, int(h * 20 / w))
    resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 7️⃣ Pad to 28x28
    top = (28 - new_h) // 2
    bottom = 28 - new_h - top
    left = (28 - new_w) // 2
    right = 28 - new_w - left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

    # 8️⃣ Center the digit via center-of-mass
    def center_image(img28):
        cy, cx = np.array(np.where(img28 > 0)).mean(axis=1)
        shiftx = np.round(img28.shape[1]/2.0 - cx).astype(int)
        shifty = np.round(img28.shape[0]/2.0 - cy).astype(int)
        M = np.float32([[1,0,shiftx],[0,1,shifty]])
        shifted = cv2.warpAffine(img28, M, (28,28), borderValue=0)
        return shifted

    centered = center_image(padded)

    # 9️⃣ Normalize to 0–1
    norm = centered.astype("float32") / 255.0

    # 1️⃣0️⃣ Create ANN and CNN inputs
    ann_input = norm.flatten().reshape(1, 784)
    cnn_input = norm.reshape(1, 28, 28, 1)

    return ann_input, cnn_input

# -----------------------------
# 4) Routes
# -----------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        img_data = data.get("image")
        if not img_data:
            return jsonify({"error": "No image provided"}), 400

        ann_input, cnn_input = preprocess_image(img_data)

        # ANN prediction
        ann_probs = ann_model.predict(ann_input, verbose=0)[0]
        ann_pred = int(np.argmax(ann_probs))
        ann_conf = float(np.max(ann_probs))

        # CNN prediction
        cnn_probs = cnn_model.predict(cnn_input, verbose=0)[0]
        cnn_pred = int(np.argmax(cnn_probs))
        cnn_conf = float(np.max(cnn_probs))

        return jsonify({
            "ann": {"digit": ann_pred, "confidence": ann_conf},
            "cnn": {"digit": cnn_pred, "confidence": cnn_conf}
        })
    except Exception as e:
        print("Prediction error:", e)
        return jsonify({"error": "Prediction failed"}), 500

# -----------------------------
# 5) Run Flask
# -----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)