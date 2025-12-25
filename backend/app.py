import os
import json
import uuid
import tempfile
import numpy as np
import cv2
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# ===============================
# Flask setup
# ===============================
app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "gif", "webp"}

# ===============================
# Load model
# ===============================
model = tf.keras.models.load_model(
    "model/final_efficientnet_model.keras",
    compile=False,
    safe_mode=False,
)

# Load class labels
with open("model/class_indices.json", "r") as f:
    class_indices = json.load(f)
inv_map = {v: k for k, v in class_indices.items()}

# ===============================
# Build Functional Graph for Grad-CAM
# ===============================
backbone = model.layers[0]
head_layers = model.layers[1:]

inputs = tf.keras.Input(shape=(224,224,3))
x = backbone(inputs)
for layer in head_layers:
    x = layer(x)
functional_model = tf.keras.Model(inputs, x)

last_conv = backbone.get_layer("top_conv")

backbone_multi = tf.keras.Model(
    inputs=backbone.input,
    outputs=[last_conv.output, backbone.output]
)

# ===============================
# Helpers
# ===============================
def is_allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ===============================
# Grad-CAM (your exact math + preprocessing)
# ===============================
def generate_gradcam(img_path, out_path):

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224,224))
    img = preprocess_input(img.astype("float32"))
    img_array = np.expand_dims(img, axis=0)

    with tf.GradientTape() as tape:
        conv_output, backbone_embedding = backbone_multi(img_array)
        tape.watch(conv_output)

        x = backbone_embedding
        for layer in head_layers:
            x = layer(x)

        class_index = tf.argmax(x[0])
        loss = x[:, class_index]

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)

    heatmap = cv2.resize(heatmap.numpy(), (224,224))
    heatmap = np.uint8(255 * (1 - heatmap))  
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)


    original = cv2.imread(img_path)
    h, w, _ = original.shape

    heatmap = cv2.resize(heatmap, (w, h))
    overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

    cv2.imwrite(out_path, overlay)

    return img_array

# ===============================
# Prediction Route
# ===============================
@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "No file uploaded"}), 400

    filename = secure_filename(file.filename)
    if not is_allowed(filename):
        return jsonify({"error": "Unsupported file type"}), 400

    tmp_path = None

    try:
        _, ext = os.path.splitext(filename)
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=ext or ".jpg", dir=UPLOAD_FOLDER
        ) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        heatmap_name = f"cam_{uuid.uuid4().hex}.jpg"
        heatmap_path = os.path.join(UPLOAD_FOLDER, heatmap_name)

        img_array = generate_gradcam(tmp_path, heatmap_path)

        pred = float(functional_model.predict(img_array)[0][0])
        pred = float(np.clip(pred, 0.0, 1.0))

        label = inv_map[int(pred >= 0.5)]
        confidence = pred if pred >= 0.5 else 1 - pred

        return jsonify({
            "prediction": label,
            "confidence": round(confidence * 100, 2),
            "heatmap_url": f"/uploads/{heatmap_name}"
        })

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Failed to process image"}), 500

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

# ===============================
# Serve heatmaps
# ===============================
@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

# ===============================
# Run
# ===============================
if __name__ == "__main__":
    app.run(debug=True)
