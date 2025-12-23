import os
import json
import tempfile
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "gif", "webp"}

# Some models exported with older Keras include a batch_shape key that is not
# accepted by newer InputLayer. This shim makes loading tolerant.
# Patch InputLayer to accept legacy batch_shape configs at load time.
_orig_input_init = tf.keras.layers.InputLayer.__init__


def _patched_input_init(self, *args, **kwargs):
    if "batch_shape" in kwargs and "batch_input_shape" not in kwargs:
        kwargs["batch_input_shape"] = kwargs.pop("batch_shape")
    return _orig_input_init(self, *args, **kwargs)


tf.keras.layers.InputLayer.__init__ = _patched_input_init

# Patch Rescaling to normalize dtype configs that may include DTypePolicy dicts.
_orig_rescaling_init = tf.keras.layers.Rescaling.__init__


def _patched_rescaling_init(self, *args, **kwargs):
    dtype_cfg = kwargs.get("dtype")
    if isinstance(dtype_cfg, dict):
        # Config sometimes stores dtype as a serialized policy dict; pick the name.
        kwargs["dtype"] = dtype_cfg.get("config", {}).get("name", "float32")
    elif dtype_cfg is None:
        kwargs["dtype"] = "float32"
    return _orig_rescaling_init(self, *args, **kwargs)


tf.keras.layers.Rescaling.__init__ = _patched_rescaling_init

# Load model
model = tf.keras.models.load_model(
    "model/final_efficientnet_model.keras",
    compile=False,
    safe_mode=False,
)

# Load class labels
with open("model/class_indices.json", "r") as f:
    class_indices = json.load(f)

inv_map = {v: k for k, v in class_indices.items()}

def _is_allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "No file uploaded"}), 400

    safe_name = secure_filename(file.filename)
    if not _is_allowed_file(safe_name):
        return jsonify({"error": "Unsupported file type"}), 400

    tmp_path = None
    try:
        _, ext = os.path.splitext(safe_name)
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=ext or ".png", dir=UPLOAD_FOLDER
        ) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        img = Image.open(tmp_path).convert("RGB")
        img = img.resize((224, 224))
        img = np.array(img)
        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img)

        pred = float(np.squeeze(model.predict(img)))
        pred = float(np.clip(pred, 0.0, 1.0))
        label = inv_map[int(pred >= 0.5)]
        confidence = pred if pred >= 0.5 else 1 - pred

        return jsonify(
            {"prediction": label, "confidence": round(confidence * 100, 2)}
        )
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Failed to process image"}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    app.run(debug=True)
