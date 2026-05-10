from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

import numpy as np
import pickle
from flask import Flask, jsonify, request
from flask_cors import CORS

Interpreter = None
try:
    from tflite_runtime.interpreter import Interpreter  # type: ignore
except ImportError:
    try:
        from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
    except ImportError:
        Interpreter = None


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "sign_model.tflite"
LABELS_PATH = MODEL_DIR / "labels.pkl"


app = Flask(__name__)
CORS(app)

AUTOCORRECT_WORDS = [
    "hello",
    "hi",
    "cool",
    "good",
    "yes",
    "no",
    "help",
    "stop",
    "go",
    "ok",
    "thanks",
    "please",
    "sorry",
]


def load_labels(path: Path) -> list[str]:
    with path.open("rb") as f:
        labels_obj = pickle.load(f)

    if isinstance(labels_obj, dict):
        if all(isinstance(k, int) for k in labels_obj.keys()):
            return [str(labels_obj[i]) for i in sorted(labels_obj.keys())]
        if all(isinstance(v, int) for v in labels_obj.values()):
            reverse_map = {v: k for k, v in labels_obj.items()}
            return [str(reverse_map[i]) for i in sorted(reverse_map.keys())]
        return [str(v) for v in labels_obj.values()]

    if isinstance(labels_obj, (list, tuple, np.ndarray)):
        return [str(x) for x in labels_obj]

    raise ValueError("Unsupported labels.pkl format.")


def prepare_landmark_input(landmarks: list[float], input_shape: tuple[int, ...], input_dtype: Any) -> np.ndarray:
    values = np.asarray(landmarks, dtype=np.float32)
    if values.size != 63:
        raise ValueError("Expected exactly 63 landmark values (21 * 3).")

    # Typical shapes are [1, 63] or [1, 21, 3]. This supports both.
    target_shape = [d if d > 0 else 1 for d in input_shape]
    sample = values.reshape((1, 63))

    try:
        sample = sample.reshape(target_shape)
    except ValueError:
        # Fall back to the common 3D layout if model expects it.
        if len(target_shape) == 3:
            sample = values.reshape((1, 21, 3))
        else:
            raise ValueError(f"Cannot reshape input to model shape {input_shape}.")

    return sample.astype(input_dtype)


def prepare_image_input(image_values: list[float], input_shape: tuple[int, ...], input_dtype: Any) -> np.ndarray:
    target_shape = tuple(d if d > 0 else 1 for d in input_shape)
    expected_size = int(np.prod(target_shape))

    values = np.asarray(image_values, dtype=np.float32)
    if values.size != expected_size:
        raise ValueError(
            f"Expected {expected_size} image values for model shape {input_shape}, got {values.size}."
        )

    sample = values.reshape(target_shape)
    if np.issubdtype(input_dtype, np.floating):
        # Ensure model input is normalized as requested.
        sample = sample / 255.0 if float(np.max(sample)) > 1.0 else sample
        sample = np.clip(sample, 0.0, 1.0)
    else:
        sample = np.clip(sample * 255.0 if float(np.max(sample)) <= 1.0 else sample, 0, 255)
    return sample.astype(input_dtype)


def autocorrect(word: str) -> str:
    """Return a corrected word only when similarity is strong and safe."""
    clean_word = word.strip().lower()
    if len(clean_word) < 3:
        return word

    suggestions = difflib.get_close_matches(clean_word, AUTOCORRECT_WORDS, n=1, cutoff=0.72)
    if not suggestions:
        return word

    suggestion = suggestions[0]
    if abs(len(clean_word) - len(suggestion)) > 2:
        return word

    return suggestion


if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

if not LABELS_PATH.exists():
    raise FileNotFoundError(f"Labels file not found: {LABELS_PATH}")

if Interpreter is None:
    raise RuntimeError(
        "No TFLite interpreter available. Install tensorflow (Python <= 3.12) "
        "or tflite-runtime in your environment."
    )


labels = load_labels(LABELS_PATH)
interpreter = Interpreter(model_path=str(MODEL_PATH))
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_shape = tuple(int(x) for x in input_details[0]["shape"])
input_dtype = input_details[0]["dtype"]
model_input_kind = "landmarks" if np.prod([d for d in input_shape if d > 0]) in (63, 21 * 3) else "image"


@app.get("/health")
def health() -> Any:
    return jsonify(
        {
            "status": "ok",
            "labels_count": len(labels),
            "input_shape": list(input_shape),
            "input_kind": model_input_kind,
        }
    )


@app.post("/predict")
def predict() -> Any:
    try:
        payload = request.get_json(silent=True) or {}
        model_input = None
        if model_input_kind == "landmarks":
            landmarks = payload.get("landmarks")
            if not isinstance(landmarks, list):
                return jsonify({"error": "Invalid payload. 'landmarks' must be an array."}), 400
            model_input = prepare_landmark_input(
                landmarks=landmarks,
                input_shape=input_shape,
                input_dtype=input_dtype,
            )
        else:
            image_values = payload.get("image")
            if not isinstance(image_values, list):
                return jsonify({"error": "Invalid payload. 'image' must be an array."}), 400
            model_input = prepare_image_input(
                image_values=image_values,
                input_shape=input_shape,
                input_dtype=input_dtype,
            )

        interpreter.set_tensor(input_details[0]["index"], model_input)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])[0]

        predicted_idx = int(np.argmax(output))
        confidence = float(output[predicted_idx])

        label = labels[predicted_idx] if predicted_idx < len(labels) else str(predicted_idx)

        return jsonify(
            {
                "label": label,
                "confidence": confidence,
            }
        )
    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:  # pylint: disable=broad-except
        return jsonify({"error": f"Prediction failed: {err}"}), 500


@app.post("/autocorrect")
def autocorrect_text() -> Any:
    try:
        payload = request.get_json(silent=True) or {}
        sentence = payload.get("text")
        if not isinstance(sentence, str):
            return jsonify({"error": "Invalid payload. 'text' must be a string."}), 400

        words = sentence.split()
        corrected_words = [autocorrect(word) for word in words]
        corrected_text = " ".join(corrected_words)
        return jsonify({"text": corrected_text})
    except Exception as err:  # pylint: disable=broad-except
        return jsonify({"error": f"Autocorrect failed: {err}"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
