# SignSpeak: Real-Time Sign Language Translator

This project uses your TensorFlow Lite model to detect hand-sign gestures in real time and convert them into text and speech.

## Project Structure

```text
SignSpeak_Project/
├── model/
│   ├── sign_model.tflite
│   └── labels.pkl
├── backend/
│   ├── app.py
│   └── requirements.txt
└── frontend/
    ├── index.html
    ├── script.js
    └── style.css
```

## 1) Start Flask Backend

> Recommended Python: **3.10 - 3.12** (TensorFlow Lite support is limited on Python 3.13+).

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Backend runs on: `http://127.0.0.1:5000`

## 2) Open Frontend

Open `frontend/index.html` in a browser (or serve `frontend/` via any static server).

Allow webcam permission when prompted.

## Features

- Real-time webcam + MediaPipe Hands tracking (21 landmarks)
- Landmark extraction (`x, y, z`) and POST to Flask `/predict`
- TFLite inference with your `model/sign_model.tflite`
- Live gesture prediction display
- Text formation with controls:
  - Add Letter
  - Space
  - Clear
- Auto-correct using Levenshtein distance
- Text-to-speech with Web Speech API
