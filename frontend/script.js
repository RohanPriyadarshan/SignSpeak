const videoElement = document.getElementById("input-video");
const canvasElement = document.getElementById("output-canvas");
const canvasCtx = canvasElement.getContext("2d");

const predictionEl = document.getElementById("prediction");
const currentWordEl = document.getElementById("current-word");
const finalSentenceEl = document.getElementById("final-sentence");
const cameraStatusEl = document.getElementById("camera-status");
const statusPillEl = document.getElementById("status-pill");

const btnAdd = document.getElementById("btn-add");
const btnSpace = document.getElementById("btn-space");
const btnClear = document.getElementById("btn-clear");
const btnAutoCorrect = document.getElementById("btn-autocorrect");
const btnSpeak = document.getElementById("btn-speak");

const BACKEND_URL = "http://127.0.0.1:5000/predict";
const HEALTH_URL = "http://127.0.0.1:5000/health";
const AUTOCORRECT_URL = "http://127.0.0.1:5000/autocorrect";
const PREDICTION_INTERVAL_MS = 250;
const CONFIDENCE_THRESHOLD = 0.4;

let latestPrediction = "";
let sentenceBuffer = "";
let lastPredictionTimestamp = 0;
let isSending = false;
let backendInputKind = "landmarks";
let backendInputShape = [1, 63];
let previousUiPrediction = "";
let availableVoices = [];
let noHandSince = 0;

const roiCanvas = document.createElement("canvas");
const roiCtx = roiCanvas.getContext("2d");

function updateTextViews() {
  const sentence = sentenceBuffer.trim();
  const words = sentence.split(/\s+/).filter(Boolean);
  const currentWord = words.length ? words[words.length - 1] : "";
  currentWordEl.textContent = currentWord || "-";
  finalSentenceEl.textContent = sentence || "-";
}

function addLetter() {
  if (!latestPrediction || latestPrediction === "-") return;
  sentenceBuffer += latestPrediction;
  updateTextViews();
}

function addSpace() {
  if (sentenceBuffer.length && !sentenceBuffer.endsWith(" ")) {
    sentenceBuffer += " ";
  }
  updateTextViews();
}

function clearText() {
  sentenceBuffer = "";
  updateTextViews();
}

async function autoCorrectBuffer() {
  const text = sentenceBuffer.trim();
  if (!text) return;

  try {
    const response = await fetch(AUTOCORRECT_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    const data = await response.json();
    if (!response.ok) return;
    sentenceBuffer = `${String(data.text || text)} `;
    updateTextViews();
  } catch (error) {
    // Keep existing text unchanged if backend autocorrect is unavailable.
  }
}

function speakSentence() {
  const text = sentenceBuffer.trim();
  if (!text) return;

  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 1;
  utterance.pitch = 1;
  utterance.lang = "en-US";
  const preferred = availableVoices.find(
    (v) =>
      /en/i.test(v.lang) &&
      (/natural|zira|aria|google|samantha|david|hazel/i.test(v.name) || v.localService)
  );
  if (preferred) utterance.voice = preferred;

  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utterance);
}

function setStatusPill(text, kind) {
  statusPillEl.textContent = text;
  statusPillEl.classList.remove("active", "idle", "error");
  statusPillEl.classList.add(kind);
}

function setPredictionText(text) {
  if (text === previousUiPrediction) return;
  predictionEl.textContent = text;
  previousUiPrediction = text;
}

function updateVoiceList() {
  availableVoices = window.speechSynthesis.getVoices();
}

async function sendPredictionPayload(payload) {
  const now = Date.now();
  if (isSending || now - lastPredictionTimestamp < PREDICTION_INTERVAL_MS) return;
  isSending = true;
  lastPredictionTimestamp = now;

  try {
    const response = await fetch(BACKEND_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await response.json();
    if (!response.ok) {
      setPredictionText(`Error: ${data.error || "Backend failed"}`);
      setStatusPill("Prediction Error", "error");
      return;
    }

    if (typeof data.confidence === "number" && data.confidence >= CONFIDENCE_THRESHOLD) {
      latestPrediction = String(data.label ?? "-");
      setPredictionText(`${latestPrediction} (${data.confidence.toFixed(2)})`);
      setStatusPill("Camera Active", "active");
    } else {
      latestPrediction = "-";
      setPredictionText("Low confidence");
    }
  } catch (error) {
    setPredictionText("Backend unreachable");
    setStatusPill("Backend Offline", "error");
  } finally {
    isSending = false;
  }
}

function flattenLandmarks(handLandmarks) {
  const values = [];
  for (const lm of handLandmarks) {
    values.push(lm.x, lm.y, lm.z);
  }
  return values;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function extractHandRoiTensor(handLandmarks) {
  const expectedHeight = backendInputShape[1] || 64;
  const expectedWidth = backendInputShape[2] || 64;
  const expectedChannels = backendInputShape[3] || 3;

  if (expectedChannels !== 3) {
    throw new Error("Unsupported image channel count from model.");
  }

  const xs = handLandmarks.map((lm) => lm.x);
  const ys = handLandmarks.map((lm) => lm.y);
  const minX = clamp(Math.min(...xs) - 0.1, 0, 1);
  const maxX = clamp(Math.max(...xs) + 0.1, 0, 1);
  const minY = clamp(Math.min(...ys) - 0.1, 0, 1);
  const maxY = clamp(Math.max(...ys) + 0.1, 0, 1);

  const srcW = videoElement.videoWidth || 640;
  const srcH = videoElement.videoHeight || 480;
  const sx = Math.floor(minX * srcW);
  const sy = Math.floor(minY * srcH);
  const sw = Math.max(2, Math.floor((maxX - minX) * srcW));
  const sh = Math.max(2, Math.floor((maxY - minY) * srcH));

  roiCanvas.width = expectedWidth;
  roiCanvas.height = expectedHeight;
  roiCtx.drawImage(videoElement, sx, sy, sw, sh, 0, 0, expectedWidth, expectedHeight);

  const imageData = roiCtx.getImageData(0, 0, expectedWidth, expectedHeight).data;
  const pixels = [];
  for (let i = 0; i < imageData.length; i += 4) {
    pixels.push(imageData[i] / 255, imageData[i + 1] / 255, imageData[i + 2] / 255);
  }

  // Add batch dimension if backend expects [1, H, W, 3].
  if (backendInputShape.length === 4 && backendInputShape[0] === 1) {
    return [ ...pixels ];
  }
  return pixels;
}

async function fetchBackendConfig() {
  try {
    const response = await fetch(HEALTH_URL);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Health check failed");

    if (Array.isArray(data.input_shape)) backendInputShape = data.input_shape;
    if (typeof data.input_kind === "string") backendInputKind = data.input_kind;
  } catch (error) {
    cameraStatusEl.textContent = "Backend health check failed";
    setStatusPill("Backend Offline", "error");
  }
}

function drawResults(results) {
  canvasElement.width = videoElement.videoWidth || 640;
  canvasElement.height = videoElement.videoHeight || 480;

  canvasCtx.save();
  canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
  canvasCtx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);

  if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
    noHandSince = 0;
    setStatusPill("Camera Active", "active");
    cameraStatusEl.textContent = "Camera active";

    for (const landmarks of results.multiHandLandmarks) {
      drawConnectors(canvasCtx, landmarks, HAND_CONNECTIONS, {
        color: "#22d3ee",
        lineWidth: 3
      });
      drawLandmarks(canvasCtx, landmarks, {
        color: "#38bdf8",
        lineWidth: 1,
        radius: 3
      });
    }

    const firstHand = results.multiHandLandmarks[0];
    if (backendInputKind === "landmarks") {
      const flattened = flattenLandmarks(firstHand);
      sendPredictionPayload({ landmarks: flattened });
    } else {
      const imageTensor = extractHandRoiTensor(firstHand);
      sendPredictionPayload({ image: imageTensor });
    }
  } else {
    if (noHandSince === 0) noHandSince = Date.now();
    if (Date.now() - noHandSince > 600) {
      latestPrediction = "-";
      setPredictionText("No hand detected");
      setStatusPill("No Hand", "idle");
      cameraStatusEl.textContent = "No hand in frame";
    }
    latestPrediction = "-";
  }

  canvasCtx.restore();
}

async function init() {
  await fetchBackendConfig();

  const hands = new Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
  });

  hands.setOptions({
    maxNumHands: 1,
    modelComplexity: 1,
    minDetectionConfidence: 0.6,
    minTrackingConfidence: 0.5
  });

  hands.onResults(drawResults);

  const camera = new Camera(videoElement, {
    onFrame: async () => {
      await hands.send({ image: videoElement });
    },
    width: 640,
    height: 480
  });

  try {
    await camera.start();
    cameraStatusEl.textContent = "Camera active";
    setStatusPill("Camera Active", "active");
  } catch (error) {
    cameraStatusEl.textContent = "Failed to start camera. Please allow permission.";
    setStatusPill("Camera Error", "error");
  }
}

btnAdd.addEventListener("click", addLetter);
btnSpace.addEventListener("click", addSpace);
btnClear.addEventListener("click", clearText);
btnAutoCorrect.addEventListener("click", autoCorrectBuffer);
btnSpeak.addEventListener("click", speakSentence);

updateTextViews();
updateVoiceList();
window.speechSynthesis.onvoiceschanged = updateVoiceList;
init();
