"""
Face embedding without extra ML stacks (no TensorFlow / InsightFace build).
Detects face with OpenCV Haar cascade, resizes to a fixed grid, L2-normalizes — cosine match at verify.
Good for demos; not liveness-safe or bank-grade.
"""
import base64
from typing import Tuple

import cv2
import numpy as np

FACE_GRID = 64  # 64x64 gray -> 4096-d vector
_cascade = None


def _detector():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _cascade


def extract_face_embedding(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image.")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = _detector().detectMultiScale(
        gray,
        scaleFactor=1.12,
        minNeighbors=5,
        minSize=(64, 64),
    )
    if len(faces) == 0:
        raise ValueError(
            "No face detected. Face the camera, plain background, good light, ~arm's length."
        )
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    roi = gray[y : y + h, x : x + w]
    roi = cv2.resize(roi, (FACE_GRID, FACE_GRID), interpolation=cv2.INTER_AREA)
    v = roi.astype(np.float32).flatten()
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("Invalid face patch.")
    return v / n


def encode_face_embedding(emb: np.ndarray) -> Tuple[str, int, int]:
    flat = np.asarray(emb, dtype=np.float32).flatten()
    raw = flat.tobytes()
    b64 = base64.b64encode(raw).decode("utf-8")
    return b64, int(flat.size), 1


def decode_face_embedding(descriptor_b64: str, dim: int) -> np.ndarray:
    raw = base64.b64decode(descriptor_b64.encode("utf-8"))
    arr = np.frombuffer(raw, dtype=np.float32).copy()
    if arr.size != dim:
        raise ValueError("Stored face template size does not match expected embedding length.")
    out = np.asarray(arr, dtype=np.float32).flatten()
    n = float(np.linalg.norm(out))
    if n > 1e-9:
        out = out / n
    return out


def face_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).flatten()
    b = np.asarray(b, dtype=np.float64).flatten()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
