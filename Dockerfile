# ── Base image ────────────────────────────────────────────────────────────────
# python:3.12-slim is the smallest official image that ships pip + venv support.
# Do NOT use python:3.14 — numpy / opencv wheels are not yet published for it.
FROM python:3.12-slim

# ── System libraries ──────────────────────────────────────────────────────────
# Required by:
#   opencv-python-headless  →  libglib2.0-0, libgl1, libsm6, libxext6, libxrender1
#   mediapipe               →  same set (links against libGL / libX*)
#   scikit-image            →  no extra system libs needed (pure Python + numpy)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────────
# Copy requirements first so Docker can cache this layer independently of code.
COPY requirements.txt .

# Install everything from requirements.txt, but swap opencv-python (needs a
# display server) for opencv-python-headless (safe inside a container).
# sed replaces the package name in-place; the substitution is exact so it
# won't accidentally match opencv-python-headless if already listed.
RUN sed 's/^opencv-python$/opencv-python-headless/' requirements.txt \
        > /tmp/req_docker.txt \
    && pip install --no-cache-dir -r /tmp/req_docker.txt \
    && rm /tmp/req_docker.txt

# ── Application code ──────────────────────────────────────────────────────────
# Secrets (.env, Firebase key JSON) are intentionally NOT copied here.
# Mount the Firebase key at runtime — see the "Run" section below.
COPY app/        ./app/
COPY templates/  ./templates/
COPY main.py     .
COPY .env.example .env.example

# ── Runtime environment variables ─────────────────────────────────────────────
# Flask server
ENV FLASK_HOST=0.0.0.0
ENV FLASK_PORT=5000

# Firebase key — mount at runtime, never bake into the image.
#   docker run -v /host/path/key.json:/app/serviceAccountKey.json:ro ...
ENV FIREBASE_SERVICE_ACCOUNT_PATH=/app/serviceAccountKey.json

# ── Phase 3: Minutiae RANSAC matching (primary matcher) ───────────────────────
# Score = inliers / min(|query|, |enrolled|).  Genuine webcam: 0.30–0.70.
# Lower to 0.18 for blurry/low-res captures; raise to 0.30 for stricter security.
ENV MINUTIAE_MATCH_THRESHOLD=0.22

# ── Phase 2: RidgePrint Gabor matching (fallback for gabor-enrolled templates) ─
# Cosine similarity threshold.  Genuine webcam: 0.55–0.88.
ENV GABOR_COSINE_MIN=0.52

# ── Face matching ─────────────────────────────────────────────────────────────
ENV FACE_COSINE_MIN=0.82

# ── Handedness enforcement ────────────────────────────────────────────────────
# Set to 0 to disable if MediaPipe legacy API is unavailable in the target env.
ENV HAND_SIDE_ENFORCEMENT=1

# ── Legacy thresholds (kept for backwards-compatible verification of old templates)
ENV SIFT_RATIO_TEST=0.7
ENV MIN_GOOD_MATCHES=12
ENV SIFT_MIN_RATIO=0.07
ENV MATCH_DISTANCE_THRESHOLD=45

EXPOSE 5000

# ── Entrypoint ────────────────────────────────────────────────────────────────
CMD ["python", "main.py"]
