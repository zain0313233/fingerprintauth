# ── Build stage ───────────────────────────────────────────────────────────────
FROM python:3.12-slim

# System libraries required by OpenCV (headless) and MediaPipe
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies (separate layer for cache efficiency)
COPY requirements.txt .

# Replace opencv-python with the headless build — no display server needed in a container.
RUN pip install --no-cache-dir \
        flask \
        firebase-admin \
        "opencv-python-headless" \
        "numpy>=1.26,<3" \
        python-dotenv \
        requests \
        mediapipe

# Copy application code (secrets are NOT copied — see .dockerignore / mount at runtime)
COPY app/        ./app/
COPY templates/  ./templates/
COPY main.py     .
COPY .env.example .env.example

# ── Runtime configuration ──────────────────────────────────────────────────────
# Firebase service account key: mount at runtime, do NOT bake into the image.
#   docker run -v /host/path/to/key.json:/app/serviceAccountKey.json ...
# Or pass via environment variable:
#   docker run -e FIREBASE_SERVICE_ACCOUNT_PATH=/run/secrets/key.json ...
ENV FIREBASE_SERVICE_ACCOUNT_PATH=/app/serviceAccountKey.json
ENV FLASK_HOST=0.0.0.0
ENV FLASK_PORT=5000

# Tunable matching thresholds (override with -e flags or a .env bind-mount)
ENV SIFT_RATIO_TEST=0.7
ENV MIN_GOOD_MATCHES=12
ENV SIFT_MIN_RATIO=0.07
ENV MATCH_DISTANCE_THRESHOLD=45
ENV FACE_COSINE_MIN=0.82
ENV HAND_SIDE_ENFORCEMENT=1

EXPOSE 5000

# ── Run ───────────────────────────────────────────────────────────────────────
CMD ["python", "main.py"]
