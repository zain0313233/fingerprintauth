import os
from dotenv import load_dotenv


load_dotenv()


FIREBASE_SERVICE_ACCOUNT_PATH = os.getenv(
    "FIREBASE_SERVICE_ACCOUNT_PATH", "serviceAccountKey.json"
)
MATCH_DISTANCE_THRESHOLD = int(os.getenv("MATCH_DISTANCE_THRESHOLD", "45"))
MIN_GOOD_MATCHES = int(os.getenv("MIN_GOOD_MATCHES", "15"))
# Lowe's ratio-test threshold for SIFT/FLANN matching (lower = stricter).
SIFT_RATIO_TEST = float(os.getenv("SIFT_RATIO_TEST", "0.7"))
# Minimum ratio of good matches vs the smaller descriptor set (alternative to absolute count).
# A genuine webcam pair typically scores 0.10–0.35; impostors score < 0.05.
SIFT_MIN_RATIO = float(os.getenv("SIFT_MIN_RATIO", "0.10"))
# OpenCV Haar + 64x64 face patch cosine (weaker than deep models); typical same-person ~0.75–0.95+.
FACE_COSINE_MIN = float(os.getenv("FACE_COSINE_MIN", "0.82"))
# RidgePrint Gabor cosine threshold (Phase 2 descriptor).
# Genuine webcam pairs score 0.55–0.88; impostors score 0.10–0.40.
# Raise to 0.60 for stricter security; lower to 0.48 if too many false rejects.
GABOR_COSINE_MIN = float(os.getenv("GABOR_COSINE_MIN", "0.52"))
# Minutiae RANSAC match score threshold  (inliers / min(|Q|,|E|)).
# Genuine webcam pairs score 0.30–0.70;  impostors score < 0.10.
# Lower this (e.g. 0.25) if too many false rejects on blurry captures.
MINUTIAE_MATCH_THRESHOLD = float(os.getenv("MINUTIAE_MATCH_THRESHOLD", "0.30"))
HAND_SIDE_ENFORCEMENT = os.getenv("HAND_SIDE_ENFORCEMENT", "1").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))

# Project modes and required scan parts.
REQUIRED_PARTS_BY_MODE = {
    "thumb_only":   ["right_thumb"],
    "both_thumbs":  ["right_thumb", "left_thumb"],
    # Four-finger slap: capture all 4 fingers of each hand flat in one image (like scanner).
    "four_fingers": ["right_fingers", "left_fingers"],
}
