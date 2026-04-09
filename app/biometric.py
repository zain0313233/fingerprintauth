import base64
from typing import Dict, List, Tuple

import cv2
import numpy as np

from app.config import (
    HAND_SIDE_ENFORCEMENT,
    MATCH_DISTANCE_THRESHOLD,
    MIN_GOOD_MATCHES,
    SIFT_MIN_RATIO,
    SIFT_RATIO_TEST,
)

_face_cascade = None
_mp_hands_ctx = None
_mp_hands_unavailable = False


def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        _face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _face_cascade


def _get_mp_hands_ctx():
    global _mp_hands_ctx, _mp_hands_unavailable
    if _mp_hands_ctx is not None:
        return _mp_hands_ctx
    if _mp_hands_unavailable:
        return None
    try:
        import mediapipe as mp  # type: ignore
    except Exception as exc:
        _mp_hands_unavailable = True
        return None

    # Newer mediapipe wheels for some Python versions expose only Tasks API and do not
    # include legacy `mp.solutions.hands.Hands`.
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "hands"):
        _mp_hands_unavailable = True
        return None

    _mp_hands_ctx = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.55,
    )
    return _mp_hands_ctx


def _detect_hand_sides(image_bgr: np.ndarray) -> List[str]:
    """Returns detected handedness labels from MediaPipe: 'Left' and/or 'Right'."""
    hands = _get_mp_hands_ctx()
    if hands is None:
        return []
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    labels: List[str] = []
    if not result.multi_handedness:
        return labels
    for entry in result.multi_handedness:
        if not entry.classification:
            continue
        label = entry.classification[0].label
        if label in ("Left", "Right"):
            labels.append(label)
    return labels


def preprocess_image(image_bgr: np.ndarray) -> np.ndarray:
    """Fingerprint-optimised preprocessing pipeline.

      1. Bilateral filter (d=5) — light denoising that keeps ridge edges intact.
         d=9 was too aggressive and erased fine ridge detail.
      2. CLAHE (clip=3.0)       — per-tile adaptive contrast; handles uneven webcam
                                  lighting far better than global equalisation.

    Morphological operations are intentionally omitted: they alter ridge topology
    between captures and destroy SIFT keypoint repeatability.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(denoised)


def extract_sift_descriptors(image_bgr: np.ndarray) -> np.ndarray:
    """Extract SIFT descriptors — float32, shape (N, 128).

    Key parameter choices:
      nfeatures=600        — more candidates than the old 500.
      contrastThreshold=0.02 — low threshold keeps weak-but-real ridge features.
      edgeThreshold=10     — DEFAULT value; 15 was suppressing ridge-like keypoints
                             (ridges are inherently edge-like structures).
      nOctaveLayers=4      — extra octave layer improves multi-scale coverage of
                             ridges that vary in width across the thumb.
    """
    processed = preprocess_image(image_bgr)
    sift = cv2.SIFT_create(
        nfeatures=600,
        contrastThreshold=0.02,
        edgeThreshold=10,
        nOctaveLayers=4,
    )
    _, descriptors = sift.detectAndCompute(processed, None)
    if descriptors is None or len(descriptors) < 5:
        raise ValueError(
            "No biometric features found in image. "
            "Ensure the finger/thumb is clearly visible and in focus."
        )
    return descriptors.astype(np.float32)


def get_keypoint_preview(image_bgr: np.ndarray) -> dict:
    """Run SIFT preprocessing + detection on one slot image.

    Returns a dict with:
      previewImage  — base64 JPEG of the preprocessed image with keypoints drawn
      keypointCount — integer
      quality       — "poor" | "fair" | "good" | "excellent"
      advice        — human-readable guidance string
    """
    processed = preprocess_image(image_bgr)
    sift = cv2.SIFT_create(
        nfeatures=600, contrastThreshold=0.02, edgeThreshold=10, nOctaveLayers=4
    )
    keypoints, _ = sift.detectAndCompute(processed, None)
    count = len(keypoints) if keypoints else 0

    # Convert preprocessed gray to BGR so keypoint colours show up
    preview_bgr = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

    # Colour keypoints by strength: top-third green, mid-third yellow, bottom-third red
    if keypoints:
        responses = sorted([kp.response for kp in keypoints])
        lo = responses[len(responses) // 3]
        hi = responses[2 * len(responses) // 3]
        for kp in keypoints:
            if kp.response >= hi:
                colour = (30, 220, 80)   # green  — strong ridge feature
            elif kp.response >= lo:
                colour = (30, 170, 255)  # orange — medium
            else:
                colour = (80, 80, 255)   # red    — weak
            x, y = int(kp.pt[0]), int(kp.pt[1])
            r = max(3, int(kp.size * 0.5))
            cv2.circle(preview_bgr, (x, y), r, colour, 1, cv2.LINE_AA)
            cv2.circle(preview_bgr, (x, y), 2, colour, -1, cv2.LINE_AA)

    # Quality tier + advice
    if count < 50:
        quality = "poor"
        bar_colour = (60, 60, 220)
        advice = (
            "Too few ridge features detected. Press your thumb flat so the whole pad "
            "fills the frame, improve lighting, and hold very still."
        )
    elif count < 120:
        quality = "fair"
        bar_colour = (30, 165, 255)
        advice = (
            "Moderate features. Move closer to the camera or add more light. "
            "Accuracy will be lower than ideal."
        )
    elif count < 220:
        quality = "good"
        bar_colour = (40, 200, 60)
        advice = "Good ridge coverage. The thumb is clearly identified. Ready to enroll."
    else:
        quality = "excellent"
        bar_colour = (0, 240, 0)
        advice = (
            "Excellent. All major ridge patterns and minutiae are detected. "
            "Proceed to enroll."
        )

    # Label bar at the bottom
    h, w = preview_bgr.shape[:2]
    cv2.rectangle(preview_bgr, (0, h - 28), (w, h), (18, 22, 30), -1)
    cv2.putText(
        preview_bgr,
        f"{count} keypoints  [{quality.upper()}]",
        (6, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        bar_colour,
        1,
        cv2.LINE_AA,
    )

    _, buf = cv2.imencode(".jpg", preview_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    img_b64 = base64.b64encode(buf).decode("utf-8")

    return {
        "keypointCount": count,
        "quality": quality,
        "advice": advice,
        "previewImage": img_b64,
    }


def _extract_orb_descriptors_legacy(image_bgr: np.ndarray) -> np.ndarray:
    """Legacy ORB extractor — used only when verifying templates enrolled before the SIFT upgrade."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    enhanced = cv2.equalizeHist(blurred)
    orb = cv2.ORB_create(nfeatures=700)
    _, descriptors = orb.detectAndCompute(enhanced, None)
    if descriptors is None:
        raise ValueError("No biometric features found in image.")
    return descriptors


def encode_descriptors(descriptors: np.ndarray) -> Tuple[str, int, int]:
    """Encode SIFT (float32) or legacy ORB (uint8) descriptors to base64."""
    descriptor_bytes = descriptors.tobytes()
    descriptor_b64 = base64.b64encode(descriptor_bytes).decode("utf-8")
    rows, cols = descriptors.shape
    return descriptor_b64, rows, cols


def decode_descriptors(descriptor_b64: str, rows: int, cols: int) -> np.ndarray:
    """Decode descriptors.

    Auto-detects type by column count:
      cols == 32  → legacy ORB (uint8)
      cols == 128 → SIFT     (float32)
    """
    raw = base64.b64decode(descriptor_b64.encode("utf-8"))
    if cols == 32:
        return np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols)
    return np.frombuffer(raw, dtype=np.float32).reshape(rows, cols)


def compute_match_score(query_des: np.ndarray, enrolled_des: np.ndarray) -> Dict[str, float]:
    """Match descriptors.

    Routing:
      float32 (SIFT) → FLANN KD-tree + Lowe ratio test at SIFT_RATIO_TEST.
      uint8   (ORB)  → BFMatcher Hamming + ratio/distance filter (legacy path).
    """
    is_binary = query_des.dtype == np.uint8

    if is_binary:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = bf.knnMatch(query_des, enrolled_des, k=2)
        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.75 * n.distance and m.distance <= MATCH_DISTANCE_THRESHOLD:
                good.append(m)
    else:
        q = query_des.astype(np.float32)
        e = enrolled_des.astype(np.float32)
        index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        try:
            knn = flann.knnMatch(q, e, k=2)
        except cv2.error:
            # Fallback when enrolled set is very small
            bf = cv2.BFMatcher(cv2.NORM_L2)
            knn = bf.knnMatch(q, e, k=min(2, len(e)))
        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < SIFT_RATIO_TEST * n.distance:
                good.append(m)

    max_possible = max(1, min(len(query_des), len(enrolled_des)))
    ratio = len(good) / max_possible
    return {"good_matches": len(good), "match_ratio": ratio}


def is_match(score: Dict[str, float]) -> bool:
    """Accept if the absolute count OR the normalised ratio clears its threshold.

    Using OR prevents false rejects when a low-quality webcam image produces
    fewer keypoints than MIN_GOOD_MATCHES even though a high fraction of them
    match (genuine pair).  Using AND would cause false accepts if an impostor
    accidentally gets many low-quality matches.
    """
    return (
        score["good_matches"] >= MIN_GOOD_MATCHES
        or score["match_ratio"] >= SIFT_MIN_RATIO
    )


def validate_images_payload(images: Dict[str, str], required_parts: List[str]) -> None:
    missing = [part for part in required_parts if part not in images]
    if missing:
        raise ValueError(f"Missing required image parts: {', '.join(missing)}")


def decode_base64_image(image_b64: str) -> np.ndarray:
    try:
        image_bytes = base64.b64decode(image_b64)
    except Exception as exc:
        raise ValueError("Invalid base64 image data.") from exc

    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes.")
    return image


def _detect_faces(image_bgr: np.ndarray):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = _get_face_cascade().detectMultiScale(
        gray, scaleFactor=1.12, minNeighbors=5, minSize=(64, 64)
    )
    return faces


def _skin_ratio(image_bgr: np.ndarray) -> float:
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    # Broad skin range for mixed lighting.
    mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return ratio


def _edge_density(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Thresholds lowered from (60,140) to (30,90) so soft webcam ridges are detected.
    edges = cv2.Canny(gray, 30, 90)
    return float(np.count_nonzero(edges)) / float(edges.size)


def validate_part_image(part: str, image_bgr: np.ndarray) -> None:
    """Reject obviously wrong objects for each slot."""
    faces = _detect_faces(image_bgr)
    h, w = image_bgr.shape[:2]
    frame_area = max(1, h * w)
    max_face_ratio = 0.0
    for (x, y, fw, fh) in faces:
        max_face_ratio = max(max_face_ratio, float(fw * fh) / float(frame_area))

    if part == "face":
        if len(faces) == 0:
            raise ValueError("Face slot requires a clear face image.")
        return

    # Non-face slots: block obvious face captures.
    if max_face_ratio >= 0.14:
        raise ValueError(
            f"{part} slot rejected: detected a face instead of the required hand/thumb."
        )

    skin = _skin_ratio(image_bgr)
    edge = _edge_density(image_bgr)

    if "thumb" in part:
        if skin < 0.06:
            raise ValueError(f"{part} slot rejected: thumb area not visible enough.")
        if edge < 0.008:
            raise ValueError(f"{part} slot rejected: image too flat/blurred for thumb.")
    elif "hand" in part:
        if skin < 0.10:
            raise ValueError(f"{part} slot rejected: hand area not visible enough.")

    if HAND_SIDE_ENFORCEMENT and ("thumb" in part or "hand" in part):
        sides = _detect_hand_sides(image_bgr)
        if _mp_hands_unavailable:
            # Soft fallback for environments where mediapipe legacy Hands API is unavailable.
            return
        if not sides:
            raise ValueError(
                f"{part} slot rejected: could not detect hand side. Keep only one hand in ROI and try again."
            )
        if part.startswith("right_") and "Right" not in sides:
            raise ValueError(
                f"{part} slot rejected: right hand/thumb required, but not detected."
            )
        if part.startswith("left_") and "Left" not in sides:
            raise ValueError(
                f"{part} slot rejected: left hand/thumb required, but not detected."
            )
