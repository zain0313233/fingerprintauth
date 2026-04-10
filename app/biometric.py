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


def _coarse_skin_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Fast YCrCb skin detector used only to *seed* GrabCut.

    Intentionally permissive (keeps more than needed) so GrabCut has enough
    foreground hints.  The final clean boundary comes from GrabCut, not here.
    """
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 130, 80), (255, 175, 125))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return mask


def remove_background(image_bgr: np.ndarray) -> np.ndarray:
    """Remove background using GrabCut — the most accurate OpenCV segmentation.

    GrabCut is an energy-minimisation graph-cut algorithm.  Unlike pure colour
    thresholding it considers BOTH colour AND spatial continuity, so it finds
    the precise object boundary even when skin colour bleeds into the background
    or the background has skin-like patches.

    Pipeline
    ────────
    1. Run a fast YCrCb skin detector to mark obvious skin pixels as
       GC_PR_FGD (probable foreground) and everything else as GC_PR_BGD
       (probable background).  The outermost 10-pixel border is always forced
       to GC_BGD (definite background) — webcam images always have some border
       that is pure background.

    2. GrabCut iterates 5 times to refine the boundary using Gaussian mixture
       models for foreground and background colour distributions.

    3. Keep the largest connected foreground region (eliminates floating patches).

    4. Fill the convex hull of the final contour so the thumb-pad centre is
       never accidentally excluded.

    5. Zero out all background pixels → pure black → SIFT finds zero keypoints
       in the background because there is literally no gradient to detect.
    """
    h, w = image_bgr.shape[:2]

    # ── seed mask from colour detector ───────────────────────────────────────
    coarse = _coarse_skin_mask(image_bgr)

    # np.full + boolean indexing guarantees a C-contiguous uint8 array.
    # np.where with scalar arguments can return a non-contiguous view which
    # causes cv2.grabCut to raise "buffer size must be a multiple of element size".
    gc_mask = np.full(coarse.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[coarse > 0] = cv2.GC_PR_FGD

    # Force a 10-px border to definite background (always true for webcam frames)
    border = 10
    gc_mask[:border, :] = cv2.GC_BGD
    gc_mask[-border:, :] = cv2.GC_BGD
    gc_mask[:, :border] = cv2.GC_BGD
    gc_mask[:, -border:] = cv2.GC_BGD

    # ── GrabCut refinement ────────────────────────────────────────────────────
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(image_bgr, gc_mask, None,
                    bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
    except Exception:
        # GrabCut can fail when the seed mask is almost entirely one class,
        # or when the image has unusual dimensions/dtype.
        # Fall back to the coarse colour mask in that case.
        clean = image_bgr.copy()
        clean[coarse == 0] = 0
        return clean

    # Pixels labelled GC_FGD or GC_PR_FGD are foreground
    fg_mask = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
        np.uint8(255), np.uint8(0)
    )

    # ── keep only the largest region ─────────────────────────────────────────
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg_mask = np.where(labels == largest, np.uint8(255), np.uint8(0))

    # ── convex hull fill ──────────────────────────────────────────────────────
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        cv2.drawContours(fg_mask, [hull], -1, 255, thickness=cv2.FILLED)

    # ── apply mask ────────────────────────────────────────────────────────────
    clean = image_bgr.copy()
    clean[fg_mask == 0] = 0
    return clean


def extract_sift_descriptors(image_bgr: np.ndarray) -> np.ndarray:
    """Extract SIFT descriptors — float32, shape (N, 128).

    Pipeline:
      1. remove_background()  — zero out everything that is not skin.
      2. preprocess_image()   — bilateral filter + CLAHE on the clean image.
      3. SIFT on the result   — background is pure black (no gradient)
                                so every detected keypoint is a ridge feature.

    Key parameter choices:
      nfeatures=600          — more candidates than the old 500.
      contrastThreshold=0.02 — low threshold keeps weak-but-real ridge features.
      edgeThreshold=10       — DEFAULT; 15 suppressed ridge-like keypoints.
      nOctaveLayers=4        — extra octave improves multi-scale ridge coverage.
    """
    clean = remove_background(image_bgr)
    processed = preprocess_image(clean)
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

    Only keypoints inside the skin mask are detected and drawn, so the preview
    accurately reflects which features will actually be stored in the template.
    The background is darkened to make it clear that those areas are excluded.
    """
    # Step 1 — remove background: thumb on pure black canvas
    clean = remove_background(image_bgr)

    # Step 2 — preprocess the clean thumb image
    processed = preprocess_image(clean)

    # Step 3 — SIFT on the background-free image (pure black = zero gradient = zero BG keypoints)
    sift = cv2.SIFT_create(
        nfeatures=600, contrastThreshold=0.02, edgeThreshold=10, nOctaveLayers=4
    )
    keypoints, _ = sift.detectAndCompute(processed, None)
    count = len(keypoints) if keypoints else 0

    # Convert preprocessed gray to BGR for drawing coloured circles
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

    Raises a clear ValueError if the stored bytes don't match the saved
    rows/cols — which can happen if a template was enrolled with an older
    version of the code. Re-enrolling the user fixes it.
    """
    raw = base64.b64decode(descriptor_b64.encode("utf-8"))
    dtype = np.uint8 if cols == 32 else np.float32
    expected = rows * cols * np.dtype(dtype).itemsize
    if len(raw) != expected:
        raise ValueError(
            f"Stored template is corrupted or outdated "
            f"(expected {expected} bytes for {rows}×{cols} {dtype.__name__}, "
            f"got {len(raw)} bytes). Please re-enroll this user."
        )
    return np.frombuffer(raw, dtype=dtype).reshape(rows, cols)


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
    elif "fingers" in part:
        # Four-finger slap — 4 fingers flat side by side. More skin than a single thumb.
        if skin < 0.10:
            raise ValueError(
                f"{part} slot rejected: fingers not visible. "
                "Lay all 4 fingers flat, fill the frame, bright light."
            )
        if edge < 0.006:
            raise ValueError(
                f"{part} slot rejected: image too blurred for finger ridges. "
                "Hold very still and ensure fingers are in sharp focus."
            )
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
