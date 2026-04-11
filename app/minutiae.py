"""Minutiae-based fingerprint matching — Phase 3 (replaces Gabor/SIFT as primary matcher).

Pipeline
────────
  Phase 1  Ridge enhancement    biometric.preprocess_image()  (existing, unchanged)
  Phase 2  Binarization         adaptive threshold → binary ridge map  (ridges = 255)
  Phase 3  Skeletonization      Zhang–Suen via scikit-image  → 1-px-wide skeleton
  Phase 4  Minutiae detection   Crossing-Number (CN) algorithm
               CN = 1  →  ridge ending     (TYPE_ENDING = 1)
               CN ≥ 3  →  bifurcation      (TYPE_BIFUR  = 2)
  Phase 5  Orientation          Gradient structure-tensor orientation field (block-wise)
  Phase 6  Filtering            border margin / short-ridge pruning / proximity dedup

Template format
───────────────
  float32 array  shape (N, 4)   columns: [x, y, angle_rad, type]
  Serialised to base64 for Firestore;  descriptorType = "minutiae"

Matching  (RANSAC-based rigid alignment)
────────────────────────────────────────
  For each RANSAC iteration:
    1. Sample one correspondence pair  (qi → ej)
    2. Derive rigid transform  (rotation Δθ, translation tx/ty)  from the two
       ridge orientations and positions.
    3. Apply transform to all query minutiae.
    4. Count inliers:  ‖Tqi − e_nearest‖ < INLIER_DIST
                       |Δangle|           < INLIER_ANGLE
  Reported score  =  best_inliers / min(|Q|, |E|)
  Accept          :  score ≥ MINUTIAE_MATCH_THRESHOLD  (default 0.30)

Why this is correct
───────────────────
  SIFT detects arbitrary gradient extrema.  It has no concept of ridge endings
  or bifurcations.  Two different people can share many SIFT keypoints because
  their outlines and skin textures are similar.

  Minutiae at specific positions + orientations are unique per individual.
  Even 10–15 matching minutiae constitutes forensic-level evidence.
  The RANSAC step handles small translation / rotation differences between
  captures (the finger is never placed in exactly the same position twice).
"""

from __future__ import annotations

import base64
import random
from typing import Dict, List, Tuple

import cv2
import numpy as np

# ── Type codes ────────────────────────────────────────────────────────────────
TYPE_ENDING = 1
TYPE_BIFUR  = 2

# ── Pipeline hyper-parameters ─────────────────────────────────────────────────
_BINARIZE_BLOCK  = 21    # adaptive-threshold block size (px); smaller = finer local adapt
_BINARIZE_C      = 5     # constant subtracted from block mean (lower = keep more ridges)

_MIN_RIDGE_LEN   = 8     # skeleton px before a terminus is considered genuine
_BORDER_MARGIN   = 20    # px from image/mask edge to exclude minutiae
_MIN_DIST        = 7.0   # px; closer minutiae are de-duplicated (keep first)
_MAX_MINUTIAE    = 100   # cap per template (quality-ranked)
_MIN_MINUTIAE    = 8     # if fewer than this, raise an error

# ── RANSAC matching parameters ────────────────────────────────────────────────
_RANSAC_ITER     = 800   # more iterations → more reliable score on webcam images
_INLIER_DIST     = 16.0  # px  (slightly larger tolerance for webcam placement variation)
_INLIER_ANGLE    = 0.45  # rad (≈ 26°, tolerates slight ridge detection angle noise)

# ── Template width ─────────────────────────────────────────────────────────────
_COLS = 4   # [x, y, angle, type]


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 2 — Binarisation
# ═══════════════════════════════════════════════════════════════════════════════

def _binarize(gray: np.ndarray) -> np.ndarray:
    """Adaptive threshold → binary image where ridges = 255, valleys = 0.

    The threshold is computed per block so uneven illumination (common with
    phone cameras) does not bias the result.  THRESH_BINARY_INV is used because
    ridges are *darker* than valleys in a reflected-light finger image.
    After binarisation a small morphological opening removes 1-2 px noise blobs,
    and connected components smaller than 20 px² are deleted.
    """
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        _BINARIZE_BLOCK,
        _BINARIZE_C,
    )

    # Remove salt-and-pepper noise while preserving ridge continuity.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # Delete small isolated blobs (noise not connected to any ridge).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 20:
            binary[labels == i] = 0

    return binary


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 3 — Skeletonisation
# ═══════════════════════════════════════════════════════════════════════════════

def _skeletonize(binary: np.ndarray) -> np.ndarray:
    """Zhang–Suen thinning → 1-px-wide bool skeleton.

    Raises ImportError with a helpful message if scikit-image is absent.
    """
    try:
        from skimage.morphology import skeletonize as sk_thin  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "scikit-image is required for minutiae extraction. "
            "Install with:  pip install scikit-image"
        ) from exc

    skel = sk_thin(binary > 0)   # returns bool ndarray
    return skel.astype(np.uint8) * 255


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 5 — Orientation field  (computed before Phase 4 so we can tag angles)
# ═══════════════════════════════════════════════════════════════════════════════

def _orientation_field(gray: np.ndarray, block: int = 16) -> np.ndarray:
    """Per-pixel ridge orientation in [0, π) using the gradient structure tensor.

    Algorithm:
      1. Compute Sobel gradients Gx, Gy.
      2. Build structure-tensor components J11 = Gx², J12 = GxGy, J22 = Gy².
      3. Smooth each component with a Gaussian of σ = block/3  (pools ~1 ridge
         period of information without blurring orientation boundaries).
      4. Ridge orientation = 0.5 · arctan2(2·J12, J11 − J22)  +  π/2  (mod π).
         The +π/2 rotates from gradient direction to ridge direction.

    Returns a float32 array of the same spatial size as *gray*, values in [0, π).
    """
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)

    j11 = gx * gx
    j12 = gx * gy
    j22 = gy * gy

    sigma = block / 3.0
    j11 = cv2.GaussianBlur(j11, (0, 0), sigma)
    j12 = cv2.GaussianBlur(j12, (0, 0), sigma)
    j22 = cv2.GaussianBlur(j22, (0, 0), sigma)

    theta = 0.5 * np.arctan2(2.0 * j12, j11 - j22) + (np.pi / 2.0)
    return (theta % np.pi).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 4 — Crossing-number minutiae detection
# ═══════════════════════════════════════════════════════════════════════════════

def _crossing_numbers(skel: np.ndarray) -> np.ndarray:
    """Vectorised computation of the 8-neighbour crossing number for every pixel.

    For a foreground skeleton pixel P:
        CN = Σ |p_{k+1} − p_k|  /  2   (k = 1 … 8, p_9 = p_1)

    Interpretation:
        CN = 1  →  ridge ending
        CN = 2  →  normal ridge continuation  (not a minutia)
        CN ≥ 3  →  bifurcation / crossing

    The function returns an array of the same shape as *skel* where only
    foreground (skel > 0) pixels carry meaningful CN values; background pixels
    are set to 0.
    """
    s = (skel > 0).astype(np.uint8)

    # Extract 8 neighbour planes via slicing (avoids per-pixel Python loops).
    # The neighbours in clockwise order starting from the top-left:
    # p1=top-left, p2=top, p3=top-right, p4=right,
    # p5=bottom-right, p6=bottom, p7=bottom-left, p8=left
    p = np.stack([
        s[:-2, :-2],   # p1
        s[:-2,  1:-1], # p2
        s[:-2,  2:],   # p3
        s[1:-1, 2:],   # p4
        s[2:,   2:],   # p5
        s[2:,   1:-1], # p6
        s[2:,   :-2],  # p7
        s[1:-1, :-2],  # p8
    ], axis=0)   # shape (8, H-2, W-2)

    # Sum of |p_{k+1} - p_k| / 2  (with wrap-around p9 = p1)
    cn = np.zeros_like(s, dtype=np.uint8)
    inner = (np.abs(np.diff(p, axis=0, append=p[:1])).sum(axis=0) // 2).astype(np.uint8)
    cn[1:-1, 1:-1] = inner

    # Mask background pixels — only skeleton pixels carry CN values.
    cn[s == 0] = 0
    return cn


def _trace_ridge(
    skel_bool: np.ndarray,
    y0: int,
    x0: int,
    max_steps: int,
    minutiae_yx: set,
) -> int:
    """Trace skeleton from an ending pixel; return number of steps taken.

    Traversal stops when:
        (a) Another minutia is reached                        → return step count
        (b) No unvisited foreground neighbour exists          → return step count
        (c) *max_steps* pixels have been traversed            → return max_steps

    Parameters
    ----------
    minutiae_yx:
        Set of (y, x) tuples for ALL detected minutiae.  When the trace hits any
        member of this set (other than the start), it stops.
    """
    _N8 = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    h, w = skel_bool.shape
    visited: set = {(y0, x0)}
    cy, cx = y0, x0

    for step in range(1, max_steps + 1):
        moved = False
        for dy, dx in _N8:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and skel_bool[ny, nx] and (ny, nx) not in visited:
                visited.add((ny, nx))
                cy, cx = ny, nx
                moved = True
                # If we landed on another minutia (not the start), stop.
                if (cy, cx) in minutiae_yx:
                    return step
                break
        if not moved:
            return step

    return max_steps


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 6 — Filtering
# ═══════════════════════════════════════════════════════════════════════════════

def _filter_minutiae(
    raw: List[Tuple[int, int, int]],  # [(y, x, type), ...]
    orient: np.ndarray,
    skel_bool: np.ndarray,
    skin_mask: np.ndarray,
    gray: np.ndarray,
) -> np.ndarray:
    """Apply four sequential filters; return final (N, 4) float32 array.

    Filters applied in order:
      1. Border exclusion — removes minutiae within _BORDER_MARGIN px of the
         image edge or the skin-mask boundary.
      2. Short-ridge pruning — for endings, trace the ridge; if it terminates
         within _MIN_RIDGE_LEN steps, it is a noise spike → discard.
      3. Proximity deduplication — if two minutiae are closer than _MIN_DIST,
         keep the one with higher local gradient magnitude (better quality).
      4. Count cap — keep at most _MAX_MINUTIAE ordered by quality.
    """
    if not raw:
        return np.empty((0, _COLS), dtype=np.float32)

    h, w = gray.shape

    # ── 1. Build eroded mask: exclude regions near the mask/image boundary ───
    erode_k = np.ones((_BORDER_MARGIN * 2 + 1, _BORDER_MARGIN * 2 + 1), np.uint8)
    safe_mask = cv2.erode(
        np.where(skin_mask > 0, np.uint8(255), np.uint8(0)),
        erode_k,
    )
    # Also ensure within image interior
    safe_mask[:_BORDER_MARGIN, :]  = 0
    safe_mask[-_BORDER_MARGIN:, :] = 0
    safe_mask[:, :_BORDER_MARGIN]  = 0
    safe_mask[:, -_BORDER_MARGIN:] = 0

    border_ok = [(y, x, t) for (y, x, t) in raw
                 if safe_mask[y, x] > 0]

    # ── 2. Short-ridge pruning for endings ───────────────────────────────────
    all_yx = {(y, x) for (y, x, _) in border_ok}
    pruned: List[Tuple[int, int, int]] = []
    for (y, x, t) in border_ok:
        if t == TYPE_ENDING:
            length = _trace_ridge(skel_bool, y, x, _MIN_RIDGE_LEN, all_yx)
            if length < _MIN_RIDGE_LEN:
                continue  # spike
        pruned.append((y, x, t))

    if not pruned:
        return np.empty((0, _COLS), dtype=np.float32)

    # ── 3. Proximity deduplication ───────────────────────────────────────────
    #   Sort by local gradient magnitude (proxy for quality) descending.
    grad_mag = cv2.magnitude(
        cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3),
    )
    scored = sorted(pruned, key=lambda m: float(grad_mag[m[0], m[1]]), reverse=True)

    kept: List[Tuple[int, int, int]] = []
    kept_xy = np.empty((0, 2), dtype=np.float32)
    for (y, x, t) in scored:
        if kept_xy.shape[0] > 0:
            dists = np.linalg.norm(kept_xy - np.array([[x, y]], dtype=np.float32), axis=1)
            if dists.min() < _MIN_DIST:
                continue
        kept.append((y, x, t))
        kept_xy = np.vstack([kept_xy, [[x, y]]]) if kept_xy.shape[0] > 0 \
            else np.array([[x, y]], dtype=np.float32)

    # ── 4. Cap and assemble template ─────────────────────────────────────────
    kept = kept[:_MAX_MINUTIAE]
    template = np.empty((len(kept), _COLS), dtype=np.float32)
    for i, (y, x, t) in enumerate(kept):
        template[i] = [float(x), float(y), float(orient[y, x]), float(t)]

    return template


# ═══════════════════════════════════════════════════════════════════════════════
#  Public API — extraction
# ═══════════════════════════════════════════════════════════════════════════════

def extract_minutiae(image_bgr: np.ndarray) -> np.ndarray:
    """Full minutiae extraction pipeline.  Returns float32 array (N, 4).

    Columns: [x, y, angle_rad, type]   type: 1=ending, 2=bifurcation

    Raises
    ------
    ValueError
        If fewer than _MIN_MINUTIAE genuine minutiae are found — indicates the
        image is too blurry, the finger is not visible, or the lighting is bad.
    ImportError
        If scikit-image is not installed.
    """
    from app.biometric import _coarse_skin_mask, preprocess_image, remove_background

    # Phase 1 — background removal + ridge enhancement
    clean     = remove_background(image_bgr)
    gray      = preprocess_image(clean)          # uint8 grayscale, CLAHE-enhanced
    skin_mask = _coarse_skin_mask(image_bgr)     # uint8 {0,255} for border filter

    # Phase 2 — binarisation (ridges = 255)
    binary = _binarize(gray)

    # Phase 3 — skeletonisation
    skel = _skeletonize(binary)                  # uint8 {0,255}
    skel_bool = skel > 0

    # Phase 5 — orientation field (computed before phase 4 to reuse it)
    orient = _orientation_field(gray)

    # Phase 4 — crossing-number minutiae detection
    cn = _crossing_numbers(skel)

    raw: List[Tuple[int, int, int]] = []
    ys, xs = np.where(skel > 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        c = int(cn[y, x])
        if c == 1:
            raw.append((y, x, TYPE_ENDING))
        elif c >= 3:
            raw.append((y, x, TYPE_BIFUR))

    # Phase 6 — filtering
    template = _filter_minutiae(raw, orient, skel_bool, skin_mask, gray)

    if len(template) < _MIN_MINUTIAE:
        raise ValueError(
            f"Only {len(template)} genuine minutiae detected "
            f"(minimum required: {_MIN_MINUTIAE}). "
            "Press the finger flat, ensure the pad fills the ROI, and use bright light."
        )

    return template


# ═══════════════════════════════════════════════════════════════════════════════
#  Serialisation  (Firestore-safe base64)
# ═══════════════════════════════════════════════════════════════════════════════

def encode_minutiae(template: np.ndarray) -> Tuple[str, int, int]:
    """Encode (N, 4) float32 minutiae array to base64 for Firestore.

    Returns (descriptor_b64, rows, cols) compatible with the existing
    save_template() API.  cols is always _COLS (4).
    """
    arr = np.ascontiguousarray(template, dtype=np.float32)
    b64 = base64.b64encode(arr.tobytes()).decode("utf-8")
    return b64, int(arr.shape[0]), _COLS


def decode_minutiae(descriptor_b64: str, rows: int, cols: int) -> np.ndarray:
    """Decode stored minutiae template.

    Validates byte length before reshaping so a corrupted / outdated template
    produces a clear error rather than a cryptic numpy exception.
    """
    raw = base64.b64decode(descriptor_b64.encode("utf-8"))
    expected = rows * cols * np.dtype(np.float32).itemsize
    if len(raw) != expected:
        raise ValueError(
            f"Minutiae template corrupted: expected {expected} bytes "
            f"for {rows}×{cols} float32, got {len(raw)} bytes. Re-enroll this user."
        )
    return np.frombuffer(raw, dtype=np.float32).reshape(rows, cols).copy()


# ═══════════════════════════════════════════════════════════════════════════════
#  Matching — RANSAC rigid alignment
# ═══════════════════════════════════════════════════════════════════════════════

def _ransac_score(
    q: np.ndarray,   # (Nq, 4)  query minutiae
    e: np.ndarray,   # (Ne, 4)  enrolled minutiae
) -> Tuple[int, float]:
    """Find the rigid transformation T=(Δθ, tx, ty) that maximises inliers.

    For each RANSAC iteration:
      1. Pick a random pair (qi, ej).
      2. Δθ = e[j].angle − q[i].angle
         tx  = e[j].x − (q[i].x·cos Δθ − q[i].y·sin Δθ)
         ty  = e[j].y − (q[i].x·sin Δθ + q[i].y·cos Δθ)
      3. Apply T to ALL query minutiae (vectorised).
      4. For each transformed query point find its nearest enrolled neighbour.
      5. Inlier iff  dist < _INLIER_DIST  AND  |angle_diff| < _INLIER_ANGLE.

    Returns
    -------
    (best_inlier_count, best_score)
        score = best_inlier_count / min(|Q|, |E|)
    """
    if len(q) == 0 or len(e) == 0:
        return 0, 0.0

    q_xy  = q[:, :2].astype(np.float64)   # (Nq, 2)
    q_ang = q[:, 2].astype(np.float64)    # (Nq,)
    e_xy  = e[:, :2].astype(np.float64)   # (Ne, 2)
    e_ang = e[:, 2].astype(np.float64)    # (Ne,)

    nq = len(q)
    ne = len(e)
    best_inliers = 0

    for _ in range(_RANSAC_ITER):
        # ── Sample one correspondence ─────────────────────────────────────────
        qi = random.randrange(nq)
        ei = random.randrange(ne)

        # ── Rigid transform from qi → ei ─────────────────────────────────────
        dtheta = float(e_ang[ei] - q_ang[qi])
        cos_t  = np.cos(dtheta)
        sin_t  = np.sin(dtheta)

        qix_rot = q_xy[qi, 0] * cos_t - q_xy[qi, 1] * sin_t
        qiy_rot = q_xy[qi, 0] * sin_t + q_xy[qi, 1] * cos_t
        tx = e_xy[ei, 0] - qix_rot
        ty = e_xy[ei, 1] - qiy_rot

        # ── Apply transform to all query minutiae (vectorised) ────────────────
        qx_rot = q_xy[:, 0] * cos_t - q_xy[:, 1] * sin_t + tx   # (Nq,)
        qy_rot = q_xy[:, 0] * sin_t + q_xy[:, 1] * cos_t + ty   # (Nq,)

        # ── For each transformed query point: find nearest enrolled ───────────
        # dists shape: (Nq, Ne)
        dx = e_xy[np.newaxis, :, 0] - qx_rot[:, np.newaxis]
        dy = e_xy[np.newaxis, :, 1] - qy_rot[:, np.newaxis]
        dists = np.sqrt(dx * dx + dy * dy)                        # (Nq, Ne)

        nearest_idx  = np.argmin(dists, axis=1)                   # (Nq,)
        nearest_dist = dists[np.arange(nq), nearest_idx]          # (Nq,)

        # ── Angle compatibility (orientation is mod π) ────────────────────────
        q_ang_rot    = (q_ang + dtheta) % np.pi
        e_ang_near   = e_ang[nearest_idx]
        ang_diff     = np.abs(q_ang_rot - e_ang_near) % np.pi
        ang_diff     = np.minimum(ang_diff, np.pi - ang_diff)

        # ── Count inliers ─────────────────────────────────────────────────────
        inlier_mask  = (nearest_dist < _INLIER_DIST) & (ang_diff < _INLIER_ANGLE)
        inliers      = int(np.sum(inlier_mask))

        if inliers > best_inliers:
            best_inliers = inliers
            if best_inliers == min(nq, ne):
                break   # perfect match — no need to continue

    best_score = best_inliers / max(1, min(nq, ne))
    return best_inliers, best_score


def get_minutiae_preview(image_bgr: np.ndarray) -> dict:
    """Run the full minutiae pipeline on one slot image and return a preview dict.

    Replaces the old `get_keypoint_preview` (SIFT) in main.py's /preview route.

    Returns
    -------
    dict with keys:
        previewImage  — base64 JPEG of the skeleton overlay with minutiae drawn
        keypointCount — number of genuine minutiae found  (name kept for UI compat)
        quality       — "poor" | "fair" | "good" | "excellent"
        advice        — human-readable guidance string

    Colour scheme (consistent with the existing UI legend):
        Green  (30, 220, 80)  — bifurcation  (most discriminative)
        Orange (30, 170, 255) — ridge ending
        (Red is not used; both types are real minutiae)
    """
    from app.biometric import _coarse_skin_mask, preprocess_image, remove_background

    try:
        clean     = remove_background(image_bgr)
        gray      = preprocess_image(clean)
        skin_mask = _coarse_skin_mask(image_bgr)

        binary    = _binarize(gray)
        skel      = _skeletonize(binary)
        skel_bool = skel > 0
        orient    = _orientation_field(gray)
        cn        = _crossing_numbers(skel)

        raw: List[Tuple[int, int, int]] = []
        ys, xs = np.where(skel > 0)
        for y, x in zip(ys.tolist(), xs.tolist()):
            c = int(cn[y, x])
            if c == 1:
                raw.append((y, x, TYPE_ENDING))
            elif c >= 3:
                raw.append((y, x, TYPE_BIFUR))

        template = _filter_minutiae(raw, orient, skel_bool, skin_mask, gray)
        count    = len(template)

        # ── Draw skeleton + minutiae on a grayscale BGR canvas ────────────────
        preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # Overlay skeleton in dark teal so ridges are visible
        skel_overlay        = np.zeros_like(preview)
        skel_overlay[skel > 0] = (120, 100, 40)   # muted blue-green
        preview = cv2.addWeighted(preview, 0.85, skel_overlay, 0.5, 0)

        for row in template:
            x, y, angle, mtype = int(row[0]), int(row[1]), float(row[2]), int(row[3])
            if mtype == TYPE_BIFUR:
                colour = (30, 220, 80)    # green — bifurcation (more discriminative)
                radius = 5
            else:
                colour = (30, 170, 255)   # orange — ending
                radius = 4

            cv2.circle(preview, (x, y), radius, colour, -1)
            # Draw a short line in the ridge direction so orientation is visible
            dx = int(round(radius * 1.8 * np.cos(angle)))
            dy = int(round(radius * 1.8 * np.sin(angle)))
            cv2.line(preview, (x, y), (x + dx, y + dy), colour, 1, cv2.LINE_AA)

        # ── Quality rating ────────────────────────────────────────────────────
        if count >= 40:
            quality = "excellent"
            advice  = "Excellent. All major ridge patterns and minutiae are detected. Proceed to enroll."
        elif count >= 25:
            quality = "good"
            advice  = "Good quality. Detected minutiae will give reliable matching."
        elif count >= _MIN_MINUTIAE:
            quality = "fair"
            advice  = (
                f"Fair quality ({count} minutiae). "
                "Press the finger flatter, use brighter light, and hold still."
            )
        else:
            quality = "poor"
            advice  = (
                f"Only {count} genuine minutiae found (need ≥ {_MIN_MINUTIAE}). "
                "Ensure the finger pad fills the frame and the image is sharp."
            )

        _, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 82])
        preview_b64 = base64.b64encode(buf).decode("utf-8")

        return {
            "previewImage":  preview_b64,
            "keypointCount": count,
            "quality":       quality,
            "advice":        advice,
        }

    except Exception as exc:
        return {
            "previewImage":  None,
            "keypointCount": 0,
            "quality":       "poor",
            "advice":        str(exc),
        }


def match_minutiae(
    query_template: np.ndarray,
    enrolled_template: np.ndarray,
) -> Dict:
    """Public matching API consumed by service.py.

    Returns a dict compatible with the existing per-part match_details schema:
        matched        bool
        goodMatches    int    (inlier count; analogue of SIFT good_matches)
        matchRatio     float  (score in [0, 1])
        similarity     float  (same as matchRatio for API consistency)
        type           "minutiae"
        queryCount     int
        enrolledCount  int
    """
    from app.config import MINUTIAE_MATCH_THRESHOLD

    inliers, score = _ransac_score(query_template, enrolled_template)
    matched = score >= MINUTIAE_MATCH_THRESHOLD

    return {
        "matched":       matched,
        "goodMatches":   inliers,
        "matchRatio":    round(score, 4),
        "similarity":    round(score, 4),
        "type":          "minutiae",
        "queryCount":    len(query_template),
        "enrolledCount": len(enrolled_template),
    }
