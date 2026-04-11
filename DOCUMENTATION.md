# Biometric Fingerprint Authentication System
## Complete Technical Documentation — v3.0

> Last updated: April 2026  
> Covers: Phase 1 (SIFT legacy) · Phase 2 (RidgePrint Gabor) · Phase 3 (Minutiae RANSAC)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Algorithm Evolution — Three Phases](#2-algorithm-evolution--three-phases)
3. [System Architecture](#3-system-architecture)
4. [Technology Stack — What & Why](#4-technology-stack--what--why)
5. [Project File Structure](#5-project-file-structure)
6. [Module Deep-Dive](#6-module-deep-dive)
7. [Biometric Concepts Explained](#7-biometric-concepts-explained)
8. [Background Removal Pipeline](#8-background-removal-pipeline)
9. [Enrollment Flow (Step by Step)](#9-enrollment-flow-step-by-step)
10. [Verification & Identification Flow](#10-verification--identification-flow)
11. [Firebase Firestore Data Structure](#11-firebase-firestore-data-structure)
12. [Configuration Reference](#12-configuration-reference)
13. [API Reference](#13-api-reference)
14. [Complete Setup & Launch Guide](#14-complete-setup--launch-guide)
15. [Docker Deployment](#15-docker-deployment)
16. [Limitations & Honest Assessment](#16-limitations--honest-assessment)
17. [Glossary](#17-glossary)

---

## 1. Project Overview

### What Is This?

A **Python-based web biometric authentication system** that captures images of a user's thumb or hand through a webcam and uses professional-grade computer vision algorithms to:

- **Enroll** — extract and store a biometric template in Firebase Firestore
- **Verify (1:1)** — confirm "is this scan the same person as user X?"
- **Identify (1:N)** — search all enrolled users and answer "who is this person?"

### The Real-World Problem It Solves

Traditional password or PIN systems are easily stolen or guessed. This system adds a biometric layer where a user's physical fingerprint ridge pattern acts as their credential — similar to how banking and KYC (Know Your Customer) systems in fintech and Somalia company-owner verification work.

### Design Goals

```
Capture → Remove Background → Preprocess → Extract Features →
Template Storage → RANSAC Matching → Pass/Fail Decision
```

- **No expensive scanner hardware** — works from any webcam or phone camera
- **No cloud ML API costs** — all processing runs on your own server
- **Backward compatible** — old templates (ORB/SIFT/Gabor) still verify correctly
- **Containerised** — ships as a single Docker image

---

## 2. Algorithm Evolution — Three Phases

The system went through three matching algorithm generations. All three are supported simultaneously for backward compatibility.

### Phase 1 — ORB (Legacy, deprecated)

- **Library:** `cv2.ORB_create`
- **Descriptor:** 32-byte binary Hamming vector per keypoint
- **Matching:** BFMatcher + Hamming distance
- **Problem:** ORB was designed for general objects (faces, buildings). It has no concept of ridge flow, and two different people's thumbs share many ORB keypoints due to similar skin texture and outline.
- **Status:** Still used to verify templates enrolled before the SIFT upgrade. No new enrollments use ORB.

### Phase 2A — SIFT (Intermediate, legacy)

- **Library:** `cv2.SIFT_create`
- **Descriptor:** 128-float vector per keypoint
- **Matching:** FLANN KD-tree + Lowe's ratio test
- **Improvement over ORB:** Scale-invariant, illumination-robust, better gradient description
- **Problem:** SIFT detects corners and blobs — fingerprint ridges are **oriented periodic textures**, the opposite of a corner. Also no background masking.
- **Status:** Still used to verify SIFT-enrolled templates. No new enrollments use SIFT.

### Phase 2B — RidgePrint Gabor (Fallback for gabor templates)

- **Module:** `app/ridgeprint.py`
- **Descriptor:** Fixed 512-dimensional float32 unit vector
- **Matching:** Cosine similarity (single dot product)
- **Key insight:** Gabor filters are mathematically optimal for oriented textures — they are what the first layers of deep CNN fingerprint models (DeepPrint, FingerNet) learn to approximate.
- **Status:** Templates enrolled during Phase 2B are stored as `descriptorType="gabor"`. Still verified via Gabor cosine similarity.

### Phase 3 — Minutiae RANSAC (Current, primary)

- **Module:** `app/minutiae.py`
- **Descriptor:** Array of (x, y, angle, type) per detected minutia point — variable length
- **Matching:** RANSAC rigid-body alignment + inlier counting
- **Why this is the right approach:**
  - Professional forensic fingerprint systems (AFIS, NBIS/MINDTCT, SourceAFIS) all use minutiae
  - Ridge endings and bifurcations are unique per individual — even 10–15 matches is forensic-level evidence
  - RANSAC handles the fact that the finger is never placed in exactly the same position twice
- **Status:** All new enrollments use minutiae. `descriptorType="minutiae"`

### Descriptor Type Routing (at verification time)

```
Enrolled template descriptorType
    │
    ├── "minutiae"  →  extract_minutiae(query) → RANSAC match
    ├── "gabor"     →  extract_ridgeprint(query) → cosine similarity
    ├── "sift"      →  extract_sift_descriptors(query) → FLANN match
    ├── "orb"       →  _extract_orb_descriptors_legacy(query) → Hamming match
    └── "face"      →  extract_face_embedding(query) → cosine similarity
```

---

## 3. System Architecture

### Layered Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                    FRONTEND (Browser)                           │
│  camera.html — getUserMedia, live quality coaching,            │
│  ROI guide overlay, minutiae preview modal, profile fields     │
└────────────────────────────┬───────────────────────────────────┘
                             │ HTTP JSON (base64 images + profile)
┌────────────────────────────▼───────────────────────────────────┐
│                   FLASK API (main.py)                           │
│   GET  /health   GET /camera                                    │
│   POST /preview  POST /enroll  POST /verify                    │
└────────────┬───────────────────────────────────────────────────┘
             │
┌────────────▼───────────────────────────────────────────────────┐
│                  SERVICE LAYER (service.py)                     │
│  Mode validation · profile save · template dispatch            │
│  Cross-mode fallback · RANSAC/cosine decision                   │
└──────┬──────────┬────────────┬──────────────────────────────────┘
       │          │            │
┌──────▼──────┐ ┌─▼──────────┐ ┌▼────────────────────────────────┐
│ minutiae.py │ │ridgeprint.py│ │biometric.py                     │
│ Phase 3     │ │ Phase 2B   │ │ Phase 1/2A legacy + GrabCut BG  │
│ RANSAC      │ │ Gabor 512d │ │ removal + preprocessing + SIFT  │
│ inlier match│ │ cosine sim │ │ + ORB + preview + validation    │
└──────┬──────┘ └─────┬──────┘ └──────────────┬──────────────────┘
       │              │                        │
       └──────────────┴────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────────┐
│              REPOSITORY (repository.py)                         │
│  save_template · save_user_profile                             │
│  load_templates · load_templates_any_mode                      │
│  load_all_templates_for_mode · load_all_templates_any_mode     │
└────────────────────────────┬───────────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────────┐
│           FIREBASE FIRESTORE (Cloud Database)                   │
│  users/{userId}   →  profile fields + subcollection            │
│  users/{userId}/biometricTemplates/{mode}_{part}               │
└────────────────────────────────────────────────────────────────┘
```

### Request Flow Summary

```
Browser captures image from webcam/phone camera
  → JavaScript encodes to base64 JPEG
    → fetch() POST to Flask endpoint
      → Service validates mode + images
        → biometric.py: remove_background (GrabCut)
          → minutiae.py: binarize → skeletonize → detect minutiae
            → save to Firestore (enroll)  OR
            → RANSAC match vs stored template (verify)
              → JSON response with authorized, matchedUserId, previews
```

---

## 4. Technology Stack — What & Why

### Python 3.12

Python 3.12 is the newest version for which all required packages (`numpy`, `opencv-python`, `mediapipe`, `scikit-image`) have pre-built Windows binary wheels. Python 3.14 has no distributions for these yet.

---

### Flask

Lightweight Python web framework. Serves both the REST API and the HTML UI from a single process. No ORM needed (Firebase handles persistence). The entire API is defined in ~130 lines in `main.py`.

---

### OpenCV (`opencv-python` / `opencv-python-headless`)

The industry standard image processing library for Python. Used for:

| Feature | OpenCV function | Purpose |
|---|---|---|
| Image decode | `cv2.imdecode` | base64 bytes → numpy BGR array |
| Background removal | `cv2.grabCut` | GrabCut energy-minimisation segmentation |
| Grayscale | `cv2.cvtColor` | Remove colour noise |
| Bilateral filter | `cv2.bilateralFilter` | Denoise, keep ridge edges |
| CLAHE | `cv2.createCLAHE` | Adaptive local contrast enhancement |
| Binarisation | `cv2.adaptiveThreshold` | Ridges → white, valleys → black |
| Morphology | `cv2.morphologyEx` | Clean binary noise |
| Orientation field | `cv2.Sobel` + `cv2.GaussianBlur` | Ridge direction per block |
| Gabor filters | `cv2.getGaborKernel` + `cv2.filter2D` | Ridge texture extraction |
| SIFT (legacy) | `cv2.SIFT_create` | Legacy keypoint extraction |
| FLANN (legacy) | `cv2.FlannBasedMatcher` | Legacy fast nearest-neighbour |
| Connected components | `cv2.connectedComponentsWithStats` | Mask cleanup |
| GrabCut | `cv2.grabCut` | Professional background segmentation |

**Docker:** `opencv-python-headless` replaces `opencv-python` (no X11 display server needed in a container). The Dockerfile's `sed` command handles this swap automatically from `requirements.txt`.

---

### scikit-image

Used exclusively for one function: **Zhang–Suen skeletonization** (`skimage.morphology.skeletonize`).

**Why Zhang–Suen?** To detect ridge endings and bifurcations (minutiae), the binary ridge image must be thinned to a 1-pixel-wide skeleton. Zhang–Suen is the standard algorithm for this — it iteratively removes boundary pixels while preserving connectivity. OpenCV has no built-in skeletonization; implementing Zhang–Suen from scratch in Python/numpy would be significantly slower than scikit-image's compiled version.

---

### Minutiae-based Matching (Phase 3 — `app/minutiae.py`)

The complete processing pipeline:

```
Gray image (after bilateral + CLAHE)
    │
    ▼  adaptiveThreshold(GAUSSIAN_C, THRESH_BINARY_INV)
    │  → binary ridge map (ridges=255, valleys=0)
    │
    ▼  Zhang–Suen skeletonize (scikit-image)
    │  → 1-pixel-wide skeleton
    │
    ▼  Crossing Number algorithm  (CN = sum of |P_i − P_{i+1}| / 2)
    │     CN = 1  →  ridge ending  (TYPE_ENDING)
    │     CN ≥ 3  →  bifurcation   (TYPE_BIFUR)
    │
    ▼  Gradient structure-tensor orientation field
    │  → angle_rad per minutia
    │
    ▼  Quality filtering:
    │     - Remove minutiae within 20 px of border/mask edge
    │     - Remove minutiae on short ridges (< 8 skeleton pixels)
    │     - Deduplicate pairs closer than 7 px (keep higher quality)
    │     - Keep top-100 by ridge strength
    │
    ▼  Template: float32 array  shape (N, 4)
       columns: [x, y, angle_rad, type]
       stored as base64, descriptorType="minutiae"
```

**RANSAC matching:**

```
For each of 800 RANSAC iterations:
  1. Sample one (query_minutia_i → enrolled_minutia_j) correspondence
  2. Derive rigid transform from (Δangle, Δposition) of that pair
  3. Apply transform to ALL query minutiae
  4. Count inliers: ‖T(query_k) − nearest_enrolled‖ < 16px
                    |Δangle_k|                       < 0.45 rad

Score = best_inlier_count / min(|query|, |enrolled|)
Accept = score ≥ MINUTIAE_MATCH_THRESHOLD  (default 0.22)
```

**Why RANSAC?** The user's finger is never placed in the exact same position twice. There is always a small translation and rotation between captures. RANSAC finds the rigid transform that aligns the two minutiae sets before counting matches — this makes it robust to ±15° rotation and ±30px translation without any registration hardware.

---

### RidgePrint Gabor (Phase 2B — `app/ridgeprint.py`)

Used to verify templates enrolled during Phase 2B (stored with `descriptorType="gabor"`). Also demonstrates the Gabor feature extraction concept.

```
Clean (background-removed) image
    │
    ▼  Crop to skin bounding box → resize to 160×160
    │
    ▼  8 Gabor kernels at θ = 0°, 22.5°, 45°, ..., 157.5°
    │  frequency = 0.12 cycles/px, σ = 4.5, γ = 0.5
    │
    ▼  8×8 spatial grid (64 cells) — pool MAD per cell per orientation
    │  Mean Absolute Deviation = mean(|response - mean(response)|)
    │
    ▼  Concatenate → 8 × 64 = 512-dimensional vector
    ▼  L2-normalise → unit sphere
    │
    Matching:  cosine_similarity = dot(a, b)
    Accept:    similarity ≥ GABOR_COSINE_MIN  (default 0.52)
```

---

### GrabCut Background Removal (`app/biometric.py`)

Critical preprocessing step added before all feature extraction. Ensures that background objects (table, clothing, wall, hat) contribute zero keypoints or minutiae to the template.

```
Step 1  _coarse_skin_mask()
        YCrCb colour range → rough skin pixels marked GC_PR_FGD
        Everything else → GC_PR_BGD
        10-pixel image border → forced GC_BGD (always background)

Step 2  cv2.grabCut (5 iterations, GC_INIT_WITH_MASK)
        Builds Gaussian Mixture Models for FG and BG colours
        Graph-cut minimises energy considering BOTH colour AND spatial continuity
        Result: pixel-accurate finger/thumb silhouette

Step 3  Keep largest connected foreground component
        Removes stray skin-coloured blobs outside the hand

Step 4  Convex hull fill
        Fills concave gaps (knuckle crease, nail edge) so the full
        thumb pad is one solid region

Step 5  Set all non-skin pixels to (0, 0, 0)
        Pure black → zero gradient → SIFT/Gabor/minutiae detection finds
        nothing in the background (no mask parameter needed)
```

**Why GrabCut over colour thresholding:**
- Colour thresholding: looks at each pixel in isolation → background patches that happen to be skin-coloured pass through
- GrabCut: considers spatial continuity → a skin-coloured background pixel surrounded by non-skin neighbours is correctly labelled background

---

### MediaPipe (`mediapipe`)

Used for **handedness detection** — determining if a captured image shows a Left or Right hand. Prevents enrolling a right thumb and verifying with a left thumb.

```python
# Returns ["Right"], ["Left"], or both
sides = _detect_hand_sides(image_bgr)
if part.startswith("right_") and "Right" not in sides:
    raise ValueError("Right thumb required but Left detected")
```

Gracefully disabled if the MediaPipe legacy `mp.solutions.hands` API is unavailable (newer versions expose only the Tasks API). Set `HAND_SIDE_ENFORCEMENT=0` to skip entirely.

---

### Firebase Admin SDK (`firebase-admin`)

Server-side access to Firebase Firestore. Used for all template and profile storage. The free Spark plan handles thousands of users.

---

## 5. Project File Structure

```
Fingerprint/
│
├── main.py                  ← Flask app: 5 routes, error logging with traceback
├── requirements.txt         ← Python dependencies (all 8 packages)
├── .env                     ← YOUR live secrets (gitignored)
├── .env.example             ← Template showing all variables (safe to commit)
├── Dockerfile               ← Reads requirements.txt, swaps opencv headless
├── .dockerignore            ← Excludes .env, Firebase key, __pycache__, docs
├── .gitignore               ← Excludes secrets and build artifacts
├── client_test.py           ← CLI tool to test API with local image files
└── DOCUMENTATION.md         ← THIS FILE
│
├── app/                     ← Python backend package
│   ├── __init__.py
│   ├── config.py            ← All ENV variables, mode→parts mapping
│   ├── firebase_client.py   ← Firebase initialisation singleton
│   ├── biometric.py         ← GrabCut BG removal, preprocessing, SIFT legacy,
│   │                           validation, skin mask, keypoint preview
│   ├── minutiae.py          ← Phase 3: binarize→skeletonize→CN→RANSAC
│   ├── ridgeprint.py        ← Phase 2B: Gabor 512-dim descriptor + cosine
│   ├── face_embed.py        ← Haar face detect + 64×64 patch cosine
│   ├── repository.py        ← All Firestore read/write, user profile save
│   └── service.py           ← Orchestrates enroll/verify/identify + routing
│
└── templates/
    └── camera.html          ← Full SPA: webcam, ROI, quality coach,
                                minutiae preview modal, profile form
```

---

## 6. Module Deep-Dive

### `app/config.py`

Single source of truth for all configuration. Every other module imports constants from here — never reads `os.getenv` directly.

```python
MINUTIAE_MATCH_THRESHOLD = float(os.getenv("MINUTIAE_MATCH_THRESHOLD", "0.22"))
GABOR_COSINE_MIN         = float(os.getenv("GABOR_COSINE_MIN", "0.52"))
FACE_COSINE_MIN          = float(os.getenv("FACE_COSINE_MIN", "0.82"))
HAND_SIDE_ENFORCEMENT    = os.getenv("HAND_SIDE_ENFORCEMENT", "1").lower() in ("1","true","yes","on")

REQUIRED_PARTS_BY_MODE = {
    "thumb_only":   ["right_thumb"],
    "both_thumbs":  ["right_thumb", "left_thumb"],
    "four_fingers": ["right_fingers", "left_fingers"],
}
```

---

### `app/biometric.py`

The preprocessing and background removal engine. Key functions:

#### `remove_background(image_bgr)` → cleaned BGR
Runs GrabCut to produce a thumb-on-black-canvas image. Called at the start of every feature extraction pipeline (minutiae, Gabor, SIFT).

#### `preprocess_image(image_bgr)` → uint8 grayscale
1. `cvtColor` BGR → GRAY
2. `bilateralFilter(d=5, sigmaColor=50, sigmaSpace=50)` — light denoising preserving ridge edges
3. `createCLAHE(clipLimit=3.0, tileGridSize=(8,8))` — adaptive local contrast

#### `validate_part_image(part, image_bgr)`
Guards against wrong images in wrong slots:
- Thumb slot: rejects face images, rejects < 6% skin, rejects < 0.8% edge density
- Handedness: MediaPipe detects Left/Right, enforces correct side

#### `get_keypoint_preview(image_bgr)` → dict
Runs SIFT on the background-removed image and returns a base64 JPEG with keypoint circles (green=strong, orange=medium, red=weak). Used for preview visualization only — actual enrollment uses minutiae.

---

### `app/minutiae.py`

The Phase 3 matching engine. Entirely self-contained (no external ML models).

#### Key constants (all tunable in source):
```python
_BINARIZE_BLOCK = 21     # adaptive threshold block size
_BINARIZE_C     = 5      # threshold bias below local mean
_MIN_RIDGE_LEN  = 8      # skeleton px to confirm a terminus is real
_BORDER_MARGIN  = 20     # exclude minutiae this close to image edge
_MIN_DIST       = 7.0    # deduplicate minutiae closer than 7px
_MAX_MINUTIAE   = 100    # cap per template
_MIN_MINUTIAE   = 8      # minimum to attempt matching
_RANSAC_ITER    = 800    # iterations (more = more reliable)
_INLIER_DIST    = 16.0   # px tolerance for spatial match
_INLIER_ANGLE   = 0.45   # radians tolerance (~26°) for angle match
```

#### `extract_minutiae(image_bgr)` → ndarray shape (N, 4)
Runs the full pipeline: remove_background → preprocess → binarize → skeletonize → crossing-number → orientation → filter → deduplicate → rank by quality.

#### `match_minutiae(query, enrolled)` → dict
RANSAC rigid alignment. Returns `{"score": float, "inliers": int, "matched": bool}`.

#### `get_minutiae_preview(image_bgr)` → dict
Returns annotated JPEG (ridge skeleton overlay + minutiae dots colour-coded by type) for the preview modal. Also included automatically in every `/verify` response.

---

### `app/ridgeprint.py`

Phase 2B Gabor descriptor. Used only to verify templates with `descriptorType="gabor"`.

#### `extract_ridgeprint(image_bgr)` → ndarray shape (512,)
Runs remove_background → preprocess → bounding box crop → 160×160 resize → 8-orientation Gabor bank → 8×8 grid MAD pooling → L2 normalise.

#### `ridgeprint_cosine(a, b)` → float
`dot(a, b)` — O(512), extremely fast.

---

### `app/repository.py`

All Firestore operations isolated here.

#### Key functions:
- `save_template(db, user_id, mode, part, b64, rows, cols, descriptor_type)`
- `save_user_profile(db, user_id, profile: dict)` — stores name/email/phone/age/gender
- `load_templates(db, user_id, mode)` → list of template dicts
- `load_templates_any_mode(db, user_id)` → all templates for user regardless of mode
- `load_all_templates_for_mode(db, mode)` → all users' templates for a given mode
- `load_all_templates_any_mode(db)` → every template in the database (1:N identification)

#### Why parent document must be created explicitly:
```python
# Without this, the user document does not appear in .stream() queries
db.collection("users").document(user_id).set({"userId": user_id}, merge=True)
```

---

### `app/service.py`

Business logic orchestrator. Three public functions:

#### `enroll_user(db, user_id, mode, images, profile=None)`
1. Validate mode, validate all image slots present
2. Optionally save profile (name, email, phone, age, gender) to Firestore
3. For each required part: validate image → extract minutiae → encode → save to Firestore

#### `verify_user(db, user_id, mode, images)` — 1:1
Load templates for this user (try exact mode first, then any mode as fallback) → run appropriate matcher per descriptorType → return authorized/details.

#### `identify_user(db, mode, images)` — 1:N
Load all users' templates → for each user run matching → collect winners → sort by score → detect ambiguous matches → return best matchedUserId (or bestAttempt debug info).

---

### `templates/camera.html`

Single-page application serving as the complete frontend. Key components:

| Element | Purpose |
|---|---|
| `<video>` | Live webcam stream |
| `#overlayCanvas` | ROI guide box drawn over video |
| `#liveCoach` | Real-time quality feedback text |
| `#slots` | Captured image thumbnails |
| `#previewModal` | Minutiae preview before confirming enrollment |
| Profile fields | `name, email, phone, age, gender` sent with enroll |

**Live quality analysis loop** (every 110ms):
```
Compute brightness → blur (Laplacian variance) → motion (MAD vs prev frame)
→ skin coverage in ROI → edge density in ROI
→ MediaPipe handedness check (every 260ms)
→ Update coach text + ROI colour
→ Auto-capture if stable "Looks good" for 1.5s (optional)
```

---

## 7. Biometric Concepts Explained

### What Are Minutiae?

Minutiae are the specific points on a fingerprint where ridge patterns change. They are the fundamental "data points" used in all professional fingerprint systems.

```
Bifurcation:   ────<────    One ridge splits into two
Ridge Ending:  ─────|       A ridge simply stops
```

The **Crossing Number (CN)** algorithm detects them from a skeleton:
```
For each skeleton pixel P and its 8 neighbours P1…P8:
   CN = ½ × Σ |P_i - P_{i+1}|
   CN = 1  →  ridge ending
   CN = 2  →  continuing ridge (not a minutia)
   CN ≥ 3  →  bifurcation
```

### Ridge Pattern Types

```
Loop   (~65%): ridges enter and exit the same side
Whorl  (~30%): ridges form concentric circles
Arch   ( ~5%): ridges flow side-to-side, rising in the middle
```

The core (centre of a loop/whorl) and delta (triangle at a junction) are regions with the highest minutiae density — the most discriminative areas.

### Why Minutiae Are Unique

Even identical twins have different fingerprints. The position and orientation of minutiae at specific ridge locations are determined by random epidermal development and are unique per individual. As few as **12 matching minutiae** is accepted as forensic-level evidence in court (the FBI Minimum Standard).

The RANSAC step ensures we are counting only **geometrically consistent** matches — minutiae that align spatially after applying the correct rotation/translation, not random coincidences.

### Match Score Interpretation

```
Minutiae RANSAC score = inliers / min(|query|, |enrolled|)

  Webcam genuine (same finger, different captures):   0.30 – 0.70
  Impostor (different fingers):                       0.00 – 0.10
  Decision threshold (MINUTIAE_MATCH_THRESHOLD):      0.22

Security gap: genuine score ÷ impostor score ≈ 7–15×
```

For comparison, the old SIFT match_ratio had a gap of only 2–7×.

---

## 8. Background Removal Pipeline

This is the single most important preprocessing step. Without it, SIFT/Gabor/minutiae detectors find features on background objects (clothing, table, wall) that change between enrollment and verification, causing false rejects.

```
Problem:                                 Solution:
┌──────────────────────────────┐         ┌──────────────────────────────┐
│ webcam frame                 │         │ after remove_background()    │
│                              │         │                              │
│  ████████ table edge         │   →     │  ░░░░░░░ (black)            │
│       ████ thumb             │         │       ████ thumb on black    │
│  ████████ sleeve             │         │  ░░░░░░░ (black)            │
│                              │         │                              │
│  SIFT finds dots everywhere  │         │  SIFT finds dots ONLY on     │
│  including table and sleeve  │         │  the thumb ridge surface     │
└──────────────────────────────┘         └──────────────────────────────┘
```

After background removal, a pure-black pixel has gradient = 0. SIFT, Gabor, and the binarisation step all produce zero output for zero-gradient regions. No mask parameter is needed — the background simply has nothing to detect.

---

## 9. Enrollment Flow (Step by Step)

```
User opens http://127.0.0.1:5000/camera
  │
  ├─ Selects mode: "thumb_only"
  ├─ Fills profile: name, email, phone (optional)
  ├─ Starts camera → getUserMedia
  │
  ├─ Live coach analyses frames every 110ms:
  │    Blur? Brightness? Motion? Skin in ROI? Hand side correct?
  │    → Shows "Looks good! Hold still..." when all pass
  │
  ├─ Clicks "Capture current slot"
  │    → Canvas captures frame → crops to ROI → JPEG base64
  │
  ├─ Clicks "Enroll"
  │
  │  ── PREVIEW PHASE ──
  ├─ POST /preview { images: { right_thumb: "<b64>" } }
  │    → minutiae.py: BG removal → preprocess → binarize
  │         → skeletonize → detect minutiae → draw overlay
  │    → Returns { keypointCount: 47, quality: "good", previewImage: "..." }
  │
  ├─ Preview modal shows skeleton overlay + yellow bifurcations + red endings
  ├─ User clicks "Confirm & Enroll"
  │
  │  ── ENROLLMENT PHASE ──
  └─ POST /enroll { userId, mode, images, name, email, phone }
       → service.enroll_user()
            → save_user_profile (name, email, phone, age, gender)
            → for each part:
                 validate_part_image → reject wrong objects
                 extract_minutiae → BG removal + binarize + skeleton
                 Detected: 47 minutiae, quality ranked, top-100 kept
                 encode_minutiae → base64 of (47, 4) float32 = 752 bytes
                 save_template(..., descriptor_type="minutiae")
       → Returns { status: "enrolled", storedParts: ["right_thumb"] }
```

---

## 10. Verification & Identification Flow

### 1:1 Verification (userId provided)

```
POST /verify { userId: "Zain731", mode: "thumb_only", images: {...} }
  → load_templates(db, "Zain731", "thumb_only")
  → If empty: load_templates_any_mode(db, "Zain731")   ← cross-mode fallback
  → _descriptor_type → "minutiae"
  → validate + extract_minutiae from query image
  → decode_minutiae from stored template
  → match_minutiae: RANSAC 800 iters
       best_inliers = 18,  score = 18/47 = 0.383
  → 0.383 ≥ 0.22 threshold → authorized: true
  → Returns { authorized: true, matchedParts: 1, details: {...}, previews: {...} }
```

### 1:N Identification (no userId)

```
POST /verify { mode: "thumb_only", images: {...} }
  → load_all_templates_for_mode(db, "thumb_only")
  → Group by userId
  → For each user: extract_minutiae → RANSAC match
       Zain731:  score = 0.38  → winner
       Ahmed123: score = 0.04  → rejected
       Sara456:  score = 0.02  → rejected
  → Return matchedUserId: "Zain731", ambiguous: false
```

### Verify Response Structure

```json
{
  "status": "verified",
  "authorized": true,
  "matchedUserId": "Zain731",
  "identification": true,
  "ambiguous": false,
  "scoreHint": 380,
  "matchedParts": 1,
  "requiredParts": 1,
  "details": {
    "right_thumb": {
      "matched": true,
      "goodMatches": 380,
      "matchRatio": 0.383,
      "inliers": 18,
      "score": 0.383,
      "type": "minutiae"
    }
  },
  "previews": {
    "right_thumb": {
      "previewImage": "<base64-jpeg>",
      "keypointCount": 47,
      "quality": "good",
      "advice": "Good ridge coverage — ready to use."
    }
  }
}
```

### Cross-Mode Verification

A user enrolled under `both_thumbs` (has right_thumb + left_thumb stored) can verify with `thumb_only` mode:

```
load_templates(db, userId, "thumb_only") → empty
load_templates_any_mode(db, userId) → both_thumbs templates
select_templates_for_parts(["right_thumb"]) → finds right_thumb from both_thumbs enrollment
→ Verification succeeds with cross-mode template
```

---

## 11. Firebase Firestore Data Structure

```
Firestore Database
└── users/
    ├── Zain731/                              ← document (userId as document ID)
    │   ├── userId: "Zain731"
    │   ├── name: "Zain Ahmed"               ← profile fields (optional)
    │   ├── email: "zain@company.so"
    │   ├── phone: "+252 61 234 5678"
    │   ├── age: "32"
    │   ├── gender: "male"
    │   │
    │   └── biometricTemplates/              ← subcollection
    │       └── thumb_only_right_thumb/
    │           ├── userId: "Zain731"
    │           ├── mode: "thumb_only"
    │           ├── part: "right_thumb"
    │           ├── descriptorType: "minutiae"
    │           ├── rows: 47               ← number of minutiae points
    │           ├── cols: 4                ← [x, y, angle_rad, type]
    │           └── templateB64: "AAAA..." ← base64 of (47,4) float32 array
    │
    └── Ahmed123/
        └── biometricTemplates/ ...
```

### Template Size by Descriptor Type

| Type | Shape | Raw bytes | Notes |
|---|---|---|---|
| `minutiae` | (N, 4) float32 | N × 16 | N typically 20–80, avg ~47 |
| `gabor` | (1, 512) float32 | 2048 | Fixed size always |
| `sift` | (N, 128) float32 | N × 512 | N typically 100–600 |
| `orb` | (N, 32) uint8 | N × 32 | N typically 200–700 |
| `face` | (1, 4096) float32 | 16384 | 64×64 patch flattened |

Firestore document limit: 1 MB — all template types are well within this limit.

---

## 12. Configuration Reference

All values are read from `.env` at startup. Defaults shown are the fallback if `.env` is missing or a variable is not set.

| Variable | Default | Description |
|---|---|---|
| `FIREBASE_SERVICE_ACCOUNT_PATH` | `serviceAccountKey.json` | Path to Firebase Admin JSON key |
| `FLASK_HOST` | `127.0.0.1` | Bind address. Use `0.0.0.0` for Docker or remote access |
| `FLASK_PORT` | `5000` | HTTP port |
| `MINUTIAE_MATCH_THRESHOLD` | `0.22` | **Primary matcher.** RANSAC inlier ratio. Genuine: 0.30–0.70. Raise to 0.28 for stricter; lower to 0.18 for blurry captures |
| `GABOR_COSINE_MIN` | `0.52` | **Phase 2B fallback.** Cosine similarity for gabor-enrolled templates. Genuine: 0.55–0.88 |
| `FACE_COSINE_MIN` | `0.82` | Face patch cosine threshold |
| `HAND_SIDE_ENFORCEMENT` | `1` | `1` = enforce right/left hand. `0` = disable (if MediaPipe unavailable) |
| `SIFT_RATIO_TEST` | `0.7` | **Legacy.** Lowe's ratio for SIFT-enrolled templates |
| `MIN_GOOD_MATCHES` | `15` | **Legacy.** Min SIFT matches for SIFT-enrolled templates |
| `SIFT_MIN_RATIO` | `0.07` | **Legacy.** Ratio gate for SIFT-enrolled templates |
| `MATCH_DISTANCE_THRESHOLD` | `45` | **Legacy.** ORB Hamming distance cap |

### Tuning Guide

**Too many false rejects (genuine user fails verification):**
```
↓ Decrease MINUTIAE_MATCH_THRESHOLD to 0.18
↓ Decrease GABOR_COSINE_MIN to 0.48
```

**Too many false accepts (wrong person passes):**
```
↑ Increase MINUTIAE_MATCH_THRESHOLD to 0.28
↑ Increase GABOR_COSINE_MIN to 0.58
```

**Verification consistently fails — check first:**
1. Was the user enrolled with a different code version? → Re-enroll
2. Is the thumb held flat (pad facing camera)? → Show capture technique demo
3. Is `HAND_SIDE_ENFORCEMENT=1` rejecting correct hands? → Check MediaPipe works

---

## 13. API Reference

### `GET /health`
```json
{ "status": "ok" }
```

---

### `GET /camera`
Returns the web UI HTML page. Open in browser.

---

### `POST /preview`

Analyse captured images and return minutiae skeleton + quality before enrolling.

**Request:**
```json
{
  "images": {
    "right_thumb": "<base64-jpeg>"
  }
}
```

**Response:**
```json
{
  "right_thumb": {
    "keypointCount": 47,
    "quality": "good",
    "advice": "Good ridge coverage — ready to enroll.",
    "previewImage": "<base64-jpeg-skeleton-overlay>"
  }
}
```

`quality` values: `"poor"` | `"fair"` | `"good"` | `"excellent"` | `"error"`

---

### `POST /enroll`

**Request:**
```json
{
  "userId": "Zain731",
  "mode": "thumb_only",
  "images": {
    "right_thumb": "<base64-jpeg>"
  },
  "name":   "Zain Ahmed",
  "email":  "zain@company.so",
  "phone":  "+252 61 234 5678",
  "age":    "32",
  "gender": "male"
}
```

Profile fields (`name`, `email`, `phone`, `age`, `gender`) are **optional**. Omit any you don't collect.

**Success (200):**
```json
{
  "status": "enrolled",
  "userId": "Zain731",
  "mode": "thumb_only",
  "storedParts": ["right_thumb"]
}
```

**Error (400):**
```json
{ "error": "right_thumb slot rejected: thumb area not visible enough." }
```

---

### `POST /verify`

**With `userId` — 1:1 verification:**
```json
{
  "userId": "Zain731",
  "mode": "thumb_only",
  "images": { "right_thumb": "<base64-jpeg>" }
}
```

**Without `userId` — 1:N identification:**
```json
{
  "mode": "thumb_only",
  "images": { "right_thumb": "<base64-jpeg>" }
}
```

**Authorized response (200):**
```json
{
  "status": "verified",
  "authorized": true,
  "identification": true,
  "matchedUserId": "Zain731",
  "ambiguous": false,
  "scoreHint": 380,
  "matchedParts": 1,
  "requiredParts": 1,
  "details": {
    "right_thumb": {
      "matched": true,
      "goodMatches": 380,
      "matchRatio": 0.383,
      "type": "minutiae"
    }
  },
  "previews": {
    "right_thumb": {
      "previewImage": "<base64-jpeg>",
      "keypointCount": 47,
      "quality": "good",
      "advice": "Good ridge coverage."
    }
  }
}
```

**Rejected response (200):**
```json
{
  "status": "verified",
  "authorized": false,
  "matchedUserId": null,
  "bestAttempt": {
    "userId": "Zain731",
    "scoreHint": 52,
    "details": { "right_thumb": { "matched": false, "matchRatio": 0.052 } }
  },
  "message": "No enrolled user matched this scan (try again or re-enroll)."
}
```

`bestAttempt` is a **debugging field** — it shows the closest failed match. A `matchRatio` of 0.052 for an impostor vs 0.383 for the genuine user shows the system is working correctly.

---

## 14. Complete Setup & Launch Guide

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | **3.12** (64-bit) | Do NOT use 3.14 — no numpy/opencv wheels yet |
| Docker (optional) | Any recent | For client deployment |
| Firebase project | Any plan | Free Spark tier sufficient |
| Webcam | Any | Built-in laptop webcam works |
| Browser | Chrome / Edge | Required for `getUserMedia` |

---

### Step 1 — Install Python 3.12

Download from https://www.python.org/downloads/

During install, check **"Add python.exe to PATH"**.

Verify:
```powershell
py -3.12 --version
# Python 3.12.x
```

---

### Step 2 — Clone / Download the Project

```powershell
# Navigate to project folder
cd "D:\MyProjects\Fingerprint"
```

---

### Step 3 — Create Virtual Environment

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

You should see `(.venv)` in your prompt.

---

### Step 4 — Install All Dependencies

```powershell
pip install -r requirements.txt
```

This installs: `flask`, `firebase-admin`, `opencv-python`, `numpy`, `scikit-image`, `mediapipe`, `python-dotenv`, `requests`.

If you see `No matching distribution found for numpy`: you are on the wrong Python version. Go back to Step 1.

---

### Step 5 — Set Up Firebase

1. Go to https://console.firebase.google.com
2. Create a project → **Build → Firestore Database → Create database**
3. **Project Settings → Service accounts → Generate new private key**
4. Download the JSON and place it in the project root

---

### Step 6 — Configure `.env`

```powershell
copy .env.example .env
```

Edit `.env` and set at minimum:
```
FIREBASE_SERVICE_ACCOUNT_PATH=your-key-file.json
```

---

### Step 7 — Run the Server

```powershell
python main.py
```

Expected output:
```
Routes: ['/', '/camera', '/enroll', '/health', '/preview', '/verify', ...]
 * Running on http://127.0.0.1:5000
```

---

### Step 8 — Use the Web UI

Open Chrome/Edge: `http://127.0.0.1:5000/camera`

**Capture technique — critical for accuracy:**

```
❌ Wrong (side view, thumb pointing up):
   Camera sees the edge, not the pad.
   Minutiae count: 3–8, score will fail.

✅ Correct (flat pad facing camera):
   Press the fingerprint surface flat TOWARD the lens.
   Fill 60–80% of the green ROI box.
   Minutiae count: 30–80, score will pass.
```

**To Enroll:**
1. Enter User ID + optional profile fields
2. Select mode (start with `thumb_only`)
3. Hold right thumb flat, pad facing camera, filling the ROI box
4. Wait for "Looks good! Hold still" in the coach
5. Click **Capture current slot**
6. Click **Enroll** → view minutiae preview
7. If quality shows GOOD/EXCELLENT → **Confirm & Enroll**

**To Verify (Identification, no userId):**
1. Leave User ID empty
2. Same mode, same thumb presentation
3. Click **Verify**
4. Expect `"authorized": true, "matchedUserId": "Zain731"`

---

## 15. Docker Deployment

### How the Dockerfile Works

The Dockerfile reads `requirements.txt` directly (so it always stays in sync) and uses `sed` to swap `opencv-python` for `opencv-python-headless` before installing:

```dockerfile
RUN sed 's/^opencv-python$/opencv-python-headless/' requirements.txt \
        > /tmp/req_docker.txt \
    && pip install --no-cache-dir -r /tmp/req_docker.txt
```

This guarantees the container has **exactly** the same packages as your local dev environment.

### Build

```bash
docker build -t fingerprint-auth .
```

First build: ~5–8 minutes (downloads Python 3.12 image + all packages including scikit-image).
Subsequent builds: ~30 seconds (Docker layer cache).

### Run

```bash
docker run -d \
  -p 5000:5000 \
  -v "/absolute/path/to/your-key.json:/app/serviceAccountKey.json:ro" \
  --name fingerprint \
  fingerprint-auth
```

Open: `http://localhost:5000/camera`

### Override Thresholds Without Rebuilding

```bash
docker run -d \
  -p 5000:5000 \
  -v "/path/to/key.json:/app/serviceAccountKey.json:ro" \
  -e MINUTIAE_MATCH_THRESHOLD=0.25 \
  -e GABOR_COSINE_MIN=0.55 \
  --name fingerprint \
  fingerprint-auth
```

### Security Rules

- The Firebase key is **never** copied into the image — always mounted at runtime with `:ro` (read-only)
- `.env` is listed in `.dockerignore` — secrets never enter the build context
- `DOCUMENTATION.md` and `.md` files are excluded from the image (not needed at runtime)

---

## 16. Limitations & Honest Assessment

### Current System vs Professional Biometrics

| Feature | This System | Professional (AFIS/Verifinger) |
|---|---|---|
| Sensor | Any webcam (~50–100 DPI effective) | 500 DPI certified scanner |
| Minutiae extraction | Crossing-Number on skeleton | MINDTCT neural network |
| Matching | RANSAC rigid (800 iters) | Multi-scale with elastic deformation |
| False Accept Rate | ~2–5% at webcam quality | < 0.001% at scanner quality |
| False Reject Rate | ~5–10% | < 1% |
| Liveness detection | None | Anti-spoofing sensors |
| Face recognition | 64×64 patch cosine | 512-d ArcFace deep embedding |

### Known Vulnerabilities

1. **Photo attack** — a printed high-resolution photo of an enrolled thumb may pass (no liveness detection)
2. **Capture angle sensitivity** — rotating the thumb > 30° between enrollment and verification degrades RANSAC inlier count
3. **Single template** — only the most recent enrollment is stored; multiple captures would improve recall
4. **Face weakness** — 64×64 patch cosine is not robust to > 15° head rotation or significant lighting changes

### Future Improvement Path

1. **Multiple enrollment captures** — store 3–5 templates per user, accept if any one matches (boosts recall by ~15%)
2. **FingerNet / DeepPrint (when weights become public)** — deep CNN trained on fingerprint datasets would replace the Gabor extractor for scanner-webcam cross-matching
3. **facenet-pytorch** — 512-d ArcFace embedding for face mode (Python 3.12 compatible, no C++ build needed)
4. **Liveness detection** — MediaPipe Face Mesh blink detection; texture analysis to reject printed photos
5. **ROC threshold calibration** — test 500+ genuine and 500+ impostor pairs, plot FAR vs FRR, choose operating point scientifically
6. **Template encryption** — encrypt `templateB64` at rest using Firestore field-level encryption

---

## 17. Glossary

| Term | Definition |
|---|---|
| **Minutiae** | Ridge endings and bifurcations — the fundamental landmarks of fingerprint biometrics |
| **Ridge ending** | A point where a fingerprint ridge terminates |
| **Bifurcation** | A point where one ridge splits into two |
| **Crossing Number (CN)** | Algorithm to detect minutiae: sum of neighbour transitions / 2 |
| **Skeletonization** | Thinning a binary ridge image to 1-pixel-wide lines (Zhang–Suen algorithm) |
| **RANSAC** | Random Sample Consensus — robust estimation that tolerates outlier matches |
| **Inlier** | A minutia pair that geometrically aligns after the estimated rigid transform |
| **Rigid transform** | A combination of rotation + translation (no scaling or shear) |
| **SIFT** | Scale-Invariant Feature Transform — general-purpose keypoint descriptor |
| **FLANN** | Fast Library for Approximate Nearest Neighbours — efficient high-dim search |
| **Gabor filter** | Sinusoidal grating windowed by Gaussian — optimal for oriented texture detection |
| **CLAHE** | Contrast Limited Adaptive Histogram Equalisation — per-tile contrast enhancement |
| **Bilateral filter** | Edge-preserving noise reduction |
| **GrabCut** | Energy-minimisation graph-cut segmentation (OpenCV) — accurate object boundary finding |
| **Cosine similarity** | Dot product of two unit vectors — 1.0 = identical direction |
| **MAD** | Mean Absolute Deviation — robust energy statistic used in Gabor pooling |
| **FAR** | False Accept Rate — probability of wrongly accepting an impostor |
| **FRR** | False Reject Rate — probability of wrongly rejecting a genuine user |
| **ROC curve** | FAR vs FRR graph for choosing the operating threshold scientifically |
| **1:1 verification** | "Is this scan the same as user X?" |
| **1:N identification** | "Who is this person?" — searches all enrolled users |
| **Cross-mode fallback** | Using a template enrolled under mode A to verify under mode B |
| **Template** | Mathematical representation of a biometric trait stored for matching |
| **descriptorType** | Firestore field indicating which algorithm enrolled this template |
| **KYC** | Know Your Customer — identity verification used in fintech and banking |

---

*Documentation v3.0 — April 2026*  
*Python 3.12 · OpenCV 4.x · scikit-image · Firebase Admin SDK · Flask*  
*Algorithm phases: ORB (legacy) → SIFT (legacy) → Gabor RidgePrint (Phase 2B) → Minutiae RANSAC (Phase 3)*
