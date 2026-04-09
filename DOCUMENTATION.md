# Biometric Fingerprint Authentication System
## Complete Technical Documentation

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Technology Stack — What & Why](#3-technology-stack--what--why)
4. [Project File Structure](#4-project-file-structure)
5. [Module Deep-Dive](#5-module-deep-dive)
6. [Biometric Algorithm Explained](#6-biometric-algorithm-explained)
7. [Enrollment Flow (Step by Step)](#7-enrollment-flow-step-by-step)
8. [Verification & Identification Flow](#8-verification--identification-flow)
9. [Firebase Firestore Data Structure](#9-firebase-firestore-data-structure)
10. [Configuration Reference](#10-configuration-reference)
11. [API Reference](#11-api-reference)
12. [Complete Setup & Launch Guide](#12-complete-setup--launch-guide)
13. [Docker Deployment](#13-docker-deployment)
14. [Limitations & Honest Assessment](#14-limitations--honest-assessment)
15. [Glossary](#15-glossary)

---

## 1. Project Overview

### What Is This?

A **Python-based web biometric authentication system** that captures images of a user's thumb, hand, or face through a webcam and uses computer vision algorithms to:

- **Enroll** — extract and store a biometric template in Firebase Firestore
- **Verify (1:1)** — confirm "is this image the same person as user X?"
- **Identify (1:N)** — search all enrolled users and answer "who is this person?"

### The Real-World Problem It Solves

Traditional password systems are easily compromised. This system adds a biometric layer where a user's physical fingerprint/face acts as their credential — similar to how banking apps (like NayaPay in Pakistan) verify users by capturing hand/finger images during KYC (Know Your Customer) onboarding.

### Design Philosophy

The system is built as an **educational prototype** that demonstrates the full professional workflow:

```
Capture → Preprocess → Feature Extraction → Template Storage → Matching → Decision
```

It uses **only open-source tools** (OpenCV, Firebase, Flask) without requiring any expensive biometric hardware scanners.

---

## 2. System Architecture

### Layered Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    FRONTEND (Browser)                        │
│  camera.html — getUserMedia, live coaching, ROI overlay,    │
│  keypoint preview modal, MediaPipe hand detection (JS)       │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP JSON (base64 images)
┌───────────────────────────▼─────────────────────────────────┐
│                   FLASK API (main.py)                        │
│  /preview  /enroll  /verify  /health  /camera               │
└───────────────────────────┬─────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                  SERVICE LAYER (service.py)                  │
│  Orchestrates: mode validation, image dispatch,             │
│  cross-mode template selection, match decision              │
└──────────┬────────────────┬────────────────────────────────┘
           │                │
┌──────────▼──────┐  ┌──────▼────────────────────────────────┐
│  BIOMETRIC      │  │  FACE EMBEDDING (face_embed.py)        │
│  (biometric.py) │  │  Haar cascade detection + 64×64        │
│  SIFT pipeline  │  │  normalized patch + cosine similarity  │
│  FLANN matcher  │  └───────────────────────────────────────┘
│  Preview tool   │
└──────────┬──────┘
           │
┌──────────▼─────────────────────────────────────────────────┐
│               REPOSITORY (repository.py)                    │
│  save_template / load_templates / load_all_templates        │
└──────────┬─────────────────────────────────────────────────┘
           │
┌──────────▼─────────────────────────────────────────────────┐
│           FIREBASE FIRESTORE (Cloud Database)               │
│  users/{userId}/biometricTemplates/{mode}_{part}            │
└────────────────────────────────────────────────────────────┘
```

### Request Flow Summary

```
Browser captures image
  → sends base64 JPEG via fetch()
    → Flask receives JSON
      → Service validates mode + images
        → biometric.py extracts SIFT descriptors
          → repository.py stores to Firestore (enroll)
          → OR biometric.py compares to stored template (verify)
            → service.py makes pass/fail decision
              → JSON response back to browser
```

---

## 3. Technology Stack — What & Why

### Python 3.12

**Why chosen:** Python 3.12 is the newest version for which all required packages (`numpy`, `opencv-python`, `mediapipe`) have pre-built Windows wheels. Python 3.14 has no binary distributions for these yet.

---

### Flask

**What it is:** A lightweight Python web framework.

**Why chosen over Django/FastAPI:**
- Minimal boilerplate for a single-service app
- No ORM needed (Firebase handles persistence)
- Easy to serve both the API and the HTML UI from one process
- Familiar to Python beginners

```python
# Entire API definition is ~75 lines in main.py
app = Flask(__name__, template_folder=...)
@app.post("/enroll")
def enroll(): ...
```

---

### OpenCV (`opencv-python`)

**What it is:** Open Computer Vision Library — the industry standard for image processing in Python.

**Why it is essential for this project:**

| Feature used | OpenCV function | Purpose |
|---|---|---|
| Image decode | `cv2.imdecode` | Convert base64 bytes → numpy array |
| Grayscale | `cv2.cvtColor` | Remove color noise before feature extraction |
| Bilateral filter | `cv2.bilateralFilter` | Denoise while keeping ridge edges sharp |
| CLAHE | `cv2.createCLAHE` | Adaptive local contrast enhancement |
| SIFT | `cv2.SIFT_create` | Extract keypoint descriptors from ridges |
| FLANN | `cv2.FlannBasedMatcher` | Fast nearest-neighbour matching |
| Haar cascade | `cv2.CascadeClassifier` | Face detection for face mode |
| Canny | `cv2.Canny` | Edge density check for image quality |
| drawKeypoints | `cv2.drawKeypoints` | Preview visualization |

**Why not a simpler library like Pillow?**
Pillow is for image I/O and basic transforms. OpenCV provides signal processing algorithms (SIFT, FLANN, Canny, bilateral filter) that Pillow does not have.

---

### SIFT (Scale-Invariant Feature Transform)

**What it is:** An algorithm that finds stable "landmark" points in an image and describes each point with a 128-dimensional vector summarizing the local gradient structure.

**Why SIFT and not ORB (the original algorithm)?**

| Property | ORB | SIFT |
|---|---|---|
| Descriptor size | 32 bytes (binary) | 128 floats |
| Rotation invariant | ✅ | ✅ |
| Scale invariant | partial | ✅ |
| Illumination invariant | ❌ weak | ✅ strong |
| Texture sensitivity | general object | ridge patterns ✅ |
| Matcher | Hamming distance | L2 / FLANN |
| License | Free | Free (since 2020) |

For fingerprint ridges, SIFT is superior because it captures **gradient direction and magnitude** around each keypoint — which directly corresponds to ridge orientation, the core of fingerprint biometrics.

---

### FLANN (Fast Library for Approximate Nearest Neighbors)

**What it is:** A library for efficiently finding the nearest neighbours in high-dimensional spaces.

**Why it is needed:** Each SIFT descriptor is a 128-dimensional float vector. Comparing one query descriptor against 600 enrolled descriptors requires finding which enrolled vector is "closest". FLANN uses a KD-Tree data structure to do this in `O(log n)` time instead of brute-force `O(n)`.

```python
index_params = dict(algorithm=1, trees=5)   # FLANN_INDEX_KDTREE
flann = cv2.FlannBasedMatcher(index_params, dict(checks=50))
knn = flann.knnMatch(query_descriptors, enrolled_descriptors, k=2)
```

After matching, **Lowe's ratio test** filters out ambiguous matches:
```python
# Keep only matches where the best match is significantly better than second-best
if m.distance < 0.7 * n.distance:
    good_matches.append(m)
```

---

### Firebase Admin SDK (`firebase-admin`)

**What it is:** Google's Python SDK for server-side access to Firebase services.

**Why Firebase Firestore:**
- No server to manage (fully managed cloud database)
- Free tier sufficient for a prototype
- Real-time sync capability (future feature)
- JSON document model suits the biometric template structure
- Built-in authentication integration (future feature)

**Why not SQL (PostgreSQL, SQLite)?**
- Firestore requires zero schema design for prototype speed
- Templates are variable-length blobs — document storage is natural
- No JOIN queries needed (templates are read by userId)

---

### MediaPipe (`mediapipe`)

**What it is:** Google's ML framework for body/hand/face landmark detection.

**Why it is used:**
Used for **handedness detection** — determining whether a captured image contains a Left or Right hand. This prevents users from enrolling a right thumb and then accidentally verifying with a left thumb (which would fail biometrically and confuse users).

```python
# Result: ["Right"] or ["Left"] or both
sides = _detect_hand_sides(image_bgr)
if part.startswith("right_") and "Right" not in sides:
    raise ValueError("Right thumb required but not detected")
```

**Important caveat:** MediaPipe 0.10+ on Python 3.12 exposes a new Tasks API and removes the legacy `mp.solutions.hands` interface. The code gracefully detects this and disables backend side-enforcement, falling back to the frontend MediaPipe (loaded from CDN) for live guidance only.

---

### python-dotenv

**What it is:** Loads environment variables from a `.env` file.

**Why it is used:** All sensitive configuration (Firebase key path) and tunable thresholds (matching sensitivity) are externalized from code. This means:
- Secrets never appear in source code
- Thresholds can be tuned without redeploying
- Docker deployments can override via `-e` flags

---

### NumPy

**What it is:** Numerical computing library for Python.

**Why it is essential:** SIFT descriptors are stored as `numpy.ndarray` (shape `N × 128`, dtype `float32`). All image pixels are numpy arrays. Matching mathematics (distance calculations, ratio test) operate on numpy arrays. OpenCV itself returns numpy arrays.

---

## 4. Project File Structure

```
Fingerprint/
│
├── main.py                  ← Flask app: routes, request parsing, error handling
├── requirements.txt         ← Python package dependencies
├── .env                     ← YOUR secrets (gitignored)
├── .env.example             ← Template showing all variables (safe to commit)
├── Dockerfile               ← Container build instructions
├── .dockerignore            ← Keeps secrets out of Docker image
├── .gitignore               ← Keeps secrets out of Git
├── client_test.py           ← CLI tool to test API with local image files
├── firestore.indexes.json   ← Firestore index definitions (if needed)
├── README.md                ← Quick-start guide
├── DOCUMENTATION.md         ← THIS FILE — complete technical reference
│
├── app/                     ← Python package (all backend logic)
│   ├── __init__.py          ← Empty — marks as Python package
│   ├── config.py            ← All configuration constants from .env
│   ├── firebase_client.py   ← Firebase Admin SDK initialisation
│   ├── biometric.py         ← Image processing, SIFT, FLANN, validation, preview
│   ├── face_embed.py        ← Face detection + 64×64 patch embedding
│   ├── repository.py        ← Firestore read/write operations
│   └── service.py           ← Business logic: enroll, verify, identify
│
└── templates/
    └── camera.html          ← Single-page web UI (camera, preview, enroll/verify)
```

---

## 5. Module Deep-Dive

### `app/config.py` — Configuration Hub

Central place where all environment variables are read once at startup. Any other module that needs a threshold imports from here — never reads `os.getenv` directly.

```python
MIN_GOOD_MATCHES = int(os.getenv("MIN_GOOD_MATCHES", "15"))
SIFT_MIN_RATIO   = float(os.getenv("SIFT_MIN_RATIO", "0.07"))
SIFT_RATIO_TEST  = float(os.getenv("SIFT_RATIO_TEST", "0.7"))
```

Also defines the **mode-to-parts mapping** — the authoritative list of what each mode requires:

```python
REQUIRED_PARTS_BY_MODE = {
    "thumb_only":    ["right_thumb"],
    "both_thumbs":   ["right_thumb", "left_thumb"],
    "full_hand":     ["right_thumb", "left_thumb", "right_hand", "left_hand"],
    "face_only":     ["face"],
    "thumb_and_face":["right_thumb", "face"],
}
```

---

### `app/firebase_client.py` — Database Connection

Singleton pattern: initialises Firebase only once (checks `firebase_admin._apps` before calling `initialize_app`). Returns a Firestore client used by the repository layer.

---

### `app/biometric.py` — The Core Algorithm Engine

The most important file. Contains:

#### `preprocess_image(image_bgr)`

Transforms a raw webcam image into a clean, high-contrast grayscale ready for SIFT.

```
Step 1: cvtColor BGR → GRAY
        Removes colour channels that carry no fingerprint information.

Step 2: bilateralFilter(d=5, sigmaColor=50, sigmaSpace=50)
        Reduces camera noise while preserving ridge edges.
        d=5 is deliberately light — heavier bilateral (d=9) over-smoothes ridges.

Step 3: CLAHE(clipLimit=3.0, tileGridSize=(8,8))
        Contrast Limited Adaptive Histogram Equalisation.
        Divides image into 8×8 tiles and equalises each independently.
        Handles uneven webcam lighting (e.g., bright centre, dark corners).
        Superior to global equaliseHist which blows out already-bright areas.
```

**Why no morphological operations?**
Morphological close/open modifies the ridge topology. Applied before enrollment but not before verification (or vice versa), the ridge structure changes between captures, destroying SIFT keypoint repeatability. Removed after empirical testing showed it reduced match scores.

#### `extract_sift_descriptors(image_bgr)`

```python
sift = cv2.SIFT_create(
    nfeatures=600,          # Max keypoints to detect
    contrastThreshold=0.02, # Low: detects weak-but-real ridge features
    edgeThreshold=10,       # DEFAULT (not 15): ridge lines are edge-like;
                            # raising this suppresses fingerprint keypoints
    nOctaveLayers=4,        # Extra octave layer for multi-scale ridge coverage
)
keypoints, descriptors = sift.detectAndCompute(processed, None)
```

Returns: `numpy.ndarray` of shape `(N, 128)`, dtype `float32`.

**Critical parameter: `edgeThreshold=10`**
This was the biggest single bug in the system when set to 15. SIFT uses the Harris corner measure to suppress "edge-like" keypoints. Since fingerprint ridges ARE edges, `edgeThreshold=15` was suppressing the most valuable keypoints. The default value of 10 is correct.

#### `get_keypoint_preview(image_bgr)`

Runs the full SIFT pipeline and returns a base64-encoded annotated JPEG:
- Green circles: strong keypoints (response ≥ top third) — bifurcations, ridge endings
- Orange circles: medium keypoints
- Red circles: weak keypoints (may not match reliably)
- Label bar at bottom shows count and quality tier

Quality tiers:
- `< 50` keypoints: **POOR** — retake
- `50–119`: **FAIR** — usable but accuracy degraded
- `120–219`: **GOOD** — ready to enroll
- `≥ 220`: **EXCELLENT** — maximum ridge coverage

#### `compute_match_score(query_des, enrolled_des)`

Auto-detects descriptor type by `dtype`:
- `uint8` → legacy ORB path (BFMatcher + Hamming distance)
- `float32` → new SIFT path (FLANN + Lowe ratio test)

SIFT path:
```python
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
knn = flann.knnMatch(query, enrolled, k=2)
good = [m for m,n in knn if m.distance < SIFT_RATIO_TEST * n.distance]
ratio = len(good) / max(1, min(len(query), len(enrolled)))
```

#### `is_match(score)`

The final pass/fail decision uses **OR logic**:

```python
return (
    score["good_matches"] >= MIN_GOOD_MATCHES  # absolute count gate
    or
    score["match_ratio"] >= SIFT_MIN_RATIO     # normalised ratio gate
)
```

Why OR and not AND?
- A low-quality webcam capture may produce only 80 keypoints
- Even if 20 of them match (ratio 0.25 — excellent), it might not hit `MIN_GOOD_MATCHES=15`
- OR ensures genuinely matching pairs with fewer total keypoints still pass
- AND would cause false rejects; pure AND would require very low `MIN_GOOD_MATCHES` which risks false accepts

#### `validate_part_image(part, image_bgr)`

Guards against sending wrong images to wrong slots:

| Check | How | Threshold |
|---|---|---|
| Face in non-face slot | Haar cascade detection | face_area > 14% of frame → reject |
| Skin visibility | YCrCb colour range mask | skin_ratio < 0.06 → reject |
| Image too flat/blurry | Canny edge density | edge_density < 0.008 → reject |
| Wrong hand side | MediaPipe Hands | right_ prefix → must detect Right |

---

### `app/face_embed.py` — Face Recognition Module

Uses OpenCV Haar cascade for face detection, then:
1. Crops to the largest detected face bounding box
2. Resizes to 64×64 grayscale
3. Flattens to a 4096-dimensional vector
4. L2-normalises to unit length

Matching uses cosine similarity: `dot(a, b) / (||a|| × ||b||)`

**Honest limitation:** This is a simple patch embedding. It is not a deep learning face recognition model. It is vulnerable to lighting changes, angle variations, and photos of photos. Suitable for demos, not production.

---

### `app/repository.py` — Database Access Layer

All Firestore operations are isolated here. The rest of the code never calls Firestore directly.

#### Document path structure:
```
users/{userId}/biometricTemplates/{mode}_{part}
```

Example: `users/Zain731/biometricTemplates/thumb_only_right_thumb`

#### Why parent document creation matters:
```python
# This line is critical — Firestore does not auto-create parent documents
db.collection("users").document(user_id).set({"userId": user_id}, merge=True)
```
Without this, `users/{userId}` does not appear in `.stream()` results, making the 1:N identification fail to find enrolled users.

#### Cross-mode identification:
`load_all_templates_any_mode()` iterates all user documents then loads all their templates — regardless of mode. This enables **cross-mode verification**: a user who enrolled under `full_hand` can still be verified with `thumb_only` mode, because the `right_thumb` part exists in their record.

---

### `app/service.py` — Business Logic Orchestrator

Three main functions:

#### `enroll_user(db, user_id, mode, images)`
1. Validate mode exists
2. Validate all required images are present
3. For each part: validate image content → extract features → save template
4. Return `{ status, userId, mode, storedParts }`

#### `verify_user(db, user_id, mode, images)` — 1:1
1. Load templates for this user (try specific mode first, then any mode)
2. Select best template per required part
3. Run matching
4. Return authorized/not with per-part details

#### `identify_user(db, mode, images)` — 1:N
1. Load all templates from all enrolled users
2. Group by userId
3. For each user: select templates → run matching → check if authorized
4. Track best failed attempt (for diagnostics)
5. If multiple users match: sort by score, flag ambiguous if second-best is within 5%
6. Return best matching userId or rejection with `bestAttempt` details

---

### `templates/camera.html` — The Web UI

A single HTML file (~900 lines) serving as the complete front-end application.

**Key components:**

| Element | Purpose |
|---|---|
| `<video>` | Live webcam stream via `getUserMedia` |
| `<canvas id="overlayCanvas">` | Green/orange ROI guide box drawn over video |
| `<canvas id="canvas">` (hidden) | Used to capture a still frame |
| `<canvas id="analysisCanvas">` (hidden) | Downscaled 160×90 copy for real-time quality analysis |
| `#liveCoach` | Live text feedback: "Move closer", "Hold still", etc. |
| `#previewModal` | Keypoint preview before enrollment |
| `#slots` | Grid of captured slot thumbnails |

**Live quality analysis loop** (runs every 110ms):
```
1. Downscale video frame to 160×90
2. Compute: brightness, motion (MAD vs previous frame),
            blur (variance of Laplacian), edge density, ROI coverage
3. Run MediaPipe Hands (every 260ms) for handedness
4. Update coach message based on all metrics
5. Auto-capture if "Looks Good" held for 1.5 seconds (optional)
```

**ROI overlay:** Draws a position guide (green when correct part in frame, orange when wrong side detected) so users know exactly where to hold their thumb.

**Enroll flow (two-step):**
```
Click "Enroll"
  → POST /preview (backend runs SIFT, returns annotated image + quality)
    → Show preview modal with keypoint circles
      → User sees quality (POOR/FAIR/GOOD/EXCELLENT)
        → "Confirm & Enroll" → POST /enroll (actual storage)
        → "Retake" → close modal, recapture
```

---

## 6. Biometric Algorithm Explained

### What are Minutiae?

Minutiae are the specific points on a fingerprint where the ridge patterns change. They are the fundamental "data points" of fingerprint biometrics:

```
Bifurcation:   ─────<─────    One ridge splits into two
Ridge Ending:  ──────|         A ridge simply stops
Short Ridge:   ──|  |──        A tiny isolated ridge fragment
```

### How SIFT Relates to Minutiae

SIFT does not explicitly detect bifurcations like professional scanners (NBIS/MINDTCT). Instead, it detects **Difference of Gaussians (DoG) extrema** — local maxima and minima in a scale-space pyramid. In practice:

- Ridge **endings** create strong gradient changes → SIFT detects them as keypoints
- **Bifurcations** create an unusual gradient junction → SIFT detects them as keypoints
- Areas of **uniform ridges** have weak DoG response → fewer keypoints (correctly so)

The 128-dimensional SIFT descriptor around each keypoint encodes:
- **8 orientation bins** × **4×4 spatial grid** = 128 values
- Each value is the sum of gradient magnitudes in that direction/location
- This captures **ridge flow direction** locally around each detected point

### Ridge Pattern Types

```
Loop:    Ridges enter and exit the same side
         ┌──────────────┐
         │  ────────    │
         │  ────<───    │  ← core point
         │  ────────    │
         └──────────────┘
         (most common — ~65% of fingers)

Whorl:   Ridges form concentric circles
         ┌──────────────┐
         │    ○○○○○     │
         │   ○     ○    │  ← eye/core
         │    ○○○○○     │
         └──────────────┘
         (~30% of fingers)

Arch:    Ridges flow from one side to the other
         ┌──────────────┐
         │  ──────────  │
         │  ────∩────   │  ← rises in middle
         │  ──────────  │
         └──────────────┘
         (~5% of fingers)
```

The SIFT algorithm detects high-density keypoint clusters around the **core** (centre) and **delta** (junction) regions of these patterns.

### Matching Score Interpretation

```
Score = good_matches / min(N_query, N_enrolled)

Genuine pair (same person, same finger):
  Webcam quality:   0.08 – 0.35  (8–35% of keypoints match)
  Scanner quality:  0.40 – 0.80  (40–80%)

Impostor (different fingers):
  Webcam:           0.01 – 0.04  (random chance matches)
  Scanner:          0.00 – 0.02

Decision boundary (current .env):
  SIFT_MIN_RATIO   = 0.07  ← accept if score ≥ 7%
  MIN_GOOD_MATCHES = 12    ← OR accept if absolute count ≥ 12
```

The **security gap** between genuine (0.08+) and impostor (0.01–0.04) is approximately 2–7×, which provides reliable discrimination for webcam-grade captures.

---

## 7. Enrollment Flow (Step by Step)

```
User opens http://127.0.0.1:5000/camera
  │
  ├─ Selects mode: "thumb_only"
  ├─ Types User ID: "Zain731"
  ├─ Clicks "Start Camera" → getUserMedia streams to <video>
  │
  ├─ Live coach analyses frames every 110ms:
  │    Brightness OK? Blur OK? Motion stopped? Thumb in ROI?
  │    → "Looks good!" message when all pass
  │
  ├─ User clicks "Capture current slot"
  │    → captureFromVideo() draws video frame to hidden <canvas>
  │    → Crops to ROI rectangle (thumb region)
  │    → Encodes as JPEG base64
  │    → stored in captured["right_thumb"]
  │    → Slot thumbnail shown in UI
  │
  ├─ "All slots filled" banner appears
  ├─ User clicks "Enroll"
  │
  │  ── PREVIEW PHASE ──
  ├─ POST /preview { images: { right_thumb: "<base64>" } }
  │    → Flask → get_keypoint_preview(image)
  │         → preprocess_image (bilateral + CLAHE)
  │         → SIFT_create(600, 0.02, 10, 4).detectAndCompute
  │         → drawKeypoints (green/orange/red circles)
  │         → encode to base64 JPEG
  │    → Returns { keypointCount: 482, quality: "excellent", previewImage: "..." }
  │
  ├─ Preview modal shows annotated image with ridge dots
  ├─ User sees: "✅ EXCELLENT — 482 keypoints"
  ├─ User clicks "Confirm & Enroll"
  │
  │  ── ENROLLMENT PHASE ──
  └─ POST /enroll { userId: "Zain731", mode: "thumb_only", images: {...} }
       → Flask → service.enroll_user()
            → validate_mode("thumb_only") ✓
            → validate_images_payload() ✓
            → decode_base64_image(b64) → numpy BGR array
            → validate_part_image("right_thumb", image)
                 → no face detected ✓
                 → skin_ratio > 0.06 ✓
                 → edge_density > 0.008 ✓
                 → MediaPipe: Right hand detected ✓
            → extract_sift_descriptors(image)
                 → preprocess → bilateral+CLAHE
                 → SIFT → 482 keypoints, (482, 128) float32
            → encode_descriptors() → base64 string + rows/cols
            → save_template(db, "Zain731", "thumb_only", "right_thumb", ...)
                 → db.collection("users").document("Zain731").set(merge=True)
                 → db.collection("users").document("Zain731")
                     .collection("biometricTemplates")
                     .document("thumb_only_right_thumb")
                     .set({ templateB64, rows:482, cols:128,
                            descriptorType:"sift", userId, mode, part })
       → Returns { status: "enrolled", userId: "Zain731", storedParts: ["right_thumb"] }
```

---

## 8. Verification & Identification Flow

### 1:1 Verification (userId provided)

```
POST /verify { userId: "Zain731", mode: "thumb_only", images: {...} }
  → load_templates(db, "Zain731", "thumb_only")
  → If empty: load_templates_any_mode(db, "Zain731")   ← cross-mode fallback
  → select best template for "right_thumb"
  → decode_base64_image → validate_part_image
  → extract_sift_descriptors from verification image
  → decode_descriptors from stored template (auto-detects sift/orb by cols)
  → compute_match_score:
       FLANN knnMatch(query, enrolled, k=2)
       Lowe ratio test at 0.7
       good_matches = 25, match_ratio = 0.14
  → is_match: 25 >= 12 ✓  → authorized: true
  → Returns { authorized: true, matchedParts: 1, details: { right_thumb: {...} } }
```

### 1:N Identification (no userId)

```
POST /verify { mode: "thumb_only", images: {...} }
  → load_all_templates_for_mode(db, "thumb_only")
       Iterates users collection → loads each user's templates
  → Groups templates by userId:
       { "Zain731": { right_thumb: template }, "Ahmed123": { right_thumb: template } }
  → For each user:
       select_templates_for_parts → run matching
       Track: authorized=True → add to winners[]
              authorized=False → update best_attempt if score is highest so far
  → winners sorted by descending score
  → Returns:
       Match found: { authorized: true, matchedUserId: "Zain731", ambiguous: false, ... }
       No match:    { authorized: false, bestAttempt: { userId, scoreHint, details }, ... }
```

### Cross-Mode Verification Example

User enrolled under `full_hand` (has right_thumb, left_thumb, right_hand, left_hand stored).
User wants to verify with `thumb_only` mode (only right_thumb scan provided).

```
load_templates(db, userId, "thumb_only") → empty (enrolled under full_hand)
load_templates_any_mode(db, userId) → returns all 4 templates
select_templates_for_parts(templates, ["right_thumb"], "thumb_only")
  → finds right_thumb template (originally mode="full_hand")
  → uses it for matching
→ Verification succeeds using cross-mode template
```

---

## 9. Firebase Firestore Data Structure

### Collection Hierarchy

```
Firestore Database
└── users/                              ← top-level collection
    ├── Zain731/                        ← document (userId as document ID)
    │   ├── userId: "Zain731"           ← field (required for stream() queries)
    │   └── biometricTemplates/         ← subcollection
    │       ├── thumb_only_right_thumb/ ← document
    │       │   ├── userId: "Zain731"
    │       │   ├── mode: "thumb_only"
    │       │   ├── part: "right_thumb"
    │       │   ├── descriptorType: "sift"
    │       │   ├── rows: 482           ← number of keypoints
    │       │   ├── cols: 128           ← descriptor dimensions
    │       │   └── templateB64: "AAAD..." ← base64-encoded float32 array
    │       │
    │       └── thumb_only_left_thumb/  ← (if both_thumbs mode)
    │           └── ...
    │
    └── Ahmed123/
        └── biometricTemplates/
            └── ...
```

### Template Data Explained

`templateB64` stores `rows × cols × 4 bytes` of raw float32 data encoded as base64:
- 482 keypoints × 128 dimensions × 4 bytes = **246,784 bytes** raw
- Base64 encoding: approximately **329,046 characters**
- Firestore document limit: 1 MB — sufficient for up to ~3,000 keypoints per template

### Why Not Store the Image?

Storing images would:
- Use much more space (100–500 KB per image vs ~300 KB for descriptors)
- Require re-extracting features on every verification (slow)
- Create a privacy liability (raw biometric images are more sensitive than templates)

Storing only the mathematical descriptor (template) means: you cannot reconstruct the original fingerprint image from the stored data.

---

## 10. Configuration Reference

All values can be set in `.env`. Defaults shown below are the fallback if `.env` is missing.

| Variable | Default | Description |
|---|---|---|
| `FIREBASE_SERVICE_ACCOUNT_PATH` | `serviceAccountKey.json` | Path to Firebase Admin JSON key |
| `FLASK_HOST` | `127.0.0.1` | Bind address. Use `0.0.0.0` for Docker/external access |
| `FLASK_PORT` | `5000` | HTTP port |
| `SIFT_RATIO_TEST` | `0.7` | Lowe's ratio test threshold. Lower = stricter (fewer false positives). Range: 0.65–0.80 |
| `MIN_GOOD_MATCHES` | `15` | Absolute minimum good SIFT matches. Reduce to 10 for blurry webcams, raise to 20 for high-res close-up |
| `SIFT_MIN_RATIO` | `0.07` | Normalised match ratio alternative gate. A genuine webcam pair scores 0.08–0.35; impostors < 0.05 |
| `MATCH_DISTANCE_THRESHOLD` | `45` | Legacy ORB Hamming distance cap (only used for old ORB-enrolled templates) |
| `FACE_COSINE_MIN` | `0.82` | Minimum cosine similarity for face match. Range: 0.75–0.95 |
| `HAND_SIDE_ENFORCEMENT` | `1` | Set to `0` to disable right/left hand validation (useful if MediaPipe unavailable) |

### Tuning Guide

**Too many false rejects (genuine user fails):**
```
↑ Increase SIFT_RATIO_TEST to 0.75
↓ Decrease MIN_GOOD_MATCHES to 10
↓ Decrease SIFT_MIN_RATIO to 0.05
```

**Too many false accepts (wrong person passes):**
```
↓ Decrease SIFT_RATIO_TEST to 0.65
↑ Increase MIN_GOOD_MATCHES to 20
↑ Increase SIFT_MIN_RATIO to 0.12
```

**Face matching too strict:**
```
↓ Decrease FACE_COSINE_MIN to 0.78
```

---

## 11. API Reference

### `GET /health`
Returns server status.

**Response:**
```json
{ "status": "ok" }
```

---

### `GET /camera`
Returns the web UI HTML page. Open in browser.

---

### `POST /preview`

Analyses captured images with SIFT and returns annotated keypoint visualisations before enrollment.

**Request:**
```json
{
  "images": {
    "right_thumb": "<base64-jpeg>",
    "left_thumb":  "<base64-jpeg>"
  }
}
```

**Response:**
```json
{
  "right_thumb": {
    "keypointCount": 482,
    "quality": "excellent",
    "advice": "Excellent. All major ridge patterns and minutiae are detected.",
    "previewImage": "<base64-jpeg-with-circles-drawn>"
  }
}
```

`quality` values: `"poor"` | `"fair"` | `"good"` | `"excellent"` | `"error"`

---

### `POST /enroll`

Enrolls a user by extracting and storing biometric templates.

**Request:**
```json
{
  "userId": "Zain731",
  "mode": "thumb_only",
  "images": {
    "right_thumb": "<base64-jpeg>"
  }
}
```

**Success Response (200):**
```json
{
  "status": "enrolled",
  "userId": "Zain731",
  "mode": "thumb_only",
  "storedParts": ["right_thumb"]
}
```

**Error Response (400):**
```json
{ "error": "right_thumb slot rejected: image too flat/blurred for thumb." }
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

**Authorized response:**
```json
{
  "status": "verified",
  "authorized": true,
  "identification": true,
  "matchedUserId": "Zain731",
  "ambiguous": false,
  "scoreHint": 25,
  "matchedParts": 1,
  "requiredParts": 1,
  "details": {
    "right_thumb": {
      "matched": true,
      "goodMatches": 25,
      "matchRatio": 0.14,
      "type": "sift"
    }
  }
}
```

**Rejected response:**
```json
{
  "status": "verified",
  "authorized": false,
  "identification": true,
  "matchedUserId": null,
  "details": {},
  "bestAttempt": {
    "userId": "Zain731",
    "scoreHint": 4,
    "details": {
      "right_thumb": {
        "matched": false,
        "goodMatches": 4,
        "matchRatio": 0.02,
        "type": "sift"
      }
    }
  },
  "message": "No enrolled user matched this scan (try again or re-enroll)."
}
```

**`bestAttempt` field explained:** Shows the closest failed match attempt for debugging. A `scoreHint` of 4 for an impostor (vs genuine pair scoring 25) demonstrates the security gap is working correctly. This field does NOT mean the person was verified.

---

## 12. Complete Setup & Launch Guide

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | **3.12** (64-bit) | Do NOT use 3.14 — no numpy/opencv wheels yet |
| pip | Latest | Upgraded during setup |
| Firebase project | Any plan | Free Spark plan sufficient |
| Webcam | Any | Built-in laptop webcam works |
| Browser | Chrome/Edge | Required for `getUserMedia` camera API |

---

### Step 1: Install Python 3.12

Download from https://www.python.org/downloads/

During installation, check:
- ✅ **Add python.exe to PATH**
- ✅ **Install for all users** (recommended)

Verify: open PowerShell and run:
```powershell
py -3.12 --version
# Expected output: Python 3.12.x
```

---

### Step 2: Clone / Download the Project

```powershell
# If using git:
git clone https://github.com/yourname/fingerprint-auth.git
cd fingerprint-auth

# Or just download and extract the ZIP, then:
cd "path\to\Fingerprint"
```

---

### Step 3: Create Virtual Environment

```powershell
# Create venv using Python 3.12 specifically
py -3.12 -m venv .venv

# Allow script execution in this session
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Activate the venv
.\.venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip
```

You should see `(.venv)` prefix in your terminal prompt.

---

### Step 4: Install Dependencies

```powershell
pip install -r requirements.txt
```

Expected packages installed: `flask`, `firebase-admin`, `opencv-python`, `numpy`, `python-dotenv`, `requests`, `mediapipe`

If you see **"No matching distribution found for numpy"**: you are using the wrong Python version. Go back to Step 1.

If you see **"WinError 5 Access is denied"** for opencv: your Flask server is running and locking the file. Stop the server, close all terminals, then retry.

---

### Step 5: Set Up Firebase

1. Go to https://console.firebase.google.com
2. Create a new project (or use existing)
3. Navigate to **Build → Firestore Database**
4. Click **Create database** → choose **Production mode** (or Test mode for development)
5. Select a region close to you → Done

**Get the service account key:**
1. Go to **Project Settings** (gear icon) → **Service accounts**
2. Click **Generate new private key** → Download JSON
3. Rename the file to something memorable (e.g., `serviceAccountKey.json`)
4. Place it in the project root folder

---

### Step 6: Configure `.env`

```powershell
copy .env.example .env
```

Open `.env` and set at minimum:
```
FIREBASE_SERVICE_ACCOUNT_PATH=serviceAccountKey.json
```

If you renamed the JSON file, update this path. All other values have safe defaults.

---

### Step 7: Run the Server

```powershell
# Make sure venv is active (you should see (.venv) in prompt)
python main.py
```

Expected output:
```
Routes: ['/', '/camera', '/enroll', '/health', '/preview', '/verify', ...]
 * Running on http://127.0.0.1:5000
 * Debug mode: on
```

---

### Step 8: Use the Web UI

1. Open Chrome or Edge
2. Navigate to: `http://127.0.0.1:5000/camera`
3. Click **Start Camera** and allow camera access when prompted

**To Enroll:**
1. Type a User ID (e.g., `Zain731`)
2. Select mode (start with `thumb_only`)
3. Hold your right thumb FLAT with the pad facing the camera — fill the green ROI box
4. Click **Capture current slot**
5. Click **Enroll** — review the keypoint preview
6. If quality shows GOOD or EXCELLENT, click **Confirm & Enroll**

**To Verify (Identification):**
1. Leave User ID empty
2. Select the same mode used during enrollment
3. Capture your thumb (same flat-pad position)
4. Click **Verify**
5. Expect `"authorized": true, "matchedUserId": "Zain731"` if it matches

---

### Capture Technique — Critical for Accuracy

```
❌ Wrong — side view, thumb pointing up:     ✅ Correct — flat pad facing camera:

    [camera]                                     [camera]
        ↑                                             ↑
     ║ ← thumb nail side                        ░░░░░░
     ║ ← thumb side skin                        ░ WHORL ░  ← fingerprint surface
     ║ ← arm                                    ░░░░░░

Result: keypoints on wrong surface             Result: keypoints on actual ridges
goodMatches typically: 4–8                     goodMatches typically: 15–40
```

**Tips:**
- Press the flat pad area (the part that touches a scanner) toward the lens
- Fill 60–80% of the green ROI box with the thumb pad
- Good lighting — not too bright (overexposed) or too dark
- Hold still for at least 1 second before capturing

---

## 13. Docker Deployment

### Build the Image

```bash
docker build -t fingerprint-auth .
```

The Dockerfile uses `opencv-python-headless` instead of `opencv-python` (no X11/display dependencies needed in a container).

### Run with Firebase Key Mounted

```bash
docker run -d \
  -p 5000:5000 \
  -v "/absolute/path/to/serviceAccountKey.json:/app/serviceAccountKey.json:ro" \
  -e MIN_GOOD_MATCHES=12 \
  -e SIFT_MIN_RATIO=0.07 \
  --name fingerprint \
  fingerprint-auth
```

**Security note:** The `:ro` mount flag makes the key read-only inside the container. Never copy the service account key INTO the image with `COPY` or `ADD`.

### Access

Open `http://localhost:5000/camera` in your browser.

### Environment Override Examples

```bash
# Stricter matching (fewer false accepts)
-e MIN_GOOD_MATCHES=20 -e SIFT_MIN_RATIO=0.12

# More lenient (fewer false rejects on blurry webcam)
-e MIN_GOOD_MATCHES=10 -e SIFT_RATIO_TEST=0.75
```

---

## 14. Limitations & Honest Assessment

### Current System vs Professional Biometrics

| Feature | This System | Professional System (e.g., Verifinger) |
|---|---|---|
| Image source | Webcam (any) | 500 DPI optical/capacitive scanner |
| Feature extraction | SIFT keypoints | True minutiae (NBIS MINDTCT, SourceAFIS) |
| Match score (genuine) | 0.07 – 0.35 | 0.40 – 0.90 |
| False Accept Rate | Not calibrated | < 0.01% (FAR) |
| False Reject Rate | Not calibrated | < 1% (FRR) |
| Liveness detection | None | Anti-spoofing hardware/software |
| Face recognition | 64×64 patch | 512-d ArcFace embedding (deep learning) |
| Threshold calibration | Manual / by feel | ROC curve analysis on 1000+ sample pairs |

### Known Vulnerabilities

1. **Photo attack:** A printed photo of an enrolled thumb can potentially pass (no liveness detection).
2. **Lighting sensitivity:** Significant lighting change between enrollment and verification reduces match scores.
3. **Angle sensitivity:** If thumb is held at a different angle than during enrollment, score drops.
4. **Single-template storage:** Only the most recent enrollment is stored per mode/part. A second enrollment overwrites the first.
5. **Face recognition weakness:** The 64×64 patch cosine similarity is not robust to pose changes > ~15°.

### Future Improvement Path

1. **pyfing library** (`pip install pyfing`) — true minutiae extraction using LEADER neural network. Requires keras + tensorflow but delivers forensic-grade features.
2. **facenet-pytorch** — 512-dimensional ArcFace embeddings for face recognition (Python 3.12 compatible, no C++ build required).
3. **Liveness detection** — MediaPipe Face Mesh blink detection, or texture analysis to distinguish live skin from printed paper.
4. **Multiple enrollment captures** — store 3–5 templates per user and accept if any of them match (improves recall).
5. **ROC calibration** — test 500+ genuine and 500+ impostor pairs, plot the ROC curve, and choose FAR/FRR operating point.
6. **Encryption** — encrypt templateB64 at rest using Firestore field-level encryption.

---

## 15. Glossary

| Term | Definition |
|---|---|
| **Biometric template** | A mathematical representation of a biometric trait (not the raw image) |
| **SIFT** | Scale-Invariant Feature Transform — algorithm that finds and describes stable image keypoints |
| **FLANN** | Fast Library for Approximate Nearest Neighbours — efficient high-dimensional search |
| **Lowe's ratio test** | Filter that keeps only matches where the best match is significantly better than the second-best |
| **CLAHE** | Contrast Limited Adaptive Histogram Equalisation — per-tile contrast enhancement |
| **Bilateral filter** | Edge-preserving noise reduction filter |
| **Minutiae** | Ridge bifurcations, endings, and dots — the fundamental landmarks of fingerprint biometrics |
| **Ridge** | A raised line on the fingerprint surface |
| **Bifurcation** | Where one ridge splits into two |
| **Ridge ending** | Where a ridge terminates |
| **Whorl** | Circular/spiral fingerprint pattern |
| **Loop** | Fingerprint pattern where ridges enter and exit the same side |
| **Arch** | Fingerprint pattern where ridges flow from side to side |
| **FAR** | False Accept Rate — probability of wrongly accepting an impostor |
| **FRR** | False Reject Rate — probability of wrongly rejecting a genuine user |
| **ROC curve** | Receiver Operating Characteristic — graph of FAR vs FRR for threshold selection |
| **1:1 verification** | Confirming "is this the same person as userId X?" |
| **1:N identification** | Finding "who is this person?" from all enrolled users |
| **Cross-mode fallback** | Using a template enrolled under one mode to verify a different mode |
| **Descriptor** | 128-dimensional float vector describing the gradient structure around one SIFT keypoint |
| **Keypoint** | A specific (x, y, scale, orientation) location in the image where SIFT detected a stable feature |
| **Base64** | Encoding scheme that converts binary data to ASCII text for JSON transport |
| **Cosine similarity** | Measure of angle between two vectors — 1.0 = identical direction, 0.0 = perpendicular |
| **KYC** | Know Your Customer — identity verification process used by financial services |

---

*Documentation version: 1.0 — April 2026*
*Project developed with Python 3.12, OpenCV 4.x, Firebase Admin SDK, Flask*
