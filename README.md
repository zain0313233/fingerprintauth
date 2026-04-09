# Fingerprint Mini Project (Python + Firebase + OpenCV)

This project provides a starter backend for biometric enrollment and verification with three modes:

- `thumb_only`
- `both_thumbs`
- `full_hand`

It uses:
- Flask API
- Firebase Firestore for template storage
- OpenCV ORB descriptors for feature extraction and matching

## 1) Setup

**Python version:** Use **3.12 or 3.13** (64-bit). On Windows, **Python 3.14** often cannot install `numpy` / `opencv-python` yet because wheels are not published for that version.

1. Create virtual environment and install dependencies:

```powershell
# If you have Python 3.12 installed (recommended):
py -3.12 -m venv .venv

# Otherwise (only if your default python is 3.12/3.13):
python -m venv .venv

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `pip install` fails with **No matching distribution found for numpy**, install [Python 3.12](https://www.python.org/downloads/) from python.org (check “Add python.exe to PATH”), then recreate the venv with `py -3.12 -m venv .venv` after removing the old `.venv` folder.

2. Create `.env` file from template:

```powershell
copy .env.example .env
```

3. Put your Firebase service account JSON in project root (default name: `serviceAccountKey.json`) or change `FIREBASE_SERVICE_ACCOUNT_PATH` in `.env`.

## 2) Run API

```powershell
python main.py
```

Server endpoints:
- `GET /health`
- `GET /camera` — **camera test page** (capture from webcam/phone browser)
- `POST /enroll`
- `POST /verify`

### Test with your device camera

1. Start the server: `python main.py`
2. Open in the browser: **http://127.0.0.1:5000/camera** (or `http://localhost:5000/camera`)
3. Allow camera access, choose mode, tap **Start camera**
4. **Enroll:** enter **User ID**, capture slots, then **Enroll**. **Verify:** leave User ID empty, capture the same mode, then **Verify** — the server searches enrolled users and returns `matchedUserId` if a scan matches.

**Phone on Wi‑Fi:** Browsers often block camera on plain `http://` except for `localhost`. Testing on the same PC browser is easiest. For phone access you usually need HTTPS or a tunnel (e.g. ngrok) — not required for local laptop webcam tests.

## 3) Quick client test script

Use `client_test.py` to call your running API with local image files.

Install dependencies first:

```powershell
pip install -r requirements.txt
```

### Enroll example (`both_thumbs`)

```powershell
python client_test.py --action enroll --mode both_thumbs --user-id u_123 ^
  --part right_thumb=.\samples\right_thumb.jpg ^
  --part left_thumb=.\samples\left_thumb.jpg
```

### Verify example (`both_thumbs`)

```powershell
python client_test.py --action verify --mode both_thumbs --user-id u_123 ^
  --part right_thumb=.\samples\right_thumb_verify.jpg ^
  --part left_thumb=.\samples\left_thumb_verify.jpg
```

For `thumb_only`, provide only `right_thumb`.
For `full_hand`, provide all:
- `right_thumb`
- `left_thumb`
- `right_hand`
- `left_hand`

## 4) Request format

### Enroll

`POST /enroll`

```json
{
  "userId": "u_123",
  "mode": "both_thumbs",
  "images": {
    "right_thumb": "<base64_image>",
    "left_thumb": "<base64_image>"
  }
}
```

### Verify

`POST /verify`

With **`userId`**: 1:1 check against that user only.

Without **`userId`**: 1:N **identify** — compares the scan to everyone enrolled in that `mode` and returns `matchedUserId` when all required parts pass (uses a Firestore **collection group** query on `biometricTemplates`).

**Identify without User ID** loads templates by listing the `users` collection and reading each user’s `biometricTemplates` subcollection — **no collection-group index** is required. (Older versions used a collection-group query; if you still see that error, pull the latest code or create the index from the link in the error.)

```json
{
  "mode": "both_thumbs",
  "images": {
    "right_thumb": "<base64_image>",
    "left_thumb": "<base64_image>"
  }
}
```

Optional: include `"userId": "u_123"` to verify only that account.

Verification uses **part-based cross-mode fallback**:
- If you verify `thumb_only`, the app can use `right_thumb` enrolled from `thumb_only`, `both_thumbs`, or `full_hand`.
- If a required part is missing across all enrolled modes, verify returns a clear missing-part error.

## 5) Mode requirements

- `thumb_only`: `right_thumb` (ORB / keypoint-style match)
- `both_thumbs`: `right_thumb`, `left_thumb`
- `full_hand`: `right_thumb`, `left_thumb`, `right_hand`, `left_hand`
- `face_only`: `face` (OpenCV **Haar** face detect + **64×64** normalized patch, cosine match; **no liveness**, weaker than deep models)
- `thumb_and_face`: `right_thumb`, `face` (thumb ORB + face patch)

Face uses only **OpenCV** (already in `requirements.txt`). Tune `FACE_COSINE_MIN` in `.env` (default **`0.82`**; raise if you get false accepts, lower if legitimate matches fail).

Right/left enforcement for hand/thumb slots uses **MediaPipe Hands**:
- `right_thumb`, `right_hand` -> must detect **Right** hand
- `left_thumb`, `left_hand` -> must detect **Left** hand

Toggle with `.env`:
- `HAND_SIDE_ENFORCEMENT=1` (default on)
- set `0` to disable strict side checks

## 6) Notes

- This is an educational prototype, not production-grade biometric security.
- Tune matching thresholds in `.env` for your sample quality (`MATCH_*` for thumb/hand, `FACE_COSINE_MIN` for face).
- Consider encryption, liveness detection, and stronger models for real-world usage.
