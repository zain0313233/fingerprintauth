from pathlib import Path

from flask import Flask, jsonify, redirect, render_template, request

from app.config import FLASK_HOST, FLASK_PORT
from app.firebase_client import initialize_firebase
from app.biometric import decode_base64_image
from app.minutiae import get_minutiae_preview
from app.service import enroll_user, identify_user, verify_user

# Resolve templates next to this file (works even if cwd is not the project folder).
_BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(_BASE_DIR / "templates"))
db = initialize_firebase()


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/")
def root():
    return redirect("/camera")


@app.route("/camera", methods=["GET"], strict_slashes=False)
def camera_page():
    """Web UI: device camera capture for enroll/verify (use http://127.0.0.1:5000/camera)."""
    return render_template("camera.html")


@app.post("/preview")
def preview():
    """Return minutiae preview for each slot image before enrolling.

    Request  { images: { right_thumb: "<b64>", ... } }
    Response { right_thumb: { keypointCount, quality, advice, previewImage }, ... }
    keypointCount holds the genuine minutiae count (name kept for UI compatibility).
    """
    payload = request.get_json(silent=True) or {}
    images = payload.get("images", {})
    results = {}
    for part, img_b64 in images.items():
        try:
            image = decode_base64_image(img_b64)
            results[part] = get_minutiae_preview(image)
        except Exception as exc:
            results[part] = {
                "keypointCount": 0,
                "quality": "error",
                "advice": str(exc),
                "previewImage": None,
            }
    return jsonify(results)


@app.post("/enroll")
def enroll():
    import traceback
    payload = request.get_json(silent=True) or {}
    user_id = payload.get("userId")
    mode    = payload.get("mode")
    images  = payload.get("images", {})

    # Collect optional profile fields — only store non-empty values.
    profile = {k: payload.get(k) for k in ("name", "email", "phone", "age", "gender")}
    profile = {k: v for k, v in profile.items() if v not in (None, "")}

    if not user_id or not mode:
        return jsonify({"error": "userId and mode are required"}), 400

    try:
        result = enroll_user(db, user_id=user_id, mode=mode, images=images,
                             profile=profile or None)
        return jsonify(result), 200
    except ValueError as exc:
        app.logger.error("ENROLL ValueError:\n%s", traceback.format_exc())
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.error("ENROLL Exception:\n%s", traceback.format_exc())
        return jsonify({"error": f"Internal error: {exc}"}), 500


@app.post("/verify")
def verify():
    import traceback
    payload = request.get_json(silent=True) or {}
    user_id = payload.get("userId")
    if isinstance(user_id, str):
        user_id = user_id.strip() or None
    mode = payload.get("mode")
    images = payload.get("images", {})

    if not mode:
        return jsonify({"error": "mode is required"}), 400

    try:
        if user_id:
            result = verify_user(db, user_id=user_id, mode=mode, images=images)
        else:
            result = identify_user(db, mode=mode, images=images)

        # Attach minutiae previews — best-effort; a preview failure never
        # blocks or alters the verification decision.
        previews = {}
        for part, img_b64 in images.items():
            try:
                image = decode_base64_image(img_b64)
                previews[part] = get_minutiae_preview(image)
            except Exception:
                previews[part] = {
                    "previewImage":  None,
                    "keypointCount": 0,
                    "quality":       "error",
                    "advice":        "Preview unavailable.",
                }
        result["previews"] = previews

        return jsonify(result), 200
    except ValueError as exc:
        app.logger.error("VERIFY ValueError:\n%s", traceback.format_exc())
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.error("VERIFY Exception:\n%s", traceback.format_exc())
        return jsonify({"error": f"Internal error: {exc}"}), 500


if __name__ == "__main__":
    print("Routes:", [str(r) for r in app.url_map.iter_rules()])
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=True)
