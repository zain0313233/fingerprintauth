from typing import Dict, List

from google.cloud.firestore_v1.base_query import FieldFilter


_PROFILE_FIELDS = ("name", "email", "phone", "age", "gender")


def save_user_profile(db, user_id: str, profile: Dict) -> None:
    """Merge name/email/phone/age/gender into the users/{userId} document.

    Called during enrollment.  Uses merge=True so existing biometric metadata
    (userId field written by save_template) is never overwritten.
    Unknown keys are silently ignored — only whitelisted fields are stored.
    """
    clean = {k: v for k, v in profile.items() if k in _PROFILE_FIELDS and v not in (None, "")}
    if clean:
        db.collection("users").document(user_id).set(clean, merge=True)


def load_user_profile(db, user_id: str) -> Dict:
    """Return profile fields for a user, or an empty dict if not found."""
    doc = db.collection("users").document(user_id).get()
    if not doc.exists:
        return {}
    data = doc.to_dict() or {}
    return {k: data[k] for k in _PROFILE_FIELDS if k in data}


def save_template(
    db,
    user_id: str,
    mode: str,
    part: str,
    descriptor_b64: str,
    rows: int,
    cols: int,
    descriptor_type: str = "orb",
) -> None:
    # Parent doc must exist or Firestore will not return this user from
    # collection("users").stream() — identify-without-id would see no templates.
    db.collection("users").document(user_id).set({"userId": user_id}, merge=True)

    payload = {
        "userId": user_id,
        "mode": mode,
        "part": part,
        "templateB64": descriptor_b64,
        "rows": rows,
        "cols": cols,
        "descriptorType": descriptor_type,
    }
    db.collection("users").document(user_id).collection("biometricTemplates").document(
        f"{mode}_{part}"
    ).set(payload)


def load_templates(db, user_id: str, mode: str) -> List[Dict]:
    ref = db.collection("users").document(user_id).collection("biometricTemplates")
    query = ref.where(filter=FieldFilter("mode", "==", mode))
    docs = query.stream()
    return [doc.to_dict() for doc in docs]


def load_templates_any_mode(db, user_id: str) -> List[Dict]:
    ref = db.collection("users").document(user_id).collection("biometricTemplates")
    docs = ref.stream()
    return [doc.to_dict() for doc in docs]


def load_all_templates_for_mode(db, mode: str) -> List[Dict]:
    """All biometricTemplates (any user) for this mode — used for verify-without-userId.

    Implemented by listing `users` and querying each user's subcollection, so you do **not**
    need a Firestore collection-group index on `biometricTemplates` + `mode`.
    """
    results: List[Dict] = []
    for user_doc in db.collection("users").stream():
        uid = user_doc.id
        results.extend(load_templates(db, uid, mode))
    return results


def load_all_templates_any_mode(db) -> List[Dict]:
    results: List[Dict] = []
    for user_doc in db.collection("users").stream():
        uid = user_doc.id
        results.extend(load_templates_any_mode(db, uid))
    return results
