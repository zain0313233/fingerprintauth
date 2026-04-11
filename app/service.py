from typing import Dict, List, Tuple

from app.biometric import (
    _extract_orb_descriptors_legacy,
    compute_match_score,
    decode_base64_image,
    decode_descriptors,
    encode_descriptors,
    extract_sift_descriptors,
    is_match,
    validate_part_image,
    validate_images_payload,
)
from app.config import FACE_COSINE_MIN, GABOR_COSINE_MIN, REQUIRED_PARTS_BY_MODE
from app.minutiae import (
    decode_minutiae,
    encode_minutiae,
    extract_minutiae,
    match_minutiae,
)
from app.ridgeprint import (
    decode_ridgeprint,
    encode_ridgeprint,
    extract_ridgeprint,
    ridgeprint_cosine,
)
from app.repository import (
    load_all_templates_any_mode,
    load_all_templates_for_mode,
    load_templates,
    load_templates_any_mode,
    load_user_profile,
    save_template,
    save_user_profile,
)


def _descriptor_type(enrolled: dict, part: str) -> str:
    dt = enrolled.get("descriptorType")
    if dt in ("orb", "sift", "face", "gabor", "minutiae"):
        return dt
    # Legacy records without descriptorType: face part → face, hand/thumb → orb.
    return "face" if part == "face" else "orb"


def validate_mode(mode: str) -> None:
    if mode not in REQUIRED_PARTS_BY_MODE:
        raise ValueError(
            f"Invalid mode '{mode}'. Allowed: {', '.join(REQUIRED_PARTS_BY_MODE.keys())}"
        )


def _select_templates_for_parts(
    templates: List[Dict], required_parts: List[str], preferred_mode: str
) -> Dict[str, Dict]:
    """Pick one template per required part, preferring the requested mode."""
    selected: Dict[str, Dict] = {}
    for part in required_parts:
        candidates = [t for t in templates if t.get("part") == part]
        if not candidates:
            continue
        preferred = [t for t in candidates if t.get("mode") == preferred_mode]
        selected[part] = preferred[0] if preferred else candidates[0]
    return selected


def _verify_images_against_templates(
    template_by_part: Dict[str, Dict],
    required_parts: List[str],
    images: Dict[str, str],
) -> Tuple[bool, Dict, int]:
    """Returns (all_parts_match, per_part_details, sum_good_matches)."""
    match_details = {}
    matched_parts = 0
    total_good = 0

    for part in required_parts:
        image = decode_base64_image(images[part])
        validate_part_image(part, image)
        enrolled = template_by_part[part]
        dt = _descriptor_type(enrolled, part)

        if dt == "face":
            from app.face_embed import (
                decode_face_embedding,
                extract_face_embedding,
                face_cosine_similarity,
            )

            q_emb = extract_face_embedding(image)
            dim = int(enrolled["rows"])
            st_emb = decode_face_embedding(enrolled["templateB64"], dim)
            sim = face_cosine_similarity(q_emb, st_emb)
            part_match = sim >= FACE_COSINE_MIN
            score_equiv = int(max(0.0, min(1.0, sim)) * 1000)
            if part_match:
                matched_parts += 1
            total_good += score_equiv
            match_details[part] = {
                "matched": part_match,
                "goodMatches": score_equiv,
                "matchRatio": round(sim, 4),
                "similarity": round(sim, 4),
                "type": "face",
            }
        elif dt == "minutiae":
            # ── Phase 3: True minutiae matching (RANSAC rigid alignment) ─────
            q_min = extract_minutiae(image)
            e_min = decode_minutiae(enrolled["templateB64"], int(enrolled["rows"]), int(enrolled["cols"]))
            result = match_minutiae(q_min, e_min)
            part_match = result["matched"]
            if part_match:
                matched_parts += 1
            total_good += result["goodMatches"]
            match_details[part] = {**result}

        elif dt == "gabor":
            # ── Phase 2: RidgePrint Gabor descriptor ─────────────────────────
            # Fixed 512-dim unit vector; matching is a single dot product.
            q_vec = extract_ridgeprint(image)
            s_vec = decode_ridgeprint(enrolled["templateB64"], int(enrolled["cols"]))
            sim   = ridgeprint_cosine(q_vec, s_vec)
            part_match = sim >= GABOR_COSINE_MIN
            score_equiv = int(max(0.0, min(1.0, sim)) * 1000)
            if part_match:
                matched_parts += 1
            total_good += score_equiv
            match_details[part] = {
                "matched":    part_match,
                "goodMatches": score_equiv,         # cosine × 1000 for UI consistency
                "matchRatio":  round(sim, 4),
                "similarity":  round(sim, 4),
                "threshold":   GABOR_COSINE_MIN,
                "type":        "gabor",
            }

        else:
            # ── Legacy: SIFT (cols=128) or ORB (cols=32) ─────────────────────
            # Use the extractor that matches the enrolled descriptor type so that
            # legacy ORB templates (cols=32, uint8) and new SIFT templates (cols=128,
            # float32) can both be verified without forcing re-enrollment.
            if dt == "orb":
                query_des = _extract_orb_descriptors_legacy(image)
            else:
                query_des = extract_sift_descriptors(image)
            enrolled_des = decode_descriptors(
                enrolled["templateB64"], enrolled["rows"], enrolled["cols"]
            )
            score = compute_match_score(query_des, enrolled_des)
            part_match = is_match(score)
            if part_match:
                matched_parts += 1
            total_good += score["good_matches"]
            match_details[part] = {
                "matched": part_match,
                "goodMatches": score["good_matches"],
                "matchRatio": round(score["match_ratio"], 4),
                "type": dt,
            }

    authorized = matched_parts == len(required_parts)
    return authorized, match_details, total_good


def enroll_user(db, user_id: str, mode: str, images: Dict[str, str], profile: Dict = None) -> Dict:
    validate_mode(mode)
    required_parts = REQUIRED_PARTS_BY_MODE[mode]
    validate_images_payload(images, required_parts)

    if profile:
        save_user_profile(db, user_id, profile)

    stored_parts = []
    for part in required_parts:
        image = decode_base64_image(images[part])
        validate_part_image(part, image)
        if part == "face":
            from app.face_embed import encode_face_embedding, extract_face_embedding

            emb = extract_face_embedding(image)
            descriptor_b64, rows, cols = encode_face_embedding(emb)
            save_template(
                db, user_id, mode, part, descriptor_b64, rows, cols, descriptor_type="face"
            )
        else:
            # Phase 3: True minutiae template for all new enrollments.
            # Old gabor/sift/orb templates remain verifiable via their legacy paths.
            minutiae = extract_minutiae(image)
            descriptor_b64, rows, cols = encode_minutiae(minutiae)
            save_template(
                db, user_id, mode, part, descriptor_b64, rows, cols, descriptor_type="minutiae"
            )
        stored_parts.append(part)

    return {
        "status": "enrolled",
        "userId": user_id,
        "mode": mode,
        "storedParts": stored_parts,
    }


def verify_user(db, user_id: str, mode: str, images: Dict[str, str]) -> Dict:
    """1:1 verify with cross-mode fallback by part."""
    validate_mode(mode)
    required_parts = REQUIRED_PARTS_BY_MODE[mode]
    validate_images_payload(images, required_parts)

    templates = load_templates(db, user_id, mode)
    if not templates:
        templates = load_templates_any_mode(db, user_id)
    if not templates:
        raise ValueError("No enrolled templates found for this user.")

    template_by_part = _select_templates_for_parts(templates, required_parts, mode)
    for part in required_parts:
        if part not in template_by_part:
            raise ValueError(
                f"Missing enrolled template for part '{part}'. Enroll a mode that contains this part."
            )

    authorized, match_details, _ = _verify_images_against_templates(
        template_by_part, required_parts, images
    )
    matched_parts = sum(1 for p in required_parts if match_details[p]["matched"])
    profile = load_user_profile(db, user_id)
    return {
        "status":         "verified",
        "userId":         user_id,
        "mode":           mode,
        "authorized":     authorized,
        "identification": False,
        "matchedParts":   matched_parts,
        "requiredParts":  len(required_parts),
        "details":        match_details,
        "profile":        profile,
    }


def identify_user(db, mode: str, images: Dict[str, str]) -> Dict:
    """1:N identify: no userId — find which enrolled user matches this scan.

    Cross-mode fallback by part is allowed (e.g., thumb_only verify can use right_thumb
    originally enrolled via full_hand).
    """
    validate_mode(mode)
    required_parts = REQUIRED_PARTS_BY_MODE[mode]
    validate_images_payload(images, required_parts)

    all_rows = load_all_templates_for_mode(db, mode)
    if not all_rows:
        all_rows = load_all_templates_any_mode(db)
    if not all_rows:
        return {
            "status": "verified",
            "mode": mode,
            "authorized": False,
            "identification": True,
            "matchedUserId": None,
            "matchedParts": 0,
            "requiredParts": len(required_parts),
            "details": {},
            "message": "No templates enrolled for this mode yet.",
        }

    by_user: Dict[str, Dict[str, Dict]] = {}
    for row in all_rows:
        uid = row.get("userId")
        part = row.get("part")
        if not uid or not part:
            continue
        by_user.setdefault(uid, {}).setdefault(part, row)

    winners: List[Tuple[str, int, Dict]] = []
    best_attempt: Dict = {}
    best_attempt_score: int = -1

    for uid, parts_map in by_user.items():
        selected = _select_templates_for_parts(list(parts_map.values()), required_parts, mode)
        if not all(p in selected for p in required_parts):
            continue
        authorized, details, total_good = _verify_images_against_templates(
            selected, required_parts, images
        )
        if authorized:
            winners.append((uid, total_good, details))
        elif total_good > best_attempt_score:
            best_attempt_score = total_good
            best_attempt = {"userId": uid, "scoreHint": total_good, "details": details}

    if not winners:
        return {
            "status": "verified",
            "mode": mode,
            "authorized": False,
            "identification": True,
            "matchedUserId": None,
            "matchedParts": 0,
            "requiredParts": len(required_parts),
            "details": {},
            "bestAttempt": best_attempt,
            "message": "No enrolled user matched this scan (try again or re-enroll).",
        }

    winners.sort(key=lambda x: -x[1])
    best_uid, best_score, best_details = winners[0]
    ambiguous = len(winners) > 1 and winners[1][1] >= best_score * 0.95
    matched_parts = sum(1 for p in required_parts if best_details[p]["matched"])
    profile = load_user_profile(db, best_uid)

    return {
        "status":         "verified",
        "mode":           mode,
        "authorized":     True,
        "identification": True,
        "matchedUserId":  best_uid,
        "ambiguous":      ambiguous,
        "scoreHint":      best_score,
        "matchedParts":   matched_parts,
        "requiredParts":  len(required_parts),
        "details":        best_details,
        "profile":        profile,
        "message": (
            "Matched enrolled user."
            + (" Multiple users were close — treat as low confidence." if ambiguous else "")
        ),
    }
