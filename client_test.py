import argparse
import base64
import json
from pathlib import Path
from typing import Dict

import requests

MODE_PARTS = {
    "thumb_only": ["right_thumb"],
    "both_thumbs": ["right_thumb", "left_thumb"],
    "full_hand": ["right_thumb", "left_thumb", "right_hand", "left_hand"],
    "face_only": ["face"],
    "thumb_and_face": ["right_thumb", "face"],
}


def image_to_base64(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def build_images_payload(mode: str, image_map: Dict[str, str]) -> Dict[str, str]:
    required_parts = MODE_PARTS[mode]
    missing = [part for part in required_parts if part not in image_map]
    if missing:
        raise ValueError(
            f"Missing image mappings for mode '{mode}': {', '.join(missing)}"
        )

    images = {}
    for part in required_parts:
        images[part] = image_to_base64(Path(image_map[part]))
    return images


def parse_part_args(raw_parts: list[str]) -> Dict[str, str]:
    result = {}
    for item in raw_parts:
        if "=" not in item:
            raise ValueError(f"Invalid --part format '{item}'. Use part=path")
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise ValueError(f"Invalid --part format '{item}'. Use part=path")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Send enroll/verify requests with local image files."
    )
    parser.add_argument(
        "--action",
        required=True,
        choices=["enroll", "verify"],
        help="API action to call.",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "thumb_only",
            "both_thumbs",
            "full_hand",
            "face_only",
            "thumb_and_face",
        ],
        help="Biometric mode.",
    )
    parser.add_argument(
        "--user-id",
        default="",
        help="User ID (required for enroll; omit for verify = identify by scan).",
    )
    parser.add_argument(
        "--api-base",
        default="http://127.0.0.1:5000",
        help="Base URL of running API.",
    )
    parser.add_argument(
        "--part",
        action="append",
        default=[],
        help=(
            "Image mapping in form part=path. Repeat for each part. "
            "Example: --part right_thumb=./samples/r.jpg"
        ),
    )

    args = parser.parse_args()

    if args.action == "enroll" and not (args.user_id or "").strip():
        print("Input error: --user-id is required for enroll.")
        return

    try:
        part_map = parse_part_args(args.part)
        images = build_images_payload(args.mode, part_map)
    except Exception as exc:
        print(f"Input error: {exc}")
        return

    payload = {"mode": args.mode, "images": images}
    uid = (args.user_id or "").strip()
    if uid:
        payload["userId"] = uid
    url = f"{args.api_base.rstrip('/')}/{args.action}"

    try:
        response = requests.post(url, json=payload, timeout=60)
        print(f"HTTP {response.status_code}")
        try:
            print(json.dumps(response.json(), indent=2))
        except Exception:
            print(response.text)
    except requests.RequestException as exc:
        print(f"Request failed: {exc}")


if __name__ == "__main__":
    main()
