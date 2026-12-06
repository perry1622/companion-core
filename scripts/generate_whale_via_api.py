#!/usr/bin/env python3
"""Generate 5-emotion x 6-frame chibi pixel whale sprite sheets via gpt-image-2.6-sunburst.

Supports both /images/edits (with reference image + native transparent background)
and /images/generations fallback, with concurrent generation across all 5 emotions.

Credential resolution order:
1. Environment variables: IMAGE_GEN_API_KEY + IMAGE_GEN_BASE_URL
2. Local ~/.codex/auth.json + ~/.codex/config.toml (base_url, experimental_bearer_token)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import tomllib
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "gpt-image-2.6-sunburst"

EMOTION_PROMPTS: dict[str, str] = {
    "calm": (
        "A 2D pixel-art game sprite sheet of the EXACT same cute chubby blue baby whale mascot from the first reference image, "
        "showing a smooth 6-frame CALM FLOATING & BREATHING loop animation. "
        "Strictly arranged in 3 columns by 2 rows (top row frames 1-3 left-to-right, bottom row frames 4-6 left-to-right) "
        "with generous empty transparent padding around every single sprite so sprites never touch. "
        "ALL 6 FRAMES MUST FACE LEFT (head on left, forked tail on right) with identical character scale and centered anchor! "
        "Frame 1: relaxed floating, sparkling open eyes, neutral tail; "
        "Frame 2: gentle inhale slightly puffed up, tail tips slightly upward; "
        "Frame 3: peaceful half-blink eyes softly closing, floating slightly higher; "
        "Frame 4: gentle happy closed curved eyes smiling peacefully at peak float; "
        "Frame 5: eyes half-opening again descending softly; "
        "Frame 6: returning smoothly to relaxed floating ready to loop to Frame 1. "
        "Keep exact periwinkle-cobalt blue back, creamy white belly, rosy pink blush cheeks, crisp dark-navy pixel outline. "
        "100% transparent background, NO grid lines, NO borders, NO boxes, NO numbers, NO text, NO floor shadows."
    ),
    "joy": (
        "A 2D pixel-art game sprite sheet of the EXACT same cute chubby blue baby whale mascot from the first reference image, "
        "showing a smooth 6-frame JOYFUL BOUNCING & CELEBRATING loop animation. "
        "Strictly arranged in 3 columns by 2 rows (top row frames 1-3, bottom row frames 4-6) "
        "with generous empty transparent padding around every sprite so sprites never touch. "
        "ALL 6 FRAMES MUST FACE LEFT (head on left, forked tail on right) with identical character scale! "
        "Frame 1: slight happy crouch squash preparing to hop with cheerful ':3' smile; "
        "Frame 2: springing upward with happy curved ^_^ eyes and flippers lifting up; "
        "Frame 3: peak joyful jump with big happy open laughing mouth, flippers raised high, tail flicked up, bright golden yellow pixel sparkles popping above; "
        "Frame 4: floating happily at high bounce with twinkling golden sparkles and tail wagging; "
        "Frame 5: descending playfully with beaming ^_^ eyes and small fading sparkles; "
        "Frame 6: soft bouncy landing squash ready to loop smoothly to Frame 1. "
        "Keep exact periwinkle-cobalt blue body, creamy white belly, rosy pink blush cheeks, crisp dark-navy pixel outline. "
        "100% transparent background, NO grid lines, NO borders, NO boxes, NO numbers, NO text, NO floor shadows."
    ),
    "warm": (
        "A 2D pixel-art game sprite sheet of the EXACT same cute chubby blue baby whale mascot from the first reference image, "
        "showing a smooth 6-frame WARM AFFECTIONATE HUGGING HEART loop animation. "
        "Strictly arranged in 3 columns by 2 rows (top row frames 1-3, bottom row frames 4-6) "
        "with generous empty transparent padding around every sprite so sprites never touch. "
        "ALL 6 FRAMES MUST FACE LEFT (head on left, forked tail on right) with identical character scale! "
        "Frame 1: gently cuddling a soft rosy-pink pixel heart against its belly with sweet blushing smile; "
        "Frame 2: squeezing the pink heart slightly closer with happy eyes and warm glowing rosy cheeks; "
        "Frame 3: hugging the pink heart affectionately while a tiny floating pink pixel heart rises up above; "
        "Frame 4: softly swaying with happy curved ^_^ eyes as the floating pink heart drifts slightly higher; "
        "Frame 5: gentle cozy hug with peaceful closed smiling eyes as the small floating heart pops into tiny pink sparkles; "
        "Frame 6: relaxing smoothly back into the cozy heart hug ready to loop to Frame 1. "
        "Keep exact periwinkle-cobalt blue body, creamy white belly, rosy pink blush cheeks, crisp dark-navy pixel outline. "
        "100% transparent background, NO grid lines, NO borders, NO boxes, NO numbers, NO text, NO floor shadows."
    ),
    "sad": (
        "A 2D pixel-art game sprite sheet of the EXACT same cute chubby blue baby whale mascot from the first reference image, "
        "showing a smooth 6-frame SAD & CARING DROOPY RAIN loop animation. "
        "Strictly arranged in 3 columns by 2 rows (top row frames 1-3, bottom row frames 4-6) "
        "with generous empty transparent padding around every sprite so sprites never touch. "
        "ALL 6 FRAMES MUST FACE LEFT (head on left, forked tail on right) with identical character scale! "
        "Frame 1: resting low with downturned teary sad eyes and droopy tail, 2 tiny soft sky-blue pixel rain droplets high above; "
        "Frame 2: sighing gently downward, droplets falling slightly lower; "
        "Frame 3: curling gently with closed sad curved eyes and watery tear glint, droplets mid-fall; "
        "Frame 4: softly trembling low with tiny pout frown and watery eyes, droplets near the whale; "
        "Frame 5: gentle soft sigh lifting slightly as droplets fade near bottom and new high droplets start; "
        "Frame 6: returning smoothly to frame 1 gentle droopy posture ready to loop. "
        "Keep exact periwinkle-cobalt blue body, creamy white belly, soft pink cheeks, crisp dark-navy pixel outline. "
        "100% transparent background, NO grid lines, NO borders, NO boxes, NO numbers, NO text, NO floor shadows."
    ),
    "angry": (
        "A 2D pixel-art game sprite sheet of the EXACT same cute chubby blue baby whale mascot from the first reference image, "
        "showing a smooth 6-frame CUTE POUTING ANGRY HUFFING loop animation. "
        "Strictly arranged in 3 columns by 2 rows (top row frames 1-3, bottom row frames 4-6) "
        "with generous empty transparent padding around every sprite so sprites never touch. "
        "ALL 6 FRAMES MUST FACE LEFT (head on left, forked tail on right) with identical character scale! "
        "Frame 1: puffed-up chubby cheeks with furrowed cute angry brows and small red pixel anime anger vein symbol at upper right; "
        "Frame 2: leaning forward in a cute huffing shake with flippers raised and red anger mark pulsing larger; "
        "Frame 3: peak cute angry puff with big puffed rosy cheeks, fierce furrowed eyes, tiny pouting frown, tail flicking sharply, bright red anger mark; "
        "Frame 4: tiny recoil shake backward with puffed cheeks and a tiny white-blue puff of steam above head; "
        "Frame 5: second brisk huff shake forward with red anger mark pulsing; "
        "Frame 6: settling back into cute pouting furrowed stance ready to loop smoothly to Frame 1. "
        "Keep exact periwinkle-cobalt blue body, creamy white belly, rosy pink cheeks, crisp dark-navy pixel outline. "
        "100% transparent background, NO grid lines, NO borders, NO boxes, NO numbers, NO text, NO floor shadows."
    ),
}


def resolve_codex_credentials() -> tuple[str, str]:
    """Resolve (base_url, api_key) from env vars or ~/.codex/{auth.json,config.toml}."""
    base_url = os.getenv("IMAGE_GEN_BASE_URL", "").strip()
    api_key = os.getenv("IMAGE_GEN_API_KEY", "").strip()

    codex_dir = Path.home() / ".codex"
    auth_file = codex_dir / "auth.json"
    cfg_file = codex_dir / "config.toml"

    if not api_key and auth_file.is_file():
        try:
            auth_data = json.loads(auth_file.read_text(encoding="utf-8"))
            api_key = str(
                auth_data.get("OPENAI_API_KEY")
                or auth_data.get("api_key")
                or auth_data.get("token")
                or ""
            ).strip()
        except Exception:
            pass

    if cfg_file.is_file():
        try:
            cfg = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
            if not base_url:
                base_url = str(cfg.get("base_url") or "").strip()
                if not base_url:
                    providers = cfg.get("model_providers") or {}
                    active = cfg.get("model_provider")
                    if active and isinstance(providers.get(active), dict):
                        base_url = str(providers[active].get("base_url") or "").strip()
                    else:
                        for val in providers.values():
                            if isinstance(val, dict) and val.get("base_url"):
                                base_url = str(val["base_url"]).strip()
                                break
            if not api_key:
                api_key = str(cfg.get("experimental_bearer_token") or "").strip()
                if not api_key:
                    providers = cfg.get("model_providers") or {}
                    for val in providers.values():
                        if isinstance(val, dict) and val.get("experimental_bearer_token"):
                            api_key = str(val["experimental_bearer_token"]).strip()
                            break
        except Exception:
            pass

    return base_url.rstrip("/"), api_key


def _extract_image_bytes(data: dict[str, Any]) -> bytes:
    items = data.get("data") or []
    if not items:
        raise RuntimeError(f"Image API returned empty data: {str(data)[:300]}")
    item = items[0]
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"])
    if item.get("url"):
        with urllib.request.urlopen(item["url"], timeout=60) as img_resp:
            return img_resp.read()
    raise RuntimeError(f"Unexpected image response keys: {list(item.keys())}")


def generate_sheet(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    size: str,
    out_path: Path,
    ref_images: Sequence[Path] = (),
    quality: str = "medium",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if ref_images:
        endpoint = base_url if base_url.endswith("/images/edits") else f"{base_url}/images/edits"
        boundary = f"----WhaleBoundary{uuid.uuid4().hex}"
        parts: list[bytes] = []

        def add_field(name: str, val: str) -> None:
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'.encode("utf-8")
            )

        def add_file(name: str, path: Path) -> None:
            ctype = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            parts.append(
                (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{path.name}"\r\n'
                    f"Content-Type: {ctype}\r\n\r\n"
                ).encode("utf-8")
                + path.read_bytes()
                + b"\r\n"
            )

        add_field("model", model)
        add_field("prompt", prompt)
        add_field("size", size)
        add_field("background", "transparent")
        add_field("quality", quality)
        field_name = "image[]" if len(ref_images) > 1 else "image"
        for img_path in ref_images:
            add_file(field_name, img_path)
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)

        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out_path.write_bytes(_extract_image_bytes(data))
        return out_path

    endpoint = base_url if base_url.endswith("/images/generations") else f"{base_url}/images/generations"
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "n": 1,
        "size": size,
        "background": "transparent",
        "quality": quality,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out_path.write_bytes(_extract_image_bytes(data))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate whale sprite sheets via gpt-image-2.6-sunburst")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Image model (default: {DEFAULT_MODEL})")
    parser.add_argument("--base-url", default="", help="Override API base URL")
    parser.add_argument("--anchor", default="", help="Path to master anchor whale image")
    parser.add_argument("--ref-dir", default="", help="Optional reference emotions dir (calm/joy/warm/sad/angry)")
    parser.add_argument("--size", default="1536x1024", help="Output sheet size (default: 1536x1024)")
    parser.add_argument("--quality", default="medium", help="Image quality (low|medium|high)")
    parser.add_argument("--out-dir", default=str(ROOT / "dist" / "raw_sheets"), help="Directory for raw sheets")
    args = parser.parse_args()

    base_url, api_key = resolve_codex_credentials()
    if args.base_url:
        base_url = args.base_url.rstrip("/")

    if not base_url or not api_key:
        raise SystemExit(
            "Missing credentials: set IMAGE_GEN_BASE_URL & IMAGE_GEN_API_KEY, "
            "or ensure ~/.codex/config.toml & ~/.codex/auth.json exist."
        )

    out_dir = Path(args.out_dir)
    anchor_path = Path(args.anchor) if args.anchor else None
    ref_dir = Path(args.ref_dir) if args.ref_dir else None

    def _run_one(emotion: str, prompt: str) -> tuple[str, Path]:
        refs: list[Path] = []
        if anchor_path and anchor_path.is_file():
            refs.append(anchor_path)
        if ref_dir:
            cand = ref_dir / emotion / ("frame_01.png" if emotion == "calm" else "frame_03.png")
            if cand.is_file():
                refs.append(cand)
        target = out_dir / f"whale_sheet_{emotion}.png"
        generate_sheet(
            base_url=base_url,
            api_key=api_key,
            model=args.model,
            prompt=prompt,
            size=args.size,
            out_path=target,
            ref_images=refs,
            quality=args.quality,
        )
        return emotion, target

    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_run_one, emo, prm) for emo, prm in EMOTION_PROMPTS.items()]
        for fut in as_completed(futs):
            emo, target = fut.result()
            print(f"[{emo:5s}] generated via {args.model} -> {target.name} ({target.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
