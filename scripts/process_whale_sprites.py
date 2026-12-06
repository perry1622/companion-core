#!/usr/bin/env python3
"""Slice, clean alpha, anchor-align, and optimize 5-emotion x 6-frame chibi pixel whale sprites."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EMOTIONS = ("calm", "joy", "warm", "sad", "angry")
TARGET_W, TARGET_H = 256, 208


def has_native_transparency(im: Image.Image) -> bool:
    if im.mode != "RGBA":
        return False
    alpha = im.getchannel("A")
    lo, hi = alpha.getextrema()
    return lo < 20 and hi > 200


def clean_native_alpha(im: Image.Image, min_alpha: int = 18) -> Image.Image:
    """Keep crisp native RGBA alpha from gpt-image-2.6-sunburst while removing faint stray dust."""
    rgba = im.convert("RGBA")
    w, h = rgba.size
    px = rgba.load()
    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            if a < min_alpha:
                px[x, y] = (0, 0, 0, 0)
    return rgba


def remove_white_bg_floodfill(im: Image.Image, white_thresh: int = 236) -> Image.Image:
    """Fallback exterior white flood-fill removal for non-transparent sheets."""
    rgba = im.convert("RGBA")
    w, h = rgba.size
    px = rgba.load()
    visited = [[False] * w for _ in range(h)]
    q: deque[tuple[int, int]] = deque()

    def is_bg_like(r: int, g: int, b: int) -> bool:
        return r >= white_thresh and g >= white_thresh and b >= white_thresh and max(r, g, b) - min(r, g, b) <= 22

    for x in range(w):
        for y in (0, h - 1):
            r, g, b, _ = px[x, y]
            if is_bg_like(r, g, b) and not visited[y][x]:
                visited[y][x] = True
                q.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            r, g, b, _ = px[x, y]
            if is_bg_like(r, g, b) and not visited[y][x]:
                visited[y][x] = True
                q.append((x, y))

    while q:
        x, y = q.popleft()
        px[x, y] = (255, 255, 255, 0)
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and not visited[ny][nx]:
                r, g, b, _ = px[nx, ny]
                if is_bg_like(r, g, b):
                    visited[ny][nx] = True
                    q.append((nx, ny))
    return rgba


def find_whale_body_bbox(rgba: Image.Image) -> tuple[int, int, int, int]:
    """Locate the main blue/navy whale body bounding box (ignoring floating sparkles/hearts/raindrops)."""
    w, h = rgba.size
    px = rgba.load()
    min_x, min_y, max_x, max_y = w, h, 0, 0
    found = False
    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            if a < 120:
                continue
            is_dark_outline = r < 70 and g < 85 and b < 140
            is_whale_blue = (b - r >= 32) and (b < 245) and (r < 175)
            if is_dark_outline or is_whale_blue:
                found = True
                if x < min_x:
                    min_x = x
                if y < min_y:
                    min_y = y
                if x > max_x:
                    max_x = x
                if y > max_y:
                    max_y = y
    if not found:
        bbox = rgba.getbbox()
        return bbox if bbox else (0, 0, w, h)
    return (min_x, min_y, max_x + 1, max_y + 1)


def align_and_normalize_frames(frames: list[Image.Image], emotion: str) -> list[Image.Image]:
    """Scale and anchor-align all 6 frames cleanly onto 256x208 transparent canvases."""
    body_boxes = [find_whale_body_bbox(f) for f in frames]
    full_boxes = [f.getbbox() or (0, 0, f.width, f.height) for f in frames]

    body_widths = sorted(b[2] - b[0] for b in body_boxes)
    median_body_w = body_widths[len(body_widths) // 2]
    base_scale = 160.0 / max(1, median_body_w)

    max_scale = base_scale
    for fb in full_boxes:
        fw = fb[2] - fb[0]
        fh = fb[3] - fb[1]
        max_scale = min(max_scale, 232.0 / max(1, fw), 188.0 / max(1, fh))

    scale = max_scale
    joy_y_offsets = [4, -4, -10, -8, -2, 4]
    calm_y_offsets = [1, -1, -3, -4, -2, 0]

    aligned: list[Image.Image] = []
    baseline_y = int(TARGET_H * 0.88)

    for idx, (frame, b_box, f_box) in enumerate(zip(frames, body_boxes, full_boxes)):
        cx0 = max(0, f_box[0] - 2)
        cy0 = max(0, f_box[1] - 2)
        cx1 = min(frame.width, f_box[2] + 2)
        cy1 = min(frame.height, f_box[3] + 2)
        cropped = frame.crop((cx0, cy0, cx1, cy1))

        rel_cx = ((b_box[0] + b_box[2]) / 2.0) - cx0
        rel_bottom = b_box[3] - cy0

        new_w = max(1, int(round(cropped.width * scale)))
        new_h = max(1, int(round(cropped.height * scale)))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        scaled_cx = rel_cx * scale
        scaled_bottom = rel_bottom * scale

        y_off = 0
        if emotion == "joy":
            y_off = joy_y_offsets[idx]
        elif emotion == "calm":
            y_off = calm_y_offsets[idx]

        paste_x = int(round(TARGET_W / 2.0 - scaled_cx))
        paste_y = int(round(baseline_y - scaled_bottom + y_off))

        paste_x = max(4, min(TARGET_W - new_w - 4, paste_x))
        paste_y = max(4, min(TARGET_H - new_h - 4, paste_y))

        canvas = Image.new("RGBA", (TARGET_W, TARGET_H), (0, 0, 0, 0))
        canvas.alpha_composite(resized, (paste_x, paste_y))
        aligned.append(canvas)

    return aligned


def parse_flips(spec: str) -> dict[str, set[int]]:
    """Parse flip spec like 'calm:5;joy:4,5,6' into {emotion: {frame_idx}}."""
    out: dict[str, set[int]] = {e: set() for e in EMOTIONS}
    if not spec.strip():
        return out
    for part in spec.split(";"):
        part = part.strip()
        if ":" not in part:
            continue
        emo, nums = part.split(":", 1)
        emo = emo.strip().lower()
        if emo in out:
            for tok in nums.split(","):
                tok = tok.strip()
                if tok.isdigit():
                    out[emo].add(int(tok))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice & align 5-emotion x 6-frame whale sheets")
    parser.add_argument("--sheets-dir", required=True, help="Directory containing whale_sheet_<emotion>.png")
    parser.add_argument("--skin", default="classic", help="Skin subdir name (classic | chibi)")
    parser.add_argument("--flips", default="", help="Optional 1-indexed horizontal flips e.g. 'calm:5;joy:4,5,6'")
    parser.add_argument("--verify-out", default="", help="Optional path for verification contact sheet PNG")
    args = parser.parse_args()

    sheets_dir = Path(args.sheets_dir)
    flips = parse_flips(args.flips)

    out_dirs = [
        ROOT / "demo" / "static" / "assets" / "whale" / args.skin,
        ROOT / "docs" / "assets" / "whale" / args.skin,
    ]
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)

    contact = Image.new("RGBA", (TARGET_W * 6, TARGET_H * len(EMOTIONS)), (255, 240, 246, 255))
    total_bytes = 0

    for row_idx, emotion in enumerate(EMOTIONS):
        candidates = [
            sheets_dir / f"whale_sheet_{emotion}.png",
            sheets_dir / f"whale_sheet_{emotion}.jpg",
        ]
        src_path = next((p for p in candidates if p.is_file()), None)
        if src_path is None:
            raise FileNotFoundError(f"Missing sprite sheet for '{emotion}' in {sheets_dir}")

        sheet = Image.open(src_path)
        native_alpha = has_native_transparency(sheet)
        sw, sh = sheet.size
        cell_w = sw / 3.0
        cell_h = sh / 2.0

        raw_frames: list[Image.Image] = []
        for idx in range(6):
            col = idx % 3
            row = idx // 3
            cell = sheet.crop(
                (
                    int(round(col * cell_w)),
                    int(round(row * cell_h)),
                    int(round((col + 1) * cell_w)),
                    int(round((row + 1) * cell_h)),
                )
            )
            if (idx + 1) in flips[emotion]:
                cell = cell.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            rgba = clean_native_alpha(cell) if native_alpha else remove_white_bg_floodfill(cell)
            raw_frames.append(rgba)

        aligned = align_and_normalize_frames(raw_frames, emotion)

        for d in out_dirs:
            (d / emotion).mkdir(parents=True, exist_ok=True)

        emo_bytes = 0
        for idx, frame in enumerate(aligned):
            opt = frame.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
            fname = f"frame_{idx + 1:02d}.png"
            for d_idx, d in enumerate(out_dirs):
                target = d / emotion / fname
                opt.save(target, format="PNG", optimize=True)
                if d_idx == 0:
                    emo_bytes += target.stat().st_size
            contact.alpha_composite(frame, (idx * TARGET_W, row_idx * TARGET_H))

        total_bytes += emo_bytes
        mode_tag = "native-alpha" if native_alpha else "floodfill"
        print(f"{emotion:6s}: 6 frames saved ({emo_bytes / 1024:.1f} KB, {mode_tag})")

    if args.verify_out:
        vpath = Path(args.verify_out)
        vpath.parent.mkdir(parents=True, exist_ok=True)
        contact.convert("RGB").save(vpath, format="PNG")
        print(f"Verification contact sheet: {vpath}")
    print(f"Total 30 frames size: {total_bytes / 1024:.1f} KB")


if __name__ == "__main__":
    main()
