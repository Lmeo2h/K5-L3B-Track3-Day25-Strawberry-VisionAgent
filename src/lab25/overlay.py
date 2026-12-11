"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    px1 = max(0, min(img_w, int(round(x1 * img_w / 1000.0))))
    py1 = max(0, min(img_h, int(round(y1 * img_h / 1000.0))))
    px2 = max(0, min(img_w, int(round(x2 * img_w / 1000.0))))
    py2 = max(0, min(img_h, int(round(y2 * img_h / 1000.0))))
    px1, px2 = sorted((px1, px2))
    py1, py2 = sorted((py1, py2))
    return [px1, py1, px2, py2]


def _load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    line_w = max(3, int(round(min(w, h) / 200.0)))
    font = _load_font(max(14, int(round(min(w, h) / 35.0))))
    pad = max(3, line_w // 2)

    def _draw_labeled_box(box, color, label: str, avoid_anchor=None):
        if box is None or len(box) != 4:
            return None
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        rx2 = max(x1, min(w - 1, x2))
        ry2 = max(y1, min(h - 1, y2))
        draw.rectangle([x1, y1, rx2, ry2], outline=color, width=line_w)

        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bg_w, bg_h = tw + 2 * pad, th + 2 * pad

        lx = max(0, min(w - bg_w, x1))
        ly = y1 - bg_h if y1 >= bg_h else min(h - bg_h, y1 + line_w)
        if avoid_anchor is not None and abs(lx - avoid_anchor[0]) < bg_w + 6 and abs(ly - avoid_anchor[1]) < bg_h + 6:
            ly = ry2 if ry2 + bg_h <= h else max(0, ry2 - bg_h - line_w)
        ly = max(0, min(h - bg_h, ly))
        draw.rectangle([lx, ly, lx + bg_w, ly + bg_h], fill=color)
        draw.text((lx + pad - tb[0], ly + pad - tb[1]), label, fill=(255, 255, 255), font=font)
        return (lx, ly)

    gold_anchor = _draw_labeled_box(gold_box, GOLD_COLOR, "GOLD")
    _draw_labeled_box(pred_box, PRED_COLOR, "PRED", avoid_anchor=gold_anchor)

    if caption:
        cb = draw.textbbox((0, 0), caption, font=font)
        cw, ch = cb[2] - cb[0], cb[3] - cb[1]
        cpad = max(4, line_w)
        draw.rectangle([0, 0, min(w, cw + 2 * cpad), min(h, ch + 2 * cpad)], fill=(0, 0, 0))
        draw.text((cpad - cb[0], cpad - cb[1]), caption, fill=(255, 255, 255), font=font)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, format="PNG")
    return out
