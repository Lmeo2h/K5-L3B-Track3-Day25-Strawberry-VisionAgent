"""Quy đổi box của model theo quy ước đo được trong convention_probe.json."""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = "norm1000"
INFERRED_ORDER = "xyxy"


def to_standard_box(raw_box, img_w, img_h):
    """Chuẩn hóa thứ tự góc và giới hạn tọa độ của box `norm1000/xyxy`."""
    x1, y1, x2, y2 = map(float, raw_box)
    xmin, xmax = sorted((x1, x2))
    ymin, ymax = sorted((y1, y2))
    return [round(max(0.0, min(1000.0, value)), 1) for value in (xmin, ymin, xmax, ymax)]
