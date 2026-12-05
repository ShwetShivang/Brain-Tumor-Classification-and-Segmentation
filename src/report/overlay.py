"""Tumor-region overlay drawn on the MRI slice (dashboard, Streamlit and PDF report)."""
import cv2
import numpy as np

TUMOR_RGBA = (255, 40, 96, 255)
HALO_RGBA = (0, 0, 0, 210)


def tumor_overlay(mask):
    """RGBA tumor overlay: filled region, dark halo + bright outline, corner brackets and a label.

    The halo keeps the outline readable over bright tissue and over the Grad-CAM colors.
    """
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = mask.shape
    s = min(h, w) / 512
    line = max(2, round(4 * s))
    layer = np.zeros((h, w, 4), np.uint8)
    layer[mask.astype(bool)] = [255, 40, 96, 130]  # translucent fill
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return layer
    cv2.drawContours(layer, contours, -1, HALO_RGBA, line + max(2, round(4 * s)), cv2.LINE_AA)
    cv2.drawContours(layer, contours, -1, TUMOR_RGBA, line, cv2.LINE_AA)

    # Corner brackets around each region big enough to matter, label on the largest.
    pad, min_area = max(6, round(12 * s)), max(4, int(20 * s * s))
    regions = sorted((c for c in contours if cv2.contourArea(c) >= min_area), key=cv2.contourArea, reverse=True)
    for i, c in enumerate(regions or contours[:1]):
        x, y, bw, bh = cv2.boundingRect(c)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w - 1, x + bw + pad), min(h - 1, y + bh + pad)
        arm = max(6, round(min(x1 - x0, y1 - y0) * 0.3))
        for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            for color, t in ((HALO_RGBA, line + 2), (TUMOR_RGBA, line)):
                cv2.line(layer, (cx, cy), (cx + dx * arm, cy), color, t, cv2.LINE_AA)
                cv2.line(layer, (cx, cy), (cx, cy + dy * arm), color, t, cv2.LINE_AA)
        if i == 0:
            text, font, scale = "TUMOR", cv2.FONT_HERSHEY_DUPLEX, 0.6 * max(s, 0.5)
            thick = max(1, round(1.5 * s))
            (tw, th), base = cv2.getTextSize(text, font, scale, thick)
            m = max(3, round(5 * s))
            lx = min(max(0, x0), w - tw - 2 * m)
            ly = y0 - th - base - 2 * m - line  # above the box, or below it if there is no room
            if ly < 0:
                ly = min(h - th - base - 2 * m, y1 + line)
            cv2.rectangle(layer, (lx, ly), (lx + tw + 2 * m, ly + th + base + 2 * m), TUMOR_RGBA, -1)
            cv2.putText(layer, text, (lx + m, ly + m + th), font, scale, (255, 255, 255, 255), thick, cv2.LINE_AA)
    return layer
