"""Depth of a 360 Kinect computed on the PC: a raw infrared picture matched against the pattern stored in that Kinect.

    python own_depth_from_ir.py IR_PICTURE.png REF_IMAGE.bin OUT.png [--window 13]

Works on saved half-size (640x488) infrared pictures; touches no device. REF_IMAGE is flash section id 20, type 14, of the
SAME unit: 1024 rows of 1536 symbols, 2 bits each, lowest bits first; 0 = dot, 1 and 2 = darker. The half-size picture shows
the pattern halved, 12-13 rows further down and 72-134 columns to the right, depending on distance.
The result is the shift in infrared pixels, not yet metres.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

FIRST, LAST = 72, 134


def pattern(path: str, rows: int, down: int = 25) -> np.ndarray:
    raw = np.fromfile(path, np.uint8).reshape(1024, 384)
    symbols = np.stack([(raw >> (2 * i)) & 3 for i in range(4)], -1).reshape(1024, 1536)
    full = np.array([0.17, -0.09, -0.12, 0.0], np.float32)[symbols][down:down + 2 * rows]
    full = np.pad(full, ((0, 2 * rows - len(full)), (0, 0)))
    return cv2.resize(full, (768, rows), interpolation=cv2.INTER_AREA)


def even_out(picture: np.ndarray) -> np.ndarray:
    a = picture.astype(np.float32)
    mean = cv2.blur(a, (7, 7))
    return np.clip((a - mean) / (np.sqrt(np.maximum(cv2.blur(a * a, (7, 7)) - mean * mean, 1.0)) + 4.0), -2.0, 2.0)


def match(picture: np.ndarray, ref: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Shift per pixel, and whether the best shift is clearly better than every other one."""
    def mean(a: np.ndarray) -> np.ndarray:
        return cv2.blur(a, (window, window))

    im = even_out(picture)
    h, w = im.shape
    n = LAST - FIRST
    score = np.full((n, h, w), -1.0, np.float32)
    im_mean, ref_mean = mean(im), mean(ref)
    im_var, ref_var = np.maximum(mean(im * im) - im_mean**2, 1e-4), np.maximum(mean(ref * ref) - ref_mean**2, 1e-5)
    for k in range(n):
        d = FIRST + k
        c = min(w, ref.shape[1] - d)
        r = np.s_[:, d:d + c]
        score[k, :, :c] = (mean(im[:, :c] * ref[r]) - im_mean[:, :c] * ref_mean[r]) / np.sqrt(im_var[:, :c] * ref_var[r])
    best = score.argmax(0)
    at = best.clip(1, n - 2)[None]
    left, mid, right = (np.take_along_axis(score, at + o, 0)[0] for o in (-1, 0, 1))
    shift = FIRST + at[0] + (0.5 * (left - right) / np.minimum(left - 2 * mid + right, -1e-6)).clip(-0.5, 0.5)
    for o in range(-2, 3):
        np.put_along_axis(score, (best[None] + o).clip(0, n - 1), -1.0, 0)
    return shift, (mid > 0.25) & (mid - score.max(0) > 0.06)


def noise(shift: np.ndarray, ok: np.ndarray, n: int = 16) -> tuple[float, int]:
    """Median scatter around a plane in small smooth patches."""
    yy, xx = np.mgrid[:n, :n]
    a = np.c_[xx.ravel(), yy.ravel(), np.ones(n * n)]
    out = []
    for y in range(40, 440, n):
        for x in range(30, 580, n):
            if ok[y:y + n, x:x + n].mean() >= 0.98:
                z = shift[y:y + n, x:x + n].ravel()
                c = np.linalg.lstsq(a, z, rcond=None)[0]
                if max(abs(c[0]), abs(c[1])) < 0.03:
                    out.append((z - a @ c).std())
    return (float(np.median(out)) if out else float("nan")), len(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("picture")
    p.add_argument("reference")
    p.add_argument("out")
    p.add_argument("--window", type=int, default=13)
    q = p.parse_args()
    image = cv2.imread(q.picture, 0)
    shift_px, good = match(image, pattern(q.reference, image.shape[0]), q.window)
    print(f"measured {100 * good[20:-30, 12:600].mean():.0f} %, noise {noise(shift_px, good)[0]:.3f} px in {noise(shift_px, good)[1]} patches")
    lo, hi = np.percentile(shift_px[good], [2, 98])
    color = cv2.applyColorMap(np.uint8(np.clip((shift_px - lo) / (hi - lo) * 255, 0, 255)), cv2.COLORMAP_TURBO)
    color[~good] = 0
    cv2.imwrite(q.out, color)
