"""Target-centred view and mask placement for enclosing XYXY prompts."""

import math

import numpy as np


def zoom_window(box, shape):
    """Return an in-frame view with context; at most 4x magnification."""
    h, w = shape
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError("Expected an enclosing XYXY box inside the image")
    fraction = max(0.25, 3 * (x2 - x1) / w, 3 * (y2 - y1) / h)
    if fraction >= 0.75:
        return (0, 0, w, h)
    width, height = math.ceil(w * fraction), math.ceil(h * fraction)
    left = max(0, min(w - width, math.floor((x1 + x2 - width) / 2)))
    top = max(0, min(h - height, math.floor((y1 + y2 - height) / 2)))
    return (left, top, left + width, top + height)


def place_box_mask(mask, box, shape, origin=(0, 0)):
    """Place a crop prediction in the frame, retaining pixels touched by the box."""
    x1, y1, x2, y2 = box
    left, top, right, bottom = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
    dx, dy = origin
    result = np.zeros(shape, dtype=mask.dtype)
    result[top:bottom, left:right] = mask[top - dy:bottom - dy, left - dx:right - dx]
    return result


def box_agreement(mask, box):
    """IoU between the prediction's bounding rectangle and the prompt in this view."""
    xs = np.flatnonzero(mask.any(axis=0))
    if not len(xs):
        return 0.0
    ys = np.flatnonzero(mask.any(axis=1))
    left, right = xs[0], xs[-1] + 1
    top, bottom = ys[0], ys[-1] + 1
    x1, y1, x2, y2 = box
    overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
    union = (right - left) * (bottom - top) + (x2 - x1) * (y2 - y1) - overlap
    return overlap / union
