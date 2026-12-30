"""Expanded equivalent of model.py. Inputs use the fixed camera in README.md."""
import numpy as np
from scipy.ndimage import gaussian_filter


def reconstruct(s):
    x, y, z = np.indices((24, 24, 24))
    row = (x + y) // 2 - (6 * z) // 5 + 28
    column = x - y + 24
    depth = s[row, column]
    hit = depth == x + y + 1
    free = (depth > 0) & (depth < x + y + 1)

    def support(width, mask=hit):
        reflected = mask | mask[:, ::-1, :]
        return np.sqrt(gaussian_filter(reflected.astype(float), width))

    density = 5 * support(3)
    score = (
        support(0.8)
        + support((4, 0, 4))
        + support((4, 4, 0)) * (1 + density * density)
        - density * support(0.8, free)
    )
    return hit | (~free & (score > 0.37))
