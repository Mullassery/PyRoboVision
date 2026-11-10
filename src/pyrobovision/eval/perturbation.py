"""Perturbation generators (ECOSYSTEM Phase 3, Task 3.5).

Pure-NumPy image corruptions used to stress perception models:

- ``add_noise(img, sigma, seed)`` — additive Gaussian noise
- ``motion_blur(img, kernel_len, degrees)`` — oriented linear motion blur
- ``brightness(img, gain)`` — multiplicative brightness
- ``contrast(img, factor)`` — contrast around the dataset mean (128)

All functions accept/return ``uint8`` ``[H, W, 3]`` images, clamp to [0, 255],
are float-exact and deterministic (noise takes an explicit seed).
"""

from __future__ import annotations

import numpy as np

__all__ = ["add_noise", "motion_blur", "brightness", "contrast"]


def _to_float(img: np.ndarray) -> np.ndarray:
    return np.asarray(img, dtype=np.float64)


def _clip_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def add_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    """Additive Gaussian noise, ``clip``'d to the valid uint8 range."""
    rng = np.random.default_rng(seed)
    noisy = _to_float(img) + rng.normal(0.0, sigma, size=_to_float(img).shape)
    return _clip_uint8(noisy)


def motion_blur(
    img: np.ndarray, kernel_len: int, degrees: float = 0.0
) -> np.ndarray:
    """Oriented linear motion blur.

    A ``kernel_len``-long line kernel is drawn at ``degrees`` (image coords:
    0 = x-axis blur, 90 = y-axis), normalized to unit sum and applied as
    weighted rolling shifts (wrap-around at image borders — negligible for
    kernels far smaller than the image, which is the intended use).
    """
    if kernel_len < 1:
        raise ValueError("kernel_len must be >= 1")
    if kernel_len == 1:
        return _clip_uint8(_to_float(img).copy())
    angle = np.deg2rad(degrees)
    offsets = np.arange(kernel_len) - kernel_len // 2
    dx = np.round(offsets * np.cos(angle)).astype(int)
    dy = np.round(offsets * np.sin(angle)).astype(int)
    # unique (dx, dy) pairs keep the normalization consistent with the geometry
    pairs = {}
    for dx_, dy_ in zip(dx, dy):
        pairs.setdefault((dx_, dy_), 0.0)
        pairs[(dx_, dy_)] += 1.0
    total = float(sum(pairs.values()))
    acc = np.zeros_like(_to_float(img))
    for (x_, y_), w in pairs.items():
        shifted = np.roll(np.roll(_to_float(img), y_, axis=0), x_, axis=1)
        acc = acc + shifted * (w / total)
    return _clip_uint8(acc)


def brightness(img: np.ndarray, gain: float) -> np.ndarray:
    """Multiply intensity by ``gain`` and clip."""
    if gain < 0:
        raise ValueError("gain must be >= 0")
    return _clip_uint8(_to_float(img) * gain)


def contrast(img: np.ndarray, factor: float) -> np.ndarray:
    """Scale contrast around the mid-grey level (128)."""
    if factor < 0:
        raise ValueError("factor must be >= 0")
    centered = _to_float(img) - 128.0
    return _clip_uint8(128.0 + centered * factor)
