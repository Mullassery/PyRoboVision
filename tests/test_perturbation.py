"""Perturbation generators (ECOSYSTEM Phase 3, Task 3.5).

Pure-NumPy image corruptions used to stress perception models:
``add_noise(img, sigma)``, ``motion_blur(img, kernel_len, degrees)``,
``brightness(img, gain)``, ``contrast(img, factor)``.

Property tests: shape/dtype/range invariance + monotonic sanity of the
underlying metric response (noise increases energy; blur smooths; brightness
raises the mean).
"""

from __future__ import annotations

import numpy as np
import pytest

from pyrobovision.eval.perturbation import (
    add_noise,
    brightness,
    contrast,
    motion_blur,
)


@pytest.fixture
def img() -> np.ndarray:
    rng = np.random.default_rng(7)
    base = rng.integers(40, 200, size=(24, 32, 3)).astype(np.uint8)
    return base


class TestAddNoise:
    def test_shape_dtype_range(self, img):
        out = add_noise(img, sigma=25.0)
        assert out.shape == img.shape
        assert out.dtype == np.uint8
        assert out.min() >= 0 and out.max() <= 255

    def test_deterministic_with_seed(self, img):
        a = add_noise(img, sigma=25.0, seed=3)
        b = add_noise(img, sigma=25.0, seed=3)
        np.testing.assert_array_equal(a, b)

    def test_noise_raises_energy_and_grows_with_sigma(self, img):
        base_e = float(np.var(img.astype(np.float64)))
        e10 = float(np.var(add_noise(img, 10.0, seed=1).astype(np.float64)))
        e40 = float(np.var(add_noise(img, 40.0, seed=1).astype(np.float64)))
        assert e10 > base_e
        assert e40 > e10

    def test_sigma_zero_is_identity(self, img):
        np.testing.assert_array_equal(add_noise(img, 0.0, seed=1), img)


class TestMotionBlur:
    def test_shape_dtype_preserved(self, img):
        out = motion_blur(img, kernel_len=9, degrees=30)
        assert out.shape == img.shape
        assert out.dtype == np.uint8

    def test_blur_smooths_energy(self, img):
        e_before = float(np.var(img.astype(np.float64)))
        e_after = float(np.var(motion_blur(img, 15, 0).astype(np.float64)))
        assert e_after < e_before

    def test_longer_kernel_blurs_more(self, img):
        e5 = float(np.var(motion_blur(img, 5, 0).astype(np.float64)))
        e21 = float(np.var(motion_blur(img, 21, 0).astype(np.float64)))
        assert e21 < e5

    def test_deterministic(self, img):
        a = motion_blur(img, 7, 45)
        b = motion_blur(img, 7, 45)
        np.testing.assert_array_equal(a, b)

    def test_horizontal_vs_vertical_kernel_orientation(self, img):
        # a strictly horizontal input ridge blurs more along x than y
        ridge = np.zeros((32, 32, 3), np.uint8)
        ridge[:, ::4, 0] = 255
        horiz = motion_blur(ridge, 9, 0).astype(np.float64)
        vert = motion_blur(ridge, 9, 90).astype(np.float64)
        assert np.var(vert) > np.var(horiz)


class TestBrightness:
    def test_shape_dtype_range(self, img):
        out = brightness(img, gain=1.5)
        assert out.shape == img.shape
        assert out.dtype == np.uint8
        assert out.max() <= 255

    def test_mean_monotonic_in_gain(self, img):
        m1 = float(brightness(img, 1.2).mean())
        m2 = float(brightness(img, 1.8).mean())
        assert m2 > m1 > float(img.mean())

    def test_gain_one_is_identity(self, img):
        np.testing.assert_array_equal(brightness(img, 1.0), img)


class TestContrast:
    def test_shape_dtype_range(self, img):
        out = contrast(img, factor=2.0)
        assert out.shape == img.shape
        assert out.dtype == np.uint8

    def test_contrast_increases_std(self, img):
        s1 = float(contrast(img, 1.5).astype(np.float64).std())
        s0 = float(img.astype(np.float64).std())
        assert s1 > s0

    def test_factor_one_is_identity(self, img):
        np.testing.assert_array_equal(contrast(img, 1.0), img)
