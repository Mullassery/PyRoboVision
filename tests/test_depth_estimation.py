import numpy as np
import pytest

from pyrobovision.perception.depth import DepthEstimator, DepthMap


class TestDepthMap:
    def test_initialization(self):
        depth_data = np.random.rand(480, 640) * 10
        depth_map = DepthMap(
            data=depth_data,
            scale=0.001,
            shift=0.0,
            min_depth=0.1,
            max_depth=100.0,
        )

        assert depth_map.data.shape == (480, 640)
        assert depth_map.scale == 0.001

    def test_get_depth_valid(self):
        depth_data = np.ones((480, 640)) * 5.0
        depth_map = DepthMap(
            data=depth_data,
            scale=0.001,
            shift=0.0,
            min_depth=0.1,
            max_depth=100.0,
        )

        depth = depth_map.get_depth(320, 240)
        assert depth == 5.0

    def test_get_depth_invalid(self):
        depth_data = np.ones((480, 640)) * 5.0
        depth_map = DepthMap(
            data=depth_data,
            scale=0.001,
            shift=0.0,
            min_depth=0.1,
            max_depth=100.0,
        )

        depth = depth_map.get_depth(1000, 1000)
        assert depth == 100.0

    def test_get_depth_batch(self):
        depth_data = np.ones((480, 640)) * 5.0
        depth_map = DepthMap(
            data=depth_data,
            scale=0.001,
            shift=0.0,
            min_depth=0.1,
            max_depth=100.0,
        )

        points = np.array([[320, 240], [100, 100]])
        depths = depth_map.get_depth_batch(points)

        assert len(depths) == 2
        assert all(d == 5.0 for d in depths)

    def test_upsample(self):
        depth_data = np.ones((10, 10)) * 5.0
        depth_map = DepthMap(
            data=depth_data,
            scale=0.001,
            shift=0.0,
            min_depth=0.1,
            max_depth=100.0,
        )

        upsampled = depth_map.upsample(factor=2)
        assert upsampled.data.shape == (20, 20)

    def test_downsample(self):
        depth_data = np.ones((100, 100)) * 5.0
        depth_map = DepthMap(
            data=depth_data,
            scale=0.001,
            shift=0.0,
            min_depth=0.1,
            max_depth=100.0,
        )

        downsampled = depth_map.downsample(factor=2)
        assert downsampled.data.shape == (50, 50)

    def test_to_3d(self):
        depth_data = np.ones((100, 100)) * 5.0
        depth_map = DepthMap(
            data=depth_data,
            scale=0.001,
            shift=0.0,
            min_depth=0.1,
            max_depth=100.0,
        )

        points_3d = depth_map.to_3d(fx=500, fy=500, cx=50, cy=50)

        assert points_3d.shape[1] == 3
        assert len(points_3d) > 0


class TestDepthEstimator:
    def test_default_model_is_heuristic(self):
        """Default backend requires no extra (torch) dependency and is
        clearly labeled as a placeholder, not a real depth model."""
        estimator = DepthEstimator(min_depth=0.1, max_depth=100.0)

        assert estimator.model == "heuristic"
        assert estimator.min_depth == 0.1

    def test_invalid_model_rejected(self):
        with pytest.raises(ValueError):
            DepthEstimator(model="not-a-real-model")

    def test_midas_missing_torch_raises_clear_actionable_error(self, monkeypatch):
        """When torch isn't importable, model='midas' must fail loudly with
        install instructions — never silently fall back to the heuristic
        under the 'midas' label (that was the original bug)."""
        import builtins

        real_import = builtins.__import__

        def _blocked_import(name, *args, **kwargs):
            if name == "torch":
                raise ImportError("simulated: torch not installed")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _blocked_import)

        estimator = DepthEstimator(model="midas")
        image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)

        with pytest.raises(ImportError, match="pyrobovision\\[depth\\]"):
            estimator.estimate_depth(image)

    def test_midas_real_inference_sanity(self):
        """End-to-end sanity check against the real, pretrained MiDaS_small
        model (downloaded via torch.hub on first use). Skipped when torch
        isn't installed, or if the one-time weight download can't complete
        (e.g. no network access) — this keeps default CI (which doesn't
        install the optional 'depth' extra) fast and offline-safe, while
        still giving a real correctness check wherever torch + network are
        available.
        """
        pytest.importorskip("torch", reason="model='midas' requires torch")

        estimator = DepthEstimator(model="midas")
        image = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)

        try:
            depth_map = estimator.estimate_depth(image)
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - environment-dependent
            pytest.skip(f"MiDaS weight download/inference unavailable: {exc}")

        assert depth_map.data.shape == (120, 160)
        assert depth_map.min_depth <= depth_map.data.min()
        assert depth_map.data.max() <= depth_map.max_depth
        # A real model's output should vary across a random image, not be a
        # single constant value (which is what the old fake heuristic could
        # degenerate to on some inputs).
        assert depth_map.data.std() > 0

    def test_set_calibration(self):
        estimator = DepthEstimator()
        estimator.set_calibration(fx=500, fy=500, cx=320, cy=240)

        assert estimator.calibration_matrix is not None
        assert estimator.calibration_matrix.shape == (3, 3)

    def test_estimate_depth_rgb(self):
        estimator = DepthEstimator(model="heuristic")

        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        depth_map = estimator.estimate_depth(image)

        assert depth_map.data.shape == (480, 640)
        assert depth_map.min_depth <= depth_map.data.min()
        assert depth_map.data.max() <= depth_map.max_depth

    def test_estimate_depth_grayscale(self):
        estimator = DepthEstimator(model="heuristic")

        image = np.random.rand(480, 640).astype(np.float32)

        depth_map = estimator.estimate_depth(image)

        assert depth_map.data.shape == (480, 640)

    def test_estimate_uncertainty(self):
        estimator = DepthEstimator(model="heuristic")

        image = np.random.rand(100, 100).astype(np.float32)
        depth_map = estimator.estimate_depth(image)

        uncertainty = estimator.estimate_uncertainty(depth_map)

        assert uncertainty.shape == depth_map.data.shape
        assert np.all(uncertainty >= 0)

    def test_fuse_with_lidar(self):
        estimator = DepthEstimator(model="heuristic")
        estimator.set_calibration(fx=500, fy=500, cx=320, cy=240)

        depth_data = np.ones((480, 640)) * 5.0
        depth_map = DepthMap(
            data=depth_data,
            scale=0.001,
            shift=0.0,
            min_depth=0.1,
            max_depth=100.0,
        )

        lidar_points = np.array(
            [
                [0, 0, 5.0],
                [1, 1, 6.0],
                [2, 2, 4.5],
            ]
        )

        fused = estimator.fuse_with_lidar(depth_map, lidar_points, weight=0.5)

        assert fused.data.shape == depth_map.data.shape


class TestMetricCalibration:
    def _map(self):
        return DepthMap(
            data=np.array([[2.0, 4.0], [6.0, 8.0]]),
            scale=1.0,
            shift=0.0,
            min_depth=2.0,
            max_depth=8.0,
        )

    def test_single_reference_scales_whole_map(self):
        calibrated = self._map().calibrate_metric_scale(
            np.array([[0, 0]]), np.array([3.0])
        )
        assert calibrated.data[0, 0] == pytest.approx(3.0)
        assert calibrated.data[1, 1] == pytest.approx(12.0)
        assert calibrated.scale == pytest.approx(1.5)
        assert calibrated.shift == 0.0
        assert calibrated.min_depth == pytest.approx(3.0)
        assert calibrated.max_depth == pytest.approx(12.0)

    def test_two_references_fit_affine_transform(self):
        calibrated = self._map().calibrate_metric_scale(
            np.array([[0, 0], [1, 1]]),
            np.array([10.0, 20.0]),
        )
        # sampled 2 -> 10, 8 -> 20 => slope 10/6, intercept 20/3
        assert calibrated.data[0, 0] == pytest.approx(10.0)
        assert calibrated.data[1, 1] == pytest.approx(20.0)
        assert calibrated.data[1, 0] == pytest.approx((10.0 / 6.0) * 6.0 + (20.0 / 3.0))

    def test_invalid_references_raise(self):
        with pytest.raises(ValueError):
            self._map().calibrate_metric_scale(np.array([0, 0]), np.array([5.0]))
        with pytest.raises(ValueError):
            self._map().calibrate_metric_scale(np.array([[0, 0]]), np.array([-1.0]))
        with pytest.raises(ValueError):
            self._map().calibrate_metric_scale(np.array([[0, 0]]), np.array([1.0, 2.0]))


class TestPlaceholderLabeling:
    """The heuristic backend is a placeholder; callers must be able to tell."""

    image = np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)

    def test_default_backend_warns_once(self):
        from pyrobovision.perception import PlaceholderDepthWarning

        estimator = DepthEstimator()
        with pytest.warns(PlaceholderDepthWarning, match="model='midas'"):
            estimator.estimate_depth(self.image)

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", PlaceholderDepthWarning)
            estimator.estimate_depth(self.image)  # second call stays quiet

    def test_explicit_heuristic_does_not_warn(self):
        import warnings

        from pyrobovision import PlaceholderDepthWarning

        with warnings.catch_warnings():
            warnings.simplefilter("error", PlaceholderDepthWarning)
            depth_map = DepthEstimator(model="heuristic").estimate_depth(self.image)

        assert depth_map.backend == "heuristic"
        assert depth_map.is_placeholder

    def test_backend_survives_resampling_and_lidar_fusion(self):
        estimator = DepthEstimator(model="heuristic")
        estimator.set_calibration(fx=50, fy=50, cx=32, cy=24)
        depth_map = estimator.estimate_depth(self.image)

        assert depth_map.upsample(2).backend == "heuristic"
        assert depth_map.downsample(2).backend == "heuristic"

        fused = estimator.fuse_with_lidar(depth_map, np.array([[0.0, 0.0, 5.0]]))
        assert fused.backend == "heuristic+lidar"
        assert fused.is_placeholder

    def test_caller_built_map_is_unknown_not_placeholder(self):
        depth_map = DepthMap(
            data=np.ones((2, 2)), scale=1.0, shift=0.0, min_depth=0.1, max_depth=10.0
        )
        assert depth_map.backend == "unknown"
        assert not depth_map.is_placeholder


class _FakeHub:
    """Stands in for ``torch.hub``: records loads and, like MiDaS's own
    hubconf, makes a nested load of its backbone with no version."""

    def __init__(self, nested_repo="rwightman/gen-efficientnet-pytorch"):
        self.calls = []
        self.nested_repo = nested_repo

    def load(self, repo_or_dir, model, *args, **kwargs):
        self.calls.append((repo_or_dir, model, kwargs))
        if model == "MiDaS_small":
            self._torch.hub.load(self.nested_repo, "tf_efficientnet_lite3", pretrained=False)
            return _FakeModel()
        return object()


class _FakeModel:
    def eval(self):
        return self

    def to(self, device):
        return self


def _fake_torch(monkeypatch, hub):
    import sys
    import types

    torch = types.ModuleType("torch")
    torch.hub = hub
    hub._torch = torch
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


class TestMidasIsLoadedFromPinnedCode:
    def test_midas_and_its_backbone_load_from_fixed_commits(self, monkeypatch):
        from pyrobovision.perception import depth

        hub = _FakeHub()
        torch = _fake_torch(monkeypatch, hub)
        DepthEstimator(model="midas")._load_midas()

        (midas, midas_model, midas_kw), (backbone, _, backbone_kw) = hub.calls
        assert midas == "isl-org/MiDaS:" + depth._HUB_PINS["isl-org/midas"]
        assert midas_model == "MiDaS_small"
        assert backbone == (
            "rwightman/gen-efficientnet-pytorch:"
            + depth._HUB_PINS["rwightman/gen-efficientnet-pytorch"]
        )
        for kw in (midas_kw, backbone_kw):
            assert kw["trust_repo"] is True and kw["skip_validation"] is True
        # The wrapper is removed again afterwards.
        assert torch.hub.load == hub.load

    def test_an_unpinned_nested_repository_is_refused(self, monkeypatch):
        hub = _FakeHub(nested_repo="someone/else")
        _fake_torch(monkeypatch, hub)
        with pytest.raises(RuntimeError, match="unpinned"):
            DepthEstimator(model="midas")._load_midas()

    def test_a_different_ref_is_refused(self, monkeypatch):
        hub = _FakeHub(nested_repo="rwightman/gen-efficientnet-pytorch:master")
        _fake_torch(monkeypatch, hub)
        with pytest.raises(RuntimeError, match="unpinned"):
            DepthEstimator(model="midas")._load_midas()
