"""Regression tests: results must be computed from the inputs, not assumed."""

import math

import numpy as np
import pytest

from pyrobovision import (
    BBox3D,
    BehaviorAnalyzer,
    BehaviorCloningModel,
    BehaviorPattern,
    Box3DConverter,
    ByteTrackTracker,
    ConstantAccelerationModel,
    ConstraintChecker,
    GPSData,
    IMUData,
    Intent,
    IntentPredictor,
    LiDARProcessor,
    ModelOptimizer,
    MotionPattern,
    MOTTracker,
    OccupancyGridBuilder,
    PointCloud,
    PolicyNetwork,
    PolicyOptimizer,
    QuantizationConfig,
    SafetyValidator,
    SensorFusionEngine,
    Trainer,
    TrainingConfig,
    TracksExport,
)
from pyrobovision.eval.mot_metrics import Tracklet, evaluate
from pyrobovision.tracking.mot import Detection


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def box(center=(0, 0, 0), dims=(2, 2, 2), rotation=None):
    return BBox3D(np.array(center, float), np.array(dims, float), np.eye(3) if rotation is None else rotation, 1.0)


# --- behavior ---------------------------------------------------------------


def _track(analyzer, track_id, position, velocity, acceleration=(0, 0), frames=1):
    p, v, a = (np.array(x, float) for x in (position, velocity, acceleration))
    for f in range(frames):
        state = analyzer.update(track_id, np.array([p - v, p]), np.array([v, v]), np.array([a, a]), f)
    return state


@pytest.mark.parametrize(
    "p2, v2, expected",
    [
        ((10, 0), (-1, 0), True),  # head-on
        ((-10, 0), (-1, 0), False),  # moving apart
        ((10, 8), (-1, 0), False),  # passes 8 m to the side
        ((5, 0), (1, 0), False),  # same velocity
        ((5, 5), (0, -1), True),  # crossing paths
    ],
)
def test_collision_course_depends_on_geometry(p2, v2, expected):
    a = BehaviorAnalyzer(velocity_threshold=0.1)
    _track(a, 1, (0, 0), (1, 0))
    _track(a, 2, p2, v2)
    assert a.is_collision_course(1, 2, distance_threshold=2.0) is expected
    assert a.is_collision_course(1, 2, distance_threshold=2.0, max_time=0.5) is False


def test_braking_is_reported_through_update():
    a = BehaviorAnalyzer()
    state = _track(a, 1, (0, 0), (5, 0), acceleration=(-2, 0), frames=3)
    assert state.current_pattern is MotionPattern.DECELERATING
    assert state.current_behavior is BehaviorPattern.BRAKING_EVENT
    state = _track(a, 2, (0, 0), (5, 0), acceleration=(2, 0), frames=3)
    assert state.current_behavior is BehaviorPattern.ACCELERATION_EVENT


def test_heading_across_pi_is_not_a_turn():
    v = np.array([[-5, 0.05], [-5, -0.05], [-5, 0.05]])
    state = BehaviorAnalyzer().update(1, np.cumsum(v, axis=0), v, np.zeros((3, 2)), 0)
    assert state.current_pattern is MotionPattern.MOVING_STRAIGHT


def _path(headings, speed=1.0):
    v = speed * np.column_stack([np.cos(headings), np.sin(headings)])
    return np.cumsum(v, axis=0), v, np.zeros_like(v)


def test_lane_change_is_not_a_turn():
    s_curve = np.concatenate([np.zeros(3), np.full(8, 0.4), np.zeros(3)])
    turn = np.linspace(0, 1.5, 14)
    a = BehaviorAnalyzer(velocity_threshold=0.1)
    for f in range(12):
        lane = a.update(1, *_path(s_curve), f)
        a.update(2, *_path(turn), f)
    assert lane.current_behavior is BehaviorPattern.LANE_CHANGE
    assert a.detect_lane_change(1) and not a.detect_lane_change(2)


def test_pattern_duration_counts_frames():
    a = BehaviorAnalyzer()
    p, v, z = np.array([[0, 0], [5.0, 0]]), np.array([[5.0, 0], [5, 0]]), np.zeros((2, 2))
    for f in range(100, 105):
        a.update(1, p, v, z, f)
    assert a.get_motion_pattern_duration(1) == 5


# --- intent -----------------------------------------------------------------


def test_braking_intent_is_not_acceleration():
    out = dict(
        IntentPredictor().predict_multiple_intents(
            np.array([[0, 0], [5, 0]]), np.array([[5, 0], [5, 0]]), np.array([[-1.0, 0]]), np.array([0.0])
        )
    )
    assert Intent.DECELERATE in out and Intent.ACCELERATE not in out


def test_collision_intent_uses_direction():
    p = IntentPredictor()
    zero = np.zeros(2)
    hit, conf, _ = p.predict_collision_intent(zero, np.array([5.0, 0]), np.array([6.0, 0]), zero)
    assert hit and conf == pytest.approx(1 - 1 / 3)  # contact at 5 m / 5 m/s = 1 s of 3 s
    away, conf, reason = p.predict_collision_intent(zero, np.array([-5.0, 0]), np.array([6.0, 0]), zero)
    assert not away and conf == 1.0 and "6.00m" in reason


def test_head_on_evasion_moves_and_passing_obstacle_needs_none():
    p = IntentPredictor()
    zero = np.zeros(2)
    v = p.estimate_evasion_trajectory(zero, np.array([2.0, 0]), np.array([2.0, 0]), zero)
    assert np.linalg.norm(v) == pytest.approx(2.0) and v[0] == pytest.approx(0)
    assert p.estimate_evasion_trajectory(zero, np.array([-2.0, 0]), np.array([2.0, 0]), zero) is None
    stopped = p.estimate_evasion_trajectory(zero, zero, np.array([2.0, 0]), np.array([-3.0, 0]))
    assert np.linalg.norm(stopped) == pytest.approx(3.0)


# --- 3-D boxes --------------------------------------------------------------


def test_iou_matches_known_overlaps():
    assert box().intersection_over_union(box((1, 0, 0))) == pytest.approx(1 / 3)
    assert box().intersection_over_union(box((2.1, 0, 0))) == 0.0
    # a square and itself turned 45 degrees share a regular octagon
    octagon = 8 * (math.sqrt(2) - 1) * 2  # area times height
    assert box().intersection_volume(box(rotation=rot_z(math.pi / 4))) == pytest.approx(octagon, rel=1e-6)
    # turning both boxes together changes nothing
    r = rot_z(0.7)
    a, b = box(rotation=r), box(r @ np.array([1, 0, 0]), rotation=r)
    assert a.intersection_over_union(b) == pytest.approx(1 / 3)


def test_iou_agrees_with_sampling():
    rng = np.random.default_rng(0)
    a = box(dims=(4, 2, 1))
    b = box((0.5, 0.4, 0.1), (3, 2, 1), rot_z(0.5))
    pts = rng.uniform([-2, -1, -0.5], [2, 1, 0.5], (200_000, 3))
    inside = np.all(np.abs((pts - b.center) @ b.rotation) <= b.dimensions / 2, axis=1)
    assert a.intersection_volume(b) == pytest.approx(inside.mean() * a.volume(), rel=0.02)


def test_point_cloud_box_fits_a_rotated_object():
    rng = np.random.default_rng(1)
    local = rng.uniform([-3, -1, -0.5], [3, 1, 0.5], (4000, 3))
    r = rot_z(0.6)
    fitted = Box3DConverter().from_point_cloud(local @ r.T + [10, 5, 1])
    assert np.allclose(fitted.dimensions, [6, 2, 1], atol=0.15)
    assert np.allclose(fitted.center, [10, 5, 1], atol=0.1)
    assert np.linalg.det(fitted.rotation) == pytest.approx(1.0)
    assert fitted.intersection_over_union(box((10, 5, 1), (6, 2, 1), r)) > 0.9


def test_empty_cloud_has_no_volume():
    assert Box3DConverter().from_point_cloud(np.empty((0, 3))).volume() == 0.0


def test_length_is_measured_or_given_never_guessed():
    convert = lambda depth, **kw: Box3DConverter(np.eye(3)).from_2d_bbox_and_depth(  # noqa: E731
        np.array([100, 100, 200, 200]), depth, 500, 500, 320, 240, **kw
    )
    flat = np.full((480, 640), 5.0)
    assert convert(flat).dimensions[2] == 0.0
    assert convert(flat, length=4.0).dimensions[2] == 4.0
    assert convert(flat, length=4.0).center[2] == 7.0
    flat[:, 180:] = 50.0  # background behind the object must not count
    assert convert(flat).dimensions[2] == 0.0
    with pytest.raises(ValueError, match="no valid depth"):
        convert(np.zeros((480, 640)))


def test_grid_origin_accepts_an_array():
    assert np.allclose(OccupancyGridBuilder((10, 10), 1.0, origin=np.array([1.0, 2.0])).origin, [1, 2])


def test_normals_are_measured_or_nan():
    rng = np.random.default_rng(2)
    plane = np.column_stack([rng.uniform(size=(30, 2)), np.zeros(30)])
    normals = LiDARProcessor().compute_normals(PointCloud(points=plane), k=8)
    assert np.allclose(np.abs(normals), [0, 0, 1], atol=1e-6)
    line = np.column_stack([np.arange(5.0), np.zeros(5), np.zeros(5)])
    assert np.isnan(LiDARProcessor().compute_normals(PointCloud(points=line))).all()


# --- sensor fusion ----------------------------------------------------------


def _gps(t=0.0, east=0.0, north=0.0, accuracy=1.0, speed=float("nan"), heading=0.0):
    k = math.degrees(1 / 6371000.0)
    return GPSData(t, north * k, east * k, 0.0, speed, heading, accuracy)


def test_worse_gps_accuracy_is_trusted_less():
    shift = []
    for accuracy in (1.0, 10.0):
        e = SensorFusionEngine()
        shift.append(e.update_gps(_gps(east=10, accuracy=accuracy)).position[0])
    assert shift[0] > 5 * shift[1] > 0


def test_position_and_velocity_share_one_frame():
    e = SensorFusionEngine()
    s = e.update_gps(_gps(east=10, speed=5.0, heading=90.0))
    assert s.position[0] > 0 and abs(s.position[1]) < 1e-6
    assert s.velocity[0] > 0 and abs(s.velocity[1]) < 1e-6


def test_still_sensor_does_not_fall_and_history_is_not_aliased():
    e = SensorFusionEngine()
    for i in range(101):
        e.update_imu(IMUData(i * 0.01, np.array([1.0, 0, 9.80665]), np.zeros(3)))
    assert np.allclose(e.state.velocity, [1, 0, 0], atol=1e-9)
    assert np.allclose(e.state.position, [0.5, 0, 0], atol=1e-9)
    xs = [h["state"].position[0] for h in e.fusion_history]
    assert xs[0] == 0 and xs == sorted(xs) and xs[50] < xs[-1]


def test_gps_corrects_velocity_and_bounds_drift():
    e = SensorFusionEngine()
    for i in range(200):  # accelerometer bias of 0.2 m/s²; the robot stands still
        e.update_imu(IMUData(i * 0.05, np.array([0.2, 0, 9.80665]), np.zeros(3)))
        if i % 10 == 0:
            e.update_gps(_gps(i * 0.05, speed=0.0))
    assert abs(e.state.position[0]) < 1.0  # dead reckoning alone: 10 m
    assert np.all(np.linalg.eigvalsh(e.state.covariance) > 0)


def test_gyro_rates_are_body_rates():
    e = SensorFusionEngine()
    e.update_imu(IMUData(0.0, np.zeros(3), np.zeros(3)))
    e.update_imu(IMUData(1.0, np.zeros(3), np.array([math.pi / 2, 0, 0])))  # roll 90
    e.update_imu(IMUData(2.0, np.zeros(3), np.array([0, math.pi / 4, 0])))  # body y is now world z
    assert np.allclose(e.state.orientation, [math.pi / 2, 0, math.pi / 4], atol=1e-9)


def test_invalid_gps_accuracy_is_rejected():
    with pytest.raises(ValueError, match="accuracy"):
        SensorFusionEngine().update_gps(_gps(accuracy=0.0))


# --- learning ---------------------------------------------------------------


def test_policy_optimizer_learns_a_bandit():
    np.random.seed(0)
    policy = PolicyNetwork(obs_dim=2, action_dim=1, hidden_sizes=[16])
    opt = PolicyOptimizer(policy, learning_rate=0.01, entropy_coef=0.0)
    obs = np.ones((256, 2))
    for _ in range(80):
        mu, std = policy.forward_policy(obs)
        actions = mu + np.random.randn(256, 1) * std
        rewards = -((actions[:, 0] - 1.5) ** 2)
        opt.update(obs, actions, rewards, policy.forward_value(obs), np.ones(256), dones=np.ones(256))
    assert policy.forward_policy(obs[:1])[0][0, 0] == pytest.approx(1.5, abs=0.3)


def test_policy_gradient_matches_finite_differences():
    np.random.seed(3)
    policy = PolicyNetwork(3, 2, [5])
    opt = PolicyOptimizer(policy, entropy_coef=0.03, value_loss_coef=0.7)
    n = 12
    obs, act = np.random.randn(n, 3), np.random.randn(n, 2)
    adv, ret, w = np.random.randn(n), np.random.randn(n), np.full(n, 1 / n)
    old = policy.compute_log_probs(act, *policy.forward_policy(obs)) + 0.05 * np.random.randn(n)

    def total():
        policy.action_std = np.exp(policy.action_log_std)
        p, v, h, params, grads = opt._losses_and_gradients(obs, act, old, adv, ret, w)
        return p + 0.7 * v - 0.03 * h, params, grads

    _, params, grads = total()
    for param, grad in zip(params, grads):
        i = tuple(0 for _ in param.shape)
        param[i] += 1e-6
        up = total()[0]
        param[i] -= 2e-6
        down = total()[0]
        param[i] += 1e-6
        assert grad[i] == pytest.approx((up - down) / 2e-6, abs=1e-5)


def test_gae_stops_at_episode_end():
    opt = PolicyOptimizer(PolicyNetwork(1, 1, [2]))
    adv, _ = opt.compute_gae(np.array([0.0, 0, 5]), np.zeros(3), dones=np.array([0, 1, 1]))
    assert adv[0] == 0 and adv[1] == 0 and adv[2] == 5


def test_cloning_learns_and_dropout_is_off_for_prediction():
    np.random.seed(0)
    x = np.random.randn(256, 3)
    y = x @ np.array([[1.0, 0], [0, -1], [0.5, 0.5]])
    model = BehaviorCloningModel(3, 2, [32], learning_rate=0.05, use_dropout=True, dropout_rate=0.1)
    first = model.evaluate(x, y)[0]
    for _ in range(300):
        model.train_step(x, y)
    assert model.evaluate(x, y)[0] < 0.1 * first
    assert np.array_equal(model.predict(x), model.predict(x))


def test_trainer_uses_every_sample_and_reports_the_real_rate():
    seen = []

    class Spy(BehaviorCloningModel):
        def train_step(self, observations, actions, max_grad_norm=None):
            seen.append((len(observations), max_grad_norm, np.abs(actions[:, 0]).max()))
            return super().train_step(observations, actions, max_grad_norm)

    config = TrainingConfig(2, 2, batch_size=8, num_epochs=1, max_gradient_norm=0.25)
    trainer = Trainer(config, SafetyValidator(max_acceleration=1.0))
    actions = np.zeros((10, 2))
    actions[0, 0] = 9.0
    result = trainer.train(Spy(2, 2, learning_rate=0.007), np.zeros((10, 2)), actions)
    assert [s[0] for s in seen] == [8, 2]
    assert seen[0][1:] == (0.25, 1.0)
    log = result["training_history"][0]
    assert log["learning_rate"] == 0.007 and log["actions_corrected"] == 1
    assert np.isfinite(result["best_loss"])
    with pytest.raises(ValueError, match="no training samples"):
        trainer.train_epoch(Spy(2, 2), np.empty((0, 2)), np.empty((0, 2)), 0)


def test_config_round_trips_every_field(tmp_path):
    config = TrainingConfig(3, 1, max_gradient_norm=9.0, checkpoint_interval=2, entropy_coefficient=0.5)
    config.save(str(tmp_path / "c.json"))
    assert TrainingConfig.load(str(tmp_path / "c.json")) == config
    opt = config.policy_optimizer(PolicyNetwork(3, 1))
    assert (opt.max_grad_norm, opt.entropy_coef) == (9.0, 0.5)


# --- safety -----------------------------------------------------------------


def test_missing_measurements_are_not_safe():
    v = SafetyValidator()
    state = {"speed": 5.0}
    ok, violations = v.validate_action(np.array([1.0, 0.0]), state)
    assert not ok and "measurement missing" in violations[0].message
    assert state == {"speed": 5.0}  # the caller's state is untouched
    with pytest.raises(KeyError):
        ConstraintChecker().check_constraint("typo", {})


def test_correction_brakes_for_obstacles_and_speed():
    v = SafetyValidator()
    act = np.array([3.0, 60.0])
    near = v.correct_action(act, {"speed": 5.0, "min_distance_to_obstacle": 0.5})
    assert list(near) == [-5.0, 45.0]
    fast = v.correct_action(act, {"speed": 40.0, "min_distance_to_obstacle": 50.0})
    assert fast[0] == 0.0
    fine = v.correct_action(np.array([3.0, 6.0]), {"speed": 5.0, "min_distance_to_obstacle": 50.0})
    assert list(fine) == [3.0, 6.0]


# --- tracking and scores ----------------------------------------------------


def _det(x, y=0.0, size=20.0, conf=0.9):
    return Detection(np.array([x, y, x + size, y + size]), conf)


@pytest.mark.parametrize("cls", [MOTTracker, ByteTrackTracker])
def test_min_hits_is_respected(cls):
    t = cls(min_hits=5)
    counts = [len(t.update([_det(10)])) for _ in range(6)]
    assert counts == [0, 0, 0, 0, 1, 1]


@pytest.mark.parametrize("cls", [MOTTracker, ByteTrackTracker])
def test_a_moving_object_keeps_its_id_through_a_gap(cls):
    t = cls()
    for i in range(20):
        t.update([_det(8.0 * i)])
    for _ in range(4):
        t.update([])
    t.update([_det(8.0 * 24)])  # 40 px on: no overlap with the last seen box
    assert [tr.track_id for tr in t.get_all_tracks()] == [1]
    assert t.get_all_tracks()[0].hit_streak == 1


def test_acceleration_model_is_exact_and_independent_of_dt():
    x = np.arange(6.0) ** 2
    path = np.column_stack([x, np.zeros(6)])
    m = ConstantAccelerationModel()
    for dt in (1.0, 0.1):
        assert np.allclose(m.predict_trajectory(path[:3], 3, dt), path[3:])


def test_scores_with_nothing_matched_are_not_perfect():
    gt = [Tracklet("a", {0: np.array([0, 0, 10, 10.0])})]
    m = evaluate(gt, [])
    assert m["mean_center_error_px"] is None and m["mota"] == 0.0 and m["idf1"] == 0.0
    ghost = [Tracklet(1, {0: np.array([0, 0, 10, 10.0]), 5: np.array([0, 0, 10, 10.0])})]
    m = evaluate(gt, ghost)
    assert (m["tp"], m["fp"], m["precision"]) == (1, 1, 0.5)
    assert m["mota"] == 0.0 and m["idf1"] == pytest.approx(2 / 3)


def test_idf1_and_mota_with_an_identity_switch():
    b = np.array([0, 0, 10, 10.0])
    gt = [Tracklet("a", {i: b for i in range(10)})]
    pred = [Tracklet(1, {i: b for i in range(6)}), Tracklet(2, {i: b for i in range(6, 10)})]
    m = evaluate(gt, pred)
    assert m["mota"] == pytest.approx(0.9) and m["idf1"] == pytest.approx(0.6)


def test_tracks_export_does_not_invent_a_clock():
    with pytest.raises(ValueError, match="timestamp_ns"):
        TracksExport("c").add_frame([])
    e = TracksExport("c", fps=10)
    e.add_frame([])
    assert e.add_frame([])["timestampNs"] == 100_000_000


# --- model optimization -----------------------------------------------------


def _model(torch):
    return torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(), torch.nn.Linear(256, 8))


@pytest.mark.parametrize(
    "config, low, high",
    [
        (QuantizationConfig(dynamic=True), 3.0, 4.1),
        (QuantizationConfig(), 2.4, 4.1),
        (QuantizationConfig(per_channel=False), 2.4, 4.1),
        (QuantizationConfig(quantization_type="float16"), 1.8, 2.1),
    ],
)
def test_quantization_runs_and_measures_size(config, low, high):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = _model(torch)
    opt = ModelOptimizer(model)
    x = np.random.default_rng(0).normal(size=(32, 64)).astype(np.float32)
    out = opt.quantize_model(config, x)
    assert low < out["model_size_reduction"] < high
    assert out["original_size_bytes"] > out["quantized_size_bytes"]
    assert model[0].weight.dtype == torch.float32  # the original is untouched
    if config.quantization_type == "int8":
        with torch.no_grad():
            a, b = model(torch.from_numpy(x)), opt.quantized_model(torch.from_numpy(x))
        assert float((a - b).abs().max()) < 0.2


def test_quantization_refuses_what_it_cannot_do():
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="calibration_data"):
        ModelOptimizer(_model(torch)).quantize_model(QuantizationConfig())
    with pytest.raises(ValueError, match="int16"):
        ModelOptimizer(_model(torch)).quantize_model(QuantizationConfig(quantization_type="int16"))


def test_tensorrt_builds_the_parsed_network(tmp_path, monkeypatch):
    """Stand-in for TensorRT (needs an NVIDIA GPU): the parsed network must be the one built."""
    import sys
    import types

    class Net:
        parsed = None

    class Builder:
        def __init__(self, logger): ...
        def create_network(self, flags=0):
            return Net()
        def create_builder_config(self):
            return types.SimpleNamespace(set_memory_pool_limit=lambda *a: None)
        def build_serialized_network(self, network, config):
            return network.parsed

    class Parser:
        def __init__(self, network, logger):
            self.network = network
        def parse(self, data):
            self.network.parsed = b"engine:" + data
            return True

    class Logger:
        WARNING = 0
        def __init__(self, level): ...

    fake = types.SimpleNamespace(
        Logger=Logger, Builder=Builder, OnnxParser=Parser, MemoryPoolType=types.SimpleNamespace(WORKSPACE=0)
    )
    monkeypatch.setitem(sys.modules, "tensorrt", fake)
    (tmp_path / "m.onnx").write_bytes(b"model")
    ModelOptimizer().export_to_tensorrt(str(tmp_path / "m.onnx"), str(tmp_path / "m.engine"))
    assert (tmp_path / "m.engine").read_bytes() == b"engine:model"
