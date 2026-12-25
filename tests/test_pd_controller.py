"""Pure-NumPy unit tests for ulvn_core.pd_controller (no ROS or PyTorch required)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ulvn_core.pd_controller import (
    PDController,
    PDControllerConfig,
    clip_angle,
    compute_pd_velocity,
)


def test_clip_angle_wrapping() -> None:
    assert clip_angle(0.0) == pytest.approx(0.0)
    assert clip_angle(math.pi) == pytest.approx(math.pi)
    assert clip_angle(-math.pi) == pytest.approx(math.pi)
    assert clip_angle(3.0 * math.pi / 2.0) == pytest.approx(-math.pi / 2.0)
    assert clip_angle(-3.0 * math.pi / 2.0) == pytest.approx(math.pi / 2.0)


def test_pd_controller_straight_and_gentle_turn() -> None:
    cfg = PDControllerConfig(max_v=0.45, max_w=0.80, frame_rate=4.0, preserve_curvature=True)
    # dt = 0.25s; dx = 0.10m, dy = 0.0 -> v = 0.40 m/s, w = 0.0 rad/s
    v, w = compute_pd_velocity([0.10, 0.0], cfg)
    assert v == pytest.approx(0.40)
    assert w == pytest.approx(0.0)

    # Gentle left arc within bounds: dx = 0.10, dy = 0.01 -> atan2(0.01, 0.10)/0.25 = 0.3987 rad/s < 0.80
    v2, w2 = compute_pd_velocity([0.10, 0.01], cfg)
    assert v2 == pytest.approx(0.40)
    assert w2 == pytest.approx(math.atan2(0.01, 0.10) / 0.25)


def test_pd_controller_curvature_preserving_vs_independent_clip() -> None:
    # Sharp left turn: dx = 0.20, dy = 0.20, dt = 0.25 -> raw v = 0.80 (clamped to 0.30), raw w = pi/4 / 0.25 = pi (~3.1416)
    cfg_curv = PDControllerConfig(max_v=0.30, max_w=0.40, frame_rate=4.0, preserve_curvature=True)
    v_curv, w_curv = compute_pd_velocity([0.20, 0.20], cfg_curv)
    raw_w = (math.pi / 4.0) / 0.25
    expected_scale = 0.40 / raw_w
    assert w_curv == pytest.approx(0.40)
    assert v_curv == pytest.approx(0.30 * expected_scale)
    # Turning radius v / w matches post-v-clamp ratio 0.30 / raw_w
    assert (v_curv / w_curv) == pytest.approx(0.30 / raw_w)

    cfg_indep = PDControllerConfig(max_v=0.30, max_w=0.40, frame_rate=4.0, preserve_curvature=False)
    v_ind, w_ind = compute_pd_velocity([0.20, 0.20], cfg_indep)
    assert v_ind == pytest.approx(0.30)
    assert w_ind == pytest.approx(0.40)


def test_pd_controller_zero_and_4d_heading_and_pure_lateral() -> None:
    cfg = PDControllerConfig(max_v=0.30, max_w=0.50, frame_rate=4.0)
    # 2D near-zero [0, 1e-12] must NOT trigger full-speed in-place spin
    assert compute_pd_velocity([0.0, 0.0], cfg) == (0.0, 0.0)
    assert compute_pd_velocity([0.0, 1e-12], cfg) == (0.0, 0.0)

    # 4D zero translation with desired 0.1 rad left yaw -> rotates in place at 0.1 / 0.25 = 0.4 rad/s
    yaw = 0.1
    v4, w4 = compute_pd_velocity([0.0, 0.0, math.cos(yaw), math.sin(yaw)], cfg)
    assert v4 == 0.0
    assert w4 == pytest.approx(0.4)

    # Pure lateral waypoint (dx=0, dy=-0.15 right) -> v=0, w=-max_w
    v_lat, w_lat = compute_pd_velocity([0.0, -0.15], cfg)
    assert v_lat == 0.0
    assert w_lat == pytest.approx(-0.50)

    # Negative dx with positive dy (behind & left) must turn LEFT (+w), not right (-w)
    v_back, w_back = compute_pd_velocity([-0.05, 0.20], cfg)
    assert v_back == 0.0
    assert w_back == pytest.approx(0.50)


def test_pd_controller_reverse_mode_and_validation() -> None:
    cfg_rev = PDControllerConfig(max_v=0.30, max_w=0.40, frame_rate=4.0, reverse_mode=True)
    v, w = compute_pd_velocity([0.05, 0.0], cfg_rev)
    assert v == pytest.approx(-0.20)
    assert w == 0.0

    with pytest.raises(ValueError):
        compute_pd_velocity([0.1, 0.2, 0.3], cfg_rev)
    with pytest.raises(ValueError):
        compute_pd_velocity([float("nan"), 0.0], cfg_rev)


def test_stateful_pd_controller_watchdog_and_goal_latch() -> None:
    ctrl = PDController(PDControllerConfig(max_v=0.30, max_w=0.40, frame_rate=4.0))
    # Before any waypoint arrives -> zero
    assert ctrl.step(now=10.0, timeout_sec=1.0) == (0.0, 0.0)

    ctrl.update_waypoint(np.array([0.05, 0.0], dtype=np.float32), timestamp=10.0)
    assert ctrl.step(now=10.5, timeout_sec=1.0) == pytest.approx((0.20, 0.0))

    # Goal reached overrides active waypoint
    ctrl.set_goal_reached(True)
    assert ctrl.step(now=10.6, timeout_sec=1.0) == (0.0, 0.0)

    # New goal clears reached flag -> resumes while within timeout
    ctrl.set_goal_reached(False)
    assert ctrl.step(now=10.8, timeout_sec=1.0) == pytest.approx((0.20, 0.0))

    # Watchdog timeout (>1.0s since t=10.0) -> zero
    assert ctrl.step(now=11.05, timeout_sec=1.0) == (0.0, 0.0)
