"""Pure-NumPy unit tests for ulvn_core.trajectory_controller (no ROS or PyTorch required)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ulvn_core.trajectory_controller import (
    TrajectoryController,
    TrajectoryControllerConfig,
    compute_trajectory_velocity,
)


def _make_arc_trajectory_m(
    radius_m: float,
    step_arc_m: float = 0.145,
    n_steps: int = 8,
    sign: float = 1.0,
) -> np.ndarray:
    """Build an exact constant-curvature 4D [x, y, cos(dyaw), sin(dyaw)] trajectory in base_link."""

    traj = np.zeros((n_steps, 4), dtype=np.float64)
    for k in range(n_steps):
        s = (k + 1) * step_arc_m
        theta = sign * (s / radius_m)
        x = radius_m * math.sin(abs(theta))
        y = sign * radius_m * (1.0 - math.cos(abs(theta)))
        traj[k] = [x, y, math.cos(theta), math.sin(theta)]
    return traj


def test_spatial_curvature_invariance_across_max_v() -> None:
    """Increasing max_v from 0.30 to 0.60 must preserve spatial turning radius R = v / w."""
    radius_m = 1.20  # kappa = 0.833 m^-1 -> at v=0.60, w=0.50 < max_w=0.80
    traj = _make_arc_trajectory_m(radius_m=radius_m, step_arc_m=0.15)

    for vmax in (0.30, 0.45, 0.60):
        cfg = TrajectoryControllerConfig(
            max_v=vmax,
            max_w=0.80,
            nominal_step_dist_m=0.14,
            lookahead_dist_m=0.42,
            heading_blend=0.35,
        )
        v, w = compute_trajectory_velocity(traj, cfg)
        assert v == pytest.approx(vmax, rel=1e-3)
        assert (v / w) == pytest.approx(radius_m, rel=0.03)


def test_proportional_braking_vs_constant_and_legacy_pd_modes() -> None:
    """When LoGoNav shortens predicted step spacing near an obstacle, proportional mode brakes smoothly."""
    # Open space: raw step ~1.20 * 0.125m = 0.15m/step (> nominal 0.14m) -> 100% max_v
    open_traj = np.array([[(k + 1) * 0.15, 0.0, 1.0, 0.0] for k in range(8)], dtype=np.float64)
    # Obstacle ahead: raw step drops by ~50% to 0.07m/step (wp2_x = 0.21m vs nominal 0.42m) -> 50% max_v
    brake_traj = np.array([[(k + 1) * 0.07, 0.0, 1.0, 0.0] for k in range(8)], dtype=np.float64)

    cfg_prop = TrajectoryControllerConfig(
        max_v=0.50,
        max_w=0.80,
        nominal_step_dist_m=0.14,
        speed_mode="proportional",
    )
    v_open, w_open = compute_trajectory_velocity(open_traj, cfg_prop)
    v_brake, w_brake = compute_trajectory_velocity(brake_traj, cfg_prop)
    assert v_open == pytest.approx(0.50)
    assert w_open == 0.0
    assert v_brake == pytest.approx(0.25, rel=1e-3)
    assert w_brake == 0.0

    # Rollback to constant mode ignores braking
    cfg_const = TrajectoryControllerConfig(
        max_v=0.50,
        max_w=0.80,
        nominal_step_dist_m=0.14,
        speed_mode="constant",
    )
    v_const, _ = compute_trajectory_velocity(brake_traj, cfg_const)
    assert v_const == pytest.approx(0.50)


def test_4d_heading_blend_initiates_scurve_turn_earlier() -> None:
    """When chord angle at wp2 is tiny (+1.7 deg) but predicted yaw (hx, hy) is +18 deg (Run 4 step 46), heading_blend boosts w."""
    dyaw = math.radians(18.0)
    scurve_traj = np.array(
        [
            [0.12, 0.001, 1.0, 0.0],
            [0.25, 0.004, math.cos(0.5 * dyaw), math.sin(0.5 * dyaw)],
            [0.38, 0.011, math.cos(dyaw), math.sin(dyaw)],
            [0.52, 0.060, math.cos(1.3 * dyaw), math.sin(1.3 * dyaw)],
        ],
        dtype=np.float64,
    )

    cfg_pos_only = TrajectoryControllerConfig(
        max_v=0.45,
        max_w=0.80,
        target_mode="index",
        waypoint_idx=2,
        heading_blend=0.0,
    )
    cfg_blended = TrajectoryControllerConfig(
        max_v=0.45,
        max_w=0.80,
        target_mode="index",
        waypoint_idx=2,
        heading_blend=0.40,
    )
    _, w_pos = compute_trajectory_velocity(scurve_traj, cfg_pos_only)
    _, w_blend = compute_trajectory_velocity(scurve_traj, cfg_blended)
    assert w_blend > 2.0 * w_pos

    # 2D-only trajectory [N, 2] automatically ignores heading_blend
    _, w_2d = compute_trajectory_velocity(scurve_traj[:, :2], cfg_blended)
    assert w_2d == pytest.approx(w_pos, rel=1e-5)


def test_odom_anchoring_damps_inter_plan_rotation_and_compensates_obs_latency() -> None:
    """As /odom rotates toward the planned trajectory between visual updates, angular command w decays smoothly."""
    cfg = TrajectoryControllerConfig(
        max_v=0.45,
        max_w=0.80,
        lookahead_dist_m=0.42,
        heading_blend=0.35,
        use_odom_anchoring=True,
    )
    ctrl = TrajectoryController(cfg)

    # Robot was at yaw=0.0 at camera capture t_hdr=100.00s, had rotated to +5 deg by inference completion t_hdr=100.08s
    ctrl.update_odom(x=0.0, y=0.0, yaw=0.0, timestamp=10.00, header_timestamp=100.00)
    ctrl.update_odom(
        x=0.03,
        y=0.002,
        yaw=math.radians(5.0),
        timestamp=10.08,
        header_timestamp=100.08,
    )

    # Trajectory captured at t_hdr=100.00s turns left (R = 1.0 m)
    traj = _make_arc_trajectory_m(radius_m=1.0, step_arc_m=0.15, sign=1.0)
    ctrl.update_trajectory(traj, timestamp=10.08, obs_timestamp=100.00)

    v1, w1 = ctrl.step(now=10.08)
    assert v1 > 0.30
    assert w1 > 0.20

    # 150 ms later, robot has rotated further left along the arc -> remaining turn rate w2 decreases
    ctrl.update_odom(
        x=0.10,
        y=0.015,
        yaw=math.radians(16.0),
        timestamp=10.23,
        header_timestamp=100.23,
    )
    _, w2 = ctrl.step(now=10.23)
    assert w2 < w1

    # Watchdog & goal-reached stop
    ctrl.set_goal_reached(True)
    assert ctrl.step(now=10.25) == (0.0, 0.0)
    ctrl.set_goal_reached(False)
    assert ctrl.step(now=11.50, timeout_sec=1.0) == (0.0, 0.0)


def test_curvature_preservation_and_zero_and_reverse_edge_cases() -> None:
    cfg = TrajectoryControllerConfig(max_v=0.60, max_w=0.80, preserve_curvature=True)
    # Tight R = 0.40 m turn -> kappa = 2.5 m^-1 -> raw w at 0.60 m/s is 1.50 > 0.80 -> v slows to 0.32 m/s!
    tight_traj = _make_arc_trajectory_m(radius_m=0.40, step_arc_m=0.14, sign=-1.0)
    v, w = compute_trajectory_velocity(tight_traj, cfg)
    assert w == pytest.approx(-0.80)
    assert v == pytest.approx(0.32, rel=0.05)

    # Zero 4D waypoint with pure yaw alignment rotates in place
    yaw = -0.15
    v0, w0 = compute_trajectory_velocity([0.0, 0.0, math.cos(yaw), math.sin(yaw)], cfg)
    assert v0 == 0.0
    assert w0 == pytest.approx(yaw / cfg.step_dt_sec)

    # Reverse mode flips linear speed sign
    cfg_rev = TrajectoryControllerConfig(max_v=0.40, max_w=0.80, reverse_mode=True)
    vr, wr = compute_trajectory_velocity([[0.15, 0.0], [0.30, 0.0], [0.45, 0.0]], cfg_rev)
    assert vr == pytest.approx(-0.40)
    assert wr == 0.0
