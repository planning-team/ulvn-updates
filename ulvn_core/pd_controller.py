"""Pure NumPy/math PD velocity controller for ViNT / NoMaD local waypoints.

Intentionally free of ROS and PyTorch dependencies so control math can be
validated offline and executed inside the lightweight Pixi ROS 2 environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import numpy as np


def clip_angle(theta: float) -> float:
    """Wrap an angle in radians into (-pi, pi]."""

    wrapped = (float(theta) + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped <= -math.pi:
        wrapped += 2.0 * math.pi
    return 0.0 if wrapped == 0.0 else float(wrapped)


@dataclass
class PDControllerConfig:
    """Configuration for ego-frame waypoint-to-Twist (v, w) PD tracking."""

    max_v: float = 0.3
    max_w: float = 0.4
    frame_rate: float = 4.0
    eps: float = 1e-8
    preserve_curvature: bool = True
    reverse_mode: bool = False

    def __post_init__(self) -> None:
        self.max_v = float(self.max_v)
        self.max_w = float(self.max_w)
        self.frame_rate = float(self.frame_rate)
        self.eps = float(self.eps)
        self.preserve_curvature = bool(self.preserve_curvature)
        self.reverse_mode = bool(self.reverse_mode)
        if self.max_v < 0.0:
            raise ValueError(f"max_v must be >= 0.0, got {self.max_v}")
        if self.max_w < 0.0:
            raise ValueError(f"max_w must be >= 0.0, got {self.max_w}")
        if self.frame_rate <= 0.0:
            raise ValueError(f"frame_rate must be > 0.0, got {self.frame_rate}")
        if self.eps < 0.0:
            raise ValueError(f"eps must be >= 0.0, got {self.eps}")

    @property
    def dt(self) -> float:
        return 1.0 / self.frame_rate


def compute_pd_velocity(
    waypoint: Union[Sequence[float], np.ndarray],
    config: Optional[PDControllerConfig] = None,
) -> Tuple[float, float]:
    """Convert a 2D [dx, dy] or 4D [dx, dy, hx, hy] metric ego waypoint into (v, w).

    Coordinate convention (REP-103 `base_link`):
      - `dx`: forward distance in meters (+X forward)
      - `dy`: lateral distance in meters (+Y left)
      - `(hx, hy)`: optional desired heading unit vector `(cos(dyaw), sin(dyaw))`
      - Returns `(v, w)` in `(m/s, rad/s)` (`+w` counter-clockwise).
    """

    cfg = config if config is not None else PDControllerConfig()
    wp = np.asarray(waypoint, dtype=np.float64).reshape(-1)
    if wp.size not in (2, 4):
        raise ValueError(f"Waypoint must have 2 ([dx, dy]) or 4 ([dx, dy, hx, hy]) elements, got {wp.size}")
    if not np.all(np.isfinite(wp)):
        raise ValueError(f"Waypoint contains non-finite values: {wp.tolist()}")

    dt = cfg.dt
    dx = float(wp[0])
    dy = float(wp[1])

    if abs(dx) < cfg.eps and abs(dy) < cfg.eps:
        v = 0.0
        if wp.size == 4:
            hx, hy = float(wp[2]), float(wp[3])
            if abs(hx) < cfg.eps and abs(hy) < cfg.eps:
                w = 0.0
            else:
                w = clip_angle(math.atan2(hy, hx)) / dt
        else:
            w = 0.0
    elif abs(dx) < cfg.eps:
        v = 0.0
        w = math.copysign(math.pi / (2.0 * dt), dy)
    else:
        v = dx / dt
        # Identical to atan(dy / dx) for all dx > 0, while avoiding wrong-way
        # sign inversion if a noisy sample predicts dx < 0.
        w = math.atan2(dy, dx) / dt

    v = min(max(v, 0.0), cfg.max_v)

    if cfg.preserve_curvature:
        if cfg.max_w <= 0.0:
            if abs(w) > 0.0:
                v = 0.0
            w = 0.0
        elif abs(w) > cfg.max_w:
            scale = cfg.max_w / abs(w)
            v *= scale
            w = math.copysign(cfg.max_w, w)
    else:
        w = min(max(w, -cfg.max_w), cfg.max_w)

    if cfg.reverse_mode and v != 0.0:
        v = -v

    v = 0.0 if v == 0.0 else float(v)
    w = 0.0 if w == 0.0 else float(w)
    return v, w


class PDController:
    """Stateful waypoint tracker with goal-reached latching and watchdog timeout."""

    def __init__(self, config: Optional[PDControllerConfig] = None) -> None:
        self.config = config if config is not None else PDControllerConfig()
        self._latest_waypoint: Optional[np.ndarray] = None
        self._latest_timestamp: Optional[float] = None
        self._ever_received_waypoint: bool = False
        self.goal_reached: bool = False

    @property
    def has_received_waypoint(self) -> bool:
        return self._ever_received_waypoint

    @property
    def latest_waypoint(self) -> Optional[np.ndarray]:
        return None if self._latest_waypoint is None else self._latest_waypoint.copy()

    def update_waypoint(
        self,
        waypoint: Union[Sequence[float], np.ndarray],
        timestamp: float,
    ) -> None:
        wp = np.asarray(waypoint, dtype=np.float64).reshape(-1)
        if wp.size not in (2, 4):
            raise ValueError(f"Waypoint must have 2 or 4 elements, got {wp.size}")
        if not np.all(np.isfinite(wp)):
            raise ValueError(f"Waypoint contains non-finite values: {wp.tolist()}")
        self._latest_waypoint = wp.copy()
        self._latest_timestamp = float(timestamp)
        self._ever_received_waypoint = True

    def clear_waypoint(self) -> None:
        self._latest_waypoint = None
        self._latest_timestamp = None

    def set_goal_reached(self, reached: bool) -> None:
        self.goal_reached = bool(reached)

    def reset(self) -> None:
        self.clear_waypoint()
        self._ever_received_waypoint = False
        self.goal_reached = False

    def is_waypoint_valid(self, now: float, timeout_sec: float) -> bool:
        if self._latest_waypoint is None or self._latest_timestamp is None:
            return False
        if timeout_sec <= 0.0:
            return True
        return (float(now) - self._latest_timestamp) <= float(timeout_sec)

    def step(
        self,
        now: float,
        *,
        timeout_sec: float = 1.0,
        stop_on_goal_reached: bool = True,
    ) -> Tuple[float, float]:
        if stop_on_goal_reached and self.goal_reached:
            return 0.0, 0.0
        if not self.is_waypoint_valid(now, timeout_sec):
            return 0.0, 0.0
        assert self._latest_waypoint is not None
        return compute_pd_velocity(self._latest_waypoint, self.config)
