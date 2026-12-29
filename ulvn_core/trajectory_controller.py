"""Pure-NumPy /odom-anchored Pure-Pursuit + heading trajectory controller.

Intentionally free of ROS and PyTorch dependencies so trajectory tracking,
multi-step proportional speed modulation, 4D heading blending, and odometry
anchoring can be validated offline and reused across LoGoNav, ViNT, NoMaD,
and FlowNav inside the lightweight Pixi ROS 2 environment.

The legacy ego-waypoint PD controller in ``ulvn_core.pd_controller`` is kept
unchanged for backward compatibility and A/B rollback.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Sequence, Tuple, Union

import numpy as np

from .pd_controller import clip_angle

VALID_TARGET_MODES = ("lookahead", "index")
VALID_SPEED_MODES = ("proportional", "constant", "legacy_pd")


@dataclass(frozen=True)
class OdomPose:
    """Planar 2D odometry pose sample in a fixed local world frame (e.g. ``odom``)."""

    timestamp: float
    x: float
    y: float
    yaw: float
    header_timestamp: Optional[float] = None


@dataclass
class TrajectoryControllerConfig:
    """Configuration for multi-step trajectory tracking into ``(v, w)`` Twist commands."""

    max_v: float = 0.45
    max_w: float = 0.80
    step_dt_sec: float = 0.30
    nominal_step_dist_m: float = 0.14
    target_mode: str = "lookahead"
    lookahead_dist_m: float = 0.42
    waypoint_idx: int = 2
    speed_horizon_idx: int = 2
    speed_mode: str = "proportional"
    min_speed_scale: float = 0.0
    heading_blend: float = 0.35
    use_odom_anchoring: bool = True
    max_odom_age_sec: float = 2.0
    preserve_curvature: bool = True
    pivot_angle_rad: float = 0.35
    pivot_speed_floor: float = 0.20
    angular_smoothing_alpha: float = 0.0
    reverse_mode: bool = False
    eps: float = 1e-8

    def __post_init__(self) -> None:
        self.max_v = float(self.max_v)
        self.max_w = float(self.max_w)
        self.step_dt_sec = float(self.step_dt_sec)
        self.nominal_step_dist_m = float(self.nominal_step_dist_m)
        self.target_mode = str(self.target_mode).strip().lower()
        self.lookahead_dist_m = float(self.lookahead_dist_m)
        self.waypoint_idx = int(self.waypoint_idx)
        self.speed_horizon_idx = int(self.speed_horizon_idx)
        self.speed_mode = str(self.speed_mode).strip().lower()
        self.min_speed_scale = float(self.min_speed_scale)
        self.heading_blend = float(self.heading_blend)
        self.use_odom_anchoring = bool(self.use_odom_anchoring)
        self.max_odom_age_sec = float(self.max_odom_age_sec)
        self.preserve_curvature = bool(self.preserve_curvature)
        self.pivot_angle_rad = float(self.pivot_angle_rad)
        self.pivot_speed_floor = float(self.pivot_speed_floor)
        self.angular_smoothing_alpha = float(self.angular_smoothing_alpha)
        self.reverse_mode = bool(self.reverse_mode)
        self.eps = float(self.eps)

        if self.max_v < 0.0:
            raise ValueError(f"max_v must be >= 0.0, got {self.max_v}")
        if self.max_w < 0.0:
            raise ValueError(f"max_w must be >= 0.0, got {self.max_w}")
        if self.step_dt_sec <= 0.0:
            raise ValueError(f"step_dt_sec must be > 0.0, got {self.step_dt_sec}")
        if self.nominal_step_dist_m <= 0.0:
            raise ValueError(f"nominal_step_dist_m must be > 0.0, got {self.nominal_step_dist_m}")
        if self.target_mode not in VALID_TARGET_MODES:
            raise ValueError(
                f"target_mode must be one of {VALID_TARGET_MODES}, got {self.target_mode!r}"
            )
        if self.lookahead_dist_m <= 0.0:
            raise ValueError(f"lookahead_dist_m must be > 0.0, got {self.lookahead_dist_m}")
        if self.waypoint_idx < 0:
            raise ValueError(f"waypoint_idx must be >= 0, got {self.waypoint_idx}")
        if self.speed_horizon_idx < 0:
            raise ValueError(f"speed_horizon_idx must be >= 0, got {self.speed_horizon_idx}")
        if self.speed_mode not in VALID_SPEED_MODES:
            raise ValueError(
                f"speed_mode must be one of {VALID_SPEED_MODES}, got {self.speed_mode!r}"
            )
        if not (0.0 <= self.min_speed_scale <= 1.0):
            raise ValueError(f"min_speed_scale must be in [0, 1], got {self.min_speed_scale}")
        if not (0.0 <= self.heading_blend <= 1.0):
            raise ValueError(f"heading_blend must be in [0, 1], got {self.heading_blend}")
        if not (0.0 <= self.angular_smoothing_alpha < 1.0):
            raise ValueError(
                f"angular_smoothing_alpha must be in [0, 1), got {self.angular_smoothing_alpha}"
            )
        if self.eps < 0.0:
            raise ValueError(f"eps must be >= 0.0, got {self.eps}")


def _normalize_trajectory_array(
    trajectory: Union[Sequence[float], Sequence[Sequence[float]], np.ndarray],
    *,
    has_heading: Optional[bool] = None,
) -> Tuple[np.ndarray, bool]:
    """Validate and convert an input waypoint or trajectory into ``([N, 3], explicit_heading)``.

    Accepted shapes:
      - 1D ``[dx, dy]`` or ``[dx, dy, hx, hy]`` -> single-point trajectory ``[1, 3]``
      - 2D ``[N, 2]`` (``[x, y]``) -> ``[N, 3]`` with finite-difference tangent yaw, ``explicit_heading=False``
      - 2D ``[N, 3]`` (``[x, y, yaw_rad]``) -> ``[N, 3]``, ``explicit_heading=True`` (unless ``has_heading=False``)
      - 2D ``[N, 4]`` (``[x, y, cos(yaw), sin(yaw)]``) -> ``[N, 3]``, ``explicit_heading=True``
    """

    arr = np.asarray(trajectory, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size == 2:
            arr = arr.reshape(1, 2)
        elif arr.size == 4:
            arr = arr.reshape(1, 4)
        elif arr.size == 3:
            arr = arr.reshape(1, 3)
        else:
            raise ValueError(
                f"1D trajectory must have 2, 3, or 4 elements, got shape {arr.shape}"
            )
    elif arr.ndim != 2:
        raise ValueError(f"Trajectory must be 1D or 2D array, got shape {arr.shape}")

    if arr.shape[0] < 1:
        raise ValueError("Trajectory must contain at least 1 waypoint.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Trajectory contains non-finite values.")

    n_pts, n_cols = arr.shape
    out = np.zeros((n_pts, 3), dtype=np.float64)
    out[:, :2] = arr[:, :2]

    if n_cols == 2:
        # Synthesize path tangent headings from finite differences starting at (0, 0)
        prev_x, prev_y = 0.0, 0.0
        last_yaw = 0.0
        for i in range(n_pts):
            ddx = float(out[i, 0]) - prev_x
            ddy = float(out[i, 1]) - prev_y
            if math.hypot(ddx, ddy) > 1e-8:
                last_yaw = math.atan2(ddy, ddx)
            out[i, 2] = last_yaw
            prev_x, prev_y = float(out[i, 0]), float(out[i, 1])
        explicit = False if has_heading is None else bool(has_heading)
    elif n_cols == 3:
        out[:, 2] = np.asarray([clip_angle(a) for a in arr[:, 2]], dtype=np.float64)
        explicit = True if has_heading is None else bool(has_heading)
    elif n_cols == 4:
        yaws = []
        for i in range(n_pts):
            hx, hy = float(arr[i, 2]), float(arr[i, 3])
            if abs(hx) < 1e-12 and abs(hy) < 1e-12:
                yaws.append(math.atan2(float(out[i, 1]), float(out[i, 0])))
            else:
                yaws.append(clip_angle(math.atan2(hy, hx)))
        out[:, 2] = np.asarray(yaws, dtype=np.float64)
        explicit = True if has_heading is None else bool(has_heading)
    else:
        raise ValueError(
            f"Trajectory must have 2, 3, or 4 columns ([x,y], [x,y,yaw], or [x,y,hx,hy]), got {n_cols}"
        )

    return out, explicit


def _select_target_on_polyline(
    ego_traj: np.ndarray,
    cfg: TrajectoryControllerConfig,
    *,
    origin_xy: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[float, float, float]:
    """Select ``(target_x, target_y, target_yaw)`` in current ``base_link`` along the trajectory.

    In ``target_mode == 'index'``, returns ``ego_traj[min(waypoint_idx, N-1)]``.
    In ``target_mode == 'lookahead'``, projects ``(0, 0)`` onto the polyline
    ``[origin_xy, wp_0, ..., wp_{N-1}]`` and advances by ``lookahead_dist_m`` in arc length.
    """

    n_pts = ego_traj.shape[0]
    if cfg.target_mode == "index" or n_pts == 1:
        idx = min(max(0, cfg.waypoint_idx), n_pts - 1)
        return float(ego_traj[idx, 0]), float(ego_traj[idx, 1]), float(ego_traj[idx, 2])

    # Build polyline knots: knot 0 is the observation origin in current base_link, knots 1..N are waypoints
    knots_xy = np.zeros((n_pts + 1, 2), dtype=np.float64)
    knots_xy[0, 0], knots_xy[0, 1] = float(origin_xy[0]), float(origin_xy[1])
    knots_xy[1:, :] = ego_traj[:, :2]

    knots_yaw = np.zeros((n_pts + 1,), dtype=np.float64)
    knots_yaw[0] = float(ego_traj[0, 2])
    knots_yaw[1:] = ego_traj[:, 2]

    # Find closest point to current robot origin (0, 0) across segments
    best_dist_sq = float("inf")
    best_seg = 0
    best_t = 0.0
    for i in range(n_pts):
        ax, ay = float(knots_xy[i, 0]), float(knots_xy[i, 1])
        bx, by = float(knots_xy[i + 1, 0]), float(knots_xy[i + 1, 1])
        vx, vy = bx - ax, by - ay
        seg_len_sq = vx * vx + vy * vy
        if seg_len_sq <= 1e-12:
            t_proj = 0.0
        else:
            # Project (0, 0) onto segment A -> B: t = -dot(A, V) / |V|^2
            t_proj = min(max(-(ax * vx + ay * vy) / seg_len_sq, 0.0), 1.0)
        px = ax + t_proj * vx
        py = ay + t_proj * vy
        d_sq = px * px + py * py
        if d_sq < best_dist_sq:
            best_dist_sq = d_sq
            best_seg = i
            best_t = t_proj

    # Walk forward along polyline by lookahead_dist_m from (best_seg, best_t)
    remaining = cfg.lookahead_dist_m
    for i in range(best_seg, n_pts):
        ax, ay = float(knots_xy[i, 0]), float(knots_xy[i, 1])
        bx, by = float(knots_xy[i + 1, 0]), float(knots_xy[i + 1, 1])
        t_start = best_t if i == best_seg else 0.0
        sx = ax + t_start * (bx - ax)
        sy = ay + t_start * (by - ay)
        rem_seg_len = math.hypot(bx - sx, by - sy)
        if rem_seg_len >= remaining and rem_seg_len > 1e-9:
            frac_rem = remaining / rem_seg_len
            t_final = t_start + frac_rem * (1.0 - t_start)
            tx = ax + t_final * (bx - ax)
            ty = ay + t_final * (by - ay)
            yaw_a = float(knots_yaw[i])
            yaw_b = float(knots_yaw[i + 1])
            tyaw = clip_angle(yaw_a + t_final * clip_angle(yaw_b - yaw_a))
            return float(tx), float(ty), float(tyaw)
        remaining -= rem_seg_len

    # Reached end of predicted polyline -> clamp to final waypoint
    return float(ego_traj[-1, 0]), float(ego_traj[-1, 1]), float(ego_traj[-1, 2])


def _compute_desired_linear_speed(
    initial_ego_traj: np.ndarray,
    current_ego_traj: np.ndarray,
    target_xy: Tuple[float, float],
    cfg: TrajectoryControllerConfig,
) -> float:
    """Compute pre-curvature forward speed ``v_des`` in ``[0, max_v]``."""

    if cfg.max_v <= 0.0:
        return 0.0

    tx, ty = float(target_xy[0]), float(target_xy[1])
    if abs(tx) < cfg.eps and abs(ty) < cfg.eps:
        return 0.0
    if tx <= cfg.eps:
        return 0.0

    if cfg.speed_mode == "legacy_pd":
        return min(max(tx / cfg.step_dt_sec, 0.0), cfg.max_v)

    if cfg.speed_mode == "constant":
        throttle = 1.0
    else:
        # "proportional": ratio of predicted forward displacement at speed_horizon_idx
        # against (k + 1) * nominal_step_dist_m, preserving model braking near obstacles/goals.
        n_pts = initial_ego_traj.shape[0]
        k = min(max(0, cfg.speed_horizon_idx), n_pts - 1)
        pred_fwd_m = max(0.0, float(initial_ego_traj[k, 0]))
        nom_fwd_m = float(k + 1) * cfg.nominal_step_dist_m
        raw_ratio = pred_fwd_m / max(nom_fwd_m, cfg.eps)
        throttle = min(max(raw_ratio, 0.0), 1.0)
        if throttle > 0.0 and cfg.min_speed_scale > 0.0:
            throttle = max(throttle, cfg.min_speed_scale)

    # Smoothly taper speed if the robot has almost exhausted the current trajectory before a new plan arrives
    end_x = float(current_ego_traj[-1, 0])
    end_y = float(current_ego_traj[-1, 1])
    rem_dist = math.hypot(max(0.0, end_x), end_y) if end_x > 0.0 else 0.0
    if rem_dist < cfg.nominal_step_dist_m:
        throttle *= max(0.0, rem_dist / max(cfg.nominal_step_dist_m, cfg.eps))

    return float(min(max(throttle * cfg.max_v, 0.0), cfg.max_v))


def compute_trajectory_velocity(
    trajectory: Union[Sequence[float], Sequence[Sequence[float]], np.ndarray],
    config: Optional[TrajectoryControllerConfig] = None,
    *,
    initial_trajectory: Optional[np.ndarray] = None,
    origin_xy: Tuple[float, float] = (0.0, 0.0),
    has_heading: Optional[bool] = None,
) -> Tuple[float, float]:
    """Compute ``(v, w)`` from a current ``base_link`` metric trajectory.

    Combines:
      1. Multi-step proportional speed scaling (preserving model deceleration near obstacles).
      2. Pure-Pursuit constant-curvature arc tracking ``kappa_pos = 2 * y / (x^2 + y^2)``.
      3. Optional 4D predicted tangent heading curvature ``kappa_head = dyaw / sqrt(x^2 + y^2)``.
      4. Curvature-preserving saturation when ``|w| > max_w``.
    """

    cfg = config if config is not None else TrajectoryControllerConfig()
    ego_traj, explicit_heading = _normalize_trajectory_array(
        trajectory, has_heading=has_heading
    )
    init_traj = (
        ego_traj
        if initial_trajectory is None
        else _normalize_trajectory_array(initial_trajectory, has_heading=explicit_heading)[0]
    )

    tx, ty, tyaw = _select_target_on_polyline(ego_traj, cfg, origin_xy=origin_xy)

    if abs(tx) < cfg.eps and abs(ty) < cfg.eps:
        v = 0.0
        if explicit_heading and abs(tyaw) >= cfg.eps:
            w = clip_angle(tyaw) / cfg.step_dt_sec
            w = min(max(w, -cfg.max_w), cfg.max_w)
        else:
            w = 0.0
        return 0.0, (0.0 if w == 0.0 else float(w))

    if tx <= cfg.eps:
        # Target is purely lateral or behind base_link -> pivot in place toward target side
        v = 0.0
        bearing = math.atan2(ty, tx)
        w = min(max(bearing / cfg.step_dt_sec, -cfg.max_w), cfg.max_w)
        if abs(w) < cfg.eps and abs(ty) >= cfg.eps:
            w = math.copysign(cfg.max_w, ty)
        return 0.0, (0.0 if w == 0.0 else float(w))

    v_des = _compute_desired_linear_speed(init_traj, ego_traj, (tx, ty), cfg)

    dist_sq = tx * tx + ty * ty
    chord_len = math.sqrt(dist_sq)
    kappa_pos = (2.0 * ty) / max(dist_sq, cfg.eps)

    blend = cfg.heading_blend if explicit_heading else 0.0
    if blend > 0.0:
        kappa_head = clip_angle(tyaw) / max(chord_len, cfg.eps)
        kappa = (1.0 - blend) * kappa_pos + blend * kappa_head
    else:
        kappa = kappa_pos

    bearing = math.atan2(ty, tx)
    v_for_turn = v_des
    if abs(bearing) >= cfg.pivot_angle_rad or (explicit_heading and abs(tyaw) >= cfg.pivot_angle_rad):
        v_for_turn = max(v_for_turn, min(cfg.pivot_speed_floor, cfg.max_v))

    w = v_for_turn * kappa
    v = v_des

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


def _interpolate_odom_pose(
    buf: Sequence[OdomPose],
    query_t: float,
    *,
    use_header_stamp: bool = False,
) -> OdomPose:
    """Interpolate planar odometry pose at ``query_t`` from a time-ordered buffer."""

    def _ts(p: OdomPose) -> float:
        if use_header_stamp and p.header_timestamp is not None:
            return p.header_timestamp
        return p.timestamp

    if len(buf) == 1 or query_t <= _ts(buf[0]):
        return buf[0]
    if query_t >= _ts(buf[-1]):
        return buf[-1]

    # Binary search for bracket [lo, lo + 1]
    lo, hi = 0, len(buf) - 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _ts(buf[mid]) <= query_t:
            lo = mid
        else:
            hi = mid - 1

    a = buf[lo]
    b = buf[lo + 1]
    ta, tb = _ts(a), _ts(b)
    dt = tb - ta
    if dt <= 1e-9:
        return b
    alpha = min(max((query_t - ta) / dt, 0.0), 1.0)
    x = a.x + alpha * (b.x - a.x)
    y = a.y + alpha * (b.y - a.y)
    yaw = clip_angle(a.yaw + alpha * clip_angle(b.yaw - a.yaw))
    rx_interp = a.timestamp + alpha * (b.timestamp - a.timestamp)
    hdr_interp = float(query_t) if use_header_stamp else None
    return OdomPose(
        timestamp=float(rx_interp),
        x=float(x),
        y=float(y),
        yaw=float(yaw),
        header_timestamp=hdr_interp,
    )


class TrajectoryController:
    """Stateful ``/odom``-anchored trajectory tracker with watchdog and goal-reached latching."""

    def __init__(
        self,
        config: Optional[TrajectoryControllerConfig] = None,
        *,
        odom_buffer_size: int = 128,
    ) -> None:
        self.config = config if config is not None else TrajectoryControllerConfig()
        self._odom_buffer: Deque[OdomPose] = deque(maxlen=max(4, int(odom_buffer_size)))
        self._initial_ego_traj: Optional[np.ndarray] = None
        self._odom_anchored_traj: Optional[np.ndarray] = None
        self._obs_odom_pose: Optional[OdomPose] = None
        self._has_explicit_heading: bool = False
        self._latest_rx_timestamp: Optional[float] = None
        self._ever_received_trajectory: bool = False
        self._prev_w: float = 0.0
        self.goal_reached: bool = False

    @property
    def has_received_trajectory(self) -> bool:
        return self._ever_received_trajectory

    @property
    def latest_odom(self) -> Optional[OdomPose]:
        return self._odom_buffer[-1] if self._odom_buffer else None

    def update_odom(
        self,
        x: float,
        y: float,
        yaw: float,
        timestamp: float,
        *,
        header_timestamp: Optional[float] = None,
    ) -> None:
        vals = (float(x), float(y), float(yaw), float(timestamp))
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite odometry pose: {vals}")
        hdr_t: Optional[float] = None
        if header_timestamp is not None and math.isfinite(float(header_timestamp)) and float(header_timestamp) > 0.0:
            hdr_t = float(header_timestamp)
        sample = OdomPose(
            timestamp=vals[3],
            x=vals[0],
            y=vals[1],
            yaw=clip_angle(vals[2]),
            header_timestamp=hdr_t,
        )
        # Maintain monotonic timestamps if out-of-order / bag-restart occurs
        if self._odom_buffer and sample.timestamp < self._odom_buffer[-1].timestamp - 1.0:
            self._odom_buffer.clear()
        self._odom_buffer.append(sample)

    def _resolve_anchor_odom(self, rx_timestamp: float, obs_timestamp: Optional[float]) -> Optional[OdomPose]:
        if not self._odom_buffer:
            return None
        latest = self._odom_buffer[-1]
        if (rx_timestamp - latest.timestamp) > self.config.max_odom_age_sec:
            return None
        buf_list = list(self._odom_buffer)
        if (
            obs_timestamp is not None
            and obs_timestamp > 0.0
            and latest.header_timestamp is not None
            and abs(latest.header_timestamp - float(obs_timestamp)) <= self.config.max_odom_age_sec
            and all(p.header_timestamp is not None for p in buf_list)
        ):
            return _interpolate_odom_pose(buf_list, float(obs_timestamp), use_header_stamp=True)
        if obs_timestamp is not None and obs_timestamp > 0.0:
            if abs(latest.timestamp - float(obs_timestamp)) <= self.config.max_odom_age_sec:
                return _interpolate_odom_pose(buf_list, float(obs_timestamp), use_header_stamp=False)
        return _interpolate_odom_pose(buf_list, float(rx_timestamp), use_header_stamp=False)

    def update_trajectory(
        self,
        trajectory: Union[Sequence[float], Sequence[Sequence[float]], np.ndarray],
        timestamp: float,
        *,
        obs_timestamp: Optional[float] = None,
        has_heading: Optional[bool] = None,
    ) -> None:
        ego_traj, explicit_heading = _normalize_trajectory_array(
            trajectory, has_heading=has_heading
        )
        rx_t = float(timestamp)
        self._initial_ego_traj = ego_traj.copy()
        self._has_explicit_heading = explicit_heading
        self._latest_rx_timestamp = rx_t
        self._ever_received_trajectory = True

        if self.config.use_odom_anchoring:
            anchor = self._resolve_anchor_odom(rx_t, obs_timestamp)
        else:
            anchor = None

        if anchor is not None:
            c = math.cos(anchor.yaw)
            s = math.sin(anchor.yaw)
            odom_traj = np.zeros_like(ego_traj)
            odom_traj[:, 0] = anchor.x + c * ego_traj[:, 0] - s * ego_traj[:, 1]
            odom_traj[:, 1] = anchor.y + s * ego_traj[:, 0] + c * ego_traj[:, 1]
            odom_traj[:, 2] = np.asarray(
                [clip_angle(anchor.yaw + float(dyaw)) for dyaw in ego_traj[:, 2]],
                dtype=np.float64,
            )
            self._odom_anchored_traj = odom_traj
            self._obs_odom_pose = anchor
        else:
            self._odom_anchored_traj = None
            self._obs_odom_pose = None

    def clear_trajectory(self) -> None:
        self._initial_ego_traj = None
        self._odom_anchored_traj = None
        self._obs_odom_pose = None
        self._latest_rx_timestamp = None
        self._prev_w = 0.0

    def set_goal_reached(self, reached: bool) -> None:
        self.goal_reached = bool(reached)
        if self.goal_reached:
            self._prev_w = 0.0

    def reset(self) -> None:
        self.clear_trajectory()
        self._odom_buffer.clear()
        self._ever_received_trajectory = False
        self.goal_reached = False

    def is_trajectory_valid(self, now: float, timeout_sec: float) -> bool:
        if self._initial_ego_traj is None or self._latest_rx_timestamp is None:
            return False
        if timeout_sec <= 0.0:
            return True
        return (float(now) - self._latest_rx_timestamp) <= float(timeout_sec)

    def current_ego_trajectory_and_origin(
        self, now: Optional[float] = None
    ) -> Tuple[Optional[np.ndarray], Tuple[float, float]]:
        """Return active trajectory transformed into latest ``base_link`` frame + projected plan origin."""

        if self._initial_ego_traj is None:
            return None, (0.0, 0.0)

        if (
            self.config.use_odom_anchoring
            and self._odom_anchored_traj is not None
            and self._obs_odom_pose is not None
            and len(self._odom_buffer) > 0
        ):
            cur = self._odom_buffer[-1]
            if now is None or (float(now) - cur.timestamp) <= self.config.max_odom_age_sec:
                c = math.cos(cur.yaw)
                s = math.sin(cur.yaw)
                dx = self._odom_anchored_traj[:, 0] - cur.x
                dy = self._odom_anchored_traj[:, 1] - cur.y
                ego = np.zeros_like(self._odom_anchored_traj)
                ego[:, 0] = c * dx + s * dy
                ego[:, 1] = -s * dx + c * dy
                ego[:, 2] = np.asarray(
                    [clip_angle(float(yw) - cur.yaw) for yw in self._odom_anchored_traj[:, 2]],
                    dtype=np.float64,
                )
                ox_d = self._obs_odom_pose.x - cur.x
                oy_d = self._obs_odom_pose.y - cur.y
                origin_ego = (float(c * ox_d + s * oy_d), float(-s * ox_d + c * oy_d))
                return ego, origin_ego

        return self._initial_ego_traj.copy(), (0.0, 0.0)

    def current_target_in_base_frame(
        self, now: Optional[float] = None
    ) -> Optional[Tuple[float, float, float]]:
        ego, origin_xy = self.current_ego_trajectory_and_origin(now=now)
        if ego is None:
            return None
        return _select_target_on_polyline(ego, self.config, origin_xy=origin_xy)

    def step(
        self,
        now: float,
        *,
        timeout_sec: float = 1.0,
        stop_on_goal_reached: bool = True,
    ) -> Tuple[float, float]:
        if stop_on_goal_reached and self.goal_reached:
            self._prev_w = 0.0
            return 0.0, 0.0
        if not self.is_trajectory_valid(now, timeout_sec):
            self._prev_w = 0.0
            return 0.0, 0.0

        ego_traj, origin_xy = self.current_ego_trajectory_and_origin(now=now)
        assert ego_traj is not None and self._initial_ego_traj is not None

        v, w = compute_trajectory_velocity(
            ego_traj,
            self.config,
            initial_trajectory=self._initial_ego_traj,
            origin_xy=origin_xy,
            has_heading=self._has_explicit_heading,
        )

        alpha = self.config.angular_smoothing_alpha
        if alpha > 0.0:
            w = alpha * self._prev_w + (1.0 - alpha) * w
            w = 0.0 if abs(w) < self.config.eps else float(w)
        self._prev_w = w
        return v, w
