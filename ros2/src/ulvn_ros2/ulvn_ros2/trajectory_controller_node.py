"""ROS 2 /odom-anchored Pure-Pursuit + heading trajectory controller node.

Consumes ``nav_msgs/Path`` on ``/ulvn/local_trajectory`` (and optionally falls back to
2D/4D ``Float32MultiArray`` on ``/ulvn/waypoint``), anchors trajectories in ``/odom``
to compensate planning latency and inter-plan motion at 25 Hz, and publishes
``geometry_msgs/Twist`` on ``/cmd_vel``.

The legacy ``UlvnPDControllerNode`` (``ulvn_pd_controller``) remains untouched for
instant rollback via ``controller_type:=pd``.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path as RosPath
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float32MultiArray
from visualization_msgs.msg import Marker

from ulvn_core.trajectory_controller import TrajectoryController, TrajectoryControllerConfig


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def _stamp_to_sec(stamp_msg) -> Optional[float]:
    sec = int(getattr(stamp_msg, "sec", 0))
    nsec = int(getattr(stamp_msg, "nanosec", 0))
    if sec == 0 and nsec == 0:
        return None
    return float(sec) + float(nsec) * 1e-9


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


class UlvnTrajectoryControllerNode(Node):
    """Low-level /odom-anchored trajectory tracker with Pure Pursuit + heading blend."""

    def __init__(self) -> None:
        super().__init__("ulvn_trajectory_controller_node")

        # Topics
        self.declare_parameter(
            "trajectory_topic",
            os.environ.get("ULVN_TRAJECTORY_TOPIC", "/ulvn/local_trajectory"),
        )
        self.declare_parameter(
            "waypoint_topic",
            os.environ.get("ULVN_WAYPOINT_TOPIC", "/ulvn/waypoint"),
        )
        self.declare_parameter("enable_waypoint_fallback", True)
        self.declare_parameter(
            "odom_topic",
            os.environ.get("ULVN_ODOM_TOPIC", "/odom"),
        )
        self.declare_parameter("odom_qos_reliability", "best_effort")
        self.declare_parameter("reached_goal_topic", "/ulvn/reached_goal")
        self.declare_parameter(
            "cmd_vel_topic",
            os.environ.get("ULVN_CMD_VEL_TOPIC", "/cmd_vel"),
        )
        self.declare_parameter("lookahead_marker_topic", "/ulvn/debug/lookahead_marker")
        self.declare_parameter(
            "base_frame_id",
            os.environ.get("ULVN_BASE_FRAME_ID", "base_link"),
        )

        # Control, kinematic & safety parameters (all overridable via YAML / launch / env)
        self.declare_parameter("rate_hz", float(os.environ.get("ULVN_CONTROLLER_RATE_HZ", "25.0")))
        self.declare_parameter("max_v", float(os.environ.get("ULVN_MAX_V", "0.45")))
        self.declare_parameter("max_w", float(os.environ.get("ULVN_MAX_W", "0.80")))
        self.declare_parameter("step_dt_sec", float(os.environ.get("ULVN_STEP_DT_SEC", "0.30")))
        self.declare_parameter(
            "nominal_step_dist_m",
            float(os.environ.get("ULVN_NOMINAL_STEP_DIST_M", "0.14")),
        )
        self.declare_parameter(
            "target_mode",
            os.environ.get("ULVN_TARGET_MODE", "lookahead"),
        )
        self.declare_parameter(
            "lookahead_dist_m",
            float(os.environ.get("ULVN_LOOKAHEAD_DIST_M", "0.42")),
        )
        self.declare_parameter("waypoint_idx", int(os.environ.get("ULVN_WAYPOINT_IDX", "2")))
        self.declare_parameter(
            "speed_horizon_idx",
            int(os.environ.get("ULVN_SPEED_HORIZON_IDX", "2")),
        )
        self.declare_parameter(
            "speed_mode",
            os.environ.get("ULVN_SPEED_MODE", "proportional"),
        )
        self.declare_parameter("min_speed_scale", 0.0)
        self.declare_parameter(
            "heading_blend",
            float(os.environ.get("ULVN_HEADING_BLEND", "0.35")),
        )
        self.declare_parameter(
            "use_pose_heading",
            _env_bool("ULVN_USE_POSE_HEADING", True),
        )
        self.declare_parameter(
            "use_odom_anchoring",
            _env_bool("ULVN_USE_ODOM_ANCHORING", True),
        )
        self.declare_parameter("max_odom_age_sec", 2.0)
        self.declare_parameter("trajectory_timeout_sec", 1.0)
        self.declare_parameter("preserve_curvature", True)
        self.declare_parameter("pivot_angle_rad", 0.35)
        self.declare_parameter("pivot_speed_floor", 0.20)
        self.declare_parameter("angular_smoothing_alpha", 0.0)
        self.declare_parameter("stop_on_goal_reached", True)
        self.declare_parameter("publish_zero_when_idle", True)
        self.declare_parameter("reverse_mode", False)
        self.declare_parameter("eps", 1e-8)

        trajectory_topic = (
            str(self.get_parameter("trajectory_topic").value).strip()
            or "/ulvn/local_trajectory"
        )
        waypoint_topic = str(self.get_parameter("waypoint_topic").value).strip()
        enable_wp_fallback = bool(self.get_parameter("enable_waypoint_fallback").value)
        odom_topic = str(self.get_parameter("odom_topic").value).strip()
        reached_goal_topic = (
            str(self.get_parameter("reached_goal_topic").value).strip()
            or "/ulvn/reached_goal"
        )
        cmd_vel_topic = (
            str(self.get_parameter("cmd_vel_topic").value).strip() or "/cmd_vel"
        )
        marker_topic = (
            str(self.get_parameter("lookahead_marker_topic").value).strip()
            or "/ulvn/debug/lookahead_marker"
        )
        self.base_frame_id = (
            str(self.get_parameter("base_frame_id").value).strip() or "base_link"
        )

        cfg = TrajectoryControllerConfig(
            max_v=float(self.get_parameter("max_v").value),
            max_w=float(self.get_parameter("max_w").value),
            step_dt_sec=max(1e-3, float(self.get_parameter("step_dt_sec").value)),
            nominal_step_dist_m=max(
                1e-3, float(self.get_parameter("nominal_step_dist_m").value)
            ),
            target_mode=str(self.get_parameter("target_mode").value),
            lookahead_dist_m=max(1e-2, float(self.get_parameter("lookahead_dist_m").value)),
            waypoint_idx=int(self.get_parameter("waypoint_idx").value),
            speed_horizon_idx=int(self.get_parameter("speed_horizon_idx").value),
            speed_mode=str(self.get_parameter("speed_mode").value),
            min_speed_scale=float(self.get_parameter("min_speed_scale").value),
            heading_blend=float(self.get_parameter("heading_blend").value),
            use_odom_anchoring=bool(self.get_parameter("use_odom_anchoring").value),
            max_odom_age_sec=float(self.get_parameter("max_odom_age_sec").value),
            preserve_curvature=bool(self.get_parameter("preserve_curvature").value),
            pivot_angle_rad=float(self.get_parameter("pivot_angle_rad").value),
            pivot_speed_floor=float(self.get_parameter("pivot_speed_floor").value),
            angular_smoothing_alpha=float(
                self.get_parameter("angular_smoothing_alpha").value
            ),
            reverse_mode=bool(self.get_parameter("reverse_mode").value),
            eps=float(self.get_parameter("eps").value),
        )
        self.controller = TrajectoryController(cfg)

        self.use_pose_heading = bool(self.get_parameter("use_pose_heading").value)
        self.trajectory_timeout_sec = float(
            self.get_parameter("trajectory_timeout_sec").value
        )
        self.stop_on_goal_reached = bool(self.get_parameter("stop_on_goal_reached").value)
        self.publish_zero_when_idle = bool(
            self.get_parameter("publish_zero_when_idle").value
        )
        self._was_active: bool = False
        self._timed_out_logged: bool = False
        self._received_path_msg: bool = False

        self.cmd_vel_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        self.lookahead_marker_pub = self.create_publisher(Marker, marker_topic, 10)

        self.traj_sub = self.create_subscription(
            RosPath,
            trajectory_topic,
            self._on_trajectory,
            10,
        )
        if enable_wp_fallback and waypoint_topic:
            self.waypoint_sub = self.create_subscription(
                Float32MultiArray,
                waypoint_topic,
                self._on_waypoint_fallback,
                10,
            )

        if cfg.use_odom_anchoring and odom_topic:
            odom_rel = (
                ReliabilityPolicy.BEST_EFFORT
                if str(self.get_parameter("odom_qos_reliability").value).lower()
                == "best_effort"
                else ReliabilityPolicy.RELIABLE
            )
            odom_qos = QoSProfile(
                reliability=odom_rel,
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
            )
            self.odom_sub = self.create_subscription(
                Odometry,
                odom_topic,
                self._on_odom,
                odom_qos,
            )

        self.reached_goal_sub = self.create_subscription(
            Bool,
            reached_goal_topic,
            self._on_reached_goal,
            10,
        )

        rate_hz = max(1.0, float(self.get_parameter("rate_hz").value))
        self.timer = self.create_timer(1.0 / rate_hz, self._on_timer)
        self.get_logger().info(
            f"Started TrajectoryController (traj={trajectory_topic} -> cmd_vel={cmd_vel_topic}, "
            f"rate={rate_hz:.1f}Hz, max_v={cfg.max_v:.2f}m/s, max_w={cfg.max_w:.2f}rad/s, "
            f"target_mode={cfg.target_mode}, lookahead={cfg.lookahead_dist_m:.2f}m, "
            f"speed_mode={cfg.speed_mode}, heading_blend={cfg.heading_blend:.2f}, "
            f"odom_anchor={cfg.use_odom_anchoring} on {odom_topic!r})"
        )

    def _now_sec(self) -> float:
        return float(self.get_clock().now().nanoseconds) * 1e-9

    def _publish_twist(self, v: float, w: float) -> None:
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_vel_pub.publish(msg)

    def _on_odom(self, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        x = float(pos.x)
        y = float(pos.y)
        qx, qy, qz, qw = float(ori.x), float(ori.y), float(ori.z), float(ori.w)
        if not all(math.isfinite(v) for v in (x, y, qx, qy, qz, qw)):
            return
        yaw = _quat_to_yaw(qx, qy, qz, qw)
        hdr_sec = _stamp_to_sec(msg.header.stamp)
        try:
            self.controller.update_odom(
                x, y, yaw, self._now_sec(), header_timestamp=hdr_sec
            )
        except ValueError:
            pass

    def _on_trajectory(self, msg: RosPath) -> None:
        self._received_path_msg = True
        if len(msg.poses) == 0:
            self.controller.clear_trajectory()
            self._was_active = False
            self._publish_twist(0.0, 0.0)
            return

        rows = []
        for ps in msg.poses:
            p = ps.pose.position
            o = ps.pose.orientation
            vals = (
                float(p.x),
                float(p.y),
                float(o.x),
                float(o.y),
                float(o.z),
                float(o.w),
            )
            if not all(math.isfinite(v) for v in vals):
                self.get_logger().warning("Ignoring Path containing non-finite pose.")
                self.controller.clear_trajectory()
                self._was_active = False
                self._publish_twist(0.0, 0.0)
                return
            yaw = _quat_to_yaw(vals[2], vals[3], vals[4], vals[5])
            rows.append([vals[0], vals[1], yaw])

        obs_sec = _stamp_to_sec(msg.header.stamp)
        try:
            self.controller.update_trajectory(
                np.asarray(rows, dtype=np.float64),
                self._now_sec(),
                obs_timestamp=obs_sec,
                has_heading=self.use_pose_heading,
            )
            self._timed_out_logged = False
        except ValueError as exc:
            self.get_logger().warning(f"Ignoring invalid Path trajectory: {exc}")
            self.controller.clear_trajectory()
            self._was_active = False
            self._publish_twist(0.0, 0.0)

    def _on_waypoint_fallback(self, msg: Float32MultiArray) -> None:
        if self._received_path_msg:
            return
        try:
            has_h = self.use_pose_heading and (len(msg.data) == 4)
            self.controller.update_trajectory(
                list(msg.data),
                self._now_sec(),
                has_heading=has_h,
            )
            self._timed_out_logged = False
        except ValueError as exc:
            self.get_logger().warning(
                f"Ignoring invalid fallback waypoint {list(msg.data)}: {exc}"
            )
            self.controller.clear_trajectory()
            self._was_active = False
            self._publish_twist(0.0, 0.0)

    def _on_reached_goal(self, msg: Bool) -> None:
        was_reached = self.controller.goal_reached
        reached = bool(msg.data)
        self.controller.set_goal_reached(reached)
        if reached and self.stop_on_goal_reached:
            self._was_active = False
            self._publish_twist(0.0, 0.0)
            if not was_reached:
                self.get_logger().info("Goal reached — stopping robot (cmd_vel = 0).")

    def _publish_lookahead_marker(self, tx: float, ty: float, tyaw: float) -> None:
        marker = Marker()
        marker.header.frame_id = self.base_frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "ulvn_trajectory_lookahead"
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.pose.position.x = float(tx)
        marker.pose.position.y = float(ty)
        marker.pose.position.z = 0.05
        marker.pose.orientation.z = math.sin(0.5 * tyaw)
        marker.pose.orientation.w = math.cos(0.5 * tyaw)
        marker.scale.x = 0.22
        marker.scale.y = 0.05
        marker.scale.z = 0.05
        marker.color.a = 1.0
        marker.color.r = 0.1
        marker.color.g = 0.9
        marker.color.b = 0.9
        self.lookahead_marker_pub.publish(marker)

    def _on_timer(self) -> None:
        now = self._now_sec()

        if self.stop_on_goal_reached and self.controller.goal_reached:
            if self._was_active or self.publish_zero_when_idle:
                self._publish_twist(0.0, 0.0)
            self._was_active = False
            return

        if not self.controller.is_trajectory_valid(now, self.trajectory_timeout_sec):
            if self.controller.has_received_trajectory and not self._timed_out_logged:
                self.get_logger().warning(
                    f"Trajectory timed out (>{self.trajectory_timeout_sec:.2f}s); stopping robot."
                )
                self._timed_out_logged = True
            if self._was_active or self.publish_zero_when_idle:
                self._publish_twist(0.0, 0.0)
            self._was_active = False
            return

        v, w = self.controller.step(
            now,
            timeout_sec=self.trajectory_timeout_sec,
            stop_on_goal_reached=self.stop_on_goal_reached,
        )
        self._was_active = True
        self._publish_twist(v, w)

        if self.lookahead_marker_pub.get_subscription_count() > 0:
            tgt = self.controller.current_target_in_base_frame(now=now)
            if tgt is not None:
                self._publish_lookahead_marker(tgt[0], tgt[1], tgt[2])

    def destroy_node(self) -> bool:
        try:
            self._publish_twist(0.0, 0.0)
        except Exception:
            pass
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = UlvnTrajectoryControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
