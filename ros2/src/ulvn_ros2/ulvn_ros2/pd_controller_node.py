"""ROS 2 PD velocity controller converting `/ulvn/waypoint` into `geometry_msgs/Twist`."""

from __future__ import annotations

import os

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Bool, Float32MultiArray

from ulvn_core.pd_controller import PDController, PDControllerConfig


class UlvnPDControllerNode(Node):
    """Low-level ego-waypoint PD controller with goal-reached stop and timeout watchdog."""

    def __init__(self) -> None:
        super().__init__("ulvn_pd_controller_node")

        # Topics
        self.declare_parameter(
            "waypoint_topic",
            os.environ.get("ULVN_WAYPOINT_TOPIC", "/ulvn/waypoint"),
        )
        self.declare_parameter("reached_goal_topic", "/ulvn/reached_goal")
        self.declare_parameter(
            "cmd_vel_topic",
            os.environ.get("ULVN_CMD_VEL_TOPIC", "/cmd_vel"),
        )

        # Control & safety parameters
        self.declare_parameter("rate_hz", 20.0)
        self.declare_parameter("max_v", float(os.environ.get("ULVN_MAX_V", "0.3")))
        self.declare_parameter("max_w", float(os.environ.get("ULVN_MAX_W", "0.4")))
        self.declare_parameter("frame_rate", 4.0)
        self.declare_parameter("waypoint_timeout_sec", 1.0)
        self.declare_parameter("preserve_curvature", True)
        self.declare_parameter("stop_on_goal_reached", True)
        self.declare_parameter("publish_zero_when_idle", True)
        self.declare_parameter("reverse_mode", False)
        self.declare_parameter("eps", 1e-8)

        waypoint_topic = (
            str(self.get_parameter("waypoint_topic").value).strip()
            or os.environ.get("ULVN_WAYPOINT_TOPIC", "/ulvn/waypoint")
        )
        reached_goal_topic = (
            str(self.get_parameter("reached_goal_topic").value).strip() or "/ulvn/reached_goal"
        )
        cmd_vel_topic = (
            str(self.get_parameter("cmd_vel_topic").value).strip()
            or os.environ.get("ULVN_CMD_VEL_TOPIC", "/cmd_vel")
        )

        cfg = PDControllerConfig(
            max_v=float(self.get_parameter("max_v").value),
            max_w=float(self.get_parameter("max_w").value),
            frame_rate=max(0.1, float(self.get_parameter("frame_rate").value)),
            eps=float(self.get_parameter("eps").value),
            preserve_curvature=bool(self.get_parameter("preserve_curvature").value),
            reverse_mode=bool(self.get_parameter("reverse_mode").value),
        )
        self.controller = PDController(cfg)

        self.waypoint_timeout_sec = float(self.get_parameter("waypoint_timeout_sec").value)
        self.stop_on_goal_reached = bool(self.get_parameter("stop_on_goal_reached").value)
        self.publish_zero_when_idle = bool(self.get_parameter("publish_zero_when_idle").value)
        self._was_active: bool = False
        self._timed_out_logged: bool = False

        self.cmd_vel_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        self.waypoint_sub = self.create_subscription(
            Float32MultiArray,
            waypoint_topic,
            self._on_waypoint,
            10,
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
            f"Started PD controller (waypoint={waypoint_topic} -> cmd_vel={cmd_vel_topic}, "
            f"rate={rate_hz:.1f}Hz, max_v={cfg.max_v:.2f}m/s, max_w={cfg.max_w:.2f}rad/s, "
            f"frame_rate={cfg.frame_rate:.1f}Hz, timeout={self.waypoint_timeout_sec:.2f}s, "
            f"preserve_curvature={cfg.preserve_curvature})"
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _publish_twist(self, v: float, w: float) -> None:
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_vel_pub.publish(msg)

    def _on_waypoint(self, msg: Float32MultiArray) -> None:
        try:
            self.controller.update_waypoint(msg.data, self._now_sec())
            self._timed_out_logged = False
        except ValueError as exc:
            self.get_logger().warning(f"Ignoring invalid waypoint {list(msg.data)}: {exc}")
            self.controller.clear_waypoint()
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

    def _on_timer(self) -> None:
        now = self._now_sec()

        if self.stop_on_goal_reached and self.controller.goal_reached:
            if self._was_active or self.publish_zero_when_idle:
                self._publish_twist(0.0, 0.0)
            self._was_active = False
            return

        if not self.controller.is_waypoint_valid(now, self.waypoint_timeout_sec):
            if self.controller.has_received_waypoint and not self._timed_out_logged:
                self.get_logger().warning(
                    f"Waypoint timed out (>{self.waypoint_timeout_sec:.2f}s); stopping robot."
                )
                self._timed_out_logged = True
            if self._was_active or self.publish_zero_when_idle:
                self._publish_twist(0.0, 0.0)
            self._was_active = False
            return

        v, w = self.controller.step(
            now,
            timeout_sec=self.waypoint_timeout_sec,
            stop_on_goal_reached=self.stop_on_goal_reached,
        )
        self._was_active = True
        self._publish_twist(v, w)

    def destroy_node(self) -> bool:
        try:
            self._publish_twist(0.0, 0.0)
        except Exception:
            pass
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = UlvnPDControllerNode()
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
