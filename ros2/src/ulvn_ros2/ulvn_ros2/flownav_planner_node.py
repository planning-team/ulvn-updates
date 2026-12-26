"""Dedicated ROS 2 FlowNav local planner node supporting both TensorRT and vanilla PyTorch inference."""

from __future__ import annotations

import os
import rclpy

from ulvn_ros2.local_planner_node import UlvnLocalPlannerNode


class UlvnFlowNavPlannerNode(UlvnLocalPlannerNode):
    """ROS 2 FlowNav local planner node (DINOv2 depth prior + Flow Matching Euler ODE)."""

    def __init__(self) -> None:
        default_model = (
            os.environ.get("ULVN_FLOWNAV_MODEL", "").strip()
            or os.environ.get("ULVN_LOCAL_PLANNER_MODEL", "").strip()
            or "flownav_original"
        )
        super().__init__(
            node_name="ulvn_flownav_planner_node",
            default_model_name=default_model,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = UlvnFlowNavPlannerNode()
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
