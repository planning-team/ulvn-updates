"""Lightweight image-folder publisher for testing ulvn_planner without robot/Isaac."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import rclpy
from PIL import Image
from rclpy.node import Node
from sensor_msgs.msg import Image as RosImage

from ulvn_ros2.image_utils import pil_to_ros_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class UlvnReplayNode(Node):
    """Publishes sorted images from a directory onto `/camera/image_raw`."""

    def __init__(self) -> None:
        super().__init__("ulvn_replay_node")
        self.declare_parameter("image_dir", os.environ.get("ULVN_REPLAY_DIR", ""))
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("rate_hz", 5.0)
        self.declare_parameter("loop", False)

        img_dir_str = str(self.get_parameter("image_dir").value or "").strip()
        if not img_dir_str:
            raise ValueError("image_dir parameter (or ULVN_REPLAY_DIR env var) must be set.")
        img_dir = Path(img_dir_str)
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Replay image_dir not found: {img_dir}")

        self.images: List[Path] = sorted(
            p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not self.images:
            raise ValueError(f"No images found in {img_dir}")

        self.loop = bool(self.get_parameter("loop").value)
        self.idx = 0
        topic = str(self.get_parameter("image_topic").value)
        self.pub = self.create_publisher(RosImage, topic, 10)
        rate_hz = max(0.1, float(self.get_parameter("rate_hz").value))
        self.timer = self.create_timer(1.0 / rate_hz, self._on_timer)
        self.get_logger().info(
            f"Replaying {len(self.images)} images from {img_dir} to {topic} at {rate_hz} Hz"
        )

    def _on_timer(self) -> None:
        if self.idx >= len(self.images):
            if self.loop:
                self.idx = 0
            else:
                self.get_logger().info("Replay finished.")
                self.timer.cancel()
                return

        img_path = self.images[self.idx]
        self.idx += 1
        with Image.open(img_path) as im:
            msg = pil_to_ros_image(
                im.convert("RGB"),
                stamp=self.get_clock().now().to_msg(),
                frame_id="camera",
            )
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = UlvnReplayNode()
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
