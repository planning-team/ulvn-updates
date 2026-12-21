"""Pure-NumPy ROS 2 sensor_msgs/Image <-> PIL.Image utilities (no cv_bridge)."""

from __future__ import annotations

import numpy as np
from PIL import Image
from sensor_msgs.msg import Image as RosImage


def ros_image_to_pil(msg: RosImage) -> Image.Image:
    """Convert a ROS 2 sensor_msgs/msg/Image to an RGB PIL.Image.Image."""

    h = int(msg.height)
    w = int(msg.width)
    enc = msg.encoding.lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)

    if enc in ("rgb8", "bgr8"):
        channels = 3
    elif enc in ("rgba8", "bgra8"):
        channels = 4
    elif enc in ("mono8", "8uc1"):
        channels = 1
    else:
        raise ValueError(f"Unsupported ROS Image encoding: {msg.encoding!r}")

    row_bytes = w * channels
    step = int(msg.step) if int(msg.step) > 0 else row_bytes
    if buf.size < h * step:
        raise ValueError(
            f"ROS Image buffer too small: got {buf.size} bytes, expected >= {h * step}"
        )

    rows = buf[: h * step].reshape((h, step))
    packed = rows[:, :row_bytes]

    if channels == 1:
        arr = packed.reshape((h, w))
        return Image.fromarray(arr, mode="L").convert("RGB")

    arr = packed.reshape((h, w, channels))
    if enc == "rgb8":
        return Image.fromarray(arr, mode="RGB")
    if enc == "bgr8":
        return Image.fromarray(arr[:, :, ::-1], mode="RGB")
    if enc == "rgba8":
        return Image.fromarray(arr[:, :, :3], mode="RGB")
    if enc == "bgra8":
        return Image.fromarray(arr[:, :, 2::-1], mode="RGB")
    raise ValueError(f"Unsupported ROS Image encoding: {msg.encoding!r}")


def pil_to_ros_image(
    pil_img: Image.Image,
    stamp,
    frame_id: str = "camera",
) -> RosImage:
    """Convert a PIL.Image.Image into an rgb8 sensor_msgs/msg/Image."""

    rgb = pil_img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape

    msg = RosImage()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = h
    msg.width = w
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = w * 3
    msg.data = arr.tobytes()
    return msg


def make_thumbnail_pil(pil_img: Image.Image, max_size: int = 256) -> Image.Image:
    """Return a resized RGB thumbnail copy preserving aspect ratio."""

    copy = pil_img.convert("RGB")
    copy.thumbnail((int(max_size), int(max_size)), Image.Resampling.BILINEAR)
    return copy
