#!/usr/bin/env python3
"""Robot side (e.g. the Jetson on Cesar): compress the RealSense colour (JPEG) and aligned depth (16-bit PNG,
lossless) so they fit over Wi-Fi. Needs only numpy + OpenCV, no image_transport plugins. Pair with
zip_recv.py on the receiving PC, which turns them back into raw images.

    python3 zip_send.py
    python3 zip_send.py --ros-args -p jpeg_quality:=70

publishes /zip/color and /zip/depth (sensor_msgs/CompressedImage), same header as the raw image.
"""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, CompressedImage


def to_np(msg):
    """sensor_msgs/Image -> numpy (handles row padding)."""
    if msg.encoding in ("rgb8", "bgr8"):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        return a.reshape(msg.height, msg.width, 3)
    if msg.encoding in ("16UC1", "mono16"):
        a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        return a
    raise ValueError(f"unsupported encoding {msg.encoding}")


class Send(Node):
    def __init__(self):
        super().__init__("zip_send")
        self.q = int(self.declare_parameter("jpeg_quality", 80).value)
        rgb = self.declare_parameter("rgb_topic", "/camera/color/image_raw").value
        dep = self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw").value
        out = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.pc = self.create_publisher(CompressedImage, "/zip/color", out)
        self.pd = self.create_publisher(CompressedImage, "/zip/depth", out)
        self.create_subscription(Image, rgb, self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, dep, self.on_depth, qos_profile_sensor_data)
        self.n, self.bytes = 0, 0
        self.create_timer(5.0, self.report)
        self.get_logger().info(f"compressing {rgb} (jpeg q={self.q}) and {dep} (png) -> /zip/color, /zip/depth")

    def on_rgb(self, msg):
        img = to_np(msg)
        if msg.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.q])
        if ok:
            self.publish(self.pc, msg.header, "bgr8; jpeg", buf)

    def on_depth(self, msg):
        ok, buf = cv2.imencode(".png", to_np(msg), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if ok:
            self.publish(self.pd, msg.header, "16UC1; png", buf)

    def publish(self, pub, header, fmt, buf):
        m = CompressedImage()
        m.header, m.format, m.data = header, fmt, buf.tobytes()
        pub.publish(m)
        self.n += 1
        self.bytes += len(m.data)

    def report(self):
        if self.n:
            self.get_logger().info(f"{self.n / 5:.1f} msg/s, {self.bytes / 5 / 1e6:.2f} MB/s")
        else:
            self.get_logger().warn("no camera images yet")
        self.n, self.bytes = 0, 0


def main():
    rclpy.init()
    node = Send()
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
