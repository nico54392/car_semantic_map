#!/usr/bin/env python3
"""PC side: turn /zip/color and /zip/depth (from zip_send.py on the robot) back into raw images that
RTAB-Map and the mapper read like a local camera.

    python3 tools/zip_recv.py

publishes /cam/color/image_raw (bgr8) and /cam/depth/image_raw (16UC1), same header (stamp, frame) as the
camera's. Camera info is small, so it keeps coming raw on /camera/color/camera_info.
"""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, CompressedImage


class Recv(Node):
    def __init__(self):
        super().__init__("zip_recv")
        inq = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.pc = self.create_publisher(Image, "/cam/color/image_raw", qos_profile_sensor_data)
        self.pd = self.create_publisher(Image, "/cam/depth/image_raw", qos_profile_sensor_data)
        self.create_subscription(CompressedImage, "/zip/color", self.on_color, inq)
        self.create_subscription(CompressedImage, "/zip/depth", self.on_depth, inq)
        self.n = [0, 0]
        self.create_timer(5.0, self.report)
        self.get_logger().info("decompressing /zip/color, /zip/depth -> /cam/color/image_raw, /cam/depth/image_raw")

    def on_color(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            self.publish(self.pc, msg.header, img, "bgr8", 3)
            self.n[0] += 1

    def on_depth(self, msg):
        d = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_UNCHANGED)
        if d is not None and d.dtype == np.uint16:
            self.publish(self.pd, msg.header, d, "16UC1", 2)
            self.n[1] += 1

    def publish(self, pub, header, a, enc, bpp):
        m = Image()
        m.header, m.height, m.width, m.encoding = header, a.shape[0], a.shape[1], enc
        m.is_bigendian, m.step = 0, a.shape[1] * bpp
        m.data = np.ascontiguousarray(a).tobytes()
        pub.publish(m)

    def report(self):
        c, d = self.n[0] / 5, self.n[1] / 5
        if c or d:
            self.get_logger().info(f"color {c:.1f} Hz, depth {d:.1f} Hz")
        else:
            self.get_logger().warn("nothing on /zip/color or /zip/depth yet (is zip_send.py running on the robot?)")
        self.n = [0, 0]


def main():
    rclpy.init()
    node = Recv()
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
