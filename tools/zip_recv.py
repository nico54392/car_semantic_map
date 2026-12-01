#!/usr/bin/env python3
"""PC side: turn /zip/color and /zip/depth (from zip_send.py on the robot) back into raw images that
RTAB-Map and the mapper read like a local camera.

    python3 tools/zip_recv.py

publishes /cam/color/image_raw (bgr8), /cam/depth/image_raw (16UC1) and /cam/color/camera_info.

restamp (default true): every colour/depth pair gets THIS PC's time on arrival (both images of a pair share the
same new stamp, and the camera info is republished with it), so RTAB-Map and the mapper only ever see one clock
and the robot's clock (Cesar's resets to 1970 on boot) doesn't matter. The Wi-Fi latency (~tens of ms) becomes a
tiny pose error. -p restamp:=false keeps the camera's own stamps.
"""
from collections import OrderedDict
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, CompressedImage, CameraInfo


class Recv(Node):
    def __init__(self):
        super().__init__("zip_recv")
        inq = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.pc = self.create_publisher(Image, "/cam/color/image_raw", qos_profile_sensor_data)
        self.pd = self.create_publisher(Image, "/cam/depth/image_raw", qos_profile_sensor_data)
        self.pi = self.create_publisher(CameraInfo, "/cam/color/camera_info", qos_profile_sensor_data)
        self.restamp = bool(self.declare_parameter("restamp", True).value)
        info = self.declare_parameter("info_topic", "/camera/color/camera_info").value
        self.info = None
        self.create_subscription(CameraInfo, info, self.on_info, qos_profile_sensor_data)
        self.new_stamp = OrderedDict()     # camera stamp -> this PC's stamp, so colour and depth of a pair match
        self.create_subscription(CompressedImage, "/zip/color", self.on_color, inq)
        self.create_subscription(CompressedImage, "/zip/depth", self.on_depth, inq)
        self.n = [0, 0]
        self.create_timer(5.0, self.report)
        self.get_logger().info("decompressing /zip/color, /zip/depth -> /cam/color/image_raw, /cam/depth/image_raw, "
                               f"/cam/color/camera_info ({'re-stamped with this PC clock' if self.restamp else 'camera stamps'})")

    def on_info(self, msg):
        self.info = msg

    def header(self, h):
        """the header to publish: camera's, or re-stamped with this PC's time (same new stamp for both images of a pair)."""
        if not self.restamp:
            return h
        key = (h.stamp.sec, h.stamp.nanosec)
        if key not in self.new_stamp:
            self.new_stamp[key] = self.get_clock().now().to_msg()
            while len(self.new_stamp) > 50:
                self.new_stamp.popitem(last=False)
        out = type(h)()
        out.frame_id, out.stamp = h.frame_id, self.new_stamp[key]
        return out

    def on_color(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            h = self.header(msg.header)
            self.publish(self.pc, h, img, "bgr8", 3)
            if self.info is not None:
                i = self.info
                i.header = h
                self.pi.publish(i)
            self.n[0] += 1

    def on_depth(self, msg):
        d = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_UNCHANGED)
        if d is not None and d.dtype == np.uint16:
            self.publish(self.pd, self.header(msg.header), d, "16UC1", 2)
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
            self.get_logger().info(f"color {c:.1f} Hz, depth {d:.1f} Hz" + ("" if self.info is not None else ", NO camera_info yet"))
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
