#!/usr/bin/env python3
"""One status line for the whole live map, every few seconds (started by config/live/live.launch.py):

    camera 6.0 Hz | odom 49 Hz | pose ok | 120 keyframes, 40213/45120 blocks, last 1 s ago | "chair": 2 detections

and a plain-words warning when a piece stops: no camera frames (robot_up restarts the camera), no odometry, no pose
(RTAB-Map / TF), mapper silent. Light: images are counted without decoding them.
"""
import json
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rclpy.duration import Duration
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from std_msgs.msg import String
import tf2_ros


class Health(Node):
    def __init__(self):
        super().__init__("semantic_map_health")
        self.period = float(self.declare_parameter("period", 3.0).value)
        self.map_frame = self.declare_parameter("map_frame", "map").value
        self.base_frame = self.declare_parameter("base_frame", "base_link").value
        self.n_img = self.n_odom = 0
        self.status, self.t_status = None, 0.0
        self.create_subscription(Image, self.declare_parameter("rgb_topic", "/cam/color/image_raw").value,
                                 self.on_img, qos_profile_sensor_data, raw=True)
        self.create_subscription(Odometry, self.declare_parameter("odom_topic", "/cam/odom").value,
                                 self.on_odom, qos_profile_sensor_data, raw=True)
        self.create_subscription(String, "/semantic_map/status", self.on_status, 10)
        self.tf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf, self, spin_thread=True)
        self.create_timer(self.period, self.report)
        self.last_line = ""

    def on_img(self, _):
        self.n_img += 1

    def on_odom(self, _):
        self.n_odom += 1

    def on_status(self, m):
        try:
            self.status, self.t_status = json.loads(m.data), time.time()
        except ValueError:
            pass

    def pose_age(self):
        try:
            t = self.tf.lookup_transform(self.map_frame, self.base_frame, Time(), timeout=Duration(seconds=0.1))
            st = t.header.stamp
            if st.sec == 0 and st.nanosec == 0:
                return 0.0                                     # static (offline stand-in)
            return (self.get_clock().now() - Time.from_msg(st)).nanoseconds * 1e-9
        except Exception:
            return None

    def report(self):
        T = self.period
        cam, odom = self.n_img / T, self.n_odom / T
        self.n_img = self.n_odom = 0
        s = self.status if time.time() - self.t_status < 3 * T else None
        offline = bool(s and s.get("offline"))
        parts, warn = [], []
        if not offline:
            parts.append(f"camera {cam:.1f} Hz")
            parts.append(f"odom {odom:.0f} Hz")
            if cam < 0.5:
                warn.append("no camera frames (robot_up restarts the camera; check the robot terminal)")
            if odom < 1:
                warn.append("no odometry (robot_up: odom / send)")
        age = self.pose_age()
        try:
            rtab_up = "rtabmap" in self.get_node_names()
        except Exception:                                      # the graph can hiccup while nodes come and go
            rtab_up = True
        if not offline and not rtab_up:
            warn.append("RTAB-Map is NOT running (it crashed: look for [rtabmap-...] errors above; restart the launch)")
        if age is None:
            parts.append("pose MISSING")
            if offline or rtab_up:
                warn.append(f"no TF {self.map_frame} -> {self.base_frame} (odometry arriving? RTAB-Map getting images?)")
        elif age > 2.0:
            parts.append(f"pose stale {age:.0f} s")
            warn.append("pose not updating (odometry stopped / RTAB-Map stalled)")
        else:
            parts.append("pose ok" if not offline else "offline map")
        if s is None:
            parts.append("mapper silent")
            warn.append("no status from the mapper (starting / crashed: it restarts by itself)")
        else:
            last = s.get("last_keyframe_s")
            parts.append(f"{s['keyframes']} keyframes, {s['shown']}/{s['blocks']} blocks"
                         + ("" if last is None or offline else f", last {last:.0f} s ago"))
            if s.get("localizing"):
                parts.append(f"RELOCALIZING ({s.get('frames_waiting_localize', 0)} frames held back)")
                warn.append("resuming an old map: nothing is added until RTAB-Map recognises the place. Drive/turn so "
                            "the camera sees somewhere it mapped before (shell: `localized` to start anyway)")
            if s.get("dropped_no_pose"):
                parts.append(f"{s['dropped_no_pose']} frames without pose")
            if s.get("kf_dropped"):
                parts.append(f"{s['kf_dropped']} keyframes dropped (mapper too slow)")
            if s.get("prompt"):
                parts.append(f"\"{s['prompt']}\": {s['detections']} detection(s)")
        line = " | ".join(parts)
        print(time.strftime("%H:%M:%S ") + line + ("" if not warn else "\n         ! " + "\n         ! ".join(warn)),
              flush=True)



def quiet_shutdown():
    """Ctrl-C: rclpy's background threads (TF listener) raise on the way out; those tracebacks only hide real errors"""
    import threading as _th
    names = ("ExternalShutdownException", "RCLError", "InvalidHandle")
    old = _th.excepthook
    _th.excepthook = lambda a: None if a.exc_type.__name__ in names else old(a)
    old_u = sys.unraisablehook
    sys.unraisablehook = lambda u: None if type(u.exc_value).__name__ in names else old_u(u)


def main():
    quiet_shutdown()
    rclpy.init()
    n = Health()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception) as e:
        if type(e).__name__ not in ("KeyboardInterrupt", "ExternalShutdownException"):
            raise
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
