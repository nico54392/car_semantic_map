#!/usr/bin/env python3
"""
Type prompts for the live semantic map, one per line, and see how many points match.
No conda needed (only ROS):

    source /opt/ros/humble/setup.bash
    python3 tools/prompt_console.py

At the prompt:
    chair                 look for "chair" (RViz recolours the map, matches = red boxes)
    t 0.4                 threshold (default the mapper's, 0.5)
    save                  save the map (embedded_map.npz in the run folder)
    clear                 start the map over
    quit
"""
import threading, time

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger


class Console(Node):
    def __init__(self):
        super().__init__("prompt_console")
        self.pub = self.create_publisher(String, "/semantic_map/prompt", 10)
        self.n_match = self.n_all = None
        self.t_match = self.t_all = 0.0
        self.create_subscription(PointCloud2, "/semantic_map/matches", self.on_match, 1)
        self.create_subscription(PointCloud2, "/semantic_map/cloud", self.on_all, 1)

    def on_match(self, m):
        self.n_match, self.t_match = m.width * m.height, time.time()

    def on_all(self, m):
        self.n_all, self.t_all = m.width * m.height, time.time()

    def call(self, srv, typ, req):
        cli = self.create_client(typ, srv)
        if not cli.wait_for_service(timeout_sec=2.0):
            return None
        fut = cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 30:
            time.sleep(0.05)
        return fut.result()


def main():
    rclpy.init()
    node = Console()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print(__doc__.split("At the prompt:")[1].rstrip())
    while True:
        try:
            line = input("prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("quit", "exit", "q"):
            break
        if line in ("save", "clear"):
            r = node.call(f"/semantic_map/{line}", Trigger, Trigger.Request())
            print("  " + (r.message if r else "mapper not running?"))
            continue
        if line.split()[0] in ("t", "threshold") and len(line.split()) == 2:
            try:
                v = float(line.split()[1])
            except ValueError:
                print("  t <number>, e.g. t 0.4"); continue
            req = SetParameters.Request()
            req.parameters = [Parameter(name="threshold", value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE,
                                                                               double_value=v))]
            r = node.call("/semantic_mapper/set_parameters", SetParameters, req)
            print(f"  threshold {v}" if r else "  mapper not running?")
            continue
        t0 = time.time()
        node.pub.publish(String(data=line))
        while time.time() - t0 < 4 and node.t_match < t0 + 0.05:   # wait for the recoloured map
            time.sleep(0.05)
        if node.t_match > t0:
            print(f"  {node.n_match} of {node.n_all} points match \"{line}\"")
        else:
            print("  sent (no answer from the mapper yet: is it running?)")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
