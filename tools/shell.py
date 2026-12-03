#!/usr/bin/env python3
"""
The one interactive terminal for the live semantic map (terminal 2; terminal 1 = config/live/live.launch.py):
type a word, get the ranked detections AND a path to the best one, drawn in RViz. PLANS ONLY: nothing is sent to the
robot.

    source /opt/ros/humble/setup.bash && cd ~/nico_ws/src/car_semantic_map && python3 tools/shell.py

  chair                 look for it: ranked detections; then pick one (replans when the map or the robot moves)
  go 2  (or just 2)     path to that one from the ranking (no path until you pick)
  next / prev           path to the next / previous detection
  pick nearest          instead of the ranking: nearest (by path) | biggest | farthest | rank
  standoff 1.2          stop this far from objects (m)        unknown on|off   allow unseen space
  look 1.0              before unseen floor: stop this far from it and look first (0 = cross blind)
  localized             resume: start adding to the old map without waiting for RTAB-Map to recognise the place
  grid                  what the planner sees around the robot (floor height, obstacle counts)
  plan inflate 0.25     planner setting (inflate, soft, step, clearance, floor_tol, cell...); `plan` lists them
  from 2.0 1.5          plan from this map point (testing)    from robot       back to the robot
  t 0.4                 detection gate (a cluster's own probability)
  set det_min 8         any mapper setting (det_block, det_rank_T, l_max, max_depth, ...)
  classes a, b, c       block classes                          legend           class colours + counts
  mode cosine|prob      heatmap score                          conf 0.3         grey out unsure blocks
  save                  save the map (prints the folder)       load <folder>    load a saved map into the mapper
  clear                 forget the prompt + path               reset            empty the map (start over)
  status                health of the mapper                   help | quit
"""
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from rclpy.duration import Duration
from rclpy.time import Time
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger
from nav_msgs.msg import Path as PathMsg, OccupancyGrid
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker
import tf2_ros

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_plan import plan, cloud_xyz, FREE                                       # noqa: E402

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE,
                     history=HistoryPolicy.KEEP_LAST)
MAPPER = "/semantic_mapper/set_parameters"
HELP = """  chair                 look for it: ranked detections; then pick one (replans when the map or the robot moves)
  go 2  (or just 2)     path to that one from the ranking (no path until you pick)
  next / prev           path to the next / previous detection
  pick nearest          instead of the ranking: nearest (by path) | biggest | farthest | rank
  standoff 1.2          stop this far from objects (m)        unknown on|off   allow unseen space
  look 1.0              before unseen floor: stop this far from it and look first (0 = cross blind)
  localized             resume: start adding to the old map without waiting for RTAB-Map to recognise the place
  grid                  what the planner sees around the robot (floor height, obstacle counts)
  plan inflate 0.25     planner setting (inflate, soft, step, clearance, floor_tol, cell...); `plan` lists them
  from 2.0 1.5          plan from this map point (testing)    from robot       back to the robot
  t 0.4                 detection gate (a cluster's own probability)
  set det_min 8         any mapper setting (det_block, det_rank_T, l_max, max_depth, ...)
  classes a, b, c       block classes                          legend           class colours + counts
  mode cosine|prob      heatmap score                          conf 0.3         grey out unsure blocks
  save                  save the map (prints the folder)       load <folder>    load a saved map into the mapper
  clear                 forget the prompt + path               reset            empty the map (start over)
  status                health of the mapper                   help | quit"""


def pval(v):
    if isinstance(v, bool):
        return ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=v)
    if isinstance(v, (int, float)):
        return ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(v))
    return ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=str(v))


class Shell(Node):
    def __init__(self):
        super().__init__("semantic_map_shell")
        P = lambda n, d: self.declare_parameter(n, d).value
        self.map_frame, self.base_frame = P("map_frame", "map"), P("base_frame", "base_link")
        self.kw = dict(base_height=float(P("base_height", 0.30)), cell=float(P("cell", 0.10)),
                       standoff=float(P("standoff", 1.0)), min_blocks=int(P("min_blocks", 5)),
                       step=float(P("step", 0.12)), clearance=float(P("clearance", 0.55)),
                       inflate=float(P("inflate", 0.05)), soft=float(P("soft", 0.30)), look=float(P("look", 1.0)),
                       floor_tol=float(P("floor_tol", 0.08)))
        self.pick, self.allow_unknown, self.rank_from, self.start_xy = "rank", False, 0, None
        self.chosen = None                                    # (x, y) of the instance you picked; None = no path yet
        self.prompt, self.dets, self.legend, self.status = "", None, None, None
        self.all = self.match = None
        self.v_all = self.v_match = 0                         # bump when a new cloud arrives
        self.last_key, self.last_msg, self.want = None, "", False
        self.t_ask = None                                     # when the current prompt was sent (no answer yet)
        self.lock = threading.Lock()
        self.tf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf, self, spin_thread=True)
        self.create_subscription(PointCloud2, "/semantic_map/cloud", self.on_all, LATCHED)
        self.create_subscription(PointCloud2, "/semantic_map/matches", self.on_match, LATCHED)
        self.create_subscription(String, "/semantic_map/detections", self.on_dets, LATCHED)
        self.create_subscription(String, "/semantic_map/legend", lambda m: setattr(self, "legend", m.data), LATCHED)
        self.create_subscription(String, "/semantic_map/status", self.on_status, 10)
        self.pub_prompt = self.create_publisher(String, "/semantic_map/prompt", 10)
        self.pub_path = self.create_publisher(PathMsg, "/semantic_plan/path", LATCHED)
        self.pub_goal = self.create_publisher(PoseStamped, "/semantic_plan/goal", LATCHED)
        self.pub_grid = self.create_publisher(OccupancyGrid, "/semantic_plan/grid", LATCHED)
        self.pub_mark = self.create_publisher(Marker, "/semantic_plan/target", QoSProfile(  # target + goal arrow
            depth=5, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST))
        self.create_timer(1.0, self.tick)

    # ---- inputs
    def on_all(self, m):
        with self.lock:
            self.all, self.v_all = m, self.v_all + 1

    def on_match(self, m):
        with self.lock:
            self.match, self.v_match = m, self.v_match + 1

    def on_dets(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            fresh = self.prompt and d.get("prompt") == self.prompt and d != self.dets
            self.dets = d
            if fresh:
                self.t_ask = None
        if fresh:
            self.print_dets(d)
            self.want = True

    def on_status(self, m):
        try:
            self.status = json.loads(m.data)
        except ValueError:
            pass

    def robot(self):
        try:
            t = self.tf.lookup_transform(self.map_frame, self.base_frame, Time(), timeout=Duration(seconds=0.2))
            p, q = t.transform.translation, t.transform.rotation
            return np.array([p.x, p.y, p.z]), math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        except Exception:
            return None, None

    # ---- planning: only when the prompt, the map or the robot (>0.3 m / >20 deg) changed
    def tick(self):
        if self.t_ask is not None and time.time() - self.t_ask > 8.0:
            self.t_ask = None
            self.say(f'no answer about "{self.prompt}" from the mapper after 8 s (still starting, busy, or not '
                     "running? `status`). Type it again to retry")
        if not self.prompt or self.dets is None or self.dets.get("prompt") != self.prompt:
            return
        if self.pick == "rank" and self.chosen is None:      # wait for you to pick one (`go 2`, or just `2`)
            return
        r, yaw = self.robot()
        rk = None if r is None else (round(r[0] / 0.3), round(r[1] / 0.3), round(yaw / 0.35))
        key = (self.v_all, self.v_match, rk, self.start_xy, self.chosen, self.pick, self.allow_unknown,
               tuple(sorted(self.kw.items())))
        if key == self.last_key and not self.want:
            return
        self.last_key, self.want = key, False
        self.run(r)

    def run(self, r):
        with self.lock:
            A_msg, M_msg = self.all, self.match
        if A_msg is None:
            self.say("no map yet (is the mapper running?)"); return
        A = cloud_xyz(A_msg)
        M, rank = cloud_xyz(M_msg, with_intensity=True) if M_msg is not None else (np.zeros((0, 3)), np.zeros(0))
        if self.start_xy is not None:
            z = r[2] if r is not None else (float(np.percentile(A[:, 2], 5)) + self.kw["base_height"] if len(A) else 0.0)
            r = np.array([self.start_xy[0], self.start_xy[1], z])
        if r is None:
            self.say(f"no robot pose (TF {self.map_frame} -> {self.base_frame}): live = RTAB-Map/odometry, offline = "
                     "load a map, or `from x y`"); return
        ranks = sorted({int(x) for x in np.round(rank) if x >= 1})
        groups = [np.nonzero(np.round(rank) == k)[0] for k in ranks] if ranks else []
        if not groups:
            self.clear_path(); self.say(f'"{self.prompt}": no detections to plan to'); return
        if self.pick == "rank":                              # follow the instance you picked, even if its rank changes
            cen = np.array([M[g_][:, :2].mean(0) for g_ in groups])
            d = np.linalg.norm(cen - np.asarray(self.chosen), axis=1)
            k = int(np.argmin(d))
            if d[k] > 1.5:
                self.clear_path()
                self.say(f'"{self.prompt}": lost the one you picked (nothing within 1.5 m of where it was); pick again')
                return
            if k != self.rank_from:
                self.say(f"  (the one you picked is now #{k + 1})")
            self.rank_from, self.chosen = k, tuple(np.round(cen[k], 2))
        res = plan(A, M, r, pick=self.pick, allow_unknown=self.allow_unknown, groups=groups,
                   rank_from=self.rank_from, **self.kw)
        self.last_diag = res.get("diag", "")
        self.publish(res)
        self.say(("path: " if res["ok"] else "no path: ") + res["msg"])

    def say(self, text):
        if text != self.last_msg:
            self.last_msg = text
            print("\n  " + text + "\nmap> ", end="", flush=True)

    def print_dets(self, d):
        dets = d.get("detections", [])
        if not dets:
            print(f'\n  "{d.get("prompt")}": no detections (no cluster passes the gate; `t 0.4` to loosen)\nmap> ',
                  end="", flush=True); return
        lines = [f'\n  "{d.get("prompt")}": {len(dets)} detection(s)']
        for x in dets[:8]:
            c = x["centroid"]
            lines.append(f"   #{x['rank']}  p {x['p_rank']:.2f}  gate {x['p_gate']:.2f}  {x['size']:5d} blocks  "
                         f"at ({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f})")
        if self.pick == "rank" and self.chosen is None:
            lines.append(f"  type a number (1-{len(dets)}) to plan a path to it")
        print("\n".join(lines) + "\nmap> ", end="", flush=True)

    # ---- outputs
    def publish(self, res):
        stamp = self.get_clock().now().to_msg()
        g = res["grid"]
        og = OccupancyGrid()
        og.header.frame_id, og.header.stamp = self.map_frame, stamp
        og.info.resolution, og.info.width, og.info.height = g.cell, g.W, g.H
        og.info.origin.position.x, og.info.origin.position.y = float(g.origin[0]), float(g.origin[1])
        og.info.origin.position.z = float(res["floor_z"])
        og.info.origin.orientation.w = 1.0
        d = np.full((g.H, g.W), -1, np.int8)
        d[g.state == FREE] = 0
        d[g.near] = 50
        d[g.lethal] = 100
        og.data = d.ravel().tolist()
        self.pub_grid.publish(og)
        if not res["ok"]:
            self.clear_path(); return
        path = PathMsg(); path.header.frame_id, path.header.stamp = self.map_frame, stamp
        z = res["floor_z"] + 0.05
        for x, y in res["path"]:
            ps = PoseStamped(); ps.header = path.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = float(x), float(y), z
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.pub_path.publish(path)
        gx, gy, yaw = res["goal"]
        goal = PoseStamped(); goal.header = path.header
        goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = float(gx), float(gy), z
        goal.pose.orientation.z, goal.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub_goal.publish(goal)
        c = res["blob"].mean(0)
        mk = Marker(); mk.header = path.header; mk.ns, mk.id = "target", 0
        mk.type, mk.action = Marker.SPHERE, Marker.ADD
        mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = map(float, c)
        mk.pose.orientation.w = 1.0
        mk.scale.x = mk.scale.y = mk.scale.z = 0.25
        mk.color.r, mk.color.g, mk.color.b, mk.color.a = 1.0, 0.2, 0.8, 0.9
        self.pub_mark.publish(mk)
        ar = Marker(); ar.header = path.header; ar.ns, ar.id = "goal", 0          # goal arrow (deletable, unlike a Pose)
        ar.type, ar.action = Marker.ARROW, Marker.ADD
        ar.pose = goal.pose
        ar.scale.x, ar.scale.y, ar.scale.z = 0.5, 0.08, 0.08
        ar.color.r, ar.color.g, ar.color.b, ar.color.a = 1.0, 0.2, 0.8, 1.0
        self.pub_mark.publish(ar)

    def clear_path(self):
        p = PathMsg(); p.header.frame_id = self.map_frame
        self.pub_path.publish(p)
        for ns in ("target", "goal"):
            mk = Marker(); mk.header.frame_id = self.map_frame; mk.ns, mk.id, mk.action = ns, 0, Marker.DELETE
            self.pub_mark.publish(mk)

    # ---- talking to the mapper
    def call(self, srv, typ, req, timeout=30.0):
        cli = self.create_client(typ, srv)
        try:
            if not cli.wait_for_service(timeout_sec=2.0):
                return None
            fut = cli.call_async(req)
            t0 = time.time()
            while not fut.done() and time.time() - t0 < timeout:
                time.sleep(0.05)
            return fut.result() if fut.done() else None
        finally:
            self.destroy_client(cli)

    def set_param(self, name, value):
        req = SetParameters.Request()
        req.parameters = [Parameter(name=name, value=pval(value))]
        r = self.call(MAPPER, SetParameters, req)
        if r is None:
            return "mapper not running?"
        res = r.results[0]
        return f"{name} = {value}" if res.successful else f"couldn't set {name}: {res.reason or 'refused'}"

    def pick_rank(self, k):
        dets = (self.dets or {}).get("detections", [])
        if not dets:
            print("  no detections to pick from (type a prompt first)"); return
        if not 0 <= k < len(dets):
            print(f"  pick 1..{len(dets)}"); return
        c = dets[k]["centroid"]
        with self.lock:
            self.pick, self.rank_from, self.chosen, self.want = "rank", k, (float(c[0]), float(c[1])), True
        self.last_msg = ""                                    # print the path line even if it's the same as before
        print(f"  going for #{k + 1} at ({c[0]:.1f}, {c[1]:.1f}); it keeps following that one if the ranking shuffles")

    def ask(self, text):
        with self.lock:
            self.prompt, self.rank_from, self.last_key, self.dets = text, 0, None, None
            self.chosen, self.t_ask = None, (time.time() if text else None)
        self.clear_path()
        self.last_msg = ""
        self.pub_prompt.publish(String(data=text))


def quiet_shutdown():
    """quit: the TF listener's thread raises on the way out; that traceback only hides real errors"""
    names = ("ExternalShutdownException", "RCLError", "InvalidHandle")
    old = threading.excepthook
    threading.excepthook = lambda a: None if a.exc_type.__name__ in names else old(a)
    old_u = sys.unraisablehook
    sys.unraisablehook = lambda u: None if type(u.exc_value).__name__ in names else old_u(u)


def main():
    quiet_shutdown()
    rclpy.init()
    node = Shell()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print(HELP)
    print("\n  plans only: nothing is sent to the robot\n")
    while True:
        try:
            line = input("map> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        head, _, rest = line.partition(" ")
        rest = rest.strip()
        if line in ("quit", "exit", "q"):
            break
        if line == "help":
            print(HELP); continue
        if line in ("next", "prev"):
            k = node.rank_from + (1 if line == "next" else -1) if node.chosen is not None else 0
            node.pick_rank(k); continue
        if head == "go" or line.isdigit():
            try:
                node.pick_rank(int(rest if head == "go" else line) - 1)
            except ValueError:
                print("  go <number from the ranking>")
            continue
        if head == "pick" and rest in ("rank", "nearest", "biggest", "farthest"):
            node.pick = rest; node.want = True; print(f"  pick {rest}"); continue
        if head == "standoff":
            try:
                node.kw["standoff"] = float(rest); print(f"  standoff {rest} m")
            except ValueError:
                print("  standoff <metres>")
            continue
        if line == "localized":
            print("  " + node.set_param("localized", True) + " (the mapper starts adding to the old map now)"); continue
        if line == "grid":
            print("  " + (getattr(node, "last_diag", "") or "no plan yet (pick a detection first)")); continue
        if head == "plan":
            k, _, v = rest.partition(" ")
            if k in node.kw and k not in ("min_blocks",):
                try:
                    node.kw[k] = float(v); node.want = True; print(f"  planner {k} = {v}"); continue
                except ValueError:
                    pass
            print("  " + "   ".join(f"{k} {v:g}" for k, v in node.kw.items()) + "\n  plan <name> <value>, e.g. plan inflate 0.25")
            continue
        if head == "look":
            try:
                node.kw["look"] = float(rest); node.want = True; print(f"  look {rest} m")
            except ValueError:
                print("  look <metres> (0 = cross unseen floor blind)")
            continue
        if head == "unknown" and rest in ("on", "off"):
            node.allow_unknown = rest == "on"; print(f"  unknown space {rest}"); continue
        if head == "from":
            if rest == "robot":
                node.start_xy = None; print("  planning from the robot"); continue
            try:
                x, y = map(float, rest.split()); node.start_xy = (x, y); print(f"  planning from ({x}, {y})")
            except ValueError:
                print("  from <x> <y> | from robot")
            continue
        if head in ("t", "threshold") and rest:
            try:
                print("  " + node.set_param("threshold", float(rest)))
            except ValueError:
                print("  t <number>")
            continue
        if head == "set" and len(rest.split()) == 2:
            name, val = rest.split()
            try:
                v = float(val)
            except ValueError:
                v = {"true": True, "on": True, "false": False, "off": False}.get(val.lower(), val)
            print("  " + node.set_param(name, v)); continue
        if head == "classes":
            print("  " + node.set_param("classes", rest)); continue
        if head == "conf" and rest:
            try:
                print("  " + node.set_param("min_conf", float(rest)))
            except ValueError:
                print("  conf <number>")
            continue
        if head == "mode" and rest in ("cosine", "prob"):
            print("  " + node.set_param("mode", rest)); continue
        if line == "legend":
            if not node.legend:
                print("  no legend yet"); continue
            d = json.loads(node.legend)
            for c in sorted(d["classes"], key=lambda c: -c["blocks"]):
                r, g, b = c["rgb"]
                print(f"  \033[48;2;{r};{g};{b}m    \033[0m {c['name']:<16} {c['blocks']} blocks")
            continue
        if line == "save":
            r = node.call("/semantic_map/save", Trigger, Trigger.Request(), timeout=60)
            print("  " + (r.message if r else "mapper not running?")); continue
        if head == "load" and rest:
            print("  " + node.set_param("load", str(Path(rest).expanduser()))); continue
        if line == "reset":
            r = node.call("/semantic_map/clear", Trigger, Trigger.Request())
            print("  " + (r.message if r else "mapper not running?")); continue
        if line == "clear":
            node.ask(""); node.clear_path(); print("  cleared"); continue
        if line == "status":
            print("  " + json.dumps(node.status) if node.status else "  no status from the mapper"); continue
        node.ask(line)
        print(f'  looking for "{line}" ...')
    try:
        node.destroy_node()
        rclpy.shutdown()
    except Exception:
        pass


if __name__ == "__main__":
    main()
