#!/usr/bin/env python3
"""
Numbers for a block map, to compare mapping versions without eyeballing RViz. The floor / obstacle grid is the
planner's own (prompt_plan.py Grid, shell.py's default settings), so "free floor" here = what the planner can use.

Offline, one column per map (a run folder, or any embedded_map.npz, e.g. from rebuild_live_map.py):
    python3 tools/map_metrics.py ~/nico_ws/scenes/live_20261202_180509
    python3 tools/map_metrics.py /tmp/old/embedded_map.npz /tmp/new/embedded_map.npz
    python3 tools/map_metrics.py <map> --plan inflate=0.2 base_height=0.32     # other planner settings
  robot = the last keyframe (camera position - 0.08 m), like the offline stand-in.

Live (next to a running live.launch.py; needs ROS sourced, reads topics only):
    PYTHONNOUSERSITE=1 python3 tools/map_metrics.py --live            # PYTHONNOUSERSITE: matplotlib for the plot
  every 2 s one CSV row in the run folder (map_metrics_<time>.csv; the mapper's out_dir, --out to change);
  Ctrl-C prints a summary (incl. time to 10 / 20 / 40 m2 of free floor) and saves map_metrics_<time>.png.

What the numbers mean (cells of `cell` m, 10 cm):
  blocks              shown blocks (cubes) in the map
  footprint m2        mapped area: cells with a floor or obstacle block, small gaps closed (0.3 m) and enclosed
                      gaps filled; the robot's own footprint is NOT counted as floor here (the planner does that)
  free floor m2       floor cells outside the no-go (inflated obstacles)
  reachable m2        free floor the robot can drive to from where it stands (the "boxed in" check)
  floor holes %       unknown cells (no floor, no obstacle) inside the footprint
  no-go %             inflated obstacle cells inside the footprint
  near: ...           the same within --near m (1.5) of the robot, as % of that disk
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_plan import Grid, floor_height, dilate, FREE, UNKNOWN, cloud_xyz  # noqa: E402

# shell.py's planner defaults (the shell declares them as ROS parameters, so they're repeated here)
PLAN = dict(base_height=0.30, cell=0.10, step=0.12, clearance=0.55, floor_tol=0.08, inflate=0.05, soft=0.30)
CAM_Z = 0.08            # camera above base_link, as the mapper's load_cam_z (stand-in robot)
CLOSE = 0.3             # m: gaps this small inside the mapped area count as mapped area (holes), not outside
SCENES = Path.home() / "nico_ws" / "scenes"


# ------------------------------------------------------------------ grid metrics (numpy, no ROS)
def _flood(seed, passable):
    """cells of `passable` connected (8-neighbours) to `seed` (grown step by step: numpy only, no scipy, which is
    broken in the system python here)"""
    r = seed & passable
    n_old = -1
    while int(r.sum()) != n_old:
        n_old = int(r.sum())
        r = dilate(r, 1.5) & passable
    return r


def footprint_mask(known, close_cells):
    """known cells, gaps up to 2*close closed (dilate then erode), then everything not reachable from the grid
    border (enclosed unknown) filled in"""
    m = dilate(known, close_cells)
    m = ~dilate(~m, close_cells)
    m |= known
    border = np.zeros_like(m)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    return ~_flood(border, ~m)


def grid_metrics(points, robot_xyz, plan=None, near=1.5):
    kw = dict(PLAN, **(plan or {}))
    base_height, cell = kw.pop("base_height"), kw.pop("cell")
    rxy = np.asarray(robot_xyz[:2], float)
    fz = floor_height(points, robot_xyz[2] - base_height) if len(points) else robot_xyz[2] - base_height
    g = Grid(points, rxy, fz, cell=cell, footprint=0.0, **kw)
    a = cell * cell
    known = g.state != UNKNOWN
    fp = footprint_mask(known, CLOSE / cell)
    free = (g.state == FREE) & ~g.lethal
    yy, xx = np.mgrid[0:g.H, 0:g.W]
    r = g.to_cell(rxy[None])[0]
    d2 = (xx - r[0]) ** 2 + (yy - r[1]) ** 2
    under = d2 <= (0.4 / cell) ** 2                      # the robot stands here: drivable even if unseen (planner)
    seed = np.zeros_like(free)
    if g.inside(r[0], r[1]):
        seed[r[1], r[0]] = True
    reach = _flood(seed, free | (under & ~g.obst)) & free
    nfp = max(int(fp.sum()), 1)
    disk = d2 <= (near / cell) ** 2
    nd = max(int(disk.sum()), 1)
    return {"floor_z": fz, "footprint_m2": fp.sum() * a, "free_m2": free.sum() * a, "reach_m2": reach.sum() * a,
            "holes_pct": 100.0 * (fp & ~known).sum() / nfp, "nogo_pct": 100.0 * (fp & g.lethal).sum() / nfp,
            "near_free_m2": (disk & free).sum() * a, "near_holes_pct": 100.0 * (disk & ~known).sum() / nd,
            "near_nogo_pct": 100.0 * (disk & g.lethal).sum() / nd}


# ------------------------------------------------------------------ offline
def load_map(path):
    p = Path(path).expanduser()
    f = p / "embedded_map.npz" if p.is_dir() else p
    if not f.exists():
        sys.exit("no %s (run `save` in the shell first, or give an embedded_map.npz)" % f)
    z = np.load(f, allow_pickle=True)
    if "ijk" in z.files:                                 # what the mapper draws (render:=blocks): cube centres
        pts = (z["ijk"].astype(np.float64) + 0.5) * float(z["voxel"])
    else:
        pts = z["points"].astype(np.float64)
    kfs = np.asarray(z["keyframes"], float) if "keyframes" in z.files else np.zeros((0, 4, 4))
    return f, pts, kfs


def label(f):
    parts = f.parent.parts
    return "/".join(parts[-2:]) if f.parent.name not in ("", ".") else f.name


def offline(a):
    plan = parse_plan(a.plan)
    cols = []
    for m in a.maps:
        f, pts, kfs = load_map(m)
        if len(kfs) == 0:
            sys.exit("%s has no keyframes: no robot position to measure from" % f)
        T = kfs[-1]
        robot = np.array([T[0, 3], T[1, 3], T[2, 3] - CAM_Z])
        track = kfs[:, :2, 3]
        g = grid_metrics(pts, robot, plan, a.near)
        g.update(name=label(f), blocks=len(pts), keyframes=len(kfs),
                 track_m=float(np.linalg.norm(np.diff(track, axis=0), axis=1).sum()) if len(kfs) > 1 else 0.0)
        cols.append(g)
    rows = [("blocks", "blocks", "%d"), ("keyframes", "keyframes", "%d"), ("track m", "track_m", "%.1f"),
            ("floor z", "floor_z", "%.2f"), ("footprint m2", "footprint_m2", "%.1f"), ("free floor m2", "free_m2", "%.1f"),
            ("reachable m2", "reach_m2", "%.1f"), ("floor holes %", "holes_pct", "%.1f"), ("no-go %", "nogo_pct", "%.1f"),
            ("near: free m2", "near_free_m2", "%.1f"), ("near: holes %", "near_holes_pct", "%.1f"),
            ("near: no-go %", "near_nogo_pct", "%.1f")]
    w = max(14, *(len(c["name"]) for c in cols))
    print("planner grid: " + " ".join("%s %g" % kv for kv in dict(PLAN, **plan).items()) + "; near = %g m of the robot "
          "(last keyframe)" % a.near)
    print("%-15s" % "" + "".join(" %*s" % (w, c["name"]) for c in cols))
    for title, k, fmt in rows:
        print("%-15s" % title + "".join(" %*s" % (w, fmt % c[k]) for c in cols))
    if len(cols) == 2:
        print("%-15s" % "" + " %*s" % (w, "") + " %*s" % (w, "(2nd - 1st)"))
        for title, k, fmt in rows[:1] + rows[4:9]:
            d = cols[1][k] - cols[0][k]
            print("%-15s" % title + " %*s" % (w, "") + " %*s" % (w, ("+" if d >= 0 else "") + fmt % d))


def parse_plan(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in PLAN:
            sys.exit("unknown planner setting %r (have: %s)" % (k, ", ".join(PLAN)))
        out[k] = float(v)
    return out


# ------------------------------------------------------------------ live
def live(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
    from rclpy.time import Time
    from rclpy.duration import Duration
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String
    from rcl_interfaces.srv import GetParameters
    import tf2_ros

    plan = parse_plan(a.plan)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
    rclpy.init()
    node = Node("map_metrics")
    st = {"status": None, "cloud": None, "cloud_v": 0}
    node.create_subscription(String, "/semantic_map/status", lambda m: st.update(status=json.loads(m.data)), 10)

    def on_cloud(m):
        st["cloud"], st["cloud_v"] = m, st["cloud_v"] + 1
    node.create_subscription(PointCloud2, "/semantic_map/cloud", on_cloud, latched)
    tf = tf2_ros.Buffer()
    tf2_ros.TransformListener(tf, node, spin_thread=False)

    out_dir = Path(a.out).expanduser() if a.out else None
    if out_dir is None:                                  # the mapper's run folder
        cli = node.create_client(GetParameters, "/semantic_mapper/get_parameters")
        if cli.wait_for_service(timeout_sec=3.0):
            fut = cli.call_async(GetParameters.Request(names=["out_dir", "load", "standin"]))
            rclpy.spin_until_future_complete(node, fut, timeout_sec=3.0)
            v = fut.result().values if fut.result() is not None else []
            if len(v) == 3:
                load = Path(v[1].string_value).expanduser() if v[1].string_value else None
                if load is not None and v[2].bool_value:     # offline (load:=): the loaded map's folder
                    out_dir = load if load.is_dir() else load.parent
                else:
                    out_dir = Path(v[0].string_value)
        if out_dir is None:
            runs = sorted(SCENES.glob("live_*"))
            if not runs:
                sys.exit("no mapper answering and no run folder in %s: use --out" % SCENES)
            out_dir = runs[-1]
            print("mapper didn't say its run folder, using the newest: %s" % out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / time.strftime("map_metrics_%Y%m%d_%H%M%S")
    fcsv = open(str(stem) + ".csv", "w", newline="")
    cols = ["t", "dist_m", "keyframes", "blocks_shown", "free_m2", "reach_m2", "holes_pct", "nogo_pct",
            "near_free_m2", "near_holes_pct", "near_nogo_pct", "floor_z", "pose_lag_s", "robot_x", "robot_y"]
    wr = csv.DictWriter(fcsv, cols)
    wr.writeheader()
    print("writing %s.csv every %g s (Ctrl-C: summary + plot)" % (stem, a.period))
    t0, rows, last_xy, dist = time.monotonic(), [], None, 0.0
    cache = {"key": None, "m": None}

    def tick():
        nonlocal last_xy, dist
        try:
            tr = tf.lookup_transform(a.map_frame, a.base_frame, Time(), timeout=Duration(seconds=0.1))
            p = tr.transform.translation
            robot = np.array([p.x, p.y, p.z])
        except Exception:
            robot = None
        s = st["status"] or {}
        if robot is not None:
            if last_xy is not None:
                step = float(np.hypot(*(robot[:2] - last_xy)))
                if step > 0.02:                               # pose jitter isn't walking
                    dist += step
                    last_xy = robot[:2]
            else:
                last_xy = robot[:2]
        m = {}
        if robot is not None and st["cloud"] is not None:
            key = (st["cloud_v"], tuple(np.round(robot / 0.05)))
            if key != cache["key"]:
                cache["key"], cache["m"] = key, grid_metrics(cloud_xyz(st["cloud"]).astype(np.float64), robot, plan,
                                                             a.near)
            m = cache["m"]
        row = {"t": round(time.monotonic() - t0, 1), "dist_m": round(dist, 2), "keyframes": s.get("keyframes"),
               "blocks_shown": s.get("shown"), "pose_lag_s": s.get("pose_lag_s"),
               "robot_x": None if robot is None else round(float(robot[0]), 2),
               "robot_y": None if robot is None else round(float(robot[1]), 2)}
        for k in cols:
            if k in m:
                row[k] = round(float(m[k]), 3 if k == "floor_z" else 2)
        wr.writerow(row)
        fcsv.flush()
        rows.append(row)
        if robot is None:
            print("  t %5.0f s: no TF %s -> %s yet" % (row["t"], a.map_frame, a.base_frame))
        elif not m:
            print("  t %5.0f s: no /semantic_map/cloud yet" % row["t"])
        elif len(rows) % 5 == 1:
            print("  t %5.0f s  %5.1f m walked  %s kf  %s blocks  free %.1f m2 (reachable %.1f)  holes %.0f%%  "
                  "near: holes %.0f%% no-go %.0f%%" % (row["t"], dist, row["keyframes"], row["blocks_shown"],
                                                     m["free_m2"], m["reach_m2"], m["holes_pct"], m["near_holes_pct"],
                                                     m["near_nogo_pct"]))
    node.create_timer(a.period, tick)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception) as e:
        if not isinstance(e, KeyboardInterrupt) and "ExternalShutdown" not in type(e).__name__:
            print("stopped: %r" % e)
    fcsv.close()
    summary(rows, stem)
    try:
        node.destroy_node()
        rclpy.try_shutdown()
    except Exception:
        pass


def summary(rows, stem):
    ok = [r for r in rows if r.get("free_m2") is not None]
    print("\nmap metrics, %d rows -> %s.csv" % (len(rows), stem))
    if not ok:
        print("  no map / pose seen: nothing to summarise")
        return
    last = ok[-1]
    print("  %.0f s, %.1f m walked, %s keyframes, %s blocks shown" % (last["t"], last["dist_m"], last["keyframes"],
                                                                    last["blocks_shown"]))
    print("  now: free floor %.1f m2 (reachable %.1f), holes %.1f %%, no-go %.1f %%; near the robot: holes %.0f %%, "
          "no-go %.0f %%" % (last["free_m2"], last["reach_m2"], last["holes_pct"], last["nogo_pct"],
                              last["near_holes_pct"], last["near_nogo_pct"]))
    for goal in (10, 20, 40):
        hit = next((r for r in ok if r["free_m2"] >= goal), None)
        print("  %2d m2 free floor: %s" % (goal, "after %.0f s, %.1f m walked" % (hit["t"], hit["dist_m"]) if hit
                                           else "not reached"))
    lags = [r["pose_lag_s"] for r in rows if r.get("pose_lag_s") is not None]
    if lags:
        print("  pose lag: median %.2f s, max %.2f s" % (float(np.median(lags)), max(lags)))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("  no plot: matplotlib doesn't load (%s); run with PYTHONNOUSERSITE=1" % str(e)[:80])
        return
    t = [r["t"] / 60.0 for r in ok]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t, [r["free_m2"] for r in ok], color="#257de0", lw=2, label="free floor")
    ax.plot(t, [r["reach_m2"] for r in ok], color="#f47230", lw=2, label="reachable from the robot")
    for goal in (10, 20, 40):
        ax.axhline(goal, color="#dddddd", lw=1, zorder=0)
    ax.set_xlabel("time (min)"); ax.set_ylabel("m2"); ax.set_ylim(bottom=0)
    ax.set_title("floor area vs time (%s)" % stem.name, loc="left", fontsize=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(str(stem) + ".png", dpi=110)
    print("  plot: %s.png" % stem)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("maps", nargs="*", help="run folders or embedded_map.npz files (offline)")
    ap.add_argument("--live", action="store_true", help="measure the running mapper every --period s")
    ap.add_argument("--period", type=float, default=2.0)
    ap.add_argument("--out", default=None, help="live: folder for the CSV / plot (default: the mapper's run folder)")
    ap.add_argument("--near", type=float, default=1.5, help="m around the robot for the near: numbers")
    ap.add_argument("--plan", nargs="*", default=[], help="planner settings, e.g. inflate=0.2 base_height=0.32")
    ap.add_argument("--map_frame", default="map")
    ap.add_argument("--base_frame", default="base_link")
    a = ap.parse_args()
    if a.live:
        live(a)
    elif a.maps:
        offline(a)
    else:
        ap.error("give map folders / .npz files, or --live")


if __name__ == "__main__":
    main()
