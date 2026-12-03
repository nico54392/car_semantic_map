#!/usr/bin/env python3
"""
Camera restart report from robot_up's event log (runs on the PC or the dog, Python 3.8+, no ROS).

    python3 tools/camera_report.py ~/robot_up_logs/camera_events.jsonl
    python3 tools/camera_report.py camera_events.jsonl --plot restarts.png      # needs matplotlib
    python3 tools/camera_report.py camera_events.jsonl --last 1                  # only the last robot_up run
    python3 tools/camera_report.py camera_events.jsonl -v                        # + camera output / dmesg per restart

Get it from the dog:  env -u LD_LIBRARY_PATH scp unitree@192.168.2.18:~/robot_up_logs/camera_events.jsonl .

One block per robot_up run (same summary as its Ctrl-C), a total, then the timeline. Needs robot_up.py next to
it (it reuses the summary code). A run without a "stop" line (killed, power cut) counts up to its last event.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot_up import summarize, fmt_dur  # noqa: E402

REASONS = ["disconnect", "no_device", "hardware_error", "start_failure", "exited", "stale_frames"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]   # fixed slot per reason


def load(path):
    runs = collections.OrderedDict()
    bad = 0
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except ValueError:
            bad += 1                     # e.g. a half-written last line after a power cut
            continue
        r = runs.setdefault(e.get("session", "?"), {"start": None, "stop": None, "restarts": []})
        if e.get("event") == "start":
            r["start"] = e
        elif e.get("event") == "stop":
            r["stop"] = e
        elif e.get("event") == "restart":
            r["restarts"].append(e)
    if bad:
        print("(%d unreadable line(s) skipped)" % bad)
    return runs


def runtime(r):
    if r["stop"]:
        return float(r["stop"]["runtime_s"]), True
    ts = [e["t"] for e in r["restarts"]]
    return (max(ts) if ts else 0.0), False


def when(e):
    return e["wall_iso"].replace("T", " ") if e.get("wall_ok") else "t+%s (clock not set)" % fmt_dur(e["t"])


def temp_max(e):
    t = e.get("temps") or {}
    return max(t.values()) if t else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="camera_events.jsonl")
    ap.add_argument("--last", type=int, default=0, help="only the last N robot_up runs")
    ap.add_argument("--plot", nargs="?", const="", default=None,
                    help="save a PNG (default: next to the log, camera_restarts.png)")
    ap.add_argument("-v", "--verbose", action="store_true", help="camera output + dmesg lines of each restart")
    a = ap.parse_args()

    runs = load(a.log)
    if a.last:
        runs = collections.OrderedDict(list(runs.items())[-a.last:])
    if not runs:
        sys.exit("no events in %s" % a.log)

    total_t, all_rs = 0.0, []
    for sid, r in runs.items():
        rt, clean = runtime(r)
        total_t += rt
        all_rs += r["restarts"]
        first = r["start"] or (r["restarts"][0] if r["restarts"] else None)
        print("run %s, started %s%s" % (sid, when(first) if first else "?", "" if clean else
                                        "  [no stop line: killed? runtime counted to the last event]"))
        cur = r["stop"].get("current_run_s") if r["stop"] else None
        for l in summarize(r["restarts"], rt, cur):
            print("  " + l)
    if len(runs) > 1:
        print("all %d runs" % len(runs))
        for l in summarize(all_rs, total_t):
            print("  " + l)

    print("\ntimeline")
    print("  %-26s %-16s %8s %9s %7s %6s %s" % ("when", "reason", "run", "frames", "usb", "temp", "dmesg"))
    for sid, r in runs.items():
        for e in r["restarts"]:
            dm = e.get("dmesg")
            dms = dm if isinstance(dm, str) else "%d usb line(s)" % len(dm or [])
            tm = temp_max(e)
            print("  %-26s %-16s %8s %9s %7s %6s %s" % (
                when(e), e["reason"], fmt_dur(e.get("run_s")), fmt_dur(e.get("frames_s")),
                (e.get("usb") or {}).get("speed", "?"), "-" if tm is None else "%.0fC" % tm, dms))
            if a.verbose:
                for l in e.get("camera_tail") or []:
                    print("      cam | " + l)
                for l in (dm if isinstance(dm, list) else []):
                    print("      dmesg | " + l)
                for u in (e.get("usb") or {}).get("sysfs") or []:
                    print("      usb | %s %s at %s" % (u.get("dev"), u.get("product"), u.get("speed")))
                if e.get("via"):
                    print("      restarted on: %s" % {"message": "the camera's message", "no_frames": "no frames",
                                                       "exit": "the camera exiting"}.get(e["via"], e["via"]))
                if e.get("rails"):
                    print("      rails | " + ", ".join("%s %s" % kv for kv in sorted(e["rails"].items())))

    if a.plot is not None:
        out = Path(a.plot) if a.plot else Path(a.log).with_name("camera_restarts.png")
        plot(runs, out)


def plot(runs, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("no plot: matplotlib doesn't load here (%s). On the PC: PYTHONNOUSERSITE=1 python3 ..." % e)
        return
    # runs laid end to end (the Jetson clock can't be trusted), x = hours of robot_up runtime
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    off, n, xs, ys = 0.0, 0, [0.0], [0]
    pts = collections.defaultdict(list)
    for r in runs.values():
        rt, _ = runtime(r)
        for e in r["restarts"]:
            n += 1
            x = (off + e.get("t_event", e["t"])) / 3600.0
            xs += [x, x]; ys += [n - 1, n]
            pts[e["reason_kind"]].append((x, (e.get("run_s") or 0) / 60.0))
        off += rt
        if off > 0 and len(runs) > 1:
            for ax in (ax1, ax2):
                ax.axvline(off / 3600.0, color="#cccccc", lw=1, zorder=0)
    xs.append(off / 3600.0); ys.append(n)
    ax1.plot(xs, ys, color="#257de0", lw=2)
    ax1.set_ylabel("restarts (total)")
    for k, c in zip(REASONS, COLORS):
        if pts.get(k):
            p = list(zip(*pts[k]))
            ax2.scatter(p[0], p[1], s=40, color=c, edgecolor="white", linewidth=1.5, label=k, zorder=3)
    ax2.set_ylabel("camera run before restart (min)")
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel("robot_up runtime (h)" + ("; grey lines = new robot_up run" if len(runs) > 1 else ""))
    if pts:
        ax2.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    ax1.set_title("camera restarts", loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("\nplot: %s" % out)


if __name__ == "__main__":
    main()
