#!/usr/bin/env python3
"""
Everything the robot (Go2 Jetson) runs for the live map, in ONE terminal, and it looks after itself:

    python3 ~/robot_up.py                     # copy this file, zip_send.py and odom_udp.py to the robot's home

Starts three processes (they have to be separate: the odometry is on the robot's wired network, the PC link on Wi-Fi):
    camera    realsense2_camera, colour + aligned depth, NO TF (the PC publishes the camera transforms itself, so the
              transform chain never breaks when the camera drops out)
    odom      odom_udp.py  on eth0 (Go2 odometry -> local UDP)
    send      zip_send.py  on wlan0 (compressed RGB-D + odometry -> PC)
and keeps them alive:
    - any process that exits is started again (2 s later)
    - the camera is restarted when it reports a disconnect / no device, or when no frames reach zip_send for
      --stale seconds (USB 2 dropouts on the Go2 port); a restarted camera gets 15 s to come up, and attempts back
      off (5, 10, 20, 30 s) so a camera that is re-enumerating isn't hammered. No hardware reset unless --reset
    - USB autosuspend is switched off first (Jetson + RealSense dropouts); needs sudo, asks once if it must
One status line every few seconds:
    camera 6.0 Hz | odom 49 Hz | 0.31 MB/s | camera restarts 3 (disconnect 2, stale_frames 1), longest run 41 min
Ctrl-C stops everything and prints a camera summary (runtime, restarts per hour, mean time between restarts, reasons).

Camera log: every camera restart appends one JSON line to ~/robot_up_logs/camera_events.jsonl (plus a "start" and a
"stop" line per robot_up run): times (wall clock, s since robot_up started, monotonic, s since boot), reason
(disconnect / no_device / hardware_error / start_failure / exited(code) / stale_frames), how long that camera run
lasted, its last 20 output lines, the camera's USB speed (480M = USB 2, 5000M = USB 3), kernel USB messages of the
last minute (dmesg, or sudo -n dmesg; "dmesg: no permission" if neither works), temperatures and power rails.
    python3 camera_report.py ~/robot_up_logs/camera_events.jsonl      # summary + timeline (on the dog or the PC)

Options: --rgb 424x240x6 --depth 640x480x6 --stale 6 --verbose (show every child log line)
         --param depth_module.emitter_enabled:=0   (any extra camera parameter; repeatable)
         --log ~/robot_up_logs/camera_events.jsonl   --grace 15
"""
import argparse
import collections
import glob
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HOME = Path.home()
GRACE = 15.0             # s a (re)started camera gets before "no frames" counts (--grace)
LOG = HOME / "robot_up_logs" / "camera_events.jsonl"
REALSENSE_VENDOR = "8086"  # Intel: the RealSense in /sys/bus/usb/devices/*/idVendor
# camera output -> restart reason (first match wins)
TRIGGERS = (("disconnected", "disconnect"), ("No RealSense devices", "no_device"),
            ("Hardware Error", "hardware_error"), ("start failure", "start_failure"))
ETH0_XML = HOME / "cyclonedds_eth0.xml"
WLAN_XML = HOME / "cyclonedds_ws" / "cyclonedds.xml"
NOISE = ("deprecated element", "re-enable the stream", "power_line_frequency", "JSON file is not provided",
         "getParameters", "Device Serial No", "Device physical port", "Device Product ID", "Sync Mode",
         "Device FW version", "Device Name", "Device with", "Running with LibRealSense", "Built with LibRealSense",
         "RealSense ROS v", "HW not ready", "Open profile", "Stopping Sensor", "Starting Sensor", "Close Sensor",
         "Stop Sensor")


def say(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def usb_autosuspend_off():
    f = "/sys/module/usbcore/parameters/autosuspend"
    try:
        if open(f).read().strip() == "-1":
            return "already off"
    except OSError:
        return "not available"
    try:
        open(f, "w").write("-1")
        return "off"
    except OSError:
        pass
    r = subprocess.run(["sudo", "sh", "-c", "echo -1 > " + f])
    return "off" if r.returncode == 0 else "could NOT switch off (run: echo -1 | sudo tee %s)" % f


# ------------------------------------------------------------------ camera event log (cheap, all best effort)
def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def boot_seconds():
    """s since the kernel booted (the clock dmesg uses)"""
    v = _read("/proc/uptime")
    return float(v.split()[0]) if v else None


def usb_speed_sysfs(vendor=REALSENSE_VENDOR):
    """[(sysfs name, product, speed in Mb/s)] of the USB devices from this vendor"""
    out = []
    for d in sorted(glob.glob("/sys/bus/usb/devices/*")):
        if _read(d + "/idVendor") == vendor:
            out.append((os.path.basename(d), _read(d + "/product") or _read(d + "/idProduct"), _read(d + "/speed")))
    return out


def parse_lsusb_t(text):
    """speeds of the video (UVC) interfaces in `lsusb -t` output, e.g. ["480M"]; one entry per camera device"""
    seen, out = set(), []
    bus = None
    for line in text.splitlines():
        m = re.search(r"Bus (\d+)", line)
        if line.startswith("/:") and m:
            bus = m.group(1)
            continue
        m = re.search(r"Port (\d+): Dev (\d+),.*Class=Video.*?,\s*([\d.]+M)\s*$", line)
        if m and (bus, m.group(2)) not in seen:
            seen.add((bus, m.group(2)))
            out.append(m.group(3))
    return out


def usb_info():
    info = {"sysfs": [{"dev": d, "product": p, "speed": (s + "M") if s else None} for d, p, s in usb_speed_sysfs()]}
    try:
        txt = subprocess.run(["lsusb", "-t"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                             timeout=3).stdout
        info["lsusb_t_video"] = parse_lsusb_t(txt)
    except Exception as e:
        info["lsusb_t_video"] = None
        info["lsusb_error"] = str(e)[:100]
    speeds = [x["speed"] for x in info["sysfs"] if x["speed"]] or info["lsusb_t_video"] or []
    info["speed"] = speeds[0] if speeds else "not found"
    return info


def dmesg_usb(since_boot_s, window=60.0, max_lines=40):
    """kernel lines about USB / the camera from the last `window` s -> (lines or "dmesg: no permission", command)
    tries plain dmesg, then sudo -n dmesg (never asks for a password)"""
    for cmd in (["dmesg"], ["sudo", "-n", "dmesg"]):
        try:
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5)
        except Exception:
            continue
        if r.returncode != 0 or not r.stdout:
            continue
        out = []
        for line in r.stdout.splitlines():
            m = re.match(r"\[\s*([\d.]+)\]", line)
            if not m or (since_boot_s is not None and float(m.group(1)) < since_boot_s - window):
                continue
            if re.search(r"usb|uvc|xhci|xusb|realsense|video", line, re.I):
                out.append(line[:200])
        return out[-max_lines:], " ".join(cmd)
    return "dmesg: no permission", None


def temperatures():
    """thermal zone -> deg C"""
    out = {}
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        t = _read(z + "/temp")
        if t and t.lstrip("-").isdigit():
            out[_read(z + "/type") or os.path.basename(z)] = round(int(t) / 1000.0, 1)
    return out


def power_rails():
    """Jetson INA3221 rails -> {"<name> mA": .., "<name> mV": ..} (old iio driver and new hwmon driver)"""
    out = {}
    for d in glob.glob("/sys/bus/i2c/drivers/ina3221*/*/iio:device*"):               # L4T 32 (Xavier, Nano)
        for k in range(3):
            name = _read("%s/rail_name_%d" % (d, k))
            if name:
                for kind, unit in (("current", "mA"), ("voltage", "mV")):
                    v = _read("%s/in_%s%d_input" % (d, kind, k))
                    if v and v.isdigit():
                        out["%s %s" % (name, unit)] = int(v)
    for d in glob.glob("/sys/bus/i2c/drivers/ina3221*/*/hwmon/hwmon*"):              # L4T 34+ (Orin)
        for k in range(1, 5):
            name = _read("%s/in%d_label" % (d, k))
            if name:
                for f, unit in (("curr%d_input", "mA"), ("in%d_input", "mV")):
                    v = _read(d + "/" + f % k)
                    if v and v.isdigit():
                        out["%s %s" % (name, unit)] = int(v)
    return out


def fmt_dur(s):
    if s is None:
        return "-"
    s = float(s)
    if s < 120:
        return "%.0f s" % s
    if s < 5400:
        return ("%.1f min" if s < 600 else "%.0f min") % (s / 60)
    return "%.1f h" % (s / 3600)


def summarize(restarts, runtime_s, current_run_s=None):
    """restarts: the "restart" events of one robot_up run -> summary lines (shared with camera_report.py)"""
    n = len(restarts)
    reasons = collections.Counter(e["reason"] for e in restarts)
    runs = [e.get("run_s") for e in restarts if e.get("run_s") is not None]
    if current_run_s is not None:
        runs = runs + [current_run_s]
    lines = ["runtime %s, camera restarts %d" % (fmt_dur(runtime_s), n)]
    if runtime_s and runtime_s > 0:
        lines.append("restarts per hour %.1f, mean time between restarts %s" % (
            n * 3600.0 / runtime_s, fmt_dur(runtime_s / n) if n else "- (none)"))
    if reasons:
        lines.append("by reason: " + ", ".join("%s %d" % kv for kv in reasons.most_common()))
    if runs:
        s = sorted(runs)
        lines.append("camera runs: longest %s, median %s, shortest %s" % (
            fmt_dur(s[-1]), fmt_dur(s[len(s) // 2]), fmt_dur(s[0])))
    return lines


def status_counts(restarts, longest_s):
    reasons = collections.Counter(e["reason"] for e in restarts)
    s = "camera restarts %d" % len(restarts)
    if reasons:
        s += " (" + ", ".join("%s %d" % kv for kv in reasons.most_common()) + ")"
    return s + ", longest run " + fmt_dur(longest_s)


class EventLog:
    """appends one JSON object per line; never lets a logging problem stop the robot"""

    def __init__(self, path):
        self.path, self.ok = Path(path).expanduser(), True
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            say("camera log: can't create %s (%s): not logging" % (self.path.parent, e))
            self.ok = False

    def write(self, rec):
        if not self.ok:
            return
        try:
            with open(str(self.path), "a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            say("camera log: write failed (%s)" % e)


class Child:
    def __init__(self, name, cmd, env, on_line):
        self.name, self.cmd, self.env, self.on_line = name, cmd, env, on_line
        self.proc, self.starts, self.want = None, 0, True

    def start(self):
        self.proc = subprocess.Popen(self.cmd, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, start_new_session=True)
        self.starts += 1
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc):
        for line in proc.stdout:
            self.on_line(self.name, line.rstrip(), proc)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self, timeout=4.0):
        if self.proc is None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGINT)        # ROS nodes shut down cleanly on SIGINT
            self.proc.wait(timeout)
        except Exception:
            pass
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)       # and nothing of that process group survives
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rgb", default="424x240x6")
    ap.add_argument("--depth", default="640x480x6")
    ap.add_argument("--stale", type=float, default=6.0, help="restart the camera after this many s without frames")
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent), help="where zip_send.py / odom_udp.py are")
    ap.add_argument("--reset", action="store_true",
                    help="hardware-reset the camera on every start (off: on a shaky USB 2 port a reset can make it vanish)")
    ap.add_argument("--param", action="append", default=[],
                    help="extra camera parameter, repeatable, e.g. --param depth_module.emitter_enabled:=0")
    ap.add_argument("--link", choices=("wifi", "eth"), default="wifi",
                    help="how the PC is reached: wifi (wlan0, default) or eth (cable PC <-> dog, all on eth0)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--log", default=str(LOG), help="camera event log (JSON lines, appended)")
    ap.add_argument("--grace", type=float, default=GRACE, help="s a (re)started camera gets before 'no frames' counts")
    ap.add_argument("--camera-cmd", default=None, help=argparse.SUPPRESS)   # testing: a fake camera instead
    a = ap.parse_args()
    grace = a.grace

    if not ETH0_XML.exists():
        ETH0_XML.write_text('<?xml version="1.0" encoding="UTF-8" ?>\n<CycloneDDS><Domain><General>'
                            '<NetworkInterfaceAddress>eth0</NetworkInterfaceAddress></General></Domain></CycloneDDS>\n')
    for f in ("zip_send.py", "odom_udp.py"):
        if not (Path(a.dir) / f).exists():
            sys.exit("missing %s in %s (copy it next to robot_up.py)" % (f, a.dir))
    say("USB autosuspend: " + usb_autosuspend_off())
    t0_wall, t0_mono = time.time(), time.monotonic()
    session = time.strftime("%Y%m%d_%H%M%S", time.localtime(t0_wall)) + "_%d" % os.getpid()
    log = EventLog(a.log)

    def stamp():
        m = time.monotonic()
        w = time.time()
        return {"session": session, "wall": round(w, 3), "wall_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(w)),
                "wall_ok": w > 1.6e9, "t": round(m - t0_mono, 2), "mono": round(m, 2), "boot_s": boot_seconds()}

    log.write(dict(stamp(), event="start", args=vars(a), usb=usb_info(), temps=temperatures(), rails=power_rails()))
    say("camera events -> %s" % a.log)

    base = dict(os.environ)
    wlan = dict(base, CYCLONEDDS_URI="file://%s" % WLAN_XML) if WLAN_XML.exists() else dict(base)
    eth0 = dict(base, CYCLONEDDS_URI="file://%s" % ETH0_XML)
    if a.link == "eth":                                   # cable to the PC: camera + sender on eth0 too (wlan0 may be down)
        wlan = eth0

    st = {"cam_hz": 0.0, "odom_hz": 0.0, "mbs": 0.0, "last_frames": time.time(), "restart_cam": None,
          "last_status": "", "fails": 0, "next_try": 0.0, "cam_start": None, "cam_frames": None,
          "cam_stopping": False, "trigger": None}         # trigger: first camera complaint since the last restart
    restarts = []                                         # the "restart" events of this run
    cam_tail = collections.deque(maxlen=20)               # the camera's last output lines (all of them, noise too)
    lock = threading.Lock()
    stop = threading.Event()
    send_re = re.compile(r"([\d.]+) msg/s, ([\d.]+) MB/s(?:, odom (\d+) Hz)?")

    def on_line(name, line, proc=None):
        if not line or stop.is_set():
            return
        if name == "camera" and (proc is not kids["camera"].proc or st["cam_stopping"]):
            return                                       # the old camera dying while being replaced: not news
        with lock:
            if name == "camera":
                cam_tail.append("%.1f %s" % (time.monotonic() - t0_mono, line[-300:]))
            m = send_re.search(line) if name == "send" else None
            if m:
                st["cam_hz"], st["mbs"] = float(m.group(1)) / 2, float(m.group(2))
                st["odom_hz"] = float(m.group(3) or 0)
                if st["cam_hz"] > 0:
                    st["last_frames"] = time.time()
                    st["fails"] = 0                      # frames flow again: next problem starts the backoff over
                    if st["cam_frames"] is None:
                        st["cam_frames"] = time.monotonic()       # first frames of this camera run
                return
            if name == "send" and "no camera images" in line:
                st["cam_hz"] = 0.0
                o = re.search(r"odom (\d+) Hz", line)
                st["odom_hz"] = float(o.group(1)) if o else 0.0
                return
            if name == "odom" and re.search(r"odom \d+ Hz", line):
                return                                   # zip_send reports the forwarded rate already
            if name == "camera":
                for pat, kind in TRIGGERS:
                    if pat in line:
                        st["restart_cam"] = kind         # asks for a restart (dropped if it comes during the backoff)
                        if st["trigger"] is None:
                            st["trigger"] = kind         # kept until the next restart: that restart's reason
                        break
        if a.verbose or not any(n in line for n in NOISE):
            say("[%s] %s" % (name, line[-160:]))

    cam_cmd = ["ros2", "run", "realsense2_camera", "realsense2_camera_node", "--ros-args",
               "-r", "__ns:=/camera", "-r", "__node:=camera",
               "-p", "rgb_camera.profile:=" + a.rgb, "-p", "depth_module.profile:=" + a.depth,
               "-p", "align_depth.enable:=true", "-p", "pointcloud.enable:=false",
               "-p", "enable_gyro:=false", "-p", "enable_accel:=false",
               "-p", "enable_infra1:=false", "-p", "enable_infra2:=false",
               "-p", "publish_tf:=false", "-p", "initial_reset:=" + ("true" if a.reset else "false")]
    for extra in a.param:
        cam_cmd += ["-p", extra]
    if a.camera_cmd:
        cam_cmd = a.camera_cmd.split()
    kids = {
        "camera": Child("camera", cam_cmd, wlan, on_line),
        "odom": Child("odom", ["python3", str(Path(a.dir) / "odom_udp.py")], eth0, on_line),
        "send": Child("send", ["python3", str(Path(a.dir) / "zip_send.py"), "--ros-args", "-p", "report_period:=2.0"],
                      wlan, on_line),
    }
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    for k in ("odom", "send", "camera"):
        kids[k].start()
        time.sleep(1.0)
    st["cam_start"] = time.monotonic()
    say("running: camera, odom (eth0), send (%s). Ctrl-C stops all" % ("eth0" if a.link == "eth" else "wlan0"))
    st["last_frames"] = time.time() + grace              # give the camera time to come up
    last_print = 0.0

    def take_tail():
        """the camera's output up to the event (taken before the camera is stopped: its dying words come after)"""
        with lock:
            tail = list(cam_tail)
            cam_tail.clear()
        return tail

    def log_restart(kind, exit_code, t_event, boot_event, attempt, next_try_s, tail, via):
        """called right after the camera was started again, so dmesg also has what the kernel said meanwhile"""
        with lock:
            run_s = None if st["cam_start"] is None else round(t_event - st["cam_start"], 1)
            frames_s = None if st["cam_frames"] is None else round(t_event - st["cam_frames"], 1)
            st["cam_start"], st["cam_frames"] = time.monotonic(), None
        dm, how = dmesg_usb(boot_event)
        rec = dict(stamp(), event="restart", reason=kind if exit_code is None or kind != "exited" else
                   "exited(%s)" % exit_code, reason_kind=kind, via=via, exit_code=exit_code,
                   t_event=round(t_event - t0_mono, 2), run_s=run_s, frames_s=frames_s, attempt=attempt,
                   next_try_s=next_try_s, camera_tail=tail, usb=usb_info(), dmesg=dm, dmesg_cmd=how,
                   temps=temperatures(), rails=power_rails())
        log.write(rec)
        with lock:
            restarts.append(rec)
        if dm == "dmesg: no permission" and sum(1 for e in restarts if e["dmesg"] == dm) == 1:
            say("[camera] can't read kernel messages (dmesg and sudo -n dmesg both refused): logging without them")
        return rec
    while not stop.is_set():
        time.sleep(0.5)
        now = time.time()
        with lock:
            stale = now - st["last_frames"] > a.stale
            want_cam = st["restart_cam"]
            st["restart_cam"] = None
        for k, c in kids.items():
            if not c.alive() and not stop.is_set():
                code = c.proc.returncode if c.proc is not None else None
                t_ev, b_ev = time.monotonic(), boot_seconds()
                tail = take_tail() if k == "camera" else None
                say("[%s] exited (code %s), starting it again" % (k, code))
                time.sleep(2.0)
                c.start()
                if k == "camera":
                    with lock:
                        st["last_frames"] = time.time() + grace
                        st["next_try"] = time.time() + grace    # it was just restarted: no second restart on top
                        st["restart_cam"] = None
                        why, st["trigger"] = st["trigger"], None
                    # a camera that said why before dying (e.g. "No RealSense devices") keeps that as the reason
                    log_restart(why or "exited", code, t_ev, b_ev, st["fails"], None, tail, "exit")
                    want_cam, stale = None, False
        if (want_cam or stale) and not stop.is_set() and now >= st["next_try"]:
            t_ev, b_ev = time.monotonic(), boot_seconds()
            tail = take_tail()
            with lock:
                st["fails"] += 1
                wait = min(30.0, 5.0 * 2 ** (st["fails"] - 1))     # 5, 10, 20, 30, 30 ... s between attempts
                st["next_try"] = now + grace + wait
            say("[camera] %s: restarting the camera (attempt %d; next try in %.0f s if it stays down)"
                % ("%s" % want_cam if want_cam else "no frames for %.0f s" % a.stale, st["fails"], grace + wait))
            st["cam_stopping"] = True
            kids["camera"].stop()
            time.sleep(3.0)
            st["cam_stopping"] = False
            kids["camera"].start()
            with lock:
                st["last_frames"] = time.time() + grace
                st["restart_cam"] = None
                why, st["trigger"] = st["trigger"], None
            # no frames, but the camera said why earlier (e.g. "disconnected" during the backoff wait): that's the reason
            log_restart(why or "stale_frames", None, t_ev, b_ev, st["fails"], round(grace + wait, 1), tail,
                        "message" if want_cam else "no_frames")
        if now - last_print >= 4.0:
            last_print = now
            with lock:
                cur = None if st["cam_start"] is None else time.monotonic() - st["cam_start"]
                longest = max([e["run_s"] or 0 for e in restarts] + [cur or 0])
                line = "camera %.1f Hz | odom %.0f Hz | %.2f MB/s | %s" % (
                    st["cam_hz"], st["odom_hz"], st["mbs"], status_counts(restarts, longest))
            say(line)
    say("stopping ...")
    for c in kids.values():
        c.stop()
    runtime = time.monotonic() - t0_mono
    cur = None if st["cam_start"] is None else round(time.monotonic() - st["cam_start"], 1)
    lines = summarize(restarts, runtime, cur)
    log.write(dict(stamp(), event="stop", runtime_s=round(runtime, 1), restarts=len(restarts), current_run_s=cur,
                   summary=lines))
    print("\ncamera summary (%s)" % a.log)
    for l in lines:
        print("  " + l)


if __name__ == "__main__":
    main()
