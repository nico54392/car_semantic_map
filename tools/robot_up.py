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
One status line every few seconds:  camera 6.0 Hz | odom 49 Hz | 0.31 MB/s | camera restarts 0
Ctrl-C stops everything.

Options: --rgb 424x240x6 --depth 640x480x6 --stale 6 --verbose (show every child log line)
         --param depth_module.emitter_enabled:=0   (any extra camera parameter; repeatable)
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HOME = Path.home()
GRACE = 15.0             # s a (re)started camera gets before "no frames" counts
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
            self.on_line(self.name, line.rstrip())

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
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    if not ETH0_XML.exists():
        ETH0_XML.write_text('<?xml version="1.0" encoding="UTF-8" ?>\n<CycloneDDS><Domain><General>'
                            '<NetworkInterfaceAddress>eth0</NetworkInterfaceAddress></General></Domain></CycloneDDS>\n')
    for f in ("zip_send.py", "odom_udp.py"):
        if not (Path(a.dir) / f).exists():
            sys.exit("missing %s in %s (copy it next to robot_up.py)" % (f, a.dir))
    say("USB autosuspend: " + usb_autosuspend_off())

    base = dict(os.environ)
    wlan = dict(base, CYCLONEDDS_URI="file://%s" % WLAN_XML) if WLAN_XML.exists() else dict(base)
    eth0 = dict(base, CYCLONEDDS_URI="file://%s" % ETH0_XML)

    st = {"cam_hz": 0.0, "odom_hz": 0.0, "mbs": 0.0, "last_frames": time.time(), "cam_restarts": 0,
          "restart_cam": False, "last_status": "", "fails": 0, "next_try": 0.0}
    lock = threading.Lock()
    stop = threading.Event()
    send_re = re.compile(r"([\d.]+) msg/s, ([\d.]+) MB/s(?:, odom (\d+) Hz)?")

    def on_line(name, line):
        if not line or stop.is_set():
            return
        with lock:
            m = send_re.search(line) if name == "send" else None
            if m:
                st["cam_hz"], st["mbs"] = float(m.group(1)) / 2, float(m.group(2))
                st["odom_hz"] = float(m.group(3) or 0)
                if st["cam_hz"] > 0:
                    st["last_frames"] = time.time()
                    st["fails"] = 0                      # frames flow again: next problem starts the backoff over
                return
            if name == "send" and "no camera images" in line:
                st["cam_hz"] = 0.0
                o = re.search(r"odom (\d+) Hz", line)
                st["odom_hz"] = float(o.group(1)) if o else 0.0
                return
            if name == "odom" and re.search(r"odom \d+ Hz", line):
                return                                   # zip_send reports the forwarded rate already
            if name == "camera" and ("disconnected" in line or "No RealSense devices" in line
                                     or "Hardware Error" in line or "start failure" in line):
                st["restart_cam"] = True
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
    say("running: camera, odom (eth0), send (wlan0). Ctrl-C stops all")
    st["last_frames"] = time.time() + GRACE              # give the camera time to come up
    last_print = 0.0
    while not stop.is_set():
        time.sleep(0.5)
        now = time.time()
        with lock:
            stale = now - st["last_frames"] > a.stale
            want_cam = st["restart_cam"]
            st["restart_cam"] = False
        for k, c in kids.items():
            if not c.alive() and not stop.is_set():
                say("[%s] exited, starting it again" % k)
                time.sleep(2.0)
                c.start()
                if k == "camera":
                    with lock:
                        st["last_frames"] = time.time() + GRACE
        if (want_cam or stale) and not stop.is_set() and now >= st["next_try"]:
            with lock:
                st["fails"] += 1
                wait = min(30.0, 5.0 * 2 ** (st["fails"] - 1))     # 5, 10, 20, 30, 30 ... s between attempts
                st["next_try"] = now + GRACE + wait
            say("[camera] %s: restarting the camera (attempt %d; next try in %.0f s if it stays down)"
                % ("dropped out" if want_cam else "no frames for %.0f s" % a.stale, st["fails"], GRACE + wait))
            kids["camera"].stop()
            time.sleep(3.0)
            kids["camera"].start()
            with lock:
                st["cam_restarts"] += 1
                st["last_frames"] = time.time() + GRACE
        if now - last_print >= 4.0:
            last_print = now
            with lock:
                line = "camera %.1f Hz | odom %.0f Hz | %.2f MB/s | camera restarts %d" % (
                    st["cam_hz"], st["odom_hz"], st["mbs"], st["cam_restarts"])
            say(line)
    say("stopping ...")
    for c in kids.values():
        c.stop()


if __name__ == "__main__":
    main()
