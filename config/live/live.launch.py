# The whole PC side of the live semantic map, one command (terminal 1):
#
#   source /opt/ros/humble/setup.bash && cd ~/nico_ws/src/car_semantic_map
#   ros2 launch config/live/live.launch.py                          # live, robot running ~/robot_up.py
#   ros2 launch config/live/live.launch.py load:=$HOME/nico_ws/scenes/live_20261202_1240   # offline, saved map
#   ros2 launch config/live/live.launch.py cam_x:=0.28 cam_z:=0.10 cam_pitch:=0.26 rviz:=false
#
# Terminal 2: python3 tools/shell.py   (prompts, detections, paths, save / load)
#
# Starts (live):
#   zip_recv            compressed RGB-D + robot odometry from the robot -> /cam/..., one clock     (restarts itself)
#   camera TFs          base_link -> camera_link (mount: cam_x/y/z/pitch, MEASURE) and camera_link -> colour optical
#                       frame (standard D435 layout). Published HERE, not by the camera, so the transform chain never
#                       breaks when the camera drops out (robot_up.py runs the camera with publish_tf:=false)
#   RTAB-Map            on the robot's odometry (loop closures, TF map -> odom); its own viewer off (rtabmap_viz:=true)
#   semantic mapper     PE-B block map, settings in config/live/live.yaml, with the conda Python      (restarts itself)
#   health              one status line every 3 s + plain-words warnings
#   RViz
# Offline (load:=...): only the mapper (loads the map, stand-in robot pose), health and RViz.
#
# The mapper needs torch + open_clip: `python` = that interpreter (default: conda env nico_clip). Its lib/ goes first on
# LD_LIBRARY_PATH (else it loads the system OpenSSL and fails), HF_HUB_OFFLINE=1 (weights already cached).
import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

REPO = Path(__file__).resolve().parents[2]


def arg(name, ctx):
    return LaunchConfiguration(name).perform(ctx)


def on(name, ctx):
    return arg(name, ctx).lower() in ("true", "1", "yes")


def conda_python():
    for base in ("miniconda3", "anaconda3", "mambaforge", "miniforge3"):
        py = Path.home() / base / "envs" / "nico_clip" / "bin" / "python"
        if py.exists():
            return str(py)
    return "python3"


def sys_py(script, name, extra=(), respawn=False):
    env = dict(os.environ, PYTHONUNBUFFERED="1")         # same python3 the tools ran with by hand (OpenCV etc.)
    return ExecuteProcess(cmd=["python3", str(REPO / "tools" / script), *extra], env=env, output="screen",
                          name=name, respawn=respawn, respawn_delay=2.0)


def setup(ctx):
    offline = bool(arg("load", ctx))
    out = []
    if not offline:
        out.append(sys_py("zip_recv.py", "zip_recv", respawn=True))
        out.append(Node(package="tf2_ros", executable="static_transform_publisher", name="camera_mount_tf",
                        arguments=["--x", arg("cam_x", ctx), "--y", arg("cam_y", ctx), "--z", arg("cam_z", ctx),
                                   "--roll", "0", "--pitch", arg("cam_pitch", ctx), "--yaw", "0",
                                   "--frame-id", "base_link", "--child-frame-id", "camera_link"]))
        # camera_link -> colour optical frame: colour imager ~1.5 cm off the depth origin, optical axes (z forward)
        out.append(Node(package="tf2_ros", executable="static_transform_publisher", name="camera_optical_tf",
                        arguments=["--x", "0", "--y", arg("cam_color_y", ctx), "--z", "0",
                                   "--qx", "-0.5", "--qy", "0.5", "--qz", "-0.5", "--qw", "0.5",
                                   "--frame-id", "camera_link", "--child-frame-id", "camera_color_optical_frame"]))
        rt = {"rtabmap_args": "--delete_db_on_start", "rgb_topic": "/cam/color/image_raw",
              "depth_topic": "/cam/depth/image_raw", "camera_info_topic": "/cam/color/camera_info",
              "frame_id": "base_link", "visual_odometry": "false", "odom_topic": "/cam/odom",
              "approx_sync": "true", "rgbd_sync": "true", "qos": "2", "topic_queue_size": "50",
              "sync_queue_size": "50", "rtabmap_viz": arg("rtabmap_viz", ctx), "rviz": "false"}
        from launch_ros.substitutions import FindPackageShare
        out.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource([FindPackageShare("rtabmap_launch"), "/launch/rtabmap.launch.py"]),
            launch_arguments=rt.items()))
    py = arg("python", ctx) or conda_python()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if Path(py).is_absolute() and (Path(py).parent.parent / "conda-meta").exists():
        env["LD_LIBRARY_PATH"] = f"{Path(py).parent.parent / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["HF_HUB_OFFLINE"] = env.get("HF_HUB_OFFLINE", "1")
    cmd = [py, str(REPO / "tools" / "semantic_mapper.py"), "--ros-args", "--params-file", arg("params", ctx)]
    if offline:
        cmd += ["-p", f"load:={os.path.expanduser(arg('load', ctx))}"]
    out.append(ExecuteProcess(cmd=cmd, env=env, output="screen", name="semantic_mapper",
                              respawn=not offline, respawn_delay=3.0))
    out.append(sys_py("health.py", "health"))
    if on("rviz", ctx):
        out.append(Node(package="rviz2", executable="rviz2", name="rviz", output="log",
                        arguments=["-d", str(REPO / "config" / "rviz" / "semantic_map.rviz")]))
    return out


def generate_launch_description():
    a = [("load", "", "saved map (folder with embedded_map.npz): offline mode, no robot needed"),
         ("params", str(REPO / "config" / "live" / "live.yaml"), "mapper settings"),
         ("cam_x", "0.30", "camera forward of base_link (m) - MEASURE"), ("cam_y", "0.0", ""),
         ("cam_z", "0.08", "camera above base_link (m) - MEASURE"), ("cam_pitch", "0.0", "rad, + = tilted down"),
         ("cam_color_y", "0.015", "colour imager offset from camera_link (m)"),
         ("rtabmap_viz", "false", "RTAB-Map's own viewer (heavy; RViz shows the same)"),
         ("rviz", "true", ""), ("python", "", "interpreter with torch + open_clip (default: conda env nico_clip)")]
    return LaunchDescription([DeclareLaunchArgument(n, default_value=v, description=h) for n, v, h in a]
                             + [OpaqueFunction(function=setup)])
