# D435i -> live semantic map, one command. Camera + RTAB-Map (visual odometry, gives TF map -> camera) +
# semantic_mapper (PE-B, in the nico_clip env) + RViz.
#
#   source /opt/ros/humble/setup.bash          # NOT inside conda: the launch starts the mapper with conda's python
#   cd ~/nico_ws/src/car_semantic_map
#   ros2 launch config/realsense/d435i_semantic_map.launch.py
#   ros2 launch config/realsense/d435i_semantic_map.launch.py max_depth:=3.0 rviz:=false
#
# Needs: sudo apt install ros-humble-realsense2-camera ros-humble-rtabmap-ros ros-humble-imu-filter-madgwick
# Prompts, threshold, save: same as Unity (see ONLINE_MAP.md), e.g.
#   ros2 topic pub --once /semantic_map/prompt std_msgs/msg/String "{data: 'chair'}"
#   ros2 service call /semantic_map/save std_srvs/srv/Trigger
#
# Arguments
#   cam            topic prefix of the camera. realsense2_camera >= 4.54 uses /camera/camera (default);
#                  older versions /camera. Check with: ros2 topic list | grep color
#   max_depth      metres of depth the mapper uses. The D435i gets noisy past ~4 m outdoors
#   stride         every stride-th pixel (2 at 640x480 is plenty)
#   python         interpreter for the mapper: default = the nico_clip env if it exists
#   rtabmap        false = no RTAB-Map (bring your own TF map -> camera_color_optical_frame)
#   rviz           false = no RViz
#   kf_angle, kf_dist, kf_period, kf_still   when a frame becomes a keyframe (deg, m, s, s; kf_still 0 = off)
#   weight         pixel | view | view_depth: how views are fused (see car_semantic_map/online_map.py)
#   max_weight     forget beyond ~this many views per voxel (0 = never)
#   imu            true = visual-inertial: the D435i's gyro + accel -> Madgwick filter -> RTAB-Map. Much more robust
#                  to fast turns and picking the camera up. Needs camera firmware >= 5.16 (older firmware can go
#                  into a USB reset loop when the IMU starts; the launch log prints "Device FW version")
#   profile        colour + depth resolution/fps, default 640x480x30 (what RTAB-Map setups use; HD only adds lag).
#                  "" = the driver's own defaults
#   voxel          map resolution in m (default 0.04, indoors)
#   odom_args      RTAB-Map odometry parameters (default: handheld-friendly, see the DeclareLaunchArgument)
#   viz            true = RTAB-Map's own viewer (turns red when tracking is lost: point back until it recovers)
#   usb2           true = camera on a USB 2 port (lsusb -t shows 480M): 640x480 at 15 fps for depth + colour,
#                  the most USB 2 carries for both at once. Default false = the driver's own (USB 3) profiles
import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.substitutions import FindPackageShare

REPO = Path(__file__).resolve().parents[2]
CONDA_PY = Path.home() / "miniconda3" / "envs" / "nico_clip" / "bin" / "python"


def mapper(context):
    cam = LaunchConfiguration("cam").perform(context).rstrip("/")
    py = LaunchConfiguration("python").perform(context)
    env = dict(os.environ)
    if Path(py).is_absolute() and (Path(py).parent.parent / "conda-meta").exists():
        # conda's own OpenSSL first, or sourcing ROS makes conda's python load the system one and fail
        lib = Path(py).parent.parent / "lib"
        env["LD_LIBRARY_PATH"] = f"{lib}:{env.get('LD_LIBRARY_PATH', '')}"
    env["HF_HUB_OFFLINE"] = env.get("HF_HUB_OFFLINE", "1")         # PE-B weights are already cached
    args = [py, str(REPO / "tools" / "semantic_mapper.py"), "--ros-args",
            "-p", f"rgb_topic:={cam}/color/image_raw",
            "-p", f"depth_topic:={cam}/aligned_depth_to_color/image_raw",
            "-p", f"info_topic:={cam}/color/camera_info",
            "-p", "pose_source:=tf", "-p", "map_frame:=map",
            "-p", f"max_depth:={LaunchConfiguration('max_depth').perform(context)}",
            "-p", f"stride:={LaunchConfiguration('stride').perform(context)}"]
    for k in ("kf_angle", "kf_dist", "kf_period", "kf_still", "max_weight", "voxel"):
        args += ["-p", f"{k}:={float(LaunchConfiguration(k).perform(context))}"]
    args += ["-p", f"weight:={LaunchConfiguration('weight').perform(context)}"]
    if LaunchConfiguration("classes").perform(context):
        args += ["-p", f"classes:={LaunchConfiguration('classes').perform(context)}"]
    return [ExecuteProcess(cmd=args, env=env, output="screen", name="semantic_mapper")]


def on(name, context):
    return LaunchConfiguration(name).perform(context).lower() in ("true", "1")


def camera(context):
    args = {"align_depth.enable": "true", "pointcloud.enable": "false", "initial_reset": LaunchConfiguration("initial_reset").perform(context),
            "spatial_filter.enable": "true", "temporal_filter.enable": "true"}
    p = "640x480x15" if on("usb2", context) else LaunchConfiguration("profile").perform(context)
    if p:
        # newer realsense2_camera (>= 4.54) and older parameter names; the one it doesn't know is ignored
        args.update({"depth_module.depth_profile": p, "rgb_camera.color_profile": p,
                     "depth_module.profile": p, "rgb_camera.profile": p})
    if on("imu", context) and not on("usb2", context):
        args.update({"enable_gyro": "true", "enable_accel": "true", "unite_imu_method": "2"})
    else:
        args.update({"enable_gyro": "false", "enable_accel": "false"})
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource([FindPackageShare("realsense2_camera"), "/launch/rs_launch.py"]),
        launch_arguments=args.items())]


def imu_filter(context):
    """raw gyro + accel -> orientation (what RTAB-Map wants on its imu topic)"""
    if not on("imu", context) or not on("rtabmap", context):
        return []
    from launch_ros.actions import Node
    cam = LaunchConfiguration("cam").perform(context).rstrip("/")
    return [Node(package="imu_filter_madgwick", executable="imu_filter_madgwick_node", name="imu_filter",
                 output="screen", parameters=[{"use_mag": False, "publish_tf": False, "world_frame": "enu"}],
                 remappings=[("imu/data_raw", f"{cam}/imu"), ("imu/data", "/rtabmap/imu")])]


def rtabmap(context):
    if LaunchConfiguration("rtabmap").perform(context).lower() not in ("true", "1"):
        return []
    cam = LaunchConfiguration("cam").perform(context).rstrip("/")
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource([FindPackageShare("rtabmap_launch"), "/launch/rtabmap.launch.py"]),
        launch_arguments={
            "rtabmap_args": "--delete_db_on_start",
            "odom_args": LaunchConfiguration("odom_args").perform(context),
            "rgb_topic": f"{cam}/color/image_raw",
            "depth_topic": f"{cam}/aligned_depth_to_color/image_raw",
            "camera_info_topic": f"{cam}/color/camera_info",
            "frame_id": "camera_link",
            "approx_sync": "false",
            "rgbd_sync": "true",
            "rtabmap_viz": "true" if on("viz", context) else "false",
            "rviz": "false",
            **({"imu_topic": "/rtabmap/imu", "wait_imu_to_init": "true"} if on("imu", context) else {}),
        }.items())]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("cam", default_value="/camera/camera"),
        DeclareLaunchArgument("max_depth", default_value="4.0"),
        DeclareLaunchArgument("stride", default_value="2"),
        DeclareLaunchArgument("python", default_value=str(CONDA_PY) if CONDA_PY.exists() else "python3"),
        DeclareLaunchArgument("rtabmap", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("usb2", default_value="false"),
        DeclareLaunchArgument("imu", default_value="false"),
        DeclareLaunchArgument("voxel", default_value="0.04"),
        DeclareLaunchArgument("classes", default_value=""),   # block classes, e.g. "floor, wall, table, chair, mug"
        DeclareLaunchArgument("profile", default_value="640x480x30"),
        DeclareLaunchArgument("viz", default_value="false"),
        DeclareLaunchArgument("initial_reset", default_value="false"),   # true = hardware reset at start (stuck camera)
        # handheld-friendly visual odometry: keep tracking with fewer matches, more features to match from
        DeclareLaunchArgument("odom_args", default_value="--Vis/MaxFeatures 1000 --Vis/MinInliers 12 --OdomF2M/MaxSize 2000"),
        DeclareLaunchArgument("kf_angle", default_value="15.0"),
        DeclareLaunchArgument("kf_dist", default_value="0.3"),
        DeclareLaunchArgument("kf_period", default_value="0.5"),
        DeclareLaunchArgument("kf_still", default_value="0.0"),
        DeclareLaunchArgument("weight", default_value="pixel"),
        DeclareLaunchArgument("max_weight", default_value="0.0"),
        OpaqueFunction(function=camera),
        OpaqueFunction(function=imu_filter),
        OpaqueFunction(function=rtabmap),
        OpaqueFunction(function=mapper),
        ExecuteProcess(cmd=["rviz2", "-d", str(REPO / "config" / "rviz" / "semantic_map.rviz")], output="log",
                       condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
