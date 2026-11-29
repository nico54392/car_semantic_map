# Live semantic map: camera → PE-B → 3D map in RViz, queried by prompt

The robot builds its own map from what its camera sees. You type a prompt, and RViz lights up the
matching points (intensity = score, threshold = what counts as a match). The same nodes run on Unity
and on the real robot with the D435i; only the camera driver and the pose source change.

```
camera (RGB + aligned depth + camera_info)  ─┐
pose (TF map<-camera, or a pose topic)       ├─► semantic_mapper.py ─► /semantic_map/cloud    (x y z intensity rgb)
prompt / threshold (topic or ros2 param)    ─┘    (PE-B per keyframe,  /semantic_map/matches  (score >= threshold)
                                                   0.1 m voxels)       /semantic_map/keyframes (camera track)
                                                        │ save
                                                        ▼
                                     <out_dir>/embedded_map.npz ─► prompt_drive.py --map ai (drive to it)
```

The pieces, each replaceable:

| piece | Unity | real robot |
|---|---|---|
| camera | `unity/RGBDPublisher.cs` on the robot's camera | `realsense2_camera` with `align_depth.enable:=true` |
| pose | `/camera_pose_unity` (`pose_source:=topic`) | TF from RTAB-Map / VO (`pose_source:=tf`) |
| initial scan | `tools/scan_drive.py` (circle or spin) | same, with `--odom_topic` = the robot's odometry |
| map + query | `tools/semantic_mapper.py` | same |
| view | `rviz2 -d config/rviz/semantic_map.rviz` | same |
| drive to a prompt | `tools/prompt_drive.py <out_dir> --map ai` | same |

## Unity

1. Put `unity/RGBDPublisher.cs` on the **robot's camera**. It only reads that camera; SceneCapture is the one that moves its camera, so keep the two apart. Leave the defaults: 320×240 at 3 Hz. Physical Camera must be off.
2. Start the terminals. As before, the endpoint and RViz run without conda.
   ```bash
   # 1: ROS-TCP endpoint (workspace ~/nico_ws/ros)
   ros2 run ros_tcp_endpoint default_server_endpoint --ros-args -p ROS_IP:=0.0.0.0
   # 2: mapper (nico_clip + ROS sourced)
   python tools/semantic_mapper.py --ros-args -p pose_source:=topic -p max_depth:=8.0
   # 3: RViz
   rviz2 -d config/rviz/semantic_map.rviz
   # 4: initial scan
   python3 tools/scan_drive.py --laps 1 --radius 1.5
   ```
3. Watch the map build in RViz.
   - The cyan arrows are the keyframes the mapper kept.
   - The colour is the real RGB until you give it a prompt. Untick "map: prompt score" and tick "map: real colour" to see it that way.
4. Query it:
   ```bash
   ros2 topic pub --once /semantic_map/prompt std_msgs/String "data: 'puddle'"
   ros2 topic pub --once /semantic_map/prompt std_msgs/String "data: 'guy with a red hat'"
   ros2 param set /semantic_mapper threshold 0.6
   ```
   The yellow-to-dark colouring is the score; the red boxes are the points above the threshold.
5. Save the map, then drive to it. Nav2 needs a map built from the live map first:
   ```bash
   ros2 service call /semantic_map/save std_srvs/srv/Trigger
   L=$(ls -td ~/nico_ws/scenes/live_* | head -1)
   python tools/unity_grid.py $L --source ai --res 0.2
   python tools/nav2_map.py $L/grid/ai_grid0.2.npz
   # other terminals, no conda: python3 tools/unity_nav2_bridge.py
   #                            ros2 launch config/nav2/nav2_unity.launch.py map:=$L/grid/nav2/map.yaml controller:=mppi
   python tools/prompt_drive.py $L --map ai
   ```

### Gotchas from the first run (city, 2026-11-27)
- Turn off the robot's old `LiDAR` and `ROSCameras` objects. They publish every frame, fill the ROS-TCP queue
  ("Queue full! Messages are getting dropped!" in the Unity Console) and `/odom_unity` gets dropped.
  `ros2 topic list` still shows the topic: check with `ros2 topic hz`.
- Anything that loads PE-B with ROS sourced (mapper, `prompt_drive`, `unity_grid --source ai`) needs, after
  `conda activate nico_clip && source /opt/ros/humble/setup.bash`:
  `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH` and `export HF_HUB_OFFLINE=1`
  (otherwise `OPENSSL_3.3.0 not found`).
- Range: with `max_depth` 10 m the city map came out very sparse. Raise `max_depth` (and `maxDistance` on
  `RGBDPublisher`) and scan with a bigger circle or more laps.

### Tuning the map offline
The mapper records every keyframe it uses (`<out_dir>/keyframes/kf_*.npz`: rgb, depth, K, pose; `-p record:=false`
to turn off), and logs per keyframe how much of the depth image was used and why not the rest
(beyond `max_depth`, no hit, too close). Then try settings without the robot:
```bash
L=$(ls -td ~/nico_ws/scenes/live_* | head -1)
python tools/rebuild_live_map.py $L --max_depth 10 20 30 --stride 4 2 1 --prompt tree
```
PE-B runs once per keyframe and every combination reuses it. Each one is saved as
`$L/rebuild/d<depth>_s<stride>_v<voxel>/` (usable by `unity_grid --source ai` and `prompt_drive --map ai`), and
`$L/rebuild/compare.png` shows them top-down side by side with the keyframe track.

Point spacing on a surface at depth z is `stride * z / fx`. Unity's 320×240 at 60° has fx ≈ 208 px, so the old
default stride 4 gave ~19 cm between points at 10 m and ~38 cm at 20 m (sparser than the 0.1 m voxels). The default
is now stride 2.

## Scoring the live map against Unity ground truth
This is stage 01's third "Done when": does the robot's own embedding map beat a labels baseline?
1. Unity: add `GTLabels` (`unity/GTLabels.cs`) to the robot camera and drag it into `RGBDPublisher`'s **Labels**
   field. It gives every depth pixel a class: a `TerrainClass` on the object first, then the terrain layer, then
   name rules (lamp_pole -> pole, hedge -> bush, ...), then the material of the hit triangle (asphalt_* vs
   sideway_tile on the city's single ground mesh). The defaults cover the city and the course. With
   `reportUnlabelled` on, the Console lists every 10 s the most-hit objects/materials with no class: add rules.
   The material step needs colliders on the render meshes; turn off the city's `city_part_collider` if the ground
   comes out unlabelled.
2. Mapper with labels: `python tools/semantic_mapper.py --ros-args -p pose_source:=topic -p max_depth:=20.0 -p labels_topic:=/camera/labels/image_raw`
   Scan and save as usual.
3. Score:
   ```bash
   L=$(ls -td ~/nico_ws/scenes/live_* | head -1)
   python tools/live_to_scene.py $L            # $L/scene/: views, map.ply (live voxels + GT), preds/live_pe-b.npz
   python tools/scene_eval.py compare $L/scene # table + report.md + top-down comparison
   ```
   Any rebuild can be scored too: `live_to_scene.py $L --map $L/rebuild/d20_s2_v0.1/embedded_map.npz`.
4. Labels baseline: run SAM3 on `$L/scene/views/*_rgb.png` with `$L/scene/sam3_prompts.json` (class id ->
   prompts), one png per view with the class id per pixel (`000000.png`, ...), then
   `python tools/scene_eval.py fuse-labels $L/scene --labels <png dir> --name sam3_vote` and `compare` again.
   Same voxels, same GT, so the rows compare directly.

Synthetic end-to-end check (fake features): live map 0.97 accuracy, GT label images fused 1.00, majority 0.63;
the convention check agrees 100% between views and map, so frames and stamps line up.

## Real robot / handheld D435i

```bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true pointcloud.enable:=false
# pose: any SLAM/VO that publishes TF map -> camera_color_optical_frame, e.g. RTAB-Map's RGB-D odometry + mapping
python tools/semantic_mapper.py --ros-args \
  -p rgb_topic:=/camera/camera/color/image_raw \
  -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  -p info_topic:=/camera/camera/color/camera_info \
  -p pose_source:=tf -p max_depth:=4.0
rviz2 -d config/rviz/semantic_map.rviz      # set the camera Image display to /camera/camera/color/image_raw
```

- **Topic names.** Recent `realsense2_camera` versions use the `/camera/camera/...` namespace. Check with `ros2 topic list`.
- **Depth.** It must be **aligned** to colour (`align_depth.enable:=true`). The mapper reads 16UC1 in millimetres.
- **No pose source, no map.** Without SLAM/VO publishing TF, the mapper waits and warns `no TF map <- ...`.

## Parameters worth knowing

| param | default | what it does |
|---|---|---|
| `voxel` | 0.1 | map resolution (m) |
| `max_depth` | 5.0 | ignore depth beyond this distance. Use ~4 for the D435i outdoors, more in Unity |
| `stride` | 4 | use every 4th pixel, which is enough at 0.1 m voxels |
| `kf_dist` / `kf_angle` / `kf_period` | 0.3 m / 15° / 0.5 s | when a frame becomes a keyframe |
| `prompt` / `threshold` | "" / 0.5 | what to look for, and what counts as a match |
| `mode` | prob | `prob` = P(prompt beats every ontology class); `cosine` = raw similarity |
| `backbone` | pe-b | any `clip_features.make_extractor` name |
| `out_dir` | `~/nico_ws/scenes/live_<time>` | where `save` writes |

## Limits right now

- **No loop closure or relocalisation in the mapper.** The map is only as good as the pose source: Unity is perfect, the real robot is only as good as RTAB-Map.
- **Moving things (people walking) leave trails.** Voxels average over time and are never removed. Use `clear` to start over.
- **Fine attributes depend on resolution.** "The red hat" works up close; far away it's a few 16 px patches.
- **There's no GT label image from Unity yet.** That means no per-class score for the live map. The offline route (`SceneCapture` → `scene_eval`) still does that.
