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

Fusion settings can be compared on one recording too, and scored against Unity GT in one table (same voxels,
one row per setting):
```bash
python tools/rebuild_live_map.py $L --max_depth 20 --weight pixel view view_depth --max_weight 0 20
for m in $L/rebuild/*/embedded_map.npz; do python tools/live_to_scene.py $L --map $m; done
python tools/scene_eval.py compare $L/scene
```

Point spacing on a surface at depth z is `stride * z / fx`. Unity's 320×240 at 60° has fx ≈ 208 px, so the old
default stride 4 gave ~19 cm between points at 10 m and ~38 cm at 20 m (sparser than the 0.1 m voxels). The default
is now stride 2.

## Drive it yourself, query the live map
No scan circle and no save step: drive the robot around (Unity keyboard, i.e. the Game view focused, or
`ros2 run teleop_twist_keyboard teleop_twist_keyboard`) while the mapper builds the map, and type prompts whenever.
Every prompt takes a fresh snapshot of the map (`/semantic_map/snapshot`, uncompressed so it's quick), plans on it,
reloads Nav2's map from it (`/map_server/load_map`) and drives there. The mapper keeps mapping meanwhile, so each
prompt sees everything found so far. When no goal is active nothing is sent on `/cmd_vel`, so the keyboard works.
```bash
# T1 endpoint, T2 mapper, T3 RViz: as above
# T5 (no conda): Unity -> Nav2 glue
python3 tools/unity_nav2_bridge.py
# T6 (no conda): Nav2 + MPPI, starting from a blank placeholder map (the first prompt replaces it)
ros2 launch config/nav2/nav2_unity.launch.py map:=$PWD/config/nav2/blank/map.yaml controller:=mppi
# T4 (nico_clip + exports): prompts
python tools/prompt_drive.py --live
```
At the prompt: `tree`, `the closest street lamp`, `hedge on my left`, `go back`, `stop`; `refresh` reloads the
map (and Nav2's) without driving. `--controller pp` drives our own A* path instead (no Nav2 needed).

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
4. Labels baseline (SAM3 masks, majority vote per voxel). SAM3 has its own env on the 4060 Ti
   (`/data/envs/sam3`, weights in `/data/sam3_weights`):
   ```bash
   conda activate /data/envs/sam3
   python tools/sam3_labels.py $L/scene          # -> $L/scene/sam3_labels/000000.png ... (class id per pixel)
   conda activate nico_clip
   python tools/scene_eval.py fuse-labels $L/scene --labels $L/scene/sam3_labels --name sam3_vote
   python tools/scene_eval.py compare $L/scene
   ```
   Same voxels, same GT, so the rows compare directly. All ontology classes compete, like for the live map
   (`--only-present` restricts to GT classes: faster but optimistic). `--soft` keeps per-class scores.

Synthetic end-to-end check (fake features): live map 0.97 accuracy, GT label images fused 1.00, majority 0.63;
the convention check agrees 100% between views and map, so frames and stamps line up.

## Real robot / handheld D435i

One command: camera + RTAB-Map (visual odometry, gives the pose as TF) + mapper + RViz.
```bash
sudo apt install ros-humble-realsense2-camera ros-humble-rtabmap-ros     # once
source /opt/ros/humble/setup.bash             # not inside conda: the launch starts the mapper with nico_clip's python
cd ~/nico_ws/src/car_semantic_map
ros2 launch config/realsense/d435i_semantic_map.launch.py
```
Arguments: `cam:=/camera` for realsense2_camera older than 4.54 (check `ros2 topic list | grep color`),
`max_depth:=3.0`, `stride:=1`, `rtabmap:=false` (bring your own TF `map -> camera_color_optical_frame`),
`rviz:=false`, `python:=<interpreter>`. The mapper gets the OpenSSL and offline-weights fixes by itself.
Prompts, threshold, save and `prompt_drive` work exactly as in Unity.

First handheld test:
1. Launch, wait for `semantic_mapper: waiting for ...` and RTAB-Map's odometry messages.
2. In RViz set the Image display to `/camera/camera/color/image_raw` (the config has Unity's topic).
3. Walk slowly round a room or a corridor (fast turns lose visual odometry; RTAB-Map then warns and the mapper
   gets no new pose). Keyframe lines show up in the mapper's log with the depth report.
4. Prompt: `ros2 topic pub --once /semantic_map/prompt std_msgs/msg/String "{data: 'chair'}"`, then save.
5. Offline afterwards: `rebuild_live_map.py` works on the recording like for Unity.

Notes
- **Depth.** Must be **aligned** to colour (the launch sets `align_depth.enable:=true`). 16UC1 millimetres is read as metres.
- **No pose, no map.** Without TF `map <- camera_color_optical_frame` the mapper waits and warns `no TF map <- ...`.
  `ros2 run tf2_ros tf2_echo map camera_color_optical_frame` should print a pose.
- Not run yet on the real camera (written without ROS here): expect a first-run fix or two, most likely topic
  names or RTAB-Map argument names for its version.

## Parameters worth knowing

| param | default | what it does |
|---|---|---|
| `voxel` | 0.1 | map resolution (m) |
| `max_depth` | 5.0 | ignore depth beyond this distance. ~4 for the D435i outdoors, 20+ in Unity |
| `stride` | 2 | every 2nd pixel. Point spacing at depth z is stride·z/fx |
| `record` | true | keyframes to `<out_dir>/keyframes/` for `rebuild_live_map.py` / `live_to_scene.py` |
| `labels_topic` | "" | Unity GT class image (`/camera/labels/image_raw`), for scoring |
| `weight` | pixel | how views are fused: `pixel` (every pixel counts), `view` (each keyframe counts once per voxel), `view_depth` (view × min(1, 1 m / depth): close views count more) |
| `max_weight` | 0 | forget: keep each voxel to roughly the last N views (use with `view`/`view_depth`); 0 = never forget |
| `kf_still` | 0 | also take a keyframe every N s while NOT moving (extra averaging); 0 = off |
| `kf_dist` / `kf_angle` / `kf_period` | 0.3 m / 15° / 0.5 s | when a frame becomes a keyframe |
| `prompt` / `threshold` | "" / 0.5 | what to look for, and what counts as a match |
| `mode` | prob | `prob` = P(prompt beats every ontology class); `cosine` = raw similarity |
| `backbone` | pe-b | any `clip_features.make_extractor` name |
| `out_dir` | `~/nico_ws/scenes/live_<time>` | where `save` writes |

## Limits right now

- **No loop closure or relocalisation in the mapper.** The map is only as good as the pose source: Unity is perfect, the real robot is only as good as RTAB-Map.
- **Moving things (people walking) leave trails.** Voxels average over time and are never removed. Use `clear` to start over.
- **Fine attributes depend on resolution.** "The red hat" works up close; far away it's a few 16 px patches.
- **Per-class score needs the Unity labels** (`GTLabels` + `labels_topic`, see "Scoring the live map"). On the real robot there's no GT.
