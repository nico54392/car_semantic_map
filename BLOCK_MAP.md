# Live block map: quick start (12-02, simplified)

**Robot (one terminal).** Copy once: `scp tools/robot_up.py tools/zip_send.py tools/odom_udp.py unitree@192.168.2.18:~/`
```bash
python3 ~/robot_up.py          # camera + odometry + sender, restarts the camera when it drops out, one status line
```
**PC terminal 1** (plain terminal, not conda): `source /opt/ros/humble/setup.bash && cd ~/nico_ws/src/car_semantic_map`
```bash
ros2 launch config/live/live.launch.py                     # live: receiver, camera TFs, RTAB-Map, mapper, health, RViz
ros2 launch config/live/live.launch.py load:=$HOME/nico_ws/scenes/live_<time>     # offline: a saved map, no robot
```
Mount: `cam_x:=0.30 cam_z:=0.08 cam_pitch:=0.0` (measure). Settings: `config/live/live.yaml`.
**PC terminal 2:** `python3 tools/shell.py`: type a word → ranked detections + path to #1; `next`, `from x y`, `t 0.4`,
`set <param> <value>`, `save`, `load <folder>`, `reset`, `help`.

What looks after itself: camera dropouts (robot_up restarts it), receiver and mapper crashes (relaunched), camera
transforms (published on the PC, so the TF chain doesn't depend on the camera), clocks (one offset in zip_recv),
map outputs sent only when they change (latched, late viewers still get them), path replanned only when the prompt,
map or robot changed. Health line every 3 s says which piece stopped.

---

# Block map (branch `block-map`)

A Minecraft-style version of the live semantic map: the world is a fixed grid of cubes (side = `voxel`), each cube
holds the fused PE-B embedding of everything the camera saw inside it, and every cube gets a class from a cosine
matrix (cubes x class texts). Same mapper, same topics; what changes is how the map is drawn and labelled.

## What's different from `clip-openscene`
- **Cubes on the grid.** Before, each voxel was drawn at the average position of its points, so boxes drifted off the
  grid and overlapped. Now (`render:=blocks`, default here) every cloud is published at the cell centres
  `(i + 0.5) * voxel`: no overlap, no gaps between neighbours. (The data was always one entry per cell.)
- **Cosine-matrix classes.** `S = F @ Q.T`: F = block embeddings (unit length), Q = text embeddings of the class
  prompts. A class's score is its best prompt; the block takes the argmax, with confidence = softmax probability and
  margin = cosine gap to the runner-up. `/semantic_map/blocks` is coloured by class, `/semantic_map/legend` (JSON)
  says which colour is which and how many blocks each.
- **Your own class list, live.** Any words, comma-separated. Ontology names (grass, tree, puddle...) use their
  ontology prompts; anything else is used as is.

## Use
```bash
# mapper as usual (Unity or D435i); optionally start with classes
python tools/semantic_mapper.py --ros-args ... -p voxel:=0.04 -p classes:="floor, wall, table, chair, monitor, mug, phone"
# D435i launch: classes:="floor, wall, table, chair, monitor, mug, phone"

python3 tools/prompt_console.py
prompt> classes floor, wall, ceiling, table, chair, monitor, mug, phone, person
prompt> legend            # colour swatches + block counts
prompt> conf 0.5          # unsure blocks go grey
prompt> mug               # prompt heatmap as before (tick "map: prompt score" in RViz)
```
RViz: "blocks: class colours" is on by default. Set its **Size (m)** to the map's `voxel` so the cubes touch.

## Next ideas
- Free space: cast rays to mark empty cubes (needed for planning through the block map)
- Per-block class histogram over time instead of one fused embedding (robust to one bad view)
- Export the block grid (ijk, class, confidence) to the control grid / Nav2

## Removing noise and things that left: occupancy filter

Default in the mapper: a probabilistic occupancy filter (OctoMap-style log-odds Bayes filter), no classes, no
extra network passes. Each block holds the log-odds that it is really occupied:

- a keyframe sees a surface in the block: `+l_hit` (0.85)
- a keyframe sees THROUGH it (its depth lands clearly behind the block, more than 10 cm + 2 % of the range; the
  nearest depth in a 3x3 neighbourhood is used so object edges don't count; background past max_depth counts):
  `+l_miss` (-0.6)
- clamped to [`l_min`, `l_max`] = [-2, 2], so even a wall seen 500 times can still be cleared
- shown while log-odds > `l_show` (1.0, i.e. seen in 2+ views), deleted below `l_drop` (-0.5)

Effects: a stray depth pixel (one hit) never shows; a person or chair that left is hidden after 2 views of the
empty spot and deleted after ~5; a ghost wall in front of the real one is seen through and goes. Blocks hidden
behind something closer get no evidence and stay as they are. A ghost *behind* a real wall is never seen through;
re-fusing with RTAB-Map's loop-closure-corrected poses is the fix for those.

Everything the mapper publishes, scores, classifies and saves uses the shown blocks only. Keyframe log:
`shown/total blocks, -N dropped`.

| param | default | meaning |
|---|---|---|
| `occupancy` | true | the filter on/off |
| `l_hit` / `l_miss` | 0.85 / -0.6 | evidence per view (seen / seen through) |
| `l_min` / `l_max` | -2.0 / 2.0 | clamp (lower `l_max` = clears faster) |
| `l_show` / `l_drop` | 1.0 / -0.5 | show above / delete below |

Older, optional: `carve:=true` with `occupancy:=false` (delete after `carve_min` see-throughs in a row);
`transient:="person"` (blocks PE classifies as person expire after `transient_ttl` unseen keyframes; costs a
patch classification per frame); `exclude:="person"` (never map those classes).

## Paths to a prompt (plan only)

`tools/prompt_plan.py` (no conda, reads what the mapper publishes) plans from the robot to whatever you type and
draws it in RViz. It never sends anything to the robot.

    source /opt/ros/humble/setup.bash
    python3 tools/prompt_plan.py                       # then type: chair | pick biggest | standoff 1.2 | clear

- robot pose: TF map -> base_link (Go2 odometry setup); floor = robot z - base_height (0.30, Go2 standing),
  refined to the densest block layer there
- grid (10 cm): blocks between 12 cm and 55 cm above the floor are obstacles, inflated 35 cm (no-go) + 30 cm
  (costs extra); blocks at floor height are walkable; never-seen space is not used unless no path exists
  without it (then the message says CROSSES UNSEEN SPACE) or you type `unknown on`
- target: the mapper's matching blocks, grouped into blobs; floor-height blobs (a rug) -> goal on them;
  anything else -> goal `standoff` m away, facing it; `pick nearest|biggest|farthest` (nearest = by path)
- replans every 2 s while a prompt is set, so the path follows the map as it grows
- RViz: "plan: path", "plan: goal", "plan: target", "plan: grid it planned on" (off by default)

## Detections: what counts as "the chair" (12-02)
"Use both" rule, `OnlineEmbeddingMap.detect()`:
1. **candidate blocks**: P(prompt beats the block classes) ≥ `det_block` (0.3, lenient)
2. **clusters**: candidates touching on the grid (26 neighbours); fewer than `det_min` (5) blocks = noise
3. **gate (absolute)**: the cluster's averaged embedding (weighted by how much each block was seen) must itself reach
   P ≥ `threshold` (0.5, console `t`) against the classes. If the thing isn't there, nothing passes
4. **rank (relative)**: softmax ACROSS the surviving clusters of `det_rank_T` (100) × cosine(cluster, prompt) →
   the probability each one is "the one" (sums to 1; flat = unsure, check several)

Outputs: `/semantic_map/matches` = the detections' blocks coloured by rank (#1 red, #2 orange, #3 yellow, rest pink;
intensity = rank), `/semantic_map/detection_markers` (box + "#1 chair 0.82" label per detection),
`/semantic_map/detections` (JSON: rank, size, centroid, box, p_gate, p_rank, cos). The console prints the list; the
planner goes for #1 (`next` / `prev` step through the ranking). Console: `t 0.4`, `set det_min 8`,
`set det_block 0.25`, `set det_rank_T 50`.
Synthetic check: "chair" → 2 detections (3 stray single blocks dropped, the clear chair #1), "desk" → 1 (doesn't
take the weaker chair), "fire extinguisher" (not there) → none.

## Offline testing: save a map, then prompt and plan without the robot
1. During a live run: console `save` → `<out_dir>/embedded_map.npz` (the path is printed; default `~/nico_ws/scenes/live_<time>/`)
2. Later, no robot or camera needed (same conda terminal as the mapper):
   `python tools/semantic_mapper.py --ros-args -p load:=$HOME/nico_ws/scenes/live_<time> -p classes:="floor, wall, door, desk, chair, person, robot, cabinet, box, cable, ceiling"`
   The block size comes from the file. Everything is published as live (clouds, heatmap, detections, boxes), plus a
   stand-in robot (static TF map → base_link at the last keyframe, `load_cam_z` 0.08 below the camera)
3. RViz, `prompt_console.py` and `prompt_plan.py` as usual. Planner: `from 2.0 1.5` plans from any map point,
   `from robot` goes back to the stand-in
The saved map keeps fusing if a camera is connected again (`load` + live = continue a map).
