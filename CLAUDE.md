# CLAUDE.md: car_semantic_map

Context for Claude Code sessions on this repo. Read this first.

## Rules (non-negotiable)

- **Authorship**: every commit is Nico's. Use
  `git -c user.name="Nico Ramos" -c user.email="nico54392@gmail.com" commit ...`.
  **No `Co-Authored-By`, no Claude/Anthropic lines** in commits, PRs or code comments. Never open PRs or push to
  someone else's repo without asking.
- **The robot**: this PC talks to a real Unitree Go2 ("Cesar"). **Never run anything that makes the dog move**
  (sport mode, `cmd_vel`, `dog_control`, `send_cmd`, Unitree SDK calls) without Nico confirming that exact command
  first. Reading topics and logs is fine.
- **Don't delete** files, maps (`~/nico_ws/scenes/*`), or `rtabmap.db` files. To clean up, move things into a
  `_to_delete/` folder and tell Nico. Never `rm -rf` a run folder.
- **No placeholders** in commands you give Nico: exact paths, exact values.
- Don't claim something works until it ran. Say plainly what was only syntax-checked or tested on synthetic data.
- Network: **don't add IP addresses to `eno1`**. An extra address there breaks CycloneDDS discovery, and the PC stops
  seeing the dog's topics.

## How Nico likes to work

- Casual, concise prose. No polished/AI-sounding writing, including in code comments and docs.
- When he asks for steps one at a time, give one step. When he asks for the full list, give it all.
- Short explanations of what changed and why. Don't recap everything.
- He's an ME grad, strong on hardware/robotics, newer to ROS internals: explain ROS things plainly when it matters.
- Notes live in his Obsidian vault (on his laptop, not this PC):
  `RobCib/Configurable-Wheel Robot/Navigation/02 Empty Map to Trajectory/`. Hub = current state, `02 Progress` =
  dated decisions, `Logs/02 Log YYYY-MM-DD` = details, daily notes short. From here you can't write there: at the end
  of a session, write a short summary he can paste, or put it in `notes/session_YYYY-MM-DD.md` in this repo if he asks.

## The project

Nico is a research fellow at CAR (UPM-CSIC, RobCib group) in Madrid; his supervisor/collaborator is **Jaime**.
Long-term goal: autonomous control for a configurable-wheel (wheg) robot, using
**pixels → semantics → physics → motion** (e.g. "these pixels are grass → friction ~x, flat → drive").

Stages:
- **01** (done): prompt → robot drives there in Unity sim (Nav2); RELLIS-3D eval of AI map vs ground truth
  (PE-B ≈ perfect labels for drivable ground: obstacle F1 0.83 vs 0.85; misses puddles/mud).
- **02 Empty Map to Trajectory** (current): the robot builds its own 3D semantic map live, you type a word, it plans
  a path to it, then (next) walks it.
- Later ideas: PE memory + SAM3 verification (SAM3 already runs on this GPU, ~0.06 s/word, needs integrating);
  search-while-mapping (frontier exploration, VLFM-style); a Unity external-sim branch (paused).

## Hardware

- **Robot**: Unitree Go2 "Cesar", Jetson (ROS Foxy, Python 3.8), `unitree@192.168.2.18` over Wi-Fi
  (`wlan0`, dongle rtl8852au, only works in the USB-A port). Jetson eth0 `192.168.123.18` (dog's internal net).
  The Jetson clock boots in 1970 (handled by re-stamping on the PC).
- **Camera**: RealSense D435i on the Go2's USB-C port, which is **USB 2 only** (480M) → 6 fps.
  IMU HID drivers are blacklisted on the dog (`/etc/modprobe.d/no-d435i-imu.conf`), which mostly stopped the USB
  dropouts. Real fix pending: powered USB 3 hub on the USB-A port (camera + dongle).
- **PC**: this machine, RTX 4060 Ti, ROS Humble, Wi-Fi `wlp7s0` 192.168.2.105. Conda env `nico_clip` has torch +
  open_clip (PE-B). `~/.local` has a newer setuptools that breaks colcon → `PYTHONNOUSERSITE=1 colcon build`.

## Running it

Robot (one terminal, `ssh unitree@192.168.2.18`):
```bash
python3 ~/robot_up.py            # camera + odom_udp + zip_send, restarts the camera itself
```
(`tools/robot_up.py` is copied to the dog with `scp`; options: `--reset`, `--param depth_module.emitter_enabled:=0`)

PC terminal 1:
```bash
source /opt/ros/humble/setup.bash && cd ~/nico_ws/src/car_semantic_map
ros2 launch config/live/live.launch.py                                              # live, new map
ros2 launch config/live/live.launch.py load:=$HOME/nico_ws/scenes/live_20261202_180509     # offline, no dog
ros2 launch config/live/live.launch.py resume:=$HOME/nico_ws/scenes/live_20261202_180509   # live, add to that map
```
PC terminal 2: `python3 tools/shell.py` → `map>` prompt (type a word, then a number to pick an instance; `save`,
`grid`, `plan inflate 0.2`, `next`, `localized`, `help`). Only shell commands go at `map>`; `ls`/`git` go in bash.

Gotchas:
- RViz saves its layout into `config/rviz/semantic_map.rviz` on close → before `git pull`:
  `git stash push config/rviz/semantic_map.rviz`.
- Ctrl-C the launch (don't close the window) so RTAB-Map writes `rtabmap.db`.
- Only one launch at a time (two mappers clash; health lines alternate if it happens).
- Nothing on `/zip/*`: `ros2 topic list --no-daemon --spin-time 5 | grep zip`; check `eno1` has no extra address.

## Code map (branch `block-map` = working copy)

- `car_semantic_map/online_map.py`: block map (5 cm cubes, PE-B embeddings, occupancy log-odds filter, `detect()`
  = candidate blocks → clusters → gate vs class list (P ≥ `threshold`) → softmax ranking across clusters), save/load.
- `tools/semantic_mapper.py`: ROS node; keyframes → map; prompts, detections, heatmap, latched outputs,
  `/semantic_map/status`; `load` / `standin` / `wait_localized` (resume) params; logs GPU vs CPU at startup.
- `tools/prompt_plan.py`: planner library (`plan()`): floor from robot z − base_height, 10 cm grid, inflate + soft
  band, Dijkstra + shortcut, standoff 1 m facing the target, stops `look` m before unseen floor, `grid_report()`.
- `tools/shell.py`: console + planner in one terminal. `tools/health.py`: one status line every 3 s.
- `tools/zip_send.py` / `zip_recv.py` / `odom_udp.py`: compressed RGB-D + odometry, dog → PC, one clock.
- `tools/robot_up.py`: the dog's single terminal. `tools/rebuild_live_map.py`: rebuild a map from recorded keyframes.
- `config/live/live.launch.py` + `live.yaml`: whole PC side. Each live run = `~/nico_ws/scenes/live_<time>/` with
  `rtabmap.db` + `embedded_map.npz` (`save`) + `keyframes/`.
- Docs: `BLOCK_MAP.md`, `ONLINE_MAP.md`.
- Jaime's repo `JaimeBravoAlgaba/ros2_segmentation_vlm`, branch `semantic-block-map`: our code merged into his
  package (`semantic_map/`, `robot_link/`). Port fixes there only once tested live; PR still to open.

## Where it stands (2026-12-03)

Working: live map on the dog, prompts → ranked detections → pick one → path; save, offline load; resume extended the
block map (258 → 599 keyframes, `live_20261202_180509`, the best map).

Open, in order:
1. **Floor not captured / planner "boxed in"**: almost nothing navigable. Load the map, prompt, pick `1`, run
   `grid` and read the floor-height / block-height report. Suspects: camera at 0 pitch only sees floor from ~0.7 m;
   noise blocks in the 12–55 cm obstacle band. Rebuilding with the occupancy filter off still had holes.
2. **Resume v2 untested**: RTAB-Map now maps from the start on a copy of the old db and merges on a loop closure;
   the mapper waits for a link to an old-run node (`/rtabmap/info`). Check after a run:
   `rtabmap-info <new run>/rtabmap.db | grep -i nodes` → LTM must be > 1766. (v1 never grew the db.)
3. Confirm PE runs on the GPU (`python -c "import torch; print(torch.cuda.is_available())"` in `nico_clip`).
4. Path execution on the Go2: check `dog_control` / `send_cmd` / `go2_control_by_sdk` for a cmd_vel → sport-mode
   bridge, then a follower + safety layer (speed cap, watchdog, remote stop). `plan inflate 0.2` before driving.
   **Nico confirms before anything moves the dog.**
5. Measure the camera mount (`cam_x` 0.30, `cam_z` 0.08, `cam_pitch` 0 are guesses).
6. Ghost walls after drift: re-fuse with RTAB-Map's corrected poses (keyframes are recorded, can be done offline).
