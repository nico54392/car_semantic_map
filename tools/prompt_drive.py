#!/usr/bin/env python3
"""
Type a prompt, the robot drives there, type the next one.  "go to the puddle" -> ... -> "now the bench"

    python tools/prompt_drive.py <scene>                   # auto: class names -> Unity labels, other words -> AI
    python tools/prompt_drive.py <scene> --map gt          # Unity labels only (no AI): tests planning + driving
    python tools/prompt_drive.py <scene> --map ai          # embedded map only (feature_map.py build), any words
    python tools/prompt_drive.py <scene> --map gt --sim --start 0 0   # no ROS: simulated unicycle, for testing
    python tools/prompt_drive.py --live                    # the map semantic_mapper is building RIGHT NOW

--live: no saved scene. Drive the robot around yourself (Unity keyboard, or teleop) while semantic_mapper builds
the map; type a prompt at any time. Each prompt (or "refresh") takes a fresh snapshot of the live map
(/semantic_map/snapshot), plans on it, and with Nav2 also reloads Nav2's map from that snapshot
(/map_server/load_map), then drives. The mapper keeps mapping the whole time, so the next prompt sees more.
Start Nav2 with the placeholder map config/nav2/blank/map.yaml; the first prompt replaces it.
When it isn't driving a goal it sends nothing on /cmd_vel, so the keyboard keeps working.

Driving: --controller nav2 (default) picks the goal here and hands it to Nav2 (navigate_to_pose): Nav2's planner
(SmacPlanner2D on the nav2_map.py cost map) plans and its controller drives -- MPPI if launched with
controller:=mppi. Build Nav2's map from the SAME source as --map (unity_grid.py [--source ai] -> nav2_map.py).
--controller pp drives our own A* path with pure pursuit, no Nav2 needed (debugging).

Loop: pose from /odom_unity -> prompt -> 3D mask -> pick the blob (nearest by default) -> goal
(drivable class: on the blob; obstacle/object: on a ring --standoff m around it) -> A* on the
traversability grid from the robot's CURRENT position -> Nav2 (MPPI) or pure pursuit -> next prompt.

At the prompt:  any text = go there  |  "x y" = go to map coordinates  |  stop  |  list  |  where  |  quit
Which one:  closest/nearest (default), farthest, biggest, smallest, + 2nd/third...; on my left/right, in front,
behind me (from the robot's heading); "<thing> near the <other thing>"; "the farthest one" reuses the last
thing asked for; "go back" = where the last goal started, "back to start" = the first start.
While driving: type "stop" (or a new prompt, which replaces the current goal).

Same frames as goal_from_prompt.py / ros2_follow_path.py: map = ROS FLU from the Unity export, and
/odom_unity is published in that frame (Nav2Publisher.cs), so no offset by default.
Each goal writes <scene>/goals/drive_<prompt>/path.json (same format as goal_from_prompt.py), plan.png and
view.html: interactive 3D map with the prompt's heatmap (or traversability), the plan and the driven route.
It opens in the browser at each prompt (--no-open to stop that) and is rewritten with the driven route on arrival.
"""
import argparse, json, math, queue, re, sys, threading, time
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from car_semantic_map.pure_pursuit import PurePursuit          # noqa: E402
from car_semantic_map.evaluate import load_ontology            # noqa: E402
from feature_map import grid, astar, ONTOLOGY                  # noqa: E402
from goal_from_prompt import clean_prompt, clusters           # noqa: E402


# ---------------------------------------------------------------- what the prompt asks for

ORDINAL = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3, "fifth": 4, "5th": 4}
ORDER = {"closest": "near", "nearest": "near", "farthest": "far", "furthest": "far", "biggest": "big",
         "largest": "big", "smallest": "small"}
GENERIC = r"(patch|patches|area|areas|spot|spots|one|ones|bit|region|zone|place|part)"


def parse_request(text):
    """'the second closest gravel patch on my left near the bench' ->
    dict(target='gravel', order='near', rank=1, side='left', ref='bench', special=None)"""
    t = re.sub(r"^((now|then|next|and|ok|okay|alright|please)[,!]?\s+)+", "", text.strip().lower()).strip(" .!?")
    r = dict(target=None, order=None, rank=0, side=None, ref=None, special=None)
    if re.fullmatch(r"(go |drive |head )?(back )?(to )?(the )?(start|beginning|home)|return( to (the )?(start|beginning))?", t):
        r["special"] = "start"; return r
    if re.fullmatch(r"(go |drive |head )?back|return|undo", t):
        r["special"] = "back"; return r
    m = re.search(r"\s+(near|next to|by|close to|beside|around)\s+(the\s+|a\s+|an\s+)?(.+)$", t)
    if m:
        r["ref"] = clean_prompt(m.group(3)); t = t[:m.start()]
    for pat, side in [(r"\b(on|to)\s+(my|the)\s+left\b|\bleft of me\b", "left"),
                      (r"\b(on|to)\s+(my|the)\s+right\b|\bright of me\b", "right"),
                      (r"\bin front( of me)?\b|\bahead( of me)?\b", "front"), (r"\bbehind( me)?\b", "behind")]:
        if re.search(pat, t):
            r["side"] = side; t = re.sub(pat, " ", t)
    for w, k in ORDINAL.items():
        if re.search(rf"\b{w}\b", t):
            r["rank"] = k; t = re.sub(rf"\b{w}\b", " ", t)
    for w, o in ORDER.items():
        if re.search(rf"\b{w}\b", t):
            r["order"] = o; t = re.sub(rf"\b{w}\b", " ", t)
    t = clean_prompt(re.sub(r"\s+", " ", t).strip())
    t = re.sub(rf"(\s+{GENERIC})+$", "", t).strip()
    t = re.sub(r"^(the|a|an)\s+", "", t).strip()
    r["target"] = None if t in ("", "the", GENERIC) or re.fullmatch(GENERIC, t) else t
    return r


def bearing_ok(side, robot_xy, yaw, xy):
    if side is None or yaw is None:
        return True
    rel = math.atan2(xy[1] - robot_xy[1], xy[0] - robot_xy[0]) - yaw
    rel = math.degrees((rel + math.pi) % (2 * math.pi) - math.pi)
    return {"front": abs(rel) < 60, "behind": abs(rel) > 120,
            "left": 30 < rel < 150, "right": -150 < rel < -30}[side]


# ---------------------------------------------------------------- planner (no ROS)

class PromptPlanner:
    """mode: gt   = Unity labels only (class names)
             ai   = embedded map only (any text, zero-shot)
             auto = both: a class name in the scene -> labels, anything else -> embeddings
       cost: which map decides where the robot can drive (default: gt when loaded, else ai)"""

    def __init__(self, scene, mode="gt", cell=0.25, ontology=ONTOLOGY, unknown=0.5, thresh=0.5,
                 synonym=0.85, standoff=1.0, min_trav=0.3, pick="nearest", weights=None, cost=None):
        self.scene, self.cell = Path(scene), cell
        self.unknown, self.thresh, self.synonym = unknown, thresh, synonym
        self.standoff, self.min_trav, self.pick = standoff, min_trav, pick
        self.history, self.last_target = [], None        # where each goal started from; last thing asked for
        self.onto = load_ontology(Path(ontology))
        if mode == "auto" and not (self.scene / "embedded_map.npz").exists():
            print("no embedded_map.npz in the scene (python tools/feature_map.py build <scene> --backbone pe-b): "
                  "class names only")
            mode = "gt"
        self.mode = mode
        self.has_gt, self.has_ai = mode in ("gt", "auto"), mode in ("ai", "auto")
        if self.has_gt:
            from car_semantic_map.scene_io import load_scene
            sc = load_scene(scene, max_views=1)
            self.Pg, self.L, self.classes = sc.points, sc.point_labels, sc.classes
            tv = {cid: (unknown if cid == 0 or self.onto.get(n, {}).get("traversability") is None
                        else float(self.onto[n]["traversability"])) for cid, n in self.classes.items()}
            self.trav_gt = np.array([tv.get(int(c), unknown) for c in self.L], float)
            self.names = sorted({self.classes.get(int(c), "?") for c in np.unique(self.L)} - {"void", "?"})
        if self.has_ai:
            from feature_map import EmbeddedMap
            self.m = EmbeddedMap(scene, weights, ontology)
            self.Pa = self.m.points
            names, probs = self.m.classify()
            self.trav_ai, _ = self.m.properties(names, probs, "traversability")
            if not self.has_gt:
                self.names = names
        self.cost = cost or ("gt" if self.has_gt else "ai")
        if self.cost == "ai" and not self.has_ai or self.cost == "gt" and not self.has_gt:
            raise SystemExit(f"--cost {self.cost} needs that map loaded (--map {self.cost} or auto)")
        P, trav = (self.Pg, self.trav_gt) if self.cost == "gt" else (self.Pa, self.trav_ai)
        self.tg, self.lo = grid(P, trav, cell)
        self.zg, _ = grid(P, P[:, 2].astype(float), cell, (self.lo, P[:, :2].max(0)))
        self.shape = np.array(self.tg.shape)
        print(f"map: {self.mode} targets ({'class names -> labels, anything else -> AI' if self.mode == 'auto' else self.mode}), "
              f"{self.cost} cost map, {self.tg.shape[0]}x{self.tg.shape[1]} cells of {cell} m, "
              f"x {self.lo[0]:.1f}..{self.lo[0] + self.shape[0] * cell:.1f}, y {self.lo[1]:.1f}..{self.lo[1] + self.shape[1] * cell:.1f}")

    def inside(self, pts):
        hi = self.lo + self.shape * self.cell
        return np.all((pts[:, :2] >= self.lo) & (pts[:, :2] < hi), axis=1)

    def _reach(self, tg, start, cands, tries=25):
        for goal in sorted(cands, key=lambda c: np.hypot(c[0] - start[0], c[1] - start[1]))[:tries]:
            path, cost = astar(tg, start, goal, unknown_cost=self.unknown)
            if path:
                return path, cost
        return None, np.inf

    def cell_of(self, xy):
        return tuple(np.clip(np.floor((np.asarray(xy, float) - self.lo) / self.cell).astype(int), 0, self.shape - 1))

    def gt_class(self, text):
        ids = {n: c for c, n in self.classes.items()}
        for cand in [text] + text.split()[::-1]:          # "big tree" -> "tree", "puddles" -> "puddle"
            for c in (cand, cand[:-1] if cand.endswith("s") else None, cand[:-2] if cand.endswith("es") else None):
                if c and c in ids and c != "void":
                    return c, ids[c]
        return None, None

    def mask_for(self, text):
        """-> (points, point mask, is_drivable_target, message). Message starts with [gt] or [ai]."""
        if self.has_gt:
            name, cid = self.gt_class(text)
            if name is not None:
                mask = self.L == cid
                t = self.onto.get(name, {}).get("traversability")
                self._heat = (self.Pg, mask.astype(float), f"{name} (labels)")
                return self.Pg, mask, (t is not None and t >= self.min_trav), f"[gt] {mask.sum()} points labelled {name}"
            if not self.has_ai:
                return None, None, False, f'"{text}" is not a class in this scene. Classes: {", ".join(self.names)}' + \
                    ("" if self.mode != "gt" else ". For other words: python tools/feature_map.py build <scene>, then --map auto")
        from goal_from_prompt import target_probability
        p, best_other, dropped = target_probability(self.m, text, synonym=self.synonym)
        mask = np.nan_to_num(p) > self.thresh
        self._heat = (self.Pa, np.nan_to_num(p), f"P('{text}' wins) (embeddings)")
        msg = f"[ai] {mask.sum()} points with P > {self.thresh} (max {np.nanmax(p):.2f})"
        if dropped:
            msg += f"; synonyms not competing: {dropped}"
        if not mask.any():
            top = best_other[np.nan_to_num(p) > np.nanpercentile(p, 99)]
            u, c = np.unique(top, return_counts=True)
            top3 = ", ".join(f"{n} ({k})" for n, k in sorted(zip(map(str, u), map(int, c)), key=lambda t: -t[1])[:3])
            msg += f"; nothing found. Its best points belong to: {top3}. Try other words"
            return None, None, False, msg
        t = self.onto.get(text, {}).get("traversability")
        drivable = t is not None and t >= self.min_trav
        if t is None:                         # open vocabulary: drivable if what's under the mask is
            drivable = np.nanmean(self.trav_ai[mask]) >= self.min_trav
        return self.Pa, mask, drivable, msg

    def plan(self, text, start_xy, yaw=None):
        """-> dict(waypoints (N,3) ros, goal, ...) or (None, reason)"""
        start = self.cell_of(start_xy)
        tg = self.tg
        coords = re.fullmatch(r"\s*(-?\d+(\.\d+)?)[ ,]+(-?\d+(\.\d+)?)\s*", text)
        req = None if coords else parse_request(text)
        if req and req["special"]:                     # "go back" / "back to start"
            if not self.history:
                return None, "nowhere to go back to yet"
            gxy = self.history[0] if req["special"] == "start" else self.history[-1]
            coords, label = True, req["special"]
            cands, drivable = [self.cell_of(gxy)], True
            msg = f"going back to {'the start' if req['special'] == 'start' else 'where you were before'} ({gxy[0]:.1f}, {gxy[1]:.1f})"
        elif coords:
            gxy = np.array([float(coords.group(1)), float(coords.group(3))])
            cands, label, drivable = [self.cell_of(gxy)], "xy", True
            hi = self.lo + self.shape * self.cell
            msg = "goal by coordinates" + ("" if np.all((gxy >= self.lo) & (gxy <= hi)) else
                  f" (OUTSIDE the map x {self.lo[0]:.1f}..{hi[0]:.1f}, y {self.lo[1]:.1f}..{hi[1]:.1f}: clamped to the edge)")
        else:
            text = req["target"] or self.last_target       # "the farthest one" -> same thing as last time
            if not text:
                return None, "what should I look for? e.g. 'the farthest gravel patch'"
            pts, mask, drivable, msg = self.mask_for(text)
            if mask is None:
                return None, msg
            self.last_target = text
            heat = self._heat
            mask = mask & self.inside(pts)
            cl, lab = clusters(pts, mask, self.cell, self.lo, self.tg.shape)
            # the blob the robot is standing in / right next to (within the standoff)
            r = int(np.ceil(max(self.standoff, 0.75) / self.cell))
            i0, j0 = start
            here_ids = set(np.unique(lab[max(0, i0 - r):i0 + r + 1, max(0, j0 - r):j0 + r + 1])) - {0}
            if not drivable:                  # object/obstacle: its cells are walls, except the one we're in
                tg = tg.copy()
                wall = (lab > 0) & ~np.isin(lab, list(here_ids))
                tg[wall] = 0.0
            if not cl:
                return None, msg + "; no blob bigger than one cell"
            sxy = np.asarray(start_xy, float)
            for c in cl:
                c["d"] = float(np.linalg.norm(c["centroid"][:2] - sxy))
            why = []
            if req["side"]:                               # direction relative to the robot's heading
                if yaw is None:
                    why.append(f"(no heading known, ignoring '{req['side']}')")
                else:
                    cl2 = [c for c in cl if bearing_ok(req["side"], sxy, yaw, c["centroid"][:2])]
                    if not cl2:
                        return None, msg + f"; none of the {len(cl)} blob(s) is {dict(left='on your left', right='on your right', front='in front of you', behind='behind you')[req['side']]}"
                    where = {"left": "on your left", "right": "on your right", "front": "in front of you", "behind": "behind you"}[req["side"]]
                    why.append(f"{len(cl2)} of {len(cl)} {where}"); cl = cl2
            if req["ref"]:                                # "... near the bench": rank by distance to the bench
                rpts, rmask, _, rmsg = self.mask_for(req["ref"])
                if rmask is None:
                    return None, msg + f"; reference '{req['ref']}': {rmsg}"
                from scipy.spatial import cKDTree
                tree = cKDTree(rpts[rmask, :2])
                why.append(f"{req['ref']} from {rmsg[:4]}")
                for c in cl:
                    pts = self.lo + (np.argwhere(lab == c["id"]) + 0.5) * self.cell
                    c["d_ref"] = float(tree.query(pts)[0].min())
                key = lambda c: c["d_ref"]
                why.append(f"ranked by distance to the {req['ref']}")
            else:
                o = req["order"] or ("near" if self.pick == "nearest" else "big")
                key = {"near": lambda c: c["d"], "far": lambda c: -c["d"],
                       "big": lambda c: -c["n_points"], "small": lambda c: c["n_points"]}[o]
                word = {"near": "closest", "far": "farthest", "big": "biggest", "small": "smallest"}[o]
            order = sorted(cl, key=key)
            here = [c for c in cl if c["id"] in here_ids]
            if here and not req["ref"] and not req["side"] and req["rank"] == 0 and (req["order"] or "near") == "near":
                return None, msg + f"; you're already at a {text} (ask for 'the second closest' or 'the farthest' to go to another)"
            if here and (req["order"] in ("far", "big", "small") or req["rank"] or req["side"] or req["ref"]):
                order = [c for c in order if c["id"] not in here_ids] or order    # "another one", not this one
            if req["rank"] >= len(order):
                return None, msg + f"; asked for #{req['rank'] + 1} but there are only {len(order)} blob(s)" + \
                    (f" ({', '.join(why)})" if why else "")
            order = order[req["rank"]:]
            label = text
            path = None
            for k, obj in enumerate(order[:8]):           # requested blob first; skip ones we can't reach
                blob = lab == obj["id"]
                if drivable:                              # drive onto it: its cells
                    cands = [tuple(c) for c in np.argwhere(blob)]
                else:                                     # stop in front of it
                    dist = ndimage.distance_transform_edt(~blob) * self.cell
                    ring = (dist > 0) & (dist <= self.standoff + self.cell / 2) & \
                           (np.nan_to_num(tg, nan=-1) >= self.min_trav)
                    cands = [tuple(c) for c in np.argwhere(ring)]
                path, cost = self._reach(tg, start, cands)
                if path:
                    chosen = obj
                    nth = ["", "2nd ", "3rd ", "4th ", "5th "][req["rank"]] if req["rank"] < 5 else f"#{req['rank'] + 1} "
                    pick = (f"the {nth}closest to the {req['ref']} ({obj['d_ref']:.1f} m from it)" if req["ref"]
                            else f"the {nth}{word}")
                    if k:
                        pick += f" (skipped {k} unreachable)"
                    msg += f"; {len(cl)} blob(s)" + (f", {', '.join(why)}" if why else "") + \
                           f"; going to {pick}, {obj['d']:.1f} m away, " + \
                           ("drive onto it" if drivable else f"stop {self.standoff} m in front")
                    break
            if not path:
                return None, msg + "; none of the candidate blobs is reachable (try --standoff / --min_trav)"
            self.last_target = text
        if coords:
            path, cost = self._reach(tg, start, cands)
            if not path:
                return None, msg + "; A* found no route"
        cells = np.array(path)
        xy = self.lo + (cells + 0.5) * self.cell
        xy[0] = start_xy                      # start exactly where the robot is
        z = np.array([self.zg[tuple(c)] for c in cells]); z = np.where(np.isnan(z), np.nanmean(self.zg), z)
        ros = np.c_[xy, z]
        length = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
        res = dict(prompt=text, query=label, start_ros=list(map(float, start_xy)), goal_ros=list(map(float, ros[-1])),
                   goal_unity=[float(-ros[-1, 1]), float(ros[-1, 2]), float(ros[-1, 0])],
                   path_length_m=length, path_cost=float(cost),
                   mean_trav_on_path=float(np.nanmean([self.tg[tuple(c)] for c in cells])),
                   waypoints_ros=ros.tolist(), waypoints_unity=np.c_[-ros[:, 1], ros[:, 2], ros[:, 0]].tolist(),
                   map=self.mode, message=msg)
        out = self.scene / "goals" / ("drive_" + re.sub(r"[^a-z0-9]+", "_", label.lower())[:40])
        out.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out / "path.json", "w"), indent=1)
        self._png(out / "plan.png", xy, label)
        res["dir"] = str(out)
        self.view = dict(heat=None if coords else heat, ref=req["ref"] if req else None,
                         blob=None if coords else chosen["centroid"].tolist())
        if label != "back":
            self.history.append(np.asarray(start_xy, float).copy())
        elif len(self.history) > 1:
            self.history.pop()
        return res, msg

    def write_view(self, res, traj=None, open_browser=False):
        """interactive 3D view for one prompt: heatmap / traversability, plan, driven route -> view.html"""
        try:
            import plotly.graph_objects as go
        except ImportError:
            print("  (pip install plotly for the 3D view)"); return None
        v = getattr(self, "view", {}) or {}
        P, trav = (self.Pg, self.trav_gt) if self.cost == "gt" else (self.Pa, self.trav_ai)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(P), min(len(P), 60000), replace=False)
        T = []
        heat = v.get("heat")
        if heat is not None:
            hp, hs, hname = heat
            hs = np.nan_to_num(hs)
            # background: whole map grey, matching points coloured by score
            T.append(go.Scatter3d(x=P[idx, 0], y=P[idx, 1], z=P[idx, 2], mode="markers", name="map",
                                  marker=dict(size=1.5, color="rgb(150,150,150)"), hoverinfo="skip", visible=True))
            hot = np.where(hs > max(0.02, 0.15 * hs.max()))[0]
            hot = hot[rng.choice(len(hot), min(len(hot), 40000), replace=False)] if len(hot) else hot
            T.append(go.Scatter3d(x=hp[hot, 0], y=hp[hot, 1], z=hp[hot, 2] + 0.02, mode="markers", name=hname,
                                  marker=dict(size=2.2, color=hs[hot], colorscale="Hot", cmin=0, cmax=max(hs.max(), 1e-3),
                                              colorbar=dict(title="match", x=1.0, len=0.6)),
                                  hovertemplate="match %{marker.color:.2f}<extra></extra>", visible=True))
        tr = np.nan_to_num(trav, nan=self.unknown)
        T.append(go.Scatter3d(x=P[idx, 0], y=P[idx, 1], z=P[idx, 2], mode="markers", name="traversability",
                              marker=dict(size=1.6, color=tr[idx], colorscale="Viridis", cmin=0, cmax=1,
                                          colorbar=dict(title="trav", x=1.08, len=0.6)),
                              hovertemplate="trav %{marker.color:.2f}<extra></extra>", visible=heat is None))
        wp = np.array(res["waypoints_ros"])
        T.append(go.Scatter3d(x=wp[:, 0], y=wp[:, 1], z=wp[:, 2] + 0.35, mode="lines", name="plan",
                              line=dict(color="red", width=7)))
        if traj is not None and len(traj) > 1:
            tj = np.asarray(traj)[:, :2]
            zt = np.array([self.zg[self.cell_of(p)] for p in tj]); zt = np.where(np.isnan(zt), np.nanmean(self.zg), zt)
            T.append(go.Scatter3d(x=tj[:, 0], y=tj[:, 1], z=zt + 0.5, mode="lines", name="driven",
                                  line=dict(color="white", width=5, dash="dash")))
        marks = [("start", wp[0], "lime", "circle"), ("goal", wp[-1], "red", "diamond")]
        if v.get("blob") is not None:
            marks.append(("chosen " + res["query"], np.array(v["blob"]), "gold", "cross"))
        for name, pnt, col, sym in marks:
            T.append(go.Scatter3d(x=[pnt[0]], y=[pnt[1]], z=[pnt[2] + 0.8], mode="markers+text", name=name,
                                  text=[name], textposition="top center", textfont=dict(color="white"),
                                  marker=dict(size=7, color=col, symbol=sym)))
        n = len(T)
        has_heat = heat is not None
        vis_heat = [True] * n if has_heat else None
        if has_heat:
            vis_heat[2] = False                           # traversability off
            vis_trav = [i not in (0, 1) for i in range(n)]
        buttons = [dict(label="heatmap", method="update", args=[{"visible": vis_heat}]),
                   dict(label="traversability", method="update", args=[{"visible": vis_trav}])] if has_heat else []
        title = (f'"{res["prompt"]}"  ->  {res["path_length_m"]:.1f} m, mean trav {res["mean_trav_on_path"]:.2f}'
                 f'{"  |  driven" if traj is not None else ""}<br><sup>{res["message"][:220]}</sup>')
        fig = go.Figure(T)
        fig.update_layout(title=title, scene=dict(aspectmode="data", bgcolor="rgb(20,20,25)",
                                                  xaxis_title="x [m]", yaxis_title="y [m]", zaxis_title="z [m]"),
                          updatemenus=[dict(buttons=buttons, x=0.01, y=0.99, xanchor="left")] if buttons else [],
                          paper_bgcolor="rgb(245,245,245)", margin=dict(l=0, r=0, t=70, b=0),
                          legend=dict(x=0.01, y=0.85))
        out = Path(res["dir"]) / "view.html"
        fig.write_html(out, include_plotlyjs="cdn")
        if open_browser:
            import webbrowser
            try:
                webbrowser.open_new_tab(out.resolve().as_uri())
            except Exception:
                pass
        return out

    def _png(self, path, xy, label, traj=None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 7))
        ext = [self.lo[0], self.lo[0] + self.shape[0] * self.cell, self.lo[1], self.lo[1] + self.shape[1] * self.cell]
        im = ax.imshow(self.tg.T, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=1)
        ax.plot(xy[:, 0], xy[:, 1], "r-", lw=2, label="plan")
        if traj is not None:
            ax.plot(traj[:, 0], traj[:, 1], "w--", lw=1.5, label="driven")
        ax.plot(*xy[0], "wo"); ax.plot(*xy[-1], "r*", ms=14)
        ax.set_title(f'"{label}"  ({self.mode} map)'); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.legend(loc="upper right"); plt.colorbar(im, ax=ax, fraction=0.04, label="traversability")
        plt.tight_layout(); plt.savefig(path, dpi=90); plt.close()


# ---------------------------------------------------------------- prompt reader

def reader(q):
    while True:
        try:
            q.put(input().strip())
        except EOFError:
            q.put("quit"); return


HELP = ('type a place: "go to the puddle", "the farthest gravel patch", "second closest bush on my left", '
        '"the mud near the bench", "go back", "back to start", "x y" | stop, list, where, quit'
        ' (live: refresh = reload the map now)')


def handle_meta(cmd, planner, pose):
    if cmd in ("list", "help", "?") and planner is None:
        print("no map loaded yet (live: the first prompt or 'refresh' loads it)\n" + HELP)
        return True
    if cmd in ("list", "help", "?"):
        print("classes:", ", ".join(planner.names) +
              ("  (+ any other words: zero-shot on the embedded map)" if planner.has_ai and planner.has_gt else
               "  (+ any other words, zero-shot)" if planner.has_ai else ""), "\n" + HELP)
        return True
    if cmd == "where":
        print("robot at", "unknown" if pose is None else f"x={pose[0]:.2f} y={pose[1]:.2f} yaw={math.degrees(pose[2]):.0f} deg")
        return True
    return False


# ---------------------------------------------------------------- simulated robot (no ROS)

def run_sim(planner, a):
    pose = [a.start[0], a.start[1], math.radians(a.start_yaw)]
    q = queue.Queue(); threading.Thread(target=reader, args=(q,), daemon=True).start()
    print(f"SIM robot at ({pose[0]:.1f}, {pose[1]:.1f}). {HELP}")
    while True:
        print("> ", end="", flush=True)
        cmd = q.get()
        if cmd in ("quit", "exit", "q"):
            return
        if not cmd or cmd == "stop" or handle_meta(cmd, planner, pose):
            continue
        res, msg = planner.plan(cmd, pose[:2], pose[2])
        print("  " + msg)
        if res is None:
            continue
        if res["path_length_m"] < 0.5:
            print("  already there"); continue
        print(f"  path {res['path_length_m']:.1f} m, mean traversability {res['mean_trav_on_path']:.2f} -> {res['dir']}")
        html = planner.write_view(res, open_browser=a.open)
        if html:
            print(f"  3D view: {html}")
        pp = PurePursuit([w[:2] for w in res["waypoints_ros"]], lookahead=a.lookahead, v_max=a.v_max,
                         w_max=a.w_max, goal_tol=a.goal_tol)
        traj, dt, t = [tuple(pose)], 0.05, 0.0
        while t < 600:
            v, w, done = pp.step(*pose)
            if done:
                break
            pose[0] += v * math.cos(pose[2]) * dt; pose[1] += v * math.sin(pose[2]) * dt; pose[2] += w * dt
            traj.append(tuple(pose)); t += dt
        traj = np.array(traj)
        print(f"  {'arrived' if done else 'did NOT arrive'} after {t:.0f} s (sim), now at ({pose[0]:.1f}, {pose[1]:.1f})")
        planner._png(Path(res["dir"]) / "plan.png", np.array(res["waypoints_ros"])[:, :2], res["query"], traj[:, :2])
        planner.write_view(res, traj=traj)               # same file, now with the driven route (refresh the tab)


# ---------------------------------------------------------------- ROS node

def run_ros(planner, a):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import Twist, PoseStamped
    from nav_msgs.msg import Odometry, Path as PathMsg
    if a.controller == "nav2":
        from rclpy.action import ActionClient
        from nav2_msgs.action import NavigateToPose

    class Driver(Node):
        def __init__(self):
            super().__init__("prompt_drive")
            self.create_subscription(Odometry, a.pose_topic, self.on_pose, qos_profile_sensor_data)
            self.create_subscription(Twist, a.cmd_vel_topic, self.on_cmd, 10)
            self.cmd = self.create_publisher(Twist, a.cmd_vel_topic, 10)
            self.path_pub = self.create_publisher(PathMsg, "/prompt_drive/path", 1)
            self.pose, self.t_pose, self.pp, self.path_msg = None, 0.0, None, None
            self.gh, self.active, self.last_cmd = None, False, (0.0, 0.0)
            self.log, self.log_dir, self.t0 = [], None, None
            if a.controller == "nav2":
                self.ac = ActionClient(self, NavigateToPose, "navigate_to_pose")
            self.create_timer(1.0 / a.rate, self.tick)
            self.create_timer(1.0, lambda: self.path_msg and self.path_pub.publish(self.path_msg))

        def on_pose(self, msg):
            p, o = msg.pose.pose.position, msg.pose.pose.orientation
            yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))
            c, s = math.cos(a.offset[2]), math.sin(a.offset[2])
            self.pose = (c * p.x - s * p.y + a.offset[0], s * p.x + c * p.y + a.offset[1],
                         yaw + a.offset[2] + math.radians(a.heading_offset_deg))
            self.t_pose = time.time()

        def on_cmd(self, m):
            self.last_cmd = (m.linear.x, m.angular.z)

        # ---- one goal
        def go(self, res):
            self.halt(quiet=True)
            wp = np.array(res["waypoints_ros"])
            self.path_msg = PathMsg(); self.path_msg.header.frame_id = "map"
            for x, y, z in wp:
                ps = PoseStamped(); ps.header.frame_id = "map"
                ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = float(x), float(y), float(z)
                self.path_msg.poses.append(ps)
            self.log, self.log_dir, self.t0, self.active = [], Path(res["dir"]), time.time(), True
            if a.controller == "pp":
                self.pp = PurePursuit(wp[:, :2], lookahead=a.lookahead, v_max=a.v_max, w_max=a.w_max, goal_tol=a.goal_tol)
                return
            # Nav2: send the final pose, heading along the last stretch of our path; Nav2 plans + MPPI drives
            d = wp[-1, :2] - wp[max(0, len(wp) - 5), :2]
            yaw = math.atan2(d[1], d[0]) if np.hypot(*d) > 1e-3 else self.pose[2]
            g = NavigateToPose.Goal()
            g.pose = PoseStamped(); g.pose.header.frame_id = "map"
            g.pose.header.stamp = self.get_clock().now().to_msg()
            g.pose.pose.position.x, g.pose.pose.position.y = float(wp[-1, 0]), float(wp[-1, 1])
            g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            if not self.ac.wait_for_server(timeout_sec=2.0):
                print("  Nav2 isn't running (no navigate_to_pose). Start it, or use --controller pp\n> ", end="", flush=True)
                self.active = False; return
            fut = self.ac.send_goal_async(g)
            fut.add_done_callback(self.on_accept)

        def on_accept(self, fut):
            gh = fut.result()
            if not gh.accepted:
                print("\n  Nav2 rejected the goal\n> ", end="", flush=True); self.finish(); return
            self.gh = gh
            gh.get_result_async().add_done_callback(self.on_result)

        def on_result(self, fut):
            status = fut.result().status          # 4 succeeded, 5 canceled, 6 aborted
            if status == 5:
                return
            where = f"({self.pose[0]:.1f}, {self.pose[1]:.1f})" if self.pose else ""
            print(f"\n  {'arrived' if status == 4 else f'Nav2 gave up (status {status})'} {where}. next?\n> ",
                  end="", flush=True)
            self.finish()

        def halt(self, quiet=False):
            if self.gh is not None:
                self.gh.cancel_goal_async(); self.gh = None
            self.pp = None
            self.cmd.publish(Twist())
            if self.active:
                self.finish()

        def finish(self):
            self.active, self.gh, self.pp = False, None, None
            if self.log and getattr(self, "res", None) is not None and getattr(self, "planner", None) is not None:
                self.planner.write_view(self.res, traj=np.array([r[1:3] for r in self.log]))   # add the driven route
            if self.log and self.log_dir:
                f = self.log_dir / time.strftime("run_%Y%m%d_%H%M%S.csv")
                with open(f, "w") as fh:
                    fh.write("t,x,y,yaw,v_cmd,w_cmd\n")
                    for r in self.log:
                        fh.write(",".join(f"{v:.4f}" for v in r) + "\n")
            self.log = []

        def tick(self):
            if not self.active:
                return
            if self.pose is not None:
                self.log.append((time.time() - self.t0, *self.pose, *self.last_cmd))
            if self.pp is None:                 # Nav2 drives; we only log
                return
            tw = Twist()
            if self.pose is None or time.time() - self.t_pose > a.pose_timeout:
                self.cmd.publish(tw); return     # stale pose: stand still
            v, w, done = self.pp.step(*self.pose)
            tw.linear.x, tw.angular.z = float(v), float(w)
            self.cmd.publish(tw)
            if done:
                self.cmd.publish(Twist()); self.finish()
                print(f"\n  arrived at ({self.pose[0]:.1f}, {self.pose[1]:.1f}). next?\n> ", end="", flush=True)

    # ---- live: plan on a fresh snapshot of semantic_mapper's map at every prompt
    def snapshot():
        from std_srvs.srv import Trigger
        cli = node.create_client(Trigger, "/semantic_map/snapshot")
        if not cli.wait_for_service(timeout_sec=3.0):
            print("  semantic_mapper isn't running (no /semantic_map/snapshot)")
            return None
        fut = cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, fut, timeout_sec=60.0)
        r = fut.result()
        if r is None or not r.success:
            print(f"  no snapshot: {r.message if r else 'timeout'} (drive around a bit first)")
            return None
        return r.message

    def nav2_reload(pl, folder):
        """live map -> control grid -> Nav2 map.pgm/yaml -> map_server load_map"""
        from car_semantic_map import control_grid as cg
        from nav2_map import write_nav2
        from nav2_msgs.srv import LoadMap
        names, probs = pl.m.classify()
        seen = pl.m.seen & ~np.isnan(probs).any(1)
        g = cg.from_points(pl.m.points[seen], probs[seen], names, load_ontology(Path(a.ontology)),
                           res=a.nav2_res, unknown=a.unknown)
        t = cg.cost_trav(g, unknown=a.unknown)
        out = Path(folder) / "nav2"
        write_nav2(t, g["origin"], g["res"], out)
        cli = node.create_client(LoadMap, "/map_server/load_map")
        if not cli.wait_for_service(timeout_sec=3.0):
            print("  Nav2's map_server isn't running: start Nav2 (blank map) or use --controller pp")
            return False
        req = LoadMap.Request(); req.map_url = str(out / "map.yaml")
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=10.0)
        ok = fut.result() is not None and fut.result().result == 0
        print(f"  Nav2 map updated ({t.shape[0]}x{t.shape[1]} cells of {a.nav2_res} m)" if ok else "  Nav2 map reload failed")
        return ok

    def refresh(old):
        t0 = time.time()
        folder = snapshot()
        if folder is None:
            return old
        pl = PromptPlanner(folder, "ai", a.cell, a.ontology, a.unknown, a.thresh, a.synonym,
                           a.standoff, a.min_trav, a.pick, a.weights, "ai")
        if old is not None:                               # keep "go back" / "back to start" / "the farthest one"
            pl.history, pl.last_target = old.history, old.last_target
        if a.controller == "nav2":
            nav2_reload(pl, folder)
        print(f"  live map: {len(pl.m.points)} voxels ({time.time() - t0:.1f} s)")
        return pl

    rclpy.init()
    node = Driver()
    q = queue.Queue(); threading.Thread(target=reader, args=(q,), daemon=True).start()
    print(f"controller: {'Nav2 (planner + controller from your launch, e.g. MPPI)' if a.controller == 'nav2' else 'pure pursuit (no Nav2)'}")
    print(f"waiting for {a.pose_topic} ...")
    try:
        while rclpy.ok() and node.pose is None:
            rclpy.spin_once(node, timeout_sec=0.1)
        print(f"robot at ({node.pose[0]:.1f}, {node.pose[1]:.1f}). {HELP}\n> ", end="", flush=True)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            try:
                cmd = q.get_nowait()
            except queue.Empty:
                continue
            if cmd in ("quit", "exit", "q"):
                break
            if cmd == "stop":
                node.halt(); print("  stopped\n> ", end="", flush=True); continue
            if a.live and cmd == "refresh":
                planner = refresh(planner); print("> ", end="", flush=True); continue
            if a.live and cmd not in ("list", "help", "?", "where"):
                planner = refresh(planner)
                if planner is None:
                    print("> ", end="", flush=True); continue
            if not cmd or handle_meta(cmd, planner, node.pose):
                print("> ", end="", flush=True); continue
            res, msg = planner.plan(cmd, node.pose[:2], node.pose[2])
            print("  " + msg)
            if res is None or res["path_length_m"] < 0.5:
                print("  already there\n> " if res else "> ", end="", flush=True); continue
            print(f"  our path {res['path_length_m']:.1f} m, mean traversability {res['mean_trav_on_path']:.2f}: driving "
                  f"(type stop or a new place)\n> ", end="", flush=True)
            html = planner.write_view(res, open_browser=a.open)
            if html:
                print(f"  3D view: {html}\n> ", end="", flush=True)
            node.res, node.planner = res, planner
            node.go(res)
    except KeyboardInterrupt:
        pass
    finally:
        node.halt(); node.destroy_node(); rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", nargs="?", help="scene / map folder (not needed with --live)")
    ap.add_argument("--live", action="store_true",
                    help="plan on semantic_mapper's map as it is now (snapshot at every prompt); drive around meanwhile")
    ap.add_argument("--nav2_res", type=float, default=0.2, help="--live: Nav2 map cell size (m)")
    ap.add_argument("--map", choices=["auto", "gt", "ai"], default="auto",
                    help="auto = class names -> Unity labels, any other text -> embedded map (zero-shot); "
                         "gt = labels only; ai = embedded map only")
    ap.add_argument("--cost", choices=["gt", "ai"], default=None,
                    help="which map decides where the robot can drive (default gt when loaded: perfect driving, "
                         "so you only test whether the AI finds the target)")
    ap.add_argument("--sim", action="store_true", help="no ROS: simulated robot")
    ap.add_argument("--controller", choices=["nav2", "pp"], default="nav2",
                    help="nav2: send the goal to Nav2 (launch it with controller:=mppi); pp: our pure pursuit, no Nav2")
    ap.add_argument("--start", type=float, nargs=2, default=[0.0, 0.0], help="--sim start x y (map frame)")
    ap.add_argument("--start_yaw", type=float, default=0.0, help="--sim start heading, deg")
    ap.add_argument("--cell", type=float, default=0.25)
    ap.add_argument("--pick", choices=["nearest", "largest"], default="nearest")
    ap.add_argument("--standoff", type=float, default=1.0)
    ap.add_argument("--min_trav", type=float, default=0.3)
    ap.add_argument("--unknown", type=float, default=0.5)
    ap.add_argument("--thresh", type=float, default=0.5, help="ai map: P(prompt wins) for a point to count")
    ap.add_argument("--synonym", type=float, default=0.85)
    ap.add_argument("--ontology", default=str(ONTOLOGY))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--pose_topic", default="/odom_unity")
    ap.add_argument("--cmd_vel_topic", default="/cmd_vel")
    ap.add_argument("--offset", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="pose frame -> map: x y yaw(rad)")
    ap.add_argument("--heading_offset_deg", type=float, default=0.0)
    ap.add_argument("--lookahead", type=float, default=0.8)
    ap.add_argument("--v_max", type=float, default=0.5)
    ap.add_argument("--w_max", type=float, default=1.0)
    ap.add_argument("--goal_tol", type=float, default=0.3)
    ap.add_argument("--rate", type=float, default=20.0)
    ap.add_argument("--no-open", dest="open", action="store_false",
                    help="don't open each prompt's 3D view (view.html) in the browser")
    ap.add_argument("--pose_timeout", type=float, default=1.0)
    a = ap.parse_args()
    if a.live:
        if a.sim:
            sys.exit("--live needs ROS (the map comes from semantic_mapper); --sim works on a saved scene")
        run_ros(None, a)
        return
    if not a.scene:
        sys.exit("give a scene / map folder, or --live")
    planner = PromptPlanner(a.scene, a.map, a.cell, a.ontology, a.unknown, a.thresh, a.synonym,
                            a.standoff, a.min_trav, a.pick, a.weights, a.cost)
    (run_sim if a.sim else run_ros)(planner, a)


if __name__ == "__main__":
    main()
