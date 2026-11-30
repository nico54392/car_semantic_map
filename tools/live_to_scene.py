#!/usr/bin/env python3
"""
Turn a live map recorded WITH Unity ground truth into a scene folder, so the usual scoring works on it:

    L=$(ls -td ~/nico_ws/scenes/live_* | head -1)
    python tools/live_to_scene.py $L                       # -> $L/scene/ + preds/live_pe-b.npz
    python tools/scene_eval.py compare $L/scene            # live map vs ground truth (+ majority baseline)

Needs the run to have been recorded with labels: GTLabels on the Unity camera (drag it into RGBDPublisher's
Labels field) and the mapper started with -p labels_topic:=/camera/labels/image_raw.

What it writes in $L/scene/:
  scene.json, views/NNNNNN_{rgb.png,depth.bin,label.png,.json}   one view per recorded keyframe
  map.ply                the LIVE map's own voxels, each with its ground-truth class (vote of the label pixels)
  preds/live_<bb>.npz    the live map's prediction for each of those voxels (its fused PE-B features vs the
                         class prompts of config/ontology.json): what the robot actually knows
  sam3_prompts.json      class id -> prompts, for the labels baseline

Labels baseline (stage 01's third "Done when"): run SAM3 on views/*_rgb.png with sam3_prompts.json, write one
label png per view (class id per pixel, same name as the view: 000000.png), then
    python tools/scene_eval.py fuse-labels $L/scene --labels <that dir> --name sam3_vote
    python tools/scene_eval.py compare $L/scene
and the table has live_pe-b vs sam3_vote vs baseline_majority on the same voxels.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from car_semantic_map.online_map import OnlineEmbeddingMap      # noqa: E402

ONTOLOGY = ROOT / "config" / "ontology.json"


def voxel_keys(p, voxel):
    k = np.floor(np.asarray(p, float) / voxel).astype(np.int64)
    return (k[:, 0] + 2 ** 20) * 2 ** 42 + (k[:, 1] + 2 ** 20) * 2 ** 21 + (k[:, 2] + 2 ** 20)


def load_classes(folder, kfs):
    f = Path(folder) / "gt_classes.json"
    if f.exists():
        c = json.loads(f.read_text())
    else:
        c = next((json.loads(str(k["classes"])) for k in kfs if "classes" in k), None)
    if not c:
        sys.exit("no class names: neither gt_classes.json nor classes in the keyframes (was /camera/labels/classes "
                 "published? GTLabels must be set on RGBDPublisher)")
    c = {int(k): v for k, v in c.items()}
    c.setdefault(0, "void")
    return c


def write_views(out, kfs):
    from PIL import Image
    vd = out / "views"; vd.mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(kfs):
        stem = vd / f"{i:06d}"
        H, W = k["depth"].shape
        Image.fromarray(k["rgb"]).save(f"{stem}_rgb.png")
        k["depth"].astype("<f4").tofile(f"{stem}_depth.bin")
        lab = k["labels"]
        if lab.max() > 255:
            print(f"warning: view {i} has class ids > 255, clipped in the png")
        Image.fromarray(np.clip(lab, 0, 255).astype(np.uint8)).save(f"{stem}_label.png")
        K, T = k["K"], k["T_world_cam"]
        json.dump({"width": W, "height": H, "fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]),
                   "cy": float(K[1, 2]), "T_world_cam": [float(x) for x in np.asarray(T).reshape(-1)]},
                  open(f"{stem}.json", "w"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="live map folder (keyframes/ recorded with labels)")
    ap.add_argument("--map", default=None, help="embedded_map.npz to score (default: <folder>/embedded_map.npz; "
                    "a rebuild works too: <folder>/rebuild/d20_s2_v0.1/embedded_map.npz)")
    ap.add_argument("--ontology", default=str(ONTOLOGY))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--no-pred", dest="pred", action="store_false", help="only write the scene (no PE-B needed)")
    a = ap.parse_args()

    folder = Path(a.folder)
    files = sorted((folder / "keyframes").glob("kf_*.npz"))
    kfs = [dict(np.load(f)) for f in files]
    kfs = [k for k in kfs if "labels" in k]
    if not kfs:
        sys.exit(f"no keyframes with labels in {folder / 'keyframes'}: record with GTLabels + "
                 "-p labels_topic:=/camera/labels/image_raw")
    if len(kfs) < len(files):
        print(f"note: {len(files) - len(kfs)} keyframes without labels skipped")
    classes = load_classes(folder, kfs)
    mp = Path(a.map) if a.map else folder / "embedded_map.npz"
    if not mp.exists():
        sys.exit(f"{mp} not found: save the map (ros2 service call /semantic_map/save ...) or pass --map")
    d = np.load(mp)
    pts, voxel = d["points"].astype(np.float64), float(d["voxel"]) if "voxel" in d else 0.1
    backbone = str(d["backbone"]) if "backbone" in d else "pe-b"

    # ground truth per live voxel: vote of the label pixels that fall in the same voxel. Rebuilt from the
    # keyframes with the same voxel size (and no depth cut, so every live voxel is covered)
    g = OnlineEmbeddingMap(None, backbone=backbone, voxel=voxel, max_depth=1e9, min_depth=0.0, stride=1)
    n_lab = int(max(k["labels"].max() for k in kfs)) + 1
    for k in kfs:
        g.insert(None, k["depth"], k["K"], k["T_world_cam"], features=np.zeros((1, 1, 1), np.float32),
                 labels=k["labels"].astype(np.int64), n_labels=max(n_lab, 2))
    gkeys = voxel_keys(g.points, voxel)
    row = dict(zip(gkeys.tolist(), range(len(gkeys))))
    gl = g.gt_labels()
    idx = np.array([row.get(k, -1) for k in voxel_keys(pts, voxel).tolist()])
    gt = np.where(idx >= 0, gl[np.maximum(idx, 0)], 0)
    if "gt_labels" in d and len(d["gt_labels"]) == len(pts):
        gt = d["gt_labels"].astype(np.int64)                   # the mapper kept the votes itself
    found = (idx >= 0).mean()
    print(f"{len(kfs)} labelled keyframes, {len(pts)} live voxels ({voxel} m), GT found for {found:.0%}")
    names = {classes.get(int(c), str(c)): int(n) for c, n in zip(*np.unique(gt, return_counts=True))}
    print("GT voxels per class:", dict(sorted(names.items(), key=lambda kv: -kv[1])))

    # one scene per set of voxels: rebuilds that only change the fusion (weight / max_weight) share the voxels
    # of the scene already there and just add a prediction row; a rebuild with other voxels gets its own scene
    tag = mp.parent.name if mp.parent.parent.name == "rebuild" else ""
    out = folder / "scene"
    if (out / "map.ply").exists():
        from car_semantic_map.scene_io import read_ply_ascii
        old_pts, _ = read_ply_ascii(out / "map.ply")
        same = len(old_pts) == len(pts) and np.abs(old_pts - pts).max() < voxel   # same voxels, same order
        if not same and tag:
            out = mp.parent / "scene"
            print(f"other voxels than {folder / 'scene'}: writing a separate scene in {out}")
    out.mkdir(exist_ok=True)
    json.dump({"classes": {str(k): v for k, v in sorted(classes.items())},
               "world_frame": "ROS FLU (x forward, y left, z up), meters; unity (x,y,z) -> (z,-x,y)",
               "camera_frame": "OpenCV (x right, y down, z forward)",
               "depth": "float32 z-depth in meters, row-major from top-left, 0 = no hit",
               "label": "class id in R channel", "source": "unity live map (tools/live_to_scene.py)"},
              open(out / "scene.json", "w"), indent=2)
    with open(out / "map.ply", "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\n"
                "property float z\nproperty int label\nend_header\n")
        np.savetxt(f, np.column_stack([pts, gt]), fmt="%.4f %.4f %.4f %d")
    write_views(out, kfs)
    onto = {c["name"]: c for c in json.load(open(a.ontology))["classes"]}
    ids = [c for c in sorted(classes) if c != 0]
    json.dump({str(c): onto.get(classes[c], {}).get("prompts", [classes[c]]) for c in ids},
              open(out / "sam3_prompts.json", "w"), indent=2)
    print(f"scene: {out} ({len(kfs)} views)")

    if a.pred:
        import torch
        from car_semantic_map.clip_features import make_extractor
        from car_semantic_map.feature_fusion import classify
        sys.path.insert(0, str(ROOT / "tools"))
        from scene_eval import scene_prompts
        from car_semantic_map.evaluate import load_ontology
        ids, prompts = scene_prompts(classes, load_ontology(a.ontology))
        ex = make_extractor(backbone, a.weights)
        with torch.inference_mode():
            Q, owner = ex.class_features(prompts)
            feat = torch.from_numpy(d["feat"].astype(np.float32))
            feat = feat / feat.norm(dim=1, keepdim=True).clamp_min(1e-8)
            pred, prob = classify(feat, torch.as_tensor(Q).float(), owner, ids, d["count"] if "count" in d else None)
        (out / "preds").mkdir(exist_ok=True)
        name = f"live_{backbone}" + (f"_{tag}" if tag else "")
        np.savez_compressed(out / "preds" / f"{name}.npz", pred=pred, prob=prob.astype(np.float16),
                            class_ids=np.array(ids))
        acc = (pred[gt != 0] == gt[gt != 0]).mean() if (gt != 0).any() else float("nan")
        print(f"saved {out / 'preds' / (name + '.npz')} (quick check: voxel accuracy {acc:.2f} on labelled voxels)")
    print(f"\nnext: python tools/scene_eval.py compare {out}")


if __name__ == "__main__":
    main()
