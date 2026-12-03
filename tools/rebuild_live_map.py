#!/usr/bin/env python3
"""
Rebuild a live map offline from the keyframes semantic_mapper recorded (<live folder>/keyframes/kf_*.npz),
with other settings, and compare them. No ROS, no Unity: just the GPU.

PE-B runs once per keyframe; every combination of settings reuses those features, so a sweep is cheap.

    L=$(ls -td ~/nico_ws/scenes/live_* | head -1)
    python tools/rebuild_live_map.py $L                                   # depth report per keyframe + one map
    python tools/rebuild_live_map.py $L --max_depth 10 20 30 --stride 4 2 1
    python tools/rebuild_live_map.py $L --max_depth 20 --prompt tree      # also: how many points match "tree"
    python tools/rebuild_live_map.py $L --weight pixel view view_depth --max_weight 0 20   # how views are fused

Compare mapping code versions on the same keyframes (see BLOCK_MAP.md, "Comparing mapping versions"):
    python tools/rebuild_live_map.py $L --config config/live/live.yaml --out /tmp/cmp/new
    python tools/rebuild_live_map.py $L --config config/live/live.yaml --out /tmp/cmp/old --code /tmp/old_tree
  --config: map settings from the live yaml (semantic_mapper's), --code: use the car_semantic_map package of another
  checkout (e.g. a git worktree of an older commit), --out: where the maps go instead of <live folder>/rebuild.

Each setting is written to <live folder>/rebuild/d<max_depth>_s<stride>_v<voxel>[_<weight>][_f<max_weight>]/embedded_map.npz, a folder that
unity_grid.py --source ai and prompt_drive.py --map ai take like any live map. compare.png = top-down views
side by side (true colour) with the keyframe track.
"""
import argparse, itertools, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
# car_semantic_map is imported in main(), after --code says which checkout it comes from
MAPPER_DEFAULTS = {"edge": 0.05, "occupancy": True}    # semantic_mapper.py defaults that differ from the map class's


def depth_report(depth, dmin, dmax):
    d = np.asarray(depth, float)
    nohit = ~np.isfinite(d) | (d <= 0)
    far = ~nohit & (d >= dmax)
    used = ~nohit & (d > dmin) & ~far
    return used.mean(), far.mean(), nohit.mean(), (np.median(d[used]) if used.any() else np.nan), \
        (np.percentile(d[~nohit], 95) if (~nohit).any() else np.nan)


def load_keyframes(folder):
    files = sorted((Path(folder) / "keyframes").glob("kf_*.npz"))
    if not files:
        sys.exit(f"no keyframes in {Path(folder) / 'keyframes'}: run semantic_mapper with record:=true (default)")
    return [dict(np.load(f)) for f in files]


def coverage(points, cell=0.5):
    """xy area with at least one point (m^2), and the xy extent"""
    if len(points) == 0:
        return 0.0, (0.0, 0.0)
    ij = np.floor(points[:, :2] / cell).astype(np.int64)
    area = len(np.unique(ij[:, 0] * 10 ** 7 + ij[:, 1])) * cell * cell
    ext = points[:, :2].max(0) - points[:, :2].min(0)
    return area, tuple(ext)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="live map folder (has keyframes/)")
    ap.add_argument("--max_depth", type=float, nargs="+", default=None, help="default 20 (or --config's)")
    ap.add_argument("--stride", type=int, nargs="+", default=None, help="default 2 (or --config's)")
    ap.add_argument("--voxel", type=float, nargs="+", default=None, help="default 0.1 (or --config's)")
    ap.add_argument("--min_depth", type=float, default=0.2)
    ap.add_argument("--weight", nargs="+", default=None, choices=["pixel", "view", "view_depth"])
    ap.add_argument("--max_weight", type=float, nargs="+", default=None, help="forgetting cap, 0 = off")
    ap.add_argument("--config", default=None, help="live yaml (config/live/live.yaml): the mapper's map settings")
    ap.add_argument("--code", default=None, help="repo checkout whose car_semantic_map to use (old version)")
    ap.add_argument("--out", default=None, help="output folder (default <live folder>/rebuild)")
    ap.add_argument("--backbone", default="pe-b")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--prompt", default=None, help="also report how many points score >= --threshold")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--no-save", dest="save", action="store_false")
    a = ap.parse_args()
    code = Path(a.code).expanduser().resolve() if a.code else ROOT
    sys.path.insert(0, str(code))
    from car_semantic_map.online_map import OnlineEmbeddingMap, to_np
    import car_semantic_map.online_map as om
    print(f"map code: {om.__file__}")
    import inspect
    accepted = set(inspect.signature(OnlineEmbeddingMap.__init__).parameters)
    extra = {}
    if a.config:
        import yaml
        cfg = yaml.safe_load(open(a.config))["semantic_mapper"]["ros__parameters"]
        extra = {k: v for k, v in dict(MAPPER_DEFAULTS, **cfg).items() if k in accepted}
        for k in ("max_depth", "stride", "voxel", "weight", "max_weight"):
            if getattr(a, k) is None and k in extra:
                setattr(a, k, [extra[k]])
        extra = {k: v for k, v in extra.items() if k not in ("max_depth", "stride", "voxel", "weight", "max_weight")}
        print(f"settings from {a.config}: " + ", ".join(f"{k} {v}" for k, v in extra.items()))
    for k, d in (("max_depth", [20.0]), ("stride", [2]), ("voxel", [0.1]), ("weight", ["pixel"]), ("max_weight", [0.0])):
        if getattr(a, k) is None:
            setattr(a, k, d)
    out_root = Path(a.out).expanduser() if a.out else Path(a.folder) / "rebuild"

    kfs = load_keyframes(a.folder)
    H, W = kfs[0]["depth"].shape
    fx = float(kfs[0]["K"][0, 0])
    print(f"{len(kfs)} keyframes, {W}x{H}, fx {fx:.0f} px")
    print("\ndepth per keyframe (with the largest --max_depth):")
    print(f"{'kf':>4} {'used':>5} {'>max':>5} {'nohit':>6} {'median':>7} {'p95 hit':>8}   cam xy")
    rows = []
    for i, k in enumerate(kfs):
        u, f, nh, med, p95 = depth_report(k["depth"], a.min_depth, max(a.max_depth))
        rows.append((u, f, nh, med, p95))
        t = k["T_world_cam"][:3, 3]
        print(f"{i:>4} {u:>5.0%} {f:>5.0%} {nh:>6.0%} {med:>6.1f}m {p95:>7.1f}m   ({t[0]:.1f}, {t[1]:.1f})")
    r = np.array(rows, float)
    print(f"mean {r[:, 0].mean():>5.0%} {r[:, 1].mean():>5.0%} {r[:, 2].mean():>6.0%} "
          f"{np.nanmedian(r[:, 3]):>6.1f}m {np.nanmedian(r[:, 4]):>7.1f}m")
    if r[:, 2].mean() > 0.4:
        print("  -> lots of 'no hit': in Unity the depth rays hit only colliders, and stop at RGBDPublisher.maxDistance. "
              "Check that buildings/trees have colliders and raise maxDistance")
    if r[:, 1].mean() > 0.2:
        print("  -> a big share is beyond max_depth: raise it (Unity depth is exact; a real D435i is noisy past ~6 m)")
    track = np.array([k["T_world_cam"][:3, 3] for k in kfs])
    print(f"track: {len(track)} keyframes over {np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1).sum():.1f} m, "
          f"spread {np.ptp(track[:, 0]):.1f} x {np.ptp(track[:, 1]):.1f} m")

    from car_semantic_map.clip_features import make_extractor
    import torch
    print(f"\nloading {a.backbone} ...")
    ex = make_extractor(a.backbone, a.weights)
    t0 = time.time()
    with torch.inference_mode():
        feats = [to_np(ex.image_features(k["rgb"])) for k in kfs]
    print(f"features: {time.time() - t0:.1f} s for {len(kfs)} keyframes")

    results = []
    for md, st, vx, wt, mw in itertools.product(a.max_depth, a.stride, a.voxel, a.weight, a.max_weight):
        m = OnlineEmbeddingMap(ex, backbone=a.backbone, voxel=vx, max_depth=md, min_depth=a.min_depth, stride=st,
                               weight=wt, max_weight=mw, **extra)
        for k, f in zip(kfs, feats):
            m.insert(k["rgb"], k["depth"], k["K"], k["T_world_cam"], features=f)
        pts = m.points
        area, ext = coverage(pts)
        dist = np.linalg.norm(pts[:, :2][:, None] - track[None, :, :2], axis=2).min(1) if len(pts) else np.zeros(0)
        tag = f"d{md:g}_s{st}_v{vx:g}" + ("" if wt == "pixel" else f"_{wt}") + (f"_f{mw:g}" if mw > 0 else "")
        line = (f"{tag:>26}: {m.n:>7} voxels, covers {area:>6.0f} m2, extent {ext[0]:.0f} x {ext[1]:.0f} m, "
                f"farthest point {dist.max() if len(dist) else 0:.1f} m from the track")
        if a.prompt:
            sc, dropped = m.score(a.prompt, "prob")
            line += f' | "{a.prompt}": {(sc >= a.threshold).sum()} pts >= {a.threshold:g} (max {sc.max():.2f})'
        print(line)
        if a.save:
            out = m.save(out_root / tag)
            print(f"{'':>18}saved {out}")
        results.append((tag, pts, m.colors))

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        n = len(results)
        fig, axs = plt.subplots(1, n, figsize=(5.5 * n, 5.5), squeeze=False)
        allp = np.concatenate([p for _, p, _ in results if len(p)] + [track])
        lo, hi = allp[:, :2].min(0) - 1, allp[:, :2].max(0) + 1
        for ax, (tag, p, c) in zip(axs[0], results):
            o = np.argsort(p[:, 2])                         # draw high points last (tops of things on top)
            ax.scatter(-p[o, 1], p[o, 0], c=c[o] / 255.0, s=1, linewidths=0)
            ax.plot(-track[:, 1], track[:, 0], "c.-", lw=1, ms=4)
            ax.set_xlim(-hi[1], -lo[1]); ax.set_ylim(lo[0], hi[0]); ax.set_aspect("equal")
            ax.set_facecolor("0.15"); ax.set_title(f"{tag}: {len(p)} voxels")
        fig.suptitle("top-down (right = -y, up = x), cyan = keyframe track")
        fig.tight_layout()
        out = out_root / "compare.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=110)
        print("\ncompare:", out)
    except Exception as e:
        print("(no compare.png:", e, ")")


if __name__ == "__main__":
    main()
