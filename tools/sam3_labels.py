#!/usr/bin/env python3
"""
SAM3 labels for a scene folder: one class-id png per view, for the labels baseline.
Runs in the SAM3 env (python 3.12, torch 2.7, `pip install -e /data/sam3`), NOT nico_clip. Only needs
numpy, pillow, torch and sam3, so it doesn't import anything else from this repo.

    conda activate /data/envs/sam3
    python tools/sam3_labels.py $L/scene                     # -> $L/scene/sam3_labels/000000.png ...
    # then, in nico_clip:
    python tools/scene_eval.py fuse-labels $L/scene --labels $L/scene/sam3_labels --name sam3_vote
    python tools/scene_eval.py compare $L/scene

Per view: the image goes through SAM3's backbone once, then every class's prompts (sam3_prompts.json,
written by live_to_scene.py; "trail . path . tracks" = three prompts) are run against it. A pixel's score
for a class is the best (mask probability x detection score) over that class's detections; the pixel
gets the best class if that score is >= --min-score, else 0 (unlabelled, not voted). --soft also saves
the per-class scores (float16 npz) for fusing soft scores later.

By default every class in the file competes (same as the live PE-B map, which also chooses among all
ontology classes). --only-present limits it to the classes in the scene's GT: faster but optimistic.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image


def find_checkpoint():
    for pat in ("/data/sam3_weights/*/sam3.pt", "/data/sam3_weights/sam3.pt"):
        hits = sorted(Path("/").glob(pat.lstrip("/")))
        if hits:
            return str(hits[0])
    return None


def present_classes(scene):
    ply = Path(scene) / "map.ply"
    if not ply.exists():
        return None
    with open(ply) as f:
        while f.readline().strip() != "end_header":
            pass
        lab = np.loadtxt(f, usecols=3, dtype=np.int64, ndmin=1)
    return set(np.unique(lab).tolist()) - {0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", help="scene folder (views/*_rgb.png + sam3_prompts.json)")
    ap.add_argument("--prompts", default=None, help="default <scene>/sam3_prompts.json")
    ap.add_argument("--checkpoint", default=None, help="sam3.pt (default: /data/sam3_weights/*/sam3.pt)")
    ap.add_argument("--out", default=None, help="default <scene>/sam3_labels")
    ap.add_argument("--min-score", type=float, default=0.3, help="below this a pixel stays unlabelled (0)")
    ap.add_argument("--detect", type=float, default=0.3, help="SAM3 detection confidence threshold")
    ap.add_argument("--only-present", action="store_true", help="only classes in the GT (optimistic)")
    ap.add_argument("--soft", action="store_true", help="also save per-class scores (<view>_scores.npz)")
    ap.add_argument("--max-views", type=int, default=None)
    a = ap.parse_args()

    import torch
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    scene = Path(a.scene)
    prompts = json.load(open(a.prompts or scene / "sam3_prompts.json"))
    classes = {int(k): [t.strip() for p in v for t in p.split(" . ") if t.strip()] for k, v in prompts.items()}
    if a.only_present:
        keep = present_classes(scene)
        if keep:
            classes = {k: v for k, v in classes.items() if k in keep}
    ids = sorted(classes)
    if max(ids) > 255:
        sys.exit("class ids > 255 don't fit the label png")
    views = sorted((scene / "views").glob("*_rgb.png"))[:a.max_views]
    if not views:
        sys.exit(f"no views in {scene / 'views'}")
    out = Path(a.out) if a.out else scene / "sam3_labels"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = a.checkpoint or find_checkpoint()
    print(f"{len(views)} views, {len(ids)} classes ({sum(len(v) for v in classes.values())} prompts), "
          f"checkpoint {ckpt or 'Hugging Face download'}")

    model = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=ckpt is None)
    proc = Sam3Processor(model, confidence_threshold=a.detect)
    t0 = time.time()
    hist = np.zeros(256, np.int64)
    for n, vp in enumerate(views):
        img = Image.open(vp).convert("RGB")
        W, H = img.size
        score = np.zeros((len(ids), H, W), np.float32)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            state = proc.set_image(img)
            for ci, cid in enumerate(ids):
                for text in classes[cid]:
                    proc.reset_all_prompts(state)
                    state = proc.set_text_prompt(prompt=text, state=state)
                    m, s = state.get("masks_logits"), state.get("scores")
                    if m is None or len(s) == 0:
                        continue
                    p = (m[:, 0].float() * s.float()[:, None, None]).amax(0).cpu().numpy()
                    score[ci] = np.maximum(score[ci], p)
        best = score.argmax(0)
        lab = np.where(score.max(0) >= a.min_score, np.asarray(ids)[best], 0).astype(np.uint8)
        name = vp.name.replace("_rgb.png", "")
        Image.fromarray(lab).save(out / f"{name}.png")
        if a.soft:
            np.savez_compressed(out / f"{name}_scores.npz", scores=score.astype(np.float16), class_ids=np.array(ids))
        hist += np.bincount(lab.ravel(), minlength=256)
        dt = (time.time() - t0) / (n + 1)
        print(f"{name}: {(lab > 0).mean():.0%} labelled  ({dt:.1f} s/view, ~{dt * (len(views) - n - 1) / 60:.0f} min left)")
    names = {}
    pf = scene / "scene.json"
    if pf.exists():
        names = {int(k): v for k, v in json.load(open(pf))["classes"].items()}
    tot = hist.sum()
    top = sorted(((c, n) for c, n in enumerate(hist) if n), key=lambda x: -x[1])[:10]
    print("pixels per class:", ", ".join(f"{names.get(c, c)} {n / tot:.0%}" for c, n in top))
    print(f"\nsaved {len(views)} label pngs in {out}\nnext (nico_clip): python tools/scene_eval.py fuse-labels {scene} "
          f"--labels {out} --name sam3_vote && python tools/scene_eval.py compare {scene}")


if __name__ == "__main__":
    main()
