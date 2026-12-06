"""GenConViT inference over a folder of videos (inference only, official HF weights).

Uses upstream model/pred_func.py unchanged:
15 frames uniformly sampled (np.linspace) -> face_recognition (HOG) crops 224x224
-> ImageNet normalisation -> GenConViT with BOTH branches (net='genconvit':
ED autoencoder + VAE, outputs concatenated) -> sigmoid -> mean over all rows
-> upstream max_prediction_value(): label = argmax (index 0 = FAKE, 1 = REAL),
   score = mean P0 if FAKE else 1 - mean P1   (high score = fake).
Environment adaptations (no change to the model or decision rule):
  * decord has no macOS arm64 wheel -> frames are read with OpenCV at the same indices;
  * device can be mps/cpu; timm ImageNet init is skipped (pretrained=False) because the
    checkpoint is then loaded with strict=True and overwrites every parameter;
  * the VAE branch samples eps ~ N(0, I) even in eval mode (reparameterize), so the
    RNG is re-seeded (seed 0) before every video to make runs reproducible;
  * when no face is found upstream silently returns (FAKE, 0.5); here it is recorded
    as a detection failure ("face not found") instead.

    .venvs/genconvit/bin/python src/detect_genconvit.py --videos outputs/videos --out results/raw/genconvit
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
import types
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, git_commit, git_dirty, load_config, p, pick_device, write_json  # noqa: E402

GCV_DIR = ROOT / "third_party" / "GenConViT"


def extract_frames_cv2(video_file, num_frames=15):
    """Same frame indices as upstream decord version: np.linspace(0, N-1, num_frames)."""
    cap = cv2.VideoCapture(str(video_file))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))  # decord returns RGB
    cap.release()
    total = len(frames)
    idx = np.arange(total).astype(int) if num_frames == -1 else np.linspace(0, total - 1, num_frames, dtype=int)
    return np.stack([frames[i] for i in idx])


def load(device: str, net: str):
    os.chdir(GCV_DIR)  # upstream loads weight/<name>.pth relative to cwd
    sys.path.insert(0, str(GCV_DIR))
    sys.modules.setdefault("decord", types.SimpleNamespace(VideoReader=None, cpu=None))
    import timm

    _orig = timm.create_model
    timm.create_model = lambda *a, **k: _orig(*a, **{**k, "pretrained": False})
    import model.genconvit_ed as ged
    import model.genconvit_vae as gvae

    gvae.create_model = timm.create_model
    import model.pred_func as pf
    from model.config import load_config as gcv_config

    pf.device = device
    pf.extract_frames = extract_frames_cv2
    ed = "genconvit_ed_inference" if net in ("genconvit", "ed") else None
    vae = "genconvit_vae_inference" if net in ("genconvit", "vae") else None
    model = pf.load_genconvit(gcv_config(), net, ed, vae, False)
    return pf, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="outputs/videos")
    ap.add_argument("--out", default="results/raw/genconvit")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    exp = load_config()["detectors"]["genconvit"]
    videos_dir, out_dir = p(args.videos), p(args.out)
    device = str(pick_device(args.device))
    net, num_frames = exp["net"], exp["num_frames"]
    pf, model = load(device, net)

    files = sorted(videos_dir.glob("*.mp4"))
    if args.only:
        files = [f for f in files if f.name in args.only]
    print(f"GenConViT ({net}) on {device}, {len(files)} videos, {num_frames} frames")

    for vf in files:
        dst = out_dir / (vf.stem + ".json")
        if dst.exists() and not args.overwrite:
            continue
        t = time.time()
        rec = {"video": vf.name, "detector": "GenConViT", "net": net}
        try:
            frames = pf.extract_frames(str(vf), num_frames)
            faces, count = pf.face_rec(frames)
            rec["n_frames_sampled"], rec["n_faces"] = int(len(frames)), int(count)
            if count == 0:
                raise RuntimeError("face not found (face_recognition HOG found no face in sampled frames)")
            df = pf.preprocess_frame(faces)
            torch.manual_seed(args.seed)  # VAE branch is stochastic (reparameterize uses randn)
            with torch.no_grad():
                probs = torch.sigmoid(model(df).squeeze())
            y, y_val = pf.max_prediction_value(probs)  # exactly what upstream pred_vid() returns
            pr = probs.reshape(-1, 2).cpu().numpy()
            rec.update({
                "status": "ok",
                "score": float(y_val),
                "label": pf.real_or_fake(y).lower(),
                "mean_p_fake": float(pr[:, 0].mean()),  # index 0 = FAKE
                "mean_p_real": float(pr[:, 1].mean()),
            })
            if net == "genconvit":  # rows [0:count] = ED branch, [count:2count] = VAE branch
                for name, part in (("ed", pr[:count]), ("vae", pr[count:])):
                    m = part.mean(0)
                    rec[f"{name}_mean_p_fake"], rec[f"{name}_mean_p_real"] = float(m[0]), float(m[1])
                    rec[f"{name}_label"] = "fake" if m[0] > m[1] else "real"
            rec["frame_p_fake"] = pr[:, 0].tolist()
        except Exception as e:
            rec.update({"status": f"error: {e}", "traceback": traceback.format_exc(limit=3)})
        rec["seconds"] = round(time.time() - t, 2)
        rec["device"] = device
        write_json(dst, rec)
        print(vf.name, rec.get("status"), rec.get("score"), rec.get("label"), f'{rec["seconds"]}s')

    write_json(out_dir / "_run_info.json", {
        "detector": "GenConViT", "code_commit": git_commit(GCV_DIR), "code_patched": git_dirty(GCV_DIR),
        "weights": exp["weights"], "net": net, "branches": ["ED (autoencoder)", "VAE"] if net == "genconvit" else [net],
        "num_frames": num_frames, "seed": args.seed, "fp16": exp["fp16"], "face_detector": "face_recognition (dlib HOG, upsample=0)",
        "aggregation": exp["score"], "rule": exp["rule"], "device": device, "torch": torch.__version__,
    })


if __name__ == "__main__":
    main()
