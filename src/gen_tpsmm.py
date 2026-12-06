"""G1: animate every portrait with TPSMM, driven by the reference video.

Reuses the upstream demo functions (load_checkpoints, make_animation) unchanged;
only the loop over 50 portraits, device selection and audio muxing are added here.

    .venvs/tpsmm/bin/python src/gen_tpsmm.py [--only P001 P002] [--device cpu]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import imageio
import numpy as np
import torch
from skimage import img_as_ubyte
from skimage.transform import resize

from common import ROOT, enable_mps_type_shim, git_commit, load_config, mux_audio, p, pick_device, portraits, video_name, write_json

TPSMM_DIR = ROOT / "third_party" / "TPSMM"
sys.path.insert(0, str(TPSMM_DIR))
import demo as tpsmm  # noqa: E402  (upstream demo.py)


def read_driving(path: Path, t0: float, t1: float, shape):
    reader = imageio.get_reader(str(path))
    fps = reader.get_meta_data()["fps"]
    frames = []
    try:
        for i, im in enumerate(reader):
            t = i / fps
            if t0 - 1e-6 <= t < t1 - 1e-6:
                frames.append(im)
    except RuntimeError:
        pass
    reader.close()
    # identical preprocessing to upstream demo.py
    return fps, [resize(f, shape)[..., :3] for f in frames]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="portrait ids, e.g. P001 P017")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="override output dir")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    g = cfg["generators"]["G1"]
    t0, t1 = cfg["data"]["interval"]
    out_dir = p(args.out) if args.out else p(cfg["output"]["videos_dir"])
    log_dir = p(cfg["output"]["work_dir"]) / "G1"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    if str(device) == "mps":
        enable_mps_type_shim()
    shape = tuple(g["img_shape"])
    fps, driving = read_driving(p(cfg["data"]["reference_video"]), t0, t1, shape)
    inpainting, kp_detector, dense_motion, avd = tpsmm.load_checkpoints(
        config_path=str(p(g["config"])), checkpoint_path=str(p(g["checkpoint"])), device=device
    )
    print(f"TPSMM on {device}; driving frames: {len(driving)} @ {fps} fps")

    records = []
    for src in portraits(cfg, args.only):
        name = video_name("G1", src)
        dst = out_dir / name
        if dst.exists() and not args.overwrite:
            print("skip", name)
            continue
        t = time.time()
        source = resize(imageio.imread(src), shape)[..., :3]
        preds = tpsmm.make_animation(
            source, driving, inpainting, kp_detector, dense_motion, avd, device=device, mode=g["mode"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            silent = Path(tmp) / "silent.mp4"
            # same writer as upstream demo.py (imageio-ffmpeg, libx264 defaults)
            imageio.mimsave(str(silent), [img_as_ubyte(np.clip(f, 0, 1)) for f in preds], fps=fps)
            mux_audio(silent, p(cfg["data"]["reference_audio"]), dst, duration=t1 - t0)
        rec = {"video": name, "portrait": src.name, "frames": len(preds), "fps": fps,
               "seconds": round(time.time() - t, 2), "device": str(device)}
        records.append(rec)
        print(rec)

    write_json(log_dir / f"run_{int(time.time())}.json", {
        "generator": g, "code_commit": git_commit(TPSMM_DIR), "torch": torch.__version__,
        "device": str(device), "interval": [t0, t1], "videos": records,
    })


if __name__ == "__main__":
    main()
