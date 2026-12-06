"""G2: animate every portrait with SadTalker, driven by the reference audio.

Mirrors upstream inference.py::main() step by step (crop + 3DMM extraction ->
audio2coeff -> facerender), but builds the three models once for all portraits
and fixes the random seed (SadTalker samples eye blinks randomly).

    .venvs/sadtalker/bin/python src/gen_sadtalker.py [--only P001] [--device cpu]
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common import ROOT, enable_mps_type_shim, git_commit, git_dirty, load_config, p, pick_device, portraits, video_name, write_json

SADTALKER_DIR = ROOT / "third_party" / "SadTalker"


def cut_audio(src: Path, t0: float, t1: float, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
                    "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-ac", "1", "-ar", "16000", str(dst)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    g = cfg["generators"]["G2"]
    t0, t1 = cfg["data"]["interval"]
    out_dir = p(args.out) if args.out else p(cfg["output"]["videos_dir"])
    work = p(cfg["output"]["work_dir"]) / "G2"
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    device = str(pick_device(args.device))
    if str(device) == "mps":
        enable_mps_type_shim()

    # SadTalker resolves configs and face-detector weights relative to its repo root
    os.chdir(SADTALKER_DIR)
    sys.path.insert(0, str(SADTALKER_DIR))
    from src.facerender.animate import AnimateFromCoeff
    from src.generate_batch import get_data
    from src.generate_facerender_batch import get_facerender_data
    from src.test_audio2coeff import Audio2Coeff
    from src.utils.init_path import init_path
    from src.utils.preprocess import CropAndExtract

    paths = init_path(str(p(g["checkpoint_dir"])), str(SADTALKER_DIR / "src" / "config"),
                      g["size"], False, g["preprocess"])
    preprocess_model = CropAndExtract(paths, device)
    audio_to_coeff = Audio2Coeff(paths, device)
    animate_from_coeff = AnimateFromCoeff(paths, device)
    print(f"SadTalker on {device}")

    audio = work / "reference_interval.wav"
    cut_audio(p(cfg["data"]["reference_audio"]), t0, t1, audio)

    records = []
    for src in portraits(cfg, args.only):
        name = video_name("G2", src)
        dst = out_dir / name
        if dst.exists() and not args.overwrite:
            print("skip", name)
            continue
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        t = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            save_dir = os.path.join(tmp, src.stem)
            first_frame_dir = os.path.join(save_dir, "first_frame_dir")
            os.makedirs(first_frame_dir, exist_ok=True)
            first_coeff_path, crop_pic_path, crop_info = preprocess_model.generate(
                str(src), first_frame_dir, g["preprocess"], source_image_flag=True, pic_size=g["size"])
            if first_coeff_path is None:
                records.append({"video": name, "portrait": src.name, "status": "error: no face / 3DMM failed"})
                print(records[-1])
                continue
            batch = get_data(first_coeff_path, str(audio), device, None, still=g["still"])
            coeff_path = audio_to_coeff.generate(batch, save_dir, g["pose_style"], None)
            data = get_facerender_data(coeff_path, crop_pic_path, first_coeff_path, str(audio), g["batch_size"],
                                       None, None, None, expression_scale=g["expression_scale"],
                                       still_mode=g["still"], preprocess=g["preprocess"], size=g["size"])
            result = animate_from_coeff.generate(data, save_dir, str(src), crop_info, enhancer=g["enhancer"],
                                                 background_enhancer=None, preprocess=g["preprocess"],
                                                 img_size=g["size"])
            shutil.move(result, dst)
        rec = {"video": name, "portrait": src.name, "status": "ok",
               "seconds": round(time.time() - t, 2), "device": device, "seed": args.seed}
        records.append(rec)
        print(rec)

    write_json(work / f"run_{int(time.time())}.json", {
        "generator": g, "code_commit": git_commit(SADTALKER_DIR), "code_patched": git_dirty(SADTALKER_DIR),
        "torch": torch.__version__, "device": device, "interval": [t0, t1], "videos": records,
    })


if __name__ == "__main__":
    main()
