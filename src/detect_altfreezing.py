"""AltFreezing inference over a folder of videos (inference only, official weights).

The per-video logic is a line-by-line port of upstream demo.py:
RetinaFace detection + 68 landmarks -> face tracks -> crop/align (FasterCropAlignXRay)
-> every window of 32 consecutive frames (stride 1, mirrored padding for short tracks)
-> I3D (3D ResNet-50) -> sigmoid(final_output) = P(fake) per clip
-> video score = mean over all clips (as printed by demo.py)
-> label: score >= optimal_threshold (0.04 in demo.py) -> fake.
Differences from demo.py: device is configurable (cuda/mps/cpu) instead of hard-coded .cuda(),
clips are batched (does not change outputs), results are saved as JSON per video.

    .venvs/altfreezing/bin/python src/detect_altfreezing.py --videos outputs/videos --out results/raw/altfreezing
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, git_commit, git_dirty, load_config, p, pick_device, write_json  # noqa: E402

AF_DIR = ROOT / "third_party" / "AltFreezing"


def build(device: torch.device):
    os.chdir(AF_DIR)  # upstream resolves setting/ and ./auxillary relative to cwd
    sys.path.insert(0, str(AF_DIR))
    os.environ.setdefault("ALTFREEZING_GPU", "0" if device.type == "cuda" else "-1")
    from config import config as cfg
    from test_tools.common import detect_all
    from test_tools.ct.operations import find_longest, multiple_tracking
    from test_tools.faster_crop_align_xray import FasterCropAlignXRay
    from test_tools.utils import get_crop_box
    from utils.plugin_loader import PluginLoader

    return cfg, detect_all, find_longest, multiple_tracking, FasterCropAlignXRay, get_crop_box, PluginLoader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="outputs/videos")
    ap.add_argument("--out", default="results/raw/altfreezing")
    ap.add_argument("--only", nargs="*", help="video file names")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=4, help="clips per forward pass")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    exp = load_config()["detectors"]["altfreezing"]
    videos_dir, out_dir = p(args.videos), p(args.out)
    device = pick_device(args.device)
    ckpt = p(exp["checkpoint"])

    cfg, detect_all, find_longest, multiple_tracking, FasterCropAlignXRay, get_crop_box, PluginLoader = build(device)
    cfg.init_with_yaml()
    cfg.update_with_yaml(exp["setting"])
    cfg.freeze()
    classifier = PluginLoader.get_classifier(cfg.classifier_type)()
    classifier.to(device)
    classifier.eval()
    classifier.load(str(ckpt))
    crop_align_func = FasterCropAlignXRay(cfg.imsize)
    mean = torch.tensor([0.485 * 255, 0.456 * 255, 0.406 * 255], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.229 * 255, 0.224 * 255, 0.225 * 255], device=device).view(1, 3, 1, 1, 1)
    clip_size, max_frame, thr = cfg.clip_size, exp["max_frame"], exp["threshold"]

    files = sorted(videos_dir.glob("*.mp4"))
    if args.only:
        files = [f for f in files if f.name in args.only]
    print(f"AltFreezing on {device}, {len(files)} videos, clip_size={clip_size}, threshold={thr}")

    for vf in files:
        dst = out_dir / (vf.stem + ".json")
        if dst.exists() and not args.overwrite:
            continue
        t = time.time()
        rec = {"video": vf.name, "detector": "AltFreezing", "threshold": thr}
        try:
            # ---- demo.py: detection + tracking ----
            detect_res, all_lm68, frames = detect_all(str(vf), return_frames=True, max_size=max_frame)
            shape = frames[0].shape[:2]
            detect_res = [
                [(box, lm5, lm68, score) for (box, lm5, score), lm68 in zip(faces, faces_lm68)]
                for faces, faces_lm68 in zip(detect_res, all_lm68)
            ]
            rec["n_frames"] = len(frames)
            rec["n_frames_with_face"] = int(sum(len(f) > 0 for f in detect_res))
            tracks = multiple_tracking(detect_res)
            tuples = [(0, len(detect_res))] * len(tracks)
            if len(tracks) == 0:
                tuples, tracks = find_longest(detect_res)
            rec["n_tracks"] = len(tracks)

            # ---- demo.py: crop each tracked face, build super clips ----
            data_storage, super_clips = {}, []
            for track_i, ((start, end), track) in enumerate(zip(tuples, tracks)):
                super_clips.append(len(track))
                for face, frame_idx, j in zip(track, range(start, end), range(len(track))):
                    box, lm5, lm68 = face[:3]
                    big_box = get_crop_box(shape, box, scale=0.5)
                    top_left = big_box[:2][None, :]
                    info = (
                        (box.reshape(2, 2) - top_left).reshape(-1),
                        lm5 - top_left,
                        lm68 - top_left,
                        big_box,
                    )
                    x1, y1, x2, y2 = big_box
                    data_storage[f"{track_i}_{j}_img"] = frames[frame_idx][y1:y2, x1:x2]
                    data_storage[f"{track_i}_{j}_ldm"] = info
                    data_storage[f"{track_i}_{j}_idx"] = frame_idx

            # ---- demo.py: sliding windows with mirrored padding ----
            clips_for_video, pad_length = [], clip_size - 1
            for super_clip_idx, super_clip_size in enumerate(super_clips):
                inner_index = list(range(super_clip_size))
                if super_clip_size < clip_size:
                    post_module = inner_index[1:-1][::-1] + inner_index
                    post_module = (post_module * (pad_length // len(post_module) + 1))[:pad_length]
                    pre_module = inner_index + inner_index[1:-1][::-1]
                    pre_module = (pre_module * (pad_length // len(pre_module) + 1))[-pad_length:]
                    inner_index = pre_module + inner_index + post_module
                n = len(inner_index)
                for i in range(n):
                    if i + clip_size <= n:
                        clips_for_video.append([(super_clip_idx, k) for k in inner_index[i: i + clip_size]])
            rec["n_clips"] = len(clips_for_video)
            if not clips_for_video:
                raise RuntimeError("face not found (no face track to build a 32-frame clip)")

            # ---- demo.py: classifier on aligned clips ----
            preds, frame_res = [], {}
            for b in range(0, len(clips_for_video), args.batch):
                batch_clips = clips_for_video[b: b + args.batch]
                tensors = []
                for clip in batch_clips:
                    images = [data_storage[f"{i}_{j}_img"] for i, j in clip]
                    landmarks = [data_storage[f"{i}_{j}_ldm"] for i, j in clip]
                    _, images_align = crop_align_func(landmarks, images)
                    tensors.append(torch.as_tensor(np.asarray(images_align), dtype=torch.float32).permute(3, 0, 1, 2))
                x = torch.stack(tensors).to(device).sub(mean).div(std)
                with torch.no_grad():
                    out = torch.sigmoid(classifier(x)["final_output"]).flatten().cpu().numpy()
                for clip, pr in zip(batch_clips, out):
                    preds.append(float(pr))
                    for i, j in clip:
                        frame_res.setdefault(int(data_storage[f"{i}_{j}_idx"]), []).append(float(pr))

            score = float(np.mean(preds))
            rec.update({
                "status": "ok",
                "score": score,
                "label": "fake" if score >= thr else "real",
                "label_at_0.5": "fake" if score >= 0.5 else "real",
                "clip_scores": preds,
                "frame_scores": {k: float(np.mean(v)) for k, v in sorted(frame_res.items())},
            })
        except Exception as e:  # keep the row, record the reason
            rec.update({"status": f"error: {e}", "traceback": traceback.format_exc(limit=3)})
        rec["seconds"] = round(time.time() - t, 2)
        rec["device"] = str(device)
        write_json(dst, rec)
        print(vf.name, rec.get("status"), rec.get("score"), rec.get("label"), f'{rec["seconds"]}s')

    write_json(out_dir / "_run_info.json", {
        "detector": "AltFreezing", "code_commit": git_commit(AF_DIR), "code_patched": git_dirty(AF_DIR),
        "weights": str(exp["checkpoint"]), "setting": exp["setting"], "classifier": "i3d_ori",
        "clip_size": clip_size, "clip_stride": 1, "max_frame": max_frame, "threshold": thr,
        "aggregation": exp["score"], "device": str(device), "torch": torch.__version__,
    })


if __name__ == "__main__":
    main()
