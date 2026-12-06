"""Validate generated videos: decodable, 2-10 s, has frames/audio, and the face actually moves.

Motion metric (computed in the central face region, 50% of width/height around the centre,
where both generators place the face): mean absolute pixel difference
  * between consecutive frames  -> `motion_consecutive`
  * between each frame and the first frame -> `motion_vs_first` (mean) / `motion_vs_first_max`
on a 0..255 scale. A video counts as animated when motion_vs_first_max >= MIN_MOTION.
Also writes a 6-frame contact sheet per video for visual inspection.

    .venvs/tpsmm/bin/python src/check_videos.py
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import imageio
import numpy as np

from common import load_config, p

MIN_MOTION = 2.0  # 0..255 scale


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames",
                          "-of", "json", str(path)], capture_output=True, text=True)
    if out.returncode != 0:
        return {"error": out.stderr.strip()}
    return json.loads(out.stdout)


def central(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    return frame[h // 4: 3 * h // 4, w // 4: 3 * w // 4].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=None)
    ap.add_argument("--out", default="results/video_check.csv")
    ap.add_argument("--sheets", default="outputs/contact_sheets")
    args = ap.parse_args()
    cfg = load_config()
    vdir = Path(args.videos) if args.videos else p(cfg["output"]["videos_dir"])
    sheets = p(args.sheets)
    sheets.mkdir(parents=True, exist_ok=True)

    rows = []
    for vf in sorted(vdir.glob("*.mp4")):
        row = {"video": vf.name}
        info = probe(vf)
        if "error" in info:
            row.update(status=f"error: {info['error']}")
            rows.append(row)
            continue
        v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
        a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
        dur = float(info["format"]["duration"])
        try:
            frames = [f[..., :3] for f in imageio.mimread(str(vf), memtest=False)]
        except Exception as e:  # not decodable
            row.update(status=f"error: decode failed: {e}")
            rows.append(row)
            continue
        c = [central(f) for f in frames]
        cons = [np.abs(c[i] - c[i - 1]).mean() for i in range(1, len(c))]
        vs0 = [np.abs(x - c[0]).mean() for x in c[1:]]
        row.update(
            codec=v["codec_name"], width=v["width"], height=v["height"], fps=v["avg_frame_rate"],
            frames=len(frames), duration_s=round(dur, 3), audio=a["codec_name"] if a else "none",
            motion_consecutive=round(float(np.mean(cons)), 3),
            motion_vs_first=round(float(np.mean(vs0)), 3),
            motion_vs_first_max=round(float(np.max(vs0)), 3),
        )
        ok_dur = 2.0 <= dur <= 10.0
        ok_motion = row["motion_vs_first_max"] >= MIN_MOTION
        row["status"] = "ok" if ok_dur and ok_motion else (
            "error: duration out of [2,10] s" if not ok_dur else "error: no visible facial motion")
        idx = np.linspace(0, len(frames) - 1, 6).astype(int)
        imageio.imwrite(sheets / f"{vf.stem}.jpg", np.concatenate([frames[i] for i in idx], axis=1))
        rows.append(row)
        print(row)

    out = p(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(r["status"] == "ok" for r in rows)
    print(f"{n_ok}/{len(rows)} videos passed -> {out}")


if __name__ == "__main__":
    main()
