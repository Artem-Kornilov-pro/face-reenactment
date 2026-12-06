"""Shared helpers: project paths, experiment config, portrait list, logging."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def p(rel: str | os.PathLike) -> Path:
    """Resolve a path from the config relative to the project root."""
    rel = Path(rel)
    return rel if rel.is_absolute() else ROOT / rel


def portraits(cfg: dict, only: list[str] | None = None) -> list[Path]:
    files = sorted(p(cfg["data"]["portraits_dir"]).glob("P*.png"))
    if only:
        files = [f for f in files if f.stem in only]
    return files


def video_name(gen_id: str, portrait: Path) -> str:
    return f"{gen_id}_{portrait.stem}.mp4"


def git_commit(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def git_dirty(path: Path) -> bool:
    try:
        out = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True)
        return bool(out.strip())
    except Exception:
        return False


def pick_device(requested: str = "auto"):
    import torch

    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def mux_audio(video_in: Path, audio: Path, video_out: Path, duration: float) -> None:
    """Attach the reference audio without re-encoding video (same as SadTalker's own muxing)."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_in), "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-t", f"{duration:.3f}",
        str(video_out),
    ]
    subprocess.run(cmd, check=True)


def enable_mps_type_shim() -> None:
    """Let legacy code call tensor.type('torch.mps.FloatTensor') on Apple GPUs.

    TPSMM/SadTalker build coordinate grids with torch.arange(n).type(x.type()); on MPS the
    type string is 'torch.mps.FloatTensor', which Tensor.type() cannot parse. The shim maps it
    to the equivalent .to(device='mps', dtype=float32); every other call is passed through.
    """
    import torch

    dtypes = {"FloatTensor": torch.float32, "HalfTensor": torch.float16, "LongTensor": torch.int64,
              "IntTensor": torch.int32, "BoolTensor": torch.bool, "ByteTensor": torch.uint8}
    orig = torch.Tensor.type
    if getattr(orig, "_mps_shim", False):
        return

    def _type(self, dtype=None, non_blocking=False, **kwargs):
        if isinstance(dtype, str) and dtype.startswith("torch.mps."):
            return self.to(device="mps", dtype=dtypes[dtype.split(".")[-1]], non_blocking=non_blocking)
        if dtype is None:
            return orig(self)
        return orig(self, dtype, non_blocking, **kwargs)

    _type._mps_shim = True
    torch.Tensor.type = _type
