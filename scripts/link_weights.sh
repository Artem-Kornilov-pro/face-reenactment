#!/usr/bin/env bash
# Expose weights/ (kept outside git) at the paths the upstream code expects.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="$ROOT/weights"; TP="$ROOT/third_party"
mkdir -p "$TP/SadTalker/gfpgan" "$TP/AltFreezing/checkpoints"
ln -sfn "$W/sadtalker"   "$TP/SadTalker/gfpgan/weights"        # facexlib detection + alignment
for f in genconvit_ed_inference.pth genconvit_vae_inference.pth; do
  ln -sfn "$W/genconvit/$f" "$TP/GenConViT/weight/$f"
done
ln -sfn "$W/altfreezing/model.pth" "$TP/AltFreezing/checkpoints/model.pth"
echo "weights linked"
