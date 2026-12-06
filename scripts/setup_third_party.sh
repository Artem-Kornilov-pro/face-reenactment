#!/usr/bin/env bash
# Clones the four upstream repositories at pinned commits into third_party/
# and applies local patches from patches/<name>.patch (if present).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TP="$ROOT/third_party"
mkdir -p "$TP"

repos=(
  "TPSMM https://github.com/yoyo-nb/Thin-Plate-Spline-Motion-Model c616878812c9870ed81ac72561be2676fd7180e2"
  "SadTalker https://github.com/OpenTalker/SadTalker cd4c0465ae0b54a6f85af57f5c65fec9fe23e7f8"
  "AltFreezing https://github.com/ZhendongWang6/AltFreezing f76b061717f534dd9b21dd932e6ec53540925a8d"
  "GenConViT https://github.com/erprogs/GenConViT 2c1d0bd7eecea94926595781a744e3f4b8b55290"
)

for entry in "${repos[@]}"; do
  read -r name url commit <<<"$entry"
  dir="$TP/$name"
  if [ ! -d "$dir/.git" ]; then
    git clone -q "$url" "$dir"
  fi
  git -C "$dir" fetch -q origin "$commit" 2>/dev/null || true
  git -C "$dir" checkout -q -f "$commit"
  git -C "$dir" clean -qfd -e checkpoints -e weight -e gfpgan -e auxillary
  if [ -f "$ROOT/patches/$name.patch" ]; then
    git -C "$dir" apply "$ROOT/patches/$name.patch"
    echo "$name @ ${commit:0:7} (+ patches/$name.patch)"
  else
    echo "$name @ ${commit:0:7}"
  fi
done
