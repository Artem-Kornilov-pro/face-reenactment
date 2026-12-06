#!/usr/bin/env bash
# Live demo for the defence: both generators and both detectors on control examples.
#   scripts/demo.sh            -> portrait P001
#   scripts/demo.sh P030 P045  -> any portraits
# Results go to outputs/demo/ (videos) and outputs/demo/detections/ (JSON per video).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
IDS=("${@:-P001}")
OUT=outputs/demo
mkdir -p "$OUT"

echo "== 1/4 TPSMM (motion from data/reference/reference.mp4)"
.venvs/tpsmm/bin/python -W ignore src/gen_tpsmm.py --only "${IDS[@]}" --out "$OUT" --device cpu --overwrite

echo "== 2/4 SadTalker (speech from data/reference/reference.wav)"
.venvs/sadtalker/bin/python -W ignore src/gen_sadtalker.py --only "${IDS[@]}" --out "$OUT" --device auto --overwrite

echo "== 3/4 AltFreezing"
.venvs/altfreezing/bin/python -W ignore src/detect_altfreezing.py --videos "$OUT" --out "$OUT/detections/altfreezing" --overwrite

echo "== 4/4 GenConViT"
.venvs/genconvit/bin/python -W ignore src/detect_genconvit.py --videos "$OUT" --out "$OUT/detections/genconvit" --overwrite

echo
printf "%-16s %-12s %-8s %-10s\n" video detector label score
for f in "$OUT"/detections/*/G*.json; do
  python3 -c "import json,sys; j=json.load(open(sys.argv[1])); print(f\"{j['video']:<16} {j['detector']:<12} {j.get('label','-'):<8} {j.get('score',float('nan')):.4f}\" if j['status']=='ok' else f\"{j['video']:<16} {j['detector']:<12} {j['status']}\")" "$f"
done
open "$OUT" 2>/dev/null || true
