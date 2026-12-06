#!/usr/bin/env bash
# Progress of generation/detection runs.  Usage: scripts/progress.sh   (or: watch -n 10 scripts/progress.sh)
cd "$(dirname "$0")/.."
cnt() { ls $1 2>/dev/null | wc -l | tr -d ' '; }
last() { LC_ALL=C tail -c 400 "$1" 2>/dev/null | LC_ALL=C tr '\r' '\n' | grep -v '^\s*$' | tail -1 | cut -c1-90; }
echo "== $(date +%H:%M:%S)"
printf "G1 TPSMM      videos %2s/50   %s\n" "$(cnt 'outputs/videos/G1_*.mp4')" "$(last outputs/logs/gen_tpsmm.log)"
printf "G2 SadTalker  videos %2s/50   %s\n" "$(cnt 'outputs/videos/G2_*.mp4')" "$(last outputs/logs/gen_sadtalker.log)"
printf "AltFreezing   done  %3s/100\n" "$(cnt 'results/raw/altfreezing/G*.json')"
printf "GenConViT     done  %3s/100\n" "$(cnt 'results/raw/genconvit/G*.json')"
echo "-- running:"
ps aux | grep -E "src/(gen|detect)_[a-z]+\.py" | grep -v grep | awk '{for(i=11;i<=NF;i++) if($i ~ /src\//) s=$i; printf "   pid %s  cpu %s%%  mem %s%%  %s\n",$2,$3,$4,s}' 
pgrep -fl "src/(gen|detect)_" >/dev/null || echo "   (no runs)"
top -l 1 | grep PhysMem | sed 's/^/   /'
