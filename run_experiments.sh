#!/usr/bin/env bash
# Reproduce the paper's experiments: E1, the maximum distance with every motor at 100, 80 and 60 %
# strength (plan and physics), and E2, three target distances at least effort. For every setting in
# configs/trajopt/experiments/ it solves the trajectory optimization (the config's three starts, in
# parallel), replays in MuJoCo physics every plan each start kept (--play-candidates: the solver's own
# plan stays whenever it passes, else the best valid backup plan of the same solve takes its place),
# and at the end collects the results into docs/experiments/ (the paper's results table and the data
# of its experiment figure). Every replay is filmed (throw.mp4, side on: the circle at the left, the
# sector to the right); python -m src.traj_opt --play START also draws the filmstrips.
#
#   bash run_experiments.sh                  # every setting, one after another
#   bash run_experiments.sh e1_cap_060       # only the settings named (config file names without .yaml)
#
# Run it from any folder with the shotputter conda environment active. One setting runs at a time.
# The script reuses completed solves (best.json) and replays (metrics.json) on restart. Move
# docs/runs/experiments/110mm/<setting> aside to redo a setting.

set -u
cd "$(dirname "$0")" || exit 1
python -c "import mujoco, cyipopt" 2>/dev/null || { echo "Activate the environment first: conda activate shotputter"; exit 1; }

if [ $# -gt 0 ]; then
  settings="$*"
else
  settings=$(cd configs/trajopt/experiments && ls *.yaml | sed 's/\.yaml$//')
fi
failed=""
for name in $settings; do
  config="configs/trajopt/experiments/$name.yaml"
  if [ ! -f "$config" ]; then
    echo "No such setting: $config"
    failed="$failed $name"
    continue
  fi
  run=$(python -c 'import sys; from src.configuration import load_yaml, repo_path
print(repo_path(load_yaml(sys.argv[1])["output"]["dir"]))' "$config")      # the config's output.dir
  if [ ! -f "$run/best.json" ]; then
    echo "=== $name: solving ($(date '+%H:%M'))"
    python -m src.traj_opt --config "$config" || { failed="$failed $name"; continue; }
  fi
  for start in "$run"/start_*; do
    [ -d "$start" ] || continue
    [ -f "$start/metrics.json" ] && continue
    echo "=== $name: physics replay of $(basename "$start") and its backup plans ($(date '+%H:%M'))"
    python -m src.traj_opt --play-candidates "$start" || failed="$failed $name/$(basename "$start")"
  done
done

python docs/collect_experiments.py
if [ -n "$failed" ]; then
  echo "Failed:$failed"
  exit 1
fi
