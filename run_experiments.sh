#!/usr/bin/env bash
# Reproduce the paper's experiments: E1, the maximum distance at 100, 80 and 60 % of the nominal
# torque caps, and E2, five target distances at least effort. For every setting in
# configs/trajopt/experiments/ it solves the trajectory optimization (the config's three starts, in
# parallel), replays each start in MuJoCo physics, and at the end collects the results into
# docs/experiments/ (the paper's results table and the data of its experiment figure).
#
#   bash run_experiments.sh                  # all 8 settings, one after another (about 2-3 h on an M1)
#   bash run_experiments.sh e1_cap_060       # only the settings named (config file names without .yaml)
#
# Run it with the shotputter conda environment active; it works from any folder. One setting runs at
# a time (its three starts take about 3.3 GB of memory together). A setting already solved (its
# best.json exists) is not solved again and a start already replayed (its metrics.json exists) is
# not replayed again, so an interrupted run can simply be started again; delete
# docs/runs/experiments/<setting> to redo a setting.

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
    echo "=== $name: physics replay of $(basename "$start") ($(date '+%H:%M'))"
    python -m src.traj_opt --play "$start" || failed="$failed $name/$(basename "$start")"
  done
done

python docs/collect_experiments.py
if [ -n "$failed" ]; then
  echo "Failed:$failed"
  exit 1
fi
