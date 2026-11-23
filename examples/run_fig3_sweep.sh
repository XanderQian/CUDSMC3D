#!/bin/bash
# run_fig3_sweep.sh — Gallis Fig.3 validation sweep on 4xV100.
# Drag on pinned circle in drifting Ar (p=13.33 Pa, T=273 K, c0=337.2 m/s)
# vs speed ratio s = u_p/c0.  Runs sequentially; each case writes its own
# yaml + log under output/.
set -u
cd ~/xinxiangsama/CUDSMC3D
source ~/miniforge3/etc/profile.d/conda.sh && conda activate hpc

run_case () {
  local s=$1 up=$2 steps=$3
  local tag
  tag=$(echo "$s" | tr . p)
  local yaml=examples/drag_fig3_s${tag}.yaml
  local log=output/drag_fig3_s${tag}.log
  sed -e "s/__UP__/${up}/" -e "s/__STEPS__/${steps}/" -e "s/__STAG__/${tag}/" \
      examples/drag_circle_fig3.yaml > "$yaml"
  echo "=== $(date '+%F %T') case s=$s  u_p=${up} m/s  steps=${steps} ==="
  mpirun -n 4 --mca opal_cuda_support 1 ./build/dsmc "$yaml" > "$log" 2>&1
  echo "=== $(date '+%F %T') done s=$s ==="
}

# strongest signal first for early sanity checking
run_case 1.0  337.2   25000
run_case 0.3  101.16  40000
run_case 0.1  33.72   50000
run_case 0.03 10.116  60000
run_case 2.0  674.4   20000
echo "ALL DONE $(date '+%F %T')"
