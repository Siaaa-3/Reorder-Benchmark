#!/usr/bin/env bash
# SpMM (N=128, six kernels) for classic orderings on min60, run in passes over the
# matrices whose perms are already saved for every classic method; append mode
# skips finished keys. Waits for other GPU jobs first.
ENV=/cnic/work/lis/local/miniconda3_h200/envs/reorder-spmm-bench
export PATH=$ENV/bin:$PATH
P=/cnic/work/lis/projects
METHODS="degree rcm gray random amd gp slashburn nd"
KERNELS="cusparse-spmm acc-spmm acc-spmm-balance dtc-spmm flashsparse voltrix"

while pgrep -f "rerun_pagerank_dasp.sh|run_gpu_pipeline.sh" >/dev/null; do sleep 60; done

ready() {
  python - <<EOF
import sys
sys.path.insert(0, "$P/sparse_matrix_kit")
import spmatkit as s
mats = open("$P/sparse_matrix_kit/matrices/datasets/min60.txt").read().split()
d = s._reorder_perms_dir
have = [set(f.name.rsplit("_", 1)[0] for f in (d / m).glob("*")) for m in "$METHODS".split()]
print(" ".join(x for x in mats if all(x in h for h in have)))
EOF
}

last=""
while true; do
  saving=$(pgrep -f "run_bench.py --dataset min60 --methods random degree rcm" >/dev/null && echo 1 || echo 0)
  MATS=$(ready)
  n=$(echo $MATS | wc -w)
  echo "=== pass $(date '+%F %T'): $n matrices ready, saver running=$saving ==="
  if [[ -n "$MATS" && "$MATS" != "$last" ]]; then
    cd $P/spmm-bench
    for m in $METHODS; do
      echo "--- SpMM $m ---"
      python scripts/run_batch_bench.py --matrices $MATS --methods $KERNELS --dims 128 \
        --reorder-methods $m --mode append
    done
    last="$MATS"
  fi
  [[ $saving == 0 ]] && break
  sleep 600
done
echo "CLASSIC SPMM DONE"
