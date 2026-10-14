#!/usr/bin/env bash
# Backfill SpMM / SpMV results on min60 for the five reordering methods used in the paper.
# Append mode: existing successful keys are skipped.
ENV=/cnic/work/lis/local/miniconda3_h200/envs/reorder-spmm-bench
export PATH=$ENV/bin:$PATH

P=/cnic/work/lis/projects
MATS=$(cat $P/sparse_matrix_kit/matrices/datasets/min60.txt)
declare -A H=(
  [acc]=5c9e3da11c1e
  [dtc-tca]=48301ddacf3a
  [groot-py]=94e0ab87c116
  [clusterwise-hier]=d4e368685f0d
  [sporder-csg]=a609629886c6
)
SPMM_KERNELS="cusparse-spmm acc-spmm acc-spmm-balance dtc-spmm flashsparse voltrix"
SPMV_KERNELS="cusparse-spmv cusparse-spmv-alg1 cusparse-spmv-alg2 dasp-f64"

stage=${1:-all}

if [[ $stage == all || $stage == spmm ]]; then
  cd $P/spmm-bench
  python scripts/run_batch_bench.py --matrices $MATS --methods $SPMM_KERNELS \
    --dims 32 64 128 256 512 --mode append
  for m in "${!H[@]}"; do
    echo "=== SpMM $m ${H[$m]} ==="
    python scripts/run_batch_bench.py --matrices $MATS --methods $SPMM_KERNELS \
      --dims 32 64 128 256 512 --reorder-methods $m --reorder-hash ${H[$m]} --mode append
  done
fi

if [[ $stage == all || $stage == spmv ]]; then
  cd $P/spmv-bench
  for m in "${!H[@]}"; do
    echo "=== SpMV $m ${H[$m]} ==="
    python scripts/compute_roi.py --matrices $MATS --methods $SPMV_KERNELS \
      --reorder-methods $m --reorder-hash ${H[$m]}
  done
fi
echo "BACKFILL DONE"
