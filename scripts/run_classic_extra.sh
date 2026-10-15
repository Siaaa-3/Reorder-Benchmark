#!/usr/bin/env bash
# Classic orderings (RCM / AMD / graph partitioning) beyond SpMM N=128:
#   pagerank : PageRank end-to-end on the 60-graph set (own ORIGIN baseline)
#   spmv     : SpMV on min60 (results into spmv-bench, same protocol as the paper methods)
#   gcn      : GCN training end-to-end on the 60-graph set, 6 SpMM kernels (own ORIGIN baseline)
ENV=/cnic/work/lis/local/miniconda3_h200/envs/reorder-spmm-bench
export PATH=$ENV/bin:$PATH
P=/cnic/work/lis/projects
RB=$P/Reorder-Benchmark
GRAPHS=$(cat $P/reordering-bench/rebuttal/analysis/graph_set.txt)
MATS=$(cat $P/sparse_matrix_kit/matrices/datasets/min60.txt)
ORDERS="rcm amd gp"
declare -A H=([rcm]=31884d81e5ad [amd]=f353269d91c6 [gp]=f9e2e631e9b8)
SPMV_KERNELS="cusparse-spmv cusparse-spmv-alg1 cusparse-spmv-alg2 dasp-f64"
GCN_KERNELS="dtc-spmm voltrix acc-spmm acc-spmm-balance flashsparse cusparse-spmm"

stage=${1:-all}
mkdir -p $RB/data/classic

if [[ $stage == all || $stage == pagerank ]]; then
  cd $RB/scripts/e2e
  for k in cusparse-spmv dasp-f64; do
    for g in $GRAPHS; do
      echo "=== PR $k $g ==="
      timeout 3600 python e2e_pagerank.py --matrices $g --kernels $k --orders $ORDERS \
        --out $RB/data/classic/e2e_pagerank_classic.csv
    done
  done
fi

if [[ $stage == all || $stage == spmv ]]; then
  cd $P/spmv-bench
  for m in $ORDERS; do
    echo "=== SpMV $m ${H[$m]} ==="
    python scripts/compute_roi.py --matrices $MATS --methods $SPMV_KERNELS \
      --reorder-methods $m --reorder-hash ${H[$m]}
  done
fi

if [[ $stage == all || $stage == gcn ]]; then
  cd $RB/scripts/e2e
  for k in $GCN_KERNELS; do
    for g in $GRAPHS; do
      echo "=== GCN $k $g ==="
      timeout 3600 python e2e_gcn.py --matrices $g --kernels $k --orders $ORDERS \
        --out $RB/data/classic/e2e_gcn_classic.csv
    done
  done
fi
echo "CLASSIC EXTRA DONE"
