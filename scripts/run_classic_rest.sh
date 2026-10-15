#!/usr/bin/env bash
# Remaining classic-ordering data, after run_classic_extra.sh (most useful first):
#   1. SpMM N=32/64/256/512 for rcm/amd/gp
#   2. SpMV for the other five classic orderings
#   3. PageRank end-to-end for the other five
#   4. GCN end-to-end for the other five
# Other SpMM widths are measured only for the three strongest classic orderings.
ENV=/cnic/work/lis/local/miniconda3_h200/envs/reorder-spmm-bench
export PATH=$ENV/bin:$PATH
P=/cnic/work/lis/projects
RB=$P/Reorder-Benchmark
GRAPHS=$(cat $P/reordering-bench/rebuttal/analysis/graph_set.txt)
MATS=$(cat $P/sparse_matrix_kit/matrices/datasets/min60.txt)
TOP="rcm amd gp"
REST="degree gray slashburn nd random"
declare -A H=([random]=345526c21e1f [degree]=678d96f2b759 [rcm]=31884d81e5ad [gray]=0b78c561bad7
              [amd]=f353269d91c6 [gp]=f9e2e631e9b8 [slashburn]=1441c75cdf28 [nd]=0f9cf5d89037)
SPMM_KERNELS="cusparse-spmm acc-spmm acc-spmm-balance dtc-spmm flashsparse voltrix"
SPMV_KERNELS="cusparse-spmv cusparse-spmv-alg1 cusparse-spmv-alg2 dasp-f64"
GCN_KERNELS="dtc-spmm voltrix acc-spmm acc-spmm-balance flashsparse cusparse-spmm"

while pgrep -f run_classic_extra.sh > /dev/null; do sleep 60; done

spmm_dims() {
  cd $P/spmm-bench
  for m in "$@"; do
    echo "=== SpMM dims $m ==="
    python scripts/run_batch_bench.py --matrices $MATS --methods $SPMM_KERNELS --dims 32 64 256 512 \
      --reorder-methods $m --mode append
  done
}

stage=${1:-all}

if [[ $stage == all ]]; then
  spmm_dims $TOP

  cd $P/spmv-bench
  for m in $REST; do
    echo "=== SpMV $m ==="
    python scripts/compute_roi.py --matrices $MATS --methods $SPMV_KERNELS --reorder-methods $m --reorder-hash ${H[$m]}
  done
fi

cd $RB/scripts/e2e
for k in cusparse-spmv dasp-f64; do
  for g in $GRAPHS; do
    echo "=== PR $k $g ==="
    timeout 3600 python e2e_pagerank.py --matrices $g --kernels $k --orders $REST \
      --out $RB/data/classic/e2e_pagerank_classic_rest.csv
  done
done

cd $RB/scripts/e2e
for k in $GCN_KERNELS; do
  for g in $GRAPHS; do
    echo "=== GCN $k $g ==="
    timeout 3600 python e2e_gcn.py --matrices $g --kernels $k --orders $REST \
      --out $RB/data/classic/e2e_gcn_classic_rest.csv
  done
done
echo "CLASSIC REST DONE"
