#!/usr/bin/env bash
# GPU experiments run after the SpMM/SpMV backfill (one GPU, strictly sequential).
#   e2e_gcn      : GCN training, extra SpMM kernels on the 60-graph set
#   e2e_pagerank : PageRank power iteration with SpMV kernels on the 60-graph set
#   stability    : 5 repeated runs on 30 sampled min60 matrices (ORIGIN + sporder-csg)
ENV=/cnic/work/lis/local/miniconda3_h200/envs/reorder-spmm-bench
export PATH=$ENV/bin:$PATH
P=/cnic/work/lis/projects
RB=$P/Reorder-Benchmark
GRAPHS=$(cat $P/reordering-bench/rebuttal/analysis/graph_set.txt)
CSG=a609629886c6

while pgrep -f run_spmm_spmv_backfill.sh > /dev/null; do sleep 60; done

stage=${1:-all}

if [[ $stage == all || $stage == gcn ]]; then
  mkdir -p $RB/data/e2e && cd $RB/scripts/e2e
  for k in acc-spmm acc-spmm-balance flashsparse cusparse-spmm; do
    for g in $GRAPHS; do
      echo "=== GCN $k $g ==="
      timeout 3600 python e2e_gcn.py --matrices $g --kernels $k --out $RB/data/e2e/e2e_gcn_more_kernels.csv
    done
  done
fi

if [[ $stage == all || $stage == pagerank ]]; then
  mkdir -p $RB/data/e2e && cd $RB/scripts/e2e
  for k in cusparse-spmv dasp-f64; do
    for g in $GRAPHS; do
      echo "=== PR $k $g ==="
      timeout 3600 python e2e_pagerank.py --matrices $g --kernels $k --out $RB/data/e2e/e2e_pagerank.csv
    done
  done
fi

if [[ $stage == all || $stage == stability ]]; then
  D=$RB/data/stability && mkdir -p $D
  python -c "import random;m=open('$P/sparse_matrix_kit/matrices/datasets/min60.txt').read().split();random.seed(0);print('\n'.join(sorted(random.sample(m,30))))" > $D/stability_set.txt
  MATS=$(cat $D/stability_set.txt)
  for rep in 1 2 3 4 5; do
    echo "=== stability rep $rep ==="
    cd $P/spmm-bench
    python scripts/run_batch_bench.py --matrices $MATS --dims 128 --mode force \
      --methods cusparse-spmm acc-spmm acc-spmm-balance dtc-spmm flashsparse voltrix \
      --output-csv $D/spmm_rep$rep.csv
    python scripts/run_batch_bench.py --matrices $MATS --dims 128 --mode force \
      --methods cusparse-spmm acc-spmm acc-spmm-balance dtc-spmm flashsparse voltrix \
      --reorder-methods sporder-csg --reorder-hash $CSG --output-csv $D/spmm_rep$rep.csv
    cd $P/spmv-bench
    python scripts/run_batch_bench.py --matrices $MATS --mode force \
      --methods cusparse-spmv cusparse-spmv-alg1 cusparse-spmv-alg2 dasp-f64 \
      --output-csv $D/spmv_rep$rep.csv
    python scripts/run_batch_bench.py --matrices $MATS --mode force \
      --methods cusparse-spmv cusparse-spmv-alg1 cusparse-spmv-alg2 dasp-f64 \
      --reorder-methods sporder-csg --reorder-hash $CSG --output-csv $D/spmv_rep$rep.csv
  done
fi
echo "GPU PIPELINE DONE"
