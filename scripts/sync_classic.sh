#!/usr/bin/env bash
# Every 30 min while the classic-ordering jobs run: rebuild data/classic and
# commit + push the raw result CSVs of reordering-bench, spmm-bench and spmv-bench.
ENV=/cnic/work/lis/local/miniconda3_h200/envs/reorder-spmm-bench
export PATH=$ENV/bin:$PATH
P=/cnic/work/lis/projects
RB=$P/Reorder-Benchmark

sync_once() {
  (cd $RB/scripts && python collect_classic.py)
  git -C $P/reordering-bench add results/reorder_bench.csv native/sparsebase_core/sparsebase_build
  git -C $P/spmm-bench add results/spmm_bench.csv
  git -C $P/spmv-bench add results/spmv_bench.csv results/reorder_spmv_roi.csv
  git -C $RB add data/classic
  for r in $P/reordering-bench $P/spmm-bench $P/spmv-bench $RB; do
    if ! git -C $r diff --cached --quiet; then
      git -C $r commit -qm "classic orderings: results sync $(date '+%F %T')"
      timeout 120 git -C $r push -q origin HEAD
    fi
  done
}

while pgrep -f "run_classic_(extra|rest).sh" >/dev/null; do
  sync_once
  sleep 1800
done
sync_once
echo "SYNC DONE $(date '+%F %T')"
