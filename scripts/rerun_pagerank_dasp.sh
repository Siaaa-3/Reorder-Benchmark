export PATH=/cnic/work/lis/local/miniconda3_h200/envs/reorder-spmm-bench/bin:$PATH
RB=/cnic/work/lis/projects/Reorder-Benchmark
while pgrep -f "run_gpu_pipeline.sh stability" >/dev/null; do sleep 30; done
cd $RB/scripts/e2e
for g in $(cat /cnic/work/lis/projects/reordering-bench/rebuttal/analysis/graph_set.txt); do
  echo "=== PR dasp-f64 $g ==="
  timeout 3600 python e2e_pagerank.py --matrices $g --kernels dasp-f64 --out $RB/data/e2e/e2e_pagerank.csv
done
echo "PR DASP DONE"
