# Reorder-Benchmark 论文数据仓

本目录汇总 Reorder-Bench 论文所需的全部**数字数据**（CSV/JSON/NPZ）与生成脚本，便于写作时查用。
源工程：`sparse_matrix_kit`（矩阵/结构指标/热力图）、`reordering-bench`（重排）、`spmm-bench`、`spmv-bench`。
硬件：NVIDIA GH200 480GB（Hopper，aarch64），本机即将停用；已完成的 GPU 结果在此固化，未完成项见第 3 节 TODO。

## 1. 实验口径

| 项目 | 取值 |
|---|---|
| 矩阵集 | min60：SuiteSparse 300 个矩阵（`data/datasets/min60.txt`）；GCN/PageRank 端到端用其中 60 个图（`graph_set.txt`） |
| 重排方法（论文主表） | acc `5c9e3da11c1e`、dtc-tca `48301ddacf3a`、groot-py `94e0ab87c116`、clusterwise-hier `d4e368685f0d`、sporder-csg `a609629886c6`；基线 ORIGIN |
| 经典方法 | RCM/AMD/degree/gray/slashburn/nd/gp/random：min60 上 SpMM（N=128）、SpMV、GCN/PageRank 端到端全部完成；RCM/AMD/GP 另测 N=32/64/256/512，见 `data/classic/` |
| SpMM kernel | cusparse-spmm, acc-spmm, acc-spmm-balance, dtc-spmm, flashsparse, voltrix；dense 宽度 32/64/128/256/512；warmup 30，计时 100 次 |
| SpMV kernel | cusparse-spmv(默认/alg1/alg2), dasp-f64；TileSpMV 在 Hopper 上不稳定未纳入 |
| 加速比 | ORIGIN 时间 / 重排后时间（同 kernel、同宽度） |
| 摊销次数 breakeven | 重排耗时 / (ORIGIN 单次 − 重排后单次)；重排后变慢则为 inf |

全部参数另见 `data/config.json`。

## 2. 目录与文件

### data/datasets — 矩阵集
- `min60.txt`, `graph_set.txt`：矩阵名单。
- `min60_matrix_info.csv`：每个矩阵的 group/kind/行数/nnz 等，`in_graph_set` 标记是否属于 60 图子集。
- `min60_size_summary.csv`, `min60_by_kind.csv`：规模分布、按应用领域统计（论文"数据集"表）。
- `suitesparse_all_stats.csv`：SuiteSparse 全集统计（筛选依据）。

### data/reorder — 重排开销
- `reorder_time_min60.csv`：每矩阵 × 方法的重排耗时（取主 hash 最近一次成功运行）。
- `reorder_time_summary.csv`：按方法的中位/几何均值/分位数。
- `reorder_methods.json`：方法目录与参数。

### data/spmm — SpMM 主实验
- `spmm_time_min60.csv`：原始计时（矩阵 × 方法 × kernel × 宽度）。
- `spmm_speedup_min60.csv`：逐条加速比、每次节省 ms、breakeven。
- `spmm_summary_by_{method,kernel,method_kernel,method_dim,method_kernel_dim}.csv`：几何均值、中位数、p25/p75、胜率（>1、>1.05）、败率（<0.95）、breakeven 中位数、`paid_off_within_1e2..1e7`（N 次调用内回本比例）。
- `spmm_best_choice_by_calls.csv`：调用 N 次时（计入重排开销）总时间最优的方法占比，含 ORIGIN（"何时值得重排"）。
- `spmm_coverage.csv`：覆盖率（每方法×kernel×宽度成功矩阵数，满额 300）。

### data/spmv — SpMV 实验
- 与 spmm 同构的 `spmv_*` 文件（无宽度维）。
- `spmm_vs_spmv_by_method.csv`：同一重排在 SpMM 与 SpMV 上收益对比（跨算子迁移性）。

### data/structure — 结构指标（解释"为什么快"）
- `structure_metrics_min60.csv`：min60 × {ORIGIN+5 方法} 的全部结构指标（spmatkit `STRUCTURE_METRIC_COLUMNS`：带宽、profile、TC 块填充率、行长 Gini 等）。
- `structure_ratio_vs_origin_min60.csv`, `structure_ratio_summary.csv`：相对 ORIGIN 的比值。
- `structure_speedup_correlation.csv`：结构指标变化与各 kernel 加速比的 Spearman 相关。
- `quality_metrics*.csv`, `quality_ratios.csv`, `table_quality*.csv`：rebuttal 阶段的 pillars/tc_blocks/bandwidth/profile/log_gap 质量表（历史版本，保留对照）。

### data/selection — 方法选择
- `per_matrix_best_method_spmm.csv`：每矩阵最优方法。
- `selection_by_feature_tercile.csv`：按矩阵特征（行数、平均行长、行长 Gini、TC 填充率、归一化带宽）三分位分组的各方法几何均值加速比与"重排有益"比例（选型指南）。

### data/e2e — 端到端应用
- `e2e_gcn_dtc_voltrix.csv`：GCN（dtc-spmm/voltrix，rebuttal 已有）。
- `e2e_gcn_more_kernels.csv`：GCN 扩展到 acc-spmm/acc-spmm-balance/flashsparse/cusparse-spmm。
- `e2e_gcn_all_derived.csv`, `e2e_gcn_summary.csv`：合并后按 200 epoch 计入重排+置换+预处理的端到端加速比、回本比例。
- `perm_time_sporder.csv`：GPU 置换耗时。
- `e2e_pagerank.csv`, `e2e_pagerank_derived.csv`, `e2e_pagerank_summary.csv`：PageRank（d=0.85，100 次迭代，cusparse-spmv/dasp-f64）端到端。

### data/stability — 测量稳定性
- `stability_set.txt`：随机抽取 30 矩阵（seed 0）。
- `spmm_rep{1..5}.csv`, `spmv_rep{1..5}.csv`：重复 5 次的原始结果（SpMM 宽度 128，ORIGIN 与 sporder-csg）。
- `{spmm,spmv}_cv_per_case.csv`, `{kind}_speedup_variation.csv`, `stability_summary.csv`：变异系数与加速比波动。

### data/sensitivity — 参数敏感性
- `csg/`：sporder-csg 参数调优与 chunk×gamma 扫描。
- `dtc-tca_groot/`：dtc-tca、groot 参数调优。

### data/cases — 可视化案例
- `{matrix}.density.npz`：每个排序的密度网格（1000 分辨率，键为排序名），可直接重绘。
- `{matrix}.{order}.png`：对应热力图（无数字数据可替代，故保留）。
- 案例：vsp_bcsstk30_500sep_10in_1Kout、sme3Db、rgg_n_2_17_s0（大幅加速）；loc-Gowalla、pkustk04（变慢）。

### data/rebuttal_tables — rebuttal 阶段已用表格（原样保留，供对照）

## 3. 补充实验状态与 TODO

已完成（2026-10-15）：SpMM（300 矩阵 × 5 方法 × 6 kernel × 5 宽度 = 45000 组）与 SpMV（300 × 5 × 4 = 6000 组）全部 100% 覆盖，见 `spmm_coverage.csv` / `spmv_coverage.csv`。
其中 65 个矩阵的 ORIGIN dim=32（acc-spmm/dtc-spmm/flashsparse/voltrix）原为 warmup=1/iterations=1 的冒烟记录，已用 `--mode force` 按正式口径重跑；SpMV 中 sporder-csg 已按论文 hash `a609629886c6` 全量重跑（旧 hash d19e/dc54 结果不参与汇总）。

其余补充实验状态（2026-10-15 更新）：

| 项目 | 状态 | 数据 / 说明 |
|---|---|---|
| 结构指标全量（min60 × ORIGIN+5 方法） | 已完成，1800 行 0 错误 | `structure/structure_metrics_min60.csv`；`reuse_distance` 改用 Fenwick 树实现（`scripts/fast_reuse.py`，与 spmatkit 原实现数值一致） |
| 选型规则 | 已完成 | `selection/feature_auc.csv`、`tree_cv.csv`、`tree_rules.txt`、`decision_table.csv`（`scripts/selection_rules.py`） |
| GCN 端到端（6 kernel × 6 排序 × 60 图） | 已完成 | `e2e/e2e_gcn_*.csv`；低精度 TC kernel 在不同排序下 final_loss 最多相差约 7%（累加顺序变化），非错误 |
| PageRank 端到端（cusparse-spmv / dasp-f64） | 已完成 | `e2e/e2e_pagerank*.csv`；DASP 输出为内部行序，脚本已用 `order_rid` 还原后重跑（旧结果见 `e2e/e2e_pagerank_dasp_unpermuted_bug.csv`） |
| 测量稳定性（30 矩阵 × 5 次） | 已完成 | `stability/`；SpMM CV 中位数 0.2%–0.7%，SpMV 约 2% |
| 参数敏感性 | 已出图 | `paper/figures/fig8_sensitivity.*`（csg 24 组 × 300 矩阵；dtc-tca/groot 为单矩阵 DD 扫描）；acc / clusterwise 未扫描 |
| 经典基线（random/degree/rcm/gray/amd/gp/slashburn/nd） | 已完成 | SpMV、端到端与其他稠密列数：`scripts/run_classic_extra.sh`、`scripts/run_classic_rest.sh`，汇总 `scripts/collect_classic.py` → `data/classic/`。重排保存：`reordering-bench/scripts/run_bench.py --dataset min60 ... --mode save`（`logs/classic_reorder.log`）；SpMM（N=128，6 kernel）随就绪矩阵补跑：`scripts/run_classic_spmm.sh`（`logs/classic_spmm.log`）。已修复两处导致“很慢”的问题：子进程超时封装的管道死锁（reordering-bench `2eba072`）、SparseBase RCM 的奇数阶非法置换与非对称输入下的二次复杂度（`e7c2d36`） |
| 第二硬件平台 | 未做 | 在新 GPU 上重跑 backfill 脚本 |

注：在新机器上跑 GPU 项目时，换平台后需同时重跑 ORIGIN 基线，不可与本目录的 GH200 数据混用。

## 4. 脚本（scripts/）

| 脚本 | 作用 |
|---|---|
| `run_spmm_spmv_backfill.sh` | min60 上 SpMM（append 补齐）与 SpMV ROI 全量运行，结果写入 spmm-bench / spmv-bench 的结果库 |
| `structure_metrics.py` | 并行计算结构指标，可断点续跑 |
| `run_gpu_pipeline.sh` | GCN 扩展 kernel、PageRank 端到端、稳定性实验 |
| `e2e/e2e_gcn.py`, `e2e/e2e_pagerank.py`, `e2e/analyze_e2e.py` | 端到端实现（GCN 复用自 rebuttal） |
| `case_heatmaps.py` | 案例密度网格与热力图 |
| `collect.py` | 从各工程结果库汇总、派生上述全部 CSV（可重复执行） |
| `selection_rules.py`, `fast_reuse.py` | 选型规则（AUC、决策树交叉验证、决策表）；快速列重用距离 |
| `run_classic_spmm.sh`, `rerun_pagerank_dasp.sh` | 经典方法 SpMM 分批补跑；DASP PageRank 重跑 |
| `autosave.sh` | 每 30 min 自动 commit + push |

论文：`paper/make_figures.py`（全部图，300 dpi PNG/JPG，中英双语坐标）、`paper/build_paper.py`（按《数据与计算发展前沿》投稿指南生成 `paper/Reorder-Benchmark_manuscript.docx`，表中数字直接读取 data/）。

Python 环境：`/cnic/work/lis/local/miniconda3_h200/envs/reorder-spmm-bench`。
