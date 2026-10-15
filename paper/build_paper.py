"""Build the manuscript (Word) following 《数据与计算发展前沿》 author guidelines."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
FIG = ROOT / "paper" / "figures"
OUT = ROOT / "paper" / "Reorder-Benchmark_manuscript.docx"

BODY_PT = 10
HEAD_PT = 10.5
CAP_PT = 9
TAB_PT = 8


def gm(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean()))


# ---------------------------------------------------------------- numbers from data
stab = pd.read_csv(D / "stability/stability_summary.csv")
pr = pd.read_csv(D / "e2e/e2e_pagerank_summary.csv")
gcn = pd.read_csv(D / "e2e/e2e_gcn_summary.csv")
st_spmm = stab[stab.kind == "spmm"]
st_spmv = stab[stab.kind == "spmv"]
var = pd.read_csv(D / "stability/spmm_speedup_variation.csv")
varv = pd.read_csv(D / "stability/spmv_speedup_variation.csv")
sign_ok = var.sign_consistent.mean()
incons = (var[~var.sign_consistent].speedup_mean - 1).abs().max()
csg_gcn = gcn[gcn.method == "sporder-csg"]
cw_gcn = gcn[gcn.method == "clusterwise-hier"]
pr_cu = pr[pr.kernel == "cusparse-spmv"].set_index("method")
pr_da = pr[pr.kernel == "dasp-f64"].set_index("method") if "dasp-f64" in set(pr.kernel) else None

cls_path = D / "classic/classic_vs_modern_n128.csv"
CLS = pd.read_csv(cls_path) if cls_path.exists() and cls_path.stat().st_size > 10 else pd.DataFrame()
CLASSIC_DONE = not CLS.empty and CLS[CLS.kind == "classic"].n_matrices.min() >= int(__import__("os").environ.get("CLASSIC_MIN", 250))
TD = 7 if CLASSIC_DONE else 5
CLS_N = int(CLS.n_matrices.min()) if not CLS.empty else 0

N = dict(
    stab_spmm_cv_lo=st_spmm.cv_median.min() * 100, stab_spmm_cv_hi=st_spmm.cv_median.max() * 100,
    stab_spmm_p90=st_spmm.cv_p90.max() * 100, stab_spmm_frac=st_spmm.frac_cv_below_2pct.min() * 100,
    stab_spmm_frac_wo=st_spmm[st_spmm.kernel != "voltrix"].frac_cv_below_2pct.min() * 100,
    stab_spmv_cv_lo=st_spmv.cv_median.min() * 100, stab_spmv_cv_hi=st_spmv.cv_median.max() * 100,
    stab_dasp_p90=st_spmv.set_index("kernel").loc["dasp-f64", "cv_p90"] * 100,
    sign_ok=sign_ok * 100, incons=incons * 100,
    sp_std_m=var.speedup_std.median() * 100, sp_std_v=varv.speedup_std.median() * 100,
    csg_lo=csg_gcn.e2e_speedup_gm.min(), csg_hi=csg_gcn.e2e_speedup_gm.max(),
    csg_fast_lo=csg_gcn.e2e_faster_frac.min() * 100, csg_fast_hi=csg_gcn.e2e_faster_frac.max() * 100,
    csg_be_lo=csg_gcn.breakeven_median_finite.min(), csg_be_hi=csg_gcn.breakeven_median_finite.max(),
    cw_lo=cw_gcn.e2e_speedup_gm.min(), cw_hi=cw_gcn.e2e_speedup_gm.max(),
    heavy_max=gcn[gcn.method.isin(["acc", "dtc-tca", "groot-py"])].e2e_speedup_gm.max(),
    pr_iter_lo=pr_cu.iter_speedup_gm.min(), pr_iter_hi=pr_cu.iter_speedup_gm.max(),
    pr_csg=pr_cu.loc["sporder-csg", "e2e_speedup_gm"], pr_csg_be=pr_cu.loc["sporder-csg", "breakeven_median_finite"],
    pr_cw=pr_cu.loc["clusterwise-hier", "e2e_speedup_gm"],
)

# ---------------------------------------------------------------- docx helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin = sec.bottom_margin = Cm(2.4)

st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(BODY_PT)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def _font(run, size=BODY_PT, east="宋体", bold=False, sup=False, italic=False):
    run.font.size = Pt(size)
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), east)
    run.bold = bold
    run.italic = italic
    if sup:
        run.font.superscript = True


CITE = re.compile(r"(\[\d+(?:[,，\-–]\d+)*\])")


def para(text, size=BODY_PT, east="宋体", bold=False, align=None, indent=True, space_after=0, line=1.3, keep=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = line
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(0)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    if align:
        p.alignment = align
    if keep:
        pf.keep_with_next = True
    for part in CITE.split(text):
        if not part:
            continue
        if CITE.fullmatch(part):
            _font(p.add_run(part), size, east, bold, sup=True)
        else:
            # **bold** inline markup
            for j, seg in enumerate(re.split(r"\*\*", part)):
                if seg:
                    _font(p.add_run(seg), size, east, bold or j % 2 == 1)
    return p


def heading(text):
    p = para(text, HEAD_PT, "黑体", bold=False, indent=False, line=1.3, keep=True)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    return p


def caption(zh, en, above=False):
    p1 = para(zh, CAP_PT, "黑体", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.15, keep=above)
    p2 = para(en, CAP_PT, "宋体", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.15, keep=above,
              space_after=0 if above else 6)
    if above:
        p2.paragraph_format.space_after = Pt(2)
    else:
        p1.paragraph_format.space_before = Pt(2)


def figure(name, zh, en, width_cm=16.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(str(FIG / f"{name}.png"), width=Cm(width_cm))
    caption(zh, en)


def _border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders")
        tcPr.append(b)
    for edge, val in kw.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if val else "nil")
        if val:
            el.set(qn("w:sz"), str(val))
            el.set(qn("w:color"), "000000")
            el.set(qn("w:space"), "0")
        b.append(el)


def table3(header, rows, zh, en, widths=None, note=None):
    caption(zh, en, above=True)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)
    for r, vals in enumerate([header] + rows):
        for c, v in enumerate(vals):
            cell = t.cell(r, c)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.1
            for k, line in enumerate(str(v).split("\n")):
                if k:
                    p.add_run().add_break()
                _font(p.add_run(line), TAB_PT, "黑体" if r == 0 else "宋体")
            if widths:
                cell.width = Cm(widths[c])
            kw = {}
            if r == 0:
                kw.update(top=12, bottom=6)
            if r == len(rows):
                kw.update(bottom=12)
            if kw:
                _border(cell, **kw)
    if note:
        para(note, CAP_PT - 0.5, indent=False, line=1.1)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


# ---------------------------------------------------------------- front matter
para("图形处理器稀疏计算中矩阵重排序何时值得使用", 18, "黑体", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
para("【作者一】¹，【作者二】¹，【通信作者】¹*", 12, "仿宋", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
para("1. 【作者单位全称】，北京 【邮编】", 9, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)

ABS_ZH = [
    ("目的", "稀疏矩阵重排序常用于加速图形处理器上的稀疏计算，但现有工作评测口径不一且常忽略重排耗时，难以判断何时值得重排。"),
    ("方法", "构建统一的重排序评测基准，在300个公开矩阵上以相同计时协议测量5种近期和8种经典重排方法对10个稀疏矩阵乘法和矩阵向量乘法核函数的影响，引入回本调用次数与总耗时最优占比两项指标，并结合结构指标及图神经网络训练、网页排序两类应用进行分析。"),
    ("结果", "重排后矩阵乘法的几何平均加速比为0.98至1.18倍，矩阵向量乘法仅为0.95至1.05倍；各方法回本所需调用次数相差约3个数量级；调用不足1000次时多数情形以不重排为最优；张量核心块数的减少与加速比高度相关。"),
    ("局限", "实验仅在一种图形处理器平台上完成，" + ("且均采用默认参数。" if CLASSIC_DONE else "经典重排方法未纳入全部对比。")),
    ("结论", "是否重排应同时考虑算子类型、调用规模和矩阵结构；轻量级重排更适合调用次数有限的场景。"),
]
p = para("", BODY_PT - 1, indent=False, line=1.25)
_font(p.add_run("摘要："), BODY_PT - 1, "黑体")
for k, v in ABS_ZH:
    _font(p.add_run(f"【{k}】"), BODY_PT - 1, "黑体")
    _font(p.add_run(v), BODY_PT - 1)
p = para("", BODY_PT - 1, indent=False)
_font(p.add_run("关键词："), BODY_PT - 1, "黑体")
_font(p.add_run("稀疏矩阵重排序；图形处理器；稀疏矩阵乘法；张量核心；性能评测；摊销分析"), BODY_PT - 1)
p = para("", BODY_PT - 1, indent=False, space_after=8)
_font(p.add_run("基金项目："), BODY_PT - 1, "黑体")
_font(p.add_run("【基金名称全称】(【项目批准号】)"), BODY_PT - 1)

para("When Is Sparse Matrix Reordering Worthwhile for Sparse Computation on Graphics Processing Units",
     14, "黑体", bold=True, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
para("【XING Ming】¹, 【XING Ming】¹, 【XING Ming】¹*", 11, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
para("1. 【Affiliation】, Beijing 【Postcode】, China", 9, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)

ABS_EN = [
    ("Objective", "Reordering the rows and columns of a sparse matrix is a widely used technique for speeding up sparse kernels on graphics processing units (GPUs). Published reordering methods, however, are evaluated on different matrix collections, with different downstream kernels and different timing rules, and the time spent on reordering itself is often left out. Practitioners therefore cannot tell whether reordering will pay off in their workload. This study quantifies both the benefit and the cost of modern reordering methods under one protocol and turns the measurements into selection guidance."),
    ("Methods", "We build an open benchmark that connects matrix storage, reordering, kernel timing and amortization analysis through a common interface. Five recent and eight classic reordering methods are applied to 300 matrices from the SuiteSparse collection. The reordered matrices are timed with six sparse matrix-dense matrix multiplication kernels at five dense widths and with four sparse matrix-vector multiplication kernels on an NVIDIA GH200 system, using the same warm-up and repetition settings. Besides speedup and win rate, we report the number of kernel calls required to recover the reordering time and the share of cases in which each ordering minimizes total time for a given number of calls. Structural metrics, a feature-based decision rule and two end-to-end applications, graph convolutional network training and PageRank, complete the analysis."),
    ("Results", "Across 45 000 matrix-multiplication cases the geometric-mean speedup ranges from 0.98 to 1.18, and Tensor Core kernels benefit more than the vendor library. For matrix-vector multiplication the gain shrinks to 0.95 to 1.05. Methods with similar speedups differ by about three orders of magnitude in the number of calls needed to break even. When fewer than one thousand calls are made, keeping the original order is optimal in most cases, while expensive methods become the best choice only beyond about ten million calls. The reduction in the number of Tensor Core blocks shows a rank correlation of 0.69 to 0.91 with the speedup. A two-level rule based on normalized reuse distance and bandwidth separates matrices that benefit from reordering with a cross-validated accuracy of 0.87. In end-to-end training of 200 epochs only the lightweight method is roughly break-even."),
    ("Limitations", "All measurements come from a single GPU platform, and " + ("every method is run with its default parameters." if CLASSIC_DONE else "classic orderings are not yet included in the full comparison.")),
    ("Conclusions", "Whether to reorder should be decided jointly by kernel type, call count and matrix structure; lightweight reordering is preferable when the number of calls is limited."),
]
p = para("", BODY_PT - 1, indent=False, line=1.2)
_font(p.add_run("Abstract: "), BODY_PT - 1, bold=True)
for k, v in ABS_EN:
    _font(p.add_run(f"[{k}] "), BODY_PT - 1, bold=True)
    _font(p.add_run(v + " "), BODY_PT - 1)
p = para("", BODY_PT - 1, indent=False, space_after=10)
_font(p.add_run("Keywords: "), BODY_PT - 1, bold=True)
_font(p.add_run("sparse matrix reordering; graphics processing unit; sparse matrix multiplication; Tensor Core; performance benchmarking; amortization analysis"), BODY_PT - 1)

# ---------------------------------------------------------------- introduction (untitled)
INTRO = [
    "稀疏矩阵与稠密矩阵乘法（sparse matrix-dense matrix multiplication，SpMM）和稀疏矩阵与向量乘法（sparse matrix-vector multiplication，SpMV）是图神经网络、图分析和科学计算中最常调用的算子。图卷积网络（graph convolutional network，GCN）每一层都要做一次SpMM[1]，网页排序（PageRank）的每次迭代都是一次SpMV[2]。由于非零元分布不规则，这类算子在图形处理器（graphics processing unit，GPU）上普遍受访存效率限制[3-4]。近年来，以DTC-SpMM、Acc-SpMM、FlashSparse、Voltrix和DASP为代表的核函数借助张量核心（Tensor Core，TC）这一稠密矩阵乘加单元来处理稀疏计算[5-9]。它们把相邻若干行划为一个行窗口，再把窗口内的非零元压缩成小的稠密块交给TC计算，因此对非零元的排列方式格外敏感。",
    "稀疏矩阵重排序通过对行和列重新编号，把相似的行和列排到一起，从而改变非零元的分布而不改变计算结果。经典方法以减小带宽或填充为目标，如逆Cuthill-McKee（reverse Cuthill-McKee，RCM）、近似最小度（approximate minimum degree，AMD）和嵌套剖分（nested dissection，ND）[10-13]；图计算领域提出了Gorder、Rabbit Order等面向缓存局部性的方法[14-15]；面向TC的新方法则以减少稠密块数量为目标，如Acc-SpMM和DTC-SpMM自带的重排、Groot和Clusterwise[5-6,16-17]。这些工作大多只在各自选定的矩阵和核函数上报告加速，计时是否包含重排耗时、格式转换耗时也不统一，难以横向比较。已有的系统性研究主要针对中央处理器上的图分析和SpMV[18-19]，对GPU上TC核函数的重排收益、尤其是重排开销能否被摊销，还缺少大规模的统一评测。",
    "本文的目标是回答使用者最关心的三个问题：重排后算子到底能快多少；重排本身要花多少时间、需要调用多少次算子才能回本；给定矩阵和应用场景应当如何选择。为此，本文构建了开源的重排序评测基准Reorder-Bench，把矩阵数据、重排、算子计时和摊销分析串成一条统一的流水线，并在300个公开矩阵上完成了约9.7万组算子测量。与以往工作相比，本文的创新点在于：（1）以统一口径同时度量收益和开销，并把“回本调用次数”和“总耗时最优占比”作为一等评价指标；（2）用结构指标解释加速来源，并归纳出只依赖原始矩阵特征的选型规则；（3）在GCN训练和PageRank两个真实应用中检验上述结论，公开全部数据与代码。",
]
for t in INTRO:
    para(t)

# ---------------------------------------------------------------- 1
heading("1 问题界定与被测方法")
heading("1.1 重排序如何影响TC核函数")
para("TC核函数通常以16行为一个行窗口，把窗口内出现过的列压缩到一起，再切成16×8的稠密块交给TC执行。块内零元也要参与计算，因此块的数量（下称TC块数）基本决定了计算量和访存量。若同一窗口内的行使用相近的列，压缩后的块就少而密；反之，块多而稀。重排序正是通过把“用相同列的行”排到同一窗口来减少TC块数。图1给出了3个矩阵在原始顺序和5种重排后的非零元密度图（颜色越亮表示该区域非零元越密），右下角数字为Acc-SpMM平衡版核函数在稠密矩阵列数为128时的加速比。可以看到：原始顺序杂乱的矩阵（图1a）经重排后呈现清晰的块对角结构，加速可达3至4倍；原始顺序已经较好的矩阵（图1b）也能通过重排进一步聚集；社交网络类矩阵（图1c）难以形成稠密块，各方法收益都很有限。")
figure("fig1_cases", "图1 代表性矩阵在不同排序下的非零元密度分布",
       "Fig.1 Nonzero density of representative matrices under different orderings")
heading("1.2 被测重排方法")
rt = pd.read_csv(D / "reorder/reorder_time_summary.csv").set_index("method")
def _rt(m):
    v = rt.loc[m, "median_ms"]
    return f"{v/1e3:.1f}" if v >= 1000 else f"{v/1e3:.3f}"
table3(
    ["方法\nMethod", "来源\nSource", "基本思路\nIdea", "执行设备\nDevice", "主要参数\nParameters", "重排耗时中位数/s\nMedian time/s"],
    [
        ["ACC", "Acc-SpMM[6]", "按行间数据亲和度聚类", "CPU（32线程）", "默认", _rt("acc")],
        ["DTC-TCA", "DTC-SpMM[5]", "局部敏感哈希聚类相似行", "CPU", "论文默认阈值", _rt("dtc-tca")],
        ["Groot", "Groot[16]", "基于k近邻图与树的行重排", "CPU", "k=128", _rt("groot-py")],
        ["Clusterwise", "Clusterwise[17]", "按相似度分层合并行簇", "CPU（32线程）", "簇大小8，候选7", _rt("clusterwise-hier")],
        ["SpOrder-CSG", "作者团队实现", "分段内按相似度贪心串联行", "GPU", "自动参数", _rt("sporder-csg")],
    ],
    "表1 被测重排方法", "Table 1 Reordering methods under test",
    widths=[2.1, 2.4, 4.2, 2.2, 2.6, 2.4],
    note="注：重排耗时为300个矩阵上的中位数，包含读入矩阵后到输出置换向量为止的全部时间。",
)
para("表1列出了被测的5种重排方法。它们都输出一个置换向量，并以“行列同时置换”的方式作用于矩阵，因此不改变矩阵的谱性质和算子的计算结果。前4种来自近两年的公开工作，原本用于TC核函数或稀疏矩阵乘稀疏矩阵；SpOrder-CSG是作者团队实现的GPU端轻量方法，本文把它作为普通被测对象，参数均取默认值。5种方法的重排耗时跨越近4个数量级：SpOrder-CSG和Clusterwise的中位耗时在0.3 s以内，而ACC、DTC-TCA和Groot需要1至3 min，最慢的单个矩阵接近1 h。基准同时实现了随机、度数排序、Gray码排序、RCM、AMD、ND、SlashBurn[20]和图划分等8种经典方法" + ("，第3.9节将其与上述方法对比。" if CLASSIC_DONE else "的接口，其全量对比将另文报告。"))

# ---------------------------------------------------------------- 2
heading("2 评测基准设计")
heading("2.1 统一的数据与重排接口")
para("Reorder-Bench由4个相互独立的组件构成。（1）矩阵与特征组件把公开矩阵转为结构与数值分离的压缩格式，以“矩阵名、重排方法、参数哈希”三元组唯一标识一个矩阵变体，重排后只保存置换向量、读取时再合成矩阵，避免为每种排序复制一份矩阵；它还提供带宽、轮廓、行长基尼系数、TC块数、窗口列数和列重用距离等20余项结构指标。（2）重排组件把各方法统一封装为“输入压缩稀疏行（compressed sparse row，CSR）矩阵、输出置换向量”的接口，参数写入统一的方法目录并据此生成哈希，保证同一组参数的结果可追溯、可复用；每次重排在独立子进程中运行并设置超时，记录墙钟耗时。（3）算子组件以“源码内置加薄封装”的方式接入第三方核函数，把预处理和计算分开，只用GPU事件计时计算阶段。（4）分析组件把时间、重排耗时和结构指标合并，计算下文的各项指标。接入一个新方法或新核函数只需编写一个薄封装。")
heading("2.2 计时协议与评价指标")
para("所有核函数先预热30次，再连续执行100次取平均。加速比定义为同一核函数、同一稠密列数下原始矩阵与重排后矩阵的单次耗时之比，大于1表示变快。胜率是加速比大于1的情形所占比例。为衡量开销，本文定义**回本调用次数**为重排耗时除以每次调用节省的时间，即调用多少次之后节省的时间才能抵消重排耗时；若重排后变慢则记为无穷大。进一步地，给定调用次数，把“重排耗时加上该次数乘以单次耗时”作为总耗时，在原始顺序和5种重排中取最小者，统计各排序成为最优的比例，称为**总耗时最优占比**。这一指标把“快多少”和“值不值”放进同一张图中。")
heading("2.3 实验平台与数据集")
info = pd.read_csv(D / "datasets/min60_matrix_info.csv")
g = info.groupby("category")
cat_rows = []
for cat, zh in [("scientific_computing", "科学与工程计算\nScientific computing"), ("graph", "图与网络\nGraphs and networks")]:
    x = g.get_group(cat)
    cat_rows.append([zh, len(x), x.kind.nunique(), f"{x.rows.min()/1e4:.1f}～{x.rows.max()/1e4:.0f}",
                     f"{x.nnz.min()/1e6:.1f}～{x.nnz.max()/1e6:.1f}", f"{x.nnz.median()/1e6:.2f}", f"{x.nnz_per_row.median():.1f}"])
cat_rows.append(["合计\nTotal", len(info), info.kind.nunique(), f"{info.rows.min()/1e4:.1f}～{info.rows.max()/1e4:.0f}",
                 f"{info.nnz.min()/1e6:.1f}～{info.nnz.max()/1e6:.1f}", f"{info.nnz.median()/1e6:.2f}", f"{info.nnz_per_row.median():.1f}"])
para("实验在NVIDIA GH200 480GB超级芯片上完成，其GPU为Hopper架构（96 GB高带宽显存），中央处理器为72核Arm Neoverse V2；软件环境为CUDA 12.4和PyTorch 2.4。矩阵取自SuiteSparse公开矩阵集[21]：先选出非零元不少于100万的方阵，再保留5种重排方法都能在1 h内完成的矩阵，共300个，统计见表2。SpMM核函数包括厂商库cuSPARSE[22]和5个TC核函数（Acc-SpMM及其负载均衡版本、DTC-SpMM、FlashSparse、Voltrix，图中负载均衡版本记为Acc-SpMM-B），稠密矩阵列数取32、64、128、256和512；SpMV核函数包括cuSPARSE的3种算法和基于TC的DASP。SpMM共300×5×6×5＝45 000组，SpMV共6 000组，覆盖率均为100%。")
table3(["类别\nCategory", "矩阵数\nCount", "应用领域数\nDomains", "行数/万\nRows/10⁴", "非零元数/百万\nNonzeros/10⁶", "非零元中位数/百万\nMedian nnz/10⁶", "平均行长中位数\nMedian nnz per row"],
       cat_rows, "表2 测试矩阵集统计", "Table 2 Statistics of the matrix collection", widths=[3.0, 1.4, 1.8, 2.0, 2.4, 2.6, 2.6])

# ---------------------------------------------------------------- 3 results
sm = pd.read_csv(D / "spmm/spmm_summary_by_method.csv").set_index("reorder_method")
sv = pd.read_csv(D / "spmv/spmv_summary_by_method.csv").set_index("reorder_method")
heading("3 结果与分析")
heading("3.1 重排后算子普遍变快但幅度有限")
para("图2a给出每种方法在每个核函数上的几何平均加速比和胜率。总体而言，重排能让SpMM变快，但幅度不大：ACC、DTC-TCA、Clusterwise和SpOrder-CSG的几何平均加速比分别为1.18、1.14、1.13和1.09倍，胜率均在76%至79%之间；Groot为0.98倍，约38%的情形变慢超过5%。核函数之间的差异更明显：5个TC核函数的平均加速比为1.09至1.15倍，而cuSPARSE只有1.02倍，说明按块计算的核函数对非零元排列更敏感。图2b的累积分布显示，加速比集中在1至1.5倍之间，少数矩阵可达4倍以上，同时每种方法都存在明显变慢的矩阵，因此“总体加速”并不意味着“对每个矩阵都有益”。")
figure("fig2_speedup", "图2 SpMM加速比总览", "Fig.2 Overview of SpMM speedup")
heading("3.2 加速最高的方法回本最慢")
para("只看加速比会忽略重排的代价。图3a把每个矩阵的重排耗时与其在TC核函数上的平均加速比画在一起：5种方法的加速中心都在约1.0至1.2倍之间，但耗时中心从约0.03 s跨到约200 s。图3b给出回本调用次数的累积分布。SpOrder-CSG和Clusterwise的中位回本次数约为1.5×10³和7.6×10³次，ACC、Groot和DTC-TCA则分别需要约1.2×10⁶、3.6×10⁶和3.9×10⁶次，相差约3个数量级。以GCN训练常见的200轮为参照，只有SpOrder-CSG能在约13%的情形内回本，Clusterwise不到1%；调用1万次时，SpOrder-CSG和Clusterwise分别有63%和45%的情形回本，而ACC、DTC-TCA和Groot几乎都无法回本。表3汇总了两类算子的主要指标。")
figure("fig3_cost_benefit", "图3 重排开销与收益", "Fig.3 Reordering cost versus benefit")
def _be(v):
    e = int(np.floor(np.log10(v)))
    return f"{v/10**e:.1f}×10^{e}"
rows3 = []
for m, name in [("acc", "ACC"), ("dtc-tca", "DTC-TCA"), ("groot-py", "Groot"), ("clusterwise-hier", "Clusterwise"), ("sporder-csg", "SpOrder-CSG")]:
    a, b = sm.loc[m], sv.loc[m]
    rows3.append([name, f"{a.speedup_geomean:.3f}", f"{a.win_rate*100:.1f}", f"{a.loss_rate_5pct*100:.1f}", _be(a.breakeven_median_finite),
                  f"{b.speedup_geomean:.3f}", f"{b.win_rate*100:.1f}", _be(b.breakeven_median_finite)])
table3(["方法\nMethod", "SpMM几何平均\n加速比/倍", "SpMM\n胜率/%", "SpMM变慢\n超过5%占比/%", "SpMM中位\n回本次数/次", "SpMV几何平均\n加速比/倍", "SpMV\n胜率/%", "SpMV中位\n回本次数/次"],
       rows3, "表3 各重排方法在SpMM与SpMV上的收益与回本次数", "Table 3 Benefit and break-even calls of each method on SpMM and SpMV",
       widths=[2.1, 2.0, 1.5, 2.0, 2.1, 2.0, 1.5, 2.1],
       note="注：回本次数只统计变快的情形；SpMM含6个核函数和5种列数，SpMV含4个核函数。")
heading("3.3 调用规模决定最优选择")
para("图4把收益和开销合在一起，回答“调用N次时应该用哪种排序”。对SpMM，调用100次时92%的情形以不重排为最优，1 000次时仍有65%；调用次数达到1万至10万次时，SpOrder-CSG和Clusterwise成为最常见的最优选择，合计占69%至85%；只有在调用1 000万次以上时，加速最高的ACC才成为占比最大的最优选择（约30%）。SpMV的格局更偏向不重排：调用1万次时84%的情形仍以原始顺序最优，重型方法几乎从未胜出。这说明“选哪种重排”首先取决于这个矩阵要被用多少次，而不是哪种方法的加速比最高。")
figure("fig4_best_vs_calls", "图4 不同调用次数下总耗时最优的排序占比", "Fig.4 Share of orderings that minimize total time versus number of calls")
heading("3.4 TC块数的减少解释了加速来源")
para("为解释加速从何而来，本文对原始矩阵和5种重排后的全部1 800个矩阵变体计算了结构指标，并与加速比做Spearman秩相关分析。如图5a所示，重排后TC块数与原始TC块数之比和加速比几乎落在一条直线上：块数减少一半，加速约为2倍；块数增加，则相应变慢。图5b显示，在所有TC核函数上，TC块数比值与加速比的相关系数为−0.74至−0.91，窗口列数与之相当；传统的带宽和轮廓指标相关性只有−0.30至−0.57。即使对cuSPARSE，TC块数比值的相关系数也达到−0.69，说明行窗口内列的复用是这类矩阵的共同瓶颈。从各方法看，ACC、DTC-TCA、Clusterwise、SpOrder-CSG和Groot使TC块数的几何平均分别降至原来的0.75、0.77、0.81、0.85和0.95倍，与其加速比排序一致。")
figure("fig5_structure", "图5 结构指标变化与加速比的关系", "Fig.5 Relationship between structural change and speedup")
heading("3.5 端到端应用中开销往往大于收益")
para(f"为把回本次数落到真实场景，本文在60个图上测量了两类应用的总耗时（含重排、置换和核函数预处理）。GCN训练200轮的结果见图6a：除Groot外，各方法使每轮训练耗时的几何平均加速1.02至1.15倍，但计入重排开销后，只有SpOrder-CSG大致持平（{N['csg_lo']:.3f}至{N['csg_hi']:.3f}倍，在{N['csg_fast_lo']:.0f}%至{N['csg_fast_hi']:.0f}%的图上变快，中位回本轮数为{N['csg_be_lo']:.0f}至{N['csg_be_hi']:.0f}轮）；Clusterwise为{N['cw_lo']:.2f}至{N['cw_hi']:.2f}倍；ACC、DTC-TCA和Groot的端到端加速比都不超过{N['heavy_max']:.2f}倍，即总耗时增加了50倍以上。PageRank迭代100次的情况更不利（图6b）：使用cuSPARSE时单次迭代可加速{N['pr_iter_lo']:.2f}至{N['pr_iter_hi']:.2f}倍，但最快的SpOrder-CSG端到端也只有{N['pr_csg']:.2f}倍，需要约{N['pr_csg_be']/1e4:.1f}万次迭代才能回本；改用基于TC的DASP时，单次迭代在重排后反而慢约5%，端到端比值也都低于1。需要说明的是，部分低精度TC核函数在不同排序下的训练损失存在最多约7%的差异，这是浮点累加顺序变化所致，并非计算错误。")
figure("fig6_e2e", "图6 GCN训练与PageRank的端到端加速比", "Fig.6 End-to-end speedup of GCN training and PageRank")
heading("3.6 稠密列数和算子类型的影响")
para("稠密矩阵列数对结论影响不大（图7a）：列数为32至256时各方法的相对排序保持不变，总体几何平均加速比稳定在1.10至1.11倍；列数为512时略降到1.08倍，这是因为列数越大，稠密矩阵的读取越占主导，非零元排列带来的差异被摊薄。")
para("SpMV的收益则普遍小于SpMM（表3）：5种方法的几何平均加速比为0.95至1.05倍，总体仅1.02倍，4个核函数之间差异也很小。图7b比较同一矩阵在两类算子上的加速比（均用cuSPARSE），两者的秩相关系数为0.46，且在SpMM上变快的矩阵，其SpMV加速幅度大多更小。原因在于SpMV每个非零元只参与一次乘加，向量访问的局部性改善带来的收益有限；而SpMM中每个非零元要与稠密矩阵的一整行相乘，排列方式影响的是整行数据的复用。因此，SpMM上得出的“值得重排”结论不能直接推广到SpMV。")
figure("fig7_dim_spmv", "图7 稠密矩阵列数及算子类型对加速比的影响", "Fig.7 Effect of dense width and operator type on speedup")
heading("3.7 测量稳定性")
rows5 = []
kn = {"cusparse-spmm": "cuSPARSE", "acc-spmm": "Acc-SpMM", "acc-spmm-balance": "Acc-SpMM平衡版", "dtc-spmm": "DTC-SpMM",
      "flashsparse": "FlashSparse", "voltrix": "Voltrix", "cusparse-spmv": "cuSPARSE默认", "cusparse-spmv-alg1": "cuSPARSE算法1",
      "cusparse-spmv-alg2": "cuSPARSE算法2", "dasp-f64": "DASP"}
for _, r in stab.iterrows():
    rows5.append(["SpMM" if r.kind == "spmm" else "SpMV", kn[r.kernel], f"{r.cv_median*100:.2f}", f"{r.cv_p90*100:.2f}", f"{r.frac_cv_below_2pct*100:.1f}"])
para(f"为确认上述差异不是测量噪声，本文随机抽取30个矩阵，对原始顺序和SpOrder-CSG两种排序在全部核函数上独立重复测量5次（SpMM列数取128），计算单次耗时的变异系数（标准差与均值之比）。如表4所示，SpMM各核函数变异系数的中位数为{N['stab_spmm_cv_lo']:.1f}%至{N['stab_spmm_cv_hi']:.1f}%，除Voltrix外至少{N['stab_spmm_frac_wo']:.0f}%的情形低于2%；5次重复间加速比的标准差中位数仅为{N['sp_std_m']:.1f}%，加速与减速判断出现反复的情形，其平均加速比都在1±{N['incons']:.0f}%以内。SpMV单次耗时只有数十微秒，波动明显更大，变异系数中位数约为{N['stab_spmv_cv_lo']:.1f}%至{N['stab_spmv_cv_hi']:.1f}%，加速比标准差中位数为{N['sp_std_v']:.1f}%，因此SpMV上小于5%的差异不宜单独解读。本文的主要结论依赖的是5%以上的加速和数量级上的回本差别，远大于测量波动。")
table3(["算子\nOperator", "核函数\nKernel", "变异系数中位数/%\nMedian CV/%", "变异系数90分位/%\nCV P90/%", "变异系数低于2%占比/%\nShare CV<2%/%"],
       rows5, "表4 重复测量的变异系数", "Table 4 Coefficient of variation over repeated runs", widths=[1.8, 3.2, 3.0, 3.0, 3.4])

heading("3.8 参数敏感性")
para("表1中各方法均使用默认参数。为检验结论是否依赖参数选择，本文整理了已有的参数扫描数据（图8）。SpOrder-CSG在候选邻居数、过采样倍数和分段大小的24组组合下，于300个矩阵上的几何平均加速比为0.99至1.10倍，重排耗时中位数为17至83 ms；默认参数（自动分段）的加速比为1.09倍、耗时25 ms，位于收益与耗时权衡的前沿附近，加速比最高的组合只多出约1%，耗时却为默认值的2.3倍。在矩阵DD上，DTC-TCA的16组参数使TC块数降至原来的0.78至0.92，耗时在82至216 s之间变化，耗时更长并不意味着块数更少；Groot的5组近邻数设置则都使TC块数增加约50%。可见参数主要改变开销，而不改变收益的量级，调参不会改变第3.2节“回本次数相差数个数量级”的结论。")
figure("fig8_sensitivity", "图8 重排参数对开销与收益的影响", "Fig.8 Effect of reordering parameters on cost and benefit")

if CLASSIC_DONE:
    heading("3.9 与经典重排方法的对比")
    zh = {"random": "随机", "degree": "度数排序", "rcm": "RCM", "gray": "Gray码", "amd": "AMD", "gp": "图划分",
          "slashburn": "SlashBurn", "nd": "ND", "acc": "ACC", "dtc-tca": "DTC-TCA", "groot-py": "Groot",
          "clusterwise-hier": "Clusterwise", "sporder-csg": "SpOrder-CSG"}
    c = CLS.set_index("method")
    cl = c[c.kind == "classic"].drop(index="random", errors="ignore")
    best = cl.speedup_gm_tc.idxmax()
    fast = cl[cl.reorder_ms_median < 1000]
    para(f"为回答“新方法比经典方法好多少”，本文对8种经典方法在{CLS_N}个矩阵上补测了稠密列数为128时的SpMM（表5，近期方法在同一矩阵子集上统计）。"
         f"随机排序使TC核函数平均变为原来的{c.loc['random', 'speedup_gm_tc']:.2f}倍，说明原始顺序本身已含有相当的局部性。"
         f"经典方法中TC加速比最高的是{zh[best]}（{cl.loc[best, 'speedup_gm_tc']:.2f}倍），"
         f"重排耗时中位数低于1 s的经典方法有{len(fast)}种，其TC加速比为{fast.speedup_gm_tc.min():.2f}至{fast.speedup_gm_tc.max():.2f}倍；"
         f"同等量级耗时的SpOrder-CSG和Clusterwise分别为{c.loc['sporder-csg', 'speedup_gm_tc']:.2f}和{c.loc['clusterwise-hier', 'speedup_gm_tc']:.2f}倍，"
         f"而耗时高出约3个数量级的ACC为{c.loc['acc', 'speedup_gm_tc']:.2f}倍。"
         f"调用1万次内能回本的情形占比，经典方法最高为{cl.paid_off_within_1e4.max()*100:.0f}%（{zh[cl.paid_off_within_1e4.idxmax()]}），"
         f"SpOrder-CSG为{c.loc['sporder-csg', 'paid_off_within_1e4']*100:.0f}%。"
         f"差别主要体现在稳定性上：{zh[best]}在{cl.loc[best, 'win_rate']*100:.0f}%的情形下获得加速、{cl.loc[best, 'loss_rate_5pct']*100:.0f}%的情形下变慢超过5%，"
         f"SpOrder-CSG和Clusterwise的对应比例分别为{c.loc['sporder-csg', 'win_rate']*100:.0f}%/{c.loc['sporder-csg', 'loss_rate_5pct']*100:.0f}%"
         f"和{c.loc['clusterwise-hier', 'win_rate']*100:.0f}%/{c.loc['clusterwise-hier', 'loss_rate_5pct']*100:.0f}%。"
         f"可见以带宽为目标的经典排序能部分改善TC块结构，但不如直接以块相似度为目标的方法稳健。")
    rows6c = []
    for m, r in c.iterrows():
        rows6c.append([zh[m], "经典" if r.kind == "classic" else "近期", f"{r.reorder_ms_median/1e3:.3f}" if r.reorder_ms_median < 1e4 else f"{r.reorder_ms_median/1e3:.0f}",
                       f"{r.speedup_gm_tc:.3f}", f"{r.speedup_gm_cusparse:.3f}", f"{r.win_rate*100:.1f}",
                       _be(r.breakeven_median_finite) if np.isfinite(r.breakeven_median_finite) else "—", f"{r.paid_off_within_1e4*100:.1f}"])
    table3(["方法\nMethod", "类别\nType", "重排耗时中位数/s\nMedian time/s", "TC核函数加速比/倍\nTC speedup", "cuSPARSE加速比/倍\ncuSPARSE speedup",
            "胜率/%\nWin rate/%", "中位回本次数/次\nMedian break-even", "1万次内回本/%\nPaid off in 10⁴/%"],
           rows6c, "表5 经典与近期重排方法对比（SpMM，稠密列数128）", "Table 5 Classic versus recent orderings (SpMM, N=128)",
           widths=[2.0, 1.2, 2.2, 2.0, 2.0, 1.5, 2.2, 2.0])

    sd = pd.read_csv(D / "classic/spmm_classic_vs_modern_by_dim.csv").pivot_table(index="method", columns="feature_dim", values="speedup_gm")
    sv = pd.read_csv(D / "classic/spmv_classic_vs_modern_by_dim.csv").set_index("method")
    ge = pd.concat([pd.read_csv(D / "classic/e2e_gcn_classic_summary.csv"), gcn])
    ge = ge.groupby("method").agg(ep=("epoch_speedup_gm", gm), lo=("e2e_speedup_gm", "min"), hi=("e2e_speedup_gm", "max"),
                                  flo=("e2e_faster_frac", "min"), fhi=("e2e_faster_frac", "max"), rt=("reorder_ms_median", "median"))
    pe = pd.concat([pd.read_csv(D / "classic/e2e_pagerank_classic_summary.csv"), pr])
    pe = pe[pe.kernel == "cusparse-spmv"].set_index("method")
    top = ["rcm", "amd", "gp"]
    rng = lambda m: f"{sd.loc[m].min():.2f}至{sd.loc[m].max():.2f}"
    svc = sv[sv.kind == "classic"]
    para(f"在其他稠密列数上，本文只对列数128时表现最好的RCM、AMD和图划分补测了SpMM。列数为32至512时，三者在6个核函数上的几何平均加速比分别为"
         f"{rng('rcm')}、{rng('amd')}和{rng('gp')}倍，同条件下SpOrder-CSG为{rng('sporder-csg')}倍，Clusterwise为{rng('clusterwise-hier')}倍。"
         f"经典方法随列数的变化不超过{max(sd.loc[m].max() - sd.loc[m].min() for m in top):.2f}倍，并与近期方法一样在列数512时略有下降，结论与列数128时一致。SpMV上（表6），经典方法的几何平均加速比为{svc.speedup_gm.min():.2f}至{svc.speedup_gm.max():.2f}倍，"
         f"最好的AMD和RCM约为{sv.loc['rcm', 'speedup_gm']:.2f}倍，与近期方法相当，但胜率只有{sv.loc['amd', 'win_rate']*100:.0f}%和{sv.loc['rcm', 'win_rate']*100:.0f}%，"
         f"低于SpOrder-CSG的{sv.loc['sporder-csg', 'win_rate']*100:.0f}%；ND和随机排序则分别使SpMV变为原来的{sv.loc['nd', 'speedup_gm']:.2f}和{sv.loc['random', 'speedup_gm']:.2f}倍。")
    heavy_cl = ge.loc[["amd", "gp"]]
    cheap = ge.loc[["degree", "gray", "random"]]
    pcl = pe.loc[[m for m in pe.index if m in c.index and c.loc[m, "kind"] == "classic"]]
    para(f"端到端应用中，RCM表现突出，它在60个图上的重排耗时中位数仅约{ge.loc['rcm', 'rt']:.0f} ms。GCN训练200轮时，RCM在6个核函数上的每轮加速比几何平均为{ge.loc['rcm', 'ep']:.2f}倍，"
         f"计入全部开销后的端到端加速比为{ge.loc['rcm', 'lo']:.2f}至{ge.loc['rcm', 'hi']:.2f}倍，在{ge.loc['rcm', 'flo']*100:.0f}%至{ge.loc['rcm', 'fhi']*100:.0f}%的图上变快，"
         f"在每个核函数上都仅次于SpOrder-CSG（{ge.loc['sporder-csg', 'lo']:.2f}至{ge.loc['sporder-csg', 'hi']:.2f}倍），优于Clusterwise（{ge.loc['clusterwise-hier', 'lo']:.2f}至{ge.loc['clusterwise-hier', 'hi']:.2f}倍）。"
         f"AMD和图划分的每轮加速与RCM相近，但重排耗时约{heavy_cl.rt.min()/1e3:.2f}至{heavy_cl.rt.max()/1e3:.2f} s，端到端只有{heavy_cl.lo.min():.2f}至{heavy_cl.hi.max():.2f}倍；"
         f"度数排序、Gray码和随机排序耗时极短，却使每轮训练变慢，端到端为{cheap.lo.min():.2f}至{cheap.hi.max():.2f}倍。"
         f"PageRank迭代100次时，所有经典方法的端到端加速比都低于1（cuSPARSE上为{pcl.e2e_speedup_gm.min():.3f}至{pcl.e2e_speedup_gm.max():.2f}倍），且耗时越短的排序损失越小。"
         f"总体而言，RCM是兼顾开销与收益的最佳经典基线，在端到端场景中可与轻量级的近期方法相比，但在单个算子上的胜率仍明显低于直接以块相似度为目标的方法。")
    rows6e = []
    for m in c.index:
        rows6e.append([zh[m], "经典" if c.loc[m, "kind"] == "classic" else "近期", f"{sv.loc[m, 'speedup_gm']:.3f}", f"{sv.loc[m, 'win_rate']*100:.1f}",
                       f"{ge.loc[m, 'ep']:.3f}", f"{ge.loc[m, 'lo']:.3f}～{ge.loc[m, 'hi']:.3f}", f"{ge.loc[m, 'flo']*100:.0f}～{ge.loc[m, 'fhi']*100:.0f}",
                       f"{pe.loc[m, 'e2e_speedup_gm']:.3f}"])
    table3(["方法\nMethod", "类别\nType", "SpMV加速比/倍\nSpMV speedup", "SpMV胜率/%\nSpMV win rate/%", "GCN每轮加速比/倍\nPer-epoch speedup",
            "GCN端到端加速比/倍\nGCN end-to-end", "GCN变快图占比/%\nGraphs faster/%", "PageRank端到端/倍\nPageRank end-to-end"],
           rows6e, "表6 经典与近期重排方法在SpMV和端到端应用中的表现", "Table 6 Classic versus recent orderings on SpMV and end-to-end applications",
           widths=[2.0, 1.1, 1.9, 1.8, 2.0, 2.6, 2.0, 2.0],
           note="注：SpMV为300个矩阵、4个核函数的几何平均；GCN训练200轮，范围为6个核函数间的最小与最大值；PageRank迭代100次，使用cuSPARSE。")

# ---------------------------------------------------------------- 4 discussion
dt = pd.read_csv(D / "selection/decision_table.csv").set_index("leaf")
heading("4 选型规则与建议")
heading("4.1 只依赖原始矩阵特征的选型规则")
para("实际使用时，人们希望在重排之前就判断它是否有益。本文以“5种方法中最好者在5个TC核函数上的几何平均加速比不低于1.05倍”作为“重排有益”的标准（300个矩阵中占82%），只用原始矩阵的6项特征训练深度为2的决策树。单特征分析表明，归一化列重用距离（列重用距离除以非零元数和行数）和TC块填充率最具区分力，受试者工作特征曲线下面积（area under the curve，AUC）均为0.80，归一化带宽为0.78，矩阵规模几乎无区分力。决策树在5折20次重复交叉验证中的准确率为0.866，高于全判“有益”的基线0.817。图9画出了由两条阈值划分的3个区域，表" + str(TD) + "给出各区域在不同调用规模下的推荐。")
figure("fig9_decision", "图9 基于原始矩阵特征的选型区域", "Fig.9 Decision regions based on features of the original matrix", width_cm=11.5)
lab = {"ORIGIN": "不重排", "sporder-csg": "SpOrder-CSG", "clusterwise-hier": "Clusterwise", "acc": "ACC"}
rows6 = []
for leaf, zh, rule in [(1, "A", "重用距离≤6.5×10⁻⁴"), (3, "B", "重用距离>6.5×10⁻⁴且带宽≤0.029"), (4, "C", "重用距离>6.5×10⁻⁴且带宽>0.029")]:
    r = dt.loc[leaf]
    rows6.append([zh, rule, int(r.n), f"{r.helps_frac*100:.0f}", f"{r.best_speedup_gm:.2f}",
                  f"{lab[r['best_at_1e+03']]}（{r['best_at_1e+03_share']*100:.0f}%）",
                  f"{lab[r['best_at_1e+05']]}（{r['best_at_1e+05_share']*100:.0f}%）",
                  f"{lab[r['best_at_1e+07']]}（{r['best_at_1e+07_share']*100:.0f}%）"])
table3(["区域\nRegion", "判定条件（归一化）\nRule (normalized)", "矩阵数\nCount", "有益占比/%\nBeneficial/%", "最优加速比/倍\nBest speedup", "调用10³次\n10³ calls", "调用10⁵次\n10⁵ calls", "调用10⁷次\n10⁷ calls"],
       rows6, f"表{TD} 分区域、分调用规模的重排推荐", f"Table {TD} Recommended ordering by region and call count",
       widths=[1.2, 4.0, 1.3, 1.6, 1.8, 2.2, 2.3, 2.3],
       note="注：括号内为该排序在该区域所有核函数与列数组合中成为总耗时最优的比例。")
heading("4.2 对不同使用者的建议")
para("（1）对应用开发者：先估计同一矩阵会被调用多少次。若只有几百次（如一次性求解、少量训练轮次），默认不重排；若在1万至100万次之间（如多轮训练、长时间迭代），优先选用SpOrder-CSG或Clusterwise这类亚秒级方法；只有在矩阵结构固定、需调用千万次以上（如线上推理服务反复使用同一张图）时，才值得使用ACC等重型方法，并应把置换结果缓存复用。（2）对核函数与库开发者：TC块数和窗口列数是比带宽更直接的优化目标，可以在库中把它们作为是否触发重排的快速判据，必要时内置轻量重排。（3）对重排方法研究者：评测时应同时报告重排耗时和回本次数，并说明是否计入预处理和格式转换；在GPU上并行化重排过程（如SpOrder-CSG）是缩短回本周期最有效的手段。")
heading("4.3 局限性")
para("本文实验只在一种GPU平台上完成，其他架构上的绝对数值可能不同，但“收益幅度有限而开销差别巨大”这一结论主要来自数量级差异，预计具有一定普适性。被测方法均使用默认参数，针对单个矩阵调参可能带来更高收益，但也会进一步增加开销。" + ("经典方法在其他稠密列数上只测量了RCM、AMD和图划分3种，其余5种在列数128时已普遍慢于原始顺序。" if CLASSIC_DONE else "经典重排方法的接口已经实现并完成了耗时验证，全量对比数据将随基准一同发布。"))

# ---------------------------------------------------------------- 5 conclusion
heading("5 结论与展望")
para("本文构建了统一的稀疏矩阵重排序评测基准，在300个矩阵、10个GPU核函数和两类应用上系统评估了5种近期和8种经典重排方法。结果表明：重排能使TC核函数上的SpMM平均快约10%至18%，但对SpMV的作用很小；各方法回本所需调用次数相差约3个数量级，调用次数有限时不重排往往最优；TC块数的减少是加速的主要来源，并可据此在重排前预判收益；经典方法中RCM综合表现最好、在端到端场景中具有竞争力，但稳定性不及以块相似度为目标的轻量方法。未来工作包括：在更多GPU架构和中央处理器平台上扩展测量；纳入更多新提出的重排方法；探索在核函数内部融合轻量重排，以及根据矩阵特征和调用规模自动选择排序的机制。")

heading("利益冲突声明")
para("SpOrder-CSG由作者团队开发，本文对其与其他方法采用相同的评测流程和默认参数，未做针对性调优。")
heading("数据与代码可用性")
para("本文的原始测量数据、派生数据表、绘图与统计脚本已整理于Reorder-Benchmark仓库，拟提交至科学数据银行（ScienceDB）并申请数字对象唯一标识符：【DOI待分配】。")

# ---------------------------------------------------------------- references
heading("参考文献")
REFS = [
    "KIPF T N, WELLING M. Semi-supervised classification with graph convolutional networks[C]//Proceedings of the 5th International Conference on Learning Representations. Toulon, 2017.",
    "PAGE L, BRIN S, MOTWANI R, et al. The PageRank citation ranking: bringing order to the web[R]. Stanford: Stanford InfoLab, 1999.",
    "BELL N, GARLAND M. Implementing sparse matrix-vector multiplication on throughput-oriented processors[C]//Proceedings of the Conference on High Performance Computing Networking, Storage and Analysis. Portland: ACM, 2009: 1-11.",
    "YANG C, BULUÇ A, OWENS J D. Design principles for sparse matrix multiplication on the GPU[C]//Euro-Par 2018: Parallel Processing. Turin: Springer, 2018: 672-687.",
    "FAN R B, WANG W, CHU X W. DTC-SpMM: bridging the gap in accelerating general sparse matrix multiplication with Tensor Cores[C]//Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3. La Jolla: ACM, 2024: 253-267.",
    "ZHAO H S, LI S, WANG J H, et al. Acc-SpMM: accelerating general-purpose sparse matrix-matrix multiplication with GPU Tensor Cores[C]//Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming. Las Vegas: ACM, 2025: 326-338.",
    "SHI J L, LI S G, XU Y X, et al. FlashSparse: minimizing computation redundancy for fast sparse matrix multiplications on Tensor Cores[C]//Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming. Las Vegas: ACM, 2025.",
    "XIA Y Q, WANG W H, YANG D L, et al. Voltrix: sparse matrix-matrix multiplication on Tensor Cores with asynchronous and balanced kernel optimization[C]//2025 USENIX Annual Technical Conference. Boston: USENIX Association, 2025: 699-714.",
    "LU Y C, LIU W F. DASP: specific dense matrix multiply-accumulate units accelerated general sparse matrix-vector multiplication[C]//Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis. Denver: ACM, 2023: 73.",
    "CUTHILL E, MCKEE J. Reducing the bandwidth of sparse symmetric matrices[C]//Proceedings of the 24th National Conference of the ACM. New York: ACM, 1969: 157-172.",
    "AMESTOY P R, DAVIS T A, DUFF I S. An approximate minimum degree ordering algorithm[J]. SIAM Journal on Matrix Analysis and Applications, 1996, 17(4): 886-905.",
    "GEORGE A. Nested dissection of a regular finite element mesh[J]. SIAM Journal on Numerical Analysis, 1973, 10(2): 345-363.",
    "KARYPIS G, KUMAR V. A fast and high quality multilevel scheme for partitioning irregular graphs[J]. SIAM Journal on Scientific Computing, 1998, 20(1): 359-392.",
    "WEI H, YU J X, LU C, et al. Speedup graph processing by graph ordering[C]//Proceedings of the 2016 International Conference on Management of Data. San Francisco: ACM, 2016: 1813-1828.",
    "ARAI J, SHIOKAWA H, YAMAMURO T, et al. Rabbit order: just-in-time parallel reordering for fast graph analysis[C]//2016 IEEE International Parallel and Distributed Processing Symposium. Chicago: IEEE, 2016: 22-31.",
    "CHEN Y, XIE J, TENG S, et al. Groot: graph-centric row reordering with tree for sparse matrix multiplications on Tensor Cores[C]//Proceedings of the 20th European Conference on Computer Systems. Rotterdam: ACM, 2025: 803-817.",
    "ISLAM A A R, XU H, DAI D, et al. Improving SpGEMM performance through matrix reordering and cluster-wise computation[EB/OL]. arXiv: 2507.21253, 2025.",
    "BALAJI V, LUCIA B. When is graph reordering an optimization? Studying the effect of lightweight graph reordering across applications and input graphs[C]//2018 IEEE International Symposium on Workload Characterization. Raleigh: IEEE, 2018: 203-214.",
    "TROTTER J D, EKMEKÇIBAŞI S, LANGGUTH J, et al. Bringing order to sparsity: a sparse matrix reordering study on multicore CPUs[C]//Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis. Denver: ACM, 2023.",
    "LIM Y, KANG U, FALOUTSOS C. SlashBurn: graph compression and mining beyond caveman communities[J]. IEEE Transactions on Knowledge and Data Engineering, 2014, 26(12): 3077-3089.",
    "DAVIS T A, HU Y F. The University of Florida sparse matrix collection[J]. ACM Transactions on Mathematical Software, 2011, 38(1): 1-25.",
    "NVIDIA Corporation. cuSPARSE library documentation[EB/OL]. [2026-10-14]. https://docs.nvidia.com/cuda/cusparse/.",
]
for i, r in enumerate(REFS, 1):
    p = para(f"[{i}] ", CAP_PT, indent=False, line=1.15)
    p.runs[0].font.superscript = False
    _font(p.add_run(r), CAP_PT)

# ---------------------------------------------------------------- author info
heading("作者简介与贡献度说明")
para("【第一作者姓名】，【单位】，【职务/职称/学位】，主要研究方向为高性能稀疏计算。本文贡献：搭建评测基准，完成实验与数据分析，撰写论文。", BODY_PT - 1)
para("【NAME Xing】, 【Affiliation】, 【Title】. Research interests: high-performance sparse computation. Contribution: building the benchmark, conducting experiments and analysis, and writing the manuscript.", BODY_PT - 1)
para("E-mail：【邮箱】", BODY_PT - 1)
para("【通信作者姓名】，【单位】，【职务/职称/学位】，主要研究方向为【方向】。本文贡献：提出研究问题，指导实验设计并修改论文。", BODY_PT - 1)
para("【NAME Xing】, 【Affiliation】, 【Title】. Research interests: 【topics】. Contribution: proposing the research question, supervising the experimental design and revising the manuscript.", BODY_PT - 1)
para("E-mail：【邮箱】", BODY_PT - 1)

doc.save(OUT)


def count_chars(path):
    d = Document(path)
    txt = "".join(p.text for p in d.paragraphs)
    zh = len(re.findall(r"[\u4e00-\u9fff]", txt))
    return zh, len(txt)


zh = "".join(v for _, v in ABS_ZH)
en = " ".join(v for _, v in ABS_EN)
print("saved", OUT)
print("中文摘要字数", len(re.sub(r"\s", "", zh)), "英文摘要词数", len(en.split()))
print("全文汉字数/总字符", count_chars(OUT))
