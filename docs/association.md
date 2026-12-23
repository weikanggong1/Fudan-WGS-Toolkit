# 从 PLINK 缓存做多表型关联分析

[`run_fast_wgs`](../fudan_wgs_toolkit/fast_glm/workflow.py) 在单张 GPU 上按指定顺序扫描常染色体。默认仅做基因集合检验，连续表型报告 STAAR-O，二分类表型报告 STAAR-B。可同时输出单点得分检验。模型假设样本独立，不使用 GRM。已有同序矩阵或需要多卡分配染色体时，见[底层接口与多卡示例](matched_genes.md)。

```mermaid
flowchart TD
    A[缓存中的染色体样本表] --> C[按 FID 和 IID 匹配]
    B[协变量和表型 CSV] --> C
    C --> D[按样本和设计矩阵分组]
    D --> E[连续表型预处理与线性零模型]
    D --> F[二分类表型预处理与逻辑零模型]
    D --> G[组内位点质控和剂量插补]
    E --> H[分批检验]
    F --> H
    G --> H
    H --> I[基因集合主检验与子检验]
    H --> J[单点得分与效应估计]
    I --> K[分块写出与校验]
    J --> K
```

## 准备输入

在 Linux 下按[项目安装说明](../README.md)准备 CUDA、编译器与 Python 环境。在 [`prepare_WGS_data`](wgs_data_preparation.md) 生成的目录中保留 `dataset.json`、各染色体样本映射、基因型帧、位点信息等完整缓存。`gene` 和 `both` 需要制备时启用基因集合分析并提供功能注释、基因目录和启动子区间。`single` 可使用仅含单点数据的缓存。

三类表均为带表头的 UTF-8 CSV，前两列依次是家庭标识 `FID` 和个体标识 `IID`。这两个字符串组成唯一键，前导零有意义。每行一人，列名不重复。下表中的人数均不含表头。

| 文件 | 行数 × 列数 | 从第 3 列开始的内容 |
| --- | --- | --- |
| `covariates.csv` | `N_c × (2 + C)` | `C` 列数值协变量，分类协变量先编码，程序自动加截距 |
| `continuous.csv` | `N_y × (2 + T_y)` | `T_y` 个连续表型，每个表型一列，取有限实数或缺失 |
| `binary.csv` | `N_b × (2 + T_b)` | `T_b` 个二分类表型，每个表型一列，1 表示事件发生，0 表示未发生，也允许缺失 |

数值列支持空项、`NA`、`NaN`、`nan`、`N/A`、`.` 表示缺失。先转换自定义缺失码。各表、各染色体人数与顺序可不同。程序逐染色体取 FAM、协变量表和对应表型表的交集，排除所需协变量缺失者。表中缺少整行的个体不参与该表分析，只有已匹配行中的缺失单元格才会插补。

## Python 调用

将路径替换为本地已有缓存、实际输入表和新结果目录。下面分析两张表的全部表型，按已有 `design.json` 指定的协变量组合拟合。该文件是 JSON 对象，键为实际表型列名，值为协变量表中列名组成的数组。若所有表型都使用全部协变量，可省去读取 JSON 的一行和 `covariates_by_trait` 参数。

```python
import json
from pathlib import Path
from fudan_wgs_toolkit import run_fast_wgs

design = json.loads(Path("/data/design.json").read_text(encoding="utf-8"))
summary = run_fast_wgs(
    prepared_directory="/data/prepared",
    covariate_csv="/data/covariates.csv",
    output_directory="/data/results_python",
    continuous_csv="/data/continuous.csv",
    binary_csv="/data/binary.csv",
    covariates_by_trait=design,
    chromosome=[21, 22],
    analysis="both",
    device=0,
)
for chromosome, result in summary["chromosomes"].items():
    print(chromosome, result["group_sizes"], result["families"])
print(summary["complete"], summary["elapsed_s"])
```

## 命令行调用

`fudan-wgs`、`run-fast-wgs` 和 `python -m fudan_wgs_toolkit` 进入同一函数。下面与 Python 例子使用相同设置，另写一个目录。可用 `fudan-wgs --help` 查看选项。

```bash
fudan-wgs --prepared-directory /data/prepared \
  --covariate-csv /data/covariates.csv \
  --continuous-csv /data/continuous.csv \
  --binary-csv /data/binary.csv \
  --covariates-by-trait /data/design.json \
  --output-directory /data/results_cli --chromosome 21 22 --analysis both --device 0
```

### 参数

Python 仅前三项允许按位置传入。命令行选项加 `--` 并将下划线换成短横线。多值参数用空格分隔。

| Python 参数 | 默认值 | 含义与约束 |
| --- | --- | --- |
| `prepared_directory` | 必填 | 上述完整缓存根目录 |
| `covariate_csv` | 必填 | 协变量 CSV 路径 |
| `output_directory` | 必填 | 新建或空的独占结果目录，与缓存不能互相包含 |
| `continuous_csv` | `None` | 连续表型 CSV 路径，两类表型至少给一份 |
| `binary_csv` | `None` | 二分类表型 CSV 路径。可与连续表型使用同一文件并分别选列 |
| `continuous_traits` | `None` | 连续表型列名或列表，默认该表全部非标识列 |
| `binary_traits` | `None` | 二分类表型列名或列表，默认该表全部非标识列 |
| `covariates_by_trait` | `None` | 表型名到协变量列名列表的字典，CLI 传 JSON 文件路径。未指定的表型使用全部协变量，空列表仅用截距 |
| `chromosome` | `None` | 默认依次使用缓存全部染色体。可指定 1–22 的编号或无重复列表，须在缓存内 |
| `analysis` | `"gene"` | `gene` 集合、`single` 单点、`both` 每条染色体先集合再单点 |
| `continuous_missing` | `"mean"` | `mean` 在该表型可用样本内均值插补，`drop` 按表型删缺失行 |
| `device` | `0` | `CUDA_VISIBLE_DEVICES` 内从零计数的设备编号 |
| `threads` | `16` | 解码与计算线程预算，正整数。基因双流分别分配约 3/4 和 1/4，第三方库和 I/O 可另开线程 |
| `continuous_batch` | `299` | 每个设计每批连续表型数上限，正整数 |
| `binary_batch` | `96` | 每个设计每批二分类表型数上限，正整数。含单点时两类表型每批均至多 32 列 |
| `mask_batch` | `256` | 每块目标集合数，正整数。有关联的错义集合放在同一块，实际数可超过目标 |
| `spa_batch` | `768` | 鞍点近似候选数上限，整数 1–8192 |
| `eigen_cpu_max` | `2048` | 连续检验优先在 CPU 分解的变异数上限，非负整数。大集合在显存允许时使用 GPU |
| `timeout_min_variants` | `20000` | 至少为 2，达到该变异数的集合启用独立进程保护 |
| `mask_timeout_s` | `900` | 每个受保护集合每批的时限，单位秒，须为正有限数。Python 传 `None` 关闭 |
| `resume` | `False` | 命令行追加 `--resume` 校验原目录并继续未完成部分 |

## 从原始表型到 P 值

1. **确定分析人群。** 先匹配行，再处理表型缺失。设计矩阵含截距，标准化协变量并记录常数或线性相关列。设有效样本数为 `N`，保留的设计列数为 `P`，需要 `N > P + 1`。样本相同的表型共享基因型块，设计相同的表型可批处理。相邻染色体样本轴一致时复用已拟合模型。
2. **连续表型。** 对插补或删行后的向量 `y` 做协变量回归，残差按平均秩 `r` 处理并列值。变换为 `Φ⁻¹((r − 3/8)/(N + 1/4)) × sd(y)`，其中 `sd` 用样本标准差。对变换结果用同一设计拟合高斯零模型。效应对应变换后的量纲。
3. **二分类表型。** 缺失单元格一律填 0，需要同时存在两类。逻辑回归以迭代加权最小二乘拟合，最多 100 次，相对偏差收敛容限为 1e−8。常数表型、零模型拟合失败会中止分析。集合超时保护不处理这类错误。
4. **位点和剂量。** 对 PASS 位点按实际样本组要求检出率 ≥ 90%、双侧精确 HWE 检验 P ≥ 1e−100。用非缺失基因型求 ALT 频率，超过 0.5 时翻转至 REF，否则以 ALT 为次要等位基因。`MAF = MAC / (2 × (N − missing))`，缺失次要等位基因剂量填 `2 × MAF`。
5. **集合。** 取 `0 < MAF < 0.01`，每个集合至少两个变异。编码区可含插入缺失，非编码区及 ncRNA 限 SNV 并使用功能注释 PHRED 权重。两组 Beta 权重为 (1,25) 与 (1,1)。连续检验用完整特征谱，二分类负担检验使用 SPA。两类可在不同 CUDA 流上执行，部分稀疏运算、分解和尾概率在 CPU 进行。投影与尾概率等关键步骤使用双精度。
6. **单点。** 要求观测 `MAC ≥ 20`。计算得分与效应估计，二分类在正态近似 P < 0.05 时尝试 SPA。失败后保留正态近似供排查，主 P 值缺失。读取结果时同时检查失败和零方差标记。

## 输出目录与续跑

以下展示两类结果各一个批次。`chrNN` 下的目录依次编码类型、三位样本组号和六位块号，下一级为表型类型和四位批号，编号均从零开始。批号在样本组内分配，不能仅凭目录名推断列名。

```text
results_python/
├── plan.json
├── chr21/
│   ├── gene_000_000000/continuous_0000/
│   │   ├── axis.json
│   │   ├── genes.csv.gz
│   │   └── done.json
│   ├── single_000_000000/binary_0001/
│   │   ├── axis.json
│   │   ├── variants.csv.gz
│   │   ├── single.csv.gz
│   │   ├── single.npy
│   │   └── done.json
│   └── complete.json
└── complete.json
```

- `plan.json` 记录缓存清单、输入 CSV 和代码校验值及分析设置。`.lock` 用于互斥。临时稀疏数据需要可写空间，可预设 `TMPDIR`。
- `axis.json` 记录 `family`、批内列名 `traits`、选列表内列号 `indices`、源样本数 `source_n`、匹配数 `matched_n`、分析人数 `n`、样本顺序摘要 `sample_axis_sha256`、逐列插补数 `imputed`、设计 `design` 和拟合摘要 `fit`。每行结果用零起始 `trait_index` 索引本批 `traits`。
- `done.json` 记录块标识 `tile`、统计 `tests`、文件校验值 `files`。基因块另附 `diagnostics` 和 `skipped`。`guard_*.json` 记录受保护集合的进度。超时、重试仍不收敛、受牵连的错义组合分别标为 `timeout`、`unconverged`、`dependent_missense`，对应行 P 值为 `NA`，汇总时需剔除并单报数量。
- 染色体 `complete.json` 含块凭据摘要 `tiles`、各组人数 `group_sizes` 及相应的 `gene_blocks`、`single_blocks` 数组。没有合格位点时可为零块。`families` 分类型统计有效集合主检验 `genes`、跳过数 `skipped`、有效单点 `single`、`spa_failed` 和 `zero_variance`。
- 根目录 `complete.json` 与 Python 返回字典一致，含标识 `run`、去掉 `tiles` 的 `chromosomes`、`complete` 和本次调用计时 `elapsed_s`。完成标志不保证所有检验有效。续跑沿用原命令并加 `--resume`，检查输入、计划与完成块后补算。输入、分析设置或代码有变化时使用新目录。

### 基因集合表

设本批有 `T` 个表型、`K` 个集合，`genes.csv.gz` 有 `T × K` 行，先表型后集合。前八列依次为 `trait_index`、集合标识 `job_id`、区域类型 `kind`、`Gene name`、功能类别 `Category`、`Chr`、变异数 `#SNV` 和 `cMAC`。编码区的 `#SNV` 可含插入缺失。`cMAC = 2 × N × Σ MAF` 包含均值插补的贡献，可为小数。

| 表型 | 固定 P 值列 |
| --- | --- |
| 连续 | 各权重下的 `SKAT`、`STAAR-S`、`Burden`、`STAAR-B`、`ACAT-V`、`STAAR-A`，另有 `ACAT-O` 和主检验 `STAAR-O`，共 14 列 |
| 二分类 | 各权重下的 `Burden`、`STAAR-B`，另有不带后缀的主检验 `STAAR-B`，共 5 列 |

权重直接附于名称，例如 `Burden(1,25)`、`Burden(1,1)`。基础检验另可带 `-Disruptive` 错义配对子检验或 `-注释通道名` 非编码子检验。空单元格表示该行不适用。读取主检验时按列名选取。

```python
import csv
import gzip
import json
from pathlib import Path

for path in Path("/data/results_python").glob("chr*/gene_*/*/genes.csv.gz"):
    if not (path.parent / "done.json").exists():
        continue
    axis = json.loads((path.parent / "axis.json").read_text(encoding="utf-8"))
    column = "STAAR-O" if axis["family"] == "continuous" else "STAAR-B"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            trait = axis["traits"][int(row["trait_index"])]
            probability = None if row[column] == "NA" else float(row[column])
            # 按 trait、Chr、job_id 汇总有效结果，另记缺失数
```

### 单点表与数组

- `variants.csv.gz` 每个位点一行，共 `M` 行。`row` 为缓存行号，`CHR,POS,REF,ALT` 为位置与等位基因，`ALT_AF,MAF` 为 ALT 及次要等位基因频率，`N,MAC,missing` 为分析人数、观测次要等位基因计数和缺失人数，`flip,effect_allele` 表明是否翻转及效应等位基因。
- `single.npy` 是小端 float64 的 `M × T × 8` 数组。末维顺序为得分 `Score`、得分标准误 `Score_se`、效应估计 `Est`、效应标准误 `Est_se`、主 P 值 `pvalue`、正态近似 `normal_pvalue`、SPA 失败 `spa_failed`、重试成功 `spa_recovered`。标志为 0/1。零方差项前六项为 NaN。
- `single.csv.gz` 有 `M × T` 行，先位点后表型。含上述位点列、`trait_index` 和八项结果，另有 `pvalue_log10`（−log₁₀P）、`spa_selected` 和 `zero_variance`。若只读数值，可用 `np.load(path, mmap_mode="r")` 逐块取 `[:, :, 4]`。

## 与原版 R 软件核对

下面展示 [STAAR](https://github.com/li-lab-genetics/STAAR) 和 [STAARpipeline](https://github.com/li-lab-genetics/STAARpipeline) 0.9.9 的同输入调用。用到内部函数，其他版本需核对签名。`X` 为含首列截距的 `N × P` 满秩矩阵，`y` 为上述预处理后的单列表型，`binary` 是逻辑值。`G` 为同序的 `N × M` 稀疏次要等位基因剂量矩阵，`maf` 为长度 `M` 的频率向量，`ix` 为一个集合的 R 列号。非编码时 `phred` 为 `M × A` 功能权重矩阵，编码区传 `NULL`。`single_cols` 是通过单点质控的列号。

```r
library(Matrix)
fit <- getFromNamespace(if (binary) "fit_null_glm_Binary_SPA" else "fit_null_glm", "STAAR")
dat <- as.data.frame(X[, -1L, drop = FALSE])
dat$y <- y
formula <- if (ncol(X) > 1L) y ~ . else y ~ 1
model <- fit(formula, data = dat, family = if (binary) binomial("logit") else gaussian(),
             control = glm.control(epsilon = 1e-8, maxit = 100L), x = TRUE, y = TRUE)

# 单个集合。错义与破坏性错义的再合并另见 STAARpipeline 的 coding_incl_ptv
test <- getFromNamespace(if (binary) "STAAR_Binary_SPA_sp" else "STAAR_sp", "STAAR")
annotations <- if (is.null(phred)) matrix(numeric(), length(ix), 0L) else phred[ix, , drop = FALSE]
args <- list(genotype_sp = G[, ix, drop = FALSE], MAF = maf[ix], obj_nullmodel = model,
             annotation_phred = annotations, rare_maf_cutoff = .01,
             rv_num_cutoff = 2L, rv_num_cutoff_max = 1e9)
if (binary) args <- c(args, list(SPA_p_filter = TRUE, p_filter_cutoff = .05,
                                tol = 2^-13, max_iter = 1000L))
gene_result <- do.call(test, args)

# 独立样本单点得分及二分类 SPA。大型数据按列分批调用
score <- getFromNamespace("Individual_Score_Test_sp", "STAARpipeline")
dispersion <- if (binary) 1 else summary(model)$dispersion
precision <- as.numeric(model$weights / dispersion)
residual <- (model$y - model$fitted.values) / dispersion
genotype <- G[, single_cols, drop = FALSE]
single_result <- score(genotype, sparseMatrix(i = seq_along(y), j = seq_along(y), x = precision), precision * X,
                       as.matrix(vcov(model)), residual)
p <- exp(-single_result$pvalue_log)
selected <- which(binary & p < .05)
if (length(selected)) {
    spa <- getFromNamespace("Individual_Score_Test_SPA", "STAARpipeline")
    p[selected] <- spa(as.matrix(genotype[, selected, drop = FALSE]), model$XW,
                       model$XXWX_inv, residual, as.numeric(model$fitted.values), 2^-13, 1000L)
}
```

本例从已对齐的模型输入开始，`genes.csv.gz` 与 `single.csv.gz` 均为结果表，无法据此还原 `X`、`y`、`G`。比较时需固定样本、剂量方向、各集合包含的变异和权重，先核对人数、变异数与 cMAC，再按相同检验比较。

## 实测范围与结果

**单卡耗时。** 2026-12-15 的 chr21 实测在一张共享 H200 上完成，398 个连续表型、944 个二分类表型，按协变量分三组，人数为 343,034–345,756，每组 1,997 个集合，单点数为 1,075,662–1,081,162。采用连续均值插补、二分类缺失填 0、独立样本模型。记录来自同类检验内核的专用批处理任务，先对基础样本做位点质控，再按组重算频率。当前统一入口按组处理质控，分块与写盘也有差异，以下时间仅作容量规划参考。

| 范围 | 墙钟时间 |
| --- | ---: |
| 连续集合 / 二分类集合 | 25 分 55 秒 / 21 分 30 秒 |
| 两类集合并行，含分组准备和索引 | 约 27 分 |
| 单点索引、拟合、检验和写出 | 3 小时 3 分 37 秒 |
| 开始分组至两类结果写出 | 3 小时 31 分 56 秒 |

未计转存、缓存制备和外部结果比对。没有相同规模的 R 全量计时，无法据此计算相对 R 的加速比。

**同输入精度。** chr21 另选连续、二分类各 16 个表型，用上述两个 R 包重新拟合，核对 20 个集合及 12 个单点。表中误差是双方有效 P 值的最大绝对差。全部集合字段包含主检验，不能重复加总。

| 类型 | 配对数 | 最大绝对 ΔP | 最大绝对 Δ(−log₁₀P) |
| --- | ---: | ---: | ---: |
| 连续集合主检验 | 320 | 1.14e−10 | 9.74e−11 |
| 连续集合全部字段 | 15,040 | 4.45e−9 | 5.21e−9 |
| 连续单点 | 192 | 1.52e−13 | 4.61e−13 |
| 二分类集合主检验 | 320 | 1.30e−11 | 7.37e−12 |
| 二分类集合全部字段 | 5,120 | 1.74e−11 | 9.17e−12 |
| 二分类单点 | 192 | 1.44e−12 | 2.04e−12 |

共核对 20,160 个集合 P 值和 384 个单点 P 值，P < 0.05 的判定均一致。集合按功能类别、大小及错义配对定向抽取，单点等距抽取，覆盖范围有限。此抽查从模型输入开始，未验证全部缓存制备步骤或所有超大集合。

**外部发布结果。** 在上述全表型任务中，按表型、区域、功能类别和基因匹配 STAAR PheWAS 发布记录，汇总双方有效正 P 值的 −log₁₀P。连续主检验配对 749,728 / 794,806 条本地记录，Pearson r = 0.25521。二分类配对 1,804,860 / 1,885,168 条，r = 0.43754。这里没有要求两边变异数与 cMAC 相等。外部结果还受样本、表型处理和变异集合差异影响，评估计算误差应使用上面的同输入抽查。
