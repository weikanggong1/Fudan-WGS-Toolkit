# 多表型关联分析

`run_fast_wgs` 在一张 CUDA 设备上依次处理染色体，同一染色体内按样本组和表型批次运行。连续表型和疾病的基因集合检验使用两条 CUDA 流，分别报告 STAAR-O 和 STAAR-B 及子检验。独立样本模型不使用 GRM。多卡任务可用[染色体队列](matched_genes.md)分配独立工作进程和输出目录。

## 输入

- `prepared_directory` 是本版 [prepare_WGS_data](wgs_data_preparation.md) 生成的完整目录，包含样本映射、基因型帧、位点字段。基因分析还需要功能注释、基因目录和启动子区间。
- `covariate_csv` 是 UTF-8 逗号分隔表，前两列依次为 FID、IID，其余为数值型协变量。请先编码分类变量。程序添加截距、标准化数值列并记录常数或线性相关列。
- `continuous_csv` 和 `binary_csv` 至少提供一份。前两列与协变量表相同，其余每列一个表型。连续型为数值，二分类为 0、1 或缺失。数值列缺失可写为空项、NA、NaN、nan、N/A、点号。其他缺失编码应先转为空项。
- `output_directory` 是独立结果目录。表型名称与模型摘要会写入该目录。分析期间还需要给临时目录留出稀疏基因型暂存空间，可设置 `TMPDIR`。

协变量 CSV 示例如下。

```csv
FID,IID,cov_a,cov_b
F01,I01,41.5,1
F02,I02,60.0,0
```

FID 和 IID 作为字符串精确配对并保留前导零。表内不允许重复样本或重复列名。每条染色体取本地 FAM、协变量和对应表型表的交集，剔除该模型所需协变量缺失者。缺少整行的个体不参与该表分析。插补仅用于已有行内的缺失表型。

## Python

```python
from fudan_wgs_toolkit import run_fast_wgs

summary = run_fast_wgs(
    prepared_directory="/data/prepared",
    covariate_csv="/data/covariates.csv",
    output_directory="/data/results",
    continuous_csv="/data/continuous.csv",
    binary_csv="/data/binary.csv",
    continuous_traits=["measurement_a", "measurement_b"],
    binary_traits=["outcome_a"],
    covariates_by_trait={"measurement_a": ["cov_a"]},
    chromosome=[1, 2],
    analysis="both",
    device=0,
)
```

## 命令行

以下例子分析两份输入表的全部表型。`run-fast-wgs` 和 `python -m fudan_wgs_toolkit` 也调用同一入口。

```bash
fudan-wgs --prepared-directory /data/prepared \
  --covariate-csv /data/covariates.csv \
  --continuous-csv /data/continuous.csv --binary-csv /data/binary.csv \
  --output-directory /data/results --chromosome 1 2 --analysis both --device 0
```

| Python 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `chromosome` | 全部 | 1–22 的编号或不重复的列表，按给定顺序计算 |
| `analysis` | `gene` | `gene` 基因集合，`single` 单点，`both` 两类 |
| `continuous_traits`、`binary_traits` | 各表所有表型 | 指定列名列表，命令行用空格隔开。混合表可同时作为两类输入并分别选列 |
| `covariates_by_trait` | 全部协变量 | 表型名到协变量名列表的字典，命令行传入 JSON 文件路径。未指定的表型使用全部协变量 |
| `continuous_missing` | `mean` | 在当前模型样本内按列均值插补，`drop` 逐表型删除缺失样本 |
| `device` | 0 | 可见 GPU 的零起始序号 |
| `threads` | 16 | 解码和集合计算线程预算，第三方库和 I/O 可能另建线程 |
| `continuous_batch`、`binary_batch` | 299、96 | 同一设计矩阵每次处理的最大表型数。含单点时每批最多 32 列 |
| `mask_batch` | 256 | 每个输出块的目标集合数，同一基因的依赖集合放在同一块 |
| `spa_batch` | 768 | 鞍点近似候选批量上限，范围 1–8192 |
| `eigen_cpu_max` | 2048 | 连续表型优先在 CPU 做特征分解的变异数上限。大集合在显存允许时使用 GPU |
| `timeout_min_variants` | 20000 | 达到此变异数的集合在独立进程计算 |
| `mask_timeout_s` | 900 | 每个受保护集合每批表型的超时秒数。Python 中可用 None 关闭 |
| `resume` | False | 显式开启后校验输入、参数、代码和已完成的分块，补算未完成部分 |

命令行把参数名中的下划线换成短横线，布尔开关使用 `--resume`。

## 计算与质控

1. 连续表型先回归协变量，残差按平均秩做 Blom 逆正态变换，再乘该列样本标准差，用相同协变量拟合零模型。疾病缺失单元填 0，使用逻辑回归。常数表型或无法拟合的模型会明确报错。
2. 对 QC 为 PASS 的位点按实际样本重算频率，要求检出率至少 90%，Hardy–Weinberg 检验 P ≥ 10⁻¹⁰⁰。基因型缺失按组内均值填补。单点使用 MAC ≥ 20。基因集合要求 0 < MAF < 1%，每个集合至少两个变异。编码区可以包含插入缺失，非编码和 ncRNA 限 SNV。
3. 相同样本轴的相邻染色体复用拟合模型。非编码集合使用功能权重，连续检验采用完整特征谱，疾病检验使用 SPA 并重试数值异常项。投影、排序、特征值和尾概率使用双精度。

## 输出和续跑

根目录的 `plan.json` 记录参数和校验值，`complete.json` 汇总完成状态。每个 `chrNN` 目录按类型、样本组、分块及表型批次保存结果。

| 文件 | 内容 |
| --- | --- |
| `axis.json` | 批内表型顺序、样本数、插补数、协变量和模型摘要。`trait_index` 从零开始，对应 `traits` 的位置 |
| `genes.csv.gz` | 基因、集合、染色体、变异数、cMAC、主检验与子检验。超时或重试仍不收敛写 NA，同时标记受影响的错义组合 |
| `variants.csv.gz` | 位点、REF/ALT、剂量方向、效应等位基因、频率和缺失信息 |
| `single.csv.gz` | 各位点和表型的得分、标准误、效应、P、−log₁₀P、SPA 和零方差标记。效应对应次要等位基因 |
| `single.npy` | 位点 × 表型 × 8，末维依次为 Score、Score_se、Est、Est_se、pvalue、normal_pvalue、spa_failed、spa_recovered |
| `guard_*.json`、`done.json` | 大集合保护记录、分块校验和、检验数和跳过原因 |

中断后在原命令加 `--resume`。改变输入、分析参数或实现后使用新目录。没有符合条件的集合或单点时，对应组块数为 0。完成后还应核对 `skipped`、`spa_failed` 和 `zero_variance`。
