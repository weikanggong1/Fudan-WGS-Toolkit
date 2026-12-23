# Fudan WGS Toolkit

面向人类全基因组测序（WGS）的三个工作流程。**有一人的双端 FASTQ**，从单样本预处理开始。**已有队列级 PLINK**，直接准备缓存，无需 GDS。**已有完整缓存**，提供协变量和表型表即可做多表型关联分析。

| 任务和函数 | 必要输入 | 主要输出 | 使用说明 |
|---|---|---|---|
| [单样本预处理](docs/single_subj_preprocessing.md) · `single_subj_preprocessing` | 配对 FASTQ、参考 FASTA 和索引、三份已知位点 VCF 及索引 | 重校正 BAM、GVCF、规范化 VCF、质控表、常染色体 BED/BIM/FAM | [环境与构建](docs/preprocessing_build.md) · [53 个参数](docs/single_subj_preprocessing.md#函数全部参数) · [输出目录](docs/single_subj_preprocessing.md#输出与读取) |
| [队列数据准备](docs/wgs_data_preparation.md) · `prepare_WGS_data` | BED/BIM/FAM，基因集合分析还需功能注释与参考表 | `dataset.json`、样本映射、分染色体基因型和注释缓存 | [17 个参数](docs/wgs_data_preparation.md#3-python-调用和完整参数) · [缓存结构](docs/wgs_data_preparation.md#5-输出结构和读取方法) |
| [多表型关联分析](docs/association.md) · `run_fast_wgs` | 缓存根目录、协变量 CSV、至少一类表型 CSV | 基因集合表 `genes.csv.gz`，单点表 `single.csv.gz` 及数组 `single.npy`，统计与完成记录 | [21 个参数](docs/association.md#参数) · [结果字段](docs/association.md#输出目录与续跑) · [底层接口和多卡调度](docs/matched_genes.md) |

```mermaid
flowchart TD
    A["一人的 R1、R2 和参考文件"] --> B["清洗、比对、重复标记、碱基质量重校正"]
    B --> C["HaplotypeCaller 生成单样本 GVCF"]
    B --> Q["覆盖度、比对和插入片段质控"]
    C --> D["单人分型、规范化、PLINK 回读核验"]
    C --> E["汇集多人 GVCF，在工具包外联合分型并完成队列质控"]
    E --> F["队列 BED / BIM / FAM"]
    F --> G["prepare_WGS_data 按染色体生成缓存"]
    H["功能注释和基因参考表"] --> G
    G --> I["run_fast_wgs 匹配样本、拟合零模型并检验"]
    J["协变量、连续表型或二分类表型"] --> I
    I --> K["基因集合结果和可选单点结果"]
```

单人 PLINK 可用于核对该样本的基因型。构建队列时请保留每人的 GVCF，统一参考、变异和质控规则。单人 VCF 未报告的位点不能直接填为纯合参考型。

## 下载与运行

以下命令在 Linux 的 Bash 中执行，示例路径请替换为实际路径。预处理与关联分析各有独立的 Conda 环境。升级已有安装时，请按[构建说明](docs/preprocessing_build.md)在新目录重建 PairHMM 及用到的 fastp、BWA 源码补丁组件。

```bash
git clone https://github.com/weikanggong1/Fudan-WGS-Toolkit.git
cd Fudan-WGS-Toolkit
```

### 从一人的 FASTQ 开始

先按[安装与构建](docs/preprocessing_build.md)配置原软件，核验参考，生成可复用的 CUDA 组件。按[输入目录](docs/single_subj_preprocessing.md#输入目录)放置数据。以下脚本复现单卡实测配置，需要一张获分配的 GPU、96 个物理 CPU 核和 320 GiB 主存预算。其他资源配置可用 [Python 接口](docs/single_subj_preprocessing.md#python)调整。

```bash
conda activate fudan-wgs-preprocessing
export DATA=/data/wgs BUILD=/work/build OUT=/work/results SAMPLE_ID=demo01
export PROJECT_GPU_UUID="GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"  # 换为分配到的完整 UUID
bash examples/run_single_gpu.sh
```

[单卡启动脚本](examples/run_single_gpu.sh) · [CPU 和 GPU 两套 Python 配置](examples/single_sample.py) · [原版软件逐步命令](examples/original_commands.sh) · [分步计时和逐项一致性](docs/single_sample_benchmark.md)

### 从队列 PLINK 或缓存开始

准备缓存使用 CPU。关联分析需要 NVIDIA GPU，首次运行会编译本机 CUDA 内核。下面的环境包含 PyTorch、CUDA 开发工具和编译器。

```bash
conda env create -f environment.yml
conda activate fudan-wgs-toolkit
```

将 PLINK 文件放在 `/data/plink`，按[注释清单](docs/wgs_data_preparation.md#2-准备基因分析所需的外部注释)准备 `/data/annotations/annotations.json` 和引用的表。各染色体样本数和顺序可以不同。协变量和表型 CSV 的前两列为 `FID,IID`，两列共同标识一人，后续每列是一项数值变量。见[输入样例](docs/association.md#准备输入)。

以下两种调用方式任选一种。已有完整缓存时跳过 `prepare_WGS_data`，直接将含 `dataset.json` 和 `COMPLETE` 的根目录传给分析函数。

```python
from fudan_wgs_toolkit import prepare_WGS_data, run_fast_wgs

if __name__ == "__main__":
    report = prepare_WGS_data(
        source_directory="/data/plink",
        annotation_directory="/data/annotations",
        output_directory="/data/prepared",
    )
    if not report["completed"]:
        raise RuntimeError(report["checkpoint_directory"])

    summary = run_fast_wgs(
        prepared_directory="/data/prepared",
        covariate_csv="/data/covariates.csv",
        continuous_csv="/data/continuous.csv",
        binary_csv="/data/binary.csv",
        output_directory="/data/association",
        device=0,
    )
```

```bash
prepare-WGS-data --source-directory /data/plink \
  --annotation-directory /data/annotations --output-directory /data/prepared

fudan-wgs --prepared-directory /data/prepared --covariate-csv /data/covariates.csv \
  --continuous-csv /data/continuous.csv --binary-csv /data/binary.csv \
  --output-directory /data/association --device 0
```

默认在一张卡上逐条处理染色体，同一染色体内批量检验多个表型。连续表型按列均值插补，二分类缺失填 0，模型假设样本独立，不使用 GRM。连续和二分类的基因集合主检验分别为 STAAR-O 和 STAAR-B。分析时使用 `--analysis both` 同时输出单点结果。只做单点时可按[单点缓存示例](docs/wgs_data_preparation.md#3-python-调用和完整参数)指定 REF 来源和质控规则，分析时选择 `--analysis single`。

## 速度与结果一致性

| 测试 | 时间与规模 | 一致性和适用范围 |
|---|---|---|
| [完整单样本，0.17.0.dev13](docs/single_sample_benchmark.md) | 466,937,193 对读段。H200 单卡配 96 个物理核 **1 小时 49 分 12 秒**，原软件 32 个逻辑 CPU **34 小时 36 分 26 秒**，整套配置 **19.01×** | 一人各跑一次。4,582,121 个常染色体位点的 PLINK 文件逐字节一致。GVCF 有 9 条 PL 不同，最大差 1，GT 差异 0。 |
| [PLINK 缓存核验](docs/wgs_data_preparation.md#6-速度与准确性核验) | 暂无同配置真实全队列的独立计时 | 按染色体核对样本顺序、REF/ALT、缺失掩码和逐位基因型，详见验收方法。 |
| [chr21 多表型批处理与 R 对照](docs/association.md#实测范围与结果) | 共享 H200 单卡，398 个连续表型、944 个二分类表型。集合约 **27 分**，含单点 **3 小时 31 分 56 秒** | 计时来自专用批处理任务。另用同输入抽查 20,160 个集合和 384 个单点 P 值，与 R 原版的最大绝对 −log₁₀P 差分别为 5.21×10⁻⁹ 和 2.04×10⁻¹²。 |

关联分析的[原版 STAAR 与 STAARpipeline 调用](docs/association.md#与原版-r-软件核对)给出相同模型输入下的核对方法。[外部发布结果比较](docs/association.md#实测范围与结果)另列样本与集合定义可能不同的相关系数。当前统一入口尚无同规模的 R 全量对照计时。

[算法与来源](NOTICE.md) · [第三方声明](THIRD_PARTY_NOTICES.md) · [GPL-3.0](LICENSE.md)
