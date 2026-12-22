# Fudan WGS Toolkit

工具包提供单人 WGS 预处理、PLINK 缓存准备和多表型关联分析。默认使用单卡依次处理所有已准备的常染色体，在每条染色体内并行分析多列连续表型和疾病。

| 功能 | Python 入口 | 输入与输出 |
| --- | --- | --- |
| [单样本预处理](docs/single_subj_preprocessing.md) | `single_subj_preprocessing` | 配对 FASTQ、参考序列和已知位点 → 比对文件、gVCF、VCF、质控及单样本 PLINK |
| [数据准备](docs/wgs_data_preparation.md) | `prepare_WGS_data` | BED/BIM/FAM 及注释参考表 → 带校验信息的分染色体缓存 |
| [多表型关联分析](docs/association.md) | `run_fast_wgs` | 缓存、协变量和表型 CSV → 基因集合及可选单点结果 |

单人文件用于样本检查或后续队列构建。正式队列分析需统一参考版本、联合分型并完成质控。已有队列 PLINK 时直接从第二阶段开始，无需 GDS。各染色体的样本数量和顺序可以不同。

## 安装

单样本预处理可设置 `post_backend="cuda"`，在一张 GPU 上合并覆盖度、比对质量和插入片段统计，同时处理 GVCF 参考区块和双等位变异的基因型。候选选择、注释和复杂分型继续使用固定版本的 GATK。配置及全样本对照见[单卡联合质控和单样本分型](docs/single_subj_preprocessing.md#59-单卡联合质控和单样本分型)。

关联分析使用 Linux、NVIDIA GPU、CUDA 开发工具和 C++17 编译器。首次运行时编译本机内核。准备缓存只使用 CPU。[单样本预处理](docs/single_subj_preprocessing.md)使用独立环境。单卡扩展路径支持 CUDA 双端清洗、BWA-MEM 种子搜索与扩展、BQSR 计数与质量校正、Smith–Waterman、PairHMM 和 VCF 校验。HaplotypeCaller 可选 CUDA 加速活跃区域识别、局部组装图的窗口和边分类、单倍型生成及二倍体基因型似然计算。原版 GATK 负责图剪枝、复杂区域回退、最终分型和写出。使用 `alignment_mode="seed_bulk"` 可以让同一张卡同时处理多条候选链的扩展。可选单卡多进程比对、并行重复标记、分块读取 BAM 训练 BQSR 和完整参考序列并行检测。详见[完整单样本的并行设置](docs/single_subj_preprocessing.md#完整单样本的并行设置)。

```bash
git clone https://github.com/weikanggong1/Fudan-WGS-Toolkit.git
cd Fudan-WGS-Toolkit
conda env create -f environment.yml
conda activate fudan-wgs-toolkit
```

## 从队列 PLINK 开始

```python
from fudan_wgs_toolkit import prepare_WGS_data, run_fast_wgs

prepare_WGS_data(
    source_directory="/data/plink",
    annotation_directory="/data/annotations",
    output_directory="/data/prepared",
)
run_fast_wgs(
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

基因集合检验需要外部功能注释和参考表。仅做单点检验时可在[明确 REF 来源和 QC](docs/wgs_data_preparation.md)后省略功能注释。表型和协变量表以 `FID,IID` 开头，至少提供一类表型。默认连续缺失按列均值插补，疾病缺失填 0，不使用 GRM。默认计算 STAAR-O 和 STAAR-B。加 `--analysis both` 同时输出单点，加 `--resume` 校验并续跑。

[参数和结果格式](docs/association.md) · [底层接口与多卡调度](docs/matched_genes.md) · [算法来源](NOTICE.md) · [第三方许可](THIRD_PARTY_NOTICES.md) · [GPL-3.0](LICENSE.md)
