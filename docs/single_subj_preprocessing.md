# 单样本 WGS 预处理

[项目首页](../README.md) · [准备环境与参考](preprocessing_build.md) · [完整配置](../examples/single_sample.py) · [原版命令](../examples/original_commands.sh) · [速度与一致性](single_sample_benchmark.md)

`single_subj_preprocessing` 把同一样本、同一文库的两份 FASTQ 转换为重校正 BAM、单样本 GVCF、规范化 VCF、质控表和常染色体 PLINK。它同时保留各阶段的输入、命令、资源使用和完成记录。实现见 [single_preprocessing.py](../fudan_wgs_toolkit/single_preprocessing.py)。

**从一个人开始**，先读 [输入目录](#输入目录) 和 [运行示例](#运行示例)。**已有队列级 BED、BIM、FAM**，直接使用 [prepare_WGS_data](wgs_data_preparation.md)。本函数不做多样本联合分型、VQSR、功能注释或关联分析。

## 流程和原版对应关系

```mermaid
flowchart TD
    A["同一文库的 R1 和 R2"] --> B["校验 gzip、去接头和质量过滤"]
    B --> C["BWA-MEM 比对、排序和索引"]
    R["FASTA、字典和索引"] --> C
    C --> D["标记重复读段"]
    D --> E["BaseRecalibrator 训练"]
    K["三份已知位点 VCF"] --> E
    E --> F["ApplyBQSR 生成重校正 BAM"]
    F --> G["HaplotypeCaller 生成单样本 GVCF"]
    F --> Q["覆盖度、比对和插入片段质控"]
    G --> H["GenotypeGVCFs 单样本分型"]
    H --> I["规范化、拆分多等位位点"]
    I --> J["PLINK 2 生成常染色体 BED、BIM、FAM"]
    I --> V["从 VCF 独立计算期望基因型"]
    J --> W["回读比对并按染色体拆分"]
    V --> W
    Q --> Z["核验并写出完成记录"]
    W --> Z
```

| 步骤 | 对应原软件 | 单卡实测配置做了什么 |
|---|---|---|
| FASTQ 清洗 | [fastp 0.20.0](https://github.com/OpenGene/fastp/tree/v0.20.0) | [CUDA 清洗](../fudan_wgs_toolkit/_preprocessing_fastq_cuda.cu)在读取时核验 gzip，按需裁剪 polyG 和双端重叠接头。过滤任意端 Q 小于 15 的碱基超过 40%、N 超过 5 个或裁剪后不足 15 bp 的读段对。 |
| 比对和排序 | [BWA 0.7.17](https://github.com/lh3/bwa/tree/v0.7.17) `mem -K 10000000 -M -Y`，随后 [SAMtools 1.10](https://github.com/samtools/samtools/tree/1.10) `sort` | [两路完整批次](../fudan_wgs_toolkit/_preprocessing_multi_bwa.py)共用一张卡，GPU 搜索种子并批量扩展。CPU 处理依赖前一次结果的扩展、回退、配对与排序。 |
| 标记重复 | [Sambamba 0.7.1](https://github.com/biod/sambamba/tree/v0.7.1) `markdup` | [并行标记](../fudan_wgs_toolkit/_preprocessing_parallel_sort.cpp)保留记录并写重复标志。直接读取 BAM，省去对照路径中的 CRAM 转换。 |
| 碱基质量重校正 | [GATK 4.2.0.0](https://github.com/broadinstitute/gatk/tree/4.2.0.0) `BaseRecalibrator`、`ApplyBQSR` | 训练时用已知位点屏蔽真实变异，归并未舍入的统计量，再应用校正。并行读 BAM，按原顺序写回，建立索引。 |
| 变异检测 | [HaplotypeCaller](https://github.com/broadinstitute/gatk/blob/4.2.0.0/src/main/java/org/broadinstitute/hellbender/tools/walkers/haplotypecaller/HaplotypeCaller.java) `--emit-ref-confidence GVCF` | [20 组按完整参考序列调度](../fudan_wgs_toolkit/_preprocessing_hc_multi.py)，重放下采样顺序。GPU 参与活跃区域识别、图构建、单倍型生成、Smith–Waterman、PairHMM 和二倍体似然计算。GATK 保留图剪枝和复杂情况处理。 |
| 质控和分型 | [CollectWgsMetrics](https://github.com/broadinstitute/picard/blob/2.25.0/src/main/java/picard/analysis/CollectWgsMetrics.java)、[CollectMultipleMetrics](https://github.com/broadinstitute/picard/blob/2.25.0/src/main/java/picard/analysis/CollectMultipleMetrics.java)、[GenotypeGVCFs](https://github.com/broadinstitute/gatk/blob/4.2.0.0/src/main/java/org/broadinstitute/hellbender/tools/walkers/GenotypeGVCFs.java) | [一次 BAM 扫描统计三类质控](../fudan_wgs_toolkit/_preprocessing_post.py)，同时对 GVCF 做参考块筛选和部分双等位分型。复杂分型、候选处理和注释保留 GATK 逻辑。 |
| 规范化和 PLINK | [BCFtools 1.10.2](https://github.com/samtools/bcftools/tree/1.10.2) `norm -m -any` 和 [PLINK 2](https://www.cog-genomics.org/plink/2.0/data) `--make-bed` | 用相同参考规范化并拆分多等位记录。PLINK 2 写 BED，GPU 辅助提取 VCF 中的期望 GT，随后逐项核对文件。 |

## 输入目录

示例脚本约定如下布局。直接调用 Python 时可以传入其他文件名和绝对路径。

```text
/data/wgs/
├── reads/
│   ├── R1.fastq.gz
│   └── R2.fastq.gz
└── ref/
    ├── reference.fasta
    ├── reference.fasta.fai
    ├── reference.dict
    ├── reference.fasta.{amb,ann,bwt,pac,sa}
    ├── dbsnp.vcf.gz      及 dbsnp.vcf.gz.tbi
    ├── mills.vcf.gz      及 mills.vcf.gz.tbi
    └── indels.vcf.gz     及 indels.vcf.gz.tbi
```

- **R1 和 R2** 分别存放每对读段的第一端和第二端。每条记录依次为名称、序列、`+` 行和 Phred+33 质量。两端记录数、配对顺序及名称须对应。CUDA 支持大写 `ACGTN`、每端 1–4,096 bp、`/1` 和 `/2` 等配对标记。同一文库多条 lane 应按相同顺序组织为一对文件。一个任务只写一个 read group。
- **参考**使用未压缩 FASTA。`.fai` 存放长度、偏移及行宽，`.dict` 确定序列名、顺序和 MD5。BWA 索引按完整 FASTA 名追加后缀。改用 MEM2 需要 `.0123/.amb/.ann/.bwt.2bit.64/.pac`。提供 ALT 文件时，参考和索引前缀旁的 `.alt` 必须同时存在且内容一致。
- **已知位点**为三份不同的、与参考一致的 BGZF VCF，每份带同名 `.tbi`。预制区间索引时固定文件和顺序。它们供 BQSR 使用，和待测样本的结果分开管理。
- **样本代号**由调用者指定，写入 BAM 的 `ID/SM/LB`、VCF 的样本列及 FAM 的 `FID/IID`，平台固定为 `ILLUMINA`。以项目允许的代号替换示例 `demo01`。
- **输出目录**按样本和运行方式隔离，须由运行者拥有，权限设为 `0700`。请将参考、源文件、可复用构建目录和结果目录分开。运行命令和日志可能包含敏感路径。

## 运行示例

先执行[安装、参考准备和构建](preprocessing_build.md)。在仓库根目录运行以下命令。CPU 对照只需完成构建说明的前两节。单卡实测使用独立的 NVIDIA MPS 服务，见下方的启动脚本。样本清洗和后续分析不依赖其他人的数据。

```bash
conda activate fudan-wgs-preprocessing
umask 077
export DATA=/data/wgs BUILD=/work/build OUT=/work/results SAMPLE_ID=demo01
export ENV="$CONDA_PREFIX"
mkdir -p "$OUT/$SAMPLE_ID"

# 原版 CPU 对照。所在作业分配 32 个逻辑 CPU。
python examples/single_sample.py cpu --sample-id "$SAMPLE_ID" \
  --data "$DATA" --build "$BUILD" --output "$OUT/$SAMPLE_ID/cpu"

# 单卡实测配置。所在作业分配 96 个物理核和一张 GPU。
# 先从调度器或 nvidia-smi 确认分配到的完整 GPU UUID。
export PROJECT_GPU_UUID="GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
bash examples/run_single_gpu.sh
```

两个示例可单独执行。要配对测时，在资源分配互不冲突的两个作业中分别启动。`examples/single_sample.py` 的核数和内存预算用于复现实测条件。资源较少时，下面的 Python 接口允许调整参数。

### Python

最小调用会按资源自动选择 BQSR 和 HC 并行度。要复现原版 CPU 对照，使用上面的 `cpu` 配置，或明确传入 `bqsr_mode="original"`、`haplotypecaller_workers=1`、`qc_exit_fix=False` 和 `cpu_threads=32`。

```python
import os
from pathlib import Path
from fudan_wgs_toolkit import single_subj_preprocessing

data = Path("/data/wgs")
reference_dir = data / "ref"
result = single_subj_preprocessing(
    read1=data / "reads/R1.fastq.gz",      # 第一端
    read2=data / "reads/R2.fastq.gz",      # 第二端
    reference_fasta=reference_dir / "reference.fasta",
    known_sites=[reference_dir / name for name in
                 ("dbsnp.vcf.gz", "mills.vcf.gz", "indels.vcf.gz")],
    output_dir="/work/results/demo01/default",
    sample_id="demo01",
    conda_prefix=os.environ["CONDA_PREFIX"],
)
print(result["status"], result["scope"], result["total_wall_seconds"])
print(result["gvcf"], result["vcf"], result["plink_directory"])
print(result["scan"]["variants"], result["PLINK"]["all_hard_calls_verified"])
```

完整单卡 Python 参数可直接从[配对配置函数](../examples/single_sample.py)生成。以下示例与启动脚本是同一配置的不同调用方式。每次新运行使用独立目录。

```python
import os
from pathlib import Path
from examples.single_sample import configuration, select_cpus
from fudan_wgs_toolkit import single_subj_preprocessing

options = configuration(
    mode="gpu", sample_id="demo01", data=Path("/data/wgs"),
    build=Path("/work/build"), output=Path("/work/results/demo01/python_gpu"),
    prefix=Path(os.environ["CONDA_PREFIX"]), cpus=select_cpus("gpu"),
    gpu_uuid=os.environ["PROJECT_GPU_UUID"],
)
result = single_subj_preprocessing(**options)
print(result["actual_GPU_work"], result["haplotypecaller_used_parallel"])
for stage in result["stages"]:
    print(stage["stage"], round(stage["wall_seconds"], 2))
```

### 命令行和 JSON

`single_subj_preprocessing --config` 读取和 Python 同名的 JSON 键，路径为字符串，`null` 对应 `None`，数组对应列表。以下示例仅在第一步生成新配置，第二步执行。请在与正式运行相同的 CPU 分配下生成，因为配置保存了具体 CPU 编号。

```bash
python examples/single_sample.py gpu --sample-id "$SAMPLE_ID" \
  --data "$DATA" --build "$BUILD" --output "$OUT/$SAMPLE_ID/cli_gpu" \
  --write-config "$OUT/$SAMPLE_ID/gpu.json"
single_subj_preprocessing --config "$OUT/$SAMPLE_ID/gpu.json"
```

可选 `--haplotypecaller-workers` 指定 1–48 的整数，须与 JSON 中已指定的值一致。终端打印 `status`、`scope`、`variants`、`wall_seconds`。全量结果保存在输出目录中。若只想对照原软件的参数，读 [original_commands.sh](../examples/original_commands.sh)，或在同一个预处理环境中运行 `bash examples/original_commands.sh`。它单独写到 `$OUT/$SAMPLE_ID/original_commands`，按步骤展示原软件调用，不包含工具包的运行审计、逐染色体拆分和最终回读。

### 运行方式与资源

`run_single_gpu.sh` 在私有管道中启动 NVIDIA MPS，退出时仅关闭该脚本启动的服务。若平台统一管理 MPS，使用 `WGS_PRIVATE_MPS=0 bash examples/run_single_gpu.sh` 并继承平台环境。直接调用 Python 或 JSON 入口不会创建 MPS 服务。

示例脚本的 `--sample-id` 为样本代号，`--data` 指向输入根目录，`--build` 指向共享构建目录，`--output` 为本次独立输出。`--prefix` 默认为当前 Conda 环境。`--write-config` 只创建配置文件，`--resume` 请求按原参数继续。启动脚本中的 `OUT` 为各样本目录的上级目录。

## 函数全部参数

前五项支持位置传参，`sample_id` 必须由关键字传入，其余均为可选关键字。以下列出函数默认值。实测脚本显式启用多项加速，**只传入 GPU UUID 不会得到相同配置**。


### 文件和样本

| 参数 | 默认 | 说明 |
|---|---|---|
| `read1` | 必填 | R1 gzip FASTQ 路径。 |
| `read2` | 必填 | 与 R1 配对的 R2 gzip FASTQ 路径，须指向不同文件。 |
| `reference_fasta` | 必填 | 未压缩参考 FASTA，索引和字典见输入目录。 |
| `known_sites` | 必填 | 3 个独立 VCF 的路径列表或元组，每份另有 TBI。 |
| `output_dir` | 必填 | 本次运行的私有根目录。一个目录同一时间只能有一个控制器写入。 |
| `sample_id` | 必填，限关键字 | 字符串，仅允许英文字母、数字、点、下划线和连字符，不能为空或等于 `0`。 |
| `conda_prefix` | `None` | 科学软件环境的根目录，默认取 `CONDA_PREFIX`。调用端 Python 可以来自另一环境。 |
| `reference_validation_assets` | `None` | 参考核验字典或 `assets.private.json` 路径。缺省时重算字典。文件或工具变化后需重新核验。 |
| `intervals` | `None` | 默认全参考。可传非空的 `contig:start-end` 字符串列表，1 起始、两端包含。只限制 HC、分型与覆盖度质控。区间模式使用单个 HC 和 `post_backend="original"`。 |
| `resume` | `False` | 按原参数核验并复用已完成的阶段，详见文末。 |

### 主机与设备

| 参数 | 默认 | 说明 |
|---|---|---|
| `cpu_threads` | `None` | 整数，至少 2。实际预算取请求值、CPU 允许集大小与 cgroup 配额的最小值。 |
| `cpu_affinity` | `None` | 不重复的 Linux 逻辑 CPU 编号列表，须属于当前进程的允许集。默认使用当前允许集，排序后按预算截取。 |
| `host_memory_limit_gib` | `None` | 进程树主存预算，至少 12 GiB。默认按可用量减预留且不超过 64 GiB 计算。运行时采样 PSS，具体阶段另有内存要求。 |
| `host_memory_reserve_gib` | `4` | 启动阶段时为其他工作保留的主存，正数，单位 GiB。 |
| `gpu_uuid` | `None` | 任何 CUDA 路径均需一张获分配卡的完整 `GPU-…` UUID，不能用序号代替。 |
| `gpu_memory_limit_gib` | `2` | 各阶段自有 CUDA 工作区预算，大于 0 且至多 18 GiB。驱动、MPS 和进程上下文另占显存。 |
| `cuda_toolkit_prefix` | `None` | CUDA 编译器和开发库所在环境，默认与 `conda_prefix` 相同。 |
| `gpu_build_dir` | `None` | PairHMM JNI 和 CUDA 构建目录。默认 `output_dir/gpu_build`。可复用同环境的已核验目录。 |

### 清洗、比对与重复标记

| 参数 | 默认 | 说明 |
|---|---|---|
| `fastq_backend` | `"auto"` | `cpu` 或 `cuda`。自动跟随 PairHMM。提供 fastp 源码构建时自动选择 CPU。 |
| `fastp_threads` | `1` | CPU fastp 工作线程数，1–16 且不超过 CPU 预算。`None` 自动取至多 6。单工作线程便于固定输出顺序。 |
| `aligner` | `"bwa"` | `bwa` 或 `bwa-mem2`。两者索引不同。原生 CUDA 比对只支持 `bwa`。 |
| `aligner_executable` | `None` | 替代比对器可执行文件路径，默认取环境中的程序。不能与原生 CUDA 同时指定。 |
| `index_prefix` | `None` | 比对索引名前缀，默认等于参考 FASTA 路径。 |
| `native_cuda_dir` | `None` | [原生构建目录](preprocessing_build.md)，启用 CUDA 扩展比对、BQSR 的设备计算和局部组装中的 Smith–Waterman。需 BWA、CUDA PairHMM、并行 BQSR 和 4–256 个有效 CPU。 |
| `alignment_mode` | `"extension"` | 有原生构建时，`extension` 加速扩展，`seed` 加速种子，`seed_extension` 加速二者，`seed_bulk` 对候选链批量提交首选扩展。后三种都需要原生目录。 |
| `alignment_min_batch` | `0` | 整数 0–256。协程扩展中小于此阈值的末批可转 CPU。`seed` 和 `seed_bulk` 要求为 0。 |
| `seed_retry` | `False` | 三种 GPU 种子模式可先增大候选容量重试高重复读段，超限后回退 CPU。 |
| `alignment_shards` | `1` | 1–3。多路按完整批次分片，要求 `seed` 或 `seed_bulk`、CUDA 清洗、直接 BAM 和显式排序预算。 |
| `sort_memory_gib` | `None` | 直接 BAM 模式的排序总内存，1–256 GiB 整数，分摊到线程。主存预算另须容纳比对等工作区。 |
| `parallel_markdup` | `False` | 直接 BAM 模式可并行标记并索引。默认使用 Sambamba。 |

### 碱基质量重校正

| 参数 | 默认 | 说明 |
|---|---|---|
| `bqsr_mode` | `"auto"` | `original` 使用原版 GATK，`parallel` 并行训练后合并校准表，`auto` 在有效 CPU 数至少为 4 时选并行。 |
| `bqsr_input` | `"cram"` | `cram` 从 CRAM 训练，可复用[并行训练的解码结果](../fudan_wgs_toolkit/_preprocessing_bqsr/README.zh.md)。`bam` 直接读标记后的 BAM，要求原生 CUDA、并行训练与匹配的 BWA 索引。 |
| `bqsr_workers` | `None` | 并行训练线程数 1–16。默认取 16 和 `max(1, CPU数−2)` 的较小值。显式指定也受此上限约束。 |
| `bqsr_build_dir` | `None` | 并行重校正适配器目录，默认 `output_dir/bqsr_build`。 |
| `known_sites_index` | `None` | 相同顺序的三份已知位点 VCF 预制的区间索引目录，需 `native_cuda_dir`。缺省时查询原始资源。 |
| `bqsr_bam_readers` | `None` | 直接 BAM 的读取线程数 1–64 且不超过 CPU 数。需要 `known_sites_index`，与显式 `bqsr_workers` 互斥。 |
| `stream_recalibration` | `False` | 直接 BAM 模式按顺序应用校正并同步建 BAI，至少 8 个有效 CPU。 |

### HaplotypeCaller 和后处理

| 参数 | 默认 | 说明 |
|---|---|---|
| `pairhmm_backend` | `"auto"` | `cpu` 使用原版 GATK/GKL，`cuda` 使用 CUDA/JNI。自动模式下提供 `gpu_uuid` 时选 CUDA。 |
| `hc_cuda_dir` | `None` | HC CUDA 扩展构建目录，需要 CUDA PairHMM。默认不加载这四项扩展。 |
| `hc_cuda_mask` | `15` | 1–15 的位掩码。活跃区域 1、组装图 2、单倍型路径 4、二倍体似然 8，选择项相加。多进程模式下各模块每组分别预留 1、128、4 和 18 MiB。 |
| `haplotypecaller_workers` | `None` | 全参考 CPU 可选 1–3 个 JVM，CUDA 为 1–48 个。1 表示串行。默认 CPU 按资源选择，CUDA 串行。 |
| `haplotypecaller_guard_assets` | `None` | HC 并行预检的资产字典或 JSON 路径，用于核验下采样策略及并行条件。 |
| `haplotypecaller_guard_build_dir` | `None` | 无现成资产时的预检构建目录，默认 `output_dir/hc_guard_build`。 |
| `hc_replay` | `False` | 全参考、2–48 个 CUDA HC 进程时可用。重放并核验下采样随机序列。 |
| `hc_pipeline` | `False` | 并行处理区域遍历、局部调用和有序写出。需 `hc_replay=True`、`hc_cuda_mask=15`、带 `--ordered-pipeline` 的构建，每组至少分到 3 个 CPU。 |
| `qc_mode` | `"shared"` | `shared` 合并比对和插入片段统计，`separate` 分开调用。CUDA 后处理仅接受共享模式。 |
| `post_backend` | `"original"` | `original` 调用原软件，`cuda` 同时做合并质控和辅助分型。后者要求全参考、共享 QC、至少 8 个 CPU、17 GiB 主存和 9 GiB 显存工作区，另按参考长度检查。 |
| `qc_exit_fix` | `True` | 原版质控通过适配入口在工具正常返回后退出 JVM，减少空等。`False` 走原 GATK 启动入口。 |
| `runtime_build_dir` | `None` | 原版质控 JVM 适配器构建目录，默认 `output_dir/runtime_build`。 |
| `plink_backend` | `"auto"` | `cpu` 或 `cuda` 选择独立 VCF 解析和 BED 预期值计算，默认跟随 PairHMM。均由 PLINK 2 写 BED。 |

### 单卡任务如何分配

从 `0.17.0.dev14` 起，升级时请在新目录[重建原生 CUDA 和有序 HC](preprocessing_build.md)。已完成的旧任务保留原构建和运行记录。完整示例见[单样本调用](../examples/single_sample.py)。

- **BWA** 保留原始批次、插入片段估计顺序与读段编号。种子命中多的读段和有多个候选位置的读段对优先计算，结果仍写回原槽位。多路排序输出各自预读，归并时同坐标、同链的记录按原分片和片内顺序写入 BAM。
- **HaplotypeCaller** 用预检得到的参考长度和实际通过过滤的读段数估算组负载，将核数较多的 CPU 组优先分给较重的参考序列组。每条参考序列仍由一个 JVM 处理。遍历与下采样按原顺序执行，写出时按区域序号等待结果。
- **组内并行** 在 `hc_pipeline=True` 且启用 CUDA Smith–Waterman 时，分到 4 个处理器的组可同时进行前一区域的重比对和分型、后一区域的组装和 PairHMM。达到 5 个处理器时，独立线程处理非活跃或原本无读段的区域。各线程使用独立参考读取器。只有 3 个处理器或不使用 CUDA Smith–Waterman 时，保留遍历、调用和写出三步。
- **核验** 每个 `files/hc_cuda_contigs/worker_*/ordered_calls.private.json` 记录并行阶段数 `lanes`、常规路径区域数 `prepared` 和专门分流的区域数 `reference_only`。两者之和必须与提交、调用、写出总数分别相等。`prepare_ns`、`call_ns`、`reference_ns`、`write_ns` 和 `enqueue_ns` 分别记录组装阶段、调用阶段、独立参考计算、写出和等待入队的纳秒数。各阶段有重叠，比较性能请用总阶段的 `wall_seconds`。

### 可选的原软件源码构建

| 参数 | 默认 | 说明 |
|---|---|---|
| `fastp_source_patch_assets` | `None` | [构建器](preprocessing_build.md)返回的 fastp 资产字典或 JSON 路径，仅供 CPU 清洗使用。 |
| `bwa_source_patch_assets` | `None` | BWA 构建资产字典或 JSON 路径，要求 `aligner="bwa"`，与原生 CUDA 比对互斥。 |
| `gatk_source_patch_assets` | `None` | 原版 BQSR 训练用源码优化资产字典或 JSON 路径，仅加载两个训练类并核验来源，与 `native_cuda_dir` 互斥。 |

## 输出与读取

路径均相对于 `output_dir`。带 `private` 的文件记录本机路径、参数和校验信息。以下汇总各分支主要输出，一次运行只写适用项。

```text
output_dir/
├── plan.private.json                 输入、源码、工具、选项与预算绑定
├── alignment_shards.private.json    可选，单卡并行比对分片边界与设备预算
├── markdup.private.json             可选，重复标记及索引统计
├── hc_cuda.private.json             可选，四项 HC 设备、内核、工作区和回退计数
├── qc.private.json                  CUDA 联合扫描记录数、批次数、设备及分阶段耗时
├── genotype.private.json            CUDA 参考区块、分型、回退和输出核验计数
├── journal.private.jsonl             已提交阶段记录
├── stages/<stage>/                   命令、私有日志、退出与资源凭据
├── runtime_build/                    默认 QC 构建、源码与提交收据
├── bqsr_build/                       选择并行 BQSR 时的默认构建目录
├── bqsr_training.private.json        并行训练计数、队列和 worker 关闭凭据
├── bqsr_sourcepatch.private.json     可选，训练 JVM 实际类来源和 SHA
├── files/
│   ├── clean_1.fq.gz / clean_2.fq.gz
│   ├── cuda_fastq.json               CUDA 清洗统计，CPU 分支写 fastp.json 和 fastp.html
│   ├── sorted.bam / sorted.bam.bai
│   ├── marked.bam                   直接 BAM 路径还写 BAI
│   ├── marked.cram / marked.cram.crai   仅 CRAM 路径
│   ├── recal.table
│   ├── canonical_bqsr.bam            仅并行 CRAM 路径的解码工作文件
│   ├── recalibrated.bam / recalibrated.bam.bai
│   ├── sample.g.vcf.gz / sample.g.vcf.gz.tbi
│   ├── genotyped.vcf.gz / genotyped.vcf.gz.tbi
│   ├── normalized.vcf.gz / normalized.vcf.gz.tbi
│   ├── wgs_metrics.txt
│   ├── qc.alignment_summary_metrics / qc.insert_size_metrics
│   ├── qc.insert_size_histogram.pdf / qc.read_length_histogram.pdf
│   └── autosomes.bed / .bim / .fam   单次转换的完整常染色体数据
├── finalization/attempt_<id>/
│   ├── vcf_oracle/                   VCF 独立 GT 与变异轴
│   └── plink/chr<chromosome>.*       逐染色体 BED/BIM/FAM
└── complete.private.json            全部核验通过后的完成凭据
```

| 产物 | 记录结构和用途 |
|---|---|
| 两端清洗文件与统计 | 每端一条读段。`pairs_input` 和 `pairs_written` 按对计数。需要原版 fastp 曲线时选 CPU 分支。 |
| 三份 BAM | 分别是排序、标记重复、重校正的读段比对记录。包含次要或补充比对时记录数与 FASTQ 条数不同。`recal.table` 保存 BQSR 校准表。 |
| `sample.g.vcf.gz` | 每行是变异或带置信度的参考记录，可用 `INFO/END` 表示整段。队列联合分型从这里衔接。 |
| `genotyped.vcf.gz` | 单样本分型结果。前八列为 `CHROM POS ID REF ALT QUAL FILTER INFO`，随后为 `FORMAT` 和一个样本列。`GT` 表示基因型，`GQ` 表示基因型质量，`PL` 是 Phred 标度的相对似然，`DP` 和 `AD` 表示深度和等位深度。按实际 FORMAT 键解析。 |
| `normalized.vcf.gz` | 按参考规范化并拆分多等位记录，行数可能增加。常染色体 PLINK 的输入。 |
| `wgs_metrics.txt` 和 `qc.*` | 覆盖度、比对及插入片段统计。`qc_mode="separate"` 时，后两类另写 `alignment_metrics.txt`、`insert_metrics.txt` 和 `insert_metrics.pdf`。 |
| `autosomes.*` 和 `plink/chr*` | 总文件和按常染色体拆分的三件套。单样本 M 个变异的 BED 为 3 字节头加 M 字节。BIM 有 M 行，列为染色体、`CHR:POS:REF:ALT`、遗传距离、坐标、ALT、REF。FAM 一行六列，依次为 FID、IID、父 ID、母 ID、性别和表型占位。 |

### 返回值与完成检查

函数返回可序列化为 JSON 的字典，也可以在任务退出后读取。

```python
import json
from pathlib import Path

root = Path("/work/results/demo01/gpu")
result = json.loads((root / "complete.private.json").read_text())
assert result["status"] == "complete_verified"
assert result["scope"] == "complete_reference"
assert result["full_reference_calling_completed"]
if result["scan"]["variants"]:
    assert result["PLINK"]["all_hard_calls_verified"]
    print(result["PLINK"]["chromosome_counts"])
    print(Path(result["plink_directory"]))
else:
    print(result["PLINK"]["status"])
```

| 字段 | 含义 |
| --- | --- |
| `status` | 所有要求阶段和最终回读完成后为 `complete_verified`。仅有输出文件或活进程不构成完成。 |
| `scope` | `complete_reference` 或显式小区间的 `selected_intervals`。 |
| `gvcf`、`vcf` | 保留的 GVCF 和规范化 VCF 路径。 |
| `plink_directory` | 本次核验通过的逐染色体 PLINK 目录。只为实际含变异的常染色体生成文件。 |
| `scan` | 完整 VCF 样本轴检查、常染色体变异数、各染色体计数及排除的非常染色体记录。 |
| `PLINK` | 完整 hard-call、样本 FID/IID、ID、REF/ALT、顺序及 BED 填充位核验结果和输出绑定。 |
| `stages` | 阶段命令、退出状态、`wall_seconds`、PSS 和 CPU 时间。HC 总计已含其子步骤，质控与分型可并发，不能直接对所有阶段求和。 |
| `bqsr_mode`、`bqsr_workers` | 实际选中的训练路径与 worker 数，区别于请求的 `auto` 选项。 |
| `gatk_source_patch_applied`、`gatk_source_patch_class_audit` | 是否启用可选原源码补丁，以及科学 JVM 的实际类来源/SHA 凭据路径。类加载核验与训练成功分别记录。 |
| `total_wall_seconds` | 本次调用实际总耗时，包含校验、输出哈希和收尾工作。复用完成结果时返回原完成凭据中的值。 |
| `final_PLINK_readback_seconds` | 收尾中的独立 VCF 扫描、转换和完整 PLINK 回读耗时。 |
| `native_cuda_work` | 扩展路径按 `extension`、`training`、`apply` 和 `smith_waterman` 分别给出运行计数，包括 CPU 回退、直方图输入、读段数、修改质量的碱基数、SW 调用及最大工作区。启用 HC 扩展时，`haplotypecaller` 另含 `activity`、`graph`、`paths` 和 `genotype` 四组计数。均未启用时为空字典。 |
| `actual_GPU_work` | 至少一个阶段完成了可验证的 GPU 工作。各阶段分别核对下面的凭据。 |
| `fastq_backend`、`fastq_GPU_evidence` | 清洗路径、输入与保留对数、读段和碱基数、质量、接头、CRC、实际内核调用、并行 IG 工作数与设备缓冲区。 |
| `GPU_evidence` | CUDA PairHMM 调用、计算的组合数、数值异常和双精度回退次数。 |
| `plink_backend`、`scan["cuda"]` | 独立 VCF 校验路径。CUDA 分支提供缓存命中、初始化时间、批数和实际校验的 hard call 数。 |
| `full_reference_calling_completed` | 是否完成完整参考调用。不能把 `selected_intervals` 结果说成全 WGS。 |
| `haplotypecaller_workers_requested`、`haplotypecaller_used_parallel`、`haplotypecaller_serial_reason` | 请求进程数、实际并行状态和串行原因。HC 总阶段的 `complete_worker_evidence.pipeline` 记录有序流水线统计。 |
| `resumed`、`functional_annotations_created`、`association_performed` | 续跑状态和下游范围。后两项为假，功能注释与关联分析另行处理。 |

### 续跑和后续分析

使用相同参数设置 `resume=True`，或在示例脚本后追加 `--resume`。程序核验输入、代码、工具、选项和结果绑定后可以复用已提交阶段。阶段内部退出、留下未提交目录时，请先检查该阶段日志，改用新目录运行。重新打开完整结果时返回原完成记录。gzip 完整性检查也不替代原始输入的全文件 SHA-256 归档。

BED 保留完整缺失，半缺失、非二倍体或未拆分多等位 GT 会触发检查。没有常染色体变异时拆分目录为空，`PLINK.status` 为 `no_autosomal_variants`，`all_hard_calls_verified` 为 `None`。BED 不保存相位和原始多等位表示，请保留原 VCF。多人分析应保留各样本的 GVCF，按队列规则联合分型、统一变异轴和质控，再生成队列 BED/BIM/FAM。单样本 VCF 未列出的位点不能直接填成 `0/0`。随后[准备缓存](wgs_data_preparation.md)并[运行关联检验](association.md)。

## 实测与来源

单例完整输入上，单卡 **6,552.31 秒**，原软件 CPU **124,586.36 秒**。最终 PLINK 4,582,121 个位点的文件完全相同，GVCF 有 9 条 PL 不同。详见[逐阶段耗时、口径和误差](single_sample_benchmark.md)。

- 方法可查 [fastp](https://doi.org/10.1093/bioinformatics/bty560)、[BWA-MEM](https://arxiv.org/abs/1303.3997)、[Sambamba](https://doi.org/10.1093/bioinformatics/btv098)、[GATK](https://doi.org/10.1038/ng.806)、[SAMtools 和 BCFtools](https://doi.org/10.1093/gigascience/giab008)、[PLINK](https://doi.org/10.1186/s13742-015-0047-8)。
- 格式与源码依据见 [SAM/VCF 规范](https://samtools.github.io/hts-specs/)、[PLINK 文件格式](https://www.cog-genomics.org/plink/1.9/formats)、[PairHMM](../fudan_wgs_toolkit/_preprocessing_gpu/SOURCES.md)、[HC 模块](../fudan_wgs_toolkit/_preprocessing_hc_cuda/SOURCES.md)及[第三方许可](../THIRD_PARTY_NOTICES.md)。
