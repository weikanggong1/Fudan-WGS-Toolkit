# 单样本 WGS 预处理

## 1. 功能与流程

`single_subj_preprocessing` 读取一个样本的两份配对 FASTQ，完成清洗、比对、去重标记、质量重校正、变异检测和质控。它保留中间比对文件、GVCF 和规范化 VCF，再把常染色体双等位基因型转换成 PLINK BED/BIM/FAM。相位、质量、过滤状态和其他记录字段仍从 VCF 读取。

单样本输出可以用于核对样本和变异编码。开展队列分析时，先用各样本 GVCF 进行联合分型，统一样本、变异和等位基因顺序，再按[数据准备说明](wgs_data_preparation.md)提供队列 PLINK 和功能注释。单样本 VCF 缺少某条变异记录时，不能直接将其当作参考纯合。

```mermaid
flowchart TD
    RAW["一例样本<br/>配对 gzip FASTQ"] --> CHECK["核对参考序列 / 字典 / FAI<br/>并行检查两份 gzip 完整性"]
    CHECK --> FASTP["fastp<br/>清洗与读段 QC"]
    FASTP --> MAP["BWA 默认 / BWA-MEM2 可选<br/>SAM 管道传给 samtools"]
    MAP --> SORT["坐标排序<br/>同时写 BAM 与 BAI"]
    SORT --> DUP["sambamba 标记重复<br/>保留 marked BAM"]
    DUP --> CRAM["写 CRAM 与 CRAI<br/>保留原 BQSR 输入语义"]
    CRAM --> RECAL["原 CRAM 单遍解码<br/>有界队列：原 BQSR 引擎与私有位点读取器并行"]
    RECAL --> MERGE["合并未舍入校准表<br/>一次 finalize 与质量量化"]
    RECAL --> REPLAY["异步暂存全部解码记录<br/>保留原顺序与标签"]
    MERGE --> APPLY["原 ApplyBQSR 消费暂存 BAM<br/>重校正 BAM 与 BAI"]
    REPLAY --> APPLY
    APPLY --> HC["HaplotypeCaller<br/>CPU PairHMM 默认 / CUDA 可选"]
    APPLY --> QC["覆盖度单独扫描<br/>比对与插入片段指标共享扫描"]
    HC --> GVCF["单样本 GVCF"]
    GVCF --> GT["GenotypeGVCFs"]
    GT --> NORM["bcftools norm<br/>参考校正与多等位拆分"]
    NORM --> VCF["保留完整规范化 VCF"]
    VCF --> BED["单次 PLINK 转换<br/>完整 GT / 样本轴 / REF-ALT / 顺序回读"]
    BED --> SPLIT["按常染色体分出<br/>BED / BIM / FAM"]
    QC --> DONE["核对阶段输出与最终凭据"]
    SPLIT --> DONE
```

运行时按样本共享一份 CPU 和主存预算。耗时较长的步骤按以下策略调度。

- R1 和 R2 各用一个 CPU 并行检查完整 gzip 流。两份都成功后才启动 fastp，默认使用一个清洗线程保持输出顺序。
- 比对结果通过管道交给排序。并行 BQSR 只解码一遍输入 CRAM，按顺序暂存记录供 ApplyBQSR 使用。HaplotypeCaller 按完整 contig 调度，具体条件见第 5.3 节。
- 默认 `qc_mode="shared"` 合并比对摘要和插入片段统计的读入。达到 4 个 CPU 和 13 GiB 样本预算时，覆盖度与这两项指标使用不同 CPU 集合并行计算。两组各预留 4 GiB 堆和 2 GiB 非堆，控制器预留 1 GiB。预算不足时串行计算。选择 `"separate"` 时分别运行指标工具。
- 提交阶段结果时，若至少有两个文件各达到 1 MiB，可用两个线程计算文件绑定。所有线程结束后再启动下一阶段。

## 2. 安装与固定软件

预处理环境与关联分析的 `environment.yml` 分开。Linux x86-64 使用固定包锁安装全部预处理工具。锁中含 CUDA 编译器，但默认 CPU 路径不使用 GPU。

```bash
git clone https://github.com/weikanggong1/Fudan-WGS-Toolkit.git
cd Fudan-WGS-Toolkit
conda create -n fudan-wgs-preprocessing \
  --file environments/preprocessing-linux-64.explicit.txt
conda activate fudan-wgs-preprocessing
python -m pip install --no-deps --no-build-isolation -e .
```

[预处理环境描述](../environment-preprocessing.yml)列出依赖，Linux x86-64 的固定锁文件给出精确包版本。默认使用原 GATK 4.2.0.0 和 GKL CPU PairHMM。只有显式启用 `pairhmm_backend="cuda"` 才构建 CUDA/JNI 组件，需要兼容的 NVIDIA GPU 和驱动。其余步骤使用 CPU。控制器和工具可分别安装，`conda_prefix` 指向包含科学工具和 JDK 8 的 Conda 环境。

### 2.1 构建固定原软件的源码优化版

使用上述同一 Conda 环境中的 C/C++、make、zlib、JDK 8 和原 GATK jar，在环境外的新目录构建。不替换环境已安装的可执行文件，也不升级科学工具版本。

| 构建入口 | 版本与修改范围 | 传给单样本入口的参数 |
| --- | --- | --- |
| [build_preprocessing_fastp](build_preprocessing_fastp.md) | fastp 0.20.0。`append` 直接追加普通双端通过记录，减少临时字符串和复制。保留过滤、adapter、overlap 和默认 `-w 1`。`original` 构建同源码原版。 | `fastp_source_patch_assets` |
| [build_preprocessing_bwa](build_preprocessing_bwa.md) | BWA 0.7.17。`mate_profile` 在同一 mate 的救援候选间复用 query profile，保留配对统计、动态规划和 tie/rescue 顺序。`original` 构建同源码原版。 | `bwa_source_patch_assets`，同时设 `aligner="bwa"` |
| [build_preprocessing_gatk_sourcepatch](../fudan_wgs_toolkit/_preprocessing_gatk_sourcepatch/README.zh.md) | GATK 4.2.0.0。只编译两个原 BQSR 训练类的对象复用补丁及类加载核验入口，形成独立 overlay jar。ApplyBQSR、HC 和 QC 使用原类。 | `gatk_source_patch_assets` |

每个构建产物都有独立的 `assets.private.json`、源码/补丁/许可 SHA、工具与环境绑定和实际退出收据。fastp/BWA 还核对实际 ELF loader 解析出的全部动态库，包括 Conda libz。若运行环境解析到另一份库，入口会拒绝复用并提示恢复原环境或重新构建。GATK 在科学 JVM 中核对实际加载的类来源和 SHA。构建成功证明编译及相应契约通过，真实数据验收另列。

### 2.2 多个样本共用参考核验

`prepare_preprocessing_reference` 先对一份未压缩参考 FASTA、相邻 `.fai/.dict` 和同环境 samtools 做一次核验，输出新的私有资产目录。准备时完整读取参考两遍：一遍计算 SHA 并核对 FAI 的位置、行长等几何结构。另一遍由原 samtools 计算每条序列的 MD5。多样本随后通过 `reference_validation_assets` 共用该结果。

复用要求 FASTA 的设备、inode、大小、mtime、ctime 不变，sidecar、工具、helper 和收据绑定也必须一致。复制、替换或修改文件后需重新准备。复用不再重复完整扫描 FASTA，但本次索引、known-sites、FASTQ 和输出仍分别核验。一次准备的耗时应计入整批样本的端到端总耗时。

## 3. 输入数据与格式

| 输入 | 文件或结构 | 含义与要求 |
| --- | --- | --- |
| `read1`、`read2` | 两个不同的 gzip FASTQ 文件 | 同一样本、同一测序文库及配对轴的 R1/R2，记录以四行存储名称、序列、分隔行和 Phred+33 质量。两路读段须按配对顺序对应。先执行完整 gzip 校验，再交给 fastp。同一文库的多 lane 数据可按项目规则组成一份配对输入并保留来源。不同文库不应混入这个固定 LB 的单输入。 |
| `reference_fasta` | 未压缩 FASTA，如 `/data/reference/reference.fa` | 本次比对和调用使用的完整参考。不接受 `.gz/.bgz` 参考。默认重新生成序列字典并核对 contig 顺序、长度和 MD5。可使用已绑定的 `reference_validation_assets`。 |
| FASTA 索引 | `reference.fa.fai` 与 `reference.dict` | FAI 与 FASTA 同名追加 `.fai`。字典由 FASTA 最后一个后缀替换为 `.dict`。例如 `reference.fasta` 对应 `reference.fasta.fai`、`reference.dict`。 |
| BWA 索引 | 同一前缀的 `.amb/.ann/.bwt/.pac/.sa` | 默认前缀为 `reference_fasta`。必须由同一参考生成。自备索引应有明确的参考绑定记录。 |
| BWA-MEM2 索引 | `.0123/.amb/.ann/.bwt.2bit.64/.pac` | 仅在选择 MEM2 时使用。不能把 BWA 索引当作 MEM2 索引。可用自动构建器创建新的独立索引。 |
| ALT contig sidecar | 如存在，为 `<reference>.alt` 与 `<index_prefix>.alt` | 两边必须同时存在且内容相同。文件进入输入绑定。它影响 ALT contig 比对策略，不可只换索引而漏掉该文件。 |
| `known_sites` | 长度恰为 3 的路径列表或 tuple | 三份与参考匹配的、BGZF 压缩且带 `.tbi` 的独立 VCF，供 BQSR 标识已知变异。不是本次样本的变异结果。常见组合为两个 indel 资源和一个 dbSNP 资源，具体版本以项目清单为准。 |
| `sample_id` | 非空字符串 | 真实样本 ID，允许英文字母、数字、下划线、点和连字符，不能为 `0`。用于 BAM read group 和 PLINK 的 FID/IID，不从文件名猜测身份。 |
| `output_dir` | 一个样本专用的私有输出目录 | 新目录以 0700 建立。现有目录必须由当前用户拥有且禁止组及其他用户访问。同一目录仅容许一个控制器。结果、命令、绑定及资源记录均保存在这里。 |

单样本 `GenotypeGVCFs` 输出是该样本的变异调用，不等于队列联合分型。多个样本应保留 GVCF，按项目规则联合 genotyping 后形成共同变异轴。不能把各样本 VCF 中未列出的位点直接填成 `0/0`。本入口不执行队列联合分型、VQSR 或队列层面的频率/缺失率筛选。

FASTQ 和已知变异资源的实际路径与身份只写入本地私有凭据。首次调用对输入记录文件身份，gzip 检查证明压缩流可完整读取。`input_content_SHA_assessed=False` 不等于已经对全部原始输入计算 SHA。输出及工具另有 SHA 绑定。

提供 `intervals` 时，使用非空字符串列表，每项为 `contig:start-end`。坐标为 1-based 闭区间，contig 必须出现在 FASTA 索引中，且满足 `1 ≤ start ≤ end ≤ contig 长度`。完整参考调用使用 `None`。

## 4. 全部参数

```text
single_subj_preprocessing(
    read1, read2, reference_fasta, known_sites, output_dir, *,
    sample_id, conda_prefix=None, cpu_threads=None, cpu_affinity=None,
    fastp_threads=1,
    host_memory_limit_gib=None, host_memory_reserve_gib=4,
    aligner="bwa", aligner_executable=None, index_prefix=None,
    pairhmm_backend="cpu", gpu_uuid=None, gpu_memory_limit_gib=2,
    gpu_build_dir=None, intervals=None, qc_mode="shared",
    bqsr_input="cram", qc_exit_fix=True, runtime_build_dir=None,
    bqsr_mode="auto", bqsr_workers=None, bqsr_build_dir=None,
    haplotypecaller_workers=None, haplotypecaller_guard_assets=None,
    haplotypecaller_guard_build_dir=None,
    gatk_source_patch_assets=None, fastp_source_patch_assets=None,
    bwa_source_patch_assets=None, reference_validation_assets=None,
    resume=False,
)
```

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `read1` | 必填 | R1 gzip FASTQ 路径。 |
| `read2` | 必填 | 同配对轴的 R2 gzip FASTQ 路径。 |
| `reference_fasta` | 必填 | 未压缩参考 FASTA。相应字典、FAI 和选定比对索引必须已存在。 |
| `known_sites` | 必填 | 三份独立 BQSR VCF 的路径列表，每份均需 `.tbi`。 |
| `output_dir` | 必填 | 当前样本的独立输出目录。 |
| `sample_id` | 必填、keyword-only | 真实样本 ID。设置 RG 中的 ID/SM/LB，平台为 ILLUMINA，FID/IID 均取该 ID。 |
| `conda_prefix` | `None` | 科学工具环境路径。`None` 使用当前 `CONDA_PREFIX`。Toolkit 控制器可来自另一个 Python≥3.10 环境。工具及实际解析的动态库均记录绑定。 |
| `cpu_threads` | `None` | 整个调用的 CPU 数预算，至少 2。默认取允许 CPU 集和可见有限祖先 CPU quota 中的较小值。不按物理机器的全部核心数申请。 |
| `cpu_affinity` | `None` | 可使用的 Linux CPU 编号列表，不重复且须在当前允许集合内。最终最多取 `cpu_threads` 和实际 quota 允许的数量，调用结束恢复调用线程原 affinity。 |
| `fastp_threads` | `1` | 默认单清洗 worker，固定 fastp 0.20.0 的成对读段输出顺序。读入和两路压缩写出仍由原软件处理。可显式设为不超过 CPU 预算的 1–16。`None` 使用至多 6 个 worker。并行模式的跨次输出顺序可能变化，后续 PL 也可能受影响。 |
| `host_memory_limit_gib` | `None` | 任务主存准入与进程树 PSS 监控预算。默认不超过 64 GiB，且扣除实时预留后能被当前主存准入。至少 12 GiB。MEM2 阶段要求至少 32 GiB 的 prospective 预算。 |
| `host_memory_reserve_gib` | `4` | 阶段启动时，在可见有限祖先 cgroup 和物理可用内存中保留的 GiB。不是独占主存或新建硬配额。 |
| `aligner` | `"bwa"` | `"bwa"` 或显式 `"bwa-mem2"`。比对科学参数固定保留 `-K 10000000 -M -Y`。 |
| `aligner_executable` | `None` | 默认使用环境中的对应程序。可给显式源码构建的比对器路径，二进制及派发 companion 均绑定 SHA。选择 `bwa_source_patch_assets` 时由资产指定程序，不再另填本参数。 |
| `index_prefix` | `None` | 默认与参考路径相同。MEM2 可指向独立派生索引前缀。必须确证索引来自当前参考，并匹配 ALT sidecar。 |
| `pairhmm_backend` | `"cpu"` | `"cpu"` 保留原 GATK/GKL。`"cuda"` 显式使用项目 CUDA/JNI PairHMM。其余 GATK 阶段仍在 CPU。 |
| `gpu_uuid` | `None` | CUDA 模式必填一个经项目分配的完整物理 GPU UUID。不能只凭编号猜测任务归属。CPU 模式不启用 GPU。 |
| `gpu_memory_limit_gib` | `2` | CUDA PairHMM 自有设备缓冲区预算，上限为 18 GiB。不代表整卡占用，也不限制其他项目。 |
| `gpu_build_dir` | `None` | CUDA/JNI 构建目录，默认 `<output_dir>/gpu_build`。可复用同一 Conda prefix 的已绑定构建产物，重新核对各文件 SHA。 |
| `intervals` | `None` | 默认完整参考。显式列表只限制 HC、genotyping 和覆盖度 QC 的区间。FASTQ 清洗、比对、重复标记和 BQSR 仍处理所给读段。此时结果标为局部调用。 |
| `qc_mode` | `"shared"` | 共享一次 SAM 遍历计算 alignment summary 与 insert-size 两类指标。`"separate"` 分别调用原工具。覆盖度 `CollectWgsMetrics` 始终另算。 |
| `bqsr_input` | `"cram"` | 当前仅发布 CRAM 语义。`"bam"` 会明确拒绝。CRAM 会重新表示部分比对标签，不能直接换成 BAM 后称科学输入完全相同。 |
| `qc_exit_fix` | `True` | 通过同一 Conda Java 编译的项目入口运行原 Picard QC。原工具正常关闭并返回后，正常退出 JVM，消除 R 子进程管理线程的空闲等待。指标、直方图、绘图及错误退出保留。`False` 使用原 GATK 启动入口，供同配置对照。 |
| `runtime_build_dir` | `None` | QC 入口构建目录，默认 `<output_dir>/runtime_build`。可复用同一 Conda、项目源码与原 GATK jar 绑定的已提交构建。构建耗时计入端到端耗时，不修改 Conda 或原软件 jar。 |
| `bqsr_mode` | `"auto"` | `"original"` 使用原 BaseRecalibrator/ApplyBQSR。`"parallel"` 单遍解码并由独立原 GATK 引擎并行训练，合并未舍入内部表后只做一次全局 finalize 和量化，再由原 ApplyBQSR 应用。`"auto"` 在已分配 CPU 至少 4 核时选并行，否则选原路径。所有路径均先消费原 CRAM 解码语义。 |
| `bqsr_workers` | `None` | 并行训练 worker 数。默认最多 16，并给读入和写出留出 2 个 CPU 预算。每个 worker 使用自己的原引擎、参考与已知位点读取器、协变量缓存和 header。相邻 16 条合格记录送往同一 worker，减少重复查询与解析。仅用于实际选中的 parallel 模式。不能超过 `max(1, 实际有效 CPU 数 - 2)`，有效 CPU 数已结合请求、允许 CPU 集与有限 quota 裁剪。 |
| `bqsr_build_dir` | `None` | 并行 BQSR 入口的独立构建目录，默认 `<output_dir>/bqsr_build`。只用同一 Conda 的 Java/JAR，已提交构建可按源码、环境和 SHA 复用。 |
| `haplotypecaller_workers` | `None` | 总预算内自动选择最多 2–3 个原 CPU JVM。`1` 明确原串行，`2/3` 请求对应数量。原参数、适用范围和预算见[第 5.3 节](#hc-whole-contig)。 |
| `haplotypecaller_guard_assets` | `None` | 已构建guard的完整资产对象或JSON路径。None在运行目录构建，绑定同原Java/GATK。 |
| `haplotypecaller_guard_build_dir` | `None` | 可选新构建目录。默认私有运行目录hc_guard_build，源码与成功收据严格绑定。 |
| `gatk_source_patch_assets` | `None` | 可选的原 GATK 4.2.0.0 源码补丁已提交 assets 字典或 JSON 绝对路径。仅 BQSR 训练加载两个优化原类，原/并行/auto 两路径均核验同 JVM 的实际类来源与 SHA。ApplyBQSR、调用与 QC 保持原入口。独立构建和环境/源码绑定见[构建说明](../fudan_wgs_toolkit/_preprocessing_gatk_sourcepatch/README.zh.md)。`None` 保留已有行为。 |
| `fastp_source_patch_assets` | `None` | `build_preprocessing_fastp` 返回的已提交字典或 `assets.private.json` 绝对路径。支持 `original/append`，入口使用其中绑定的程序与动态库。`None` 使用环境安装的 fastp。 |
| `bwa_source_patch_assets` | `None` | `build_preprocessing_bwa` 返回的已提交字典或 JSON 绝对路径。支持 `original/mate_profile`，必须为同一 Conda prefix 且 `aligner="bwa"`。无需另填 `aligner_executable`。若显式给出，必须与绑定程序相同。无需环境中另有 BWA 程序。参考 BWA 索引仍须提供。 |
| `reference_validation_assets` | `None` | `prepare_preprocessing_reference` 返回的资产字典或 JSON 绝对路径。复用同一物理参考文件的完整核验。`None` 在本次调用中重新生成并核对参考字典。该资产不替代比对索引或 known-sites 的核验。 |
| `resume` | `False` | `True` 仅复用输入、工具、源码及选项一致且输出绑定通过的已提交阶段。未完成阶段保留原记录，不覆盖后重跑。需要新的输出目录。 |

输出目录按 0700 权限管理，须与输入、工具和源码资产分开。运行计划、日志、命令、工具记录和结果可能包含私有路径或样本信息，均留在项目许可的存储空间。

运行前检查 CPU 亲和性、磁盘、主机和 cgroup 可用内存。运行中按整例汇总进程树 PSS，持续核对可用余量。达到限制时保留错误凭据并终止相应任务。PSS 采样用于运行保护，不能代替操作系统硬性内存配额。

## 5. Python 调用

### 5.1 默认 CPU 路径

以下路径与样本名仅说明格式，应替换为自己项目清单中的真实输入。示例不会创建模拟测序或伪表型。

```python
import os
from pathlib import Path
from fudan_wgs_toolkit import single_subj_preprocessing

conda_prefix = os.environ.get("WGS_TOOLS_PREFIX") or os.environ["CONDA_PREFIX"]
read1_path = Path("/data/project/subject_example_R1.fastq.gz")
read2_path = Path("/data/project/subject_example_R2.fastq.gz")
reference_fasta = Path("/data/reference/reference.fa")
known_site_vcfs = [
    "/data/reference/known_indels_a.vcf.gz",
    "/data/reference/known_indels_b.vcf.gz",
    "/data/reference/known_snps.vcf.gz",
]
output_directory = Path("/results/project/subject_example_cpu")
true_sample_id = "subject_example"  # 改为真实样本清单中的 ID。

# 从已分配给本任务的允许集合中选 9 核；共享节点应使用项目分配的集合。
allowed_cpu_ids = sorted(os.sched_getaffinity(0))
selected_cpu_ids = allowed_cpu_ids[:9]

result = single_subj_preprocessing(
    read1=read1_path,
    read2=read2_path,
    reference_fasta=reference_fasta,
    known_sites=known_site_vcfs,
    output_dir=output_directory,
    sample_id=true_sample_id,
    conda_prefix=conda_prefix,
    cpu_threads=len(selected_cpu_ids),
    cpu_affinity=selected_cpu_ids,
    host_memory_limit_gib=48,
    host_memory_reserve_gib=4,
    aligner="bwa",
    pairhmm_backend="cpu",
    intervals=None,               # 完整参考；不是只跑示例窗口。
    qc_mode="shared",
    bqsr_input="cram",
    qc_exit_fix=True,              # 原 QC 正常返回后退出，省去线程空闲超时。
    bqsr_mode="auto",              # >=4 核并行训练；较小 CPU 预算保留原路径。
    resume=False,
)
print(result["status"], result["scope"])
print(result["vcf"], result["plink_directory"])
```

正式调用至少需要两个实际可用 CPU。上述允许集的前九核只是单机示例，不能代替调度器的项目资源分配。

做明确的小规模调用时，保留相同参数，只将 `intervals` 改为自己私有区域清单中的列表，并使用新目录：

```python
import json

calling_intervals = json.loads(
    Path("/data/project/calling_intervals.json").read_text()
)
# 将上例的 intervals 设置为 calling_intervals，
# output_dir 设置为独立小规模目录；结果 scope 为 selected_intervals。
```

<a id="source-optimizations"></a>

### 5.2 三个源码补丁与参考核验复用

以下示例完整展示构建与单样本调用。路径均为格式示例。先准备真实配对 FASTQ、同版本参考、索引和三份 known-sites。构建目录必须是新目录，保存后不得移动或改写。资产可为后续同环境样本复用，但每个样本使用独立输出目录。

```python
import os
from pathlib import Path
from fudan_wgs_toolkit import single_subj_preprocessing
from fudan_wgs_toolkit.build_preprocessing_fastp import build_preprocessing_fastp
from fudan_wgs_toolkit.build_preprocessing_bwa import build_preprocessing_bwa
from fudan_wgs_toolkit.build_preprocessing_gatk_sourcepatch import build_preprocessing_gatk_sourcepatch
from fudan_wgs_toolkit.preprocessing_reference import prepare_preprocessing_reference

conda_prefix = os.environ.get("WGS_TOOLS_PREFIX") or os.environ["CONDA_PREFIX"]
reference_fasta = Path("/data/reference/reference.fa")
# 必须改为调度器分配给本项目的 CPU 集合，而非其他任务使用的核心。
project_cpu_ids = [0, 1, 2, 3, 4, 5, 6, 7]
build_cpu_ids = project_cpu_ids[:2]

fastp_assets = build_preprocessing_fastp(
    conda_prefix=conda_prefix,
    build_dir="/work/build/fastp_append",
    variant="append",  # 同源码原版对照另建目录，设为 original。
    cpu_affinity=build_cpu_ids,
    host_memory_limit_gib=2,
    host_memory_reserve_gib=4,
)
bwa_assets = build_preprocessing_bwa(
    conda_prefix=conda_prefix,
    build_dir="/work/build/bwa_mate_profile",
    variant="mate_profile",  # 同源码原版对照设为 original。
    cpu_affinity=build_cpu_ids,
    host_memory_limit_gib=2,
    host_memory_reserve_gib=4,
)
gatk_assets = build_preprocessing_gatk_sourcepatch(
    conda_prefix=conda_prefix,
    build_dir="/work/build/gatk_bqsr_sourcepatch",
    cpu_affinity=build_cpu_ids,
    host_memory_limit_gib=4,
    host_memory_reserve_gib=4,
)
reference_assets = prepare_preprocessing_reference(
    reference_fasta=reference_fasta,
    conda_prefix=conda_prefix,
    output_dir="/work/reference_validation",
    cpu_affinity=build_cpu_ids[:1],
    host_memory_limit_gib=2,
    host_memory_reserve_gib=4,
    resume=False,  # 同一资产目录再次核验使用 True。
)

result = single_subj_preprocessing(
    read1="/data/project/sample_R1.fastq.gz",
    read2="/data/project/sample_R2.fastq.gz",
    reference_fasta=reference_fasta,
    known_sites=[
        "/data/reference/known_indels_a.vcf.gz",
        "/data/reference/known_indels_b.vcf.gz",
        "/data/reference/known_snps.vcf.gz",
    ],
    output_dir="/results/project/sample_sourcepatch",
    sample_id="sample",  # 替换为真实清单中的唯一 ID。
    conda_prefix=conda_prefix,
    cpu_threads=len(project_cpu_ids),
    cpu_affinity=project_cpu_ids,
    fastp_threads=1,
    host_memory_limit_gib=48,
    host_memory_reserve_gib=4,
    aligner="bwa",
    pairhmm_backend="cpu",
    intervals=None,  # 对所给全部读段进行完整参考调用。
    bqsr_mode="parallel",
    fastp_source_patch_assets=fastp_assets,
    bwa_source_patch_assets=bwa_assets,
    gatk_source_patch_assets=gatk_assets,
    reference_validation_assets=reference_assets,
    resume=False,
)
print(result["status"], result["gvcf"], result["plink_directory"])
```

源码下载来自固定官方版本并核对 SHA，离线可通过 fastp/BWA 的 `source_archive` 或 GATK 的 `upstream_source_dir` 指定同一份固定源码。fastp 为 MIT、BWA 为 GPLv3、GATK 为 Apache 2.0。各构建保留原许可。输出资产中的路径、环境身份和运行凭据应私有保存。参数为 `None` 时仍使用原有工具与核验路径，源码补丁不会自动启用。

<a id="hc-whole-contig"></a>

### 5.3 完整 contig 的原 HaplotypeCaller 并行

本版本将原 HaplotypeCaller（HC）的组装与变异检测按完整 contig 并行，保留原 GATK 4.2.0.0 CPU HC 的打分、过滤和 GVCF 参考块算法，将完整 contig 分配给少量原 JVM。它只用于固定默认的单 BAM、CPU、完整参考 GVCF。CUDA 和显式小区间继续使用原路径。普通变异调用、自定义注释或读段过滤不在这一并行路径范围。

原 HTSJDK 对重校正 BAM 做一次完整读取，核对 CRC/EOF、压缩字节 SHA、原 GATK 来源和参考字典。任一比对起点原始 mapped 读段数超过 50 的 contig 全部留在同一 JVM，保持原字典顺序为子序列。其他 contig 可分给各 JVM。调度成本 `length + 100 × original_filter_passing_reads` 只是启发式，不跳过低深度、空 contig 或读段，不将任务数当耗时比例。

```mermaid
flowchart TD
    R["重校正 BAM + BAI<br/>完整参考 FASTA / FAI / dict"] --> S{"固定默认 CPU GVCF<br/>且共享预算可容纳?"}
    S -->|否| O["执行原串行 HC<br/>私有记录选择原因"]
    S -->|是| G["原 HTSJDK 一次完整扫描<br/>CRC / EOF / SHA / 默认来源"]
    G --> P["完整 contig 分组<br/>raw-risk 同 JVM、保持原顺序"]
    P --> I["每组绑定 interval_list<br/>完整原 dict 头 + 1..length"]
    I --> H["2–3 个原 CPU HC JVM<br/>同任务 CPU 与总主存预算，OMP1"]
    H --> M["有界逐行合并<br/>保留每个实际 shard 的原命令头"]
    M --> V["原 bgzip / tabix<br/>完整 gzip 和索引回读"]
    V --> D["原 GenotypeGVCFs 单 JVM<br/>规范化 VCF / PLINK 及回读"]
    O --> D
```

新增参数与格式：

| 参数 | 默认与格式 | 输入或输出含义 |
| --- | --- | --- |
| `haplotypecaller_workers` | `None`、`1`、`2` 或 `3`，不接受布尔值 | `None` 在可用总预算内自动选 2–3 个原 JVM。`1` 明确串行。2/3 请求对应数量。原 heap、每 JVM 2 GiB 非堆和控制器 1 GiB 必须合计可容纳，否则回原串行并私有说明。 |
| `haplotypecaller_guard_assets` | `None`、资产 JSON 路径或完整对象 | 可选已构建 guard。None 在当前运行目录构建。guard 使用同 Conda Java 和原 GATK jar，只核验输入、不改写 BAM。 |
| `haplotypecaller_guard_build_dir` | `None` 或新目录路径 | 默认运行目录 `hc_guard_build`。已有产物须有完全相同的源码、工具、前缀和成功收据。 |

独立构建只编译项目 Java guard 与无输入 probe，不读取 BAM 或运行 HC：

```python
from fudan_wgs_toolkit.build_preprocessing_hc_guard import build_preprocessing_hc_guard

guard_assets = build_preprocessing_hc_guard(
    conda_prefix="/tools/wgs-env",       # 已安装原 GATK 4.2.0.0、JDK8 的环境
    build_dir="/analysis/guard-build",  # 新建私有目录，不能覆盖环境
    cpu_affinity=[0],                   # 当前允许的 Linux CPU 编号
    host_memory_limit_gib=4,            # 构建任务 PSS 准入预算
    host_memory_reserve_gib=10,         # 共享节点实时预留
)
# 在第 5.1 或 5.2 节的完整单样本调用中增加以下 keyword：
# haplotypecaller_workers=None,
# haplotypecaller_guard_assets=guard_assets,
```

CLI 继续接受第6节完整配置 JSON 的 Python 参数名，另可使用 `single_subj_preprocessing --config config.json --haplotypecaller-workers 1` 明确串行。与 JSON 中设置冲突会拒绝。构建 CLI 为 `build-preprocessing-hc-guard --conda-prefix /tools/wgs-env --build-dir /analysis/guard-build`。

原科学命令仍为 `gatk --java-options "原堆、CPU与临时目录参数" HaplotypeCaller -R reference.fa -I recal.bam -O sample.g.vcf.gz --emit-ref-confidence GVCF --native-pair-hmm-threads N`。各并行 JVM 仅使用自己的输出/tmp、CPU集合和 `-L whole_contigs.interval_list`。每份 interval_list 保留完整原 `.dict` 头，所选 contig 全部为 1..length。冒号、星号等合法名称作为字段保存，不按区间表达式拆解。

最终输出路径与格式不变。完整 body、等位基因、GT/FORMAT/INFO/QUAL/FILTER 和记录顺序均需核验。每个实际 shard 的原 GATKCommandLine 保留，其他头必须相同，不伪造串行执行头。索引回读用完整 contig BED 字段避免名称歧义。保留 plain 合并文件和完整查询日志，额外 I/O 计入总耗时。最终 HC aggregate 与子 stage 的时钟相互重叠，不能相加。

每个 HaplotypeCaller JVM 预留 8 GiB 堆和 2 GiB 非堆，控制器预留 1 GiB。两个 JVM 至少需要 21 GiB，三个需要 31 GiB。实际并行数还受 CPU 数量、可用内存和分组结果限制。恢复时重新核对分片、合并、索引和回读记录。

本版本还修正原入口的一项环境问题：先移除继承的 `GATK_LOCAL_JAR`、`GATK_SPARK_JAR`，再由本次计划明确指定原 jar，避免外部变量改变实际科学类来源。SamJdk 原默认设置不变。

源码依据：[原 AssemblyRegionWalker](https://github.com/broadinstitute/gatk/blob/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/engine/AssemblyRegionWalker.java)、[原 PositionalDownsampler](https://github.com/broadinstitute/gatk/blob/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/utils/downsampling/PositionalDownsampler.java)、[原 HaplotypeCallerEngine](https://github.com/broadinstitute/gatk/blob/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/tools/walkers/haplotypecaller/HaplotypeCallerEngine.java)、[HTS 格式规范](https://samtools.github.io/hts-specs/)。GATK 方法引用沿用第9节 DePristo 等文献。这里没有更换调用算法。

### 5.4 可选源码 BWA-MEM2

```python
from fudan_wgs_toolkit.build_preprocessing_aligner import build_preprocessing_aligner

# 显式请求官方源码编译与新的参考索引，不覆盖原 BWA 索引。
# 全参考索引需较多主存；构建器先检查实时可用量和预留。
aligner_assets = build_preprocessing_aligner(
    conda_prefix=conda_prefix,
    build_dir="/results/project/aligner_build",
    reference=reference_fasta,
    cpu_affinity=selected_cpu_ids[:1],
)

mem2_result = single_subj_preprocessing(
    read1=read1_path,
    read2=read2_path,
    reference_fasta=reference_fasta,
    known_sites=known_site_vcfs,
    output_dir="/results/project/subject_example_mem2",
    sample_id=true_sample_id,
    conda_prefix=conda_prefix,
    cpu_threads=len(selected_cpu_ids),
    cpu_affinity=selected_cpu_ids,
    host_memory_limit_gib=48,
    aligner="bwa-mem2",
    aligner_executable=aligner_assets["executable"],
    index_prefix=aligner_assets["index_prefix"],
    pairhmm_backend="cpu",
    bqsr_input="cram",
)
```

构建器固定官方 v2.3 的 commit `7aa5ff6c3330490e5629ab9b7327683d2dce02d6` 与 safestringlib 子模块 `245c4b8cff1d2e7338b7f3a82828fc8e72b29549`。该 commit 的 CLI 自身报告 `2.2.1`，凭据同时保留 tag、commit、真实版本文字和二进制 SHA。使用一核 Conda 编译器。参考索引按 **28 倍未压缩 FASTA 字节数加 50 GiB 实时预留**准入，另检查磁盘空间。只编译时可设 `reference=None`，但随后必须提供来源明确且与参考匹配的现成 MEM2 索引。

### 5.5 可选 CUDA PairHMM

```python
# PROJECT_GPU_UUID 应由本项目的资源分配记录提供完整 GPU UUID。
assigned_gpu_uuid = os.environ["PROJECT_GPU_UUID"]

cuda_result = single_subj_preprocessing(
    read1=read1_path,
    read2=read2_path,
    reference_fasta=reference_fasta,
    known_sites=known_site_vcfs,
    output_dir="/results/project/subject_example_cuda",
    sample_id=true_sample_id,
    conda_prefix=conda_prefix,
    cpu_threads=len(selected_cpu_ids),
    cpu_affinity=selected_cpu_ids,
    host_memory_limit_gib=48,
    aligner="bwa",
    pairhmm_backend="cuda",
    gpu_uuid=assigned_gpu_uuid,
    gpu_memory_limit_gib=2,
    gpu_build_dir="/results/project/pairhmm_build",
    intervals=calling_intervals,  # 明确的小规模区间调用。
    qc_mode="shared",
    bqsr_input="cram",
)
print(cuda_result["actual_GPU_work"])
```

首次调用自动用同一环境编译 C++/CUDA/JNI。可复用已绑定构建目录。完成凭据按实际 GPU 调用和 pair 计数记录是否执行科学计算，不能用加载库、初始化 CUDA 或存在进程代替。GPU 尝试与数值下溢后的原 GKL double 复核分别计数，后者不能当作纯 GPU 完成。CUDA 当前为可选功能，下面的真实小区间没有提速。

## 6. 命令行调用

将 Python 参数名原样写成 JSON。`Path` 改为字符串，布尔值采用 JSON 的 `true/false`。例如 `preprocessing.private.json`：

```json
{
  "read1": "/data/project/subject_example_R1.fastq.gz",
  "read2": "/data/project/subject_example_R2.fastq.gz",
  "reference_fasta": "/data/reference/reference.fa",
  "known_sites": [
    "/data/reference/known_indels_a.vcf.gz",
    "/data/reference/known_indels_b.vcf.gz",
    "/data/reference/known_snps.vcf.gz"
  ],
  "output_dir": "/results/project/subject_example_cpu",
  "sample_id": "subject_example",
  "conda_prefix": "/opt/conda/envs/fudan-wgs-preprocessing",
  "cpu_threads": 9,
  "cpu_affinity": [0, 1, 2, 3, 4, 5, 6, 7, 8],
  "host_memory_limit_gib": 48,
  "host_memory_reserve_gib": 4,
  "aligner": "bwa",
  "pairhmm_backend": "cpu",
  "intervals": null,
  "qc_mode": "shared",
  "bqsr_input": "cram",
  "qc_exit_fix": true,
  "bqsr_mode": "auto",
  "resume": false
}
```

CPU 编号需改为当前项目获分配的编号。这个 JSON 含真实运行路径与身份时应私有保存。

```bash
conda activate fudan-wgs-preprocessing
single_subj_preprocessing --config preprocessing.private.json

# 与上面的 console entry 等价。
python -m fudan_wgs_toolkit.single_preprocessing \
  --config preprocessing.private.json
```

可选的源码资产需要先独立构建，再把资产 JSON 路径加入上述运行配置：

```bash
python -m fudan_wgs_toolkit.build_preprocessing_fastp \
  --conda-prefix /opt/conda/envs/fudan-wgs-preprocessing \
  --build-dir /work/build/fastp_append --variant append --cpu-affinity 0,1
python -m fudan_wgs_toolkit.build_preprocessing_bwa \
  --conda-prefix /opt/conda/envs/fudan-wgs-preprocessing \
  --build-dir /work/build/bwa_mate_profile --variant mate_profile --cpu-affinity 0,1
python -m fudan_wgs_toolkit.build_preprocessing_gatk_sourcepatch \
  --conda-prefix /opt/conda/envs/fudan-wgs-preprocessing \
  --build-dir /work/build/gatk_bqsr_sourcepatch --cpu-affinity 0,1
```

参考核验也使用 Python 参数名的配置文件，例如 `reference_validation.private.json`：

```json
{
  "reference_fasta": "/data/reference/reference.fa",
  "conda_prefix": "/opt/conda/envs/fudan-wgs-preprocessing",
  "output_dir": "/work/reference_validation",
  "cpu_affinity": [0],
  "host_memory_limit_gib": 2,
  "host_memory_reserve_gib": 4,
  "resume": false
}
```

```bash
python -m fudan_wgs_toolkit.preprocessing_reference \
  --config reference_validation.private.json
```

完整运行 JSON 保留本节前面的全部输入，另加入以下四项，并使用新的 `output_dir`。运行命令仍为 `single_subj_preprocessing --config preprocessing.private.json`。

```json
{
  "fastp_source_patch_assets": "/work/build/fastp_append/assets.private.json",
  "bwa_source_patch_assets": "/work/build/bwa_mate_profile/assets.private.json",
  "gatk_source_patch_assets": "/work/build/gatk_bqsr_sourcepatch/assets.private.json",
  "reference_validation_assets": "/work/reference_validation/assets.private.json"
}
```

这是加入完整 JSON 的字段片段，不能单独作为运行配置。resume 不接受把已提交结果改标成另一份源码或工具。资产、源码、工具、实际动态库或输入身份变化后，恢复原绑定或在新目录重新运行。

## 7. 输出、完整性与恢复

```text
output_dir/
├── plan.private.json                 输入、源码、工具、选项与预算绑定
├── journal.private.jsonl             已提交阶段记录
├── stages/<stage>/                   命令、私有日志、退出与资源凭据
├── runtime_build/                    默认 QC 构建、源码与提交收据
├── bqsr_build/                       选择并行 BQSR 时的默认构建目录
├── bqsr_training.private.json        并行训练计数、队列和 worker 关闭凭据
├── bqsr_sourcepatch.private.json     可选：训练 JVM 实际类来源和 SHA
├── files/
│   ├── clean_1.fq.gz / clean_2.fq.gz
│   ├── sorted.bam / sorted.bam.bai
│   ├── marked.bam
│   ├── marked.cram / marked.cram.crai
│   ├── recal.table
│   ├── canonical_bqsr.bam            并行路径保留的原 CRAM 解码工作文件
│   ├── recalibrated.bam / recalibrated.bam.bai
│   ├── sample.g.vcf.gz / sample.g.vcf.gz.tbi
│   ├── genotyped.vcf.gz / genotyped.vcf.gz.tbi
│   ├── normalized.vcf.gz / normalized.vcf.gz.tbi
│   ├── wgs_metrics.txt
│   ├── qc.*                          共享 QC 的表、插入片段与读长 PDF
│   └── autosomes.bed / .bim / .fam   单次转换的完整常染色体数据
├── finalization/attempt_<id>/
│   ├── vcf_oracle/                   VCF 独立 GT 与变异轴
│   └── plink/chr<chromosome>.*       逐染色体 BED/BIM/FAM
└── complete.private.json            全部核验通过后的完成凭据
```

`result` 是可 JSON 序列化的字典，主要字段如下。

三种源码构建目录和参考核验目录由调用者单独指定，可供多个样本复用。它们不合并到样本的 `files/` 中。样本计划绑定完整资产及相应源码、工具、库和收据，收尾再次核验。fastp/BWA 是否使用补丁及其 variant 以 `plan.private.json` 的资产记录为准。

| 字段 | 含义 |
| --- | --- |
| `status` | 所有要求阶段和最终回读完成后为 `complete_verified`。仅有输出文件或活进程不构成完成。 |
| `scope` | `complete_reference` 或显式小区间的 `selected_intervals`。 |
| `gvcf`、`vcf` | 保留的 GVCF 和规范化 VCF 路径。 |
| `plink_directory` | 本次成功收尾 attempt 下的逐染色体 PLINK 目录。只为实际含变异的常染色体生成文件。 |
| `scan` | 完整 VCF 样本轴检查、常染色体变异数、各染色体计数及排除的非常染色体记录。 |
| `PLINK` | 完整 hard-call、样本 FID/IID、ID、REF/ALT、顺序及 BED 填充位核验结果和输出绑定。 |
| `stages` | 已提交阶段的实际命令、退出、wall、采样 PSS 和 CPU 时间。`reaped_child_cpu_user_seconds/system_seconds` 为该阶段已 wait 工具及后代的 CPU，计算一次。`controller_cpu_user_seconds/system_seconds` 另列 Python 控制器的监控、提交与哈希成本。线程 CPU 不再重复加入工具总量。 |
| `bqsr_mode`、`bqsr_workers` | 实际选中的训练路径与 worker 数，区别于请求的 `auto` 选项。 |
| `gatk_source_patch_applied`、`gatk_source_patch_class_audit` | 是否启用可选原源码补丁，以及科学 JVM 的实际类来源/SHA 凭据路径。类加载核验与训练成功分别记录。 |
| `total_wall_seconds` | 本次调用实际总耗时，包含校验、输出哈希和收尾工作。复用完成结果时返回原完成凭据中的值。 |
| `final_PLINK_readback_seconds` | 收尾中的独立 VCF 扫描、转换和完整 PLINK 回读耗时。 |
| `actual_GPU_work`、`GPU_evidence` | 按实际 CUDA PairHMM 调用计数与审计记录得到的执行覆盖。CPU 模式不声称 GPU 科学执行。 |
| `full_reference_calling_completed` | 是否完成完整参考调用。不能把 `selected_intervals` 结果说成全 WGS。 |

BED 使用 variant-major 格式：BIM 第一行对应第一个变异，FAM 第一行对应第一个样本。当前单样本每变异占一个字节，其高六位须为零填充。A1 固定为 VCF ALT、A2 固定为 VCF REF。ID 为 `CHR:POS:REF:ALT`，CHR 为未加 `chr` 的常染色体编号。完整缺失保留为 missing。半缺失、非二倍体或未拆分多等位 GT 明确报错，不静默填补。`.fam` 中 FID/IID 保留真实 `sample_id`，父母、性别和 phenotype 列是格式占位的未知值，不代表已生成关联表型。见 [PLINK BED 格式](https://www.cog-genomics.org/plink/1.9/formats#bed)。

`bcftools norm -m -any` 按实际工具默认规则拆分多等位。拆分后的双等位 hard-call 可逐项核对，但不能称原多等位 GT 或相位在 BED 中无损保存。双等位 `*` 或 symbolic ALT 的处理以实际 PLINK 转换与完整 allele/GT 回读为准。原 VCF 始终保留。若没有常染色体变异，`PLINK.status="no_autosomal_variants"`、`all_hard_calls_verified=None`，提供真实的空输出目录，不宣称有零变异 BED 完成了数值检验。

逐染色体输出以 `result["plink_directory"]` 为准。程序用独立的 VCF 记录逐项核对样本、变异 ID、染色体、坐标、等位基因、顺序与 GT。每批最多比较 65,536 条单样本 BED 编码，同时检查填充位、截断与尾部多余数据。单样本 FAM 应有一行六列。没有常染色体变异时目录为空，`PLINK.status` 为 `no_autosomal_variants`。

### 恢复中断的运行

重新调用相同参数并设置 `resume=True`。输入、参考、工具、代码、运行选项和阶段凭据必须与已有计划一致。未指定 `host_memory_limit_gib` 时沿用首次确定的上限，新启动的阶段仍须通过当前剩余资源检查。已提交的阶段须有成功退出记录、匹配的命令和输出文件绑定。只读恢复已完成任务时，还会核验 GVCF、规范化 VCF、完整常染色体 PLINK、逐染色体 PLINK 文件集合与变异数。

若进程在两阶段之间中断，下一次运行会复用已提交结果。阶段内留下的失败文件和日志保存在原目录。遇到未提交的阶段目录、旧版运行计划、文件变化或验证失败时，检查记录后使用新输出目录重新运行。

## 8. 对应原软件命令

以下是原 CPU 工具路径的科学命令，对应 `bqsr_mode="original"`、`qc_exit_fix=False`、`haplotypecaller_workers=1`。路径仅说明结构。Python 入口额外负责资源准入、gzip/参考核验、绑定、阶段提交和完整 PLINK 回读。完整软件版本与命令写入私有凭据。下列工具本身没有覆盖这些附加审计步骤。

```bash
set -euo pipefail
reference_fasta=/data/reference/reference.fa
read1_path=/data/project/subject_example_R1.fastq.gz
read2_path=/data/project/subject_example_R2.fastq.gz
sample_id=subject_example
output_directory=/results/project/original_commands
known_indels_a=/data/reference/known_indels_a.vcf.gz
known_indels_b=/data/reference/known_indels_b.vcf.gz
known_snps=/data/reference/known_snps.vcf.gz
cpu_threads=3
aligner_threads=2
java_common_options="-XX:ActiveProcessorCount=${cpu_threads} -XX:ParallelGCThreads=1 -Djava.io.tmpdir=${output_directory}/tmp"
mkdir -p "$output_directory/tmp"

# 1. 原始压缩流与清洗。
gzip -t -- "$read1_path" "$read2_path"
fastp -i "$read1_path" -I "$read2_path" \
  -o "$output_directory/clean_1.fq.gz" -O "$output_directory/clean_2.fq.gz" \
  -j "$output_directory/fastp.json" -h "$output_directory/fastp.html" \
  -w 1

# 2. 比对、坐标排序，同时写显式 BAI。
bwa mem -K 10000000 -M -Y -t "$aligner_threads" \
  -R "@RG\tID:${sample_id}\tSM:${sample_id}\tLB:${sample_id}\tPL:ILLUMINA" \
  "$reference_fasta" "$output_directory/clean_1.fq.gz" \
  "$output_directory/clean_2.fq.gz" |
  samtools sort -@ 1 -m 512M -T "$output_directory/tmp/sort" -O BAM --write-index \
    --reference "$reference_fasta" \
    -o "$output_directory/sorted.bam##idx##$output_directory/sorted.bam.bai" -

# 3. 标记重复，保留原 CRAM BQSR 输入。
sambamba markdup -t "$cpu_threads" --sort-buffer-size=6144 \
  --tmpdir="$output_directory/tmp" \
  "$output_directory/sorted.bam" "$output_directory/marked.bam"
samtools view -@ 2 -h -O CRAM --write-index --no-PG \
  --reference "$reference_fasta" \
  -o "$output_directory/marked.cram##idx##$output_directory/marked.cram.crai" \
  "$output_directory/marked.bam"

# 4. BQSR 模型与应用；三个 known-sites 均使用同一参考版本。
gatk --java-options "-Xmx4g $java_common_options" \
  BaseRecalibrator -R "$reference_fasta" -I "$output_directory/marked.cram" \
  --known-sites "$known_indels_a" --known-sites "$known_indels_b" \
  --known-sites "$known_snps" -O "$output_directory/recal.table"
gatk --java-options "-Xmx4g $java_common_options" \
  ApplyBQSR -R "$reference_fasta" -I "$output_directory/marked.cram" \
  --bqsr-recal-file "$output_directory/recal.table" \
  -O "$output_directory/recalibrated.bam" --create-output-bam-index false
samtools quickcheck -v "$output_directory/recalibrated.bam"
samtools index -@ 2 "$output_directory/recalibrated.bam" \
  "$output_directory/recalibrated.bam.bai"

# 5. 单样本 GVCF 和 genotyping。此例不加 -L，覆盖完整参考。
gatk --java-options "-Xms8g -Xmx8g $java_common_options" \
  HaplotypeCaller -R "$reference_fasta" -I "$output_directory/recalibrated.bam" \
  --emit-ref-confidence GVCF --native-pair-hmm-threads "$cpu_threads" \
  -O "$output_directory/sample.g.vcf.gz"
gatk --java-options "-Xmx4g $java_common_options" \
  GenotypeGVCFs -R "$reference_fasta" -V "$output_directory/sample.g.vcf.gz" \
  -O "$output_directory/genotyped.vcf.gz"

# 6. QC：覆盖度单独计算，另外两种指标共享一遍比对记录。
gatk --java-options "-Xmx4g $java_common_options" \
  CollectWgsMetrics -R "$reference_fasta" -I "$output_directory/recalibrated.bam" \
  -O "$output_directory/wgs_metrics.txt"
gatk --java-options "-Xmx4g $java_common_options" \
  CollectMultipleMetrics -R "$reference_fasta" -I "$output_directory/recalibrated.bam" \
  -O "$output_directory/qc" --PROGRAM null \
  --PROGRAM CollectAlignmentSummaryMetrics --PROGRAM CollectInsertSizeMetrics

# 7. 参考规范化、拆分多等位，再做一次常染色体 BED 转换。
bcftools norm -f "$reference_fasta" -m -any --threads 2 \
  "$output_directory/genotyped.vcf.gz" -Oz \
  -o "$output_directory/normalized.vcf.gz"
bcftools index -t "$output_directory/normalized.vcf.gz"
# 从规范化 VCF 流式取得实际最大等位基因长度。
maximum_allele_length="$(python - "$output_directory/normalized.vcf.gz" <<'PY'
import gzip
import sys
maximum_length = 1
with gzip.open(sys.argv[1], "rt") as variant_stream:
    for variant_line in variant_stream:
        if not variant_line.startswith("#"):
            variant_columns = variant_line.rstrip().split("\t")
            maximum_length = max(maximum_length, len(variant_columns[3]), len(variant_columns[4]))
print(maximum_length)
PY
)"
plink2 --vcf "$output_directory/normalized.vcf.gz" --double-id \
  --vcf-allow-no-nonvar --vcf-half-call error --set-all-var-ids '@:#:$r:$a' \
  --new-id-max-allele-len "$maximum_allele_length" error --chr 1-22 --output-chr 26 \
  --threads "$cpu_threads" --memory 4096 --make-bed \
  --out "$output_directory/autosomes"
```

选择 BWA-MEM2 时使用对应程序和匹配的索引前缀。CUDA 模式下，Java classpath、JNI 库和 PairHMM 参数由构建器生成并绑定。

## 9. 原实现、格式与参考文献

| 实现或格式 | 固定来源及说明 |
| --- | --- |
| fastp | [v0.20.0 官方源码](https://github.com/OpenGene/fastp/tree/v0.20.0)，包含输入解压、处理 worker 与 gzip writer。 |
| BWA | [v0.7.17 官方源码](https://github.com/lh3/bwa/tree/v0.7.17)，保留批次、配对和 split-hit 参数。 |
| BWA-MEM2 | [固定 v2.3 commit](https://github.com/bwa-mem2/bwa-mem2/tree/7aa5ff6c3330490e5629ab9b7327683d2dce02d6)，由 Conda 编译器构建。 |
| samtools / BCFtools | [samtools 1.10](https://github.com/samtools/samtools/tree/1.10)、[BCFtools 1.10.2](https://github.com/samtools/bcftools/tree/1.10.2)、[HTSlib 1.16](https://github.com/samtools/htslib/tree/1.16)。 |
| sambamba | [v0.7.1 官方源码](https://github.com/biod/sambamba/tree/v0.7.1)，用于重复标记。 |
| GATK / Picard | [GATK 4.2.0.0](https://github.com/broadinstitute/gatk/tree/4.2.0.0)、[Picard 2.25.0 CollectMultipleMetrics](https://github.com/broadinstitute/picard/blob/2.25.0/src/main/java/picard/analysis/CollectMultipleMetrics.java)。 |
| 并行 BQSR | [原引擎与未 finalize 表归并](../fudan_wgs_toolkit/_preprocessing_bqsr/SOURCES.md)，原 [BaseRecalibratorSparkFn](https://github.com/broadinstitute/gatk/blob/4.2.0.0/src/main/java/org/broadinstitute/hellbender/tools/spark/transforms/BaseRecalibratorSparkFn.java) 展示同类内存统计表归并。 |
| QC 进程生命周期 | [HTSJDK 2.24.0 ProcessExecutor](https://github.com/samtools/htsjdk/blob/2.24.0/src/main/java/htsjdk/samtools/util/ProcessExecutor.java#L52-L57)、[GATK Main](https://github.com/broadinstitute/gatk/blob/4.2.0.0/src/main/java/org/broadinstitute/hellbender/Main.java#L198-L205)。科学工具正常返回后才退出 JVM。 |
| PLINK | [PLINK 2 VCF 输入](https://www.cog-genomics.org/plink/2.0/input)、[变异 ID 与数据处理](https://www.cog-genomics.org/plink/2.0/data)、[BED/BIM/FAM 格式](https://www.cog-genomics.org/plink/1.9/formats)。 |
| VCF / SAM | [HTS 官方格式规范](https://samtools.github.io/hts-specs/)，解释 GT、REF/ALT、相位和比对记录字段。 |

相关方法文献：

1. Chen S et al. *fastp: an ultra-fast all-in-one FASTQ preprocessor*. Bioinformatics, 2018. [doi:10.1093/bioinformatics/bty560](https://doi.org/10.1093/bioinformatics/bty560)。
2. Li H. *Aligning sequence reads, clone sequences and assembly contigs with BWA-MEM*, 2013. [原文](https://arxiv.org/abs/1303.3997)。
3. Vasimuddin Md et al. *Efficient Architecture-Aware Acceleration of BWA-MEM for Multicore Systems*. IPDPS, 2019. [doi:10.1109/IPDPS.2019.00041](https://doi.org/10.1109/IPDPS.2019.00041)。
4. Tarasov A et al. *Sambamba: fast processing of NGS alignment formats*. Bioinformatics, 2015. [doi:10.1093/bioinformatics/btv098](https://doi.org/10.1093/bioinformatics/btv098)。
5. DePristo MA et al. *A framework for variation discovery and genotyping using next-generation DNA sequencing data*. Nature Genetics, 2011. [doi:10.1038/ng.806](https://doi.org/10.1038/ng.806)。
6. Danecek P et al. *Twelve years of SAMtools and BCFtools*. GigaScience, 2021. [doi:10.1093/gigascience/giab008](https://doi.org/10.1093/gigascience/giab008)。
7. Chang CC et al. *Second-generation PLINK: rising to the challenge of larger and richer datasets*. GigaScience, 2015. [doi:10.1186/s13742-015-0047-8](https://doi.org/10.1186/s13742-015-0047-8)。

第三方软件及参考数据库各有自己的许可与引用要求。本项目的许可不替代它们。公开仓库保存接口、构建器和匿名验证摘要，不发布原始测序、参考资源副本或样本级遗传结果。
