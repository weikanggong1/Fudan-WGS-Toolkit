# 单样本 WGS 预处理

## 1. 功能与流程

`single_subj_preprocessing` 读取一个样本的两份配对 FASTQ，完成清洗、比对、去重标记、质量重校正、变异检测和质控。它保留中间比对文件、GVCF 和规范化 VCF，再把常染色体双等位基因型转换成 PLINK BED/BIM/FAM。相位、质量、过滤状态和其他记录字段仍从 VCF 读取。

单样本输出可以用于核对样本和变异编码。开展队列分析时，先用各样本 GVCF 进行联合分型，统一样本、变异和等位基因顺序，再按[数据准备说明](wgs_data_preparation.md)提供队列 PLINK 和功能注释。单样本 VCF 缺少某条变异记录时，不能直接将其当作参考纯合。

```mermaid
flowchart TD
    RAW["一例样本<br/>配对 gzip FASTQ"] --> CHECK["核对参考序列 / 字典 / FAI<br/>验证双端输入和压缩流"]
    CHECK --> FASTP["CUDA 成对清洗或原 fastp<br/>去接头、过滤与读段 QC"]
    FASTP --> MAP["BWA-MEM 支持 CUDA 种子搜索和扩展 / 可选 BWA-MEM2<br/>SAM 管道传给 samtools"]
    MAP --> SORT["坐标排序<br/>同时写 BAM 与 BAI"]
    SORT --> DUP["sambamba 标记重复<br/>保留 marked BAM"]
    DUP --> CRAM["写 CRAM 与 CRAI<br/>保留原 BQSR 输入语义"]
    CRAM --> RECAL["并行训练 / 可选 CUDA 计数和已知位点索引"]
    DUP --> |可选 BAM 直读| RECAL
    RECAL --> MERGE["合并未舍入校准表<br/>一次 finalize 与质量量化"]
    RECAL --> REPLAY["异步暂存全部解码记录<br/>保留原顺序与标签"]
    MERGE --> APPLY["原 ApplyBQSR 或 CUDA 质量校正<br/>重校正 BAM 与 BAI"]
    REPLAY --> APPLY
    APPLY --> HC["HaplotypeCaller<br/>活跃区域、组装、单倍型、SW、PairHMM 和基因型似然可选 CUDA"]
    APPLY --> QC["覆盖度、比对和插入片段统计<br/>CUDA 模式共享一次 BAM 扫描"]
    HC --> GVCF["单样本 GVCF"]
    GVCF --> GT["GenotypeGVCFs<br/>可选 CUDA 参考区块筛选与双等位变异分型"]
    GT --> NORM["bcftools norm<br/>参考校正与多等位拆分"]
    NORM --> VCF["保留完整规范化 VCF"]
    VCF --> BED["CUDA 或 CPU 独立校验 VCF<br/>原 PLINK2 转换并回读全部 GT"]
    BED --> SPLIT["按常染色体分出<br/>BED / BIM / FAM"]
    QC --> DONE["核对阶段输出与最终凭据"]
    SPLIT --> DONE
```

运行时按样本共享一份 CPU 和主存预算。耗时较长的步骤按以下策略调度。

- CUDA 清洗在读取时检查每个 gzip 成员的 CRC、解压长度、读段名称和双端配对。若两个输入的 IG 压缩块都按读段对齐，可并行解压、计算和压缩，按原顺序写出。若最后一个 IG 成员为空，解码确认 CRC 和长度、完整消费该成员并到达文件末尾，再将其计入 `ig_empty_eof_members`。任何一端的空尾都不占用读段编号。普通 gzip 使用流式解码。原版 fastp 路径保留独立的 gzip 校验和默认单清洗线程。
- CUDA PairHMM 在读段维度并行计算 FP32 递推，复用相邻两轮的中间量。每批最多处理 2,048 个读段与单倍型的组合。PairHMM 按状态逐个递推，不使用 TF32 矩阵乘法。保留低概率时的双精度复核。读段过滤与基因型编码使用整数，避免低精度改变离散判断。
- 默认后处理在 CUDA PairHMM、共享 QC、至少 6 个 CPU 和 25 GiB 主存的配置下并行运行覆盖度、比对指标和分型。`post_backend="cuda"` 将前两项合并成一次扫描，与分型共享一张 GPU。使用范围和实测见第 5.9 节。
- 比对结果通过管道交给排序。并行 BQSR 默认只解码一遍输入 CRAM，按顺序暂存记录供 ApplyBQSR 使用。选用 BAM 直读时，训练和应用分别读取已标记重复的 BAM，省掉 CRAM 和未压缩的中间 BAM。HaplotypeCaller 按完整 contig 调度，具体条件见第 5.3 节。
- 默认 `qc_mode="shared"` 合并比对摘要和插入片段统计的读入。达到 4 个 CPU 和 13 GiB 样本预算时，覆盖度与这两项指标使用不同 CPU 集合并行计算。两组各预留 4 GiB 堆和 2 GiB 非堆，控制器预留 1 GiB。预算不足时串行计算。选择 `"separate"` 时分别运行指标工具。
- 提交阶段结果时，若至少有两个文件各达到 1 MiB，可用两个线程计算文件绑定。所有线程结束后再启动下一阶段。

## 2. 安装与固定软件

预处理环境与关联分析的 `environment.yml` 分开。Linux x86-64 使用固定包锁安装全部预处理工具。锁中含 CUDA 编译器，但默认 CPU 路径不使用 GPU。

```bash
cd Fudan-WGS-Toolkit  # 进入含本说明及 CUDA 源码的项目根目录
conda create -n fudan-wgs-preprocessing \
  --file environments/preprocessing-linux-64.explicit.txt
conda activate fudan-wgs-preprocessing
python -m pip install --no-deps --no-build-isolation -e .
```

[预处理环境描述](../environment-preprocessing.yml)列出依赖，Linux x86-64 的固定锁文件给出精确包版本。未指定 GPU 时使用原版 fastp、GATK 4.2.0.0 和 GKL CPU PairHMM。传入一张卡的 `gpu_uuid` 默认开启 CUDA 清洗、PairHMM 和 VCF 校验。增加 `native_cuda_dir` 后可把 BWA 种子搜索或扩展、重校正和局部组装中的比对交给同一张卡。各阶段的 CPU 工作见第 5.6 节。控制器和工具可分别安装，`conda_prefix` 指向包含科学工具和 JDK 8 的 Conda 环境。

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
| `read1`、`read2` | 两个不同的 gzip FASTQ 文件 | 同一样本、同一测序文库及配对轴的 R1/R2，记录以四行存储名称、序列、分隔行和 Phred+33 质量。两路读段须按配对顺序对应。原版 fastp 在 gzip 独立校验后运行。CUDA 路径要求大写 A/C/G/T/N，读长 1–4,096，完整的四行记录和可配对的名称，支持 /1、/2 后缀及 Illumina 配对标志。同一文库的多 lane 数据可按项目规则组成一份配对输入并保留来源。不同文库不应混入这个固定 LB 的单输入。 |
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
    fastp_threads=1, fastq_backend="auto",
    host_memory_limit_gib=None, host_memory_reserve_gib=4,
    aligner="bwa", aligner_executable=None, index_prefix=None,
    pairhmm_backend="auto", gpu_uuid=None, gpu_memory_limit_gib=2,
    gpu_build_dir=None, cuda_toolkit_prefix=None, plink_backend="auto",
    native_cuda_dir=None, alignment_min_batch=0, known_sites_index=None,
    hc_cuda_dir=None, hc_cuda_mask=15, hc_replay=False,
    alignment_mode="extension", seed_retry=False,
    intervals=None, qc_mode="shared",
    bqsr_input="cram", qc_exit_fix=True, runtime_build_dir=None, post_backend="original",
    bqsr_mode="auto", bqsr_workers=None, bqsr_build_dir=None,
    bqsr_bam_readers=None, stream_recalibration=False,
    parallel_markdup=False, sort_memory_gib=None, alignment_shards=1,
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
| `fastq_backend` | `"auto"` | 默认跟随 PairHMM。指定 fastp 源码构建时自动使用 CPU。显式 `"cuda"` 调用 CUDA 清洗，在 CPU 预算内最多使用 64 个线程，按输入压缩块数和内存分配并行度。显式 `"cpu"` 使用 fastp。 |
| `fastp_threads` | `1` | 只用于 CPU fastp。默认单清洗 worker，固定 fastp 0.20.0 的成对读段输出顺序。读入和两路压缩写出仍由原软件处理。可显式设为不超过 CPU 预算的 1–16。`None` 使用至多 6 个 worker。并行模式的跨次输出顺序可能变化，后续 PL 也可能受影响。 |
| `host_memory_limit_gib` | `None` | 任务主存准入与进程树 PSS 监控预算。默认不超过 64 GiB，且扣除实时预留后能被当前主存准入。至少 12 GiB。MEM2 阶段要求至少 32 GiB 的 prospective 预算。 |
| `host_memory_reserve_gib` | `4` | 阶段启动时，在可见有限祖先 cgroup 和物理可用内存中保留的 GiB。不是独占主存或新建硬配额。 |
| `aligner` | `"bwa"` | `"bwa"` 或显式 `"bwa-mem2"`。比对科学参数固定保留 `-K 10000000 -M -Y`。 |
| `aligner_executable` | `None` | 默认使用环境中的对应程序。可给显式源码构建的比对器路径，二进制及派发 companion 均绑定 SHA。选择 `bwa_source_patch_assets` 时由资产指定程序，不再另填本参数。 |
| `index_prefix` | `None` | 默认与参考路径相同。MEM2 可指向独立派生索引前缀。必须确证索引来自当前参考，并匹配 ALT sidecar。 |
| `pairhmm_backend` | `"auto"` | 传入 `gpu_uuid` 时选择 CUDA，否则选择 CPU。显式 `"cpu"` 使用原 GATK/GKL，`"cuda"` 使用项目的 CUDA/JNI PairHMM。 |
| `plink_backend` | `"auto"` | 默认跟随 PairHMM。`"cuda"` 在 GPU 解析规范化 VCF、计算预期 BED 编码。`"cpu"` 使用原独立校验器。两种模式都用 PLINK2 写出文件并逐项回读。 |
| `cuda_toolkit_prefix` | `None` | CUDA 编译和运行环境的 Conda 目录，默认与 `conda_prefix` 相同。若分开安装，前者提供 CUDA 编译器、运行库和 C++ 工具，后者提供 GATK、JDK 和生信工具。 |
| `native_cuda_dir` | `None` | 由 `build_preprocessing_native` 生成、包含 `native.json` 的私有目录。指定后同时启用所选的 BWA-MEM CUDA 阶段、BQSR CUDA 计数与校正和 CUDA Smith–Waterman。配合 CUDA PairHMM、4–256 个 CPU、至少 0.25 GiB 的自有设备缓冲区以及并行 BQSR 使用。不可叠加其他 BWA 或 GATK 源码补丁。 |
| `hc_cuda_dir` | `None` | 独立构建的 HaplotypeCaller CUDA 扩展目录，字符串或 Path，包含 `assets.json`。需要 CUDA PairHMM 和单张指定的 GPU。省略时不启用四项扩展。 |
| `hc_replay` | `False` | 布尔值。只在全参考、单卡 CUDA 和显式 2–48 个 HC 工作进程时允许设为 `True`。按参考字典连续分组，核对原版每次位置下采样的随机数。失败时终止，凭据汇总在 `native_cuda_work["hc_replay"]`。详见第 5.7 节。 |
| `hc_cuda_mask` | `15` | 1–15 的整数，按所需模块相加。1 为活跃区域，2 为局部图窗口和边分类，4 为单倍型路径，8 为二倍体基因型似然。例如 9 启用第一和第四项。未传 `hc_cuda_dir` 时只能保留默认值。 |
| `alignment_mode` | `"extension"` | `"extension"` 使用 CUDA 带状扩展。`"seed"` 使用 CUDA 搜索 SMEM 种子和后缀数组坐标，由原版 CPU 做扩展。`"seed_extension"` 使用协程将两步交给 GPU。`"seed_bulk"` 批量提交每条链的首选种子扩展，其他扩展使用 CPU。三种种子搜索模式都要求 `native_cuda_dir`，并为 FM 索引预留额外显存。在本文人类参考上自有种子工作区约 4.84 GiB。GPU 种子模式在显存中将 BWA 的 128 碱基检查点原位拆成两个 64 碱基检查点。碱基坐标保留 64 位。每种碱基在双向 FM 索引内的累计次数须不超过 4,294,967,295，超过时可用默认扩展模式。 |
| `seed_retry` | `False` | 仅适用于 CUDA 种子搜索。设为 `True` 时，在 CPU 回退前分小批用更大的候选容量重试高重复读段。仍超限时使用原版 CPU 搜索，不丢弃读段。 |
| `alignment_min_batch` | `0` | 仅 `extension` 和 `seed_extension` 两种协程模式可设为非零值。`seed_bulk` 和 `seed` 设为 0。0–256，表示每个比对线程在读段批次末尾继续提交 CUDA 的最少待处理扩展数。0 让所有支持的扩展在 GPU 上完成，正数将不足阈值的尾部交给原版 CPU 算法。超出支持范围的输入均由原版处理。两种 CPU 路径分别计数。 |
| `known_sites_index` | `None` | 可选，指定由三个相同 VCF 按相同顺序预制的索引目录。仅用于 `native_cuda_dir`。不指定时每个训练线程用原 GATK 查询已知位点。 |
| `gpu_uuid` | `None` | CUDA 模式必填一个经项目分配的完整物理 GPU UUID。不能只凭编号猜测任务归属。CPU 模式不启用 GPU。 |
| `gpu_memory_limit_gib` | `2` | 每个 CUDA 阶段的自有设备缓冲区预算，上限 18 GiB。清洗需至少 8 MiB，至多使用 512 MiB。VCF 校验至多使用 32 MiB。不代表整卡占用，也不限制其他项目。 |
| `gpu_build_dir` | `None` | CUDA/JNI 构建目录，默认 `<output_dir>/gpu_build`。可复用同一 Conda prefix 的已绑定构建产物，重新核对各文件 SHA。 |
| `intervals` | `None` | 默认完整参考。显式列表只限制 HC、genotyping 和覆盖度 QC 的区间。FASTQ 清洗、比对、重复标记和 BQSR 仍处理所给读段。此时结果标为局部调用。 |
| `qc_mode` | `"shared"` | 共享一次遍历计算比对与插入片段指标。原版后处理单独统计覆盖度，`"separate"` 可将各指标拆开。CUDA 后处理只支持 `"shared"`，三类指标共享一次扫描。 |
| `post_backend` | `"original"` | 保留原版 Picard 和 GATK 命令。`"cuda"` 对完整参考、单样本默认二倍体输入启用联合质控和 CUDA 分型。此时 `qc_exit_fix` 与 `runtime_build_dir` 仅适用于原版路径。 |
| `alignment_shards` | `1` | 整数 1–3。1 沿用单进程。2 或 3 按完整 BWA 批分片，同卡处理。需要原生 `seed` 或 `seed_bulk` 模式、CUDA 清洗、直接 BAM 及下项排序预算。每份至少 16 个逻辑 CPU、5 GiB 显存和 2 GiB 排序内存。`seed_bulk` 在本例人类参考和每片 28 个比对线程下需约 5.35 GiB 自有显存，建议按每份 6 GiB 分配。 |
| `sort_memory_gib` | `None` | 指定直接 BAM 模式下所有 samtools 排序线程的内存总额。1–256 的整数，单位 GiB。多分片还要为每份比对预留 18 GiB，另加 8 GiB 主机余量。不指定时使用原分配。 |
| `parallel_markdup` | `False` | 布尔值。直接 BAM 路径启用本工具的并行重复标记与索引。需至少 24 GiB 主机预算，实际需要随输入量增加。默认调用 Sambamba。 |
| `bqsr_bam_readers` | `None` | 1–64 的整数，不能超过逻辑 CPU 数。对固定已知位点索引和直接 BAM 启用并行读取。需要至少 22 GiB 主机预算。与 `bqsr_workers` 互斥。省略则使用原分发方式。 |
| `stream_recalibration` | `False` | 布尔值。直接 BAM 模式下并行整理标签，按输入顺序应用校正并同步建立索引。至少 8 个逻辑 CPU。 |
| `bqsr_input` | `"cram"` | 默认保留原 CRAM 路径。`"bam"` 只供本流程固定的 BWA、原生 CUDA 和并行重校正使用。从标记重复的 BAM 训练，校正时根据同一参考、对应的 BWA `.amb` 和 CIGAR 处理 MD、NM，并按 HTSJDK 规则表示辅助标签。需确保 FASTA 与 BWA 索引来自同一版本。 |
| `qc_exit_fix` | `True` | 通过同一 Conda Java 编译的项目入口运行原 Picard QC。原工具正常关闭并返回后，正常退出 JVM，消除 R 子进程管理线程的空闲等待。指标、直方图、绘图及错误退出保留。`False` 使用原 GATK 启动入口，供同配置对照。 |
| `runtime_build_dir` | `None` | QC 入口构建目录，默认 `<output_dir>/runtime_build`。可复用同一 Conda、项目源码与原 GATK jar 绑定的已提交构建。构建耗时计入端到端耗时，不修改 Conda 或原软件 jar。 |
| `bqsr_mode` | `"auto"` | `"original"` 使用原 BaseRecalibrator/ApplyBQSR。`"parallel"` 单遍解码并由独立原 GATK 引擎并行训练，合并未舍入内部表后只做一次全局 finalize 和量化，再由原 ApplyBQSR 或项目 CUDA 模块应用。`"auto"` 在已分配 CPU 至少 4 核时选并行，否则选原路径。默认从 CRAM 训练，原版模式只接受 CRAM。 |
| `bqsr_workers` | `None` | 并行训练 worker 数。默认最多 16，并给读入和写出留出 2 个 CPU 预算。每个 worker 使用自己的原引擎、参考与已知位点读取器、协变量缓存和 header。相邻 16 条合格记录送往同一 worker，减少重复查询与解析。仅用于实际选中的 parallel 模式。不能超过 `max(1, 实际有效 CPU 数 - 2)`，有效 CPU 数已结合请求、允许 CPU 集与有限 quota 裁剪。 |
| `bqsr_build_dir` | `None` | 并行 BQSR 入口的独立构建目录，默认 `<output_dir>/bqsr_build`。只用同一 Conda 的 Java/JAR，已提交构建可按源码、环境和 SHA 复用。 |
| `haplotypecaller_workers` | `None` | CPU 路径自动选择 1–3 个原版 JVM。单卡路径默认串行，处理全参考时可显式指定 2–48 个 JVM 共享一张卡。1 强制串行。显式小区间保持串行。并行前核验参考、工作区、可用 CPU 和内存。 |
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

### 5.5 单卡运行与原软件对照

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
    fastq_backend="cuda",
    pairhmm_backend="cuda",
    plink_backend="cuda",
    gpu_uuid=assigned_gpu_uuid,
    gpu_memory_limit_gib=2,
    gpu_build_dir="/results/project/pairhmm_build",
    intervals=None,  # 完整参考。传入完整原始双端文件。
    qc_mode="shared",
    bqsr_input="cram",
)
print(cuda_result["total_wall_seconds"])
print(cuda_result["fastq_GPU_evidence"]["pairs_input"])
print(cuda_result["GPU_evidence"]["gpu_pairs"])
print(cuda_result["scan"]["cuda"]["hard_calls"])
print(cuda_result["PLINK"]["all_hard_calls_verified"])
```

首次调用会编译所需模块。若参考验证和模块编译在样本计时前单独执行，请另报这两项开销。对照组使用另一个空输出目录，固定相同的双端数据、参考、已知位点、样本标识和 CPU 预算，指定 `fastq_backend="cpu"`、`pairhmm_backend="cpu"`、`plink_backend="cpu"`、`bqsr_mode="original"` 和 `fastp_threads=1`。仅对比 CUDA 组件时，两组 BQSR 设置也应一致。

下面的预编译命令只处理 CUDA 源码。设置 `TMPDIR` 使清洗程序缓存位于私有目录，`FUDAN_WGS_VCF_PTX_DIR` 指向当前用户专用的编译缓存。请保留这两项配置用于续跑。

```bash
umask 077
export TMPDIR=/results/project/private_tmp
export FUDAN_WGS_VCF_PTX_DIR=/results/project/private_ptx
mkdir -p "$TMPDIR" "$FUDAN_WGS_VCF_PTX_DIR"
python -m fudan_wgs_toolkit._preprocessing_vcf_cuda --prefix "$CONDA_PREFIX"
```

### 5.6 扩展单卡路径

这是混合 CPU/CUDA 实现。保留单样本入口，浏览下面的分工可以判断哪些计时能代表应用性能。

| 步骤 | 项目 CUDA 代码 | 仍在 CPU 上完成的工作 |
|---|---|---|
| 读段清洗 | 过滤、重叠接头与 polyG 剪切、质量统计 | 压缩块解码、配对、压缩、按序写出 |
| BWA-MEM | 按配置使用 FM 索引搜索种子、查询后缀坐标，或成批做带状仿射空位扩展 | 未选用 GPU 的搜索或扩展、链构建、配对、CIGAR、MAPQ、SAM、超限回退和可选的小批量尾部 |
| BQSR 建表 | 用 64 位整数分别累计质量、序列上下文、测序周期的观察次数和错误数，检查总数 | 读段过滤与剪切、已知位点查询、协变量、原版校准表合并、舍入及量化 |
| BQSR 应用 | 按读组与协变量更新每个碱基的 Phred 质量 | 读表、构建后验查找表和 HTSlib BAM 读写 |
| 变异检测 | [Smith–Waterman 局部比对](../fudan_wgs_toolkit/_preprocessing_call_cuda/SOURCES.md) 和 FP32 PairHMM，批量复核部分低概率组合的 FP64 结果。可另启用活跃概率传播、组装图窗口与边分类、单倍型生成和基因型似然 | 图更新与剪枝、复杂图、精确子串、超限 SW、剩余低概率组合的双精度复核、最终分型、注释与 VCF 写出 |
| 其他 | VCF 校验和预期 BED 编码 | samtools 排序与索引、sambamba 标重复、CRAM、覆盖度、比对质控、PLINK2 转换与结果核对 |

第一次使用时在锁定的预处理环境构建。下面用 `data_root` 表示私有参考和读段所在目录，`work_root` 为当前用户可写的私有工作目录。示例中的两个目录按实际项目配置。

```bash
umask 077
data_root=/data/project
work_root=/results/project
export TMPDIR="$work_root/tmp"
export FUDAN_WGS_VCF_PTX_DIR="$work_root/ptx"
mkdir -p "$TMPDIR" "$FUDAN_WGS_VCF_PTX_DIR"
python -m fudan_wgs_toolkit.build_preprocessing_native \
  --conda-prefix "$CONDA_PREFIX" --build-dir "$work_root/native" --threads 4
python -m fudan_wgs_toolkit._preprocessing_known_intervals \
  --conda-prefix "$CONDA_PREFIX" --workers 3 \
  --known-sites "$data_root/known_snps.vcf.gz" "$data_root/indels_a.vcf.gz" "$data_root/indels_b.vcf.gz" \
  --output-dir "$work_root/known_intervals"
```

第一条命令默认获取并核验固定版本的 BWA 0.7.17 源码归档和 GATK 4.2.0.0 的 `BaseRecalibrationEngine.java`。离线环境可通过 `--bwa-archive` 和 `--engine-source` 提供与发布校验值相同的文件。可用 `--cuda-toolkit-prefix` 指向单独的 CUDA Conda 环境。`--threads` 控制构建并发数，范围 1–32。构建保留原软件许可，在独立目录生成本次适配所需的二进制和校验凭据。构建目录需为新路径。

第二条命令可选。`--workers` 为同时处理的 VCF 数，范围 1–3。输入要求见第 3 节。索引使用 HTSJDK 解析每个原始记录的闭区间。每个参考文件独立写出二进制起点、终点和截至该行的最大终点，以及按参考序列划分的行数。重叠、嵌套及重复区间均保留。读取时核验原 VCF、索引及生成文件的摘要。查询按剪切前的原始读段范围筛选，交由原引擎投影到碱基。多个样本可只读共享已提交的目录。其一次性准备时间须单独列出。

在第 5.5 节的 Python 调用中加入下面的选项。新运行使用空输出目录，`known_sites` 必须与上面建索引时一致。

```python
native_options = dict(
    native_cuda_dir="/results/project/native",
    alignment_mode="seed",  # GPU 种子搜索和定位，原版 CPU 扩展
    seed_retry=False,       # 超过候选容量时使用原版搜索
    bqsr_workers=4,         # 在同一份已知位点索引上并行建表
    bqsr_input="bam",       # 匹配本参考的索引，直接使用标记重复的 BAM
    gpu_memory_limit_gib=12,  # 每阶段显式工作区上限，不含驱动上下文
    known_sites_index="/results/project/known_intervals",
)
```

把 `**native_options` 传给 `single_subj_preprocessing`，从调用中删去同名关键字，指定一张卡的完整 `gpu_uuid`。升级后请重新构建原生模块和 PairHMM，并使用新的样本输出目录。使用 `bqsr_mode="parallel"`，保留默认替换错误模型、关闭 BAQ 和 indel 重校正。在这一路径，`gpu_memory_limit_gib` 为同一 JVM 的 SW 缓冲预留 19 MiB，其余由 PairHMM 使用。稀疏区间未触发 PairHMM 时记录空上下文。BWA 和 SW 均以整数比较原打分。遇到预算、摘要或设备不符会中止。BAM 直读模式下，标记重复最多分配 16 个 CPU 线程，BAM 压缩级别为 1。训练的 JVM 并行垃圾回收线程上限取 4 和实际训练线程数的较小值。默认训练线程数保持不变，示例显式使用 4 个。

#### HaplotypeCaller 的四个可选 CUDA 模块

通过[固定版本的原版源码和适配器](../fudan_wgs_toolkit/_preprocessing_hc_cuda/SOURCES.md)构建。命令中的 `CONDA_PREFIX` 是装有 GATK 4.2.0.0、JDK 和编译工具的环境根目录，`work_root` 是环境与软件包之外的私有工作目录。

```bash
work_root=/results/project
python -m fudan_wgs_toolkit._preprocessing_hc_cuda.build \
  --conda-prefix "$CONDA_PREFIX" --build-dir "$work_root/hc_cuda"
```

`--build-dir` 指定构建产物目录。首次使用新目录，后续调用核对现有文件。默认按固定提交下载并核对八个 Java 源文件。离线构建可加 `--source-dir /path/to/gatk/src/main/java`。若 CUDA 工具链安装在其他环境，用 `--cuda-toolkit-prefix` 指定其根目录。构建输出为 `classes/`、`libhc.so` 和记录源码与二进制摘要的 `assets.json`。原 GATK jar 保持不变。

用第 5.5 节的单卡配置，先更新上面的选项，再将 `**native_options` 传入样本入口。命令行运行时将同名字段放入第 6 节的 JSON。

```python
native_options.update(hc_cuda_dir="/results/project/hc_cuda", hc_cuda_mask=15)
# 运行完成后检查各模块的工作量和回退量
for stage, counters in cuda_result["native_cuda_work"]["haplotypecaller"].items():
    print(stage, counters)
```

必须使用 `pairhmm_backend="cuda"` 和单张卡的完整 `gpu_uuid`。每个启用的模块在显存上限内预留 128 MiB，四项共 512 MiB。启用原生 SW 时另预留 19 MiB，PairHMM 至少保留 64 MiB。比较原版时用独立输出目录，设 `hc_cuda_dir=None`、`native_cuda_dir=None`、`pairhmm_backend="cpu"`、`gpu_uuid=None` 并关闭其他 CUDA 后端。对比 HC 本身时应固定同一份重校正 BAM、索引、参考序列和调用区间。原命令见第 8 节。

| 开关与计数单位 | GPU 输入与输出 | 保留的 CPU 工作和适用边界 |
|---|---|---|
| 1，`activity`，加权贡献次数 | 从有序活跃概率进行高斯传播，计算阈值判断和连续状态长度 | 原概率模型和长区域切分由 CPU 执行。按质量缓存二倍体似然项，按完整 PL 三元组缓存后验。少于 32 个连续位置或 192 次贡献时由 CPU 传播，超过 512 个目标位置时由 CPU 判定边界。 |
| 2，`graph`，k-mer 窗口 | 从读段序列与偏移识别重复 k-mer 和相同有向边，碰撞逐碱基验证 | 图按原顺序写入、剪枝和处理环。非标准图、k 大于 512、单行超过 4,096 个窗口或超出预算时使用原版。 |
| 4，`paths`，候选路径 | 依据子图路径计数并行展开边、拼接单倍型序列和累计路径分数 | 仅对可完整枚举的单源单终点无环图启用，最多 128 个顶点、512 条边、128 条路径且不超过原版要求的条数。并列分数和复杂图使用原版搜索。实际采用数取 `used_paths`。 |
| 8，`genotype`，读段与基因型的组合 | 从读段对各等位基因的似然计算二倍体基因型对数似然 GL，沿用原版校正表和加法顺序 | 单样本独立模型，每批至多 64 个候选，每个位点 2–44 个等位基因、至多 32,768 条读段。污染下采样等不支持的模式使用原版。PL 转换、先验、定型、分相、注释及写出保留在 CPU。 |

`gpu_units` 计 GPU 实际计算量，包含计算后因并列分数而放弃的路径。`cpu_units` 计模块记录的回退工作量。两者只描述上表中的计算，不能换算为整个 HC 的 GPU 时间占比。`kernel_launches` 和 `peak_device_bytes` 分别是内核调用次数和模块设备工作区峰值。没有 GPU 工作时允许设备标识为空，设备错误或记录不一致则报错。四项使用整数和有序 FP64 运算，避免 TF32 舍入影响阈值、路径排序或 PL。原有 PairHMM 路径继续使用 FP32 和低概率结果的 FP64 复核。

#### 完整单样本的并行设置

0.17.0.dev10 沿用下面的单卡并行参数。首次使用时重新构建原生程序和 HC 预检程序。PairHMM、HC 扩展、已知位点索引及参考核验目录通过版本和摘要核查后可以复用。命令行 JSON 使用相同字段。每个新配置使用独立的空样本目录。

```python
import os
import time
from fudan_wgs_toolkit import single_subj_preprocessing

# read1_path 和 read2_path 是同一人的完整原始双端 FASTQ.gz。
# reference_fasta 与三个 known_site_vcfs 使用相同参考版本和序列名称。
# 仅从实际获分配的逻辑 CPU 中选择，本例使用 96 个。
cpu_ids = sorted(os.sched_getaffinity(0))[:96]
start = time.monotonic()
result = single_subj_preprocessing(
    read1=read1_path, read2=read2_path,
    reference_fasta=reference_fasta, known_sites=known_site_vcfs,
    sample_id=true_sample_id, conda_prefix=conda_prefix,
    output_dir="/results/project/full_sample",
    cpu_affinity=cpu_ids, cpu_threads=len(cpu_ids),
    host_memory_limit_gib=320, host_memory_reserve_gib=12,
    gpu_uuid=os.environ["PROJECT_GPU_UUID"], gpu_memory_limit_gib=18,
    fastq_backend="cuda", pairhmm_backend="cuda", plink_backend="cuda",
    gpu_build_dir="/results/project/pairhmm_build",
    native_cuda_dir="/results/project/native",
    alignment_mode="seed_bulk", seed_retry=False, alignment_shards=3,
    sort_memory_gib=176, parallel_markdup=True,
    bqsr_input="bam", bqsr_mode="parallel",
    known_sites_index="/results/project/known_intervals",
    bqsr_bam_readers=32, stream_recalibration=True,
    hc_cuda_dir="/results/project/hc_cuda", hc_cuda_mask=15,
    haplotypecaller_workers=16, hc_replay=True, intervals=None, qc_mode="shared",
)
seconds = time.monotonic() - start
assert result["scope"] == "complete_reference"
assert result["full_reference_calling_completed"]
assert result["actual_GPU_work"] and result["PLINK"]["all_hard_calls_verified"]
print(seconds, result["fastq_GPU_evidence"]["pairs_input"], result["scan"]["variants"])
```

完整的 GPU UUID 从本次作业分配中读取。自有 CUDA 显存上限不包括每个 JVM 的驱动上下文。并行模式需要 C++17、OpenMP、HTSlib 与 libdeflate 的头文件和库。临时空间需要容纳清洗后的双端压缩数据、压缩分片、排序临时文件、各阶段 BAM 和 HC 分片。请按样本大小预留空间。完整测试预先完成了可共享的编译及参考资料校验。按样本单独进行的编译计入总时间。

- **比对与排序**。同一张卡处理多个 BWA-MEM 进程的种子搜索。每个进程依次读取、预取 GPU 种子、在 CPU 上串链、批量计算 GPU 扩展并写出。不同批次可以同时进行。按 `-K 10000000` 原始批次切分，保留全局首读序号。按参考序号、坐标、链方向和原始分片顺序归并，同时写出 BAI。直接写原记录，避免合并时改变 RG 和其他标签的相对顺序。
- **重复标记**。CPU 并行解析 BGZF、跨染色体配对并做全局判断。以 Sambamba 0.7.1、6,144 MiB 排序缓冲为对照，保持分块和同分排序。限本流程的单读组、标准 BWA 短读段和唯一主配对名。峰值内存与记录数相关。超出支持范围时使用默认原版。
- **BQSR**。按 BAI 虚拟偏移划分无重叠的 BAM 物理区间，含未定位尾部。各读取线程有独立的过滤器、参考缓存和原版重校正引擎。已知位点索引只读共享。GPU 按整数累计未舍入计数，统一合并后执行一次量化。核对输入对数、主记录数、辅助记录数、重复数和索引总数。流式校正按原顺序输出 BAM 和 BAI。
- **HaplotypeCaller**。先用原版过滤器核对 BAM 的每个比对起点、排序、CRC 和压缩文件 SHA-256。分块边界上相同起点的计数先合并。启用有序重放后，各 JVM 处理连续完整参考序列，并预先重放前序分组的下采样随机数调用。关闭重放时，过滤后同一起点超过 50 条的参考序列集中到一个 JVM，以保留原版下采样顺序。每个 JVM 单独记录 GPU 使用和 CPU 回退。最后按参考字典归并 GVCF，启用有序重放时直接拼接核验后的 BGZF 块，再按组读回全部索引记录。若高覆盖区域集中在主要染色体上，最慢一组会限制收益。
- **结果核验**。`alignment_shards.private.json` 记录分片的读段起点、批次和显存总预算。`markdup.private.json` 记录重复标记、配对、索引与内存。`bqsr_training.private.json` 记录解码和过滤量。`apply.private.json` 的 `inline_bai` 表示写出时生成索引。HC 并行时从各分片读取运行证据，汇总见 `native_cuda_work` 与 `GPU_evidence`。这些文件只应留在授权环境。已经提交且校验通过的阶段可复用。未完成的并行比对没有分片级断点恢复。

### 5.7 测量范围

整人计时从调用入口开始，到常染色体 PLINK 写出、基因型回读和结果校验完成为止。应核对源文件摘要与全量配对数，用 `intervals=None` 和新目录运行。计时前单列传输与共享构建。截取读段、只检测局部区间、复用中间结果或单个 CUDA 内核的计时都不能用于判断整人 1 小时（3,600 秒）目标。

真实读段前缀测试每次使用一张 H200，共 11,979,072 对，保留原始 IG 压缩块。原版 fastp 0.20.0 与 CUDA 均保留 11,944,135 对。这里只测清洗命令，包含压缩读写。原版还生成其完整报告，CUDA 写出核心计数。

| 清洗路径 | 秒 | 与 CUDA 清洗输出的核对 |
|---|---:|---|
| fastp 单清洗线程 | 142.564 | 双端解压后逐字节相同 |
| fastp 16 线程 | 63.273 | 顺序不同，按整对记录的 SHA-256 排序后相同 |
| CUDA，16 个 CPU 线程，首次含编译 | 11.574 | 最多并行 12 个压缩块 |
| CUDA，16 个 CPU 线程，已编译 | 6.402 | 最多并行 12 个压缩块，三次实测 6.155、6.406、6.402 秒 |
| CUDA，24 个 CPU 线程，已编译 | 4.585 | 最多并行 20 个压缩块，四次实测 4.59、4.59、4.58、4.54 秒 |

更新解压工作队列和 CUDA 缓冲复用后，在同一份数据上用 32 线程分别耗时 3.102、3.156、3.095 秒，48 线程为 2.558、2.674 秒，64 线程为 2.556、2.905 秒。新版和前版的两端压缩文件逐字节一致。上述时间包括进程启动和压缩文件写出。

表中已编译路径报告中位数。两种并发设置的清洗输出解压后均与单清洗线程 fastp 完全相同。24 线程配置的峰值常驻内存约 3.15 GiB。并行解压、按序压缩输出以及 CUDA 清洗共同影响耗时。普通 gzip 没有 IG 分块时，不能据此推算吞吐量。

另在 H100 上对同一份 100,000 对真实读段做了原版与混合路径对照。两组都调用三个指定区间、使用 8 个 CPU 和原版 BQSR。原版用时 283.50 秒，含 CUDA 清洗、PairHMM 与 VCF 校验的路径用时 255.57 秒。两组均保留 95,815 对。核对确认重校正后的 192,107 条比对记录、2,513 条 gVCF 记录、22 条规范化 VCF 记录和 19 个常染色体 PLINK 基因型一致。PLINK 全部三件套及拆分文件逐字节相同。这里各报告一次计时，包含共享存储和进程启动时间，不能用于预测完整基因组耗时。

### 5.8 H200 真实数据的配对测试

一次测试从 1,000,000 对真实双端读段开始，清洗后保留 967,774 对。三条路径使用同一参考、输入、已知位点和 32 个 CPU 的预算。两条 CUDA 路径每次只用一张 H200。清洗、比对、BQSR 处理全部输入读段。变异检测、分型和覆盖度 QC 限于预先固定的五个区间，区间按较短读段子集中的比对密度选取。样本入口总时间包含验证和 PLINK 回读。可复用模块在样本运行前构建。

| 单次实测，秒 | 原软件路径 | CUDA 混合路径 | CUDA 混合路径加共享位点索引 |
|---|---:|---:|---:|
| gzip 检查与清洗 | 11.64 | 2.09 | 1.84 |
| 比对、排序、建索引 | 40.02 | 40.61 | 40.42 |
| 重复标记 | 14.46 | 15.87 | 14.36 |
| CRAM | 19.28 | 19.50 | 19.00 |
| BQSR 建表 | 300.58 | 84.58 | 38.11 |
| 应用 BQSR | 34.95 | 1.45 | 1.71 |
| HaplotypeCaller | 10.51 | 7.44 | 7.45 |
| 质控与分型 | 33.53 | 31.19 | 30.71 |
| **入口总耗时** | **489.24** | **240.24** | **184.54** |

表中只展示主要阶段。原软件组串行运行 BaseRecalibrator，再应用原版 ApplyBQSR。CUDA 组以 16 个训练线程构建分组计数，复用解码后的 BAM，在 GPU 上应用校正，并发运行 QC 与分型。原软件及 CUDA 组均使用工具包的校验和资源调度。计时混合了 CPU 调度、I/O 与 GPU 收益。第三组另有一次性索引准备耗时 178.41 秒。它按原位点读取顺序保存 63,880,881 个区间。每条路径均为单次运行，共享主机的负载和缓存会影响耗时。

两组混合路径都与原软件完成了逐项对照。排序后、重复标记后、重校正后的 BAM 各有 1,940,468 条记录，全部相同。对照了 193,561,688 个碱基的质量值，最大绝对误差为 0。重校正表从量化表开始的 761 行逐行一致。6,962 条 gVCF 数据行、282 条分型 VCF 数据行和拆分后的 286 条规范化 VCF 数据行均逐字节一致。286 个 PLINK 位点、全常染色体三件套和分染色体的 9 份文件一致。本批次包含 3,950 次 CUDA Smith–Waterman 计算，PairHMM 对 161,541 个组合中低概率的 82 个做了原版双精度复核。

另做相同读段的独立比对测试，BWA 使用 31 个线程。计时包含 SAM 正文逐行摘要。原软件两次耗时 22.20、24.51 秒。CUDA 的 `alignment_min_batch` 设成 0、32、128 时，用时分别为 28.44、24.28、25.81 秒，全部 SAM 数据行相同。32 时 GPU 处理了 18,381,888 次扩展，原软件处理批次尾部的 6,059,159 次。减少小批次发射缩短了 GPU 方案的时间，这组结果尚未显示相对原版 BWA 的稳定提速。

#### 单卡种子搜索与 BAM 直读

相同 100 万对读段，BWA 使用 57 个线程，单独测比对并对全部 SAM 数据行做摘要。原软件两次为 13.99、14.61 秒。GPU 搜索种子并定位、CPU 做扩展耗时 12.17 秒。GPU 另做扩展时为 22.83 秒。开启种子重试后，在另一轮比对中用时 17.33 秒，GPU 搜索了全部 1,935,548 条清洗后读段，未开启时有 111,577 条交给原版 CPU 搜索。所有 SAM 数据行与原软件相同。

在同一套 100 万对读段和五个区间上增加两次单卡测试。CPU 预算调至 64，重复标记、分型、质控与 PLINK 都计入入口总时间。两次均复用已验证的参考字典、已知位点索引、CUDA 与 PairHMM 构建。使用相同的 16 个 BQSR 训练线程。

| 单次实测，秒 | 开启重试 | 关闭重试，另复用 BQSR 和 QC 通用构建 |
|---|---:|---:|
| 清洗 | 1.84 | 1.84 |
| 比对、排序和索引 | 18.10 | 14.63 |
| 标记重复 | 15.71 | 15.19 |
| BQSR 建表 | 22.99 | 22.59 |
| 应用 BQSR | 1.96 | 1.96 |
| HaplotypeCaller | 11.60 | 12.63 |
| 并发质控与分型 | 30.36 | 31.48 |
| **入口总耗时** | **117.55** | **108.88** |

表中为主要阶段和外部单调时钟测得的总时间。两次均提高排序并发，直接读取标记重复的 BAM，省去 CRAM 编码、解码和回放 BAM。两份结果都与原版的 1,940,468 条 BAM 记录、193,561,688 个碱基的质量值、761 行校准表、6,962 条 gVCF、282 条分型记录、286 条规范化变异、PLINK 及质控数据行一致。直读保留了 52 个 MD 和 37 个 NM 标签。PairHMM 的 82 个低概率组合有 80 个在 GPU 复核，2 个使用 CPU。耗时同时受并发、缓存、构建复用和 GPU 实现的影响。

读取 `native_cuda_work["extension"]` 可获取种子搜索的 GPU 读段数、CPU 回退读段数、重试读段数与成功次数。控制器逐批核对两个端的读段总数、显存预算和设备。BAM 直读使用 `native_cuda_work["apply"]` 中的 `retained_md`、`retained_nm` 和 `omitted_*` 记录保留和去除的标签数。

#### 固定 CPU 预算的对照

同一份 100 万对输入、同一组五个调用区间，原软件和 CUDA 都分配 64 个逻辑 CPU，并复用已经校验过的参考字典和通用 QC 构建。每组只跑一次。下表给出从样本入口开始到 PLINK 回读结束的外部计时，包含质控和工具核验。单独计时的阶段仅列主要项目。

| 秒 | 原版 | 0.17.0.dev2 | 0.17.0.dev3 |
|---|---:|---:|---:|
| 比对、排序和索引 | 29.98 | 14.63 | 14.23 |
| 标记重复 | 15.44 | 15.19 | 14.64 |
| CRAM 转换 | 19.54 | 略过 | 略过 |
| BQSR 建表 | 302.63 | 22.59 | 16.37 |
| 应用 BQSR | 34.29 | 1.96 | 1.97 |
| HaplotypeCaller | 10.37 | 12.63 | 9.67 |
| **入口总耗时** | **462.11** | **108.88** | **98.08** |

0.17.0.dev3 在 GPU 上重排 FM 索引，缩小每次秩查询要取回的数据量。BAM 直读流程降低了标记重复的压缩级别，并为 BQSR 指定 4 个训练线程。单独改变 JVM 和训练参数时，16 个训练线程配 1 个垃圾回收线程用时 21.48 秒，4 个训练线程配 4 个垃圾回收线程两次用时 12.80 和 12.72 秒，校准表全部相同。同一份 100 万对数据中，GPU 种子搜索累计时间从 4.74 秒降为 3.08 秒。比对、排序和索引整体用时只减少 0.40 秒。其余链构建、读段配对、记录生成和排序仍需 CPU 处理。

0.17.0.dev3 与原软件的入口耗时比为 1∶4.71。两组排序、标记重复和重校正后的 BAM 各 1,940,468 条记录完全一致。重校正后逐碱基核对 193,561,688 个质量值，差异为 0。校准表量化部分起的 761 行、6,962 条 gVCF 数据行、282 条分型 VCF 数据行、286 条规范化 VCF 数据行、PLINK 三件套和 9 个拆分文件、三项质控数据行均一致。变异检测局限于相同的五个区间。服务器还有其他作业，0.17.0.dev3 使用了不同的 64 个逻辑 CPU，计时受共享负载影响。

#### 增加读段数后的单卡测试

对 11,979,072 对真实读段重复测试，两版均保留 11,944,135 对。比对与 BQSR 处理全部读段，变异检测与覆盖度质控仍用原来的五个区间。下面两列比较相邻版本，未用这批数据运行完整原版流程。

| 秒 | 0.17.0.dev2 | 0.17.0.dev3 |
|---|---:|---:|
| 清洗 | 3.42 | 3.17 |
| 比对、排序、索引 | 133.61 | 137.68 |
| 标记重复 | 131.36 | 122.50 |
| BQSR 建表 | 80.22 | 93.50 |
| 应用 BQSR | 12.17 | 12.25 |
| HaplotypeCaller | 96.39 | 58.48 |
| 质控及分型 | 138.98 | 136.70 |
| **总时间** | **606.90** | **574.89** |

放大测试中，GPU 种子搜索从 31.98 秒缩短至 28.46 秒，整个比对阶段反而多用 4.07 秒。4 个训练线程在小批量中较快，放大后建表时间增加了 13.28 秒。标记重复和质控也占用大量时间。两版还在共享节点的不同时间运行，不能把 HaplotypeCaller 的耗时变化归因于种子索引。

两版对照覆盖 23,951,063 条重校正 BAM 记录和 2,388,844,968 个质量值，未发现差异。10,544 条 gVCF 数据行、695 条分型记录、711 条规范化记录和 PLINK 基因型也均一致。

#### 0.17.0.dev4 的完整输入清洗

整人测试使用 466,937,193 对读段，两个压缩文件共 56,156,681,422 字节。每端有 3,965 个数据成员和一个经过 CRC 校验的 31 字节空尾成员。0.17.0.dev3 在这类空尾触发流式重读，超过 300 秒时仍在清洗。该次运行保持启动时的代码版本。

0.17.0.dev4 修复两个问题。首先，只有末块确实无记录、CRC 与长度匹配、块内没有多余数据且文件确实结束，才接受这个空尾。其次，当输入确实需要切回连续解码时，清零前一次尝试的全部计数，核对单端失败、成对剔除和保留数是否守恒。

| 同一完整输入的清洗测试 | 秒 | 计时范围 |
|---|---:|---|
| 0.17.0.dev3 原任务 | 503.73 | 清洗命令和资源观察，另有文件摘要 26.64 秒 |
| 处理合法 IG 空尾后 | 66.11 | 独立清洗命令，含启动、首次编译及压缩读写 |
| 0.17.0.dev4 加上回退计数检查 | 81.84 | 独立清洗命令，含启动、首次编译及压缩读写 |

两次修复测试与先前启动的流程共用同一张 H200，使用单独的 64 个逻辑 CPU。共享负载有变化，时间不能用于分解某一项代码修改的独立收益。三次都保留 466,795,322 对。两个修复版分别写出的 R1 和 R2 压缩文件 SHA-256 均相同。逐字节比较 0.17.0.dev3 与空尾修复版的清洗结果，每端均检查 110,385,725,024 个解压后字节，内容完全一致。包括名称、序列、分隔行、质量和读段次序。

0.17.0.dev3 发生整份回退时，在 `n_failed_reads` 和 `too_many_N_reads` 中重复累计了先前批次的部分失败记录。前者按单条读段统计，后者按整对剔除后涉及的读段数统计。旧版报告的 347,085 和 565,334 不可用于计算失败率。修复后分别为 174,082 和 283,742，后者等于本次全部丢弃读段数。回归测试另构造了需要退回连续解码的混合压缩输入，以独立计数核验失败原因和保留的完整读段。

整人任务使用全参考、单张 H200 和 64 个逻辑 CPU。清洗后的比对阶段运行 351.22 秒时，已处理 32,635,777 对，占 466,795,322 对的 6.99%。其中 61,450,653 条读段在 GPU 搜索种子，3,820,901 条回到 CPU 搜索，链构建和 698,374,556 次扩展仍由 CPU 完成。0.17.0.dev4 沿用这套比对代码。清洗修复的独立计时无法作为整人端到端耗时，完整样本的原软件对照尚未完成。

读段前缀、局部区间和单个样本都不足以证明全基因组等价性。当前目标为完整人类 WGS 单卡 1 小时以内。

#### 0.17.0.dev5 的 HaplotypeCaller 对照

同一人的 466,937,193 对原始读段经清洗保留 466,795,322 对。三条路径共用同一份完整重校正 BAM、索引和参考。按参考长度预先选取不同常染色体上的 11 个不重叠区间，共 6.85 Mb，区间内保留全部读段。每次分配 32 个逻辑 CPU、8 GiB Java 堆，CUDA 路径使用单张 H200。计时从启动 HC 的 JVM 到写完 GVCF 和索引并退出，包含启动开销。下游验证单独运行。

| 区间与计时方法 | 原版 GATK 4.2.0.0，秒 | 已有 CUDA SW 和 PairHMM，秒 | 加入四项扩展，秒 | 相对原版加速 |
|---|---:|---:|---:|---:|
| 3 × 350 kb，3 次中位数 | 18.74 | 17.87 | 16.43 | 1.14 倍 |
| 4 × 250 kb，3 次中位数 | 22.26 | 20.04 | 18.87 | 1.18 倍 |
| 4 × 1.2 Mb，1 次 | 89.66 | 77.12 | 71.83 | 1.25 倍 |
| 三组各取首轮合计 | 131.03 | 117.08 | 108.07 | 1.21 倍 |

首轮总耗时相对原版下降 17.5%，比已有 CUDA 路径下降 7.7%。前两组轮换顺序复测，表中合计使用各自首轮原始秒数。计时包含 CPU 缓存优化、GPU 计算与 CPU 回退，无法单独归因于某个内核。

首轮逐行比对原版和新版，排除带有路径和命令的文件头。1,924,517 条 GVCF 数据行差异为 0，其中 10,292 行 ALT 不只含 `<NON_REF>`。后两轮复测的两组区间也没有行差异。三组首轮继续运行相同的 GenotypeGVCFs、规范化与 PLINK 转换。8,947 条分型记录和 9,135 条规范化记录均逐行一致，三组 BED、BIM、FAM 分别逐字节一致。这里验证的是对原版软件的复现，未用独立基因分型真值评估检出率。

| 首轮模块 | GPU 计算量 | CPU 计数 | 计数含义 |
|---|---:|---:|---|
| 活跃区域 | 2,818,978 | 730,096 | 高斯加权贡献 |
| 局部组装图 | 92,486,003 | 0 | 进入分类模块的 k-mer 窗口 |
| 单倍型 | 50,687 | 7,712 | GPU 尝试的路径中最终采用 44,423 条，另有 7,712 条来自 CPU |
| 基因型 | 1,981,091 | 0 | 进入似然模块的读段与基因型组合 |

另用 1,000,000 对读段和 64 个逻辑 CPU 验证完整样本入口、输出回读和断点恢复，HC、分型和覆盖度仅用五个区间。读取完成凭据，原版、上一版混合路径和本版分别为 462.10、98.07 和 108.45 秒。HC 分别为 10.37、9.67 和 6.94 秒。本次 HC 更快，入口总耗时较上一版增加 10.38 秒，不能据此推断整人速度。逐条核对 1,940,468 条比对记录及对应重复标记、重校正结果，标签和质量均相同。6,962 条 GVCF、282 条分型记录和 286 条规范化记录均相同，PLINK 输出逐字节相同。

完整输入的前序实测来自独立的 0.17.0.dev3 运行。比对、排序与建索引用时 5,694.82 秒，重复标记 5,267.44 秒，BQSR 建表 2,340.45 秒，应用重校正 413.70 秒，BAM 建索引 64.03 秒。这些阶段均未因这次 HC 更新而缩短。全参考 HC 使用同一个已重校正 BAM 另行对照。区间计时和复用 BAM 的时间均不能作为完整 FASTQ 到 PLINK 的一小时验收结果。

#### 0.17.0.dev6 的全量阶段测试

以下测试用同一个人的完整输入派生文件，在共享 H200 节点上逐阶段执行。每个 CUDA 任务绑定一张卡。两版的 CPU 线程数和内存开销不同，速度包含并行度提升的收益。表内使用程序启动至退出的实测时间，不含控制器另做的文件摘要和独立结果比较。各阶段分别计时，不能相加作为整人端到端实测。

| 完整样本步骤 | 原有路径，秒 | 新路径，秒 | 核验 |
|---|---:|---:|---|
| 重复标记及索引 | 5,220.81 | 392.60 | Sambamba 0.7.1 分配 16 个线程，新版用 64 个逻辑 CPU，峰值约 86.35 GiB。两版均标记 23,441,481 条，936,108,268 条记录除头部外的二进制内容、顺序及重复标志全部相同 |
| BQSR 建表 | 2,340.45 | 292.03 | 原有 CUDA 路径 4 个训练线程，新版 32 个读取线程处理 879 个物理区间。记录数、过滤统计、GPU 直方图总量和量化表起 761 行均相同 |
| 应用 BQSR 及索引 | 见下文 | 363.76 | 同一完整 BAM 的重校正结果 71,954,893,253 字节，压缩文件 SHA-256 一致，索引分序列记录数一致 |
| 32 路 HC 预检 | 538.12 | 138.74 | 两次均扫描 1,065 个区间和全部记录，计数与压缩文件 SHA-256 一致。新版由同环境 Python 的 hashlib 与 Java 过滤并行完成校验 |

旧版应用 BQSR 命令为 354.01 秒，随后单独建索引的阶段为 64.03 秒，后者含小索引文件的摘要。新版在写 BAM 时生成索引，表中时间包括 quickcheck。新版单独处理 BAM 的速度没有独立拆分出来。

全量 HC 预检中 3,366 条参考序列有 115 条触发同起点下采样检查。这 115 条序列包含 774,917,556 / 835,626,170 条通过原版过滤器的记录。当前路径把它们分到同一 JVM，32 个进程的负载并不均衡。预检结果不能代替最终的全基因组 GVCF 对照。

另用真实 100 万对读段、5 个区间验证三路 BWA、排序、并行重复标记、校正和后续分型。首次使用通用归并时发现 153,099 条记录的辅助标签次序不同，现已改用保留原始标签的稳定归并。修复后入口计时为 106.58 秒，此前 dev5 为 108.45 秒，原软件路径为 462.10 秒。线程数和共享负载有差异。排序、标记、重校正各 1,940,468 条记录、6,962 条 GVCF、282 条分型及 286 条规范化记录与原软件均一致，PLINK 逐字节相同。断点恢复核查通过。该测试只验证局部调用，无法确定一小时是否达标。

#### 0.17.0.dev10 的 HaplotypeCaller 计算和核验

使用上面完整单样本示例中的 `hc_replay=True`、`hc_cuda_mask=15` 和 `haplotypecaller_workers=16`。更新后需用当前源码重建 `hc_cuda_dir` 中的扩展，使用新的运行目录。扩展沿用原有 GATK 和 Java 版本。并行索引需要同一个 Conda 环境中的 `bin/tabix` 和 `lib/libhts.so`，测试版本为 HTSlib 1.16。原版串行、CPU 和未开启重放的路径沿用各自的归并方式。

| 输入或输出 | 含义和格式 |
|---|---|
| 重校正 BAM 和 BAI | 同一个样本、按参考坐标排序的二进制比对文件和对应索引，来自上一阶段。独立 HC 计时从这一步开始。 |
| FASTA、FAI 和序列字典 | 参考序列、随机读取索引和序列顺序及长度，均须与 BAM 一致。 |
| `haplotypecaller_workers` 和 `cpu_affinity` | 工作进程数和允许使用的逻辑 CPU 序号。优先把同一物理核心的线程分给同一个进程，减少跨 NUMA 节点访问。无法读取拓扑时沿用原分配。 |
| `files/sample.g.vcf.gz` 和 `.tbi` | 单样本、按参考字典排序的 BGZF GVCF 及其 TBI 索引。各分组实际执行的命令头保留在文件中。 |
| `stages/HaplotypeCaller_selection/` | 私有 JSON 保存分组、实际 CPU 分配、每组行数和有序 SHA-256，以及整文件解压校验和索引回读结果。此处的每份区间 BED 按零起始、右端不含的规则列出需回读的完整参考序列。 |

单样本二倍体无变异调用、无先验的普通区域，程序按读段顺序累计各位置的参考置信度，减少逐位置创建的 Java 对象。复杂 CIGAR 仍由 GATK 的状态机解释。输入不满足条件时走原有代码。保留原始整数及双精度累加顺序，PairHMM 和 Smith-Waterman 继续使用单卡 CUDA 路径。这个版本没有把影响基因型舍入的步骤降到 TF32。

分片按完整参考序列连续分组。程序核验源文件、块长度和 CRC，重写文件头及边界块，直接复制其余已压缩的数据块。HTSlib 建立 TBI 的同时，独立线程按顺序解压整份文件并比对摘要。随后用原版 tabix 检查序列顺序、文件头和每组正文，空组单独核验。回读在管道中完成，无需额外保留一份全量明文 GVCF。

**同一份真实样本的分项验证**。以下数值来自共享 H200，包含其他任务造成的负载波动。两个短区间组合各用单个 JVM，dev9 和 dev10 交替执行，各取两次平均。原版 GATK 为 32 线程单次计时。两组区间不重叠，合计 205 万个碱基。每轮合计 539,969 条正文记录中，2,756 条带变异等位基因，全部正文逐字节匹配原版。这个比较排除含路径和命令的文件头。另一次四进程集成测试的 8,814 条正文与原版逐字节相同，完整运行及复用已完成阶段的核验均通过。

| 步骤 | 对照耗时 | dev10 耗时 | 范围 |
|---|---:|---:|---|
| 第一组区间 | dev9 30.17 秒，原版 21.20 秒 | 26.52 秒 | 241,713 条 |
| 第二组区间 | dev9 29.71 秒，原版 25.36 秒 | 22.73 秒 | 298,256 条 |
| 同一批 16 个全样本分片归并 | 上版写出明文 444.09 秒，另需压缩 | 直接写出压缩文件 76.97 秒 | 832,308,129 条 |
| 建索引及独立解压校验 | 历史建索引单独用时 230.38 秒 | 两项并行 212.57 秒 | 解压 73,521,522,414 字节 |
| 索引完整回读 | 历史同数据 396.01 秒 | 87.29 秒 | 832,308,129 条 |

短区间的合计均值由 dev9 的 59.88 秒降到 49.25 秒，原版 46.56 秒。全样本分项复用已经生成的分片，仅验证输出处理。全程十倍目标须对同一份重校正 BAM 和完整参考，分别测量原版 GATK 32 线程与单卡加 32 个逻辑 CPU 的完整墙钟时间，计入分片、归并、索引和回读，并逐行核对全参考 GVCF。并行和嵌套阶段耗时不能相加作为全程耗时。

本次全参考单卡试验另行配置了私有 CUDA MPS 服务，16 个 JVM 共享一张 H200。服务由测试环境启动和关闭，软件包本身不更改 GPU 的共享模式。完整单样本示例的 96 个逻辑 CPU 适用于 FASTQ 起始的任务，本次独立 HC 对照在两侧各限定 32 个逻辑 CPU。

#### 0.17.0.dev9 的批量扩展和实际耗时

第 5.6 节完整单样本示例使用 `alignment_mode="seed_bulk"`、`alignment_min_batch=0`、`alignment_shards=3` 和 `hc_replay=True`。默认单进程参数保持兼容。升级时在新的目录重新构建 `native_cuda_dir` 和 `hc_cuda_dir`，核对所有输入和可执行文件的 SHA-256。每次计时均从空的样本目录启动。

**BWA-MEM** 保留每批 1,000 万个碱基、全局读段序号和原版配对统计。每个工作线程先收集多条读段各条候选链中排名第一的种子。相邻的左右扩展交由同一 CUDA 线程束依次计算，右侧直接使用左侧得分。最多 128 列的查询使用寄存器保存每个线程负责的 1–4 列，超过 128 列使用共享内存。该动态规划使用整数，并保留原版相同得分时的选择规则。工作线程按原顺序复核输入序列、窗口长度、初始得分、评分矩阵、空位代价和带宽。仅在原版算法确实选择了这次扩展时采用结果。次级种子、扩大带宽后的重试和超限请求由原版 CPU 计算。CPU 端对参考区间的缓存命中逐次检查边界，按字节表解码压缩参考，并复用同一配对端的救援查询评分表。

**HaplotypeCaller** 使用非阻塞流和锁页缓冲传递活跃状态、局部组装图和单倍型的短批次，保留大批次设备缓冲。单样本二倍体路径减少临时 Java 对象和样本拆分，三项 PL 沿用固定 HTSJDK 的舍入方式。活跃状态计算仍用双精度，离散比对与计数保留整数精度。

**读懂输出**。从返回值 `native_cuda_work["extension"]` 读取下列非负计数。日志与结果须保存在授权工作目录。

| 字段 | 单位和意义 |
|---|---|
| `seed_reads`、`seed_fallback_reads` | 分别为 GPU 搜索和转给 CPU 搜索的单端读段数。两者之和等于已清洗的双端对数乘二。 |
| `bulk_candidates` | GPU 实际预计算的方向扩展数，其中一部分会被后续链选择跳过。 |
| `gpu_extensions`、`cpu_extensions` | 分别为实际采用的 GPU、CPU 扩展次数。两者之和是 GPU 扩展比例的分母。 |
| `cpu_dependent_extensions` | 批量模式中按原始顺序执行的 CPU 扩展次数，含依赖先前结果的请求、重试和超出批量上限的请求。 |

**H200 实测**。对比采用同源数据、同一张 H200 和相同线程预算。表内时间均为实际墙钟秒数。独立比对按 SAM 数据行原始顺序核对所有字节，排除含命令路径的文件头。

| 范围 | dev8 | dev9 | dev9 相对 dev8 |
|---|---:|---:|---:|
| 从全量清洗结果另取 200 万对读段，32 线程单进程 BWA | 30.99 | 26.23 | 1.18 倍 |
| 100 万对原始读段清洗后，28 线程单进程 BWA，各两次均值 | 18.97 | 15.20 | 1.25 倍 |
| 同一子集，60 个逻辑 CPU、3 个 BWA 分片，含排序和建索引 | 19.12 | 13.90 | 1.38 倍 |
| 同一子集，从 FASTQ 到 PLINK 回读，变异检测和相关下游限定 5 个区间 | 96.86 | 91.11 | 1.06 倍 |
| 另用全量校正 BAM 的两组区间，合计 205 万参考碱基，HC 每组各两次均值之和 | 38.31 | 37.28 | 1.03 倍 |

在完整清洗输出中跳过前 200 万对读段，再取后续 200 万对，同一主机各运行一次原版 BWA、dev9 和 dev8。三者都使用 32 个比对线程，计时包含参考索引读入、比对和 SAM 数据行摘要校验。原版 CPU 用时 53.93 秒。dev9 比原版快 2.06 倍，耗时较 dev8 减少 15.36%。共 4,010,545 条 SAM 数据行，三组摘要完全一致。dev9 实际采用的 42,137,852 次扩展中 GPU 占 41,935,977 次（99.52%），CPU 占 201,875 次。该项未计入 BAM 排序和下游分析。

100 万对输入清洗后保留 967,774 对。dev9 的 GPU 完成 1,823,971 条读段的种子搜索，111,577 条由 CPU 补算。24,351,500 次预计算中实际采用 24,342,616 次，另有 98,431 次 CPU 扩展，GPU 占 99.60%。与原软件的比对、标记和重校正各 1,940,468 条记录均相同，761 行 BQSR 数据、6,962 行 GVCF、282 行分型及 286 行规范化结果一致。286 个共同 PLINK 位点的基因型和缺失状态全部相同，无单侧位点。整套常染色体与 9 个分染色体文件逐字节一致。

两组 HC 区间使用相同校正 BAM。原版 GATK 的 IntelPairHmm 可用和请求线程均为 32，单次分别用时 21.20 和 25.36 秒。dev9 每次与相应原版逐行比较，两组共 539,969 条 GVCF 数据行无差异。dev8 和 dev9 的用时区间有重叠，2.7% 的均值变化仍需更多重复。另在小参考上验证 4 路下采样重放，8,814 条记录完全相同。

可用 `tests/scorecheck.cpp` 直接链接新版比对构建目录中的 `extend.o`、`source/ksw.o`、`source/malloc_wrap.o` 和 CUDA 运行库，指定 `CUDA_VISIBLE_DEVICES` 为完整 GPU UUID。98,304 次构造扩展包含 24,576 次依赖左侧得分的右扩展，六项结果与原版 CPU 逐项一致。

整人一小时目标只看完整双端 FASTQ、全参考、所有质控和常染色体 PLINK 全部回读的实际总墙钟。上述局部验收不能代替整人时间和准确度。

#### 0.17.0.dev8 的线程设置和单卡回归

原版 CPU 对照从原始双端 FASTQ 开始。新建空输出目录，使用同一份参考 FASTA 和三个已知位点 VCF。单个 HaplotypeCaller 进程会将 OpenMP 的线程预算设为实际获分配的逻辑 CPU 数，关闭动态缩减。其他步骤沿用各自的线程设置。对照时核对 `stages/HaplotypeCaller/0.log` 中 IntelPairHmm 的 `Available threads` 和 `Requested threads`，并检查是否有降级提示。线程预算描述可用并行度，不能据此推断每一时刻的 CPU 利用率。

```python
import os
import time
from fudan_wgs_toolkit import single_subj_preprocessing

# 在 CPU 对照进程中运行。使用单独分配的 32 个逻辑 CPU，不和 GPU 任务重叠。
cpu_ids = sorted(os.sched_getaffinity(0))[:32]
assert len(cpu_ids) == 32
start = time.monotonic()
cpu_result = single_subj_preprocessing(
    read1=read1_path, read2=read2_path,
    reference_fasta=reference_fasta, known_sites=known_site_vcfs,
    sample_id=true_sample_id, conda_prefix=conda_prefix,
    output_dir="/results/project/cpu32_full",
    cpu_affinity=cpu_ids, cpu_threads=32,
    host_memory_limit_gib=144, host_memory_reserve_gib=10,
    aligner="bwa", fastq_backend="cpu", fastp_threads=1,
    bqsr_mode="original", bqsr_input="cram",
    pairhmm_backend="cpu", haplotypecaller_workers=1,
    plink_backend="cpu", qc_exit_fix=False, qc_mode="shared",
    intervals=None,
)
assert cpu_result["full_reference_calling_completed"]
assert cpu_result["PLINK"]["all_hard_calls_verified"]
print(time.monotonic() - start, cpu_result["scan"]["variants"])
```

fastp 0.20.0 使用一个清洗线程以固定读段顺序。BWA 分配 31 个工作线程并同时运行 samtools 排序。原版 CPU 对照使用原始 CRAM 路径、GATK BaseRecalibrator、ApplyBQSR、HaplotypeCaller、GenotypeGVCFs 和原版 QC 入口。两组均使用 bcftools 规范化、PLINK 2 写出，再分别检查所有常染色体的二倍体硬调用、缺失状态及等位基因方向。

dev8 使用第 5.6 节中的资源预算，设置 `alignment_mode="seed"`。BWA 按阶段分配 CPU，避免在读段比对期间为稍后才启动写出的归并器预留空闲线程。单卡 96 个逻辑 CPU 下，三个分片各使用 28 个比对线程，归并压缩使用 16 个线程。保留每批 1,000 万个碱基的边界、全局读段编号和等坐标记录顺序。系统允许时扩大管道缓冲区，实际大小及分片完成时间写入 `alignment_shards.private.json`。

按参考字典连续分组且启用 `hc_replay=True` 时，HaplotypeCaller 用 C 批量验证行结构、坐标顺序、参考范围和区块边界，按原字节写出。非常规字段转交原逐行解析器复核。合并时需要 C99 编译器。回读时并行解压 BGZF，按顺序校验 CRC、长度和文件内容摘要，随后用 tabix 全量回读索引。调度器不会替用户开启 CUDA MPS。本次 H200 实验为单个作业配置了独立的 MPS 服务和通信目录，多进程只访问同一张卡。

| 测试范围 | 实测结果 |
|---|---|
| CPU 预检，24,000 对读段和配套小参考 | IntelPairHmm 可用和请求线程均为 32，完成 34 个 PLINK 位点回读 |
| 真实 100 万对读段，5 个调用区间 | 上版 88 个逻辑 CPU 比对排序 18.32 秒，新版 96 个逻辑 CPU 为 14.96 秒。入口计时分别为 106.58 和 94.14 秒 |
| 上述区间与历史原软件结果对照 | 排序、标记、重校正各 1,940,468 条记录，761 行 BQSR 表、6,962 行 GVCF、282 行分型和 286 行规范化记录均相同。全常染色体和分染色体 PLINK 文件逐字节一致 |
| 单独归并同一份全基因组的 16 组 HC 输出 | dev7 用时 3831.51 秒，dev8 用时 444.09 秒，归并速度为原来的 8.63 倍。832,308,129 条记录、每组记录数和摘要、参考序列覆盖以及归并后的 73,521,522,414 字节 SHA-256 均一致。回退到逐行解析的批次为 0。不含重新检测、压缩、建索引或 PLINK 转换 |
| 小型参考上 4 组 HC 重放 | 开启独立 MPS 后耗时 13.59 秒，8,814 条数据行与原版相同。未开启 MPS 的单次测试为 14.24 秒 |

小样本测试用于检查实现。两版的 CPU 预算、共享节点负载和缓存状态存在差异。完整单人的验收单独从原始双端 FASTQ 计时到 PLINK 全部回读成功。若同时报告 HC 汇总阶段与子阶段，不得重复相加。

历史 dev7 单卡 16 组在同一份已校正 BAM 上实测 21,043.31 秒，原版 GATK 为 75,833.15 秒。核查日志发现当时原版 PairHMM 实际可用线程为 1。该比值仅描述当时两次变异检测，不能用作 32 线程端到端加速比。在 832,308,129 条 GVCF 数据行中，位点和 GT 全部相同，9 行 PL 不同，其中 1 行 QUAL 也不同，两项最大绝对差均为 1。GVCF 的比较不能替代最终 PLINK 比较。

#### 0.17.0.dev7 的有序下采样重放

第 5.6 节完整单样本示例按[抽样校验说明](../fudan_wgs_toolkit/_preprocessing_hc_guard/SOURCES.md)显式使用 `hc_replay=True` 和 16 个工作进程。命令行 JSON 使用 `"hc_replay": true`。重新构建预检程序，不复用旧的 guard 目录。此模式仅适用于本工具锁定的 GATK 4.2.0.0、全参考 GVCF、单个 BAM 和单张卡。默认仍为 `False`。此开关没有改变已启动的 dev6 运行。

原版在同一起点通过过滤的读段超过 50 条时，对第 51 条到第 n 条读段依次抽样。若每个进程从相同初始状态开始，后续组会重用早期的随机数。新版先记录所有超限起点的深度，按参考字典顺序将完整序列切成连续组。每个进程启动时先按原始参数重放前面各组的随机数调用，再让 GATK 完成当前组。独立检查每次抽样使用的参考序号、坐标、参数上限及返回值的摘要，并验证相邻进程的起止状态衔接、实际参数、区间和软件版本。任何一组失败则拒绝合并。抽样计划和凭据含数据派生信息，只能在项目私有目录保存。

按完整样本预检计算调度权重，每条参考序列的权重为碱基数加 100 倍过滤后读段数。原分组最重一组占 92.53%。连续划分成 16 组后，最重一组占 8.60%，已达到最长单条序列决定的下界。这是分配工作时的估计，实际耗时还受覆盖度、组装复杂度、GPU 争用和 I/O 影响。

使用真实重校正 BAM 的 16 条完整短参考序列做隔离对照，合计 29,605 bp。通过原版过滤的读段有 21,371 条，涉及 17 个超阈值起点。对照为原版 GATK 一次运行，候选按相同序列顺序切分给 4 个 JVM。

| 方法 | GVCF 数据行 | 含非参考等位基因的行数 | 相对原版缺少及新增的非参考记录 | 共有非参考记录中 GT 不同 |
|---|---:|---:|---:|---:|
| 原版串行 | 8,702 | 902 | 0 和 0 | 0 / 902 |
| 直接分成四组 | 8,684 | 900 | 6 和 4 | 3 / 896 |
| 四组重放，CPU | 8,702 | 902 | 0 和 0 | 0 / 902 |
| 四组重放，单张 H200 | 8,702 | 902 | 0 和 0 | 0 / 902 |

四组共 670 次实际抽样，CPU 和 CUDA 两条重放路径均逐次核验通过。两者的 8,702 条 GVCF 数据行与原版逐字节一致，文件头除外。CUDA 测试使用 831,376 对读段和单倍型。该对照验证了这批高覆盖区域上的算法，未覆盖整个人类参考。完整样本仍需逐行对照。

**集成测试**使用同一人的 16 条短序列另建小型参考。为使字典与 BAM 一致，只保留本次参考内且配对端也在字典内或未定位的记录，共保留 36,710 / 58,614 条。原版与新版各自读取完全相同的 BAM 和参考，不传 `-L`。本次有 9 个起点触发 394 次抽样。原版单 JVM 使用 4 个逻辑 CPU，调用用时 38.87 秒。新版 4 个 JVM 合用 16 个逻辑 CPU 和一张共享 H200，从预检到写出及读回校验为 25.00 秒，预先准备的构建和输入检查不计入。8,814 条数据行全部相同，其中 873 条含非参考等位基因，断点回读通过。这组测试的输入量和计时范围与前面的 8,702 行对照不同。

**整人验收**只用完整双端 FASTQ、单卡、全参考、全部质控与 PLINK 逐条回读的实际总时间。以 3,600 秒为界。复用已重校正 BAM 验证重放模式的时间单列。dev6 的整人测试未启用 dev7 选项，不能把两次运行的最快阶段相加作为一小时成绩。

### 5.9 单卡联合质控和单样本分型

`post_backend="cuda"` 使用一张 GPU，分两组逻辑 CPU 同时处理重校正 BAM 和 GVCF。适用范围为完整参考、一个样本、默认二倍体 HaplotypeCaller 输出和仅输出变异的 GenotypeGVCFs。若限定区间、使用独立质控命令或需要队列联合分型，请保留原版工具。这个选项不改变上游 BWA、BQSR 和 HC 的选择。

#### 如何启用

在完整参考的预处理配置中增加以下参数。下面读取现有的 JSON 配置并保留其中的 FASTQ、参考、已知位点和其他工具选项。两次运行分别使用空目录，便于独立计时和检查结果。

```python
import json
import os
from pathlib import Path
from fudan_wgs_toolkit import single_subj_preprocessing

configuration = json.loads(Path("preprocessing.private.json").read_text())
configuration.update(
    output_dir="/data/project/post_cuda_run",   # 本次全流程的新输出目录
    gpu_uuid=os.environ["WGS_GPU_UUID"],        # 分配到的单张卡完整 UUID
    gpu_memory_limit_gib=18,                    # 同卡分配给各阶段的工作区上限
    cpu_threads=96,                             # 所有步骤共用的逻辑 CPU 上限
    intervals=None,                             # 完整参考
    qc_mode="shared",                           # 同一次 BAM 扫描计算三类指标
    post_backend="cuda",                        # 质控与分型并行
    resume=False,
)
result = single_subj_preprocessing(**configuration)
summary = result["native_cuda_work"]["postprocessing"]
print(summary["qc"]["bam_records"])
print(summary["genotype"]["assignment"]["assigned"])
```

命令行沿用第 6 节。将相同字段写入 JSON 后执行 `single_subj_preprocessing --config preprocessing.private.json`。此阶段至少需要 8 个逻辑 CPU、17 GiB 主机内存预算和 9 GiB GPU 工作区。其他阶段可要求更多资源。质控预算需容纳每个参考碱基一个字节和额外 4 GiB 缓冲，分型单独预留 1 GiB。Linux 固定环境已包含 CUDA 12.4、CUB、HTSlib 1.16、JDK 8、GATK 4.2.0.0 和 R。首次执行时会在私有临时目录编译 CUDA 和 Java 代码。

#### 各步骤的数据和计算

| 步骤 | 输入与计算 | 输出 |
|---|---|---|
| CollectWgsMetrics | `recalibrated.bam` 要求按坐标排序，参考 FASTA 的名称、顺序和长度须与 BAM 一致。GPU 按 64 个参考碱基分块，保留跨批次的比对片段，按读段名称排除配对重叠。默认最低 MAPQ 和碱基质量均为 20，统计深度上限为 250。 | `wgs_metrics.txt` 包含深度、排除比例、覆盖比例和深度分布。原版 Picard 只接收 636 个汇总计数，完成理论灵敏度估计和格式化。 |
| CollectMultipleMetrics | 共用上述 BAM 和参考。GPU 读取 CIGAR、碱基及配对信息，统计比对质量、错误、剪切、读段长度和插入片段分布。 | `qc.alignment_summary_metrics` 和 `qc.insert_size_metrics` 保留指标和直方图。CPU 汇总分位数，调用已安装 Picard 的 R 脚本生成两张 PDF。 |
| GenotypeGVCFs | 读取单样本 BGZF 格式的 `sample.g.vcf.gz`。CUDA 核对并跳过标准纯参考区块，保留候选等位基因行。对无并列最优值的双等位碱基替换和插入缺失，GPU 从 PL 计算 GT 和 GQ。 | `genotyped.vcf.gz` 及其 `.tbi` 索引，供后续标准化和 PLINK 转换。 |

GT、深度和直方图使用整数计算。分型适配器在临时目录中核对固定 GATK 类的 SHA-256，按参考顺序、坐标、等位基因和合并后的 PL 校验 GPU 结果，符合条件才采用。多等位、复杂变异和不匹配的记录继续走原版赋值。原版 GATK 负责后验计算、候选选择、QUAL、注释及写出。保留单个按序处理的 JVM，使高 QD 值涉及的随机数调用顺序保持稳定。运行过程不修改安装环境的 JAR。

`qc.private.json` 记录输入 BAM 记录数和 CUDA 批次数。`genotype.private.json` 中 `cuda_screen.input_rows` 是输入行数，`gatk_input_rows` 是保留的候选行数。`assignment.assigned` 与 `assignment.fallback` 分别统计实际采用 GPU 结果和转交原版的赋值次数。两者的分母是进入该赋值步骤的调用数。`biallelic_gt_compared` 和 `biallelic_gq_compared` 分别统计输出中可匹配的双等位变异数量。使用 `stages/cuda_qc_genotype/complete.private.json` 的 `wall_seconds` 衡量整个阶段。两个并行程序各自的耗时不可相加。

质控只覆盖默认的全样本比对统计和插入片段统计，需要至少一对可用于插入片段统计的读段。最长读段 65,535 个碱基。每批最多 3,145,728 个分块片段，最多保留 1,048,576 个未完成片段。超出这些限制、单位置累积超过 100,000 条有效输入或插入片段计数表溢出时，程序终止并保留私有错误记录。

#### H200 单样本对照

固定同一份完整参考、重校正 BAM 和单样本 GVCF。对照组使用 dev9 原有的三个程序（Picard 2.25.0 和 GATK 4.2.0.0），共享 96 个逻辑 CPU。新版也使用 96 个逻辑 CPU，两个进程共用一张 H200。两次运行在相同节点的不同时间执行，服务器负载可能波动。下表只比较这三个步骤，计入编译、解压、输出和校验，另有 174 秒排队时间。

| 步骤 | 原版（秒） | 单卡（秒） | 耗时比 |
|---|---:|---:|---:|
| CollectWgsMetrics | 6,219.60 | 共用 142.33 | 43.70× |
| CollectMultipleMetrics | 4,195.20 | 共用 142.33 | 29.47× |
| GenotypeGVCFs | 3,969.60 | 329.26 | 12.06× |
| 整个并行阶段 | 6,223.10 | 329.88 | 18.86× |

原版分项时间来自各工具的分钟计时，精度为 0.01 分钟。两项 CUDA 质控在同一次运行中处理 936,108,268 条 BAM 记录，包含编译准备 9.22 秒、参考加载和初始化 16.99 秒、主体扫描 107.91 秒以及结果汇总等开销。三张表的全部指标均相同，覆盖度 251 行、读长 83 行和插入片段 863 行直方图逐项一致。两张 PDF 检查了有效文件结构，未比较图形像素。

分型从 832,308,129 条 GVCF 记录中保留 5,431,123 条候选。共 4,478,892 次赋值直接采用 GPU 结果，占最终赋值的 94.64%，包括 3,815,390 个 SNP 和 663,502 个插入缺失。其余 253,677 次仍由原版赋值。完整的 4,732,569 条分型记录和标准化后 4,817,331 条记录分别与原版 VCF 正文逐字节一致。含 4,582,121 个常染色体变异的 PLINK BED、BIM 和 FAM 均与对照的 SHA-256 相同。计时未包括后续标准化、PLINK 转换和跨版本比对。该单人结果衡量与指定软件的复现程度，未评估独立真值集检出率。

分型的 329.26 秒包括 2.99 秒准备、32.77 秒 CUDA 筛选与初步分型、277.46 秒候选处理和写出，以及 16.03 秒分型核对。后续标准化和索引另用 16.76 秒，PLINK 转换 3.32 秒。断点复用时再次核验了本阶段的命令、预算、退出码和文件绑定。

先前仅对 SNP 直接赋值的一轮使用相同输入，联合阶段耗时 331.39 秒，其中 3,815,390 次采用 GPU 结果，两版最终 VCF 正文均与原版一致。两轮在共享机器上分别运行一次，耗时差异不能单独归因于扩大了 GPU 分型范围。

### 5.10 0.17.0.dev12 的 BWA 和 HaplotypeCaller

沿用第 5.6 节的单卡调用，重新构建 `native_cuda_dir` 和 `hc_cuda_dir`，为本次运行指定空的样本目录。以下优化不增加命令行参数。

| 阶段 | 输入及格式 | 处理方式和输出 |
|---|---|---|
| BWA-MEM | 清洗后的双端 FASTQ.gz，两端按相同顺序配对。参考 FASTA 和 BWA 0.7.17 索引须来自同一参考。 | `alignment_mode="seed_bulk"`、`alignment_min_batch=0`。GPU 负责种子搜索和成批扩展，CPU 依次复核候选并输出 SAM。 |
| HaplotypeCaller | 重校正并按坐标排序的单样本 BAM、BAI、参考 FASTA、FAI 和序列字典。 | `hc_cuda_mask=15` 打开四项 CUDA 扩展。单样本二倍体无先验区域按读段累加参考置信度，包含变异的区域也可使用。输出为 GVCF。 |
| 索引和回读 | `hc_replay=True` 的并行分组归并生成的 BGZF GVCF，以及归并时保存的文件头、序列顺序、分组行数和有序摘要。 | 输出为同名 `.tbi` 和私有核验记录。小端系统上分配至少 7 个逻辑 CPU，且同一环境有可用的 C 编译器、HTSlib 头文件和动态库时，优先共用解压结果。缺少条件时沿用 HTSlib 建索引。 |

BWA 保留所有入选链和首次遮蔽信息。对查询区间和 ALT 类别相同的链，只有较早的链能覆盖后续淘汰条件时才省去重复比较。位图仅排除不可能包含当前种子的已比对区间，发生哈希碰撞时仍按原顺序判断。短读段复用栈上缓冲区。

HC 保留 GATK 对重叠变异的选择，在已有变异的起点直接输出原记录。普通碱基使用预先计算的双精度项，插入、缺失及软剪切边界仍按原规则判断。比对、计数和索引偏移量保留整数，基因型似然维持原累加顺序。

索引构建和完整解压摘要共用一次按块解压，检查块长、CRC 和解压长度。程序按真实 BGZF 虚拟偏移向 HTSlib 提交区间，跨块记录在内存中拼接。不支持的记录布局交回 HTSlib 重新扫描。最后单独用 tabix 回读文件头和全部分组，核对行数、字节数和有序 SHA-256。

#### 单卡配对复测

使用同一份真实输入、一张共享 H200 和 32 个逻辑 CPU。以下的 dev11 是本轮修改前的版本。比较分项时使用同一节点、同一输入和相同参数，耗时包含相应程序的读写。各行存在包含关系。

| 项目 | dev11（秒） | dev12（秒） | 耗时比 |
|---|---:|---:|---:|
| BWA-MEM 整步，4 次中位数 | 13.23 | 11.94 | 1.11× |
| 其中候选链及扩展 worker1，4 次中位数 | 6.00 | 4.79 | 1.25× |
| HC 归并后的索引构建和全文件摘要，2 次均值 | 181.22 | 55.28 | 3.28× |
| HC 索引构建、摘要及独立回读，2 次均值 | 254.46 | 125.09 | 2.03× |

BWA 使用 967,774 对清洗后读段，单进程、28 个工作线程、固定每批 1,000 万碱基。按旧新新旧、新旧旧新的顺序交错运行。旧版 13.12–14.93 秒，新版 11.83–12.47 秒。原版 BWA 0.7.17 同参数单次 22.66 秒。8 次 GPU 运行各产生 1,940,468 条 SAM 正文，按原顺序计算的 SHA-256 均与原版相同。每次采用 24,342,616 次 GPU 扩展，另有 98,431 次由 CPU 完成。

索引对照使用同一个已归并的完整单样本 GVCF，按旧新新旧顺序复测。每次均完整解压并验证 832,308,129 条记录。TBI 解压后与原版 HTSlib 1.16 的索引逐字节相同，独立 tabix 查询的文件头、分组行数和正文摘要全部吻合。索引计时含原生模块编译，单独回读的均值分别为 73.24 和 69.81 秒。回读代码未变。该分项从已归并的文件开始，没有计入上游分片计算及归并。

HC 检测使用同一份重校正 BAM、一个 JVM 和两组固定区间，共 205 万个参考碱基。每个版本每组各 4 次。16 份 GVCF 正文都与原版 GATK 4.2.0.0 逐字节一致，每轮两组合计 539,969 条记录，含 2,756 条带变异的记录。两组各自取中位数后相加，dev11 为 71.60 秒，dev12 为 71.33 秒。原版 32 线程 CPU 两组单次合计 46.56 秒。共享卡负载波动较大，短区间整段检测未证实稳定提速。

为单独测量参考置信度计算，另用同一份真实 BAM 的第一组区间，在原版 GATK 的 CPU 路径只替换参考置信度类并记录方法耗时。分配 8 个逻辑 CPU，新旧各跑 2 次。每次处理的 868 个含变异区域合计从平均 99.93 毫秒降到 34.66 毫秒，提速 2.88 倍。其余 5,565 个区域分别为 969.23 和 971.04 毫秒。这部分收益约 65 毫秒。短区间检测和全样本索引的时间不能相加推算完整 FASTQ 到 PLINK 的用时。

本地差分测试可用 `python -B -m unittest discover -s tests -v` 运行。要启用本节对应的外部软件对照，设置下列环境变量，并让 `gcc`、JDK 的 `javac` 和 `java`、HTSlib 的 `tabix` 在 `PATH` 中可见。测试使用人工构造的输入，性能表使用真实输入。

| 环境变量 | 路径意义与格式 |
|---|---|
| `FUDAN_BWA_ARCHIVE` | BWA 0.7.17 的原始源码压缩包，tar.gz 文件。编译需要 zlib 头文件。 |
| `FUDAN_GATK_JAR` | GATK 4.2.0.0 的本地完整 JAR 文件。 |
| `FUDAN_GATK_SOURCE` | 同版本源码下的 `src/main/java` 目录，包含原始 Java 包层次。 |

### 5.11 dev12 单人全参考实测

本次运行从同一人的 466,937,193 对压缩 FASTQ 开始，计时到 22 条常染色体的 PLINK 文件全部写出并回读。三组使用同一套参考和已知位点。原版使用 32 个逻辑 CPU，Intel PairHMM 实际取得 32 个线程。dev9 和 dev12 各使用一张共享 H200 和相同的 96 个逻辑 CPU，两次使用的物理卡不同。每组各一次，离线构建、排队和事后三组对照不计入流程时间。

dev12 使用三路 BWA，`alignment_mode="seed_bulk"`、`seed_retry=True`、`parallel_markdup=True`，32 路 BAM 读取，流式重校正，16 组 HaplotypeCaller，`hc_replay=True`、`hc_cuda_mask=15` 和 `post_backend="cuda"`。FASTQ、PairHMM 和 PLINK 校验均选择 CUDA。重放模式把 Python 解释器作为外部程序核验路径和摘要，包内源码仍以包目录为基准记录相对路径。启用重放时无需把解释器放入源码目录。

| 阶段，秒 | 原版 | dev9 | dev12 |
|---|---:|---:|---:|
| FASTQ 完整性校验和清洗 | 5,997.9 | 119.5 | 88.3 |
| 比对、排序和索引 | 19,149.7 | 2,876.1 | 2,083.3 |
| 重复标记 | 5,550.2 | 365.8 | 295.7 |
| CRAM 转换 | 163.1 | 跳过 | 跳过 |
| BaseRecalibrator | 11,338.3 | 332.2 | 310.5 |
| ApplyBQSR | 9,179.8 | 469.7 | 370.4 |
| 重校正索引 | 79.94 | 0.27 | 0.27 |
| HaplotypeCaller，含预检、归并、索引和回读 | 62,552.2 | 5,579.6 | 4,252.9 |
| 质控和分型，按实际经过时间 | 10,514.3 | 6,223.1 | 335.5 |
| 标准化 | 16.8 | 17.8 | 17.5 |
| PLINK 扫描、转换、拆分和回读 | 42.9 | 26.3 | 29.5 |
| 全程，含初始化和核验 | 124,586.4 | 16,036.5 | 7,805.5 |

dev12 实测 2 小时 10 分 06 秒。原版和 dev9 的全程耗时分别为 dev12 的 15.96 倍和 2.05 倍。dev12 的两项质控合并扫描用时 152.6 秒，与 334.8 秒的分型同时进行。分型保留了 GATK 候选处理和复杂分型回退。这里的倍数衡量整套软硬件配置的差别。

**输出核验**。dev12 与 dev9 的全部受检正文、统计表和 PLINK 文件一致。下列差异均以原版为对照。

- 保留 466,795,322 对读段。清洗后双端 FASTQ、排序 BAM 和重复标记 BAM 正文按顺序完全一致。BQSR 表和覆盖度、比对、插入片段三类质控数值一致。
- 重校正 BAM 的 936,108,268 条记录中，108,286 条的 `bin` 字段不同。记录顺序、比对坐标、序列、CIGAR、辅助标签和 93,365,722,945 个碱基的质量值均一致。比较排除 BAM 文件头。
- 832,308,129 条 GVCF 正文中，9 条 PL 不同，最大绝对差为 1，其中 1 条 QUAL 不同。双方缺失的 701 条记录相同。分型后的 4,732,569 条记录及标准化后的 4,817,331 条记录各有 1 条 PL、QUAL、INFO 差异。各阶段均无单侧记录，GT、GQ 和缺失状态一致。
- 4,582,121 个常染色体位点的基因型全部相同。合并的 BED、BIM、FAM 和按染色体拆分的 66 个文件逐字节一致。以上结果来自一个样本。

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

CPU 编号需改为当前项目获分配的编号。启用单卡时，把上面的 `pairhmm_backend` 改成 `"cuda"`，增加 `gpu_uuid` 并填写完整的 GPU UUID。清洗和 VCF 校验默认跟随该选择。这个 JSON 含真实运行路径与身份时应私有保存。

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
├── bqsr_sourcepatch.private.json     可选：训练 JVM 实际类来源和 SHA
├── files/
│   ├── clean_1.fq.gz / clean_2.fq.gz
│   ├── cuda_fastq.json               CUDA 清洗统计，CPU 分支写 fastp.json 和 fastp.html
│   ├── sorted.bam / sorted.bam.bai
│   ├── marked.bam
│   ├── marked.cram / marked.cram.crai   仅 CRAM 路径
│   ├── recal.table
│   ├── canonical_bqsr.bam            仅并行 CRAM 路径的解码工作文件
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
| `native_cuda_work` | 扩展路径按 `extension`、`training`、`apply` 和 `smith_waterman` 分别给出运行计数，包括 CPU 回退、直方图输入、读段数、修改质量的碱基数、SW 调用及最大工作区。启用 HC 扩展时，`haplotypecaller` 另含 `activity`、`graph`、`paths` 和 `genotype` 四组计数，详见第 5.6 节。均未启用时为空字典。 |
| `actual_GPU_work` | 至少一个阶段完成了可验证的 GPU 工作。各阶段分别核对下面的凭据。 |
| `fastq_backend`、`fastq_GPU_evidence` | 清洗路径、输入与保留对数、读段和碱基数、质量、接头、CRC、实际内核调用、并行 IG 工作数与设备缓冲区。 |
| `GPU_evidence` | CUDA PairHMM 调用、计算的组合数、数值异常和双精度回退次数。 |
| `plink_backend`、`scan["cuda"]` | 独立 VCF 校验路径。CUDA 分支提供缓存命中、初始化时间、批数和实际校验的 hard call 数。 |
| `full_reference_calling_completed` | 是否完成完整参考调用。不能把 `selected_intervals` 结果说成全 WGS。 |

BED 使用 variant-major 格式：BIM 第一行对应第一个变异，FAM 第一行对应第一个样本。当前单样本每变异占一个字节，其高六位须为零填充。A1 固定为 VCF ALT、A2 固定为 VCF REF。ID 为 `CHR:POS:REF:ALT`，CHR 为未加 `chr` 的常染色体编号。完整缺失保留为 missing。半缺失、非二倍体或未拆分多等位 GT 明确报错，不静默填补。`.fam` 中 FID/IID 保留真实 `sample_id`，父母、性别和 phenotype 列是格式占位的未知值，不代表已生成关联表型。见 [PLINK BED 格式](https://www.cog-genomics.org/plink/1.9/formats#bed)。

`bcftools norm -m -any` 按实际工具默认规则拆分多等位。拆分后的双等位 hard-call 可逐项核对，但不能称原多等位 GT 或相位在 BED 中无损保存。双等位 `*` 或 symbolic ALT 的处理以实际 PLINK 转换与完整 allele/GT 回读为准。原 VCF 始终保留。若没有常染色体变异，`PLINK.status="no_autosomal_variants"`、`all_hard_calls_verified=None`，提供真实的空输出目录，不宣称有零变异 BED 完成了数值检验。

逐染色体输出以 `result["plink_directory"]` 为准。程序用独立的 VCF 记录逐项核对样本、变异 ID、染色体、坐标、等位基因、顺序与 GT。每批最多比较 65,536 条单样本 BED 编码，同时检查填充位、截断与尾部多余数据。单样本 FAM 应有一行六列。没有常染色体变异时目录为空，`PLINK.status` 为 `no_autosomal_variants`。

CUDA 清洗的 `pairs_input`、`pairs_written` 以对为单位。以 `_failed_reads` 结尾的详情统计每条读段自身的失败原因。`low_quality_reads`、`too_many_N_reads`、`too_short_reads` 按双端过滤原因同时计入两条，三者之和为 `discarded_reads`。如需原版曲线、重复度和 HTML 报告，请选 CPU fastp。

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
cpu_threads=32
aligner_threads=$((cpu_threads-1))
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
samtools view -@ "$aligner_threads" -h -O CRAM --write-index --no-PG \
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
samtools index -@ "$aligner_threads" "$output_directory/recalibrated.bam" \
  "$output_directory/recalibrated.bam.bai"

# 5. 单样本 GVCF 和 genotyping。此例不加 -L，覆盖完整参考。
OMP_NUM_THREADS="$cpu_threads" OMP_THREAD_LIMIT="$cpu_threads" OMP_DYNAMIC=FALSE \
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
bcftools norm -f "$reference_fasta" -m -any --threads "$aligner_threads" \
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
