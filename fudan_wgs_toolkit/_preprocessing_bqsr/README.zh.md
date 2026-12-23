# 从 CRAM 并行训练 GATK BQSR

本页说明 [单样本入口](../../docs/single_subj_preprocessing.md) 选择
`bqsr_input="cram"` 且使用并行训练时的实现。
单卡实测配置直接读取 BAM，参数见[完整配置](../../examples/single_sample.py)。

程序遍历标记重复后的 CRAM 一次，将全部解码记录写入临时工作 BAM，同时让多个
worker 调用原 GATK 校准引擎。每个 worker 独立持有参考读取器、已知位点读取器、
header 和校准参数。它们的原生内存统计表按固定顺序合并，随后只运行一次原
finalization、报告舍入和 quantization。原 ApplyBQSR 再读取工作 BAM 应用校准。
连续 16 条通过训练筛选的 reads 分派给同一 worker，然后轮到下一个 worker，
让相邻位置尽量复用各自的读取缓存。这是固定内部调度策略，不增加公开参数。

```mermaid
flowchart LR
    C[原 markdup CRAM] --> D[原 ReadWalker 解码与复制]
    D --> W[全部记录写工作 BAM]
    D --> F[原训练筛选规则]
    F --> Q[每连续 16 条分派到同一 worker 的有界队列]
    Q --> S[各 worker 独立查询原 known-sites]
    S --> E[各 worker 的原 GATK 校准引擎]
    E --> M[未 finalize 内存统计表按固定顺序归并]
    M --> R[一次原 finalize 与 quantization]
    R --> A[原 ApplyBQSR]
    W --> A
    A --> B[校准 BAM]
```

## Python 调用、输入与输出

```python
from pathlib import Path
from fudan_wgs_toolkit.build_preprocessing_bqsr import (
    build_preprocessing_bqsr, bqsr_training_argv,
)

conda_prefix = Path('/opt/conda/envs/wgs')  # 同一已配置环境内的 Java 与 GATK 4.2
build_directory = Path('/analysis/example/new_bqsr_build')  # 必须是新目录
assets = build_preprocessing_bqsr(
    conda_prefix,
    build_directory,
    cpu_affinity=[0, 1, 2],  # 构建获准使用的 Linux CPU 编号
    host_memory_limit_gib=4,
    host_memory_reserve_gib=4,
)

output_directory = Path('/analysis/example/new_bqsr_run')
temporary_directory = output_directory / 'tmp'
temporary_directory.mkdir(parents=True)
training_command = bqsr_training_argv(
    assets,
    input_cram='/analysis/example/marked.cram',
    reference_fasta='/reference/genome.fa',
    known_sites=[
        '/reference/Homo_sapiens_assembly38.dbsnp138.vcf.gz',
        '/reference/Mills_and_1000G_gold_standard.indels.hg38.vcf.gz',
        '/reference/Homo_sapiens_assembly38.known_indels.vcf.gz',
    ],
    recalibration_table=output_directory / 'recal.table',
    canonical_bam=output_directory / 'canonical.bam',
    audit_json=output_directory / 'training.private.json',
    temporary_directory=temporary_directory,
    cpu_threads=9,  # 执行方还须把整个子进程树绑定到获准的 9 CPU
    training_workers=7,  # 为生产者、writer 及辅助线程预留 CPU 预算
    queue_capacity=32,  # 每 worker 32 条，合计最多 224 条待处理记录
    heap_gib=4,
    replay_compression=0,
)
# training_command 是 shell-free argv。将它交给 pipeline 的资源记录器执行；
# argv 生成函数本身不启动数据处理，也不设置亲和性或科学阶段的 PSS 门禁。
```

| 参数 | 意义和格式 |
|---|---|
| `conda_prefix` | 已有 Conda 环境目录，含 Java 编译/运行工具和原 GATK 4.2.0.0 jar。构建不安装软件或修改环境。 |
| `build_dir` | 新的构建目录，位于 Conda prefix 和源码包之外。 |
| `cpu_affinity` | 构建使用的 1–3 个不同 Linux CPU 编号，不超过真实 cgroup quota。 |
| `host_memory_limit_gib` | 构建进程树采样 PSS 预算，单位 GiB。有限值 1–32，不是 cgroup 硬限额。 |
| `host_memory_reserve_gib` | 构建准入内存余量，有限值且至少 1 GiB。 |
| `input_cram` | 原 markdup CRAM，保留原 HTSJDK 解码的记录、顺序及 typed AUX。需原参考与索引。 |
| `reference_fasta` | 原参考 FASTA，与 CRAM、字典、索引及 known-sites 的参考轴一致。 |
| `known_sites` | 原有序位点资源路径列表，保留原文件、索引及版本。 |
| `recalibration_table` | 新的原格式 GATK 五表报告。 |
| `canonical_bam` | 新的临时 BAM，包含全部解码记录，包括未参与训练的 unmapped、secondary、duplicate 等记录。 |
| `audit_json` | 新的私有数值收据，包含记录数、训练数、worker、队列和资源关闭状态，不含 read ID 或序列。 |
| `temporary_directory` | 已创建的 Java 临时目录。 |
| `cpu_threads` | 子 JVM 可用 CPU 数提示，正整数。执行方负责实际亲和性和资源准入。 |
| `training_workers` | 原校准引擎 worker 数，整数 1–16，且不大于 `cpu_threads`。默认 2。 |
| `queue_capacity` | 每 worker 的待处理记录数量，整数 1–64。所有队列合计不超过 256 条，默认 32。 |
| `heap_gib` | 子 JVM 最大堆，整数 1–24 GiB。对照时与原路线一致。 |
| `replay_compression` | 仅临时 BAM 的压缩级别 0–9，默认 0。最终 ApplyBQSR 压缩设置保持原值。 |

构建输出 `fnit-bqsr-parallel.jar`、源码快照、阶段日志、构建收据和最后原子提交的
`assets.private.json`。返回 JSON 绑定 Java、adapter jar、原 GATK jar 的 SHA-256
与文件身份，以及 classpath、entrypoint、固定 1000bp 预取值、当前 builder/manifest
SHA 和成功收据的路径/SHA。命令生成器重新核验这些绑定、parallel schema 和收据
的完整资产内容。

队列限制是记录数量限制。内存中还包括每个 worker 当前处理的记录、生产者副本、
writer 的最多 256 条缓冲及各自参考/位点缓存，实际内存由整个进程树的 PSS 门禁约束。
`cpu_threads=1` 时应显式设 `training_workers=1`。超过 8 个 worker 时需要减小默认队列，
例如 16 worker 配 `queue_capacity=16`。函数不会静默裁剪这些参数。

所有输出目的地必须全新。此入口保持原默认 BQSR 科学参数，BAQ 和 indel BQSR 均为
原默认关闭状态，不提供区间、降采样、筛选规则或 known-sites 版本变更参数。
BQSR 保留原 CPU 数值计算，不对该路径使用 TF32 或其他低精度近似。

## 命令行与原软件调用

以下命令单独构建适配器。

```bash
python -m fudan_wgs_toolkit.build_preprocessing_bqsr \
  --conda-prefix /opt/conda/envs/wgs \
  --build-dir /analysis/example/new_bqsr_build --cpu-affinity 0,1,2
```

以下原版训练命令使用相同 CRAM、参考、已知位点和 JVM 设置。

```bash
gatk --java-options '-Xmx4g -XX:ActiveProcessorCount=9 -XX:ParallelGCThreads=1' \
  BaseRecalibrator -R "$REFERENCE_FASTA" -I "$MARKED_CRAM" \
  --known-sites "$DBSNP138_VCF" --known-sites "$MILLS_VCF" \
  --known-sites "$KNOWN_INDELS_VCF" -O "$RECALIBRATION_TABLE"
```

校准表写出后，使用原版 ApplyBQSR 应用校准。

```bash
gatk --java-options '-Xmx4g -XX:ActiveProcessorCount=9 -XX:ParallelGCThreads=1' \
  ApplyBQSR -R "$REFERENCE_FASTA" -I "$CANONICAL_BAM" \
  --bqsr-recal-file "$RECALIBRATION_TABLE" -O "$RECALIBRATED_BAM" \
  --create-output-bam-index false
```

上述大写变量分别是原参考、原 CRAM、三个原 known-sites、临时工作 BAM、校准表和
最终 BAM 的完整路径。正式计时应覆盖临时 BAM 写出、原 ApplyBQSR 和最终索引。
外层调用还需完整退出、PSS 与输出提交门禁。项目主 API 负责这些执行约束。
