# 单样本预处理环境与 CUDA 构建

本页从原始参考文件开始，生成 [`single_subj_preprocessing`](single_subj_preprocessing.md) 可复用的构建目录和核验记录。适用于 Linux x86-64。仅跑原版 CPU 对照时执行第 1、2 节即可。复现实测的单卡配置还需第 3、4 节。FASTQ 在运行样本时才读取。

```mermaid
flowchart TD
    A[固定 Conda 环境和当前工具包] --> R[核验参考和已知位点]
    A --> B[构建 BQSR、PairHMM 和 HC 预检]
    A --> C[构建原生 CUDA 和有序 HC]
    D[FASTA 及配套索引] --> R
    E[三份已知位点 VCF 及 TBI] --> R
    R --> F[同一参考下可复用的目录]
    B --> F
    C --> F
    F --> G[逐样本调用单样本预处理]
```

## 1. 安装与目录

在仓库根目录的 Bash 中顺序运行。预处理使用[独立环境](../environment-preprocessing.yml)，下列命令按 [Linux 固定包清单](../environments/preprocessing-linux-64.explicit.txt) 安装。清单包含编译器、CUDA 工具链和原软件。关联分析用的 PyTorch 环境另见[首页](../README.md)。

```bash
conda create -y -n fudan-wgs-preprocessing \
  --file environments/preprocessing-linux-64.explicit.txt
conda activate fudan-wgs-preprocessing
python -m pip install --no-deps --no-build-isolation -e .
```

| 用途 | 固定工具 |
|---|---|
| 读段清洗、比对及重复标记 | fastp 0.20.0、BWA 0.7.17、Sambamba 0.7.1 |
| 参考、比对文件和变异文件 | samtools 1.10、HTSlib 1.16、bcftools 1.10.2、PLINK 2.0.0a.6.9 |
| BQSR、HaplotypeCaller、分型和质控 | GATK 4.2.0.0、OpenJDK 8、R 4.1.1 |
| 构建和运行 | Python 3.10、GCC/G++ 9.5、make、CMake、Ninja、zlib、libdeflate、CUDA 12.4 NVCC、CUDA Runtime 和 CCCL/CUB |

将下面四个目录改为本机实际位置。`DATA` 是已有数据，`ENV` 指向工具所在的 Conda 环境，`BUILD` 是本次构建专用的空目录，`OUT` 是各样本结果的父目录。后两者位于源码树和 Conda 环境外。构建路径用英文字母、数字和 `/._+-`。如有多位用户，分别使用各自的构建和结果目录。

```bash
set -euo pipefail
umask 077
export DATA=/data/wgs
export ENV="$CONDA_PREFIX"
export BUILD=/work/build
export OUT=/work/results
export TMPDIR="$BUILD/tmp"
export FUDAN_WGS_VCF_PTX_DIR="$BUILD/vcf_ptx"
mkdir -p "$TMPDIR" "$FUDAN_WGS_VCF_PTX_DIR" "$OUT"
export JAVA_HOME="$ENV"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$ENV/lib:$ENV/lib64:$ENV/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'from fudan_wgs_toolkit import __version__; print(__version__)'
```

`TMPDIR` 需要可写、可执行，并能容纳临时编译文件。`FUDAN_WGS_VCF_PTX_DIR` 指定当前用户私有的 CUDA PTX 缓存。新终端、批处理作业和续跑时恢复这些环境变量。构建、样本运行和续跑应使用同一环境和同一版源码。先运行一次构建，再启动并发样本，避免多个任务同时创建同一目录。

## 2. 准备同一版本的参考与已知位点

输入由项目提供，版本、参考染色体名称、序列顺序、ALT 约定及坐标系应一致。示例按 dbSNP、一份 Mills indel 资源和另一份 indel 资源的顺序提供已知位点。文件名可以改，三份资源的**顺序**在建索引、Python、CLI 中必须相同。它们用于 BQSR 屏蔽已知变异，不能用本次样本的变异调用替代。

```text
$DATA/
├── ref/
│   ├── reference.fasta       未压缩的完整参考序列
│   ├── dbsnp.vcf.gz          BGZF 压缩的已知位点 VCF
│   ├── mills.vcf.gz          BGZF 压缩的已知 indel VCF
│   └── indels.vcf.gz         另一份独立的 BGZF 压缩 VCF
└── reads/                    单样本运行时需要
    ├── R1.fastq.gz
    └── R2.fastq.gz
```

下面的命令在参考文件旁边补建缺失的索引，要求该目录可写。若已有完整参考包，可直接核对后复用。若输入为只读目录且索引不全，先在项目的可写参考目录准备副本并更新路径。BWA 索引若只剩部分文件，应另建一套同源索引。若项目参考附带 `reference.fasta.alt`，请保留该文件。外置 BWA 索引前缀也要有内容相同的 `.alt`。

```bash
REF="$DATA/ref/reference.fasta"
SITES=("$DATA/ref/dbsnp.vcf.gz" "$DATA/ref/mills.vcf.gz" "$DATA/ref/indels.vcf.gz")
test -s "$REF"
if [[ ! -e "$REF.fai" ]]; then samtools faidx "$REF"; fi
if [[ ! -e "${REF%.*}.dict" ]]; then samtools dict -o "${REF%.*}.dict" "$REF"; fi
present=0
for ext in amb ann bwt pac sa; do
  if [[ -e "$REF.$ext" ]]; then present=$((present+1)); fi
done
if (( present == 0 )); then
  bwa index "$REF"
elif (( present != 5 )); then
  echo 'BWA 索引不完整，请另建一套同源索引' >&2
  exit 1
fi
for ext in amb ann bwt pac sa fai; do test -s "$REF.$ext"; done
for vcf in "${SITES[@]}"; do
  test -s "$vcf"
  if [[ ! -e "$vcf.tbi" ]]; then tabix -p vcf "$vcf"; fi
  test -s "$vcf.tbi"
done
```

接下来核验参考。函数计算 FASTA 的 SHA-256，检查 FAI 偏移和行宽，并调用原版 `samtools dict` 重算每条序列的 MD5，与输入字典核对。它返回字典，同时写出后续样本可复用的 JSON 文件。

```bash
python - <<'PY'
import os
from pathlib import Path
from fudan_wgs_toolkit.preprocessing_reference import prepare_preprocessing_reference

build = Path(os.environ["BUILD"])
record = prepare_preprocessing_reference(
    reference_fasta=Path(os.environ["DATA"]) / "ref/reference.fasta",
    conda_prefix=os.environ["ENV"],
    output_dir=build / "reference",
    cpu_affinity=[min(os.sched_getaffinity(0))],
    host_memory_limit_gib=2,
    host_memory_reserve_gib=4,
    resume=(build / "reference/assets.private.json").is_file(),
)
print(record["status"], record["contigs"])
PY
```

等价命令为 `python -m fudan_wgs_toolkit.preprocessing_reference --config reference.json`。JSON 键与上面的关键字相同，路径写成字符串。`cpu_affinity` 为允许使用的 CPU 编号列表，默认取第一个。`host_memory_limit_gib` 为进程树的内存预算，默认 2，最低 1 GiB。`host_memory_reserve_gib` 为保留给其他工作的内存，默认 4 GiB，必须大于 0。`resume` 默认为 `False`，已有核验记录时传 `True` 重新验证绑定。FASTA 的路径、设备、inode、大小、mtime 或 ctime 改变，或更换配套文件和工具后，应另建核验目录。

## 3. 构建完整单卡配置

以下命令使用上文的 Bash 变量。先确认当前进程已获分配一张有兼容驱动的 GPU。在提交作业时把该卡的完整 UUID 放在 `PROJECT_GPU_UUID`。可用 `nvidia-smi --query-gpu=index,uuid,name --format=csv` 查询。构建示例仅在 PairHMM 设备初始化时使用 GPU。运行样本时继续设置相同的单卡选择。

```bash
: "${PROJECT_GPU_UUID:?请设置本作业获分配的完整 GPU UUID}"
export CUDA_VISIBLE_DEVICES="$PROJECT_GPU_UUID"
BUILD_CPU="$(python -c 'import os; print(min(os.sched_getaffinity(0)))')"

# 依次为已知位点区间、并行 BQSR、HC 预检、PairHMM。
python -m fudan_wgs_toolkit._preprocessing_known_intervals \
  --conda-prefix "$ENV" --known-sites "${SITES[@]}" \
  --output-dir "$BUILD/known_intervals" --workers 3
python -m fudan_wgs_toolkit.build_preprocessing_bqsr \
  --conda-prefix "$ENV" --build-dir "$BUILD/bqsr" --cpu-affinity "$BUILD_CPU"
python -m fudan_wgs_toolkit.build_preprocessing_hc_guard \
  --conda-prefix "$ENV" --build-dir "$BUILD/hc_guard" --cpu-affinity "$BUILD_CPU"
python -m fudan_wgs_toolkit.build_preprocessing_gpu \
  --conda-prefix "$ENV" --build-dir "$BUILD/pairhmm" \
  --gpu-selftest-uuid "$PROJECT_GPU_UUID"

# 在线读取固定版本的 BWA 与 GATK 上游源码，离线构建见下文。
python -m fudan_wgs_toolkit.build_preprocessing_native \
  --conda-prefix "$ENV" --build-dir "$BUILD/native" --threads 4
python -m fudan_wgs_toolkit._preprocessing_hc_cuda.build \
  --conda-prefix "$ENV" --build-dir "$BUILD/hc_cuda" --ordered-pipeline

# 可选，提前编译 VCF 解析及 BED 一致性检查用的 PTX。
python -m fudan_wgs_toolkit._preprocessing_vcf_cuda \
  --prefix "$ENV" --build-dir "$FUDAN_WGS_VCF_PTX_DIR"
```

### 参数和依赖

| 入口 | 参数与作用 |
|---|---|
| 通用 | `--conda-prefix` 为预处理环境绝对路径。`--build-dir` 或 `--output-dir` 为表中对应的子目录。首次构建不预建这些子目录，PTX 缓存除外。构建器输出的 JSON 含本地工具和文件路径，日志应保存在私有目录。 |
| [已知位点](../fudan_wgs_toolkit/_preprocessing_known_intervals.py) | `--known-sites` 恰好 3 个路径，文件应按染色体分组并按位置非递减排列。`--workers` 同时处理 1–3 个文件，默认 3，每个 Java 进程最大堆 2 GiB。读取全部 VCF 后按 HTSJDK 的闭区间建表，保留嵌套、重叠及重复区间。 |
| [并行 BQSR](../fudan_wgs_toolkit/build_preprocessing_bqsr.py) | CLI 的 `--cpu-affinity` 必填，1–3 个获准的 CPU 编号，用逗号分隔。用 JDK 和固定 GATK jar 编译并行训练适配器。默认内存预算及预留各 4 GiB。 |
| [HC 预检](../fudan_wgs_toolkit/build_preprocessing_hc_guard.py) | `--cpu-affinity` 为 1–3 个**空格分隔**的 CPU 编号，省略时在配额内自动选择至多 3 个。`--host-memory-limit-gib` 取 1–32，`--host-memory-reserve-gib` 至少为 1，两者默认均为 4。预检程序核对读段起点和顺序，支持多 JVM 下采样重放。 |
| [PairHMM](../fudan_wgs_toolkit/build_preprocessing_gpu.py) | `--cpu-affinity` 指定 1–4 个逗号分隔的 CPU 编号，默认从允许集合中选至多 4 个。`--gatk-jar` 默认查找环境内唯一的 4.2.0.0 local jar。构建需 4 GiB 内存预算、4 GiB 预留和至少 4 GiB 可用磁盘。`--gpu-selftest-uuid` 检查指定卡能否创建并关闭 CUDA 上下文，省略时仍会核对原版与适配器类路径、动态链接和实现标识。 |
| [原生 CUDA](../fudan_wgs_toolkit/build_preprocessing_native.py) | `--threads` 指定 BWA 编译并发数，范围 1–32，默认 4。依次构建 CUDA BWA-MEM、BQSR 直方图和局部 Smith–Waterman 扩展。可选 `--bwa-archive` 和 `--engine-source` 的来源见下文。 |
| [有序 HC](../fudan_wgs_toolkit/_preprocessing_hc_cuda/build.py) | `--ordered-pipeline` 默认关闭。运行时要求 `hc_pipeline=True` 时必须预先打开此开关，配合 `hc_replay=True` 和 `hc_cuda_mask=15`。已构建目录会复核源码与产物摘要，若原构建未启用有序模式，需换新目录。 |
| [VCF CUDA](../fudan_wgs_toolkit/_preprocessing_vcf_cuda.py) | `--prefix` 指向带 NVRTC 或 NVCC 的环境。`--build-dir` 默认取 `FUDAN_WGS_VCF_PTX_DIR`，未设置时使用用户缓存目录。预编译不读样本，也不需要可见的 GPU。 |

若 CUDA 工具位于独立环境，给 PairHMM、原生 CUDA 和 HC 构建命令增加 `--cuda-toolkit-prefix`，给 VCF 预编译的 `--prefix` 同样传该路径，运行样本时设置 `cuda_toolkit_prefix`。该环境也应包含 Conda 的 GCC、G++、CMake、Ninja 和 CUDA 头文件。这里的构建 CPU 数与运行时 BWA 分片数、HC 进程数分别设置。

### 在线及离线源码

默认用 Python 从原项目下载并核验固定字节。使用离线包时，在对应命令末尾补充下表参数，保留原始目录层级、换行和压缩包字节。

| 构建参数 | 文件或目录 |
|---|---|
| `build_preprocessing_native --bwa-archive` | [BWA 0.7.17 固定提交的原始 tar.gz](https://codeload.github.com/lh3/bwa/tar.gz/9f26bfcc7780753129b60717ecab0ebba6f04b7c)，摘要见 [BWA 来源](../fudan_wgs_toolkit/_preprocessing_bwa/SOURCES.md)。 |
| `build_preprocessing_native --engine-source` | GATK 4.2.0.0 的 [BaseRecalibrationEngine.java](https://raw.githubusercontent.com/broadinstitute/gatk/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/utils/recalibration/BaseRecalibrationEngine.java) 原文件。 |
| `_preprocessing_hc_cuda.build --source-dir` | [该提交的 src/main/java](https://github.com/broadinstitute/gatk/tree/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java) 根目录。基础扩展读取 8 个 Java 文件，有序模式还需 [HaplotypeCaller.java](https://github.com/broadinstitute/gatk/blob/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/tools/walkers/haplotypecaller/HaplotypeCaller.java)。 |

构建器将上游源文件和本项目的适配代码编译到独立目录，保留原始 GATK jar。PairHMM 的原版调用、GKL 数值算法和来源见[实现依据](../fudan_wgs_toolkit/_preprocessing_gpu/SOURCES.md)。

## 4. 检查产物并接入单样本流程

下表路径均相对于 `$BUILD`。运行样本时按第三列使用整个目录或指定文件，保留构建日志、源码快照和所有校验文件。

| 目录 | 主要内容 | 传入 `single_subj_preprocessing` |
|---|---|---|
| `reference/` | `reference.recomputed.dict`、`reference_validation.private.json`、`assets.private.json` | `reference_validation_assets` 指向 `reference/assets.private.json` |
| `known_intervals/` | `known.json` 绑定三份 VCF 及其 TBI。`axis0` 到 `axis2` 按输入顺序各有一份 `.tsv` 和一份 `.bin`。前者每行是 contig 名、记录数，后者每条记录为起点、终点、当前 contig 截至此行的最大终点，三个大端 int32 共 12 字节 | `known_sites_index` 指向目录 |
| `bqsr/` | `fnit-bqsr-parallel.jar` 与 `assets.private.json` | `bqsr_build_dir` 指向目录 |
| `hc_guard/` | `fudan-hc-guard.jar` 与 `assets.private.json` | `haplotypecaller_guard_assets` 指向 `hc_guard/assets.private.json` |
| `pairhmm/` | `fnit-pairhmm-adaptive.jar`、`native_build/` 下的 JNI 和 CUDA 动态库、`assets.private.json` | `gpu_build_dir` 指向目录 |
| `native/` | `native.json`、`align/` 下的 BWA 和 `align.json`、`train/` 与 `sw/` 下的库和各自的 `assets.json` | `native_cuda_dir` 指向目录 |
| `hc_cuda/` | `classes/`、`libhc.so`、含 `ordered_pipeline` 的 `assets.json` | `hc_cuda_dir` 指向目录 |
| `vcf_ptx/` | VCF 解析及基因型打包验证所用的编译缓存 | 同一 `FUDAN_WGS_VCF_PTX_DIR` |

```bash
python - <<'PY'
import json
import os
from pathlib import Path
from fudan_wgs_toolkit._preprocessing_hc_cuda.build import verify
from fudan_wgs_toolkit._preprocessing_known_intervals import validate
from fudan_wgs_toolkit.preprocessing_reference import verify_preprocessing_reference

build = Path(os.environ["BUILD"])
prefix = Path(os.environ["ENV"]).resolve()
ref_dir = Path(os.environ["DATA"]) / "ref"
sites = [(ref_dir / f"{s}.vcf.gz").resolve() for s in ("dbsnp", "mills", "indels")]
verify_preprocessing_reference(
    build / "reference/assets.private.json",
    reference_fasta=ref_dir / "reference.fasta", conda_prefix=prefix,
)
validate(build / "known_intervals", sites)
jar, = (prefix / "share").glob("*/gatk-package-4.2.0.0-local.jar")
assert verify(build / "hc_cuda", prefix, prefix, jar)["ordered_pipeline"]
for folder in ("bqsr", "hc_guard", "pairhmm"):
    assets = json.loads((build / folder / "assets.private.json").read_text())
    print(folder, assets["status"])
    if folder == "pairhmm":
        print("Provider and CUDA device", assets["native_provider_checked"], assets["GPU_device_checked"])
assert (build / "native/native.json").is_file()
PY
```

以上检查适用于同一 Conda 环境。若分离 CUDA 环境，把 `verify` 的第三个位置参数改为 CUDA 环境路径。样本入口会继续核对二进制、动态库、环境和运行收据。构建检查不读取样本，不能给出数值精度。完整样本精度及墙钟计时见[单样本实测](single_sample_benchmark.md)。

CUDA FASTQ、ApplyBQSR、BWA 分片与排序、重复标记、HC 归并和索引等组件在运行时按需编译或使用缓存。启用 `post_backend="cuda"` 时，质控和分型在 `cuda_qc_genotype` 阶段构建并运行，使用 HTSlib、CUB、Java 和 Rscript。该阶段要求全参考、`qc_mode="shared"`，至少 8 个 CPU、17 GiB 主存和 9 GiB 显存工作区。额外校验参考总长度是否可放入分配的工作区。PLINK 转换仍使用 PLINK 2，`plink_backend="cuda"` 用于从 VCF 生成独立核验数据。

## 5. 可选构建器

下列入口用于单独验证源码改动或替代比对器。完整单卡配置已经指定 CUDA 路径，无需叠加这些选项。原版 CPU 对照也应保留 Conda 环境内原软件。

| 模块及可选参数 | 构建结果、限制与用法 |
|---|---|
| [`build_preprocessing_fastp`](../fudan_wgs_toolkit/build_preprocessing_fastp.py) | [fastp v0.20.0](https://github.com/OpenGene/fastp/tree/v0.20.0)。`--variant append` 默认直接追加通过过滤的普通配对，`original` 编译未经修改的原版。传入 `fastp_source_patch_assets` 且使用 CPU FASTQ 处理。 |
| [`build_preprocessing_bwa`](../fudan_wgs_toolkit/build_preprocessing_bwa.py) | [BWA 0.7.17](https://github.com/lh3/bwa/tree/9f26bfcc7780753129b60717ecab0ebba6f04b7c)。`--variant mate_profile` 默认复用同一 mate 的救援查询，`original` 编译原版。传入 `bwa_source_patch_assets`，使用 `aligner="bwa"`，不设置 `native_cuda_dir`。仍需同源 BWA 索引。 |
| [`build_preprocessing_gatk_sourcepatch`](../fudan_wgs_toolkit/build_preprocessing_gatk_sourcepatch.py) | 固定 [GATK 4.2.0.0 的两个 BQSR 训练类](../fudan_wgs_toolkit/_preprocessing_gatk_sourcepatch/SOURCES.md)，构建 `fudan-gatk-bqsr-sourcepatch.jar`，复用训练中的临时对象。传入 `gatk_source_patch_assets`，可用于原版或并行训练，不与 `native_cuda_dir` 并用。离线 `--upstream-source-dir` 指向含 `LICENSE.TXT` 和 `src/main/java` 的 GATK 源码根目录。 |
| [`build_preprocessing_aligner`](../fudan_wgs_toolkit/build_preprocessing_aligner.py) | [BWA-MEM2 v2.3](https://github.com/bwa-mem2/bwa-mem2/tree/7aa5ff6c3330490e5629ab9b7327683d2dce02d6) 和 [safestringlib](https://github.com/intel/safestringlib/tree/245c4b8cff1d2e7338b7f3a82828fc8e72b29549)。使用一个获准的 CPU，CLI 用 `--cpu`。要求 AVX2 或 AVX512BW。指定 `--reference` 会同时建独立索引，索引预算按 FASTA 字节数的 28 倍加 50 GiB 预留检查。将返回的 `executable`、`index_prefix` 分别传给 `aligner_executable`、`index_prefix`，并设置 `aligner="bwa-mem2"`。 |
| [`_preprocessing_runtime.build_preprocessing_runtime`](../fudan_wgs_toolkit/_preprocessing_runtime.py) | `post_backend="original"` 且 `qc_exit_fix=True` 时使用 Java 质控退出适配器，可由流程自动编译。显式构建后将目录传入 `runtime_build_dir`。 |

前 3 个模块的命令形式与下面的示例相同。它们默认在线获取固定源码，`--cpu-affinity` 接受 1–4 个逗号分隔的获准 CPU 编号，省略时取 1 个。构建日志和 `build_receipt.private.json` 记录工具、源码、校验及构建状态。传给单样本入口的是各自的 `assets.private.json` 路径或函数返回的完整字典。

```bash
python -m fudan_wgs_toolkit.build_preprocessing_fastp \
  --conda-prefix "$ENV" --build-dir "$BUILD/fastp_append" --variant append
python -m fudan_wgs_toolkit.build_preprocessing_bwa \
  --conda-prefix "$ENV" --build-dir "$BUILD/bwa_cpu" --variant mate_profile
python -m fudan_wgs_toolkit.build_preprocessing_gatk_sourcepatch \
  --conda-prefix "$ENV" --build-dir "$BUILD/gatk_cpu"
```

fastp 和 BWA 的 `--source-archive` 接受固定原始 tar.gz，来源与摘要见 [fastp](../fudan_wgs_toolkit/_preprocessing_fastp/SOURCES.md) 和 [BWA](../fudan_wgs_toolkit/_preprocessing_bwa/SOURCES.md)。两者的 `--host-memory-limit-gib` 为 1–16，默认 2，`--host-memory-reserve-gib` 为 1–1024，默认 4。GATK 源码补丁的这两个预算默认为 4 GiB，可通过 Python 同名下划线参数设置，最低均为 1 GiB。

**升级注意**　PairHMM、可选 fastp 和 BWA 源码构建器会绑定源码摘要。已使用过这些组件的用户请在新目录重建对应组件，正在运行的任务继续使用原有构建和代码。

构建目录不能随意移动。若工具路径、源码、共享库或环境包记录变化，请将新构建放在新的私有目录中，再给新任务传入对应路径。旧样本续跑需保留原目录和输入绑定。
