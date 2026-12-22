# CUDA Smith–Waterman for HaplotypeCaller

此组件为 GATK 4.2.0.0 提供独立实现的 `SWAlignerNativeBinding`。项目类 `com.intel.gkl.smithwaterman.IntelSmithWaterman` 仅用于适配 GATK 的二进制接口。启用时，GATK 的原生接口把比对交给本项目 CUDA 库。原 GATK 保留精确子串匹配、单倍型组装、后续打分和变异输出。包内不包含原软件、GKL 源码或参考样本。

## 接入方式

```python
from fudan_wgs_toolkit._preprocessing_call_cuda.build import (
    build_call_cuda, verify_assets, jvm_args, read_stats,
)

assets = build_call_cuda(
    build_dir="/work/sw-build",
    conda_prefix="/opt/gatk-env",
    gatk_jar="/opt/gatk-env/share/gatk4-4.2.0.0-1/gatk-package-4.2.0.0-local.jar",
    cuda_toolkit_prefix="/opt/cuda-env",
)
properties = jvm_args(verify_assets(assets), "/work/sample/hc-sw.jsonl")
```

`conda_prefix` 提供 JDK 8 和 JNI 头文件，`cuda_toolkit_prefix` 提供 nvcc 与 libcudart，省略时使用同一前缀。构建目录和软件前缀分开。编译目标包含 sm80、sm86、sm90 和 compute90 PTX。再次调用将核验源文件、产物以及 JAR 的 SHA-256。调用方可选择命令行预编译。

```bash
python -m fudan_wgs_toolkit._preprocessing_call_cuda.build \
  --build-dir /work/sw-build --conda-prefix /opt/gatk-env \
  --cuda-toolkit-prefix /opt/cuda-env \
  --gatk-jar /opt/gatk-env/share/gatk4-4.2.0.0-1/gatk-package-4.2.0.0-local.jar
```

将 `assets["classes"]` 放在原始 GATK JAR 前面，将 `properties` 置于 JVM 参数列表，调用 `org.broadinstitute.hellbender.Main HaplotypeCaller`，并指定 `--smith-waterman AVX_ENABLED`。这个枚举是 GATK 4.2 的原生类选择器。用 `CUDA_VISIBLE_DEVICES` 指定一张已授权物理 GPU 的完整 UUID，格式为 `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`，每个 x 表示一位十六进制数。JNI 要求仅有一个可见设备，并核对 CUDA 设备属性返回的物理 UUID。每个 JVM 使用独立的新 JSONL 文件。类的 `close()` 每个实例写入一次统计，JVM 成功退出后调用 `read_stats(stats_file)` 校验。

- `calls` 记录进入原生接口的比对总数。GATK 对 SOFTCLIP 与 IGNORE 的原始精确子串匹配可直接给出答案，这些请求不进入适配器。
- `gpu_calls` 和 `gpu_cells` 记录成功返回的 GPU 比对数和实际打分的矩阵单元数。仅加载类或初始化 CUDA 不计入。
- `cpu_fallback_calls` 记录超出内核定义域后由原版 Java 引擎处理的请求数。参考序列限 1–8192 个碱基，备选序列限 1–1024。极端打分参数触发 int32 保护时也走原 Java 路径。CUDA 错误将中止当前调用。
- `instances` 表示关闭后交付记录的适配器实例数。每个实例必须满足 `calls == gpu_calls + cpu_fallback_calls`。
- `gpu_uuid` 是设备返回的完整物理 UUID。所有实例必须在同一设备上运行。调用方还需与任务分配记录核对。
- `device_workspace_bytes` 是本 JVM 内 SW 输入序列、回溯矩阵及路径三个设备缓冲区的峰值字节数。JVM 同时只允许一个 SW 实例打开，多个串行实例取最大值。固定缓冲占 46,096 字节，回溯矩阵按需增长，合计最多 18,920,464 字节。每个 JVM 为 SW 预留 19 MiB，PairHMM 另行计量。此数值不含页锁定主机内存、CUDA 驱动和上下文开销。

## Java 与 JNI 一致性检查

本地 RTX 3060 使用预处理锁文件中的 GATK 4.2.0.0、OpenJDK 8u472、nvcc 12.4.131 和 CUDA Runtime 12.4.127。合成序列覆盖四种末端处理策略。在 4,000 次请求中，3,970 次进入 CUDA，4 次因长度超限由 Java 回退，26 次由 GATK 直接完成精确子串匹配。与原版 Java 对照，CIGAR 和起点偏移全部相同。另测最大矩阵 8192 × 1024 及两个维度分别越界的情况，结果一致。并发第二实例被拒绝，关闭后可再次打开。

在含 4,587 条 150 bp 合成读段的 14 kb 区间，仅切换 HaplotypeCaller 的 SW 实现。原版 Java 和本组件产生的 119 条 GVCF 数据行逐字节相同，经原版 GenotypeGVCFs 得到的 22 条 VCF 数据行也全部相同。该 JVM 创建 1 个 SW 实例，107 次原生比对均由 CUDA 完成，峰值为 570,384 字节。此项测试验证调用链与小样本输出，未测完整人类基因组用时。

## 算法和来源

CUDA 一个线程块处理一对序列，按反对角线推进 int32 仿射空位递推。对角、水平、垂直按此顺序处理平分。空位延长与重新打开平分时延长。设备端完成端点选择和回溯，JNI 只返回反向编码的 CIGAR 游程及起点偏移。SOFTCLIP、INDEL、LEADING_INDEL、IGNORE 分别处理两端边界和 CIGAR。最大设备暂存约 18.1 MiB，按序列长度扩展。

公开接口和对照行为见 [GATK 调用参数](https://github.com/broadinstitute/gatk/blob/4.2.0.0/src/main/java/org/broadinstitute/hellbender/tools/walkers/haplotypecaller/AssemblyBasedCallerArgumentCollection.java)、[原生接口选择](https://github.com/broadinstitute/gatk/blob/4.2.0.0/src/main/java/org/broadinstitute/hellbender/utils/smithwaterman/SmithWatermanIntelAligner.java)、[外层匹配器](https://github.com/broadinstitute/gatk/blob/4.2.0.0/src/main/java/org/broadinstitute/hellbender/utils/smithwaterman/SWNativeAlignerWrapper.java)、[Java 参考实现](https://github.com/broadinstitute/gatk/blob/4.2.0.0/src/main/java/org/broadinstitute/hellbender/utils/smithwaterman/SmithWatermanJavaAligner.java) 和 [GKL 接口](https://github.com/IntelLabs/GKL/blob/0.8.6/src/main/java/com/intel/gkl/smithwaterman/IntelSmithWaterman.java)。
