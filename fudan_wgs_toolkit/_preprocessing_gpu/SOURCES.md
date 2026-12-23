# PairHMM source and scientific contracts

此目录自行实现三状态 PairHMM，没有复制发布 GATK/GKL 源码。官方固定版本：

|契约|固定源码|Git blob SHA|
|---|---|---|
|调用顺序与读段优先排列|[GATK VectorLoglessPairHMM.java](https://github.com/broadinstitute/gatk/blob/4.2.0.0/src/main/java/org/broadinstitute/hellbender/utils/pairhmm/VectorLoglessPairHMM.java)|9d6617800cf359c09dbb561867af08c7e205465a|
|固定依赖|[GATK build.gradle](https://github.com/broadinstitute/gatk/blob/4.2.0.0/build.gradle)|274334652d54f4455c41831039982779cd71b6ca|
|原生接口生命周期|[PairHMMNativeBinding.java](https://github.com/broadinstitute/gatk-native-bindings/blob/1.0.0/src/main/java/org/broadinstitute/gatk/nativebindings/pairhmm/PairHMMNativeBinding.java)|8925a3df4d65ed74cc6ffcb1855a1397a537032d|
|质量表与初始常数|[GKL Context.h](https://github.com/IntelLabs/GKL/blob/0.8.6/src/main/native/pairhmm/Context.h)|317ad1138936c89581b53c8f9f39e8946d3c97b5|
|递推、N、三态校正与求和|[GKL avx-pairhmm-template.h](https://github.com/IntelLabs/GKL/blob/0.8.6/src/main/native/pairhmm/avx-pairhmm-template.h)|a46fe9d5ed7e58f74854dbf1da1f54d94f3b852a|
|输出 log10 与双精度重算|[GKL IntelPairHmm.cc](https://github.com/IntelLabs/GKL/blob/0.8.6/src/main/native/pairhmm/IntelPairHmm.cc)|039713f29952a1203d2a613ed66c47d0687879b7|
|低概率阈值|[GKL pairhmm_common.h](https://github.com/IntelLabs/GKL/blob/0.8.6/src/main/native/pairhmm/pairhmm_common.h)|f996c3c3ef851d8c5db265461da29b1479ab6b6b|

GATK 4.2.0.0 依赖 GKL 0.8.6 与 gatk-native-bindings 1.0.0。
质量使用原始 Phred 值并按 `&127` 查询。N 视为匹配；不匹配排放概率除以3。
match-to-match 概率使用独立 float/double Jacobian 查表，步长1e-4、容差8。
FP32 初值 `2^120 / haplotype_length`，double 初值 `2^1020 / haplotype_length`。
最终对最后一行 M 与 insertion 状态分别求和，去掉初始常数的 log10。
缩放后的 FP32 概率低于 `1e-28f` 时，按 GKL 规则以双精度重算并计数。一个子批次内有至少 4 对需要重算且合计达到 65,536 个矩阵单元时，可复用设备上的输入，通过单独的 CUDA FP64 波前重算。CPU 和 GPU 使用相同的双精度查表、递推式、末行累加顺序和主机端对数函数。组合数量或矩阵单元较少、设备不支持内存映射或双精度工作区超出预算时，沿用 CPU 双精度重算。CUDA 运行错误直接报错。入口仍拒绝全批次强制双精度请求。

JNI 根据本批数据的实际长度，把每条读段的碱基和四个质量数组、每条单倍型的碱基直接写入上下文复用的输入缓冲区。长度和原始输入字节数在 Java 与 JNI 各核对一次。每批只上传一份包含元数据的输入。支持统一寻址和映射主机内存的设备可把每对的末行结果直接写入映射区，主机在流同步后读取。映射区最多占用 1 MiB 页锁定主机内存。设备输入和重算工作区共用一次分配，保留在同一上下文中供后续批次复用。

`gpu_pairs` 与 `gpu_dp_cells` 统计初次计算的读段和单倍型组合数、逻辑矩阵单元数。双精度重算按位置分别计入 `gpu_double_fallback_pairs` 和 `cpu_double_fallback_pairs`。两者之和不超过初次组合数。`gpu_kernel_launches` 包括双精度内核。`d2h_bytes` 计量回传的有效数据字节，包含映射内存写入，等于初次组合数乘 4 加上 GPU 双精度重算组合数乘 8。没有候选组合且适配器正常关闭的上下文记录为 `idle_contexts`，不会增加 GPU 工作计数。

构建阶段核对原版与适配器的 Java 类路径、动态库实现标识。指定 GPU 时，额外核对设备上下文初始化与初始计数器。实际工作量来自运行收据，精度见[真实样本对照](../../docs/single_sample_benchmark.md)。

参考：McKenna et al. Genome Research 20:1297–1303 (2010), doi:10.1101/gr.107524.110；
DePristo et al. Nature Genetics 43:491–498 (2011), doi:10.1038/ng.806。

波前递推使用 FP32，关闭乘加收缩，并在首次读取共享内存前同步所有线程。计算需要保持与原始单精度算法相同的舍入顺序，因此不使用 TF32。原始 GKL 由外部 Conda 环境提供。
