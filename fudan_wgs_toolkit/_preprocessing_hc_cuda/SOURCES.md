# HaplotypeCaller 的单样本 CUDA 扩展

本目录与原版 GATK 4.2.0.0 的 Java 类协作。运行方式、输入、限制、回退计数和实测见[单样本说明](../../docs/single_subj_preprocessing.md)。构建命令只处理源码，不读取样本。

## 构建输入

[GATK 固定提交](https://github.com/broadinstitute/gatk/tree/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender) 默认读取 8 个 Java 文件。构建时使用 `--ordered-pipeline` 会额外读取 `HaplotypeCaller.java`，共 9 个。各适配器的 `SOURCES` 给出相对路径及 SHA-256。路径相对于 `src/main/java`。默认在线读取该提交，也可在构建时提供离线源码目录。原版 jar 的 SHA-256 为 `63f0b0d7ed4ce61d8c61527f8af24a93ef7f16b355dff9334b37eff7a644f322`。参见 [GATK 4.2.0.0 许可](../_preprocessing_gatk_sourcepatch/LICENSE.GATK-4.2.0.0.txt)。

| 来源与入口 | 本目录变更 |
|---|---|
| [HaplotypeCaller](https://github.com/broadinstitute/gatk/blob/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/tools/walkers/haplotypecaller/HaplotypeCaller.java) | [ordered.py](ordered.py) 和 [FudanOrderedCalls.java](FudanOrderedCalls.java) 将区域遍历、检测和按原顺序写出分开调度。见[构建方式](../../docs/preprocessing_build.md)。 |
| [ReferenceConfidenceModel、HaplotypeCallerEngine](https://github.com/broadinstitute/gatk/tree/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/tools/walkers/haplotypecaller) | `pileup.py` 在 CPU 缓存按碱基质量分组的二倍体似然项和按完整 PL 三元组索引的活跃概率，使用原版后验函数。 |
| [ActivityProfile、BandPassActivityProfile](https://github.com/broadinstitute/gatk/tree/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/utils/activityprofile) | `activity/` 批量处理高斯传播、活跃阈值和连续状态长度。 |
| [ReadThreadingGraph、AbstractReadThreadingGraph](https://github.com/broadinstitute/gatk/tree/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/tools/walkers/haplotypecaller/readthreading) | `graph/` 并行判定 k-mer 重复和有向边等价关系。对哈希碰撞核对碱基，按原顺序更新节点和边。 |
| [GraphBasedKBestHaplotypeFinder](https://github.com/broadinstitute/gatk/blob/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/tools/walkers/haplotypecaller/graphs/GraphBasedKBestHaplotypeFinder.java) | `paths/` 在可完整枚举的图中并行生成序列、边路径和得分，回传后检查并列。 |
| [HaplotypeCallerGenotypingEngine](https://github.com/broadinstitute/gatk/blob/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/tools/walkers/haplotypecaller/HaplotypeCallerGenotypingEngine.java) | `genotype/` 合并同一个组装区内的候选，调用 CUDA 二倍体基因型似然计算，保留原版后续决策。 |

`build.py` 在临时目录完成替换与编译。构建结果包括 Java 类、`libhc.so` 和 `assets.json`。原 jar 保持不变。只有在样本入口传入 `hc_cuda_dir` 时，才将这个目录下的类放到 HaplotypeCaller 的类路径前端。`HcRuntime.java` 与 `runtime.cu` 管理运行开关、设备核验和计数。CUDA 编译关闭浮点乘加收缩，生成 SM 80、86、90 机器码和 compute_90 PTX。运行时按所选模块核对源文件、构建文件摘要和 GPU 记录。
