# HaplotypeCaller 预检与抽样核对

本目录只为工具锁定的 GATK 4.2.0.0 构建预检程序，以及供显式单卡多进程模式使用的抽样观察器。原版 jar 保持不变。输入、安装、调用示例和结果说明见[单样本预处理说明](../../docs/single_subj_preprocessing.md)。

- `HCMappedStartGuard.java` 和 `HCParallelGuard.java` 校验 BAM 顺序、压缩流与索引计数，按原版读段过滤器统计每个起点的深度。并行分块后先合并跨边界同起点记录。
- `hc_replay=True` 时，`replay.py` 按完整参考序列的字典顺序计算分组和预期随机轨迹。`Replay.java` 在每个进程开始前重放更早组的有界随机调用。仅本次 HC 子进程加载 `ReplayAgent.java` 和 `Watch.java`，记录实际调用和返回值的摘要，核对 JVM 随机状态。程序检查匹配后才合并。
- 观察器绑定当前版本的 Java 字节码结构。其他版本、非默认下采样设置、小区间及不同随机数调用链不在本模式支持范围。不要公开过滤起点表、抽样计划、命令行和凭据。

实现依据包括 GATK 的 [ReservoirDownsampler](https://github.com/broadinstitute/gatk/blob/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/utils/downsampling/ReservoirDownsampler.java)、[PositionalDownsampler](https://github.com/broadinstitute/gatk/blob/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/utils/downsampling/PositionalDownsampler.java)、[随机数工具](https://github.com/broadinstitute/gatk/blob/1f7fade2afbd706539eb983087907a0cb11ee734/src/main/java/org/broadinstitute/hellbender/utils/Utils.java) 和 [Java Random 约定](https://docs.oracle.com/javase/8/docs/api/java/util/Random.html)。源码清单仅绑定本工具构建所需的文件。
