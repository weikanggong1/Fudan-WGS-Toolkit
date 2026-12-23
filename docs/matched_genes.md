# 基因集合底层接口与多卡调度

若从 PLINK 缓存和表型 CSV 开始，请使用 [run_fast_wgs](association.md)。该页给出命令行、结果表列、原版 R 对照及 chr21 计时和精度的适用范围。本页前半部分面向已经构造稀疏变异块和数值矩阵的调用者，底层接口仅提供 Python 调用。文末的多卡示例直接调用统一入口。

`fast_glm.matched.scan_genes` 在同一批样本上拟合独立的线性或逻辑回归，逐集合输出连续表型的 STAAR-O 或二分类表型的 STAAR-B 及其子检验。该接口不执行单点扫描，不使用 GRM。请先安装主包及 `threadpoolctl`。运行环境为 Linux、PyTorch、NumPy、SciPy 和支持 C++17 的 g++。二分类检验以及连续表型的大集合需要 CUDA 和支持目标 GPU 的 nvcc。基因集合输出不需要 PyArrow。

## Python 调用

以下函数接收从实际缓存提取的基因集合索引、协变量矩阵和已完成预处理的表型矩阵。调用前先用样本标识验证行顺序，再按表型需要的样本和协变量分组。每组分别计算等位基因频率，确定各集合包含的变异并生成设计矩阵。`covariates` 仅含协变量数据，函数会在首列添加截距。

```python
from pathlib import Path

import numpy as np
import torch
from fudan_wgs_toolkit.fast_glm.fast_io import publish_genes
from fudan_wgs_toolkit.fast_glm.matched import scan_genes


def run_group(block, covariates, phenotypes, output_directory, family):
    """将同一设计下的表型分批写到独立目录。"""
    design = np.column_stack([np.ones(block.n), covariates])
    with torch.cuda.device(0):
        for start in range(0, phenotypes.shape[1], 32):
            outcomes = np.asfortranarray(phenotypes[:, start:start+32], dtype=np.float64)
            model, merged, raw, stats = scan_genes(
                block, design, outcomes, family, threads=8, spa_batch=768,
                eigen_cpu_max=2048,
            )
            target = Path(output_directory) / f"batch_{start:04d}"
            target.mkdir(parents=True, exist_ok=False)
            publish_genes(target, block, model, merged, raw, skipped=stats["skipped_indices"])
            # 批内表型列号从零开始，加上 start 恢复原列号。
            print(start, len(stats["scaled_pairs"]), len(stats["repaired"]))
            del model, merged, raw
```

### 参数

- `block` 表示按集合顺序排列的变异块，字段见下表。不同集合可包含同一变异，各自保留一列。
- `X` 是形状为 `[N, P]` 的满秩协变量矩阵，第一列为全 1 截距，所有值须为有限数。
- `Y` 是形状为 `[N, T]` 的表型矩阵。请预先完成缺失值处理和需要的变换。每个二分类表型只含 0 和 1，且两类都存在。
- `family` 为 `continuous` 或 `binary`，每次调用只处理一种类型。
- `threads` 控制集合计算工作线程数，默认 8。每个计算进程使用当前 CUDA 设备。多卡运行时可在进程启动前分别设置 `CUDA_VISIBLE_DEVICES`。
- `model` 默认为空。若多个变异块共享相同行顺序、设计矩阵和表型，可先调用 `fast_engine.fit(X, Y, family)`，其中 X 和 Y 均须为 float64，再调用 `scan_genes(block, None, None, family, model=model)`。模型不含样本标识，调用方必须核对样本和表型顺序。
- `spa_batch` 是一次 SPA 最多处理的候选数，默认 768，范围为 1–8192。实际批量会随显存余量缩小。
- `eigen_cpu_max` 是连续表型优先在 CPU 做完整特征值分解的集合大小上限，默认 2048。较大集合在显存允许时使用 GPU，内存不足时应减小同时分析的表型批量。

- `gpu_burden` 默认为 True，二分类优先使用 CUDA 构建多权重负担。设为 False 保留 CPU 构建和 GPU 后续计算。
- `prefetch` 控制预先准备的负担面板数，默认 5，范围 1 至 8。面板较大时可减小此值。
- `on_mask` 默认为 `None`，接收受保护集合的状态变化，见下文超时保护。
- `progress` 默认 None。传入线程安全的回调可获取每次完成的集合数增量。

### 变异块字段

| 字段 | 格式和含义 |
|---|---|
| `n`、`m` | 样本数 N 和所有集合合计列数 M |
| `ptr` | 连续 int64 数组，长 M+1，从 0 开始的 CSC 列偏移 |
| `idx` | 连续 int32 数组，逐列严格递增的零起始样本下标 |
| `state` | 连续 uint8 数组，与 idx 同长。1、2 为次要等位基因剂量，3 为缺失，未存储项为 0 |
| `maf` | 连续 float64 数组，长 M，按所在样本组计算，要求 0 < MAF < 0.01。缺失剂量按 2 × MAF 填补 |
| `jobs` | 按列区间排列的字典列表。每项含 `id`、`kind`、`gene_name`、`category`、`start`、`stop`、`m`。区间左闭右开，相邻且覆盖全部列，每项至少两列 |
| `anno`、`annotation_names` | 可选的 `[M, A]` 非负 PHRED 数组和对应 A 个唯一名称。编码区 `coding` 只使用两组基础权重，`noncoding` 和 `ncrna` 额外使用注释权重。两字段均省略时只用基础权重 |
| `chromosome` | 写表时使用的染色体编号，可转换为整数 |

### 返回值与数值处理

- `model` 给出当前批次的零模型，含残差、样本数、表型数和各列的拟合摘要。
- `merged` 依次包含形状为 `[集合数, T, 检验数]` 的 P 值、列名、配对的破坏性错义变异子检验和配对数。连续表型有 14 列，二分类有 5 列。各自最后一列为主检验。
- `raw` 按集合保存原始子检验。每个数组有 T 行，连续表型依次为 SKAT、Burden、ACAT-V，二分类只有 Burden。每种方法先列 Beta(1,25)，再列 Beta(1,1)，每组从无注释检验开始，后接各注释列。
- `stats` 包含计时和诊断信息。`scaled_pairs` 记录重标度的零起始集合和表型下标，`repaired` 记录补算成功的零起始集合、权重通道和表型下标。无法求解的 SPA 会引发异常。
- `publish_genes` 在已有目录内写出 `genes.csv.gz`，每行一个批内表型与集合，含集合标识、染色体、变异数、插补后的 cMAC、主检验和子检验。无对应注释的字段留空。

同一设计下的连续表型共享投影协方差和各权重的完整特征值。若某个表型在某个集合中至少有一组权重的全部特征值低于绝对阈值 10⁻⁸，将 SKAT 统计量和零模型方差乘以相同因子，通常使残差方差为 1。若未乘方差的谱仍低于阈值，则按该谱缩放。其余检验保留原单位。二分类仅对常规 P < 0.05 的候选运行 SPA，保留已收敛的一侧，只对失败的尾概率使用自适应括区求解。以上计算保留双精度。

本机编译缓存默认为 `~/.cache/fudan-wgs-fast`，可用 `WGS_FAST_CACHE` 指向当前用户可写的独立目录。SPA 可另设 `WGS_SPA_CACHE`。同一 GPU 类型和源码可复用已编译的文件。算法参考 [STAAR](https://github.com/li-lab-genetics/STAAR) 与 [STAARpipeline](https://github.com/li-lab-genetics/STAARpipeline)。

## 双流并行、进度与分块

`GenePipeline` 在一张 GPU 上为连续和二分类表型各保留一条 CUDA 流。每条流重复使用当前批的模型矩阵。GPU 做稀疏负担构建、矩阵乘法、SPA、大集合特征值分解和大谱的 SKAT 二分。CPU 对多数小集合做稀疏协方差和特征值分解。两个写线程与后续计算重叠。计分、概率和特征值相关运算保留 FP64。

```python
from pathlib import Path

from fudan_wgs_toolkit.fast_glm.fast_io import publish_genes
from fudan_wgs_toolkit.fast_glm.gene_stream import GenePipeline, gene_chunks


def scan_both(block, continuous_model, binary_model, output):
    # 两个已拟合模型与 block 的样本顺序必须完全相同。
    parts = list(gene_chunks(block, target=256))

    def write(key, subset, model, merged, raw, stats):
        family, index = key
        out = Path(output) / family / f"part_{index:04d}"
        out.mkdir(parents=True, exist_ok=False)
        counts = publish_genes(out, subset, model, merged, raw, skipped=stats["skipped_indices"])
        print(f"{family} 第 {index} 块写出 {counts['omnibus']} 个主检验", flush=True)

    with GenePipeline(device=0, continuous_threads=8, binary_threads=3) as pipeline:
        for family, fitted in [("continuous", continuous_model), ("binary", binary_model)]:
            work = [((family, index), part) for index, part in enumerate(parts)]
            pipeline.submit(family, [(lambda m=fitted: m, work)], write)
```

- `gene_chunks(block, target)` 生成共享输入数组的分块视图。`target` 是期望集合数，默认 256。同一区域和基因的类别在同一块内完成，避免错义变异和破坏性错义变异在合并时分离。分块可以略超目标。
- `GenePipeline` 的 `device` 为当前可见 GPU 的零起始序号。`continuous_threads`、`binary_threads` 分别是两组工作线程数，默认 8、3。`spa_batch`、`eigen_cpu_max`、`gpu_burden`、`prefetch` 与 `scan_genes` 相同。
- `submit(family, batches, write, progress=None, on_mask=None)` 接收一个表型家族和多个批次。每批为零参数模型加载函数与一组 `(key, block)`，返回可等待的 Future。键由调用者指定，需唯一标识任务。加载函数应返回本批的 `fast_engine.fit` 结果。在流水线退出前不要修改任何输入。
- `write(key, block, model, merged, raw, stats)` 负责保存一块。退出上下文时会等待全部写出，工作线程或写线程出错会抛出异常。示例写入新目录。需要断点续跑时，调用者应在发布后保存校验和、输入绑定和完成标记，重新提交前逐块核验。
- `progress(key, count)` 接收这次新完成的集合数。计数可以从多个线程并发到达，累计计数时需加锁。使用单批接口 `scan_genes` 时，回调只接收增量 `count`。
- `GeneScanner(model, threads=8, ...)` 用于一组已拟合模型的串行分块。进入上下文后调用 `scan(block, progress=None, on_mask=None)` 返回 `merged, raw, stats`。在外层将 BLAS 线程数设为 1 以避免嵌套并行。

### 后端和精度

`native_evd.backend()` 报告已检测的 LP64 OpenBLAS 接口。支持时直接调用 SciPy 所链接的 LAPACKE 接口，在求解期间释放 Python 解释器锁。无法确认兼容性时回到 SciPy。环境变量 `WGS_EVD_HELPERS` 控制多权重 CPU 大集合的额外线程数，设为 0 可关闭。GPU SKAT 只在参考模式的大谱上加速二分，边界值和不确定的浮点比较使用原求解器复算。每个二分类负担按原始变异列顺序在 GPU 汇总，避免原子加法改变顺序。

`stats` 中的 `gpu_gram`、`gpu_masks` 和 `gpu_burden_masks` 分别记录 GPU 协方差、GPU 特征值分解及 GPU 负担构建的集合数。`tail_audit` 中的 `gpu_skat` 计数单位为表型与权重通道的组合，`gpu_skat_retry` 为回到原始算法的组合数。因检验类型不同，未执行的步骤可以没有相应字段。

### 特征值不收敛时如何处理

连续表型分析先按原策略计算完整的双精度特征值。GPU 批量求解不收敛时，程序逐个权重重新求解。单个矩阵仍不收敛或得到非有限特征值时，程序把这个加权矩阵原样交给 CPU 的 LAPACK EVR 驱动，使用相同的下三角和全部特征值。CPU 首次求解失败时也会用原始数据重建矩阵并换用 EVR。该流程不加扰动，不截断矩阵的秩。

- `GenePipeline`、`GeneScanner` 和 `scan_genes` 都接受 `skip_unconverged`。默认值为 `False`，重试失败会抛出 `EigenConvergenceError`。设为 `True` 后，仅在有限矩阵重试仍失败时将对应集合和当前表型批次的检验值标为缺失。若破坏性错义集合失败，依赖它的合并错义检验也会标为缺失。输入异常、显存不足和其他运行错误会继续抛出。
- `stats["unconverged"]` 记录连续表型中重试失败的集合下标。`stats["skipped_indices"]` 还包括受影响的合并检验，下标从当前分块的 0 开始。返回的概率数组以 NaN 表示这些行。`stats["tail_audit"]` 中的 `gpu_evd_split`、`gpu_evd_fallback` 和 `cpu_evd_retry` 分别记录 GPU 批次拆分、GPU 回退成功和 CPU 重试成功的次数。没有触发的计数可省略。
- 写出时传入 `publish_genes(..., skipped=stats["skipped_indices"])`。CSV 保留原来的行顺序，缺失的概率写为 `NA`。返回的 `genes` 是集合总数，`omnibus` 是有效主检验数，`skipped_omnibus` 是跳过的主检验数，未跳过时该字段可省略。汇总显著性或计算相关系数时需剔除缺失值。

### 给超大集合设置时限

统一入口 `run_fast_wgs` 默认在 20,000 个变异起启用 900 秒时限并设置 `skip_unconverged=True`。直接调用本页底层函数时，这两个保护选项需显式开启。

在 Linux 上，`scan_genes`、`GeneScanner` 和 `GenePipeline` 可以对单个集合设置时限。默认关闭。只要为 `mask_timeout_s` 传入正数，程序就会将达到门槛的集合交给单独的进程处理。每个集合、每个表型批次独立计时。连续表型与二分类表型都支持该设置。

- `timeout_min_variants` 为触发保护的最少变异数，默认 20000，须为至少 2 的整数。变异数等于门槛时也启用保护。
- `mask_timeout_s` 为秒数，默认 `None`。计时包含单集合输入暂存、子进程启动、计算和设备同步。等待同一管线的另一个受保护集合结束时不计时。暂存期间使用匿名文件，需给内存或 `TMPDIR` 预留一个模型批次和单个稀疏集合的空间。暂存和进程回收可能有少量额外耗时。
- `scan_genes(..., on_mask=callback)` 和 `scanner.scan(..., on_mask=callback)` 调用 `callback(event)`。`pipeline.submit(..., on_mask=callback)` 调用 `callback(key, event)`，其中 `key` 是提交该分块的标识。事件包含块内下标 `index`、变异数 `variants`、时限 `timeout_s` 和状态 `status`。开始状态为 `started`，结束状态为 `completed`、`timeout` 或 `unconverged`，结束时另附 `elapsed_s`。
- 超时后终止对应进程组并回收进程。该集合在当前批次中的概率保留原始行号并记为缺失。依赖它的合并检验同样缺失。其他集合继续运行。子进程发生其他错误时仍向调用者报错。
- 有受保护集合时，`stats["guarded_masks"]` 记录结束事件，`stats["timed_out"]` 只记录直接超时的下标。`stats["skipped_indices"]` 包含所有应排除的集合。统计复现率、显著结果及相关系数时，排除缺失概率。

下例的 `block` 为已筛选的集合输入，`X` 是含截距的样本 × 协变量矩阵，`Y` 是相同样本顺序的连续表型矩阵。`target` 为本次结果的新目录。时限取 15 分钟。

```python
import json
from pathlib import Path
from fudan_wgs_toolkit.fast_glm.matched import scan_genes
from fudan_wgs_toolkit.fast_glm.fast_io import publish_genes

target = Path("guarded_results")
target.mkdir(exist_ok=False)
model, merged, raw, stats = scan_genes(
    block, X, Y, "continuous", timeout_min_variants=20000, mask_timeout_s=900,
    on_mask=lambda event: print(event, flush=True),
)
counts = publish_genes(target, block, model, merged, raw, skipped=stats["skipped_indices"])
(target / "guarded_masks.json").write_text(
    json.dumps(stats.get("guarded_masks", []), allow_nan=False), encoding="utf-8"
)
print(counts["omnibus"], counts.get("skipped_omnibus", 0))
```

## 按染色体分配 GPU

若每条染色体有独立的输入和输出，可用 `dispatch_chromosomes` 将染色体依次分配给空闲的工作进程。每张卡同时运行一条染色体，进程内部使用 `cuda:0`。以下示例假定缓存含 22 条常染色体，连续和二分类表分别包含要分析的全部表型。请按实际可用染色体、GPU 和 CPU 数量调整。每个工作进程独占输出根目录，单独校验完成块。

将工作进程保存为 `my_gene_worker.py`。

```python
from pathlib import Path
import sys
from fudan_wgs_toolkit import run_fast_wgs

chromosome = int(sys.argv[1])
summary = run_fast_wgs(
    prepared_directory="/data/prepared",
    covariate_csv="/data/covariates.csv",
    continuous_csv="/data/continuous.csv",
    binary_csv="/data/binary.csv",
    output_directory=Path("/data/by_chromosome") / f"task_{chromosome:02d}",
    chromosome=chromosome,
    analysis="gene",
    device=0,
    threads=8,
    resume=True,
)
print(summary["chromosomes"][str(chromosome)]["families"], flush=True)
```

在相同目录将调度程序保存为 `run_queue.py`。

```python
import sys
from fudan_wgs_toolkit.fast_glm.gene_pool import dispatch_chromosomes

# 调度器将一个染色体编号追加到工作进程命令，按 GPU 空闲顺序分配任务。
exit_codes = dispatch_chromosomes(
    command=[sys.executable, "my_gene_worker.py"],
    chromosomes=range(1, 23),
    devices=[0, 1, 2],
    log_directory="logs",
    continue_on_error=True,
)
print(exit_codes)
```

在两个脚本所在目录运行。多个进程会同时读缓存，请为每个进程预留内存与临时磁盘空间。

```bash
python run_queue.py
```

- `command` 为程序名和固定参数组成的列表。调度器在末尾追加十进制染色体编号，直接启动子进程。工作脚本应在结果校验成功后以 0 退出。
- `chromosomes` 为按计划启动顺序排列的常染色体编号，范围 1 至 22，不能重复。
- `devices` 为互不重复的 GPU 编号或 UUID 列表。每个子进程只看到分到的 GPU。
- `log_directory` 为日志目录，标准输出和错误追加到各自的 `chrNN.log`。可选的 `on_event(event, device, chrom, code)` 接收启动和结束通知。启动时退出码为 `None`。

- `continue_on_error` 默认值为 `False`，任一工作进程返回非零退出码后停止分配新任务。设为 `True` 时，空闲的 GPU 会继续运行其余染色体。两种模式都会等待正在执行的任务结束，并在有失败时以 `RuntimeError` 汇总失败的染色体及退出码。中断信号仍会终止子进程。

全部成功时返回染色体编号到退出码的字典。示例设定 `resume=True`，可用相同参数再次运行队列来验证原目录并补算缺失块。调度器仅检查进程退出码，仍需在每个任务的 `complete.json` 中核对 `skipped`。
