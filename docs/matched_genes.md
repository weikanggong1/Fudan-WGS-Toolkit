# 多表型基因集合检验

`fast_glm.matched.scan_genes` 在同一批样本上拟合独立的线性或逻辑回归，逐集合输出连续表型的 STAAR-O 或二分类表型的 STAAR-B 及其子检验。该接口不执行单点扫描，不使用 GRM。请先安装主包及 `threadpoolctl`。运行环境为 Linux、PyTorch、NumPy、SciPy 和支持 C++17 的 g++。二分类检验以及连续表型的大集合需要 CUDA 和支持目标 GPU 的 nvcc。基因集合输出不需要 PyArrow。

## Python 调用

以下函数接收一个已通过质控的基因集合索引和同序的数值矩阵。调用前先用样本标识验证行顺序，再按表型需要的样本和协变量分组。不同样本组需要分别计算等位基因频率、集合成员及设计矩阵。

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
                eigen_cpu_max=4400,
            )
            target = Path(output_directory) / f"batch_{start:04d}"
            target.mkdir(parents=True, exist_ok=False)
            publish_genes(target, block, model, merged, raw)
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
- `spa_batch` 是一次 SPA 最多处理的候选数，默认 768。实际批量会随显存余量缩小。
- `eigen_cpu_max` 是连续表型优先在 CPU 做完整特征值分解的集合大小上限，默认 4400。较大集合在显存允许时使用 GPU，内存不足时应减小同时分析的表型批量。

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

## 按染色体分配 GPU

若每条染色体有独立的输入和输出，可用 `dispatch_chromosomes` 将染色体依次分配给空闲的工作进程。每张卡同时运行一条染色体，进程内部使用 `cuda:0`。同一染色体的多列表型由上面的 `scan_genes` 分批处理。

```python
import sys
from fudan_wgs_toolkit.fast_glm.gene_pool import dispatch_chromosomes

# 分析脚本由调用者提供。它接收一个染色体编号，读取该条染色体的索引并调用 run_group。
# 命令等价于在相应的 CUDA_VISIBLE_DEVICES 下调用 python my_gene_worker.py 1 等。
exit_codes = dispatch_chromosomes(
    command=[sys.executable, "my_gene_worker.py"],
    chromosomes=range(1, 23),
    devices=[0, 1, 2],
    log_directory="logs",
)
```

- `command` 为程序名和固定参数组成的列表。调度器在末尾追加十进制染色体编号，直接启动子进程。工作脚本应在结果校验成功后以 0 退出。
- `chromosomes` 为按计划启动顺序排列的常染色体编号，范围 1 至 22，不能重复。
- `devices` 为互不重复的 GPU 编号或 UUID 列表。每个子进程只看到分到的 GPU。
- `log_directory` 为日志目录，标准输出和错误追加到各自的 `chrNN.log`。可选的 `on_event(event, device, chrom, code)` 接收启动和结束通知。启动时退出码为 `None`。

成功时函数返回染色体编号到退出码的字典。如果子进程退出码非零，调度器暂停分配新染色体，等待其他在运行的染色体结束后抛出异常。续跑时由调用者校验已完成的输出，只将待处理的染色体传给调度器。
