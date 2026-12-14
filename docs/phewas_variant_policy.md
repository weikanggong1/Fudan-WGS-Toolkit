# 多表型分析的分区域筛选和位点质控

## 选择变异类型

调用 `run_phewas` 或 `build_configuration` 时传入 `gene_variant_type="phewas"`，同一批次内的分析按区域选取变异。原有的 `SNV`、`Indel` 和 `variant` 选项继续采用统一策略，默认值为 `SNV`。

| 任务 | 变异类型 | 权重或阈值 |
|---|---|---|
| 7 类编码区集合，含 PTV | SNV 和 indel | 使用功能注释判定类别，统计权重为 Beta(1,25) 和 Beta(1,1)，关闭额外 PHRED 通道 |
| 7 类非编码集合及 ncRNA | SNV | 保留缓存清单中的注释权重以及两组 Beta 权重 |
| 单点 | SNV 和 indel | 继续使用独立的 `single_mac_cutoff`，默认 20 |

编码区设置参考[作者 RAP 含 PTV 分支](https://github.com/li-lab-genetics/STAARpipelinePheWAS-rap-batch/blob/main/resources/home/dnanexus/staarpipelinePheWAS.R#L321-L325)。单点门槛参考[作者 R 函数](https://github.com/li-lab-genetics/STAARpipelinePheWAS/blob/7a2c49617b3791c35a20504e260c038c02a4c643/R/Individual_Analysis_PheWAS.R#L35-L37)。使用相同类别及权重时，样本、表型定义、协变量、上游质控和零模型仍会影响结果。

## 检查分析计划

```python
from fudan_wgs_toolkit.phewas_run import build_configuration

configuration = build_configuration(
    cache_directory="example/cache",  # 已完成的 schema 1 缓存目录
    chromosomes=[21],   # 仅选择示例染色体
    analyses=("coding", "noncoding", "ncrna", "individual"),
    gene_variant_type="phewas",
    single_mac_cutoff=20,
    long_mask_method="full",  # 大集合使用完整特征值谱
)
print(configuration["analysis_options"]["variant_type"])
```

函数返回含各染色体任务、输入位置和分析选项的字典，不拟合模型。正式调用时在 `run_phewas` 中使用相同选项。分析方案发生变化后应使用新的输出目录，避免接续不同筛选条件下的旧任务。

## 可选的额外排除列表

对 schema 1 的 `cache_dataset.json`，可在任一染色体记录中增加 `excluded_variant_rows` 对象。未提供时只使用缓存原有的质控规则。额外排除列表对单点和所有基因集合同时生效，不能恢复原来未通过 QC 的记录。

| 字段 | 格式和用途 |
|---|---|
| `file` | 相对缓存目录的 NPY 文件路径。文件含一维小端 int64 数组，按升序存放不重复、从 0 起算的染色体物理行号，不是基因组坐标 |
| `sha256` | NPY 文件的 64 位十六进制 SHA-256 摘要 |
| `genotype_manifest_sha256` | 该染色体基因型目录中 `manifest.json` 的 SHA-256 摘要，防止套用另一份变异顺序 |

```python
import hashlib
from pathlib import Path
import numpy as np

def exclusion_record(cache_root, chromosome_entry, failed_rows):
    """为已有的染色体清单记录生成排除信息，调用方指定未通过质控的行。"""
    root = Path(cache_root)
    manifest = root / chromosome_entry["container_directory"] / "manifest.json"
    row_file = root / f"excluded_{chromosome_entry['name']}.npy"
    rows = np.unique(np.asarray(failed_rows, dtype="<i8"))
    np.save(row_file, rows, allow_pickle=False)
    return dict(file=row_file.name,
                sha256=hashlib.sha256(row_file.read_bytes()).hexdigest(),
                genotype_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
```

将返回对象加入分析用清单的对应染色体记录，保留源清单。排除列表由调用方依据选定队列与质控规则生成，调整队列时应重新计算。在批量运行时，程序将摘要写入分析计划，用于校验续跑条件及区分注释缓存。输出表沿用已有格式，集合内的变异数和累计 MAC 反映最终入选成员。
