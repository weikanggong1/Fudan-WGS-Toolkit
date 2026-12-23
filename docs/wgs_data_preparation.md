# 从 PLINK 生成 WGS 分析缓存

[首页](../README.md) · [单样本预处理](single_subj_preprocessing.md) · **队列数据准备** · [多表型分析](association.md)

`prepare_WGS_data` 在 CPU 上把 PLINK 1 二进制文件转换为 [`run_fast_wgs`](association.md) 可重复读取的缓存。输入可以是一套合并文件，也可以是分染色体文件。**全程无需 GDS。** 同一份基因型可以用于多批表型。表型、协变量和依赖于分析样本的频率都不写入这个目录。

| 下一步 | 准备参数 | 除 BED/BIM/FAM 外需要什么 |
|---|---|---|
| 基因集合 `analysis="gene"` 或同时做单点 `"both"` | `gene_based=True`，默认 | 位点注释、QC 信息、编码基因和 ncRNA 名录、promoter 区间 |
| 只做单点 `analysis="single"` | `gene_based=False` | 已质控的数据可以显式声明 REF 来源和 `PASS`，也可提供注释清单 |
| 已有完整缓存 | 跳过准备 | 把含 `dataset.json` 和 `COMPLETE` 的根目录交给分析函数 |

```mermaid
flowchart TD
    A["BED / BIM / FAM"] --> B["校验行列、染色体分段和样本身份"]
    B --> C["按染色体选人、选变异"]
    X["注释、基因名录、调控区间"] --> D["核对位点、确定 REF / ALT 和 QC"]
    Y["仅单点可显式提供 REF 与 QC"] --> D
    C --> D
    D --> E["核对所有染色体后按帧解码和压缩"]
    E --> F["回读校验计数，提交染色体缓存"]
    F --> G["汇总样本并集和文件摘要，发布根清单"]
    G --> H["run_fast_wgs"]
```

## 1. 输入文件和样本

使用根目录的 [environment.yml](../environment.yml) 环境。示例中 `/data/plink` 只放要分析的源文件，`/data/annotations` 放注释清单，`/data/prepared` 用作新输出。参考表和位点注释由你的项目提供。

```text
/data/
├── plink/
│   ├── chr21.bed   chr21.bim   chr21.fam
│   └── chr22.bed   chr22.bim   chr22.fam
├── annotations/annotations.json
├── favor/
│   ├── chr21.csv.gz
│   └── chr22.csv.gz
└── references/
    ├── genes.csv
    ├── ncrna.csv
    └── promoter_intervals.tsv
```

对于一个前缀，设 FAM 有 `N` 人，BIM 有 `M` 个变异。三份文件都无表头，BED 文件应为 `3 + M × ceil(N / 4)` 字节。目录模式只查找该目录下直接包含的 `*.bed`，每个 BED 必须有同前缀的 BIM 和 FAM。

支持目录中的多个 PLINK 前缀，也支持一套合并的多染色体文件。每条常染色体只出现于一个前缀，同一染色体在合并 BIM 中须为连续的一段。程序按原始 BIM 行定位 BED 字节区间，无需拆分文件。分析支持 1 到 22 号常染色体。混合文件还含其他染色体时，用 `chromosomes` 指定需要的常染色体。

| 文件 | 格式和含义 |
| --- | --- |
| `.bed` | 文件头 `6c 1b 01`，每个变异占 `ceil(样本数/4)` 字节。每个样本的两位编码依次为 `00` A1/A1、`01` 缺失、`10` A1/A2、`11` A2/A2。尾部空余高位须为零 |
| `.bim` | 六列，染色体、变异 ID、遗传距离、1-based 坐标、A1、A2。每条染色体按位置非降序排列，要求明确、不同的两个等位基因。允许同位置不同变异，重复位点和等位基因组合会报错 |
| `.fam` | 六列，FID、IID、父亲 ID、母亲 ID、性别、原始表型。程序只用前两列，顺序须与 BED 完全一致。FID 和 IID 按字符串保留前导零，均须非空且不能含空白或控制字符，每对在同一 FAM 内唯一 |

参见 [PLINK 文件说明](https://www.cog-genomics.org/plink/1.9/formats#bed)。BED 只表示二倍体硬调用或完整缺失，无法复原相位、半缺失等位基因或 VCF 的其他字段。

### 如何处理染色体间样本不一致

**分染色体 PLINK 可以有不同的样本量、成员和顺序。** 合并 BED 只有一个 FAM，所有染色体共享这批样本。默认按各自 FAM 顺序保存，不会为缺席的样本填充参考基因型。根目录按读取顺序建立 FID/IID 并集，每条染色体另存本地行号到并集行号的映射。表型与协变量可在分析时另行配对。

若提供 `sample_pairs`，每条染色体按指定顺序保留与 FAM 的交集。一条染色体完全没有入选样本，或指定样本在全部选定 FAM 中都不存在时会报错。CSV 表头为 `FID,IID`，每行对应一名入选者，两列须与 FAM 前两列的字符串完全一致。第 5 节给出了用实际缓存核对局部样本顺序的方法。

[单人预处理](single_subj_preprocessing.md)返回的 `plink_directory` 也可直接作为输入。该流程的 BIM ID 为 `CHR:POS:REF:ALT`，可选 `bim_variant_id` 逐行核验。单人结果适合检查转换。正式群体分析需要先统一变异轴，生成队列级的 PLINK 数据。多个独立单人的变异列表不能直接视作同一群体的完整基因型。

## 2. 准备基因分析所需的外部注释

准备使用与 PLINK 一致的参考基因组和等位基因表示。程序按染色体、坐标与等位基因精确连接，无自动链翻转、基因组版本转换或 indel 左对齐。默认从唯一匹配的注释记录确定 REF/ALT，允许 BIM 的 A1 与 A2 顺序互换。若指定 `bim_variant_id`，还会检查 ID 中的染色体、位置、REF、ALT 和 BIM 末两列是否一致。

### 位点表与字段

下面的清单生成器要求每个变异一行，含 4 个身份字段、7 个分类字段、11 个数值字段。使用原始 QC 时再提供 1 列。注释表可包含 BED 以外的记录，无需和 BIM 行数相等。不同染色体须共用同一套字段语义。

支持带表头的 CSV、TSV、相应的 gzip 文件、含 CSV/TSV 的 tar.gz 或 tgz、Parquet。各分片、归档成员与各染色体内的记录按坐标排序，额外的公共库位点不加入 BED。重复匹配或 SNV 缺少匹配时会报错。

示例工具按 [FAVOR Essential GRCh38](https://doi.org/10.7910/DVN/1VGTJI) 和 [STAARpipeline 教程的列选择](https://github.com/li-lab-genetics/STAARpipeline-Tutorial/blob/5340326e0506945e35bc9d4d3cb85d5e8d65cd92/FAVORannotator_csv/Annotate.R) 映射原始字段。清单中的 `annotation/...` 是内部字段路径。注意原始表中的 `genecode_` 拼写与接口语义名 `GENCODE` 不同。

| 语义名称 | 原始 FAVOR 列 | 意义 |
| --- | --- | --- |
| chromosome / position | `chromosome` / `position` | GRCh38 常染色体与 1-based 位置 |
| reference / alternate | `ref_vcf` / `alt_vcf` | 原始 REF 和单个 ALT，indel 保留锚定碱基 |
| GENCODE.Category | `genecode_comprehensive_category` | exonic、splicing、UTR、upstream、ncRNA 等区域分类 |
| GENCODE.Info | `genecode_comprehensive_info` | 原始基因归属字符串，保留原语法 |
| GENCODE.EXONIC.Category | `genecode_comprehensive_exonic_category` | missense、synonymous、stopgain、frameshift 等编码影响 |
| MetaSVM | `metasvm_pred` | disruptive missense 分类依据 |
| GeneHancer | `genehancer` | enhancer 与目标基因的关联 |
| CAGE / DHS | `cage_tc` / `rdhs` | promoter/enhancer 的调控区域标记 |
| CADD / LINSIGHT / FATHMM.XF | `cadd_phred` / `linsight` / `fathmm_xf` | 三类功能权重 |
| aPC.EpigeneticActive / Repressed / Transcription | `apc_epigenetics_active` / `apc_epigenetics_repressed` / `apc_epigenetics_transcription` | 三类表观遗传注释主成分 |
| aPC.Conservation | `apc_conservation_v2` | 固定版本的保守性注释主成分 |
| aPC.LocalDiversity | `apc_local_nucleotide_diversity_v3` | 固定版本的局部多样性注释主成分 |
| aPC.Mappability / TF / Protein | `apc_mappability` / `apc_transcription_factor` / `apc_protein_function_v3` | 可比对性、转录因子及蛋白功能注释主成分 |

七个文本字段用于构建 coding、noncoding 和 ncRNA 集合。十一列数值用于功能权重，分析时从 LocalDiversity 计算额外的互补列。请使用匹配版本的非负 PHRED 值。CADD 缺失按分析规则置零，参与非编码检验的其他权重须为有限数值。

`--qc-column` 指定原始位点表中的项目 QC 列，分析只保留标记为 `PASS` 的记录。如果 PLINK 已经过项目 QC，可用 `--default-qc PASS` 声明。该选项本身不执行 QC。若公共表仅覆盖 SNV，可显式启用 `--allow-missing-non-snv`，同时指定 `--reference-allele-source bim_variant_id --default-qc PASS`。无注释的非 SNV 保留基因型，标记 `annotation_available=False`，其分类为空、评分缺失，不能据此提供完整的 indel 基因集合。

### 参考表

| 输入 | 表头 | 含义 |
| --- | --- | --- |
| `gene_reference` | CSV，`hgnc_symbol,chromosome_name,start_position,end_position` | 编码基因、染色体、1-based 闭区间，生成 coding 和 noncoding 任务 |
| `ncrna_reference` | CSV，`chr,ncRNA` | 非编码 RNA 的染色体和名称 |
| `promoter_intervals` | TSV，`chromosome,start,end` | 按链方向确定的闭区间，允许原始 promoter 起点在第 1 个碱基之前 |

每条请求的染色体都需能生成基因任务和 promoter 文件。同类基因名称在一条染色体内应唯一。两份名录须与功能注释的基因命名一致。三份参考表也接受 gzip 压缩文件。已有这些表可直接生成清单。

若持有 [STAARpipeline 的基因参考](https://github.com/li-lab-genetics/STAARpipeline/tree/ed3e26f7fb4c5d70a765840d089e5863896ec081) 和 [TxDb 3.22.0](https://bioconductor.org/packages/release/data/annotation/html/TxDb.Hsapiens.UCSC.hg38.knownGene.html) 的本地原始归档，可从仓库根目录运行以下导出工具。工具校验本地归档的 SHA-256，默认版本与校验值见 [导出脚本](../examples/export_annotation_references.py)，不会下载或重新发布数据库。文件名可自行指定。

```bash
python -m pip install -e '.[annotations]'
python examples/export_annotation_references.py \
  --gene-reference-archive /data/downloads/sysdata.rda \
  --promoter-database /data/downloads/TxDb.Hsapiens.UCSC.hg38.knownGene_3.22.0.tar.gz \
  --output-directory /data/references
```

`--gene-reference-archive` 提供原始基因表，`--promoter-database` 接受 TxDb 源包或其独立 SQLite，`--output-directory` 为新的导出目录。自定义版本时应同时核对 `--gene-source-sha256`、`--promoter-source-sha256` 和 `--promoter-package-version`。

### 生成清单

在仓库根目录运行[生成器](../examples/write_annotation_manifest.py)。下例假定两条染色体所用 PLINK 已完成项目 QC。有逐位点 QC 列时可用 `--qc-column FILTER` 代替 `--default-qc PASS`，其中 `FILTER` 要改为实际列名。

```bash
python examples/write_annotation_manifest.py \
  --output-directory /data/annotations \
  --chromosome 21 22 \
  --variant-archive /data/favor/chr21.csv.gz /data/favor/chr22.csv.gz \
  --gene-csv /data/references/genes.csv \
  --ncrna-csv /data/references/ncrna.csv \
  --promoter-tsv /data/references/promoter_intervals.tsv \
  --default-qc PASS
```

`--chromosome` 和 `--variant-archive` 顺序一一对应，`--gene-csv`、`--ncrna-csv` 和 `--promoter-tsv` 为上面的三份参考。脚本在 `--output-directory` 生成 `annotations.json`，不会覆盖已有清单。

自备清单用 `format="raw-wgs-annotations-v1"` 和 `schema_version=1`。其中 `column_mapping` 将内部路径映射到原始列，`annotation_catalog` 将分析名称映射到内部路径，`annotation_names` 列出十一列权重，`qc_path` 指定质量标签路径。每个 `chromosomes` 条目至少含 `name` 和 `variants`，后者可为单个文件或有序文件列表。三份参考表可按染色体提供或共用顶层配置。文件清单中的相对路径从清单目录解析，Python 字典中的相对路径从当前工作目录解析。

## 3. Python 调用和完整参数

下例和上节的目录结构对应。把代码保存为 `.py` 文件运行。多进程调用需要保留 `if __name__ == "__main__"`。

```python
from pathlib import Path
from fudan_wgs_toolkit import prepare_WGS_data

if __name__ == "__main__":
    report = prepare_WGS_data(
        source_directory=Path("/data/plink"),
        output_directory=Path("/data/prepared"),
        annotation_directory=Path("/data/annotations"),
        chromosomes=[21, 22],
        cpu_threads=8,
        memory_limit_gib=8,
    )
    if not report["completed"]:
        raise RuntimeError(report["checkpoint_directory"])
    print(report["dataset"], report["n_samples"])
    for item in report["chromosomes"]:
        print(item["chromosome"], item["n_samples"], item["n_variants"])
```

只做单点且无注释表时，需要明确 REF 来源和 QC。下例要求 BIM 变异 ID 已按 `CHR:POS:REF:ALT` 编码，全部位点已通过项目 QC。

```python
from fudan_wgs_toolkit import prepare_WGS_data

if __name__ == "__main__":
    report = prepare_WGS_data(
        source_directory="/data/cohort.bed",
        output_directory="/data/prepared_single",
        chromosomes=[21, 22],
        gene_based=False,
        reference_allele_source="bim_variant_id",
        default_qc="PASS",
    )
```

| Python 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `source_directory` | `None` | PLINK 目录、合并文件的 BED 路径或前缀 |
| `output_directory` | `None`，调用时必填 | 初次运行使用新目录，另存缓存，不改动输入 |
| `prefixes` | `None` | 染色体到前缀的字典，例如 `{21: "/data/a", 22: "/data/b"}`。相对前缀须给出 `source_directory` |
| `chromosomes` | `None` | 常染色体编号或序列，默认处理发现的全部染色体 |
| `annotation_directory` | `None` | 注释清单所在目录、JSON 路径或字典。基因分析必填 |
| `sample_pairs` | `None` | FID/IID 双列字符串数组或带表头 CSV |
| `variant_indices` | `None` | 按染色体从 0 开始的严格递增 BIM 行号。可用字典按染色体编号分配，未列出的已选染色体保留全部变异。合并文件的行号在每条染色体内重新计数，输出保留原始全文件行号 |
| `gene_based` | `True` | 要求基因分析所需的功能字段和参考表。仅单点可设为 `False` |
| `reference_allele_source` | `None` | 无注释时选 `bim_variant_id`，或在来源明确时选 `a1`、`a2` 声明 REF 所在列。使用清单时在清单里指定 |
| `default_qc` | `None` | 仅在无注释且全部位点已经过项目 QC 时传 `"PASS"`。有清单时以清单为准 |
| `cpu_threads` | `8` | 全局 CPU 线程预算，多染色体并行时按工作进程分配 |
| `memory_limit_gib` | `8` | 预检和解码工作区估算上限，实际 RSS 还包括运行时和字符串等开销 |
| `chunk_size` | `256` | 每帧变异数上限，取 1 到 1024，按样本数和编码大小自动缩小 |
| `hardlink_annotations` | `True` | 可用时使用内部硬链接，失败时复制。不会硬链接原始输入 |
| `storage_limit_bytes` | `None` | 可选的每条染色体基因型容器字节上限，不含外部参考表和注释。写入前另检查磁盘余量 |
| `resume` | `False` | 在同一目录继续相同来源和参数的未完成任务 |
| `max_frames` | `None` | 设置本次最多新增多少帧，达到上限时保留断点 |

## 4. 命令行

下面是上面两种 Python 调用的等效命令。选择一种入口运行，已完成目录无法覆盖。

```bash
prepare-WGS-data --source-directory /data/plink \
  --annotation-directory /data/annotations --output-directory /data/prepared \
  --chromosomes 21 22 --cpu-threads 8 --memory-limit-gib 8

prepare-WGS-data --source-directory /data/cohort.bed \
  --output-directory /data/prepared_single --chromosomes 21 22 \
  --single-only --reference-allele-source bim_variant_id --default-qc PASS
```

命令行的 `--single-only` 对应 `gene_based=False`，`--copy-annotations` 对应 `hardlink_annotations=False`。可用 `--sample-pairs` 指定 CSV，用 `--chunk-size`、`--storage-limit-bytes`、`--max-frames` 控制资源和断点。分染色体指定 `prefixes` 和 `variant_indices` 请用 Python 接口。其余参数名按下划线换连字符。CLI 要求 `--source-directory` 和 `--output-directory`。

### 从已有 VCF 得到 PLINK

已有队列 BED/BIM/FAM 可直接跳过本段。在队列已联合分型、完成质控、规范化和多等位拆分的前提下，可用 [PLINK 2 的 `--make-bed`](https://www.cog-genomics.org/plink/2.0/data#make_bed) 创建上面的二进制输入。以下示例把每个 VCF 样本名同时用作 FID 和 IID，适用于样本名唯一且没有独立家系号的队列。有家系信息时应沿用项目的双列 ID 映射。

```bash
# INPUT 含队列层面的双等位硬调用。输出前缀是 /data/cohort。
INPUT=/data/cohort.normalized.vcf.gz
plink2 --vcf "$INPUT" --double-id --chr 1-22 --vcf-half-call error \
  --set-all-var-ids '@:#:$r:$a' --make-bed --out /data/cohort
```

PLINK 的 ID 模板把染色体、位置、REF、ALT 写入 BIM 第二列，单引号保留模板中的美元符号。遇到长等位基因，请根据真实最大长度设置 `--new-id-max-allele-len`，避免截断。命令只生成 PLINK 文件。生成逐染色体压缩帧、校验样本轴和连接基因注释由 [prepare.py](../fudan_wgs_toolkit/prepare.py) 完成。已有各自 FAM 的分染色体文件可原样输入，无需预先拼成同一套样本。

## 5. 输出结构和读取方法

设根目录的样本并集人数为 `U`，第 c 条染色体保留了 `N_c` 人、`M_c` 个变异和 `F_c` 个压缩帧。示例仅展开一条染色体。

```text
prepared/
├── dataset.json                       # 分析入口，schema_version=2
├── COMPLETE                           # dataset.json 的 SHA-256
├── sample_pairs.npy                   # [U, 2]，字符串 FID、IID
├── sample_ids.npy                     # [U]，每对 FID/IID 的 JSON 键
├── storage.report.json                # 来源、最终文件和临时文件的存储统计
├── catalogs/                          # 基因分析用
│   ├── chr21.genes.json               # 编码、非编码、ncRNA 检验任务
│   └── chr21.promoters.json           # [染色体, 起点, 终点] 列表
└── chr21/
    ├── manifest.json   COMPLETE       # 容器维度、内容摘要与完成标记
    ├── samples.npy                    # [N_c]，对应原始 FAM 的零基行号
    ├── index.npy                      # [F_c]，帧起点、长度、偏移、摘要
    ├── data.bin   counts.bin   headers.bin
    ├── journal.jsonl                  # 逐帧提交记录
    └── metadata/
        ├── manifest.json   COMPLETE   # 字段和底层文件的对应关系
        ├── annotation.source.json     # 注释预检依据
        ├── sample_pairs.npy           # [N_c, 2]，染色体局部样本轴
        ├── sample_ids.npy             # [N_c]，局部样本键
        ├── sample_indices.npy         # [N_c]，局部行到根样本行
        ├── source_sample_rows.npy     # [N_c]，原 FAM 零基行号
        ├── source_variant_rows.npy    # [M_c]，原 BIM 全文件零基行号
        └── field_*                    # 数值数组与文本的偏移、字节和有效标记
```

- 每个位置和注释字段在逻辑上有 `M_c` 行。通过 `metadata/manifest.json` 的 `fields` 查找实际文件。字段 `allele` 按 `REF,ALT` 存储，`variant.id` 为原 BIM 全文件行号加 1，不能用作跨染色体的唯一键。保留的核心字段还包括 `chromosome`、`position`、`annotation_available` 和 QC 路径。
- 基因型逻辑矩阵为 `M_c × N_c`。程序按变异分帧，用 Zstd 压缩稀疏行。BED 输入的状态码 0、1、2、3 分别对应参考纯合、杂合、替代纯合和双等位均缺失。这里指缓存解码后的状态，原 BED 两位编码见第 1 节。`counts.bin` 每个位点包含参考等位数、非缺失等位数、半缺失样本数。BED 无法提供半缺失状态，第三项为零。
- Python 返回字典，CLI 输出同一结构的 JSON。`completed=True` 时，`dataset` 是根清单路径，`n_samples` 是 U，`chromosomes` 是按染色体排列的统计字典列表。`seconds` 记录本次准备耗时，`parallel_execution` 记录并发配置及预检和转换用时，`storage` 记录磁盘占用，`committed_frames` 只计本次新增帧数。

以下代码核对局部样本顺序，并检查注释和转换统计。它只读取缓存摘要和样本映射，不读完整基因型矩阵。

```python
from pathlib import Path
import hashlib
import json
import numpy as np

root = Path("/data/prepared")
raw = (root / "dataset.json").read_bytes()
if (root / "COMPLETE").read_text().strip() != hashlib.sha256(raw).hexdigest():
    raise ValueError("缓存根清单不完整")
dataset = json.loads(raw)
pairs = np.load(root / "sample_pairs.npy", allow_pickle=False)
for entry in dataset["chromosomes"]:
    metadata = root / entry["metadata_directory"]
    rows = np.load(metadata / "sample_indices.npy", allow_pickle=False)
    local = np.load(metadata / "sample_pairs.npy", allow_pickle=False)
    if not np.array_equal(pairs[rows], local):
        raise ValueError("局部样本顺序不一致")
for item in dataset["preparation"]["chromosomes"]:
    checks = item["axis_validation"]
    print(item["chromosome"], item["n_samples"], item["n_variants"],
          checks["annotation_available"], item["bed_conversion_seconds"])
```

### 断点与下游分析

用 `max_frames` 限制本次新写入帧数，便于检查磁盘和编码。若提前停止，`completed=False`、`dataset=None`，`checkpoint_directory` 指向未完成目录。在同一命令加 `--resume` 并移除 `--max-frames` 可继续到全部完成。Python 用 `resume=True`、`max_frames=None`。保持源文件、样本及变异选择顺序、注释、分帧和存储设置不变。

各染色体完成不代表整个目录已提交。以根目录的 `COMPLETE` 及其摘要为准，保留的 `*.pending.json` 不能单独用于判断失败。完成后的目录不可覆盖。重新选择样本、变异或注释版本时使用新输出目录。样本与基因型缓存应保存在获准的私有存储空间。

将 **根目录** 传给 `run_fast_wgs` 的 `prepared_directory`。例如使用基因缓存和连续表型时可运行下面的命令。仅单点的缓存请换成 `--analysis single` 和相应的缓存路径。协变量和表型 CSV 的行键均为 `FID,IID`，详见[多表型分析](association.md)。

```bash
fudan-wgs --prepared-directory /data/prepared --analysis gene \
  --covariate-csv /data/covariates.csv --continuous-csv /data/continuous.csv \
  --output-directory /data/association --device 0
```

## 6. 速度与准确性核验

缓存准备只转换格式，精度检查要求等位方向、缺失和逐个基因型完全一致。每帧提交前程序回读压缩内容并核对整数计数，随后为基因型、计数和索引生成摘要。实现见[帧容器](../fudan_wgs_toolkit/cache_runtime/store.py)和[稀疏编解码](../fudan_wgs_toolkit/cache_runtime/sparse_codec_fast.py)。

当前尚无可公开核验的真实全队列端到端计时和逐基因型一致率。PLINK 的 `--make-bed` 仅生成输入，不能将其用时直接用作缓存转换的速度基线。

在获准的环境中用实际队列验收时，建议分别记录以下项目。

| 项目 | 核对方法 |
|---|---|
| 耗时 | 使用新输出目录，记录从调用到返回的实际耗时、报告的 `seconds` 和各条染色体的 `bed_conversion_seconds`。同时注明样本数、变异数、是否加载注释、线程预算、存储类型与代码版本。并行染色体的用时可能重叠 |
| 样本和变异 | 按第 5 节检查根清单和局部样本映射。用 `source_sample_rows.npy` 和 `source_variant_rows.npy` 分别回查 FAM 和 BIM，逐项核对 FID/IID、染色体、坐标及等位基因 |
| 基因型和缺失 | 独立读取源 BED，按缓存的 REF/ALT 统一方向后与缓存解码结果逐项比较。先统计缺失状态不一致数，再在双方均非缺失的样本与变异组合中报告相同基因型数、比较总数和比例。若只抽查部分记录，注明范围和分母 |
| 功能注释 | 按染色体、位置、REF 和 ALT 回查注释来源。逐染色体统计入选变异数、有注释数、QC 通过数及缺注释的非 SNV 数。另核对基因名录和 promoter 区间的版本 |
