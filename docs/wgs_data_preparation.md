# 从 PLINK 准备 WGS 分析缓存

`prepare_WGS_data` 把 SNP-major 的 PLINK BED/BIM/FAM 直接转换为分析入口使用的遗传目录。全过程不生成、读取或依赖 GDS。准备阶段只用 CPU，生成的目录可供连续表型和疾病分析复用。

| 目标 | 必要输入 | 生成内容 |
| --- | --- | --- |
| 基因集合与单点分析，默认 | BED/BIM/FAM、位点注释及 QC 信息、基因和 ncRNA 名录、promoter 区间 | 基因型、样本映射、位点字段、功能权重、基因目录和 promoter 索引 |
| 只做单点 | BED/BIM/FAM、明确的参考等位基因来源与质控声明，也可使用注释清单 | 基因型、样本映射、坐标、等位基因与 QC 标记 |

BED 不包含基因归属、功能评分或项目 QC 历史。准备阶段保留缺失调用，分析阶段在样本对齐后重算频率、选择变异和拟合模型。表型、协变量和与样本选择有关的统计量不写入通用遗传缓存。

## 1. 输入文件和样本

支持目录中的多个 PLINK 前缀，也支持一套合并的多染色体文件。每条常染色体只出现于一个前缀，同一染色体在合并 BIM 中须为连续的一段。程序按原始 BIM 行定位 BED 字节区间，无需拆分文件。分析支持 1 到 22 号常染色体。混合文件还含其他染色体时，用 `chromosomes` 指定需要的常染色体。

| 文件 | 格式和含义 |
| --- | --- |
| `.bed` | 文件头 `6c 1b 01`，每个变异占 `ceil(样本数/4)` 字节。每个样本的两位编码依次为 `00` A1/A1、`01` 缺失、`10` A1/A2、`11` A2/A2。尾部空余高位须为零 |
| `.bim` | 六列，染色体、变异 ID、遗传距离、1-based 坐标、A1、A2。每条染色体按位置非降序排列，要求明确、不同的两个等位基因。允许同位置不同变异，重复位点和等位基因组合会报错 |
| `.fam` | 六列，FID、IID、父亲 ID、母亲 ID、性别、原始表型。程序只用前两列，顺序须与 BED 完全一致。FID 和 IID 按字符串保留前导零，合并后必须唯一 |

参见 [PLINK 文件说明](https://www.cog-genomics.org/plink/1.9/formats#bed)。BED 只表示二倍体硬调用或完整缺失，无法复原相位、半缺失等位基因或 VCF 的其他字段。

**各染色体可以有不同的样本量、成员和顺序。** 默认按各自 FAM 顺序保存，不会为缺席的样本填充参考基因型。根目录按读取顺序建立 FID/IID 并集，每条染色体另存本地行号到并集行号的映射。表型与协变量可在分析时另行配对。

若提供 `sample_pairs`，每条染色体按指定顺序保留与 FAM 的交集。一条染色体完全没有入选样本，或指定样本在全部选定 FAM 中都不存在时会报错。CSV 示例为

```csv
FID,IID
family_a,0001
family_b,0001
```

单人预处理返回的 `plink_directory` 也可直接作为输入。该流程的 BIM ID 为 `CHR:POS:REF:ALT`，可选 `bim_variant_id` 逐行核验。单人结果适合检查转换。正式群体分析需要先统一变异轴，生成队列级的 PLINK 数据。多个独立单人的变异列表不能直接视作同一群体的完整基因型。

## 2. 准备基因分析所需的外部注释

准备使用与 PLINK 一致的参考基因组和等位基因表示。程序按染色体、坐标与等位基因精确连接，无自动链翻转、基因组版本转换或 indel 左对齐。默认从唯一匹配的注释记录确定 REF/ALT，允许 BIM 的 A1 与 A2 顺序互换。若指定 `bim_variant_id`，还会检查 ID 中的染色体、位置、REF、ALT 和 BIM 末两列是否一致。

### 位点表与字段

支持带表头的 CSV、TSV、相应的 gzip 文件、含 CSV/TSV 的 tar.gz 或 tgz、Parquet。各分片、归档成员与各染色体内的记录按坐标排序，额外的公共库位点不加入 BED。重复匹配或 SNV 缺少匹配时会报错。

示例工具按 [FAVOR Essential GRCh38](https://doi.org/10.7910/DVN/1VGTJI) 和 [STAARpipeline 教程的列选择](https://github.com/li-lab-genetics/STAARpipeline-Tutorial/blob/5340326e0506945e35bc9d4d3cb85d5e8d65cd92/FAVORannotator_csv/Annotate.R) 映射原始字段。清单中的 `annotation/...` 是字段名。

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

同类基因名称在一条染色体内应唯一。两份名录须与功能注释的基因命名一致。三份参考表也接受 gzip 压缩文件。已有这些表可直接生成清单。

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

例如为两条染色体生成同一份清单。下例假定 PLINK 已完成项目 QC。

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

## 3. Python 调用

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
| `output_directory` | 必填 | 初次运行使用新目录，另存缓存，不改动输入 |
| `prefixes` | `None` | 染色体到前缀的字典，例如 `{21: "/data/a", 22: "/data/b"}`。相对前缀须给出 `source_directory` |
| `chromosomes` | `None` | 常染色体编号或序列，默认处理发现的全部染色体 |
| `annotation_directory` | `None` | 注释清单所在目录、JSON 路径或字典。基因分析必填 |
| `sample_pairs` | `None` | FID/IID 双列字符串数组或带表头 CSV |
| `variant_indices` | `None` | 按染色体从 0 开始的严格递增 BIM 行号。可用字典分配。合并文件的行号在每条染色体内重新计数，输出保留原始全文件行号 |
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

```bash
prepare-WGS-data --source-directory /data/plink \
  --annotation-directory /data/annotations --output-directory /data/prepared \
  --chromosomes 21 22 --cpu-threads 8 --memory-limit-gib 8

prepare-WGS-data --source-directory /data/cohort.bed \
  --output-directory /data/prepared_single --chromosomes 21 22 \
  --single-only --reference-allele-source bim_variant_id --default-qc PASS
```

命令行的 `--single-only` 对应 `gene_based=False`，`--copy-annotations` 对应 `hardlink_annotations=False`。可用 `--sample-pairs` 指定 CSV，用 `--chunk-size`、`--storage-limit-bytes`、`--max-frames` 控制资源和断点。分染色体指定 `prefixes` 和 `variant_indices` 请用 Python 接口。多进程 Python 调用要保留主模块保护。

## 5. 输出与恢复

| 输出 | 内容 |
| --- | --- |
| `dataset.json`、`COMPLETE` | 染色体清单、准备参数、样本与文件摘要、根清单 SHA-256。分析入口使用其所在目录 |
| `sample_pairs.npy`、`sample_ids.npy` | 并集的 FID/IID 双列与无歧义 JSON 身份键 |
| `chrN/metadata/sample_indices.npy` | 染色体局部样本到根并集的零基行号 |
| `chrN/metadata/source_sample_rows.npy`、`source_variant_rows.npy` | 各自 FAM、BIM 的原始零基行号 |
| `chrN/manifest.json`、`index.npy`、`data.bin`、`counts.bin`、`headers.bin` | 分帧 Zstd 基因型、整数计数、索引与校验信息 |
| `chrN/metadata/` | 本地样本轴、变异位置、REF/ALT、QC、注释覆盖和可用的功能字段 |
| `catalogs/chrN.*.json` | 基因检验所需的任务和 promoter 区间 |
| `storage.report.json` | 来源、基因型缓存、注释与临时文件的实际磁盘占用 |

返回值为字典。`completed` 表示是否完成，`dataset` 为根清单路径，`n_samples` 为并集人数，`chromosomes` 给出每条染色体的实际样本数、变异数、解码时间与注释覆盖。若提前停止，`completed=False`，`checkpoint_directory` 指向未完成目录。

稀疏路径直接定位含非参考调用或缺失的 BED 字节，密集行和样本重排使用向量化解码。每帧压缩后再解码并核对整数计数，完成的帧才写入进度日志。恢复时在原命令加 `--resume`，或在 Python 中设 `resume=True`，保持输入、选择顺序、分帧和存储参数不变。根清单和 `COMPLETE` 发布后目录不可覆盖。样本身份、基因型和结果文件应保留在获准的本地环境。
