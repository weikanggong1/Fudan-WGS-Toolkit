# 快速关联分析 · 0.15.0

`run_fast_wgs` 在一张 CUDA 显卡上分析一条常染色体，支持独立样本的连续型线性回归和二分类 Logistic 回归。每次可提供一种或两种表型，各自拟合零模型，计算单点、编码区、非编码区及 ncRNA 集合检验。两类表型共用同一份基因型索引。

**适用范围是本工具生成的完整、同序模拟队列。** 每张表的样本必须与 `prepared` 目录中的全部样本一一对应，表型和协变量不能缺失。在个别位点，样本的两个等位基因可同时缺失，程序按位点均值填补。需要按表型选择不同样本、拟合亲缘关系或分析普通测序数据时，请使用[连续型关联](wgs_continuous.md)或[二分类关联](wgs_binary.md)中相应的通用接口。

## 1. 环境与安装

在小端 Linux 上使用 Python 3.10 或更高版本、带 CUDA 的 PyTorch 和可见的 NVIDIA GPU。首次运行会编译随包分发的 C++ 和 CUDA 源文件。请确保下列条件成立。

- `g++` 支持 C++17，`nvcc` 支持目标 GPU 架构并兼容宿主编译器。只有 PyTorch 的 CUDA 运行库时还需安装 CUDA 编译工具。
- C++ 编译器能找到 `openssl/sha.h`，链接器能找到 `libcrypto` 和 `libzstd.so.1`。索引解码用 `CXX` 指定的编译器，默认 `g++`。集合计算直接调用 `g++`。
- Python 依赖见 [pyproject.toml](../pyproject.toml)。`fast-glm` 扩展包含 `pyarrow>=12` 和 `threadpoolctl>=3.1`。关联过程不调用 R。

在仓库根目录执行以下命令。下方环境文件沿用主页的 PyTorch 与 CUDA 版本并增加编译依赖。也可在已有兼容的 CUDA 开发环境中安装扩展。

```bash
conda env create -f environment-fast-glm.yml
conda activate fudan-wgs-fast-glm
python -m pip install -e '.[fast-glm]'

g++ --version
nvcc --version
python -c 'import torch, pyarrow, threadpoolctl, fudan_wgs_toolkit as w; print(w.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

下面两种示例可以分别运行。建议在仓库外的可写工作目录执行。先在启动 Python 的终端中限制底层数学库线程，避免多个工作线程各自创建一组 BLAS 线程。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export WGS_FAST_CACHE="$PWD/.fast_glm_build"
```

## 2. Python 示例

示例沿用[回归测试](../tests/test_fast_glm.py)的人工小队列。标准 `small` 预设没有基因型缺失。为检验均值填补，先复制它的参数，将第 21 条染色体各频率组的缺失率设为 0.005。样本量为 1,000 时，每个位点恰好有 5 人缺失基因型，表型和协变量仍然齐全。生成器的 `phenotype_missing_rate` 默认是 `0.02`，这里要显式改成 `0`。

生成器的 `chromosomes` 接受列表，快速入口的 `chromosome` 每次只选一条。自定义的人工参数通过 `calibration_profile` 传入，不能再同时传 `preset="small"`。本例不使用任何队列统计量。

```python
from pathlib import Path
import json
import numpy as np

from fudan_wgs_toolkit import generate_simulated_data, run_fast_wgs
from fudan_wgs_toolkit.simulation_profile import small_profile


def main():
    workspace = Path("fast_glm_python")
    simulation_directory = workspace / "simulation"
    index_directory = workspace / "index_chr21"
    result_directory = workspace / "association"

    # 仅修改人工频谱，保留原有的集合及位点数量。
    profile = small_profile()
    chromosome = next(item for item in profile["chromosomes"] if item["name"] == "21")
    for frequency_group in chromosome["frequency_bins"]:
        frequency_group["missing_rate"] = 0.005

    # 生成一条染色体及两组完整表型，样本顺序由模拟器统一确定。
    simulation = generate_simulated_data(
        output_directory=simulation_directory,
        calibration_profile=profile,
        n=1000,
        chromosomes=[21],
        phenotype_type="both",
        n_continuous_traits=2,
        n_binary_traits=2,
        phenotype_missing_rate=0.0,
        covariate_missing_rate=0.0,
        seed=1729,
        chunk_size=73,
        memory_limit_gib=2,
        cpu_threads=2,
    )

    # 首次建立外部索引，再依次计算连续型和二分类表型。
    receipt = run_fast_wgs(
        prepared_directory=simulation["prepared_directory"],
        covariate_csv=simulation["covariate_csv"],
        continuous_csv=simulation["continuous_phenotype_csv"],
        binary_csv=simulation["binary_phenotype_csv"],
        output_directory=result_directory,
        index_directory=index_directory,
        chromosome=21,
        device=0,
        threads=2,
        mode="stable",
        save_csv=False,
        step=37,
        spa_batch=8,
        eigen_cpu_max=1536,
    )
    assert receipt["complete"]
    print(receipt["families"])

    # 读取连续型第一个表型的单点 P 值。数组第 0 轴对应 variants.csv.gz 的行序。
    family_directory = result_directory / "continuous"
    summary = json.loads((family_directory / "complete.json").read_text(encoding="utf-8"))
    single_results = np.load(family_directory / "single.npy", mmap_mode="r", allow_pickle=False)
    first_trait_pvalues = single_results[:, 0, 4]
    print(summary["traits"][0], first_trait_pvalues.shape, first_trait_pvalues.min())


if __name__ == "__main__":
    main()
```

## 3. 命令行示例

```bash
set -e
mkdir -p fast_glm_cli
python - <<'PY'
import json
from pathlib import Path
from fudan_wgs_toolkit.simulation_profile import small_profile

profile = small_profile()
chromosome = next(item for item in profile["chromosomes"] if item["name"] == "21")
for frequency_group in chromosome["frequency_bins"]:
    frequency_group["missing_rate"] = 0.005
Path("fast_glm_cli/profile.json").write_text(json.dumps(profile), encoding="utf-8")
PY

generate_simulated_data \
  --output-directory fast_glm_cli/simulation \
  --calibration-profile fast_glm_cli/profile.json --n 1000 --chromosomes 21 \
  --phenotype-type both --n-continuous-traits 2 --n-binary-traits 2 \
  --phenotype-missing-rate 0 --covariate-missing-rate 0 \
  --seed 1729 --chunk-size 73 --memory-limit-gib 2 --cpu-threads 2

run-fast-wgs \
  --prepared-directory fast_glm_cli/simulation/prepared \
  --covariate-csv fast_glm_cli/simulation/inputs/covariates.csv \
  --continuous-csv fast_glm_cli/simulation/inputs/continuous_phenotypes.csv \
  --binary-csv fast_glm_cli/simulation/inputs/binary_phenotypes.csv \
  --output-directory fast_glm_cli/association \
  --index-directory fast_glm_cli/index_chr21 \
  --chromosome 21 --device 0 --threads 2 --mode stable \
  --step 37 --spa-batch 8 --eigen-cpu-max 1536 --compact-only
```

需要对照连续型 SKAT 的尾概率算法时，用同一份模拟数据和同一索引，换一个新的结果目录。省略 `--binary-csv` 就只运行连续型。

```bash
run-fast-wgs \
  --prepared-directory fast_glm_cli/simulation/prepared \
  --covariate-csv fast_glm_cli/simulation/inputs/covariates.csv \
  --continuous-csv fast_glm_cli/simulation/inputs/continuous_phenotypes.csv \
  --output-directory fast_glm_cli/association_reference \
  --index-directory fast_glm_cli/index_chr21 \
  --chromosome 21 --device 0 --threads 2 --mode reference \
  --step 37 --spa-batch 8 --eigen-cpu-max 1536 --compact-only
```

## 4. 输入与参数

### 输入文件

`prepared_directory` 指向[模拟数据生成器](generate_simulated_data.md)写出的 `prepared/`。请保留其中的 `dataset.json`、`COMPLETE`、样本文件、染色体容器、元数据及基因和启动子目录。新建索引时，程序检查模拟来源标记、完成标记、样本顺序、基因型与元数据的绑定、帧边界、压缩及解压内容的 SHA-256 和整数计数。支持按行差分编码的二倍体容器、递增的正整数坐标及每个位点一对 REF/ALT。ALT 为次要等位基因，允许频率恰好为一半。单等位基因缺失会被拒绝。

各 CSV 为带表头的逗号分隔文本，每人一行，列名在表内唯一。以下三个表头展示列的排列方式。

| 文件 | 表头示例 | 接受的值 |
| --- | --- | --- |
| 协变量 | `FID,IID,age,sex,PC1,PC2` | 标识列之后为有限数值。分类变量先编码，程序自动加截距，设计矩阵必须满秩。 |
| 连续型 | `FID,IID,sim_continuous_001,sim_continuous_002` | 每列一个连续表型，拟合后的残差方差必须为正。 |
| 二分类 | `FID,IID,sim_binary_001,sim_binary_002` | 每列一个表型，只能取数值 0 或 1，每列都应同时包含两类。 |

`FID` 和 `IID` 依次表示家系和个体标识，按字符串读取。两列组成的样本键必须唯一、非空，不含制表符或换行。保留生成器提供的标识、前导零和行序。快速入口不重排、不取交集，也不填补表型或协变量。每类 CSV 接受 1–32 个表型。模拟器生成某类表型时要求至少 2 列。设样本数为 `N`，含截距的设计矩阵列数为 `p`，要求 `N > p`，连续集合检验还要求 `N − p > 1`。

### `run_fast_wgs` 的全部参数

路径可用字符串或 `pathlib.Path`。前 3 项可按位置传入，其余 Python 参数通过关键字传入。

| Python 参数 | 命令行选项 | 默认值 | 作用与取值 |
| --- | --- | --- | --- |
| `prepared_directory` | `--prepared-directory` | 必填 | 上述模拟基因型目录。 |
| `covariate_csv` | `--covariate-csv` | 必填 | 两类分析共用的完整协变量表。 |
| `output_directory` | `--output-directory` | 必填 | 尚不存在的新目录，必须位于 `prepared` 外。 |
| `continuous_csv` | `--continuous-csv` | `None` | 连续型表型表。与二分类表至少提供一份。 |
| `binary_csv` | `--binary-csv` | `None` | 二分类表型表。两类都提供时先处理连续型。 |
| `chromosome` | `--chromosome` | `21` | 1–22 的整数，所选染色体必须存在于输入中。 |
| `index_directory` | `--index-directory` | `None` | 默认写到 `output_directory/index`。指定独立路径便于后续复用，须位于 `prepared` 外。 |
| `device` | `--device` | `0` | 当前进程可见的 CUDA 设备序号，从 0 开始。 |
| `threads` | `--threads` | `24` | 主工作池线程数，整数 1–28。 |
| `mode` | `--mode` | `"stable"` | `stable` 或 `reference`，选择连续型 SKAT 尾概率和二分类 SPA 溢出时的算法。 |
| `save_csv` | `--compact-only` | `True` | 默认写每个表型的单点 CSV。传 `save_csv=False` 或加入此开关可省略这些 CSV。 |
| `step` | `--step` | `16384` | 单点扫描每批的位点数，1–65536。调小可减少一批稀疏数据占用的显存。 |
| `spa_batch` | `--spa-batch` | `2048` | 二分类单点每批最多校正的“位点与表型”组合数，1–8192。集合负担检验每批另限制在 1024 以内。 |
| `eigen_cpu_max` | `--eigen-cpu-max` | `1536` | 非负整数。连续型集合大小 `M` 不超过此值时由 CPU 分解，大于此值交给 GPU。设为 0 时全部集合在 GPU 上求谱。 |

## 5. 检验和精度

**单点与集合的入选条件不同。** 单点要求 QC 为 `PASS`、观测次要等位基因计数 MAC ≥ 20 且频率有效。集合要求 `PASS` 且 `0 < MAF < 0.01`，每个集合至少有 2 个入选变异。编码区包含 PTV，非编码区按启动子等注释分组，另计算 ncRNA。两类检验都用 `2 × MAF` 填补完整缺失的基因型。集合按 `variant` 口径处理，可含插入缺失，不叠加数值注释权重。

- **连续型**以包含截距的协变量矩阵 `X` 做 QR 分解，复用其投影。令 `Q` 是正交基，`G` 是填补后的集合剂量矩阵。各表型共用 `K = GᵀG − (GᵀQ)(GᵀQ)ᵀ`，各自使用残差、分数及残差方差。对 `Beta(1,25)` 和 `Beta(1,1)` 两组权重都计算完整特征值谱，不截断到前几个主成分。ACAT-V 按 `round(2N × MAF)` 区分变异，计数不超过 10 的合并为一个负担项，其余项使用自由度 `N − p − 1` 的双侧 t 检验。这个 t 检验只用于 ACAT-V 内部。
- **二分类**逐表型拟合 Logistic 零模型，最多迭代 100 次。单点及两组负担检验先算双侧正态 P 值，严格小于 0.05 的组合再做双尾鞍点近似（SPA）。求根容差为 `2⁻¹³`，迭代上限为 1000。两组负担检验结果按 Cauchy 方法组合。
- **数值精度**使用 FP64 计算投影、分数、协方差、谱和尾概率。快速入口不提供 TF32 或半精度开关。不同平台的分解与求和顺序可能造成末位差异。

### 何时选择 stable 或 reference

SKAT 零假设下的统计量服从加权卡方和分布。统计量接近分布均值时，鞍点接近零，公式中的相近量相减会损失有效数字。两种模式均在乘入当前表型残差方差后，将低于 `1e-8` 的特征值置零，再按最大特征值归一化。

| 模式 | 尾概率计算 |
| --- | --- |
| `stable` | 默认。归一化鞍点的绝对值不超过 `1e-3` 时，沿旋转积分路径用 Imhof 特征函数反演计算尾概率。其他位置沿用鞍点近似，用 `log1p` 改善对数计算。积分越界或误差估计未低于 `1e-8` 时停止。 |
| `reference` | 对齐作者版 STAAR 0.9.9 的分支选择。二分区间宽度收敛至 `1e-8`，鞍点绝对值小于 `1e-4` 时采用四阶矩近似，其余使用鞍点公式。可用于核对数值分支，不会调用原版 R 程序。 |

连续型结果清单的 `gene.tail_audit` 分别记录 `saddle`、`moment`、`imhof`、`q_zero` 的次数，`near` 标记接近均值的次数，`max_integration_error` 给出本次积分误差估计的最大值。`near` 与上述分支有重叠。积分误差估计仅对应积分分支。

**二分类 SPA 的差别发生在指数溢出时。** 设 `μ` 为零模型拟合概率，`g` 为投影后的剂量，`t` 为求根变量，`z = t × g`。当原指数方向出现非有限值时，`stable` 改用代数等价的反向指数形式，在对数累积量中保留 `(1 − μ) × z`，在二阶导数分子中保留 `exp(z)` 因子，避免 Newton 迭代沿错误的曲率继续计算。`reference` 保留作者版 0.9.9 的溢出分支，便于对照。两种模式都先用 Newton 法，单尾结果无效时尝试二分法，仍失败则阻止本次结果被标记为完成。

## 6. 输出与核对

Python 返回字典，命令行在日志后打印同一份 JSON。下图展示两类各两个表型、默认保存全部 CSV 时的目录。上面的示例关闭了逐表型 CSV，因此不生成 `single_0000.csv.gz` 和 `single_0001.csv.gz`。示例中显式指定的共用索引放在结果目录旁边。

```text
association/
├── complete.json
├── continuous/
│   ├── complete.json
│   ├── variants.csv.gz
│   ├── single.npy
│   ├── single_0000.csv.gz
│   ├── single_0001.csv.gz
│   └── genes.csv.gz
└── binary/
    ├── complete.json
    ├── variants.csv.gz
    ├── single.npy
    ├── single_0000.csv.gz
    ├── single_0001.csv.gz
    └── genes.csv.gz
```

- **根目录 `complete.json`** 记录 `complete`、样本量 `n`、染色体、物理位点总数 `total_sites`、是否新建索引 `built_index`、线程设置、代码 SHA-256 和 `families`。`families` 包含各类表型数、P 值单元格数和对应完成清单的 SHA-256。`total_s` 含索引准备及本次请求的各类分析。
- **各类 `complete.json`** 记录表型列名 `traits`、协变量、样本顺序摘要、输入及索引摘要、模型、参数、设备、内存峰值、单点和集合统计及输出文件 SHA-256。`trait_index` 从 0 开始，对应 `traits` 中的顺序。`pvalues` 统计写出的检验值数量，含组合和附加列，同一行可贡献多个值。
- **`variants.csv.gz`** 按单点结果行序保存 `row`（从 0 开始的原始物理行号）、`CHR`、`POS`、`REF`、`ALT`、`ALT_AF`、`MAF`、`N`。在该模拟输入中 ALT 是次要等位基因，两个频率列相同。`total_sites` 包含未通过单点筛选的位点。
- **`single.npy`** 为 float64，形状为 `(入选单点数, 表型数, 7)`。末轴依次为分数 `Score`、分数标准误 `Score_se`、效应估计 `Est`、效应标准误 `Est_se`、最终 P 值、正态近似 P 值、SPA 失败标记。连续型最后两项为同一正态 P 值和 0。
- **`single_0000.csv.gz` 等** 每个表型一份。除位点信息和四项分数、效应字段外，还有 `trait_index`、`pvalue` 和 `pvalue_log10`，后者为 `−log10(P)`。二分类另存 `normal_pvalue`、`normal_pvalue_log10`、`spa_selected`、`spa_failed`。`--compact-only` 下仍会写 `variants.csv.gz`、`single.npy`、`genes.csv.gz` 及完成清单。
- **`genes.csv.gz`** 每行对应一个表型和一个集合。`job_id`、`kind`、`Gene name`、`Category`、`Chr` 标识任务、分析类别、模拟基因、集合及染色体。`#SNV` 是实际入选变异数，名称沿用原格式。`cMAC = 2N × ΣMAF` 是均值填补后的剂量和，可以有小数。连续型有 SKAT、Burden、ACAT-V 及对应 STAAR-S、STAAR-B、STAAR-A 两组权重结果，另有 ACAT-O 和 STAAR-O，共 14 个标准统计字段。二分类有两组 Burden、对应的两组 STAAR-B 和总 STAAR-B，共 5 个标准字段。missense 另有 6 个或 2 个 `-Disruptive` 字段。存在配对的 disruptive missense 时，组合检验纳入其基础 P 值。缺少合格配对时附加列填 1，保留原组合结果。其他集合的附加列留空。

## 7. 缓存、资源与失败处理

**基因型索引**保存在 `index_directory` 中，由 `manifest.json`、`single/` 和 `gene/` 组成。两组索引按列存放稀疏状态、样本行号、频率、位置、等位基因和任务映射。索引仅存基因型及集合定义。只要同一模拟数据、染色体和样本顺序不变，便可换用其他完整表型或协变量，程序会重新拟合模型并计算统计量。

- 新路径触发建索引。已有路径会读取完成清单，核对染色体及 `dataset.json` 的 SHA-256。每类分析还核对样本轴、分组指针、任务和等位基因文件及分段数据摘要。复用时不会重新解码整条染色体。请保持 `prepared` 及其目录文件不变，修改过源数据时应使用新索引路径。
- 不要预先建立空的索引目录，也不要让两个任务同时创建同一路径。索引不完整或不匹配时会报错，程序不会原地重建。输出目录若已存在会被拒绝。中途失败可能留下部分文件，只有根目录 `complete.json` 中 `complete=true` 才表示所有请求均成功。排查后换新输出目录，已通过校验的独立索引可继续复用。
- **编译缓存**由 `WGS_FAST_CACHE` 指定，默认 `~/.cache/fudan-wgs-fast`。二分类 SPA 可用 `WGS_SPA_CACHE` 单独指定。缓存目录需要可写且允许加载共享库。CPU 编译使用本机指令集，迁移到不同 CPU 或更换编译环境时建议指定新缓存目录。
- **线程和内存**。`threads` 控制主工作池。索引另有 3 个控制线程，二分类零模型最多并行拟合 8 个表型，CSV 写出和文件校验还有各自的线程池。运行期间限制底层数学库为单线程。若作业有严格 CPU 配额，请为额外线程留出余量。首次建索引会将一条染色体的压缩数据读入内存。`single.npy` 对应的主机数组约占 `56 × 单点数 × 表型数` 字节。二分类集合负担缓冲区约占 `16 × N × 集合数` 字节，连续型完整协方差和谱分解的临时内存随 `M²` 增长。一次 SPA 投影矩阵约占 `8 × N × 批内候选数` 字节显存。此入口没有硬性内存或显存上限。
- **拒绝条件**包括样本缺失或重排、设计不满秩、二分类只有一类或出现分离、零模型不收敛、没有合格单点或没有合格集合、方差无效、统计量非有限及 SPA 失败。显存不足时可减小 `step` 和 `spa_batch`。若压力来自连续型大集合的 GPU 分解，可提高 `eigen_cpu_max` 并预留相应的主机内存。

## 8. 实现与原软件

- [Python 与命令行入口](../fudan_wgs_toolkit/fast_glm/__init__.py)、[索引建立与校验](../fudan_wgs_toolkit/fast_glm/fast_index.py)、[模型和检验](../fudan_wgs_toolkit/fast_glm/fast_engine.py)、[尾概率](../fudan_wgs_toolkit/fast_glm/fast_tails.py)、[输出](../fudan_wgs_toolkit/fast_glm/fast_io.py)。
- 作者版 STAAR 0.9.9 的 [STAAR_sp](https://github.com/yuxinyuanqt/STAAR/blob/4bbf77ba8a90894a434f5eb4473d540e172dad05/R/STAAR_sp.R)、[STAAR_Binary_SPA_sp](https://github.com/yuxinyuanqt/STAAR/blob/4bbf77ba8a90894a434f5eb4473d540e172dad05/R/STAAR_Binary_SPA_sp.R) 与 [STAAR_O](https://github.com/yuxinyuanqt/STAAR/blob/4bbf77ba8a90894a434f5eb4473d540e172dad05/src/STAAR_O.cpp)。
- 作者版 STAARpipeline 0.9.9 的 [单点检验](https://github.com/yuxinyuanqt/STAARpipeline/blob/fbce778bf14cc4f9e892989a194c64bae2670311/R/Individual_Analysis.R)和 [missense 组合规则](https://github.com/yuxinyuanqt/STAARpipeline/blob/fbce778bf14cc4f9e892989a194c64bae2670311/R/missense.R)。

## 9. 单卡 H200 模拟 chr21 基准

[为什么能提速](#为什么能提速)一节列出了计算量、计时和资源差异。

在 345,967 名模拟个体、13,733,596 个物理位点的 chr21 上进行测试。保留 MAC ≥ 20 的 1,081,797 个单点和 2,562 个集合，最大集合有 9,944 个变异。两类表型各 16 列，先连续后二分类，各自拟合。表型和协变量完整，模拟年龄、性别、20 个主成分与截距共 23 列。使用 Beta(1,25) 和 Beta(1,1) 权重，无亲缘矩阵或功能分数加权。

下面的命令以已经生成的完整模拟目录为输入。将 `SIM` 指向包含 `prepared/` 与 `inputs/` 的目录。小预设可用同一入口验证功能，数据分布和耗时会不同。正式计时使用本机临时盘的新索引，编译缓存目录也是全新的。

```bash
SIM=./simulation
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WGS_FAST_CACHE="$PWD/native_cache"
export WGS_SPA_CACHE="$WGS_FAST_CACHE"
time python -m fudan_wgs_toolkit.fast_glm \
  --prepared-directory "$SIM/prepared" --chromosome 21 \
  --covariate-csv "$SIM/inputs/covariates.csv" \
  --continuous-csv "$SIM/inputs/continuous_phenotypes.csv" \
  --binary-csv "$SIM/inputs/binary_phenotypes.csv" \
  --index-directory "$PWD/index_chr21" --output-directory "$PWD/results_chr21" \
  --threads 28 --device 0 --mode stable
```

实测机器使用一张共享 H200、Xeon Platinum 8558、PyTorch 2.10.0a0 和 CUDA 13.0。主工作池 28 个线程，另有输入输出等辅助线程。通用入口基线使用 8 个 CPU 线程，采用 TF32 和 FP32 混合计算。原版 R 3.6.1、STAAR 和 STAARpipeline 0.9.9 使用原生双精度，每个表型分配 1 个 R 进程。各列均为秒。

| 分析 | 0.14.0 通用入口 | 原版 R | 0.15.0 快速入口 |
| --- | ---: | ---: | ---: |
| 连续型 16 列 | 10,088.67 | 14,295.87 | 122.83 |
| 二分类 16 列 | 5,953.84 | 61,273.73 | 64.17 |

**从现有 prepared 开始，两批共 254.08 秒。** 其中新建和核验共享索引 60.11 秒，两批分析合计 187.00 秒，进程启动、切换和退出等用时 6.97 秒。计入首次本地内核编译、各批索引复验、零模型、全部检验、压缩 CSV、二进制输出及文件摘要。索引约 52.57 GiB，建索引阶段主机进程峰值 73.25 GiB。单次实测未清空操作系统页缓存。环境部署、模拟数据生成、事后独立验证耗时另计。原版 R 时间包含成功分片和会话启动，二分类共三次会话，排除中断和等待。共用的 CSC 矩阵导出另耗 832.29 秒。

总计配对 35,422,848 个 P 值，包含 17,902,512 个连续型检验和 17,520,336 个二分类检验。与原版 R 在 P < 0.05 的判断分歧从 29 项降至 0，P < 5×10⁻⁸ 时仍为 0。两类绝对 log₁₀ P 差的第 99 百分位分别为 3.23×10⁻¹² 与 1.79×10⁻¹²。二分类 838,058 个单点进入 SPA，与原版逐项一致。

连续型的 81,984 个基础 SKAT 中有 131 项采用近均值积分。与原版 R 的绝对 log₁₀ P 差达到 0.01 的 72 个结果由 35 个基础 SKAT、35 个对应 STAAR-S、1 个 ACAT-O 和 1 个 STAAR-O 组成。独立地从稀疏剂量及协变量重建统计量和完整特征谱，用 Davies 积分复算这 35 项，新版全部更接近积分值，最大 P 值绝对差约为 1.11×10⁻⁹。原版 R 的最大 P 值绝对差为 0.05885。该复算仅针对选中的问题项。其他区域仍采用鞍点近似，另外 4 个曾跨过 0.05 的基础 SKAT 与 Davies 的最大 P 值绝对差约为 0.00166。

此次验证衡量模拟数据上的软件数值一致性与速度。实际队列有样本缺失、亲缘关系或其他权重时，需按其模型重新评估。

## 为什么能提速

从同一份模拟 `prepared` 开始，0.14.0 两个通用入口合计 16,042.50 秒，0.15.0 一次命令完成两批共 254.08 秒，实测提速 **63.1 倍**。两次都使用一张 H200，每类都同时处理 16 个表型。下面按实际工作量解释差异。

### 连续型只分解一次与表型无关的矩阵

旧版已在 16 个表型间共享基因型、协变量交叉项和部分分数计算。最耗时的两步仍逐表型进行。旧版的计时记录中，集合协方差和特征谱及尾概率阶段各执行 40,992 次，在 CUDA 流上分别记录约 3,868 秒和 3,034 秒。这些阶段可能与其他工作重叠。

设一个集合的均值填补基因型矩阵为 `G`，协变量设计矩阵（含截距）的正交基为 `Q`。当所有表型的样本、顺序和协变量相同，且样本独立时，投影后的基因型交叉乘积可以写成

```text
K = GᵀG − (GᵀQ)(GᵀQ)ᵀ
```

对给定权重对角矩阵 `D`，第 j 个连续表型的零模型残差方差为 `φⱼ`。其加权协方差为 `φⱼ D K D`，每个特征值也只需乘以 `φⱼ`。因此可以先求出 `D K D` 的完整特征谱，再按各表型的残差方差缩放。每个表型仍有自己的残差、分数、检验统计量和 P 值。

| 连续型工作量 | 0.14.0 通用入口 | 0.15.0 快速入口 |
| --- | ---: | ---: |
| 构造集合投影交叉乘积 | 2,562 × 16 = 40,992 | 2,562 |
| 两种权重的完整特征谱 | 40,992 × 2 = 81,984 | 2,562 × 2 = 5,124 |
| 基础 SKAT 检验 | 81,984 | 81,984 |

特征谱数量统计实际求解的矩阵，一次批量调用可以求多个谱。新版保留全部特征值。最大集合含 9,944 个变异，这类大矩阵的重复分解尤其耗时。二分类每列的拟合概率和工作权重不同，需要逐表型投影，不能套用上述缩放关系。

### 单点和二分类少搬运数据，减少重复计算

- **共享稀疏索引**　首次从模拟容器中解码并校验一次，分别为单点和集合建立按列存储的稀疏索引。两批分析共用基因型索引，各自验证输入并拟合模型。索引不保存任何关联结果。
- **稀疏分数计算**　零剂量对交叉乘积的贡献为零。[CUDA 内核](../fudan_wgs_toolkit/fast_glm/fast_sparse.cu)直接按非零剂量和缺失记录累加，缺失处使用位点均值。每批最多 16,384 个单点，避免为整批位点展开全样本稠密矩阵。连续型单点阶段实测 10.29 秒，二分类 48.61 秒。
- **二分类阈值与 SPA**　旧版已经按阈值筛选，另记录到 3,248 次阈值复算调用。新版直接用 FP64 分数和方差筛选，只对入选项展开投影剂量，每批最多 2,048 个单点候选，由 [CUDA SPA 内核](../fudan_wgs_toolkit/fast_glm/fast_spa.cu)并行计算双尾概率。本次 838,058 个单点和 4,028 个负担检验进入 SPA，均无失败。
- **数值稳定性**　稳定模式校正了 SPA 反向指数计算中的对数项及二阶导数。在相同的 12,667 个候选上，兼容溢出分支用时 12.69–12.75 秒，稳定分支用时 0.52–0.58 秒，输出逐项相同。这是开发期间的一组相同输入对照，不能将该比例外推至全部二分类分析。连续型只对靠近均值的 131 项 SKAT 启用 Imhof 积分。

### CPU 和 GPU 并行处理不同大小的集合

[计算引擎](../fudan_wgs_toolkit/fast_glm/fast_engine.py)优先准备大集合。CPU 用稀疏交叉乘积构造矩阵并处理 2,389 个小集合的完整谱。超过 1,536 个变异的 173 个集合交由 GPU 分解，耗时约 101.08 秒。CPU 还可在 GPU 做单点检验时准备集合，在集合计算时并行压缩和写出单点结果。子阶段时间存在重叠，不能直接求和。

**63.1 倍是整套流程的实测比值**，包含算法、索引格式、调度和资源配置的共同影响。旧版使用 8 个 CPU 线程，新版主工作池为 28 个线程，另有辅助线程。新版分数、谱分解与尾概率使用 FP64。没有逐项固定其余条件做全量测试，无法给各项改动分配独立的提速倍数。若表型间样本不同、模型含亲缘矩阵或启用额外功能权重，需要重新验证矩阵能否共享和实际耗时。
