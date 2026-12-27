# BW1000 双卡 MedGemma 4B BF16 复现

本例用 R9、Torch-FL 和当前检出的 FlagGems 运行 VERL 全参数 SFT。验收对象是固定双卡原生 CUDA H100 基准的前 300 个优化器更新。每一步都要满足 `abs(BW1000 loss - H100 loss) / abs(H100 loss) < 0.02`。比较程序按日志原始数值判定，等于 2% 也计为超差。

## 准备环境与输入

使用同一节点上的两张独占 BW1000（gfx936，每卡 64 GiB）。在 Linux 下检出本分支，进入仓库根目录。启动器在子进程中加载 R9，优先导入当前检出的 `src/flag_gems`。Torch-FL 必须先于 PyTorch 初始化。固定版本为 Python 3.10、Torch 2.10.0+cpu、Torch-FL 22ba11d2、FlagTree 76201fd9（Triton 3.6.0）。主要依赖的精确版本见 `prepare_run.py`。

向实验提供者获取下列文件。

- `verl-nct-inputs.tar.gz` 和同名的 `.sha256` 文件。包内包含 VERL 0.7.0 定制训练源码、依赖、9,000 张 NCT 训练图像、1,000 张独立验证图像和对应清单。
- 初始 MedGemma 4B IT 目录，含两片 BF16 权重、索引、分词器和预处理配置。可以直接使用集群上已有的同版模型。
- `h100-reference.csv` 用于训练结束后的比对，列为 `step,loss,grad_norm,lr`。比较程序校验这份基准的 SHA-256。

在有写权限的目录准备输入。以下示例假设 `bundle` 指向收到的文件夹，`work` 指向新的工作目录。

```bash
bundle=/path/to/bundle
work=/path/to/work
mkdir -p "$work"
(cd "$bundle" && sha256sum -c verl-nct-inputs.tar.gz.sha256)
tar -xzf "$bundle/verl-nct-inputs.tar.gz" -C "$work"
(cd "$work/verl-nct" && sha256sum --quiet -c INPUTS.sha256)
export VERL_TRAIN_ROOT="$work/verl-nct"
export MEDGEMMA_MODEL=/path/to/medgemma-4b-it-modelscope
releases=/path/to/flagos/releases
export FLAGOS_ENV_SCRIPT="$releases/r9-boxing-compat-20261214-tfl22ba11d-fg6894fd34-science-20261222/activate.sh"
```

也可以将 `VERL_TRAIN_ROOT` 指向已有的原始双卡工程。其目录结构为 `source/verl`、`deps`、`data/images`、`data/manifests/{ready,train.parquet,validation.parquet}`。启动器核对训练入口、配置、模型文件、两个清单以及按清单顺序读取的全部图片。一次运行需要约 1.62 GiB 的标量表空间，另需预留编译缓存和日志空间。

## 运行与验收

在已分配双卡的作业内执行。使用作业可见的两个逻辑设备编号。直接使用设备时可将 `DCU_DEVICES` 显式设置成分配到的两个编号。输出目录必须为尚未创建的绝对路径。

```bash
export DCU_DEVICES="$ROCR_VISIBLE_DEVICES"
example=examples/hygon_medgemma_bf16
export RUN_STEPS=300
run="$work/bf16-300"
bash "$example/run.sh" "$run" &&
python3 -B "$example/compare.py" "$run/train.log" "$bundle/h100-reference.csv" "$run/errors.csv" --steps "$RUN_STEPS"
```

首次调试可将 `RUN_STEPS` 设为 1，并为正式验收指定新目录。输出表包含每步两端 loss、绝对误差、百分比相对误差、达标标记、梯度范数、学习率和 BW1000 步耗时。比较程序要求两个 rank 都完成 BF16、硬件和注册检查并正常退出。步数不符、重复或错序、非有限值、学习率偏差及任一步超差都会返回非零状态。完整 300 步的判据适用于这套输入和环境。

训练使用 FSDP FULL_SHARD、BF16 参数和 FP32 loss。全局 batch 为 16，每卡每个微批 1 张，序列长度 512，seed 为 42。学习率按原训练的两个 epoch 调度，在指定更新步数停止。采用 eager attention，LoRA 秩为 0。每次从初始权重启动，默认 `SKIP_FINAL_SAVE=1`，结尾用 16 条验证样本计算 val/loss。设置 `SKIP_FINAL_SAVE=0` 可请求原工程保存最终检查点。

## 实现与派发

- `FLAGGEMS_HYGON_BF16_TABLES` 由启动脚本在子进程内设置。Hygon 的精度实现使用 Triton，针对训练涉及的形状和类型保留指定的累加次序及 BF16 舍入。矩阵乘先筛选舍入边界附近的结果，再按 16 项分组重算候选值。此筛选针对实测负载，任意输入的逐位一致性需要另行验证。
- R9 配置中原有的 453 个 FlagGems 名称逐个检查，其中包括旧版 `lift` 与 `lift.out`。训练还会核对 22 个关键入口。原 Boxing 的 `mean.dim`、`convolution` 和 `native_layer_norm_backward` 通过 Torch-FL 的单算子开关指向 FlagGems。`convolution_backward` 和 `embedding_dense_backward` 由 FlagGems 注册到 PrivateUse1。`lift.out` 也直接绑定同一 FlagGems 实现，以便正确处理传入的输出缓冲区。
- `bootstrap.py` 在当前进程适配 FSDP 的 stream 类型，并校验队列 ID。`prepare_run.py` 在输出目录生成私有训练入口，保留 34 个语言层和最后 15 个视觉层的前向激活，前 12 个视觉层使用重算。
- `scalar-values.xz` 保存与训练样本无关的 FP32 标量函数值。四张表对应 rsqrt、tanh 近似 GELU 导数、非正输入的 exp 和归一化用 log。启动时离线解压并分别核对 SHA-256。可在匹配的原生 CUDA 环境使用 `python prepare_tables.py /path/to/tables --archive /path/to/scalar-values.xz --build-on-cuda` 重建。生成工具只使用数学自变量，基准 CSV 由独立的 `compare.py` 读取。

## 回归测试

离线检查可运行 `python3 -B examples/hygon_medgemma_bf16/test_reproduction.py`。单卡算子测试在已隔离的 BW1000 作业内，从仓库根目录执行下列命令。使用新的 shell 运行，避免继承其他派发覆盖设置。

```bash
(
    set -e
    unset PYTHONPATH FLAGOS_BACKEND_CONFIG FLAGOS_FORCE_BACKEND FLAGOS_DISABLE_FLAGGEMS_PY
    for key in "${!FLAGOS_OP_@}"; do unset "$key"; done
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    source "$FLAGOS_ENV_SCRIPT"
    export PYTHONPATH="$PWD/src:${PYTHONPATH:+$PYTHONPATH:}$VERL_TRAIN_ROOT/deps"
    export FLAGGEMS_HYGON_BF16_TABLES="$work/test-tables"
    export FLAGOS_OP_mean__dim=flaggems FLAGOS_OP_convolution=flaggems
    export FLAGOS_OP_native_layer_norm_backward=flaggems
    python -B examples/hygon_medgemma_bf16/prepare_tables.py "$FLAGGEMS_HYGON_BF16_TABLES"
    check() {
        python -B -c 'import torch_fl, flag_gems, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' -p no:cacheprovider "$@"
    }
    check -q tests/test_hygon_medgemma_bf16.py --ref cpu
    check -s benchmark/test_hygon_medgemma_bf16_perf.py --mode operator --warmup 50 --iter 200
    unset FLAGGEMS_HYGON_BF16_TABLES FLAGOS_OP_mean__dim FLAGOS_OP_convolution FLAGOS_OP_native_layer_norm_backward
    check -q tests/test_hygon_medgemma_bf16.py --ref cpu
)
```
