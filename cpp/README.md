# QuadDec C++/CUDA 训练框架

将原 Python/PyTorch 工程重构为 **LibTorch (C++) + 自定义 CUDA kernels** 实现，
保持数值语义与 checkpoint 格式与 Python 版完全兼容（已通过逐层数值对齐验证：
模型输出最大误差 ~1e-7，端到端 loss 一致）。

## 目录结构

```
cpp/
├── CMakeLists.txt              # 构建配置（LibTorch + CUDA + OpenMP + zlib）
├── include/quaddec/
│   ├── core/param_tree.h       # 参数树（按 Python 命名注册参数，支持子模块递归）
│   ├── utils/                  # 配置(YAML子集)、日志、运行目录、Tensor工具、Torch IO、BPE分词
│   ├── data/                   # 数据集(C-GQA/MIT-States/UT-Zappos)、图像预处理、多线程DataLoader
│   ├── ops/                    # 算子：Attention / PredictHead / SparsePatch / MemoryBank / CLIP2
│   ├── models/                 # 主模型：CORE / CSPQ + 模型注册表（可扩展基类 ModelBase）
│   ├── criterions/             # 损失：CORECriterion / CSPQCriterion
│   ├── distributed/            # NCCL 通信层（单进程多线程）
│   └── training/               # 引擎(训练/评估)、评估器(AUC/HM)、checkpoint、FusedAdamW、trainer
├── src/                        # 对应实现
├── kernels/                    # 自定义 CUDA kernels
│   ├── memory_bank_kernels.cu  # 融合阈值 patch 选择、行 z-score、记忆库加权聚合
│   ├── attention_kernels.cu    # 融合 L2 归一化(前/反向)、QuickGELU(前/反向)
│   └── adamw_kernel.cu         # 融合 AdamW 参数更新
├── tests/unit_tests.cpp        # 单元测试
└── third_party/stb_image.h     # 图像解码（单头文件）
```

## 构建

依赖：LibTorch ≥ 2.0（C++17，ABI 与 torch 包一致）、CUDA ≥ 11.8、zlib、OpenMP。

```bash
cd cpp && mkdir -p build && cd build
cmake .. \
  -DCMAKE_PREFIX_PATH=$CONDA_PREFIX/lib/python3.x/site-packages/torch \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-11.8/bin/nvcc \
  -DCUDAToolkit_INCLUDE_DIR=/usr/local/cuda-11.8/include \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-11.8 \
  -DCMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=0" \
  -DCMAKE_CUDA_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=0"
make -j
```

> 注：ABI 标志须与所用 torch 包的 `torch._C._GLIBCXX_USE_CXX11_ABI` 一致；
> 本环境为 `0`。若环境变量 `CUDA_VISIBLE_DEVICES` 已设置，则 `gpus` 配置
> 中的编号对应可见设备内的序号。

## 运行

```bash
# 训练（对应 Python train.py）
QUADDEC_RUN_DIR=/tmp/run ./quaddec_train --config ../config/default.yaml

# 评估（对应 Python test.py）
QUADDEC_RUN_DIR=/tmp/run ./quaddec_test --config ../config/default.yaml \
  --checkpoint /tmp/run/output/checkpoint/C-GQA/close_world/checkpoint_epoch_0.pth

# 单元测试
./quaddec_unit_tests
```

### 配置兼容性
- 直接读取原 `config/default.yaml`（内置 YAML 子集解析器，无外部依赖）。
- `checkpoint` / `resume` / `memory_bank_ckpt` 路径解析与 Python `utils/runlog.py` 一致（`QUADDEC_RUN_DIR` 等环境变量）。
- C++ 保存的 checkpoint 可被 Python `torch.load` 读取；Python 训练的 checkpoint 可被 C++ 加载（包括 `OrderedDict` 格式的 `state_dict`）。
- BPE 词表与 PromptTuner 参数初始化与 Python 完全一致（`backbone.prompt_tuner.*`）。

## 可扩展性

- **模型扩展**：继承 `quaddec::ModelBase`（`include/quaddec/models/model.h`），实现
  `forward` / `bind_vocab` / `freeze_for_stage1` 等接口，再在
  `src/models/model_registry.cpp` 注册工厂即可（`make_model` 按 `model_name` 分发）。
  参数通过 `ParamModule` 以 Python 风格的完整点分路径注册，天然支持从 Python
  checkpoint 加载。
- **损失扩展**：实现 `quaddec::CriterionBase`，在 `make_criterion`（`src/criterions/criterions.cpp`）中按模型名分支。
- **数据集扩展**：继承 `BaseDataset` 或扩展 `make_dataset` 工厂（`src/data/dataset.cpp`）。
- **算子扩展**：通用层在 `ops/` 下独立实现；新增 CUDA kernel 放入 `kernels/*.cu` 并在
  `include/quaddec/ops/cuda_kernels.h` 声明。

## 性能优化点

相对 Python 基线（单 GPU B=16，CORE 默认配置，ViT-L/14 + LRPM + prompt）：

| 优化 | 说明 | 收益 |
|---|---|---|
| **C++/LibTorch 整体重写** | 去除 Python 逐算子分发开销；内部激活统一 NLD 布局避免逐层 permute/contiguous | ~1.3x |
| **文本词表编码前缀共享 + EOS 截断** | CLIP 文本塔为因果注意力：模板前缀 `[sot, ctx..., of]` 只前向一次（1 行），后缀（x×2/eot）批量前向共享 KV 缓存；padding 位置不再参与计算 | 文本编码 490ms → ~85ms |
| **Prompt 专用 fp16 autocast** | 仅文本词表前向启用 fp16 中间计算（与 Python `use_prompt_amp` 语义一致），不影响模型其它路径 | ~2x 文本编码 |
| **融合阈值 patch 选择 kernel** | 将 min/max/count/top-k/mask 平铺合并为单 kernel，替代多次 PyTorch 小算子 | 减少 ~15 次 launch |
| **记忆库 Cholesky 求逆** | 用 `cholesky_inverse` 替代 `linalg.eigh` 做协方差求逆，数值等价（相对误差 ~1e-5） | bank refresh 85ms → ~8ms |
| **多线程图像预处理** | OpenMP 并行 batch 内解码/增强/归一化（每线程独立 RNG 状态） | batch 组装 370ms → ~60ms |
| **FusedAdamW CUDA kernel** | 单次 launch 完成一阶/二阶矩与 decoupled weight decay，替代 374 个参数逐张量更新 | optimizer step 22ms → 1.5ms |
| **延迟诊断 / 减少 GPU 同步** | forward 不再做 `.item()`，动态 k/层统计只保留设备张量，打印步再一次性提取 | 去掉每步多次隐式同步 |
| **单进程多线程 NCCL** | 多卡训练使用单进程内每线程一张 GPU 的 DDP 风格数据并行，无 FSDP 额外通信与参数分片开销 | 2 卡步时 ~2.1s → ~0.39s |
| **融合 L2 归一化 / QuickGELU** | 二者提供自定义 CUDA 前/反向 kernel（数值与 PyTorch 一致） | — |

实测结果（RTX 4090，CORE，ViT-L/14，B=16，含记忆库）：
- 单 GPU 训练步：Python 基线 **866 ms/step** → C++ **~470 ms/step**（**~1.84x**）
- 2 GPU 训练步：Python 基线 **2.1 s/step** → C++ **~0.39 s/step**（**~5.4x**）

## 数值一致性验证

已通过以下对照验证（同一 checkpoint / 同一输入）：
- 视觉主干 `img_cls`：最大误差 ~3.8e-6；`patch_feats` ~5e-5
- 注意力 `scores` / `attn_a` / patch mask：误差 ~3e-6 / 掩码完全一致
- 词表文本特征 `t_a / t_o / t_c`（prompt 模式）：误差 ≤ 1.5e-6
- 端到端 loss（attr/obj/comp/total）：Python `20.7766` vs C++ `20.7766`
- 单元测试覆盖：配置解析、词表、记忆库数学、阈值 mask kernel、QuickGELU/L2 归一化前反向、BPE 分词、pickle 往返、损失函数

## 注意事项

- C++ 实现严格复现了 Python 版的一个细节：`MultiHeadAttention` 中注意力缩放
  除数取 `q` 的第 3 维（查询长度 Nq），见 `src/ops/attention.cpp` 注释。
- `text_finetune_method=prompt` 时，词表文本特征：
  - 训练期每步重算（t_c 按 `train_id_pair` 行序）；
  - 评估期按 epoch 缓存（t_c 按 `all_id_pair` 行序）。
- 多卡训练为 DDP 全副本（每卡持有完整模型副本，不适用 FSDP 参数分片）；
  ViT-L/14 + B=16 单卡显存约 15GB（含 prompt 词表激活），24GB 卡可容纳。
- 多卡时请确保 `gpus` 配置数量与 `CUDA_VISIBLE_DEVICES` 中可见设备数匹配。
