# Telecom 轻量级记忆选择器 SFT

在 MemComposer 项目根目录运行。训练输入来自已发布的 Qwen Telecom Parquet 和记忆库。模型只接收用户开场白向量、10 条候选的 digest 向量及窗口内排名。真实任务结构仅供离线制标、划分和指标统计使用。

## 运行

```bash
cd /data1/xuyining/MemComposer
conda activate memcomposer
python -m memory_selector.prepare
CUDA_VISIBLE_DEVICES=0 bash memory_selector/run_sft.sh
python -m memory_selector.predict --checkpoint memory_selector/checkpoint/best_validation_f1.ckpt
```

[run_sft.sh](run_sft.sh) 在同一张卡上依次执行编码和训练。默认用 GPU 0，编码时通过 Accelerate 将 GPU 上的权重限制到约 10 GiB，超出部分放在 CPU。可通过 EMBED_GPU_GIB 调整。已有缓存会复用。输出日志、训练配置和每轮指标在 memory_selector/runfile/，三个 checkpoint 在 memory_selector/checkpoint/。如已有训练结果，脚本会停止以防覆盖。

编码需要已有的 **Qwen3-Embedding-8B** 权重。也可以在已有兼容服务上运行以下命令代替本地编码。服务应使用同名模型、LAST pooling、4096 维输出，且支持完整输入。请仅向可信服务发送数据。

```bash
python -m memory_selector.embed --url http://127.0.0.1:8012/v1
```

本地方式用 Transformers 加载本地权重，左侧填充、不截断，取最后一个有效 token 后做 L2 归一化。显存不足可减小 `--batch-size`，默认 8。离线编码结束即可释放编码模型。训练和预测只读缓存，不调用 GLM 或下游模拟器。可用 `CUDA_VISIBLE_DEVICES` 指定 GPU，或用 `--device cpu` 在 CPU 上运行。

## 数据和输出

以下是直接调用各 Python 模块时相对 `runs/memory_selector/` 的默认路径。上面的脚本使用 `--out memory_selector/checkpoint --log-dir memory_selector/runfile` 覆盖训练输出路径。如需切换数据根目录，设置 `MEMCOMPOSER_DATA`。自定义预处理输出目录用 prepare 的 `--out` 和其他命令的 `--data` 配合。训练和预测不会覆盖已有实验，重复运行时请指定新的 `--out`，并在预测时传入相应的 `--checkpoint`。

| 文件 | 内容 |
|---|---|
| data/split.json | seed 42 的任务 ID 列表，按子任务数分层 |
| data/train.jsonl | 42 题 × 4 条开场 × 2 个窗口，共 336 行 |
| data/validation.jsonl | 11 题 × 4 条开场 × 2 个窗口，共 88 行 |
| data/test.jsonl | 官方 val.parquet 的 40 题，只保存预测输入和索引元数据，无监督标签 |
| embeddings.npz | 按编码文本的 SHA-256 去重的 FP32 向量。仅新增或变更的文本需要重新编码。换模型版本时请另指定缓存路径 |
| sft/config.json | 超参数和参与训练、验证的任务 ID |
| sft/metrics.jsonl | 每轮的训练集和验证集 Window 0 指标 |
| sft/best_validation_f1.ckpt | 验证 Window 0 的 Micro Set F1 最高，平分保留最早一轮 |
| sft/best_validation_loss.ckpt | 同一验证子集的每个有效动作平均损失最低 |
| sft/last.ckpt | 最后完成的一轮，三个 checkpoint 都含模型、优化器、轮次、配置和指标 |
| test_selections.jsonl | 默认用最佳 F1 权重贪心预测。输出窗口内升序索引与对应 folders，可交给原执行器 |

训练任务来自原 train.parquet 的 53 题，不补充被过滤的 21 题。Easy / Medium / Hard 在训练集各 21 / 14 / 7 题，验证集各 6 / 4 / 1 题。全部开场和窗口随任务一起划分。保留官方完整记忆库，验证任务的历史经验仍可供其他任务检索。这是固定记忆库下对未参与监督训练的查询任务的验证。预处理核对同题排除及每个来源任务在两个窗口合计最多贡献两条记忆。

复用 [Set Cover](../training/tau2_qwen/train74_setcover.py) 的精确枚举，依次最大化子任务覆盖、最小化条数、最小化排名和、按升序排名元组决胜。转换为 0–9 的局部索引，空集会报错。窗口 0 和 1 均使用 local_index / 9。rank_offset、window、任务 ID、coverage_masks 和 gold_indices 都不进入候选特征。

查询遵循 [检索指令](../memory_bank/tau2/retrieve.py)，摘要使用每条记忆的完整 digest.txt 去除首尾空白。index.npz 只有历史开场向量，不适合作为摘要或带指令的查询缓存。所有输入先用冻结的编码器独立计算，训练期间只读取 train 和 validation 的样本。测试集不参与模型选择。

## 训练与评估约定

- [模型](model.py)参考 vcahce_share 的 SegmentPointerPolicy，采用共享投影和 LayerNorm、1025→256 融合、两层四头 Transformer、GRU 和指针解码，含 STOP 共 11 个动作。共 3,417,857 个可训练参数。
- 教师强制使用升序标签，掩码屏蔽已选项。STOP 为 10，填充为 -100，交叉熵按有效动作数平均。沿用参考项目的区别，第一步 STOP 参与训练损失，推理和采样至少选一条，最多十条。预测过程中不强制单调，注入前按检索顺序排列。
- `policy.select(..., greedy=False)` 保留可求梯度的 log_likelihood 和 entropy。Selection.indices 为原始解码顺序，应结合 selected_mask 排除填充值。Selection.sets() 返回已排序的有效集合。
- AdamW，学习率 1e-5，权重衰减 1e-4，批大小 32，梯度裁剪 1，最多 200 轮，连续 20 轮验证 F1 无严格改善时提前停止。验证只用 Window 0 的 44 行，避免让第二窗口影响选模。
- F1 按所有样本的交集计数汇总。single / multi 按监督标签条数划分。optimal_set_rate 允许等价组合，只要求达到相同最大覆盖率和最小条数。coverage 为逐样本子任务覆盖率的平均值。这些指标只用于观察，不改变训练目标。下游 Pass¹ 和 Pass⁴ 需另行评测。

## 测试

```bash
python -m unittest -v memory_selector.test_sft
```

单元测试只用合成张量和临时文件，不需要外部 API 或预训练权重。
