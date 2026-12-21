# Telecom 轻量级记忆选择器 SFT 与 RL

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

## 第二阶段 · Telecom RL

从 `memory_selector/checkpoint/best_validation_loss.ckpt` 加载第一阶段策略，重新初始化 AdamW。仅训练原有 3,417,857 参数的 Pointer Network。开场、候选池、冻结的向量和注入顺序均与 SFT 一致。可用 `--checkpoint PATH` 更换起点，或在独立输出目录加 `--from-scratch` 做无预热对照。

### 数据和目标

- 复用 `prepare` 的划分。训练 42 题 × 4 个开场 × 2 个窗口，两个窗口分别使用局部索引 0–9。验证仅取 11 题 × 4 个开场的第一个窗口。训练和选模均不读测试样本。RL 会丢弃伪标签及覆盖掩码。
- [rl.py](rl.py) 在同一开场和窗口内独立采样 8 次，温度 1，至少选 1 条。关闭 Dropout，保留原始动作顺序及有效 STOP 的梯度。注入执行器前按检索排名排序。不同路径即使得到同一集合，仍各自进入策略损失。
- [rl_trials.py](rl_trials.py) 复用 `glm_telecom` 和 `tau2_runner.run_one`，用 Qwen3-4B-Instruct-2507 执行、GLM-4.7 模拟用户。每个集合用相同的 8 个种子取任务成功率，训练每次最多 70 步，到上限记 0。一次更新内按任务、开场、有序记忆、种子和步数上限去重。相同集合组成的整组无需模拟。
- 按原始成功率过滤零方差组。每轮抽 16 个不同样本，最多 4 轮，按采样顺序收集前 8 个有效组。达到上限后用已收集的有效组更新，若为零则停止并保留诊断。每个更新重新采样，不跨更新复用奖励。
- 每条路径的奖励为 `R = 成功率 - 0.02 × max(0, k - 7)`，不加覆盖率、部分得分或文本格式惩罚。优势为 `A = R - mean_group(R)`，不除以标准差。最小化 `-mean(stop_gradient(A) × log_prob + 1e-4 × entropy)`，两项均按有效动作求和。每批单次 REINFORCE 更新，学习率 1e-5，梯度范数上限 1。
- 默认 30 次更新，每 5 步保存并验证。验证按贪心选择，每个开场用原有 4 个种子、100 步上限，按不含惩罚的 Pass¹ 选模，另报四次全成功的开场比例 Pass⁴。

### 运行方式与开销

先完成 SFT，保留原来的 `runs/memory_selector/data/`、`embeddings.npz` 和 checkpoint。离线测试不需要 API 或真实权重。

```bash
python -m unittest -v memory_selector.test_sft memory_selector.test_rl
bash memory_selector/run_rl.sh --help
```

以下训练和测试会调用付费 GLM。使用之前 Telecom 复现实验的环境和本地 `runfile/.env`。脚本会加载已有的 `runfile/settings.sh`，也可直接设置 `MODEL` 为本地 Qwen 执行器路径。默认启动本地 vLLM，端口 18231。复用已运行的同名执行器可设置 `RL_REUSE_EXECUTOR=1 RL_AGENT_PORT=端口号`。

先做小规模试跑，关闭验证。每轮最多 8 × 4 × 4 = 128 次模拟，不含重试。以下 3 步最多各采样两轮，累计预算 768 次。一次模拟可产生多轮 GLM 请求，模拟次数上限并非金额上限。

```bash
bash memory_selector/run_rl.sh --out runs/memory_selector/rl_pilot \
  --steps 3 --group-size 4 --trials 4 --batch 4 --gen-batch 8 \
  --max-rounds 2 --eval-every 0 --max-simulations 768
```

正式训练每轮去重前最多 16 × 8 × 8 = 1024 次模拟，每次验证最多 176 次。下例将累计模拟尝试次数限制在 5000，可能在完成 30 步前暂停。预算包含重试和验证。恢复时沿用原命令和输出目录，加 `--resume` 并按需提高累计上限。

```bash
bash memory_selector/run_rl.sh --out runs/memory_selector/rl --max-simulations 5000
# 仅在上次训练未完成且决定增加预算时运行
bash memory_selector/run_rl.sh --out runs/memory_selector/rl --resume --max-simulations 10000
```

[train_rl.py](train_rl.py) 每步原子保存 `last.ckpt` 和按步编号的 JSON 指标。每轮采样使用由训练步数、轮次和基础种子确定的随机种子。`groups_*.jsonl` 记录动作、集合、各次成败和优势，整组相同时成功率为 null。`trials.sqlite` 保存模拟进度，需与 checkpoint 一同保留。接口异常默认重试一次，仍失败则中止，恢复时复用该步已完成的模拟。恢复时不要更换向量、记忆库或执行器。若整步没有有效组，原配置重放会得到相同结果，应先检查日志和奖励，再另开实验。

仅在完成选模后单独运行官方 40 题。该命令另计 40 × 4 次有效模拟，沿用原评测重试逻辑，不计入训练预算。日志按 checkpoint 的 SHA-256 区分，可用同一命令恢复。关闭验证的试跑可以改用 `last.ckpt`。

```bash
bash memory_selector/run_rl.sh test40 runs/memory_selector/rl/best_validation_pass1.ckpt
```
