# D15 · 指令增强单变量实验

沿用 D13 实际运行时保存的 36 条训练轨迹、LIBERO 数据版本和 D12 公布的基座快照。两组从同一基座分别训练 LoRA，设置均为 batch size 16、1000 步、rank 16、alpha 16、峰值学习率 `1e-4`、seed 1000。

| 训练组 | 输入文本 |
| --- | --- |
| control | 原始任务文本 |
| augmented | 每个训练样本有 25% 概率保留原文，75% 在七条同义指令内均匀抽样 |

训练钩子在文本分词前检查实际 episode、任务号和文本。脚本拒绝将 D15 的另行保留句送入训练，并校验两组每一步采样的帧 ID 和 episode ID。增强使用独立的随机数生成器。数据读取保留每轮末尾不足 16 的批次，`summary.json` 记录实际采样数和尾批数量。两组训练完成后分别用原句和保留句评测，核对实际输入和初态 ID `0..9`，seed 为 `1000..1009`。

```bash
"$HOME/miniconda3/envs/smolvla070/bin/python" -u scripts/d15_train_ablation.py
```

脚本在服务器原项目的 `evidence/d15/ablation-*/` 下保存冻结分组、完整参数、实际采样、训练日志、权重和配对回放。查看 `paired-results.csv` 和 `summary.json`。中断后用 `--run-dir` 指向开头打印的绝对路径，已完成的训练和评测会复用。

先对比两个 1000 步组的改写成功率，再核对增强组的原句成绩和成功转失败的初态。100 步 D13 的 D15 结果作为历史参照。D15 的改写已经在历史评测中观测过，此处用作固定回归指标。额外的独立泛化评估需另留新句和新初态。

代码默认原句保留概率为 25%。复现有不同采样比例的历史实验时，从对应运行的 `plan.json` 取 `original_probability`，让 `training_batch()` 的抽样阈值和写入 `plan.json` 的值一致，然后使用新运行目录。核对实际比例时用 `summary.json` 中 `prompt_counts["0"]` 除以该组总采样数。[25% 实测计划](../evidence/d15/ablation-9dazlq6k/plan.json) · [50% 实测计划](../evidence/d15/ablation-5qxypnlx/plan.json) · [两轮原始结果](smolvla-results.md#d15--同预算的指令增强)
