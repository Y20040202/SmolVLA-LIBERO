# SmolVLA 实验结果与证据

任务为 `libero_spatial_0`，基座为 `lerobot/smolvla_libero` 快照 `a24f1f3`。D13 的 100 步 LoRA 用于验证短训和权重重载。D15 两组同预算训练用于比较指令增强的影响。[基座记录](../evidence/d12/baseline-20261130-203507/checkpoint.txt) · [增强实验配置](d15-prompt-ablation.md)

## D13 · 训练完成与权重落盘

数据分为 36 条训练轨迹和 9 条验证轨迹。LoRA 训练完成 100 步，第 100 步记录的 loss 为 `0.142`，可训练参数为 `742656 / 450788832`，约 **0.165%**。D14 的独立进程成功加载了保存的 adapter。[分组](../evidence/d13/split.json) · [训练日志](../evidence/d13/lora-smoke-20261201T061550723734Z/train.log) · [adapter 记录](../evidence/d13/lora-smoke-20261201T061550723734Z/adapters.json) · [重载日志节选](../evidence/d14/pilot-audit-excerpt.txt)

## D14 · 公开基线与 D13 LoRA

先在初态 0、1 上核验 LoRA 重载，再扩展到初态 `0..9`、seed `1000..1009`。两组实际初态清单逐行一致，公开基线与 LoRA 均为 **10/10**。[公开基线初态](../evidence/d14/paired10-20261201-143558/baseline-initial-states.txt) · [LoRA 初态](../evidence/d14/paired10-20261201-143558/lora-initial-states.txt) · [公开基线结果](../evidence/d14/paired10-20261201-143558/baseline/eval_info.json) · [LoRA 结果](../evidence/d14/paired10-20261201-143558/lora/eval_info.json)

代表回放使用相同的初态 0。[公开基线回放](../evidence/d14/paired10-20261201-143558/baseline/videos/libero_spatial_0/eval_episode_0.mp4) · [LoRA 回放](../evidence/d14/paired10-20261201-143558/lora/videos/libero_spatial_0/eval_episode_0.mp4)

## D15 · 固定权重的指令敏感性

使用同一个 D13 adapter，在初态 `0..9`、seed `1000..1009` 上逐一对比两句指令。评测日志记录了真实传入预处理器的文本和初态，控制方式、相机映射及动作执行长度一致。

| 指令 | 成功数 |
| --- | ---: |
| `pick up the black bowl between the plate and the ramekin and place it on the plate` | **10/10** |
| `Place the black bowl that is between the plate and the ramekin onto the plate.` | **7/10** |

改写组初态 **2、4、8** 从成功转为失败。回放中，初态 2 的碗停在盘子左上沿附近，初态 4 多次接近碗口但未形成稳定搬运，初态 8 到达盘边后再次接触并将碗带离。回放观察用于定位可见的失效阶段。[逐初态结果](../evidence/d15/original-rewrite-pairs.csv) · [输入与成功率日志节选](../evidence/d15/prompt-audit-excerpt.txt)

![改写组初态 2、4、8 的回放关键帧及取帧时刻](../evidence/d15/rewrite-failure-frames.jpg)

| 初态 ID | 成功回放 | 失败回放 |
| ---: | --- | --- |
| 2 | [原句](../evidence/d15/prompt-20261201-144715/original/videos/libero_spatial_0/eval_episode_2.mp4) | [改写](../evidence/d15/prompt-20261201-144715/rewrite/videos/libero_spatial_0/eval_episode_2.mp4) |
| 4 | [原句](../evidence/d15/prompt-20261201-144715/original/videos/libero_spatial_0/eval_episode_4.mp4) | [改写](../evidence/d15/prompt-20261201-144715/rewrite/videos/libero_spatial_0/eval_episode_4.mp4) |
| 8 | [原句](../evidence/d15/prompt-20261201-144715/original/videos/libero_spatial_0/eval_episode_8.mp4) | [改写](../evidence/d15/prompt-20261201-144715/rewrite/videos/libero_spatial_0/eval_episode_8.mp4) |

## D15 · 同预算的指令增强

两组各从 D12 基座开始，配置均为 batch 16、1000 步、LoRA rank 16 和 alpha 16。训练回合与采样顺序按脚本核对。对照组使用原句，增强组在线混入同义改写，将上表的测试改写留在评测侧。

| 实验目录 | 训练组 | 原句保留设置 | 实际原句采样 | 原句 | 留出改写 |
| --- | --- | ---: | ---: | ---: | ---: |
| `ablation-9dazlq6k` | 只用原句 | 100% | 100% | 9/10 | 7/10 |
| `ablation-9dazlq6k` | 加入改写 | 25% | 4122/15988（25.78%） | 8/10 | 9/10 |
| `ablation-5qxypnlx` | 只用原句 | 100% | 100% | 9/10 | 7/10 |
| `ablation-5qxypnlx` | 加入改写 | 50% | 8032/15988（50.24%） | 8/10 | **10/10** |

末轮相对同预算对照，留出改写 **+30 个百分点**，恢复初态 `2、4、8`，改写侧成功转失败为零。原句 **−10 个百分点**。原句失败的初态分别为对照组 `2`、25% 增强组 `4、6`、50% 增强组 `2、4`。两轮配置除原句保留概率外一致，对照组的采样文件和逐初态结果一致。这些数字描述一个任务、一条留出改写与十个配对初态。[25% 原始配对表](../evidence/d15/ablation-9dazlq6k/paired-results.csv) · [50% 原始配对表](../evidence/d15/ablation-5qxypnlx/paired-results.csv)

## 原始证据与复现

服务器原始文件已归档。仓库同时保留了早期终端转录以及从日志提取的 D15 配对表，便于快速对照。

| 实验 | 原始配置与结果 |
| --- | --- |
| D13 100 步短训 | [启动参数](../evidence/d13/lora-smoke-20261201T061550723734Z/command.json) · [训练日志](../evidence/d13/lora-smoke-20261201T061550723734Z/train.log) · [adapter 记录](../evidence/d13/lora-smoke-20261201T061550723734Z/adapters.json) |
| D14 10 对闭环评测 | [原始目录](../evidence/d14/paired10-20261201-143558) |
| D15 原句与留出改写 | [原始目录](../evidence/d15/prompt-20261201-144715) · [原句评测](../evidence/d15/prompt-20261201-144715/original/eval_info.json) · [改写评测](../evidence/d15/prompt-20261201-144715/rewrite/eval_info.json) |
| D15 增强组 25% | [计划](../evidence/d15/ablation-9dazlq6k/plan.json) · [实测汇总](../evidence/d15/ablation-9dazlq6k/summary.json) · [逐回合表](../evidence/d15/ablation-9dazlq6k/paired-results.csv) |
| D15 增强组 50% | [计划](../evidence/d15/ablation-5qxypnlx/plan.json) · [实测汇总](../evidence/d15/ablation-5qxypnlx/summary.json) · [逐回合表](../evidence/d15/ablation-5qxypnlx/paired-results.csv) |

[运行入口](../scripts/d15_train_ablation.py) · [同步命令](../README.md#仓库与证据同步)
