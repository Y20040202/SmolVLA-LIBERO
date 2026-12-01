# SmolVLA 实验结果与证据

任务为 `libero_spatial_0`，基座为 `lerobot/smolvla_libero` 快照 `a24f1f3`。D13 的 100 步 LoRA 用于验证短训和权重重载。D15 两组同预算训练用于比较指令增强的影响。[基座记录](../evidence/d12/baseline-20261130-203507/checkpoint.txt) · [增强实验配置](d15-prompt-ablation.md)

## D13 · 训练完成与权重落盘

从固定任务的 36 条训练轨迹训练到第 100 步。服务器终端报告 `End of training` 并打印 adapter 目录。D14 的独立进程评测确认成功加载该 adapter。[训练完成记录](../evidence/d13/reported-training.json) · [重载日志节选](../evidence/d14/pilot-audit-excerpt.txt)

## D14 · 公开基线与 D13 LoRA

先在初态 0、1 上核验 LoRA 重载，再扩展为 10 对初态。扩展评测两组均为 **10/10**。运行命令比对两组实际使用的初态后打印了结果目录。[配对成绩记录](../evidence/d14/reported-paired-results.csv)

## D15 · 固定权重的指令敏感性

使用同一个 D13 adapter，在初态 `0..9`、seed `1000..1009` 上逐一对比两句指令。评测日志记录了真实传入预处理器的文本和初态，控制方式、相机映射及动作执行长度一致。

| 指令 | 成功数 |
| --- | ---: |
| `pick up the black bowl between the plate and the ramekin and place it on the plate` | **10/10** |
| `Place the black bowl that is between the plate and the ramekin onto the plate.` | **7/10** |

改写组初态 **2、4、8** 从成功转为失败。回放中，初态 2 的碗停在盘子左上沿附近，初态 4 多次接近碗口但未形成稳定搬运，初态 8 到达盘边后再次接触并将碗带离。回放观察用于定位可见的失效阶段。[逐初态结果](../evidence/d15/original-rewrite-pairs.csv) · [输入与成功率日志节选](../evidence/d15/prompt-audit-excerpt.txt)

![改写组初态 2、4、8 的回放关键帧及取帧时刻](../evidence/d15/rewrite-failure-frames.jpg)

## D15 · 同预算的指令增强

两组各从 D12 基座开始，配置均为 batch 16、1000 步、LoRA rank 16 和 alpha 16。训练回合与采样顺序按脚本核对。对照组使用原句，增强组在线混入同义改写，将上表的测试改写留在评测侧。

| 实验目录 | 训练组 | 原句 | 留出改写 |
| --- | --- | ---: | ---: |
| `ablation-9dazlq6k` | 只用原句 | 9/10 | 7/10 |
| `ablation-9dazlq6k` | 加入改写 | 8/10 | 9/10 |
| `ablation-5qxypnlx` | 只用原句 | 9/10 | 7/10 |
| `ablation-5qxypnlx` | 加入改写 | 8/10 | **10/10** |

末轮相对同预算对照，留出改写 **+30 个百分点**，恢复初态 `2、4、8`，改写侧成功转失败为零。原句 **−10 个百分点**。这些数字描述一个任务、一条留出改写与十个配对初态。两轮的采样比例和训练帧计数以各自的原始 `plan.json` 和 `summary.json` 为准。[终端汇总转录](../evidence/d15/reported-ablation.csv)

## 原始证据与复现

上面的 D15 原句／改写逐回合表从评测日志提取。D13–D14 和两轮增强的 `reported-*` 文件转录实测终端输出。服务器原项目的证据目录保留完整日志和回放。

| 服务器目录 | 同步后核对 |
| --- | --- |
| `evidence/d13/lora-smoke-20261201T061550723734Z/` | `command.json`、`train.log`、`adapters.json` |
| `evidence/d14/paired10-20261201-143558/` | 两组 `eval_info.json`、初态清单与代表性回放 |
| `evidence/d15/ablation-9dazlq6k/` 和 `ablation-5qxypnlx/` | `plan.json`、`summary.json`、`paired-results.csv` 和采样日志 |

[运行入口](../scripts/d15_train_ablation.py) · [同步命令](../README.md#仓库与证据同步)
