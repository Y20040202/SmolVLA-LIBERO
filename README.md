# SmolVLA-LIBERO

一、项目背景与目标

在具身智能桌面操作任务中，传统视觉模仿学习（如 ACT）通常只能针对单一固定任务工作，无法根据自然语言切换目标；而大型 VLA（7B+ 参数）又难以部署到消费级显卡或机器人边缘上位机。

本项目选用轻量级开源模型 SmolVLA（451M 参数） 与 LIBERO-Spatial 仿真基准，目标是打通一条完全可复现、可审计、可定量归因的端到端 VLA 研发闭环：

    在单张 RTX 4090 上打通双目相机 + 语言条件的闭环仿真推理；

    实现严格防泄漏的数据筛选、轻量化 LoRA 微调与独立进程权重重载；

    定量诊断模型在语义等价指令改写下的脆弱性，并通过可控消融实验修复该短板。

二、模型架构与实验底座

    软硬件环境：Ubuntu 24.04 + NVIDIA RTX 4090（24 GB），Conda 环境 smolvla070，LeRobot v0.7.0，MuJoCo 无头 GPU 离屏渲染（MUJOCO_GL=egl）。

    模型结构：基座锁定 lerobot/smolvla_libero（快照 a24f1f3），总参数 450,788,832。前半段为裁剪至 16 层的多模态主干 SmolVLM2-500M-Video-Instruct，负责融合视觉与语言语义；后半段为基于 Flow Matching 的 Action Expert，一次预测未来 50 步连续相对增量动作（n_action_steps=50，20 Hz 闭环执行）。

    观测与任务接口：

        输入：第三人称主视角（camera1）+ 腕部特写视角（camera2）+ 8 维机械臂自身状态（observation.state）+ 英文任务指令。

        目标任务：libero_spatial 0 号任务（数据集 task_index=34），原文指令为 "pick up the black bowl between the plate and the ramekin and place it on the plate"。
在 LIBERO Spatial 上用公开检查点 `lerobot/smolvla_libero` 建立闭环基线，再做单任务 LoRA 适配。项目用相同的仿真初态比较基线与适配后的策略，并测试保义改写是否影响任务成功率。

> pick up the black bowl between the plate and the ramekin and place it on the plate

## 项目阶段

| 阶段 | 验收目标 | 当前进度 |
| --- | --- | --- |
| [D11 仿真与输入校验](#d11-仿真与输入校验) | 验证 CUDA、场景加载、两路图像及状态和动作接口 | 已完成，实测证据已入库 |
| [D12 公开策略闭环基线](#d12-公开策略闭环基线) | 跑通 `libero_spatial_0`，记录检查点、初态和回放 | 已完成，冒烟评测 **2/2 成功** |
| [D13 单任务 LoRA](#d13-单任务-lora) | 冻结示范分组，跑 100 步训练并保存 adapter | 复现入口已就绪，待服务器实跑 |
| [D14 重载与配对评测](#d14-重载与配对评测) | 在新进程重载 adapter，对比两组策略 | 待实施 |
| [D15 指令改写测试](#d15-指令改写测试) | 固定策略和场景，比较原句与保义改写 | 待实施 |

## D11 仿真与输入校验

在 Ubuntu、RTX 4090 和 LeRobot v0.7.0 上完成 EGL/CUDA 检查并重置 `libero_spatial_0`。实测两路 RGB 图像均为 `360 × 360 × 3`，状态张量形状为 `(1, 8)`，动作为 7 维，由末端相对位姿和夹爪指令组成。

| 主视角 | 腕部视角 |
| --- | --- |
| ![LIBERO 主视角的仿真场景](evidence/d11/image.png) | ![LIBERO 腕部相机的仿真场景](evidence/d11/image2.png) |

[Reset 和接口日志](evidence/d11/libero-reset.log) · [场景资产检查](evidence/d11/new-terminal-20261130-201859/libero-assets-check.log) · [LeRobot 提交号](evidence/d11/lerobot-sha.txt)

## D12 公开策略闭环基线

用公开模型 `lerobot/smolvla_libero` 的固定快照 `a24f1f3`，在同一任务中执行两个闭环回合。以下结果来自原始审计文件，样本范围为这两个初态。

| 初态 ID | Seed | 结果 | 回放 |
| --- | --- | --- | --- |
| 0 | 1000 | 成功 | [回合 0](evidence/d12/baseline-20261130-203507/rollouts-audit/videos/libero_spatial_0/eval_episode_0.mp4) |
| 1 | 1001 | 成功 | [回合 1](evidence/d12/baseline-20261130-203507/rollouts-audit/videos/libero_spatial_0/eval_episode_1.mp4) |

[评测 JSON](evidence/d12/baseline-20261130-203507/rollouts-audit/eval_info.json) · [初态日志](evidence/d12/baseline-20261130-203507/initial-states.log) · [检查点记录](evidence/d12/baseline-20261130-203507/checkpoint.txt)

## D13 单任务 LoRA

使用 `lerobot/libero` 的固定版本 `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`，从逐帧的 `task_index` 和 `episode_index` 提取目标任务 `34` 的示范。任务 `37` 描述的是位于 ramekin 旁边的碗。按完整回合用种子 `1000` 固定分组，预留约 20% 作为验证回合。

在已配置 `smolvla070` 的服务器仓库目录执行。模型路径取自 D12 的实际运行记录。

```bash
git pull --ff-only
conda activate smolvla070
python -u scripts/d13.py train \
  --base-policy "$(cat evidence/d12/baseline-20261130-203507/model-path.txt)"
```

训练采用 rank 16、alpha 16、batch size 1，共 100 步，并关闭训练内的仿真评测。`train` 会先准备或复用示范清单。只检查数据时，执行 `python -u scripts/d13.py prepare`。服务器原项目目录不同可传 `--project-root`，模型缓存位置不同可用 `--base-policy` 指定包含 `config.json` 和 `model.safetensors` 的目录。

| 服务器产物 | 验收内容 |
| --- | --- |
| `evidence/d13/candidates.json` | 数据版本与候选回合 ID |
| `evidence/d13/split.json` | 固定的训练和验证回合 |
| `evidence/d13/lora-smoke-*/command.json` | 实际训练参数、基座路径及相机映射 |
| `evidence/d13/lora-smoke-*/train.log` | 100 步完成、loss 有限及可训练参数量 |
| `evidence/d13/lora-smoke-*/adapters.json` | 包含 adapter 配置和权重的检查点目录 |

[训练入口](scripts/d13.py) · [固定的 LIBERO 数据版本](https://huggingface.co/datasets/lerobot/libero/tree/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4)

## D14 重载与配对评测

在新进程加载 D13 adapter。先用 D12 的两个初态逐一对齐公开基线和 LoRA 策略，扩展测评时给两组使用同一份初态与 seed 清单。验收产物为逐回合对照 CSV、成功数与分母、成功与失败之间的翻转数，以及代表性配对回放。

## D15 指令改写测试

用同一检查点、仿真任务、初态和 seed，分别执行原指令与一条保义改写。在策略预处理前记录实际输入文本，保持目标物体、空间关系和放置位置一致。验收产物为原句与改写记录、配对结果及回放。

## 仓库与证据同步

首次在服务器克隆到原项目的同级目录。

```bash
cd "$HOME/embodied_internship"
git clone git@github.com:Y20040202/SmolVLA-LIBERO.git
cd SmolVLA-LIBERO
```

在仓库目录内同步原服务器项目的 D11 和 D12 证据。

```bash
git pull --ff-only && python3 scripts/sync_d11_d12.py
```

[服务器证据同步脚本](scripts/sync_d11_d12.py) · [LeRobot PEFT 文档](https://huggingface.co/docs/lerobot/peft_training)
