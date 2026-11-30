# SmolVLA-LIBERO

基于公开检查点 `lerobot/smolvla_libero`，在 LIBERO Spatial 的 `libero_spatial_0` 任务上验证闭环推理和 LoRA 适配。D12 服务器冒烟运行已报告 2/2 成功。D13 使用同一条任务指令筛选示范，保存 100 步 LoRA 冒烟训练的 adapter，供 D14 配对重载。

> pick up the black bowl between the plate and the ramekin and place it on the plate

D12 的[两条回合记录](evidence/d12/reported-episodes.csv)转录自服务器审计结果。

## D13 从新终端开始

先登录已完成 D12 的 Ubuntu GPU 服务器。以下命令沿用安装了 LeRobot v0.7.0 的 `smolvla070` 环境和原项目目录。

首次克隆到与原项目同级的目录。

```bash
cd "$HOME/embodied_internship"
git clone git@github.com:Y20040202/SmolVLA-LIBERO.git
```

此后每次进入服务器，打开这个仓库并运行 D13。

```bash
cd "$HOME/embodied_internship/SmolVLA-LIBERO"
git pull --ff-only
conda activate smolvla070
python -u scripts/d13.py prepare
python -u scripts/d13.py train
```

`train` 也会先执行 `prepare`。如果希望一次启动整个 D13，可以直接运行 `train`。已有候选清单和分组的情况下会校验并复用。原项目若在其他位置，用 `--project-root` 指向它。

训练优先使用传入的 `--base-policy` 或当前终端的 `BASE_POLICY`，其次根据原项目的 `evidence/sources.json` 或缓存中的唯一完整快照定位基座。如果出现多个可用快照，打开 D12 的启动记录核对实际模型路径，再传入该目录。目录需要包含 `config.json` 和 `model.safetensors`。

```bash
read -r -p '粘贴 D12 的本地模型目录: ' d12_model
python -u scripts/d13.py train --base-policy "$d12_model"
```

## 数据和口径

- 数据集为 `lerobot/libero`，版本固定在 `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`。脚本从任务表确认 `task_index=34`，再用数据分片里的 `episode_index` 取示范回合。描述碗位于 ramekin 旁边的任务是 `task_index=37`，筛选采用 D12 的完整原句。
- 用种子 1000 按完整示范回合留出约 20% 作验证，至少留出一个回合。100 步冒烟只把训练回合传给 LeRobot。D14 的闭环初态沿用 D12 的记录。
- LoRA rank 16、alpha 16、batch size 1。训练使用两路相机的 D12 名称映射，并关闭训练内的仿真评测。

## 验收文件

以下文件写在原服务器项目 `~/embodied_internship/smolvla-libero-study` 中。

| 路径 | 检查内容 |
| --- | --- |
| `evidence/d13/candidates.json` | 数据版本、任务和全部候选回合 ID |
| `evidence/d13/split.json` | 固定的训练与验证回合列表、随机种子 |
| `evidence/d13/lora-smoke-*/command.json` | 实际运行参数和 D12 基座路径 |
| `evidence/d13/lora-smoke-*/train.log` | 损失和可训练参数量，以训练日志为准 |
| `evidence/d13/lora-smoke-*/adapters.json` | 同时含有 adapter 配置和权重的检查点目录 |

看到 `Adapter:` 路径后核对训练日志是否完成 100 步、loss 是否有限，再将该路径用于 D14 的新进程重载。数据、缓存、模型和视频保存在服务器原项目中。

## 同步 D11 和 D12 的实验文件

在 Ubuntu 服务器的 `SmolVLA-LIBERO` 仓库目录内执行。

```bash
git pull --ff-only && python3 scripts/sync_d11_d12.py
```

脚本从原项目查找 D11 记录、D12 评测 JSON、初态文件和回放，用独立的临时检出将找到的文件提交到 GitHub 的 `main` 分支。终端会显示两阶段各自找到的文件数和仓库提交号。常见访问令牌和带凭据的链接会在公开副本中遮盖。

[LeRobot PEFT 文档](https://huggingface.co/docs/lerobot/peft_training) · [固定的 LIBERO 数据版本](https://huggingface.co/datasets/lerobot/libero/tree/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4)
