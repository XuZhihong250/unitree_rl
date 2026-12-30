# V1 初期流程验证记录

本页保留最早的 10 轮联调结果。3000 轮训练分析、新版站立对照和当前限制见[站立问题分析与实测](balance.md)。

本次检查覆盖从仿真初始化到 PPO 训练、续训、回放和评估的流程。最后保存的 [model_9.pt](../logs/20261224_234836_579388_final_check/model_9.pt) 累计更新 10 轮，训练仍在平地阶段。完整地形上 64 个回合全部摔倒，到顶 0 次。尚未验证策略收敛或实际的跨级学习效果。

## WSL2 启动验证

在 Ubuntu 20.04 的 Bash 中运行下列命令，通过 WSL 互操作调用已有的 Isaac Sim 环境。15 项单元测试全部通过。[仿真日志](../outputs/validation/wsl_check.log)记录了 8 个环境各 100 步、8 次重置，顶层诊断全部触发到达和站稳奖励。[回放日志](../outputs/validation/wsl_play.log)记录了通过 Linux 绝对路径加载模型 9 并完成 80 步回放。这次验证没有启动新训练。

```bash
cd /mnt/c/isaac_learning/unitree_h1_stairs
bash ./run.sh test
bash ./run.sh check --num_envs 8 --steps 100 --probe_top --robot_usd="$PWD/assets/H1/physics_minimal.usda"
bash ./run.sh play --headless --steps 80 --level 5 --checkpoint "$PWD/logs/20261224_234836_579388_final_check/model_9.pt"
```

## 原始训练与仿真验证

| 检查 | 结果 |
| --- | --- |
| 规则和地形 | 15 项测试通过。包含 600 个地形布局、网格高度、双脚支撑、奖励防重复、按秒累计、重置隔离和课程状态恢复 |
| [完整地形物理检查](../outputs/validation/final_probe.log) | 32 个环境各运行 100 个控制步，全部检测到脚部支撑，合计重置 32 次。观测 344 维、动作 19 维，数值有限 |
| [顶层诊断](../outputs/validation/final_probe.log) | 脚本把 32 个机器人摆到顶层，使用直腿关节目标。32 个都触发且只触发一次到达奖励，全部出现稳定支撑，最长 0.36 秒。人为推进到时限后全部回到低处。按秒加分另有 20 Hz 和 50 Hz 两组单元测试 |
| [首次训练](../outputs/validation/train_check.log) | RTX 4090，1024 环境，每轮 32 步，完成 6 轮，保存索引 0、3、5 的模型 |
| [第一次续训](../outputs/validation/resume_check.log) | 从模型 5 恢复，改为 256 环境，完成索引 6、7 两轮 |
| [第二次续训](../outputs/validation/final_train.log) | 从模型 7 恢复，改回 1024 环境，完成索引 8、9 两轮。三次共采样 278,528 条状态转换 |
| 训练曲线 | 在本机临时端口启动 TensorBoard，已读取前两次实验各 31 个标量标签，包括 `Task/fall` 和 `Train/mean_reward` |
| [回放](../outputs/validation/play_check.log)和[对比](../outputs/validation/compare_check.log) | 模型 7 在真实 Isaac Sim 窗口运行 100 步。模型 0、3、5、7 在匹配的地形上并行无窗口运行 80 步 |
| [完整地形评估](../outputs/evaluation_20261224_234851_881930.json) | 模型 9，难度 5，种子 123。共 64 个不同环境的首回合，覆盖 12 个地形变体。从未到达，首次到达平均时间为空 |

预览图来自 Isaac Sim 离屏渲染，已移至 [docs/h1_stairs.png](h1_stairs.png)。在项目根目录执行 `bash ./run.sh preview --snapshot outputs/h1_stairs.png` 可以重新生成。
