# 宇树 H1 爬楼梯 · V4 足端轨迹与 PPO 步态控制

H1 从低处出发，经过起伏路面、两段楼梯和带障碍的中间平台，进入绿色终点区后停稳。到顶后保持平衡可以持续得分，摔倒或越界会结束当前回合。训练从直立姿势开始，不包含倒地起身。

![Isaac Sim 完整路线静态预览](docs/h1_stairs.png)

蓝色是起点，橙色是障碍物，黄色是台阶边缘，绿色是终点。图中展示的是静态地形。

## V4 快速开始（WSL）

[首轮评估记录和复测命令](docs/v4_validation.md)列出了初始控制器、短时试训和单级台阶的分项结果。单脚踩阶和双脚站稳分别统计。

本机已有用于验证流程的 [V4 平地模型](logs/20261229_001644_449430_v4_walk_pilot/best.pt)。它在 256 个环境中试训了 5 轮，固定种子 123 下与零修正控制器都通过了 64/64 次平地走停测试。当前应重点训练跨台阶后的换重与稳定。直接使用下面的明确路径可以避免后续实验改变 `best:v4_walk` 指向的目录。

```bash
cd /mnt/c/isaac_learning/unitree_h1_stairs
walk=logs/20261229_001644_449430_v4_walk_pilot/best.pt
bash ./run.sh play --checkpoint "$walk"
bash ./run.sh play --stage v4_step --level 1 --checkpoint "$walk"
bash ./run.sh train --headless --stage v4_step --checkpoint "$walk" \
  --num_envs 1024 --max_iterations 300 --save_interval 25 --run_name v4_step_01
```

另开一个终端，等待训练显示 `[RUN]` 再开始验证。

```bash
cd /mnt/c/isaac_learning/unitree_h1_stairs
bash ./run.sh validate --run latest:v4_step --watch --interval 50 --patience 2
```

### 从零检查底层控制器

从项目目录运行以下 Bash 命令。已有 Isaac Lab 环境的这台机器可直接使用 `run.sh`。首次配置或更换 Python 时，见下方「在 WSL2 里启动」。V4 需要显式指定阶段，省略阶段的新训练仍沿用旧版默认值。

```bash
cd /mnt/c/isaac_learning/unitree_h1_stairs
bash ./run.sh test
bash ./run.sh evaluate --reference --stage v4_stand --num_envs 64 --seed 123
bash ./run.sh evaluate --reference --stage v4_march --num_envs 64 --seed 123
bash ./run.sh play --reference --stage v4_march
```

`--reference` 让 9 个 PPO 修正量都为零，可以在没有模型时观察控制器。回放默认显示一个完整回合，指定 `--steps 1500` 可多看几次。若只想做命令行评估，使用 `evaluate`。

### 先做一轮可对照的训练

站立和原地踏步验收合格时，可以直接在 `v4_walk` 练走停。每次 `train` 都会在 `logs/` 下新建实验目录。先用较短的训练预算查看曲线和独立评估。

```bash
bash ./run.sh train --headless --stage v4_walk --num_envs 1024 \
  --max_iterations 150 --save_interval 25 --run_name v4_walk_01
```

等第一个终端出现 `[RUN]` 后，在另一个 WSL 终端启动独立验证。验证会另外启动无窗口仿真，占用显存并影响训练速度。显存不足时可以等训练结束后再运行，去掉 `--watch`。

```bash
cd /mnt/c/isaac_learning/unitree_h1_stairs
bash ./run.sh validate --run latest:v4_walk --watch --interval 50 --patience 2 \
  --num_envs 64 --seed 123
```

`validate` 会锁定启动时的实验目录。新训练先保存零修正控制器 `model_-1.pt`，续训或跨阶段时保留输入模型。验证先评估起点，再检查已写完的最新编号模型，结果写入同目录的 `validation.jsonl` 和 `best.pt`。单次验证会检查起点与最新模型，若需选中间模型，请训练时开启 `--watch`。比较时固定种子、环境数和等级。任一等级的成功率下降超过 10 个百分点、摔倒率上升超过 10 个百分点，或质量下降超过 0.15，会计为退化。连续两次退化会请求训练器在完成当前更新后保存并停止。即使训练没有改进，初始控制器也能保留为 `best.pt`。训练结束标记为 `DONE`。

```bash
# 有了 [BEST] 即可回放。还没做验证时用 latest:v4_walk 查看最新编号模型。
bash ./run.sh play --checkpoint best:v4_walk
bash ./run.sh evaluate --checkpoint best:v4_walk --num_envs 128 --seed 321
bash ./run.sh dashboard
```

在浏览器打开 `http://127.0.0.1:6006`。每次评估只计每个环境的首个回合，JSON 保存在 `outputs/evaluation_*.json`。重点看 `final_success`、`fall`、`left_steps`、`right_steps`、`alternating_steps`、`single_support_ratio`、`slip_m` 和 `end_steady_s`。净空为实际支撑条件下每只脚足底四角最小净空的回合峰值。步数要求另一脚承重、摆动脚至少连续 40 毫秒离地 1.5 厘米，再连续落地 40 毫秒。滑移为全回合触地角点水平速度按承重比例加权的积分。

### 各阶段验收与迁移

| 阶段 | 环境与合格条件 |
| --- | --- |
| `v4_stand` | 平地，末尾连续站稳 1 秒，最大漂移小于 15 厘米 |
| `v4_march` | 平地，双脚各至少 3 步，有效交替计数至少 6，末尾站稳 1 秒 |
| `v4_walk` | 在踏步条件上增加至少 1 米的净前进距离和支撑进度 |
| `v4_step` | 短距离接近，整只脚跨边并连续承重至少 55% 达 0.2 秒，回合结束前未摔倒 |
| `v4_climb` | 较长距离接近单级台阶，双脚到达顶面，最后连续站稳 1 秒 |
| `v4_stairs` | 连续楼梯，自动课程从等级 2 至 3 |
| `v4_full` | 完整复杂地形，自动课程从等级 3 至 5，含起伏路与中间平台障碍 |

所有阶段摔倒或越界都会终止回合并取消最终成功。导航阶段首次登顶有一次性奖励，之后稳定站在顶层会每秒继续累积。单级阶段的 `first_foot` 表示是否一度满足单脚承重条件，之后摔倒仍会使 `final_success` 归零。多级阶段看 `steps`、`reached` 和 `hold_s`。

单级阶段的等级 0 是同距离平地对照，等级 1 到 5 是对应厘米数上下各浮动 0.5 厘米的台阶。省略 `--level` 时每 8 个环境配置 6 个固定练习通道和 2 个自适应通道，后者连续成功 2 次升级、连续失败 3 次降级。指定 `--level` 可只练一个等级。连续楼梯和完整地形的等级按原场景定义，等级 5 有两段楼梯，单级高度可能明显超过 5 厘米。

若踏步不合格，可先练踏步，然后用通过验证的策略初始化行走。阶段变化时仅迁移策略网络，价值网络、优化器和课程重新初始化。同阶段传入 `--checkpoint` 会续训，`--max_iterations` 表示追加轮数。V3.1 的 19 关节模型保留用于对照，不能直接载入 V4 的 9 维控制器。

```bash
bash ./run.sh train --headless --stage v4_march --num_envs 1024 \
  --max_iterations 100 --save_interval 25 --run_name v4_march_01
bash ./run.sh validate --run latest:v4_march
bash ./run.sh train --headless --stage v4_walk --checkpoint best:v4_march \
  --num_envs 1024 --max_iterations 150 --run_name v4_walk_from_march
```

行走通过后再做单级实验。下列命令按阶段分别运行。先复测当前阶段，确认达标后再进入下一阶段。验证期间若开启了 `--watch` 并已完成，结束后无需重复验证。

```bash
bash ./run.sh train --headless --stage v4_step --checkpoint best:v4_walk \
  --num_envs 1024 --max_iterations 300 --save_interval 25 --run_name v4_step_01
bash ./run.sh validate --run latest:v4_step
bash ./run.sh play --checkpoint best:v4_step --level 1
bash ./run.sh evaluate --checkpoint best:v4_step --level 1 --num_envs 128 --seed 321
```

```bash
bash ./run.sh train --headless --stage v4_climb --checkpoint best:v4_step \
  --num_envs 1024 --max_iterations 300 --save_interval 25 --run_name v4_climb_01
bash ./run.sh validate --run latest:v4_climb
for seed in 123 321 777; do
  bash ./run.sh evaluate --checkpoint best:v4_climb --level 5 --num_envs 128 --seed "$seed"
done
```

只在 5 厘米附近的单级台阶上能重复双脚到顶并站稳后，再按相同方法训练 `v4_stairs` 和 `v4_full`。例如下列两组命令中间仍需查看评估结果。

```bash
bash ./run.sh train --headless --stage v4_stairs --checkpoint best:v4_climb \
  --num_envs 1024 --max_iterations 300 --run_name v4_stairs_01
bash ./run.sh validate --run latest:v4_stairs
bash ./run.sh play --checkpoint best:v4_stairs --level 2
```

```bash
bash ./run.sh train --headless --stage v4_full --checkpoint best:v4_stairs \
  --num_envs 1024 --max_iterations 300 --run_name v4_full_01
bash ./run.sh validate --run latest:v4_full
bash ./run.sh play --checkpoint best:v4_full --level 5
```

### V4 控制器的适用范围

控制器每秒更新 50 次，物理仿真每秒 400 步。PPO 输出步长、步宽、抬脚净空、摆动时长、侧向换重幅度与时机、级边落点、侧向落脚与转向、前后平衡偏置。控制器根据质心和支撑负载确定抬脚时机，锁定本步目标，经平滑轨迹、逆运动学和限幅后的关节 PD 执行。机器人使用自由浮动基座。传感输入包括足底接触、足尖和足跟净空以及前方地形扫描。落点规划与净空计算还使用仿真生成器提供的精确地形和台阶边缘，因此当前验证范围是 Isaac Sim。

---

## V3.1 历史方案与复现

V3.1 的推荐顺序是 `balance → walk → residual → stairs → full`。先练站立和行走，第三阶段冻结已有行走网络，用 PPO 学习 19 个关节的有限修正。进入连续楼梯阶段后，行走和修正网络一起冻结，上层策略根据地形和目标选择前进速度、侧向速度、转向、抬脚高度和落脚偏移。最后由关节 PD 驱动执行。

## 从本机行走模型启动 V3.1

[50 轮试训结果和回放命令](docs/v31_validation.md)已保存。当前最佳模型保留了零修正基线，2 厘米台阶通过 54/128，最新候选通过 50/128。建议先验证较长训练能否提高跨台阶能力。

原始行走模型已完成 300 轮续训。上次 V3 地形训练的最终权重在 6 个等级全部摔倒，详见[原始行走评估](outputs/v3/walk365_assessment.md)和[地形退化排查](outputs/v3/terrain299_assessment.md)。请从下面的行走权重开始新实验。每次启动训练都会新建目录。

```bash
cd /mnt/c/isaac_learning/unitree_h1_stairs
walk=logs/20261228_095400_783971_v3_walk_more/model_365.pt
bash ./run.sh train --headless --stage residual --checkpoint "$walk" \
    --num_envs 1024 --max_iterations 300 --save_interval 10 \
    --validation_interval 50 --patience 2 --run_name v31_terrain
```

训练先在固定条件下测试零修正策略，首次完整验证后才会出现 `best.pt`。第一次验证期间没有 PPO 轮次输出。看到 `[VALIDATION]` 后可另开终端回放。显存吃紧时可改用 512 或 256 个环境。

```bash
cd /mnt/c/isaac_learning/unitree_h1_stairs
bash ./run.sh play --checkpoint best:residual --level 2 --num_envs 4
```

**建议回放、评估和续训都用 `best:residual`。** 它只查找最新一次修正训练目录中的最佳模型。`latest:residual` 指向同一目录最新的编号模型，可能是退化前后尚未通过筛选的候选。初始验证在新实验中标记为 `iteration=-1`，表示还没更新过修正网络。若后续候选未超过它，最佳模型仍会保留零修正。

## 先看本机已训练的行走模型

在 WSL 的 Bash 终端执行以下命令。窗口里的 4 台 H1 会先站稳，起步后停下，再次起步时做小幅转向，最后停车。一个完整回合是 16 秒，摔倒会提前重置。观察双脚能否交替承重，以及停下后身体是否继续前倾。

```bash
cd /mnt/c/isaac_learning/unitree_h1_stairs
model=logs/20261228_095400_783971_v3_walk_more/model_365.pt
bash ./run.sh play --checkpoint "$model" --push_scale 0 --num_envs 4
```

种子 123 下，该行走模型在关闭扰动时通过 126/128，默认扰动下通过 124/128。直接用于地形任务时，平地到点并停稳通过 121/128，2 厘米单级台阶通过 53/128。请用这两组地形数据对照 V3.1 的迁移效果。

## 在 WSL2 里启动

在 Ubuntu 的 Bash 终端执行下面的命令。本机脚本通过 WSL 互操作调用已安装的 Windows 版 Isaac Sim 和训练环境。窗口显示在桌面上，不需要在 WSL 里激活 Conda。每次新开终端都先进入项目目录。

```bash
cd /mnt/c/isaac_learning/unitree_h1_stairs
bash ./run.sh test
bash ./run.sh preview
```

`test` 运行单元测试。`preview` 打开静态预览窗口，关闭窗口退出。也可以运行 `bash ./run.sh preview --snapshot outputs/preview.png` 保存截图。要看机器人实际运动，请使用下面各阶段的 `play` 命令。

## 五个阶段怎么训练和测试

**一次训练只运行一个阶段。** 每节按训练、窗口回放、无窗口评估的顺序列出命令。先查看本阶段表现，再决定续训或手动进入下一阶段。示例轮数是初始预算，不保证收敛。显存紧张时可把 `--num_envs 1024` 改成 `512` 或 `256`。

- `--stage` 选择训练任务。全新训练省略它时从 `balance` 开始。`--level` 指定该阶段中的地形难度。
- `latest:walk` 选择最近一次写完的 `walk` 检查点，其他阶段同理。启动时核对终端显示的路径。已经做过多轮实验时，可改用明确的 `logs/实验目录/model_编号.pt`。
- `play` 和 `evaluate` 从检查点读取阶段。未传 `--level` 时使用保存的训练难度。没有对应的检查点时先运行训练，或指定已有文件。

### 1. 站立与抗扰动 · balance

在平地上保持直立，接受来自不同方向的轻微扰动。先用 `stand` 查看零行走指令下无扰动的静止表现，再用 `play` 和 `evaluate` 检查受扰后的恢复。

```bash
bash ./run.sh train --headless --num_envs 1024 --stage balance --max_iterations 300 --run_name v3_balance
bash ./run.sh stand --checkpoint latest:balance
bash ./run.sh play --checkpoint latest:balance --push_scale 1
bash ./run.sh evaluate --checkpoint latest:balance --push_scale 1 --num_envs 128 --seed 123
```

只有 `balance` 和 `walk` 使用 `--push_scale`。它控制仿真中瞬时水平速度扰动的倍率，`0` 关闭扰动，`1` 使用默认强度。单独运行 `stand` 不加载策略，只检查基础控制器。

### 2. 平地起停和转向 · walk

用站立阶段的策略初始化底层行走策略。观察机器人是否能按指令起步、转向、停稳、再次起步。分别在关闭和开启扰动的条件下评估，使用相同种子以便比较。

```bash
bash ./run.sh train --headless --num_envs 1024 --stage walk --checkpoint latest:balance --max_iterations 1000 --run_name v3_walk
bash ./run.sh play --checkpoint latest:walk --push_scale 0
bash ./run.sh evaluate --checkpoint latest:walk --push_scale 0 --num_envs 128 --seed 123
bash ./run.sh evaluate --checkpoint latest:walk --push_scale 1 --num_envs 128 --seed 123
```

### 3. 坡面与单级台阶 · residual

已有本机行走模型时，使用本文开头的训练命令即可。如果自己完成了第二阶段，改用下面第一条命令。启动新实验时必须传 V3 的 `walk` 检查点。固定等级训练会关闭混合课程，建议训练时省略 `--level`，仅在回放和评估时指定。

```bash
bash ./run.sh train --headless --num_envs 1024 --stage residual --checkpoint latest:walk --max_iterations 300 --save_interval 10 --run_name v31_terrain
bash ./run.sh play --checkpoint best:residual --level 2 --num_envs 4
for level in 0 1 2 3; do
    bash ./run.sh evaluate --checkpoint best:residual --level "$level" --num_envs 128 --seed 123
done
```

先确保平地表现没有大幅下滑，再比较 2 厘米和 5 厘米台阶的 `final_success`。换种子 321 复测，表现稳定后再进入连续楼梯。需要比较旧模型时，可用 `--stage terrain --checkpoint "$walk"` 评估原行走策略，或用 `--checkpoint latest:terrain` 回放旧地形实验。

### 4. 连续爬楼梯 · stairs

第一次训练上层策略时，用 `--low_checkpoint` 选择已训练的底层策略。上层学习如何连续上楼。底层权重被冻结并嵌入上层检查点，以后回放和续训只需要上层文件。

```bash
bash ./run.sh train --headless --num_envs 1024 --stage stairs --low_checkpoint best:residual --max_iterations 1000 --run_name v31_stairs
bash ./run.sh play --checkpoint latest:stairs --level 2
bash ./run.sh evaluate --checkpoint latest:stairs --level 2 --num_envs 128 --seed 123
bash ./run.sh evaluate --checkpoint latest:stairs --level 3 --num_envs 128 --seed 123
```

### 5. 完整路线 · full

沿用上层策略和内嵌的底层策略。训练后在第 5 级单独评估，换一个种子再测一次，以检查新地形上的表现。

```bash
bash ./run.sh train --headless --num_envs 1024 --stage full --checkpoint latest:stairs --max_iterations 1000 --run_name v3_full
bash ./run.sh play --checkpoint latest:full --level 5
bash ./run.sh evaluate --checkpoint latest:full --level 5 --num_envs 128 --seed 123
bash ./run.sh evaluate --checkpoint latest:full --level 5 --num_envs 128 --seed 321
```

## 各阶段的地形和升降级

`balance` 和 `walk` 只使用第 0 级长直平地。其他阶段按下表选择地形。**同一个等级在不同阶段的含义会变。** 例如 `terrain --level 2` 只练一个 2 厘米台阶，`stairs --level 2` 练一段连续楼梯。

| `--level` | `residual` 和旧版 `terrain` | `stairs` 和 `full` 上层训练 |
| --- | --- | --- |
| 0 | 平地 | 平地 |
| 1 | 缓坡起伏 | 起伏坡面 |
| 2 | 单级 2 厘米 | 一段矮楼梯，每级 3–8 厘米 |
| 3 | 单级 5 厘米 | 一段普通楼梯，每级 10–18 厘米 |
| 4 | 单级 8 厘米 | 两段不规则楼梯，中间有交错障碍物 |
| 5 | 轻微起伏和侧边障碍物，单级 10–14 厘米 | 起伏路面、两段不规则楼梯、中间障碍平台和顶层终点 |

**V3.1 混合训练**每 4 个环境为一组，分别练平地、缓坡、2 厘米台阶和可升降级的台阶。最后一个环境从 2 厘米开始，连续成功 2 次升一级，连续失败 3 次降一级，范围为 2–5 级。其余三个环境始终保留。比如 1024 个环境的首批分布为 256 个平地、256 个缓坡、512 个单级台阶。少于 4 个环境时轮流练习。

旧版 `terrain` 从第 0 级开始，最高第 5 级。`stairs` 从第 2 级开始，最高第 3 级。`full` 从第 3 级开始，最高第 5 级。这三个阶段均为连续成功 2 次升一级、连续失败 3 次降一级，最低为第 0 级，每 5 次重置交替复习平地和低一级地形。训练时指定 `--level` 会固定难度，同阶段续训会继承固定设置。

## V3.1 如何保护行走能力

- **控制**。行走网络保留 165 维输入，权重冻结。新策略的输出层从零开始。每个关节的归一化修正量为 `0.20 × tanh(clip(action, -3, 3))`，叠加后再限幅、滤波并转成关节目标。0.20 是归一化动作幅度，实际角度还取决于关节和步态。
- **训练**。PPO 使用固定学习率 `5e-5`。价值网络额外读取相对目标位置、是否到达、持续站稳时间、剩余时间和地形等级。第三阶段的路线奖励缩放至原来的 20%，保留摔倒惩罚和到达后的持续得分，额外惩罚过大的动作修正。后续上层任务的登顶和站稳奖励保持原样。
- **验证**。每 50 轮和结束时，暂停 PPO，按固定种子重置，在同一仿真场景内分组验证，动作不加探索噪声。每 8 个环境分配 2 个平地、2 个 2 厘米台阶，其他 4 级各 1 个。每个环境只统计首回合，验证样本不参加梯度更新。验证后恢复训练课程并从新回合继续。完整回合需要 1500 步，每轮采样 32 步，因此小于 47 的 `--validation_interval` 会按 47 处理。该过程会额外占用仿真时间。
- **选择**。初始基线作为首个候选。后续候选的平地通过率至少达到 90% 和初始通过率中的较小值，2 厘米通过率至多比已选模型低 5 个百分点。符合条件后按地形加权通过率择优。第 1–5 级权重依次为 15%、55%、15%、7.5%、7.5%。
- **回退**。未达到上述保护条件，或综合分低于最佳超过 8 个百分点，计一次退化。连续 `--patience` 次退化（默认 2 次）后停止并恢复最佳模型、优化器和课程。若平地低于保护线超过 20 个百分点，或综合分低于最佳超过 25 个百分点，立即回退。原始编号文件保留用于排查。平稳但没有提高不会触发退化停训。

每次验证的分级结果写入实验目录的 `validation.jsonl`。TensorBoard 中的 `Validation/level_0` 到 `Validation/level_5` 对应各级最终通过率。训练内验证复用场景，建议仍使用独立的 `evaluate --seed 123` 和 `--seed 321` 检查泛化。

## 续训、迁移和检查点

每次训练在 `logs/` 下创建独立目录，保存模型、TensorBoard 事件、`run.json` 和训练源码快照。默认每 50 轮和正常结束时保存。可通过 `--save_interval` 调整。

**同阶段续训**会恢复策略网络、价值网络、优化器和课程记录，从新回合开始。`--max_iterations` 表示要追加的轮数。例如继续训练底层行走和上层楼梯策略时，按需选择其中一条命令。

```bash
bash ./run.sh train --headless --num_envs 1024 --stage walk --checkpoint latest:walk --max_iterations 300 --run_name v3_walk_more
bash ./run.sh train --headless --num_envs 1024 --stage residual --checkpoint best:residual --max_iterations 200 --save_interval 10 --run_name v31_more
bash ./run.sh train --headless --num_envs 1024 --stage stairs --checkpoint latest:stairs --max_iterations 300 --run_name v3_stairs_more
```

**跨阶段迁移**时，`walk → residual` 会复制并冻结行走网络，重新初始化修正策略、价值网络、优化器和课程。由 `residual` 进入 `stairs` 时使用 `--low_checkpoint best:residual`，会同时嵌入行走网络和修正网络。上层模型可独立回放和续训。`--checkpoint` 与 `--low_checkpoint` 不能同时使用。如果重练底层，旧上层检查点仍使用原先内嵌的权重。

## 查看训练曲线和评估结果

另开一个 WSL 终端运行 TensorBoard。

```bash
cd /mnt/c/isaac_learning/unitree_h1_stairs
bash ./run.sh dashboard
```

在浏览器打开 [TensorBoard](http://127.0.0.1:6006)，选择对应实验。若端口被占用，运行 `bash ./run.sh dashboard --port 6007` 并打开对应端口。按 Ctrl+C 关闭面板。

- 关注 `Task/fall`、`Task/outside` 和 `Task/duration_s`，区分摔倒、越界和撑满时长。
- 优先看 `Task/final_success`。回合结束时需要连续站稳至少 1 秒，期间摔倒或越界均判失败。站立考核最大漂移，行走还考核距离、速度和转向误差。地形任务要求在终点保持到回合结束，`Task/success` 只表示曾在终点站稳过 1 秒。
- 行走时对照 `Task/speed_error`、`Task/yaw_error`、`Task/end_steady_s`，判断机器人是跟不上指令，还是停不住。
- 上楼时结合 `Task/progress_m`、`Task/height_m` 和 `Task/steps` 看机器人实际前进和踩上的最高台阶。
- `Task/level` 记录已结束回合的平均难度，混合了不同地形与复习回合。比较检查点时应使用同一阶段、同一难度、同一种子。
- `evaluate` 默认无窗口，每个环境只统计首个回合。结果和逐回合数据写入 `outputs/evaluation_*.json`。`stand` 单独写入 `outputs/stand_*.json`。

## 旧模型回放和 V2.1 迁移

之前的模型、[站立问题分析](docs/balance.md)和[早期流程验证](docs/validation.md)均属于历史版本。V1 与早期 V2 检查点可以通过明确的文件路径回放和评估。以下命令用于本机已有的 V2.1 模型。

```bash
old=logs/20261225_150448_508591_h1_v21_steps/model_119.pt
bash ./run.sh stand --checkpoint "$old"
bash ./run.sh play --checkpoint "$old" --level 0
bash ./run.sh evaluate --checkpoint "$old" --level 2 --num_envs 128 --seed 123
```

若要直接用上面的 V2.1 模型初始化 V3 行走策略，可在同一终端执行下面的命令。本机展示的行走模型采用了这条迁移路径。输入由 152 维扩展到 165 维，新增输入对应的首层权重初始化为零。部分旧输入的含义也改成了运动指令，迁移后需要重新训练。价值网络、优化器和课程从头初始化。

```bash
bash ./run.sh train --headless --num_envs 1024 --stage walk --checkpoint "$old" --max_iterations 1000 --run_name v3_walk_from_v21
```

要对比旧实验中不同轮次的结果，可在同一终端列出模型并回放。以下示例使用本机 V1 目录，`--compare` 并排显示 2 到 4 个兼容检查点。画面从左到右依次对应输入顺序。

```bash
ls -1d logs/*/
run=logs/20261225_004354_583159_h1
mapfile -t models < <(find "$run" -maxdepth 1 -type f -name 'model_*.pt' | sort -V)
printf '%s\n' "${models[@]}"
bash ./run.sh play --level 0 --checkpoint "${models[-1]}"
bash ./run.sh play --level 0 --compare "${models[0]}" "${models[-1]}"
```

如需复现旧版基础控制器的静止对照或顶层奖励诊断，可运行以下命令。`--probe_top` 直接把机器人放在终点，检查奖励和超时重置。这项测试不能证明策略能从低处爬到顶层。

```bash
bash ./run.sh stand --legacy --headless --num_envs 128
bash ./run.sh stand --headless --num_envs 128
bash ./run.sh stand --headless --num_envs 128 --noise 0.24
bash ./run.sh check --num_envs 32 --steps 100 --probe_top
```

## 项目结构

| 文件 | 用途 |
| --- | --- |
| [main.py](main.py) | 命令行、检查点选择、启动 Isaac Sim |
| [stairs/terrain.py](stairs/terrain.py) | 地形几何、随机布局与颜色 |
| [stairs/curriculum.py](stairs/curriculum.py) | 混合课程、自动升降级和复习 |
| [stairs/validation.py](stairs/validation.py) | 分级验证、最佳检查点和退化回退 |
| [stairs/drills.py](stairs/drills.py) | 站立与行走指令、速度扰动 |
| [stairs/locomotion.py](stairs/locomotion.py) | 步态相位、支撑反馈、抬脚和落脚参考、跟踪奖励 |
| [stairs/motor.py](stairs/motor.py) | 连接 Isaac Lab 传感器、底层策略和关节控制 |
| [stairs/metrics.py](stairs/metrics.py) | 指令误差、停稳时长和回合最终判定 |
| [stairs/policies.py](stairs/policies.py) | 分层策略、迁移和冻结底层权重 |
| [stairs/task.py](stairs/task.py) | 奖励、统计和回合状态 |
| [stairs/balance.py](stairs/balance.py) | 初始姿势、踝关节反馈和站稳判据 |
| [stairs/environment.py](stairs/environment.py) | H1、传感器、控制、摔倒判定和重置 |
| [stairs/ppo.py](stairs/ppo.py) | PPO、日志、续训、回放和评估 |
| [stairs/runtime.py](stairs/runtime.py) | 预览、截图和物理诊断 |

## 启动环境与路径

[run.sh](run.sh) 使用 Linux 路径。模型、截图和资产参数支持相对路径与 `/mnt/c/...` 这样的绝对路径。含空格的路径请用双引号包住。下面的命令用绝对路径回放项目自带的第 10 轮模型。

```bash
bash ./run.sh play --checkpoint "$PWD/logs/20261224_234836_579388_final_check/model_9.pt" --level 5
```

### 本机默认配置

脚本已内置以下路径。只有安装位置改变时，才需要在当前 WSL 终端设置环境变量。

```bash
export H1_PYTHON=/mnt/d/Anaconda/envs/env_isaaclab/python.exe
export ISAAC_PATH=/mnt/c/isaacsim
```

当前环境使用 Isaac Sim 5.1、Isaac Lab 2.3.2、Python 3.11、PyTorch 2.7 和 RSL-RL 3.1.2。若缺少项目私有的 TensorDict 0.8.3，运行 `bash ./run.sh setup` 即可。默认安装到 `.deps/`，不会替换 PyTorch。

项目的 `assets/H1/` 已包含本机缓存的 H1 简化物理层、基础层和几何文件，附带 Unitree 许可。缺少这些文件时会回退到 Isaac Lab 的资产地址，可能需要网络。也可传 `--robot_usd` 指向兼容的本地 USD。

### 可选的原生 Linux 环境

如果已经单独配好了 Linux 版 Isaac Sim、Isaac Lab 和训练依赖，可在激活对应环境后用下列命令指定 Linux 解释器。Linux 私有依赖目录为 `.deps-linux/`。本机验证使用上面的 WSL 互操作方式。

```bash
export H1_PYTHON="$(command -v python3)"
bash ./run.sh test
bash ./run.sh check --num_envs 8 --steps 100
```

回到本机默认配置时，执行 `unset H1_PYTHON ISAAC_PATH`。
