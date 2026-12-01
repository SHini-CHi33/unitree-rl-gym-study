# Unitree G1 Humanoid Reinforcement Learning Study

**Unitree 机器人强化学习源码精读与学习平台**

A code-first study of humanoid locomotion with the official [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym). This repository turns the process of reading, running, modifying, and validating a G1 reinforcement-learning system into a structured set of notes and experiments.

**Study website:** https://shini-chi33.github.io/unitree-rl-gym-study/

> This is an independent learning and experiment-log repository. It is not the official Unitree implementation and does not replace the upstream training code.

---

## 项目目标

我希望通过这个项目完成一次从“能够运行官方工程”到“能够解释、修改并验证一个人形机器人强化学习系统”的完整学习过程。

项目围绕五个问题展开：

1. **训练系统如何启动？** 从 `train.py`、任务注册、配置加载，一直追踪到环境和 PPO Runner 的创建。
2. **机器人如何感知和行动？** 理解 G1 的 Observation、Action、关节目标映射、PD 控制以及仿真与策略的时间尺度。
3. **策略如何学习行走？** 沿着 Rollout、Storage、GAE、Actor-Critic 和 PPO Update 理解 RSL-RL 的训练流程。
4. **如何设计可信的实验？** 建立 Baseline，进行单因素修改，记录训练曲线，并比较奖励指标和闭环表现。
5. **训练结果如何验证？** 加载 Checkpoint、导出策略，并通过 MuJoCo Sim2Sim 检查策略在闭环控制中的表现。

## 学习路线：Day 1–Day 19

学习路线分为五个阶段。当前笔记主要覆盖 Day 1–Day 13，后续阶段作为项目路线持续补充。

| 阶段 | 天数 | 学习主题 | 阶段目标 |
|---|---:|---|---|
| I. 环境与控制系统 | Day 1–7 | 训练入口、任务注册、G1 模型、Observation、Action、PD、Reward、Reset 与 Domain Randomization | 理解机器人环境如何工作 |
| II. RSL-RL 与 PPO | Day 8–11 | Rollout、Transition、Storage、GAE、Actor-Critic、PPO Update、LSTM、Checkpoint | 理解策略如何采样和更新 |
| III. 实验设计 | Day 12–13 | Baseline、单因素实验、Reward 参数修改、TensorBoard 对比 | 从阅读代码走向自主实验 |
| IV. Play 与 Sim2Sim | Day 14–16 | Checkpoint 加载、策略导出、MuJoCo、Observation / Action 接口对齐 | 验证策略的闭环执行 |
| V. 项目复盘 | Day 17–19 | 系统架构图、关键代码讲解、实验复盘、文档整理 | 形成可复现、可解释的项目成果 |

### 已整理的学习内容

- **Day 1–7：** 训练入口和任务注册；G1 关节与配置；Observation 与 Privileged Observation；Action 映射；PD Controller、Torque、Decimation；Reward；Reset、Termination、Command 和随机化。
- **Day 8–11：** Rollout 与数据存储；GAE；Actor-Critic 和 PPO 更新；LSTM；训练、Checkpoint 与策略推理。
- **Day 12–13：** Baseline 建立与第一次单因素实验，围绕 Action Rate Reward 权重变化展开分析。

完整目录和每天的阅读任务请以[在线学习平台](https://shini-chi33.github.io/unitree-rl-gym-study/)为准。

## 核心技术脉络

### 1. 从训练入口到机器人环境

项目重点追踪如下调用链：

```text
train.py
  ├── import legged_gym.envs
  │     └── task_registry.register(...)
  ├── task_registry.make_env(...)
  │     └── G1 environment
  ├── task_registry.make_alg_runner(...)
  │     └── OnPolicyRunner
  └── ppo_runner.learn(...)
        ├── Rollout
        ├── Advantage / GAE
        └── PPO Update
```

通过这条链路，理解任务名称如何映射到环境类和配置类，以及环境、训练配置和算法 Runner 如何组合起来。

### 2. G1 的感知、动作与控制

学习笔记围绕以下关键接口展开：

- **Observation：** Actor 输入与 Critic 使用的特权信息，以及它们在环境代码中的构造过程。
- **Action：** 策略输出如何映射为关节目标位置。
- **PD Control：** 关节目标如何转化为控制力矩。
- **Multi-rate simulation：** 策略控制频率、物理仿真步长与 decimation 之间的关系。

其中重点追踪的映射关系为：

```text
Policy Action
    ↓
Joint Target
    ↓
PD Controller
    ↓
Joint Torque
    ↓
Physics Simulation
    ↓
New Observation
```

### 3. PPO 训练机制

不只停留在 PPO 的目标函数，而是沿代码理解完整的数据流：

```text
Environment Interaction
        ↓
   Rollout Buffer
        ↓
 Returns / Advantages (GAE)
        ↓
 Actor-Critic Optimization
        ↓
    Updated Policy
        ↺
```

重点学习 On-Policy 数据采集、优势估计、Policy Loss、Value Loss、Entropy，以及 LSTM 在策略网络中的作用。

### 4. Baseline 与单因素实验

项目强调实验可解释性，而不是只追求一次训练的奖励数值。

已整理的实验思路包括：

- 固定 Baseline 配置，记录训练曲线和关键 Reward 项。
- 每次只修改一个因素，避免把多个参数变化混在一起。
- 对比 `mean_reward`、`mean_episode_length`、速度跟踪奖励和 Action Rate 等指标。
- 分析奖励权重变化是否真正改变了动作平滑性，以及是否影响速度跟踪表现。

当前笔记中的示例实验围绕 Action Rate Reward 权重从 `-0.01` 调整到 `-0.02` 展开。该修改首先是一个待验证的实验假设，不预设它一定会改善行走表现。

### 5. Play 与 Sim2Sim 闭环验证

学习路线进一步延伸到训练后的策略使用：

- 加载训练 Checkpoint 并运行策略推理。
- 导出 TorchScript 策略。
- 在 MuJoCo 中对接策略输入和动作输出。
- 通过速度指令变化及外部扰动观察闭环跟踪行为。

核心关注点是训练环境与部署仿真之间的 Observation、Action 和控制接口是否一致，而不只是策略能否成功加载。

## 仓库结构

```text
unitree-rl-gym-study/
├── content/
│   ├── index.md
│   └── 宇树机器人仓库学习/
│       ├── 总览.md
│       ├── 前置知识.md
│       └── Day*.md
├── quartz/                  # Quartz 子模块
├── custom-plugins/
│   └── normalize-math/
├── quartz.config.ts
└── README.md
```

- `content/`：学习平台的主要内容。
- `content/宇树机器人仓库学习/`：每日代码精读任务、推导和实验记录。
- `quartz/`：Quartz 网站构建框架。
- `custom-plugins/`：项目使用的自定义内容处理插件。
- `quartz.config.ts`：网站配置，包括 MathJax 数学公式渲染。

## 本地运行学习网站

项目使用 Quartz 生成静态网站。首次克隆时需要同时获取 Quartz 子模块：

```bash
git clone --recursive https://github.com/SHini-CHi33/unitree-rl-gym-study.git
cd unitree-rl-gym-study/quartz
npm install
npx quartz build -d ../content --serve
```

启动后，根据终端输出在浏览器中打开本地预览地址。

修改笔记后，可以重新构建静态网站：

```bash
npx quartz build -d ../content
```

## 参考项目

- [Unitree Robotics — unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)：G1 强化学习训练工程。
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)：On-Policy 强化学习训练框架。
- [Quartz](https://github.com/jackyzha0/quartz)：学习网站的静态站点生成框架。
- [MuJoCo](https://mujoco.org/)：Sim2Sim 闭环仿真验证环境。

## 项目理念

**Read the code. Understand the mechanism. Change one factor. Verify the behavior.**

我希望最终留下的不只是“跑通过一次训练”的记录，而是一套能够追溯到源码、能够解释数学机制、能够复现实验过程，并且能够用闭环行为验证结论的学习与研究记录。
