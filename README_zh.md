# Unitree RL-Gym G1：强化学习源码精读笔记

**围绕 Unitree G1 人形机器人行走任务，按学习进度整理的源码阅读、算法理解与实验设计笔记。**

[English README](README.md) · [在线学习平台](https://shini-chi33.github.io/unitree-rl-gym-study/) · [GitHub 仓库](https://github.com/SHini-CHi33/unitree-rl-gym-study)

![Unitree RL-Gym 学习平台首页预览](site-assets/homepage-preview.svg)

## 项目介绍

本仓库记录对官方 [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym) 中 G1 强化学习行走工程，以及 [RSL-RL](https://github.com/leggedrobotics/rsl_rl) 训练框架的独立、逐日源码精读过程。

笔记围绕真实代码组织：从配置加载、任务注册、仿真环境，到 Observation、Action、PD 控制，再到 Rollout、GAE、Actor-Critic、PPO 更新与 LSTM。每个主题尽量对应具体文件、函数、张量维度、公式和工程细节，而不只停留在概念介绍。

## 当前学习进度

**目前已整理 Day 1–Day 13 共 13 篇学习笔记。** Day 14–Day 19 属于后续学习路线，不代表已经完成。

| 阶段 | 笔记 | 主要内容 |
|---|---|---|
| 一、环境与控制系统 | Day 1–7 | 训练入口与 task registry、G1 模型与关节配置、Actor / Critic 观测、动作到关节目标映射、PD 控制与仿真 decimation、Reward、Reset / Termination / Domain Randomization |
| 二、RSL-RL 与 PPO | Day 8–11 | Rollout、Transition、Storage、GAE、Actor-Critic、PPO 更新与损失、Recurrent Actor-Critic 和 LSTM 隐状态 |
| 三、Baseline 与实验设计 | Day 12–13 | Baseline 配置与 TensorBoard 指标、Action Rate Reward 权重的单因素实验 |
| 四、Play 与 Sim2Sim | 后续路线 | Checkpoint 加载、策略推理与导出、MuJoCo 仿真、Observation / Action 接口对齐 |
| 五、项目复盘 | 后续路线 | 系统架构、关键代码讲解、实验复盘与文档整理 |

## 核心学习内容

### G1 的观测、动作与控制链路

笔记沿着策略输出追踪到机器人仿真：

```text
Observation
    ↓
Actor / Critic
    ↓
Action
    ↓
关节目标映射
    ↓
PD Controller
    ↓
关节力矩
    ↓
物理仿真
    ↓
下一时刻 Observation
```

重点检查 Actor Observation、Critic 使用的特权观测、Action 维度、目标关节角缩放、PD 参数，以及物理仿真步长和策略控制 decimation 之间的关系。

### RSL-RL 与 PPO

算法部分主要追踪实际代码中的数据流，而不只介绍 PPO 目标函数：

```text
Environment Interaction
        ↓
Rollout Storage
        ↓
Returns / Advantages (GAE)
        ↓
Actor-Critic / Recurrent Policy
        ↓
PPO Update
        ↓
Updated Policy
```

包括 Rollout 数据保存、Recurrent Mini-batch、Policy / Value Loss，以及 LSTM 隐状态如何保存、重置并参与训练。

### Baseline 与单因素实验笔记

Day 12 记录 Baseline 的建立方式：保存配置和代码版本、启动训练、读取 TensorBoard 指标。Day 13 围绕 G1 的 `action_rate` Reward Scale 从 `-0.01` 调整至 `-0.02`，讨论在其他条件尽量不变时如何设计对照。

这里的核心是实验假设：增大 Action Rate 惩罚可能减少相邻时刻的动作变化，但也可能影响速度跟踪。仓库记录了实验设计和比较方法，不把这一参数修改表述为已经得到量化验证的性能提升。

## 推荐阅读顺序

1. 先看[在线学习平台](https://shini-chi33.github.io/unitree-rl-gym-study/)中的路线总览。
2. 阅读[总览](content/宇树机器人仓库学习/总览.md)和[前置知识](content/宇树机器人仓库学习/前置知识.md)。
3. 按 Day 1 至 Day 13 顺序精读每日笔记。
4. 通过每篇笔记中的官方链接回到 Unitree 与 RSL-RL 上游代码核对实现。

## 本地运行学习网站

网站基于 [Quartz](https://github.com/jackyzha0/quartz) 构建。克隆时请同时拉取 Quartz 子模块：

```bash
git clone --recursive https://github.com/SHini-CHi33/unitree-rl-gym-study.git
cd unitree-rl-gym-study/quartz
npm install
npx quartz build -d ../content --serve
```

仅构建静态网站：

```bash
npx quartz build -d ../content
```

## 仓库结构

```text
unitree-rl-gym-study/
├── content/
│   ├── index.md
│   └── 宇树机器人仓库学习/
│       ├── 总览.md
│       ├── 前置知识.md
│       └── Day1.md ... Day13.md
├── site-assets/
│   └── homepage-preview.svg
├── quartz/                 # Quartz 子模块
├── custom-plugins/
├── quartz.config.ts
└── quartz.layout.ts
```

- `content/`：学习平台首页与源码精读笔记。
- `site-assets/`：README 使用的预览素材。
- `quartz/`：Quartz 静态站点框架子模块。
- `custom-plugins/`：项目自定义的 Quartz 内容处理插件。

## 参考项目

- [Unitree Robotics — unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
- [Quartz](https://github.com/jackyzha0/quartz)
- [MuJoCo](https://mujoco.org/)

## 项目边界与来源说明

本仓库是独立的学习笔记和实验记录，不是 Unitree 官方实现，也不替代上游训练代码。笔记描述源码阅读与学习实验；尚未完成的 Play / Sim2Sim 内容仍属于后续路线。上游代码、模型和资源请遵循各自项目的许可证。
