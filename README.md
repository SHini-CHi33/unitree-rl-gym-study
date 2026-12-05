# Unitree RL-Gym G1 — Source Code Study Notes

**A structured, code-first learning notebook on humanoid locomotion, reinforcement learning, and the Unitree G1 training pipeline.**

[中文说明](README_zh.md) · [Study website](https://shini-chi33.github.io/unitree-rl-gym-study/) · [GitHub repository](https://github.com/SHini-CHi33/unitree-rl-gym-study)

![Unitree RL-Gym Study homepage preview](site-assets/homepage-preview.svg)

## What this repository is

This repository documents an independent, day-by-day study of the official [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym) G1 locomotion project and its [RSL-RL](https://github.com/leggedrobotics/rsl_rl) training stack. It focuses on tracing how configuration, simulation, observations, actions, control, rollout collection, and PPO updates fit together.

The notes are intended to move beyond merely launching a training command: each topic is connected to the relevant source files, key functions, tensor shapes, equations, and engineering decisions.

## Learning progress

**Thirteen daily study notes are currently available (Day 1–Day 13).** The remaining topics are listed as a roadmap, not as completed work.

| Stage | Notes | Topics |
|---|---|---|
| I. Environment and control | Day 1–7 | Training entry point and task registry; G1 model and joint configuration; actor / critic observations; action-to-joint-target mapping; PD control and simulation decimation; reward functions; reset, termination, commands, and domain randomization |
| II. RSL-RL and PPO | Day 8–11 | Rollout and transition storage; GAE; Actor-Critic; PPO update and losses; recurrent Actor-Critic and LSTM hidden-state handling |
| III. Baseline and experiment design | Day 12–13 | Baseline configuration and TensorBoard metrics; a one-factor Action Rate reward-weight study |
| IV. Play and Sim2Sim | Roadmap | Checkpoint loading, policy inference and export, MuJoCo rollout, and observation / action interface alignment |
| V. Project review | Roadmap | System architecture, code walkthrough, experiment review, and documentation |

## Core topics

### G1 observation, action, and control

The notes follow the control path from policy output to the simulated robot:

```text
Observation
    ↓
Actor / Critic
    ↓
Action
    ↓
Joint target mapping
    ↓
PD controller
    ↓
Joint torque
    ↓
Physics simulation
    ↓
Next observation
```

The G1 notes inspect the configured actor observation, privileged critic observation, action dimension, target-angle scaling, PD gains, and the relationship between physics time step and policy decimation.

### RSL-RL and PPO

The algorithm notes trace the implementation rather than only presenting the PPO objective:

```text
Environment interaction
        ↓
Rollout storage
        ↓
Returns and advantages (GAE)
        ↓
Actor-Critic / recurrent policy
        ↓
PPO optimization
        ↓
Updated policy
```

They cover rollout data, recurrent mini-batches, policy and value losses, and how LSTM hidden states are stored, reset, and reused during training.

### Baseline and one-factor experiment notes

Day 12 documents how to define a baseline, record the configuration and code revision, launch a controlled run, and interpret TensorBoard metrics. Day 13 studies changing the G1 `action_rate` reward scale from `-0.01` to `-0.02`, while keeping other factors fixed.

The notebook treats this as an experiment hypothesis: a stronger action-rate penalty may encourage smaller action changes, but could also trade off against velocity tracking. The repository documents the design and comparison method; it does not claim a quantified improvement or a general performance result from this parameter change.

## Where to start

1. Open the [study website](https://shini-chi33.github.io/unitree-rl-gym-study/) for the visual learning roadmap.
2. Read [Overview](content/宇树机器人仓库学习/总览.md) and [Prerequisites](content/宇树机器人仓库学习/前置知识.md).
3. Follow the daily notes from [Day 1](content/宇树机器人仓库学习/Day1.md) to Day 13.
4. Use the official Unitree and RSL-RL repositories linked in each note to verify implementation details against the upstream source.

## Run the study website locally

The website is built with [Quartz](https://github.com/jackyzha0/quartz). Clone the repository with its Quartz submodule:

```bash
git clone --recursive https://github.com/SHini-CHi33/unitree-rl-gym-study.git
cd unitree-rl-gym-study/quartz
npm install
npx quartz build -d ../content --serve
```

To build the static site without the local preview server:

```bash
npx quartz build -d ../content
```

## Repository structure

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
├── quartz/                 # Quartz submodule
├── custom-plugins/
├── quartz.config.ts
└── quartz.layout.ts
```

- `content/`: the homepage and source-code study notes.
- `site-assets/`: repository-level preview assets used by the README.
- `quartz/`: the static-site framework submodule.
- `custom-plugins/`: project-specific Quartz content processing.

## Upstream references

- [Unitree Robotics — unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
- [Quartz](https://github.com/jackyzha0/quartz)
- [MuJoCo](https://mujoco.org/)

## Scope and attribution

This is an independent learning-notes repository, not the official Unitree implementation and not a replacement for the upstream training code. The notes describe source code and study experiments; unfinished Play / Sim2Sim topics remain roadmap items. Please refer to upstream projects for their code, model, and asset licenses.
