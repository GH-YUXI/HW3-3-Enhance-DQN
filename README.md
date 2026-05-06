# HW3-3: Enhanced DQN for Random Mode with Training Tips

This repository is for **Homework 3-3: Enhance DQN for random mode WITH Training Tips**.

It is based on the DQN idea from *Deep Reinforcement Learning in Action* Chapter 3, where a DQN agent learns to solve a 4x4 Gridworld using neural-network Q-value estimation, experience replay, and target-network stabilization.

This version refactors the original PyTorch-style DQN training loop into a **PyTorch Lightning** project and adds several training techniques to improve learning stability in **random mode**.

---

## What is implemented?

- DQN model converted into a PyTorch Lightning training structure
- Random-mode Gridworld environment
- Experience Replay Buffer
- Target Network
- Double-DQN-style target calculation
- Huber loss (`SmoothL1Loss`)
- Gradient clipping
- Cosine learning-rate scheduling
- Epsilon-greedy exploration with epsilon decay
- Optional Dueling DQN model architecture
- Evaluation script that reports win rate and average reward

---

## Manual optimization clipping note

This project uses `self.automatic_optimization = False` because the RL update step is controlled manually inside `training_step()`. Therefore, gradient clipping is applied manually with:

```python
self.clip_gradients(optimizer, gradient_clip_val=..., gradient_clip_algorithm="norm")
```

Do **not** pass `gradient_clip_val` to `L.Trainer(...)` in this project. Lightning only supports Trainer-level automatic gradient clipping for automatic optimization.

## Project Structure

```text
hw3-3-lightning-dqn-random/
├── README.md
├── requirements.txt
├── src/
│   ├── gridworld_compat.py
│   ├── replay_buffer.py
│   ├── models.py
│   ├── lightning_dqn.py
│   └── plot_metrics.py
├── reports/
│   └── HW3-3_Short_Understanding_Report.md
└── docs/
    └── index.html
```

---

## Why random mode?

In `static` mode, the Gridworld layout is fixed.  
In `player` mode, only the player location changes.  
In `random` mode, the player, goal, pit, and wall can change across episodes.

Therefore, random mode is harder because the agent cannot simply memorize one path. It must learn a more general Q-function that works across many possible board layouts.

```python
from gridworld_compat import Gridworld

game = Gridworld(size=4, mode="random")
```

---

## Method Overview

```mermaid
flowchart TD
    A[Random-mode Gridworld] --> B[Observe state]
    B --> C[Online DQN predicts Q-values]
    C --> D[Epsilon-greedy action selection]
    D --> E[Environment step]
    E --> F[Store transition in replay buffer]
    F --> G[Sample mini-batch]
    G --> H[Compute target with target network]
    H --> I[Huber loss]
    I --> J[Gradient clipping]
    J --> K[Optimizer step]
    K --> L[LR scheduler step]
    L --> M[Periodically sync target network]
    M --> B
```

---

## PyTorch Lightning Conversion

The original notebook-style DQN loop is converted into a `LightningModule`:

```python
class LightningDQN(L.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.online_net = DQN()
        self.target_net = DQN()
        self.replay = ReplayBuffer(config.replay_size)
        self.loss_fn = nn.SmoothL1Loss()
```

The environment interaction and replay-buffer update are handled inside `training_step()`.

---

## Training Tips Added

| Technique | Code Location | Purpose |
|---|---|---|
| Experience Replay | `ReplayBuffer` | Reduces correlation between consecutive samples |
| Target Network | `self.target_net` | Stabilizes Q-target calculation |
| Double-DQN-style target | `next_actions = online_net(...).argmax(...)` | Reduces Q-value overestimation |
| Huber Loss | `nn.SmoothL1Loss()` | Less sensitive to large TD errors than MSE |
| Gradient Clipping | `self.clip_gradients(...)` | Prevents unstable large updates |
| LR Scheduling | `CosineAnnealingLR` | Gradually adjusts learning rate |
| Epsilon Decay | `epsilon()` | Shifts from exploration to exploitation |

---

## Target Calculation Diagram

```mermaid
flowchart LR
    S2[next_state batch] --> Online[Online Network]
    Online --> A[argmax next action]
    S2 --> Target[Target Network]
    A --> Gather[gather selected Q-value]
    Target --> Gather
    Gather --> Y[TD Target]
    R[reward] --> Y
    D[done flag] --> Y
```

The target is calculated as:

```text
Y = reward + gamma * (1 - done) * target_Q(next_state, online_argmax_action)
```

---

## Optional Dueling Model

This repo also includes an optional Dueling DQN model from HW3-2.

```bash
python src/lightning_dqn.py --model-type dueling --mode random --total-steps 5000
```

```mermaid
flowchart TD
    State[64-dim Gridworld state] --> Feature[Shared feature layers]
    Feature --> V[Value stream: V(s)]
    Feature --> A[Advantage stream: A(s,a)]
    V --> Q[Q-values]
    A --> Q
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Train DQN in Random Mode

```bash
python src/lightning_dqn.py --mode random --model-type dqn --total-steps 5000
```

For a faster test run:

```bash
python src/lightning_dqn.py --mode random --model-type dqn --total-steps 500
```

---

## Train Optional Dueling DQN

```bash
python src/lightning_dqn.py --mode random --model-type dueling --total-steps 5000
```

---

## Evaluation Output

After training, the script writes:

```text
runs/hw3_3/metrics.json
```

Example format:

```json
{
  "metrics": {
    "win_rate": 0.72,
    "avg_reward": -3.45,
    "episodes": 100
  }
}
```

You can print the saved metrics with:

```bash
python src/plot_metrics.py runs/hw3_3/metrics.json
```

---

## Suggested Experiment Table

| Model | Mode | Training Tips | Win Rate | Average Reward |
|---|---|---|---|---|
| Lightning DQN | random | Replay, target network, Huber loss, gradient clipping, LR scheduler | Fill in after run | Fill in after run |
| Lightning Dueling DQN | random | Same tips + dueling architecture | Fill in after run | Fill in after run |

---

## Short Conclusion

The main improvement in HW3-3 is not only changing the code style from PyTorch to PyTorch Lightning, but also making the training loop more stable. Random mode is harder than static or player mode, so stabilization techniques such as replay buffer, target network, Huber loss, gradient clipping, learning-rate scheduling, and epsilon decay are important for improving the DQN learning process.
