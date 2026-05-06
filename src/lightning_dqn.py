"""PyTorch Lightning DQN implementation for random-mode Gridworld.

This file intentionally keeps the training loop educational. The LightningModule
owns the environment interaction, replay buffer, target network, and optimizer.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import json
import math
import os
import random
from typing import Dict, Iterable, List

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    import lightning as L
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Please install dependencies with: pip install -r requirements.txt") from exc

from gridworld_compat import Gridworld, state_to_tensor_np
from models import DQN, DuelingDQN
from replay_buffer import ReplayBuffer

ACTION_SET: Dict[int, str] = {0: "u", 1: "d", 2: "l", 3: "r"}


class DummyRLDataset(Dataset):
    """Lightning needs a dataloader; RL samples are generated online."""

    def __init__(self, length: int):
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> int:
        return idx


@dataclass
class DQNConfig:
    mode: str = "random"
    model_type: str = "dqn"  # dqn or dueling
    total_steps: int = 5000
    batch_size: int = 128
    replay_size: int = 5000
    warmup_steps: int = 500
    gamma: float = 0.95
    lr: float = 1e-3
    min_lr: float = 1e-5
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 4000
    target_sync_interval: int = 200
    max_episode_steps: int = 30
    gradient_clip_val: float = 1.0
    seed: int = 7


class LightningDQN(L.LightningModule):
    """DQN converted to PyTorch Lightning with training stabilizers.

    Training tips included:
      1. Experience replay
      2. Target network
      3. Huber loss instead of plain MSE
      4. Gradient clipping
      5. Cosine learning-rate scheduling
      6. Epsilon decay
    """

    def __init__(self, config: DQNConfig):
        super().__init__()
        self.save_hyperparameters(asdict(config))
        self.config = config
        self.automatic_optimization = False

        if config.model_type == "dueling":
            self.online_net = DuelingDQN()
            self.target_net = DuelingDQN()
        elif config.model_type == "dqn":
            self.online_net = DQN()
            self.target_net = DQN()
        else:
            raise ValueError("model_type must be 'dqn' or 'dueling'")

        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.replay = ReplayBuffer(config.replay_size)
        self.loss_fn = nn.SmoothL1Loss()
        self.env = Gridworld(size=4, mode=config.mode, max_steps=config.max_episode_steps, seed=config.seed)
        self.state = state_to_tensor_np(self.env)
        self.episode_reward = 0.0
        self.episode_count = 0
        self.win_count = 0
        self.recent_rewards: List[float] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.online_net(x)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.config.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.config.total_steps),
            eta_min=self.config.min_lr,
        )
        return [optimizer], [scheduler]

    def train_dataloader(self):
        return DataLoader(DummyRLDataset(self.config.total_steps), batch_size=1)

    def epsilon(self) -> float:
        progress = min(1.0, self.global_step / max(1, self.config.epsilon_decay_steps))
        return self.config.epsilon_start + progress * (self.config.epsilon_end - self.config.epsilon_start)

    def select_action(self, state_np: np.ndarray) -> int:
        if random.random() < self.epsilon():
            return random.randint(0, 3)
        state = torch.tensor(state_np, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return int(self.online_net(state).argmax(dim=1).item())

    def reset_episode(self) -> None:
        self.env = Gridworld(
            size=4,
            mode=self.config.mode,
            max_steps=self.config.max_episode_steps,
            seed=self.config.seed + self.episode_count + 1,
        )
        self.state = state_to_tensor_np(self.env)
        self.episode_reward = 0.0
        self.episode_count += 1

    def environment_step(self) -> None:
        action_idx = self.select_action(self.state)
        action = ACTION_SET[action_idx]
        self.env.makeMove(action)
        reward = self.env.reward()
        next_state = state_to_tensor_np(self.env)
        done = self.env.done

        self.replay.push(self.state, action_idx, reward, next_state, done)
        self.state = next_state
        self.episode_reward += reward

        if done:
            if reward > 0:
                self.win_count += 1
            self.recent_rewards.append(self.episode_reward)
            self.recent_rewards = self.recent_rewards[-100:]
            self.reset_episode()

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers()
        scheduler = self.lr_schedulers()

        self.environment_step()
        if len(self.replay) < max(self.config.warmup_steps, self.config.batch_size):
            self.log("epsilon", self.epsilon(), prog_bar=True)
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(self.config.batch_size, self.device)

        q_values = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double-DQN-style target selection as an extra stabilizer.
            next_actions = self.online_net(next_states).argmax(dim=1)
            next_q_values = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            targets = rewards + self.config.gamma * (1.0 - dones) * next_q_values

        loss = self.loss_fn(q_values, targets)
        optimizer.zero_grad()
        self.manual_backward(loss)
        self.clip_gradients(
            optimizer,
            gradient_clip_val=self.config.gradient_clip_val,
            gradient_clip_algorithm="norm",
        )
        optimizer.step()
        scheduler.step()

        if self.global_step % self.config.target_sync_interval == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        avg_reward = float(np.mean(self.recent_rewards)) if self.recent_rewards else 0.0
        win_rate = self.win_count / max(1, self.episode_count)
        current_lr = optimizer.param_groups[0]["lr"]
        self.log_dict(
            {
                "loss": loss.detach(),
                "epsilon": self.epsilon(),
                "avg_reward_100": avg_reward,
                "train_win_rate": win_rate,
                "lr": current_lr,
                "buffer_size": float(len(self.replay)),
            },
            prog_bar=True,
            on_step=True,
        )
        return loss


def evaluate(model: LightningDQN, n_episodes: int = 100, mode: str = "random", seed: int = 1000) -> Dict[str, float]:
    wins = 0
    rewards = []
    device = model.device
    model.eval()
    for episode in range(n_episodes):
        env = Gridworld(size=4, mode=mode, max_steps=model.config.max_episode_steps, seed=seed + episode)
        state = state_to_tensor_np(env, noise=0.0)
        total_reward = 0.0
        while not env.done:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device)
            with torch.no_grad():
                action_idx = int(model.online_net(state_tensor).argmax(dim=1).item())
            env.makeMove(ACTION_SET[action_idx])
            reward = env.reward()
            total_reward += reward
            state = state_to_tensor_np(env, noise=0.0)
        if reward > 0:
            wins += 1
        rewards.append(total_reward)
    model.train()
    return {
        "win_rate": wins / n_episodes,
        "avg_reward": float(np.mean(rewards)),
        "episodes": n_episodes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HW3-3 PyTorch Lightning DQN for random-mode Gridworld")
    parser.add_argument("--mode", default="random", choices=["static", "player", "random"])
    parser.add_argument("--model-type", default="dqn", choices=["dqn", "dueling"])
    parser.add_argument("--total-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-size", type=int, default=5000)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--target-sync-interval", type=int, default=200)
    parser.add_argument("--gradient-clip-val", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--output-dir", default="runs/hw3_3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    L.seed_everything(args.seed, workers=True)
    config = DQNConfig(
        mode=args.mode,
        model_type=args.model_type,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        replay_size=args.replay_size,
        warmup_steps=args.warmup_steps,
        gamma=args.gamma,
        lr=args.lr,
        min_lr=args.min_lr,
        target_sync_interval=args.target_sync_interval,
        gradient_clip_val=args.gradient_clip_val,
        seed=args.seed,
    )
    model = LightningDQN(config)
    trainer = L.Trainer(
        max_steps=args.total_steps,
        accelerator="auto",
        devices="auto",
        enable_checkpointing=True,
        log_every_n_steps=25,
        default_root_dir=args.output_dir,
        # Do not pass gradient_clip_val here. This module uses manual
        # optimization, so gradient clipping must be called manually inside
        # training_step() with self.clip_gradients(...).
    )
    trainer.fit(model)
    metrics = evaluate(model, n_episodes=args.eval_episodes, mode=args.mode, seed=args.seed + 10_000)
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "metrics.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"config": asdict(config), "metrics": metrics}, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
