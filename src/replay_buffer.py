"""Experience replay buffer for HW3-3."""

from __future__ import annotations

from collections import deque
import random
from typing import Deque, Tuple

import numpy as np
import torch

Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]


class ReplayBuffer:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.memory: Deque[Transition] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.memory)

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int, device: torch.device):
        if batch_size > len(self.memory):
            raise ValueError("batch_size cannot be larger than replay buffer length")
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        state_batch = torch.tensor(np.concatenate(states, axis=0), dtype=torch.float32, device=device)
        action_batch = torch.tensor(actions, dtype=torch.long, device=device)
        reward_batch = torch.tensor(rewards, dtype=torch.float32, device=device)
        next_state_batch = torch.tensor(np.concatenate(next_states, axis=0), dtype=torch.float32, device=device)
        done_batch = torch.tensor(dones, dtype=torch.float32, device=device)
        return state_batch, action_batch, reward_batch, next_state_batch, done_batch
