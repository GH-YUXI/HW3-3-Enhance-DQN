"""Gridworld compatibility layer for HW3-3.

This module offers a small Gridworld environment with the same basic API used in
Deep Reinforcement Learning in Action Chapter 3:

    game = Gridworld(size=4, mode="random")
    state = game.board.render_np().reshape(1, 64)
    game.makeMove("u")
    reward = game.reward()

If you copy the original book Gridworld implementation into the project and
import it yourself, you can replace this class easily. The fallback environment
keeps the assignment runnable as a standalone GitHub repository.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, List, Tuple

import numpy as np

Position = Tuple[int, int]


ACTION_TO_DELTA: Dict[str, Position] = {
    "u": (-1, 0),
    "d": (1, 0),
    "l": (0, -1),
    "r": (0, 1),
}


@dataclass
class BoardView:
    env: "Gridworld"

    def render_np(self) -> np.ndarray:
        """Return a 4-channel board representation: player, goal, pit, wall."""
        size = self.env.size
        board = np.zeros((4, size, size), dtype=np.float32)
        board[0, self.env.player[0], self.env.player[1]] = 1.0
        board[1, self.env.goal[0], self.env.goal[1]] = 1.0
        board[2, self.env.pit[0], self.env.pit[1]] = 1.0
        board[3, self.env.wall[0], self.env.wall[1]] = 1.0
        return board


class Gridworld:
    """Small Gridworld compatible with the DRL in Action Chapter 3 examples.

    Modes:
      - static: fixed layout
      - player: fixed goal/pit/wall, random player
      - random: player, goal, pit, and wall are randomized every episode

    Reward design follows the common book example style:
      - +10 when player reaches goal
      - -10 when player reaches pit
      - -1 otherwise, including bumping into wall or board boundary
    """

    def __init__(self, size: int = 4, mode: str = "random", max_steps: int = 30, seed: int | None = None):
        if size < 4:
            raise ValueError("size must be at least 4 for this fallback environment")
        if mode not in {"static", "player", "random"}:
            raise ValueError("mode must be 'static', 'player', or 'random'")
        self.size = size
        self.mode = mode
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.steps = 0
        self._terminal = False
        self._last_reward = -1.0
        self.board = BoardView(self)
        self._reset_layout()

    def _reset_layout(self) -> None:
        static_positions = {
            "player": (0, 0),
            "goal": (self.size - 1, self.size - 1),
            "pit": (self.size - 1, 0),
            "wall": (1, 1),
        }
        if self.mode == "static":
            self.player = static_positions["player"]
            self.goal = static_positions["goal"]
            self.pit = static_positions["pit"]
            self.wall = static_positions["wall"]
            return

        if self.mode == "player":
            self.goal = static_positions["goal"]
            self.pit = static_positions["pit"]
            self.wall = static_positions["wall"]
            self.player = self._sample_empty([self.goal, self.pit, self.wall])
            return

        positions = self._sample_many(4)
        self.player, self.goal, self.pit, self.wall = positions

    def _sample_empty(self, occupied: List[Position]) -> Position:
        all_cells = [(r, c) for r in range(self.size) for c in range(self.size)]
        choices = [cell for cell in all_cells if cell not in occupied]
        return self.rng.choice(choices)

    def _sample_many(self, n: int) -> List[Position]:
        all_cells = [(r, c) for r in range(self.size) for c in range(self.size)]
        return self.rng.sample(all_cells, n)

    def makeMove(self, action: str) -> None:
        if self._terminal:
            return
        if action not in ACTION_TO_DELTA:
            raise ValueError(f"unknown action: {action}")

        dr, dc = ACTION_TO_DELTA[action]
        nr = self.player[0] + dr
        nc = self.player[1] + dc
        self.steps += 1

        if nr < 0 or nr >= self.size or nc < 0 or nc >= self.size:
            self._last_reward = -1.0
            if self.steps >= self.max_steps:
                self._terminal = True
            return

        candidate = (nr, nc)
        if candidate == self.wall:
            self._last_reward = -1.0
            if self.steps >= self.max_steps:
                self._terminal = True
            return

        self.player = candidate
        if self.player == self.goal:
            self._last_reward = 10.0
            self._terminal = True
        elif self.player == self.pit:
            self._last_reward = -10.0
            self._terminal = True
        else:
            self._last_reward = -1.0
            if self.steps >= self.max_steps:
                self._terminal = True

    def reward(self) -> float:
        return float(self._last_reward)

    @property
    def done(self) -> bool:
        return self._terminal

    def display(self) -> str:
        grid = [["." for _ in range(self.size)] for _ in range(self.size)]
        grid[self.goal[0]][self.goal[1]] = "G"
        grid[self.pit[0]][self.pit[1]] = "P"
        grid[self.wall[0]][self.wall[1]] = "W"
        grid[self.player[0]][self.player[1]] = "A"
        return "\n".join(" ".join(row) for row in grid)


def state_to_tensor_np(game: Gridworld, noise: float = 0.01) -> np.ndarray:
    state = game.board.render_np().reshape(1, 64).astype(np.float32)
    if noise > 0:
        state = state + (np.random.rand(1, 64).astype(np.float32) * noise)
    return state
