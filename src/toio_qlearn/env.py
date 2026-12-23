import csv
import json
from pathlib import Path

import numpy as np

# Actions: 0=Up, 1=Down, 2=Left, 3=Right
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class GridWorldEnv:
    def __init__(
        self,
        grid: np.ndarray,
        starts: list[tuple[int, int]] | None = None,
        goal: tuple[int, int] | None = None,
        rewards: dict | None = None,
        origin_xy: tuple[int, int] = (100, 100),
        cell_size: int = 60,
    ):
        self.grid = np.array(grid, dtype=int)
        self.rows, self.cols = self.grid.shape
        self.origin_xy = tuple(origin_xy)
        self.cell_size = cell_size

        # Find goal from grid value 2 if not explicitly passed
        if goal is None:
            matches = np.argwhere(self.grid == 2)
            if len(matches) == 0:
                raise ValueError("Map must contain a goal cell (value 2).")
            self.goal = (int(matches[0][0]), int(matches[0][1]))
        else:
            self.goal = tuple(goal)

        # Default start positions for two cubes
        if starts is None:
            self.starts = [(0, 0), (0, self.cols - 1)]
        else:
            self.starts = [tuple(s) for s in starts]

        self.rewards = {
            "step": -1,
            "wall": -10,
            "collision": -2,
            "goal": 100,
        }
        if rewards:
            self.rewards.update(rewards)

    @classmethod
    def from_file(cls, path: str | Path) -> "GridWorldEnv":
        path = Path(path)
        if path.suffix.lower() == ".csv":
            with open(path, newline="", encoding="utf-8") as f:
                grid = np.array([[int(x) for x in row] for row in csv.reader(f) if row])
            return cls(grid=grid)

        if path.suffix.lower() == ".json":
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return cls(
                grid=np.array(data["grid"], dtype=int),
                starts=data.get("starts"),
                goal=data.get("goal"),
                rewards=data.get("rewards"),
                origin_xy=data.get("origin_xy", (100, 100)),
                cell_size=data.get("cell_size_mm", 60),
            )

        raise ValueError(f"Unsupported map format: {path.suffix}")

    def step(
        self,
        state: tuple[int, int],
        action: int,
        reserved_cells: set[tuple[int, int]] | None = None,
    ) -> tuple[tuple[int, int], float, bool]:
        """Return (next_state, reward, done) for a single cube step."""
        if state == self.goal:
            return state, 0.0, True

        dr, dc = ACTIONS[action]
        nr, nc = state[0] + dr, state[1] + dc
        reserved = reserved_cells or set()

        out_of_bounds = not (0 <= nr < self.rows and 0 <= nc < self.cols)
        hit_wall = not out_of_bounds and self.grid[nr, nc] == 1
        collision = (nr, nc) in reserved

        if out_of_bounds or hit_wall:
            return state, float(self.rewards["wall"]), False
        if collision:
            return state, float(self.rewards["collision"]), False
        if (nr, nc) == self.goal:
            return (nr, nc), float(self.rewards["goal"]), True

        return (nr, nc), float(self.rewards["step"]), False

    def grid_to_mat(self, state: tuple[int, int]) -> tuple[int, int]:
        """Convert (row, col) to toio mat (x, y) coordinates."""
        r, c = state
        ox, oy = self.origin_xy
        return ox + c * self.cell_size, oy + r * self.cell_size
