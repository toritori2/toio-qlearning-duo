# toio-qlearning-duo

Visualizing **Q-learning with epsilon-greedy decay** using **two Sony toio™ cubes** in Python, with an interactive **Shiny for Python** dashboard and CSV/JSON map support.

> *Inspired by a Q-learning visualization demo with toio shown at a Hokkaido University festival.*

## Features
- **Two-cube parallel learning:** Shared Q-table with collision avoidance (`reserved_cells`).
- **Epsilon-greedy optimization:** Smooth transition from exploration (orange LED) to exploitation (blue LED).
- **Flexible maps:** Edit simple grids in **CSV** (Excel/Sheets friendly) or use **JSON** for start positions, rewards, and mat offsets.
- **Simulation-first:** Run the full Q-learning loop without physical hardware.
- **Live Shiny dashboard:** View the Q-table heatmap, cube positions, and epsilon decay in real time.

## Quick Start (Simulation Only)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## License
MIT License — see [LICENSE](LICENSE) for details.