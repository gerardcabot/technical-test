from src.worldcup.data import load_xt_grid

PITCH_LENGTH = 120
PITCH_WIDTH = 80


def xt_at(location: list[float]) -> float:
    grid = load_xt_grid()
    rows, cols = grid.shape
    col = min(max(int(location[0] / PITCH_LENGTH * cols), 0), cols - 1)
    row = min(max(int(location[1] / PITCH_WIDTH * rows), 0), rows - 1)
    return float(grid[row, col])


def xt_added(start: list[float], end: list[float]) -> float:
    return xt_at(end) - xt_at(start)
