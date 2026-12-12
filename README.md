# Scouting: defensive midfielder and winger (Portuguese Segunda Liga)

Code for finding a single-pivot defensive midfielder and a winger for a possession-based, counterpressing team, using StatsBomb data from the Portuguese Segunda Liga (2025/26 and 2026/27).

## Setup

```bash
uv sync
```

The data is not included. Place the four CSV files in `data/raw/segunda_liga/`:
`game_metadata.csv`, `team_game_info.csv`, `player_game_info.csv`, `player_profiles.csv`.

## Structure

- `src/`: cleaning, positions, normalization, aggregation, team style, reliability and shrinkage, scoring and shortlists, bootstrap.
- `notebooks/part1_scouting/`: run in order, from `01_cleaning_and_exploration` to `06_scoring`.
