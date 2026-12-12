# Pluto Data technical test

Two parts:

1. **Scouting (Portuguese Segunda Liga):** a single-pivot defensive midfielder and a winger for a possession-based, counterpressing team, using StatsBomb data (2025/26 and 2026/27).
2. **World Cup 2022 (StatsBomb open data):** the player who most improved his team's chances of winning the tournament (Win Shares), the most important indicators of value and how they vary by team.

## Setup

```bash
uv sync
```

The data is not included (`data/raw/` is ignored by git).

- Part 1: place `game_metadata.csv`, `team_game_info.csv`, `player_game_info.csv` and `player_profiles.csv` in `data/raw/segunda_liga/`.
- Part 2: download the World Cup 2022 files from [StatsBomb open data](https://github.com/statsbomb/open-data) into `data/raw/worldcup_2022/`, keeping the same layout (`matches/43/106.json`, `events/`, `lineups/`), and the public expected threat grid [`open_xt_12x8_v1.json`](https://karun.in/blog/data/open_xt_12x8_v1.json) into `data/raw/xt/`.

## Structure

- `src/`: Part 1 (cleaning, positions, normalization, aggregation, team style, reliability and shrinkage, scoring and shortlists, bootstrap).
- `src/worldcup/`: Part 2 (minutes from events, player metrics, xT, reliability, team shares, outliers by position, title weights, Win Shares, team indicators).
- `notebooks/part1_scouting/`: run in order, from `01_cleaning_and_exploration` to `06_scoring`.
- `notebooks/part2_worldcup/`: run in order, from `01_data_and_minutes` to `06_figures`. Each notebook writes its tables to `data/processed/worldcup/` for the next ones.
- `output/part2/`: figures.
