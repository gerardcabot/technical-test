from enum import StrEnum

import pandas as pd


class Role(StrEnum):
    PIVOT = "pivot"
    WINGER = "winger"


class Status(StrEnum):
    CORE = "core"
    TOLERANCE = "tolerance"
    OUT = "out"


SINGLE_PIVOT_POSITION = "Center Defensive Midfield"
ROLE_POSITIONS: dict[Role, set[str]] = {
    Role.PIVOT: {SINGLE_PIVOT_POSITION, "Left Defensive Midfield", "Right Defensive Midfield"},
    Role.WINGER: {"Left Wing", "Right Wing", "Left Midfield", "Right Midfield"},
}

TOLERANCE = 0.10
CORE_SHARE = 0.50
MIN_SHARE = 0.35
MIN_SEASON_MINUTES: dict[str, float] = {"2025/2026": 900, "2026/2027": 450}
ENOUGH_ROLE_MINUTES_RATIO = 0.5
MIN_ROLE_GAMES = 5

STATUS_RANK: dict[Status, int] = {Status.CORE: 0, Status.TOLERANCE: 1, Status.OUT: 2}

SEASON_KEYS = ["season", "player_id"]
MINUTES_COLUMN = "player_match_minutes"

RESULT_COLUMNS = [
    "season",
    "player_id",
    "player_name",
    "main_team",
    "role",
    "status",
    "share_status",
    "minutes_status",
    "games",
    "role_games",
    "minutes",
    "role_minutes",
    "role_share",
    "single_pivot_share",
    "sub_share",
    "enough_role_minutes",
    "near_enough_role_minutes",
]


def status_from_thresholds(value: pd.Series, core_threshold: float, tolerance_threshold: float) -> pd.Series:
    status = pd.Series(Status.OUT, index=value.index, dtype=object)
    status[value >= tolerance_threshold] = Status.TOLERANCE
    status[value >= core_threshold] = Status.CORE
    return status


def worst_status(first: pd.Series, second: pd.Series) -> pd.Series:
    first_is_worse = first.map(STATUS_RANK) >= second.map(STATUS_RANK)
    return first.where(first_is_worse, second)


def main_team(team_names: pd.Series) -> str:
    return team_names.mode().iat[0]


def player_season_minutes(player_games: pd.DataFrame) -> pd.DataFrame:
    minutes = player_games[MINUTES_COLUMN]
    position = player_games["position"]
    games = player_games[["season", "player_id", "player_name", "team_name", "game_id", MINUTES_COLUMN]].assign(
        sub_minutes=minutes.where(player_games["first_minute"] > 0, 0),
        pivot_minutes=minutes.where(position.isin(ROLE_POSITIONS[Role.PIVOT]), 0),
        single_pivot_minutes=minutes.where(position == SINGLE_PIVOT_POSITION, 0),
        winger_minutes=minutes.where(position.isin(ROLE_POSITIONS[Role.WINGER]), 0),
    )
    games = games.assign(
        pivot_game_id=games["game_id"].where(games["pivot_minutes"] > 0),
        winger_game_id=games["game_id"].where(games["winger_minutes"] > 0),
    )
    summary = games.groupby(SEASON_KEYS).agg(
        player_name=("player_name", "first"),
        main_team=("team_name", main_team),
        games=("game_id", "nunique"),
        minutes=(MINUTES_COLUMN, "sum"),
        pivot_minutes=("pivot_minutes", "sum"),
        single_pivot_minutes=("single_pivot_minutes", "sum"),
        winger_minutes=("winger_minutes", "sum"),
        sub_minutes=("sub_minutes", "sum"),
        pivot_games=("pivot_game_id", "nunique"),
        winger_games=("winger_game_id", "nunique"),
    )
    for prefix in ["pivot", "single_pivot", "winger", "sub"]:
        summary[f"{prefix}_share"] = summary[f"{prefix}_minutes"] / summary["minutes"]
    return summary.reset_index()


def classify_roles(season_minutes: pd.DataFrame) -> pd.DataFrame:
    min_minutes = season_minutes["season"].map(MIN_SEASON_MINUTES)
    minutes_status = status_from_thresholds(season_minutes["minutes"], min_minutes, min_minutes * (1 - TOLERANCE))
    enough_threshold = min_minutes * ENOUGH_ROLE_MINUTES_RATIO
    role_tables = []
    for role in Role:
        role_share = season_minutes[f"{role}_share"]
        role_minutes = season_minutes[f"{role}_minutes"]
        share_status = status_from_thresholds(role_share, CORE_SHARE, MIN_SHARE * (1 - TOLERANCE))
        role_tables.append(
            season_minutes.assign(
                role=role,
                role_games=season_minutes[f"{role}_games"],
                role_minutes=role_minutes,
                role_share=role_share,
                share_status=share_status,
                minutes_status=minutes_status,
                status=worst_status(share_status, minutes_status),
                enough_role_minutes=role_minutes >= enough_threshold,
                near_enough_role_minutes=role_minutes >= enough_threshold * (1 - TOLERANCE),
            )
        )
    return pd.concat(role_tables, ignore_index=True)[RESULT_COLUMNS]
