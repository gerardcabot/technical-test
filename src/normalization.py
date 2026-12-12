import pandas as pd

MINUTES_COLUMN = "player_match_minutes"
METRIC_PREFIX = "player_match_"
MATCH_KEYS = ["game_statsbomb_id", "team_id_statsbomb_api"]

TEAM_SHARE = [
    "passes",
    "touches",
    "deep_progressions",
    "op_f3_passes",
    "defensive_actions",
    "ball_recoveries",
    "fhalf_ball_recoveries",
    "tackles",
    "interceptions",
    "clearances",
    "pressures",
    "counterpressures",
    "pressure_regains",
    "np_xg",
    "np_shots",
    "dribbles",
    "touches_inside_box",
    "op_xgchain",
]


def per_90(total: pd.Series, minutes: pd.Series) -> pd.Series:
    return total * 90 / minutes


def metric_column(metric: str) -> str:
    return f"{METRIC_PREFIX}{metric}"


def team_possession(player_games: pd.DataFrame, team_games: pd.DataFrame) -> pd.Series:
    possession = team_games.set_index(["game_statsbomb_id", "team_statsbomb_id"])["team_match_possession"]
    keys = pd.MultiIndex.from_frame(player_games[MATCH_KEYS])
    return pd.Series(possession.reindex(keys).to_numpy(), index=player_games.index, name="team_possession")


def on_pitch_fraction(player_games: pd.DataFrame) -> pd.Series:
    duration = player_games.groupby(MATCH_KEYS)[MINUTES_COLUMN].transform("max")
    return (player_games[MINUTES_COLUMN] / duration).clip(upper=1).rename("on_pitch_fraction")


def team_on_pitch(player_games: pd.DataFrame, metrics: list[str], fraction: pd.Series) -> pd.DataFrame:
    columns = [metric_column(metric) for metric in metrics]
    totals = player_games.groupby(MATCH_KEYS)[columns].transform("sum")
    on_pitch = totals.mul(fraction, axis=0)
    return on_pitch.set_axis([f"{metric}_team_on_pitch" for metric in metrics], axis=1)


def enrich_player_games(player_games: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    team = team_possession(player_games, team_games)
    fraction = on_pitch_fraction(player_games)
    return pd.concat(
        [
            player_games,
            team,
            fraction,
            team_on_pitch(player_games, TEAM_SHARE, fraction),
        ],
        axis=1,
    )
