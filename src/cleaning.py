import re

import pandas as pd

SEASON_WITHOUT_360 = "2025/2026"

GOALKEEPER_COLUMNS = [
    "player_match_obv_gk",
    "player_match_penalties_faced",
    "player_match_penalties_conceded",
    "player_match_goals_conceded",
    "player_match_gsaa",
    "player_match_gk_positioning_error",
    "player_match_npot_psxg_faced",
    "player_match_save_ratio",
    "player_match_gsaa_ratio",
    "player_match_npot_shots_faced",
    "player_match_claim_success",
]

SCHEDULED_STATUS = "scheduled"

SUMMABLE_COLUMNS_WITH_NULL_AS_ZERO = [
    "player_match_pressures",
    "player_match_counterpressures",
    "player_match_pressure_duration_total",
    "player_match_counterpressure_duration_total",
    "player_match_pressured_action_fails",
    "player_match_counterpressured_action_fails",
    "player_match_obv",
    "player_match_obv_pass",
    "player_match_obv_dribble_carry",
    "player_match_obv_shot",
    "player_match_obv_defensive_action",
    "player_match_xgchain",
    "player_match_op_xgchain",
    "player_match_xgbuildup",
    "player_match_op_xgbuildup",
    "player_match_obv_lbp",
    "player_match_fhalf_obv_lbp",
    "player_match_f3_obv_lbp",
    "player_match_obv_passes_360",
    "player_match_fhalf_obv_passes_360",
    "player_match_f3_obv_passes_360",
]

COLUMNS_360_PATTERN = re.compile(r"360|in_space|lbp|space_received")


def columns_360(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if COLUMNS_360_PATTERN.search(column)]


def clean_player_games(player_games: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    cleaned = player_games.merge(games[["game_id", "season"]], on="game_id", how="left", validate="many_to_one")
    cleaned = cleaned[cleaned["minutes"].notna()].copy()
    cleaned = cleaned.drop(columns=GOALKEEPER_COLUMNS)
    cleaned[SUMMABLE_COLUMNS_WITH_NULL_AS_ZERO] = cleaned[SUMMABLE_COLUMNS_WITH_NULL_AS_ZERO].fillna(0)
    cleaned.loc[cleaned["season"] == SEASON_WITHOUT_360, columns_360(cleaned)] = pd.NA
    return cleaned.reset_index(drop=True)


def clean_games(games: pd.DataFrame) -> pd.DataFrame:
    return games[games["status"] != SCHEDULED_STATUS].reset_index(drop=True)


def clean_player_profiles(player_profiles: pd.DataFrame) -> pd.DataFrame:
    cleaned = player_profiles.copy()
    zero_value = cleaned["transfermarkt_value"] == 0
    cleaned.loc[zero_value, ["transfermarkt_value", "transfermarkt_value_currency"]] = pd.NA
    return cleaned
