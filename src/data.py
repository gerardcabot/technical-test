from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.cleaning import clean_games, clean_player_games, clean_player_profiles

SEGUNDA_LIGA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "segunda_liga"


@dataclass(frozen=True)
class SegundaLigaData:
    games: pd.DataFrame
    team_games: pd.DataFrame
    player_games: pd.DataFrame
    player_profiles: pd.DataFrame


def load_raw_table(name: str) -> pd.DataFrame:
    return pd.read_csv(SEGUNDA_LIGA_DIR / f"{name}.csv")


def load_clean_data() -> SegundaLigaData:
    games = clean_games(load_raw_table("game_metadata"))
    return SegundaLigaData(
        games=games,
        team_games=load_raw_table("team_game_info"),
        player_games=clean_player_games(load_raw_table("player_game_info"), games),
        player_profiles=clean_player_profiles(load_raw_table("player_profiles")),
    )
