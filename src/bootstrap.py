import numpy as np
import pandas as pd

from src.aggregation import SEASON_KEYS, aggregate_role_players
from src.positions import Role
from src.scoring import (
    low_minutes_watchlist,
    out_of_position_midfielders,
    out_of_position_wingers,
    score_and_shortlist,
    score_role_table,
)
from src.team_style import attach_team_style

DEFAULT_RESAMPLES = 100
DEFAULT_SEED = 20261211
BORDERLINE_PROBABILITY = 0.5
CORE_PROBABILITY = 0.8
MEMBERSHIP_KEYS = ["list", "role", "season", "player_id"]
SPREAD_KEYS = ["role", "season", "player_id"]
SHORTLIST = "shortlist"
LIST_NAMES = ["list_a", "list_b", "list_c"]


def resample_matches(enriched: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    codes = enriched.groupby(SEASON_KEYS, sort=False).ngroup().to_numpy()
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    sizes = np.bincount(codes)
    starts = np.cumsum(sizes) - sizes
    offsets = np.floor(rng.random(len(codes)) * sizes[sorted_codes]).astype(int)
    positions = order[starts[sorted_codes] + offsets]
    return enriched.iloc[positions].reset_index(drop=True)


def sample_tables(
    sample: pd.DataFrame, classification: pd.DataFrame, team_style: pd.DataFrame
) -> dict[Role, pd.DataFrame]:
    return {role: attach_team_style(aggregate_role_players(sample, classification, role), team_style) for role in Role}


def weakest_link_tie_margins(
    enriched: pd.DataFrame,
    classification: pd.DataFrame,
    team_style: pd.DataFrame,
    shrinkage: dict[Role, pd.Series],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[Role, dict[str, float]]:
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        tables = sample_tables(resample_matches(enriched, rng), classification, team_style)
        draws.extend(
            score_role_table(tables[role], role, shrinkage[role], "rule")[[*SPREAD_KEYS, "brief_weakest_link"]]
            for role in Role
        )
    spread = pd.concat(draws, ignore_index=True).groupby(SPREAD_KEYS)["brief_weakest_link"].std()
    medians = spread.groupby(level=["role", "season"]).median()
    return {role: {season: float(medians.loc[(role, season)]) for season in medians.loc[role].index} for role in Role}


def membership_frame(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    members = frame[["role", "season", "player_id"]].drop_duplicates()
    return members.assign(**{"list": name})[MEMBERSHIP_KEYS]


def sample_memberships(
    sample: pd.DataFrame,
    classification: pd.DataFrame,
    team_style: pd.DataFrame,
    shrinkage: dict[Role, pd.Series],
    tie_margins: dict[Role, dict[str, float]] | None = None,
) -> pd.DataFrame:
    tables = sample_tables(sample, classification, team_style)
    shortlists = [
        score_and_shortlist(
            tables[role], role, shrinkage[role], "rule", tie_margins=tie_margins[role] if tie_margins else None
        )[1]
        for role in Role
    ]
    list_a = out_of_position_midfielders(sample, classification, tables[Role.PIVOT], team_style, shrinkage[Role.PIVOT])
    list_b = pd.concat(
        [
            low_minutes_watchlist(sample, classification, tables[role], role, team_style, shrinkage[role])
            for role in Role
        ],
        ignore_index=True,
    )
    list_c = out_of_position_wingers(sample, classification, tables[Role.WINGER], team_style, shrinkage[Role.WINGER])
    return pd.concat(
        [
            membership_frame(SHORTLIST, pd.concat(shortlists, ignore_index=True)),
            membership_frame("list_a", list_a),
            membership_frame("list_b", list_b),
            membership_frame("list_c", list_c),
        ],
        ignore_index=True,
    )


def membership_probabilities(
    enriched: pd.DataFrame,
    classification: pd.DataFrame,
    team_style: pd.DataFrame,
    shrinkage: dict[Role, pd.Series],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    tie_margins: dict[Role, dict[str, float]] | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    draws = [
        sample_memberships(resample_matches(enriched, rng), classification, team_style, shrinkage, tie_margins)
        for _ in range(resamples)
    ]
    counts = pd.concat(draws, ignore_index=True).groupby(MEMBERSHIP_KEYS).size()
    return (counts / resamples).rename("probability").reset_index()


def attach_probability(frame: pd.DataFrame, probabilities: pd.DataFrame, name: str, column: str) -> pd.DataFrame:
    selected = probabilities[probabilities["list"] == name][["role", "season", "player_id", "probability"]]
    merged = frame.merge(
        selected.rename(columns={"probability": column}), on=["role", "season", "player_id"], how="left"
    )
    return merged.assign(**{column: merged[column].fillna(0.0)})
