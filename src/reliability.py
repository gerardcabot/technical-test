import numpy as np
import pandas as pd

from src.aggregation import ROLE_METRICS, SEASON_KEYS, scope_features
from src.positions import ROLE_POSITIONS, Role, Status

HALF_COLUMN = "half"
MIN_RELIABILITY = 0.10
MAX_RELIABILITY = 0.95
MIN_PAIRS = 10
FIRST_HALF = 1
SECOND_HALF = 0


def eligible_players(classification: pd.DataFrame, role: Role) -> pd.DataFrame:
    selected = classification[(classification["role"] == role) & (classification["status"] != Status.OUT)]
    return selected[[*SEASON_KEYS, "enough_role_minutes", "minutes"]]


def scoped_rows(enriched: pd.DataFrame, eligible: pd.DataFrame, role: Role) -> pd.DataFrame:
    rows = enriched.merge(eligible[[*SEASON_KEYS, "enough_role_minutes"]], on=SEASON_KEYS, how="inner")
    in_role = rows["position"].isin(ROLE_POSITIONS[role])
    return rows[in_role | ~rows["enough_role_minutes"]].copy()


def assign_halves(rows: pd.DataFrame) -> pd.DataFrame:
    order = rows.groupby(SEASON_KEYS)["date"].rank(method="dense")
    return rows.assign(**{HALF_COLUMN: (order % 2).astype(int)})


def rank_correlation(first: pd.Series, second: pd.Series) -> float:
    valid = first.notna() & second.notna()
    if valid.sum() < MIN_PAIRS:
        return np.nan
    return float(first[valid].rank().corr(second[valid].rank()))


def split_halves(rows: pd.DataFrame, role: Role, stems: list[str]) -> pd.DataFrame:
    return scope_features(rows, ROLE_METRICS[role], [*SEASON_KEYS, HALF_COLUMN])[[*stems, "minutes"]]


def split_half_correlations(halves: pd.DataFrame, stems: list[str]) -> pd.Series:
    first = halves.xs(FIRST_HALF, level=HALF_COLUMN)
    second = halves.xs(SECOND_HALF, level=HALF_COLUMN)
    common = first.index.intersection(second.index)
    return pd.Series(
        {stem: rank_correlation(first.loc[common, stem], second.loc[common, stem]) for stem in stems},
        name="split_half_r",
    )


def median_half_minutes(halves: pd.DataFrame, stems: list[str]) -> pd.Series:
    return pd.Series(
        {stem: float(halves.loc[halves[stem].notna(), "minutes"].median()) for stem in stems}, name="m_half"
    )


def reliability_table(
    enriched: pd.DataFrame, classification: pd.DataFrame, role: Role, stems: list[str]
) -> pd.DataFrame:
    eligible = eligible_players(classification, role)
    rows = assign_halves(scoped_rows(enriched, eligible, role))
    halves = split_halves(rows, role, stems)
    table = pd.concat([split_half_correlations(halves, stems), median_half_minutes(halves, stems)], axis=1)
    reliability = table["split_half_r"].clip(MIN_RELIABILITY, MAX_RELIABILITY)
    table["k"] = table["m_half"] * (1 - reliability) / reliability
    return table.rename_axis("stem")


def shrink_values(values: pd.DataFrame, minutes: pd.Series, k: pd.Series, means: pd.DataFrame) -> pd.DataFrame:
    weights = minutes.to_numpy(dtype=float)[:, None]
    penalties = k.reindex(values.columns).to_numpy(dtype=float)[None, :]
    shrunk = (weights * values.to_numpy(dtype=float) + penalties * means.to_numpy(dtype=float)) / (weights + penalties)
    return pd.DataFrame(shrunk, index=values.index, columns=values.columns)


def season_means(values: pd.DataFrame, seasons: pd.Series) -> pd.DataFrame:
    return values.groupby(seasons).transform("mean")


def constant_means(mean_row: pd.Series, index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(np.tile(mean_row.to_numpy(dtype=float), (len(index), 1)), index=index, columns=mean_row.index)
