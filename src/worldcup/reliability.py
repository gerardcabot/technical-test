from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.worldcup.minutes import SHOOTOUT_PERIOD

MIN_RELIABILITY = 0.10
MAX_RELIABILITY = 0.95
HALF_A_PERIODS = (1, 3)
HALF_COLUMNS = ("A", "B")


@dataclass(frozen=True)
class Reliability:
    metric: str
    n: int
    r_half: float
    r_full: float
    m_half: float

    @property
    def shrinkage_k(self) -> float:
        r = MIN_RELIABILITY if np.isnan(self.r_half) else float(np.clip(self.r_half, MIN_RELIABILITY, MAX_RELIABILITY))
        return self.m_half * (1 - r) / r


def spearman_brown(r: float) -> float:
    return 2 * r / (1 + r)


def half_minutes(player_match: pd.DataFrame) -> pd.DataFrame:
    frame = player_match[["player_id", "minutes", "min_p1", "min_p2", "min_p3", "min_p4"]]
    frame = frame.assign(min_A=frame.min_p1 + frame.min_p3, min_B=frame.min_p2 + frame.min_p4)
    return frame.groupby("player_id")[["minutes", "min_A", "min_B"]].sum()


def eligible_for_halves(minutes: pd.DataFrame, threshold: float) -> pd.Index:
    enough = (minutes.minutes >= threshold) & (minutes.min_A >= threshold / 3) & (minutes.min_B >= threshold / 3)
    return minutes.index[enough]


def half_totals(credits: pd.DataFrame) -> pd.DataFrame:
    played = credits[credits.period < SHOOTOUT_PERIOD]
    half = np.where(played.period.isin(HALF_A_PERIODS), "A", "B")
    return played.assign(half=half).groupby(["player_id", "metric", "half"]).value.sum().unstack(fill_value=0.0)


def combined_half_totals(totals: pd.DataFrame, weights: dict[str, float], players: pd.Index) -> pd.DataFrame:
    combined = pd.DataFrame(0.0, index=players, columns=list(HALF_COLUMNS))
    available = totals.index.get_level_values("metric")
    for metric, weight in weights.items():
        if metric in available:
            part = totals.xs(metric, level="metric").reindex(players).fillna(0.0)
            combined = combined + weight * part.reindex(columns=list(HALF_COLUMNS), fill_value=0.0)
    return combined


def split_half_reliability(
    totals: pd.DataFrame, minutes: pd.DataFrame, players: pd.Index, metric: str, weights: dict[str, float]
) -> Reliability:
    halves = combined_half_totals(totals, weights, players)
    first = halves["A"] / minutes.loc[players, "min_A"] * 90
    second = halves["B"] / minutes.loc[players, "min_B"] * 90
    r = float(np.corrcoef(first, second)[0, 1]) if first.std() > 0 and second.std() > 0 else np.nan
    m_half = float(np.median(np.concatenate([minutes.loc[players, "min_A"], minutes.loc[players, "min_B"]])))
    return Reliability(metric, len(players), r, spearman_brown(r) if not np.isnan(r) else np.nan, m_half)


def ratio_split_half_reliability(metric: str, numerator: pd.DataFrame, denominator: pd.DataFrame) -> Reliability:
    first = numerator.A / denominator.A.where(denominator.A > 0)
    second = numerator.B / denominator.B.where(denominator.B > 0)
    valid = first.notna() & second.notna()
    r = float(np.corrcoef(first[valid], second[valid])[0, 1])
    m_half = float(np.median(np.concatenate([denominator.A[valid], denominator.B[valid]])))
    return Reliability(metric, int(valid.sum()), r, spearman_brown(r), m_half)


def reliability_table(
    credits: pd.DataFrame,
    player_match: pd.DataFrame,
    players_by_metric: dict[str, pd.Index],
    weights_by_metric: dict[str, dict[str, float]],
) -> pd.DataFrame:
    totals = half_totals(credits)
    minutes = half_minutes(player_match)
    rows = []
    for metric, players in players_by_metric.items():
        result = split_half_reliability(totals, minutes, players, metric, weights_by_metric.get(metric, {metric: 1.0}))
        rows.append({**result.__dict__, "shrinkage_k": result.shrinkage_k})
    return pd.DataFrame(rows).set_index("metric")
