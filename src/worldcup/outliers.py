import zlib
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.worldcup.reliability import MAX_RELIABILITY, MIN_RELIABILITY, half_totals, ratio_split_half_reliability

MIN_MINUTES = 180
BOOTSTRAP_SAMPLES = 200
SEED = 20261212
MAD_SCALE = 1.4826
MEAN_AD_SCALE = 1.2533
Z_FLAG = 2.0
P_FLAG = 1 - NormalDist().cdf(Z_FLAG)
ZERO_HEAVY_SHARE = 0.30
STABLE = 0.7

POSITION_GROUPS: dict[str, set[str]] = {
    "GK": {"Goalkeeper"},
    "CB": {"Center Back", "Left Center Back", "Right Center Back"},
    "FB": {"Left Back", "Right Back", "Left Wing Back", "Right Wing Back"},
    "MF": {
        "Center Defensive Midfield",
        "Left Defensive Midfield",
        "Right Defensive Midfield",
        "Center Midfield",
        "Left Center Midfield",
        "Right Center Midfield",
    },
    "AM/W": {
        "Center Attacking Midfield",
        "Left Attacking Midfield",
        "Right Attacking Midfield",
        "Left Wing",
        "Right Wing",
        "Left Midfield",
        "Right Midfield",
    },
    "ST": {"Center Forward", "Left Center Forward", "Right Center Forward", "Secondary Striker"},
}
GROUP_METRICS: dict[str, list[str]] = {
    "CB": [
        "passes_completed",
        "prog_passes",
        "passes_final_third",
        "clearances",
        "tackles",
        "ball_recoveries",
        "pressures",
        "aerials_won",
    ],
    "FB": [
        "prog_passes",
        "prog_carries",
        "passes_final_third",
        "carries_final_third",
        "passes_into_box",
        "xa",
        "dribbles_completed",
        "tackles",
        "ball_recoveries",
        "pressures",
    ],
    "MF": [
        "passes_completed",
        "prog_passes",
        "passes_final_third",
        "carries_final_third",
        "prog_carries",
        "xt_open",
        "xg_buildup",
        "xa",
        "tackles",
        "ball_recoveries",
        "pressures",
        "counterpressures",
    ],
    "AM/W": [
        "np_xg",
        "np_shots",
        "xa",
        "key_passes",
        "carries_into_box",
        "dribbles_completed",
        "prog_carries",
        "xt_open",
        "pressures",
        "counterpressures",
    ],
    "ST": ["np_xg", "np_shots", "xa", "key_passes", "carries_into_box", "xg_chain", "pressures", "aerials_won"],
}
SHARE_METRICS = {"passes_completed", "pressures"}
RATIO_METRICS: dict[str, tuple[str, str]] = {
    "pressured_pass_completion": ("pressured_passes_completed", "pressured_passes_attempted"),
}
CONTINUOUS = {"np_xg", "xa", "xg_chain", "xg_buildup", "xt_open"}


def position_group(position: str | None) -> str | None:
    for group, members in POSITION_GROUPS.items():
        if position in members:
            return group
    return None


def metrics_for(group: str) -> list[str]:
    return GROUP_METRICS[group]


def robust_spread(values: np.ndarray) -> float:
    median = np.median(values)
    mad = np.median(np.abs(values - median)) * MAD_SCALE
    if mad > 0:
        return float(mad)
    mean_ad = np.mean(np.abs(values - median)) * MEAN_AD_SCALE
    return float(mean_ad) if mean_ad > 0 else np.nan


def negative_binomial_tail(counts: np.ndarray, exposure: np.ndarray) -> np.ndarray:
    mu = counts.sum() / exposure.sum()
    observed = np.maximum(np.rint(counts).astype(int), 0)
    if mu <= 0 or observed.max() == 0:
        return np.ones_like(counts, dtype=float)
    variance = max(0.0, float(((counts - mu * exposure) ** 2 - mu * exposure).sum() / (exposure**2).sum()))
    k = np.arange(observed.max())[None, :]
    if variance <= 1e-12:
        lam = (mu * exposure)[:, None]
        ratio = np.where(k == 0, 1.0, lam / np.maximum(k, 1))
        log_p0 = -lam
    else:
        alpha = mu**2 / variance
        q = (exposure / (alpha / mu + exposure))[:, None]
        ratio = np.where(k == 0, 1.0, (k - 1 + alpha) / np.maximum(k, 1) * q)
        log_p0 = alpha * np.log1p(-q)
    pmf = np.exp(log_p0 + np.cumsum(np.log(np.maximum(ratio, 1e-300)), axis=1))
    below = np.where(k < observed[:, None], pmf, 0.0).sum(axis=1)
    return np.clip(1 - below, 0.0, 1.0)


def tail_to_z(p: np.ndarray) -> np.ndarray:
    normal = NormalDist()
    return np.array([normal.inv_cdf(1 - min(max(v, 1e-12), 1 - 1e-12)) for v in p])


@dataclass(frozen=True)
class MetricScore:
    rate: np.ndarray
    shrunk: np.ndarray
    percentile: np.ndarray
    z: np.ndarray
    flag: np.ndarray
    zero_heavy: bool


def is_zero_heavy(rate: np.ndarray) -> bool:
    return bool((rate == 0).mean() > ZERO_HEAVY_SHARE or np.median(np.abs(rate - np.median(rate))) == 0)


def score_metric(
    numerator: np.ndarray,
    exposure: np.ndarray,
    scale: float,
    k: float,
    count_unit: float | None,
    zero_heavy: bool | None = None,
) -> MetricScore:
    rate = numerator / exposure * scale
    shrunk = (exposure * rate + k * rate.mean()) / (exposure + k)
    spread = robust_spread(rate)
    if zero_heavy is None:
        zero_heavy = is_zero_heavy(rate)
    if zero_heavy and count_unit is not None:
        tail = negative_binomial_tail(numerator / count_unit, exposure / scale)
        z = tail_to_z(tail)
        flag = tail < P_FLAG
    else:
        z = (shrunk - np.median(shrunk)) / spread
        flag = z > Z_FLAG
    percentile = pd.Series(shrunk).rank(pct=True).to_numpy() * 100
    return MetricScore(rate, shrunk, percentile, z, flag, zero_heavy)


def measure_of(metric: str) -> str:
    if metric in SHARE_METRICS:
        return "team_share"
    if metric in RATIO_METRICS:
        return "ratio"
    return "per90"


def count_unit(metric: str, per_match_values: np.ndarray, measure: str) -> float | None:
    if measure != "per90":
        return None
    if metric not in CONTINUOUS:
        return 1.0
    positive = per_match_values[per_match_values > 0]
    return float(positive.mean()) if len(positive) else 1.0


def shrinkage_k(r_half: float, m_half: float) -> float:
    r = MIN_RELIABILITY if np.isnan(r_half) else float(np.clip(r_half, MIN_RELIABILITY, MAX_RELIABILITY))
    return m_half * (1 - r) / r


def share_halves(shares: pd.DataFrame, metric: str, players: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = shares[shares.metric == metric].groupby(["player_id", "half"])[["player", "team"]].sum()
    return rows.player.unstack().reindex(players), rows.team.unstack().reindex(players)


def share_shrinkage_k(shares: pd.DataFrame, metric: str, players: pd.Index) -> float:
    result = ratio_split_half_reliability(metric, *share_halves(shares, metric, players))
    return shrinkage_k(result.r_half, result.m_half)


def ratio_halves(credits: pd.DataFrame, metric: str, players: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
    numerator_metric, exposure_metric = RATIO_METRICS[metric]
    totals = half_totals(credits)
    numerator = totals.xs(numerator_metric, level="metric").reindex(players).fillna(0.0)
    exposure = totals.xs(exposure_metric, level="metric").reindex(players).fillna(0.0)
    return numerator, exposure


def per_match_inputs(
    player_match: pd.DataFrame, shares: pd.DataFrame, metric: str
) -> tuple[pd.DataFrame, float]:
    if metric in RATIO_METRICS:
        numerator_metric, exposure_metric = RATIO_METRICS[metric]
        frame = player_match[["match_id", "player_id", numerator_metric, exposure_metric]].rename(
            columns={numerator_metric: "numerator", exposure_metric: "exposure"}
        )
        return frame, 1.0
    if metric in SHARE_METRICS:
        rows = shares[shares.metric == metric].groupby(["match_id", "player_id"])[["player", "team"]].sum()
        frame = rows.rename(columns={"player": "numerator", "team": "exposure"}).reset_index()
        return frame, 1.0
    frame = player_match[["match_id", "player_id", metric, "minutes"]].rename(
        columns={metric: "numerator", "minutes": "exposure"}
    )
    return frame, 90.0


def detect_outliers(
    player_tournament: pd.DataFrame,
    player_match: pd.DataFrame,
    shares: pd.DataFrame,
    k_per90: dict[str, float],
    k_share: dict[str, float],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = SEED,
) -> pd.DataFrame:
    eligible = player_tournament[["player_id", "player", "team", "position", "minutes"]]
    eligible = eligible.assign(group=eligible.position.map(position_group))
    eligible = eligible[(eligible.minutes >= MIN_MINUTES) & eligible.group.isin(GROUP_METRICS)]
    played = player_match[player_match.minutes > 0]
    frames = []
    for group in GROUP_METRICS:
        players = eligible[eligible.group == group].reset_index(drop=True)
        ids = players.player_id.to_numpy()
        for metric in metrics_for(group):
            measure = measure_of(metric)
            matches, scale = per_match_inputs(played[played.player_id.isin(ids)], shares, metric)
            matches = matches[matches.player_id.isin(ids) & matches.match_id.isin(played.match_id)]
            matches = matches.merge(played[["match_id", "player_id"]], on=["match_id", "player_id"])
            totals = matches.groupby("player_id")[["numerator", "exposure"]].sum().loc[ids]
            numerator, exposure = totals.numerator.to_numpy(), totals.exposure.to_numpy()
            unit = count_unit(metric, matches.numerator.to_numpy(), measure)
            k = k_share[metric] if measure == "team_share" else k_per90[metric]
            observed = score_metric(numerator, exposure, scale, k, unit)
            rng = np.random.default_rng([seed, zlib.crc32(f"{group}:{metric}".encode())])
            hits = bootstrap_flags(matches, ids, scale, k, unit, observed.zero_heavy, samples, rng)
            frames.append(
                pd.DataFrame(
                    {
                        "player_id": ids,
                        "player": players.player,
                        "team": players.team,
                        "group": group,
                        "metric": metric,
                        "measure": measure,
                        "minutes": players.minutes,
                        "value": numerator / exposure * scale,
                        "shrunk": observed.shrunk,
                        "percentile": observed.percentile,
                        "z": observed.z,
                        "zero_heavy": observed.zero_heavy,
                        "outlier": observed.flag,
                        "p_outlier": hits / samples,
                    }
                )
            )
    result = pd.concat(frames, ignore_index=True)
    result["stable"] = result.outlier & (result.p_outlier >= STABLE)
    return result


def bootstrap_flags(
    matches: pd.DataFrame,
    ids: np.ndarray,
    scale: float,
    k: float,
    unit: float | None,
    zero_heavy: bool,
    samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    index = {player_id: i for i, player_id in enumerate(ids)}
    codes = matches.player_id.map(index).to_numpy()
    order = np.argsort(codes, kind="stable")
    codes = codes[order]
    numerator = matches.numerator.to_numpy()[order]
    exposure = matches.exposure.to_numpy()[order]
    sizes = np.bincount(codes, minlength=len(ids))
    starts = np.cumsum(sizes) - sizes
    hits = np.zeros(len(ids))
    for _ in range(samples):
        pick = starts[codes] + np.floor(rng.random(len(codes)) * sizes[codes]).astype(int)
        sample_numerator = np.bincount(codes, weights=numerator[pick], minlength=len(ids))
        sample_exposure = np.bincount(codes, weights=exposure[pick], minlength=len(ids))
        valid = sample_exposure > 0
        flags = np.zeros(len(ids), dtype=bool)
        flags[valid] = score_metric(
            sample_numerator[valid], sample_exposure[valid], scale, k, unit, zero_heavy
        ).flag
        hits += flags
    return hits


def context_table(player_tournament: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    group = player_tournament.position.map(position_group)
    players = player_tournament[(player_tournament.minutes >= MIN_MINUTES) & group.isin(GROUP_METRICS)]
    challenges = players.tackles + players.dribbled_past
    aerials = players.aerials_won + players.aerials_lost
    losses = shares[shares.metric == "losses"].groupby("player_id")[["player", "team"]].sum()
    loss_share = (losses.player / losses.team.where(losses.team > 0)).reindex(players.player_id).to_numpy()
    pressured = players.pressured_passes_attempted
    return pd.DataFrame(
        {
            "player_id": players.player_id,
            "player": players.player,
            "team": players.team,
            "group": group[players.index],
            "minutes": players.minutes,
            "tackles": players.tackles,
            "dribbled_past": players.dribbled_past,
            "challenge_ratio": players.tackles / challenges.where(challenges > 0),
            "dribbled_past_p90": players.dribbled_past_p90,
            "aerials_won": players.aerials_won,
            "aerials_lost": players.aerials_lost,
            "aerial_win_pct": players.aerials_won / aerials.where(aerials > 0) * 100,
            "losses_team_share": loss_share,
            "pressured_passes_attempted": pressured,
            "pressured_pass_pct": players.pressured_passes_completed / pressured.where(pressured > 0) * 100,
        }
    ).reset_index(drop=True)


def goalkeeper_table(
    player_tournament: pd.DataFrame, player_match: pd.DataFrame, samples: int = 2000, seed: int = SEED
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    keepers = player_tournament[(player_tournament.position == "Goalkeeper") & (player_tournament.minutes >= MIN_MINUTES)]
    rows = []
    for keeper in keepers.itertuples():
        games = player_match[(player_match.player_id == keeper.player_id) & (player_match.minutes > 0)]
        prevented = (games.gk_np_xg_faced - games.gk_np_goals_conceded).to_numpy()
        draws = rng.integers(0, len(prevented), size=(samples, len(prevented)))
        resampled = prevented[draws].sum(axis=1)
        rows.append(
            {
                "player_id": keeper.player_id,
                "player": keeper.player,
                "team": keeper.team,
                "minutes": keeper.minutes,
                "np_xg_faced": keeper.gk_np_xg_faced,
                "np_goals_conceded": keeper.gk_np_goals_conceded,
                "goals_prevented": prevented.sum(),
                "goals_prevented_p90": prevented.sum() / keeper.minutes * 90,
                "goals_prevented_low": float(np.quantile(resampled, 0.05)),
                "goals_prevented_high": float(np.quantile(resampled, 0.95)),
                "shootout_faced": keeper.gk_so_faced,
                "shootout_saved": keeper.gk_so_saved,
            }
        )
    return pd.DataFrame(rows).sort_values("goals_prevented", ascending=False, ignore_index=True)
