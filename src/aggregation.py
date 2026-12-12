from dataclasses import dataclass, field

import pandas as pd

from src.normalization import MINUTES_COLUMN, metric_column
from src.positions import ROLE_POSITIONS, Role, Status

PLAIN_COLUMNS = {"offensive_total", "defensive_bonus"}
SCOPES = ["role", "all"]
SEASON_KEYS = ["season", "player_id"]

CLASSIFICATION_COLUMNS = [
    "season",
    "player_id",
    "player_name",
    "main_team",
    "role",
    "status",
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


@dataclass(frozen=True)
class RoleMetrics:
    counts: list[str]
    team_share: list[str]
    ratios: dict[str, tuple[list[str], list[str]]]
    ratios_360: dict[str, tuple[str, str]]
    weighted_means: dict[str, str] = field(default_factory=dict)


def ratio_360_family(prefixes: list[str], suffix: str, denominator: str) -> dict[str, tuple[str, str]]:
    return {f"{prefix}{suffix}_ratio": (f"{prefix}{suffix}", denominator) for prefix in prefixes}


PIVOT_METRICS = RoleMetrics(
    counts=[
        "xgbuildup",
        "op_xgbuildup",
        "obv_pass",
        "obv",
        "obv_defensive_action",
        "obv_dribble_carry",
        "deep_progressions",
        "forward_passes",
        "op_f3_passes",
        "op_key_passes",
        "op_passes_into_box",
        "successful_long_balls",
        "touches",
        "passes",
        "through_balls",
        "deep_completions",
        "lbp",
        "lbp_completed",
        "fhalf_lbp",
        "lbp_received",
        "obv_lbp",
        "obv_passes_360",
        "ball_recoveries",
        "fhalf_ball_recoveries",
        "interceptions",
        "tackles",
        "clearances",
        "dribbled_past",
        "defensive_actions",
        "expected_defensive_actions",
        "defensive_actions_above_expectation",
        "defensive_responsibility_actions",
        "obv_conceded_responsibility_weighted",
        "pressures",
        "counterpressures",
        "pressure_regains",
        "pressured_action_fails",
        "counterpressured_action_fails",
        "dispossessions",
        "turnovers",
        "offensive_total",
        "defensive_bonus",
    ],
    team_share=[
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
    ],
    ratios={
        "passing_ratio": (["successful_passes"], ["passes"]),
        "challenge_ratio": (["tackles"], ["tackles", "dribbled_past"]),
        "aerial_ratio": (["successful_aerials"], ["aerials"]),
        "dispossessions_per_touch": (["dispossessions"], ["touches"]),
        "turnovers_per_touch": (["turnovers"], ["touches"]),
        "pressured_action_fails_per_touch": (["pressured_action_fails"], ["touches"]),
        "counterpressured_action_fails_per_touch": (["counterpressured_action_fails"], ["touches"]),
    },
    ratios_360={
        **ratio_360_family(["lbp_to_space_2", "lbp_to_space_5", "lbp_to_space_10"], "", "passes_360"),
        "lbp_completed_passes_360_ratio": ("lbp_completed", "passes_360"),
        **ratio_360_family(
            ["ball_receipts_in_space_2", "ball_receipts_in_space_5", "ball_receipts_in_space_10"],
            "",
            "ball_receipts_360",
        ),
        **ratio_360_family(
            ["fhalf_ball_receipts_in_space_2", "fhalf_ball_receipts_in_space_5", "fhalf_ball_receipts_in_space_10"],
            "",
            "fhalf_ball_receipts_360",
        ),
    },
    weighted_means={
        "average_space_received_in": "ball_receipts_360",
        "average_lbp_to_space_distance": "lbp_completed",
        "avg_player_possession_directness": "minutes",
        "op_xgbuildup_per_possession": "minutes",
        "xgbuildup_per_possession": "minutes",
    },
)

WINGER_METRICS = RoleMetrics(
    counts=[
        "dribbles",
        "obv_dribble_carry",
        "fouls_won",
        "penalties_won",
        "np_xg",
        "np_shots",
        "touches_inside_box",
        "obv_shot",
        "obv",
        "obv_pass",
        "goals",
        "np_goals",
        "np_psxg",
        "assists",
        "op_xa",
        "op_key_passes",
        "op_f3_passes",
        "op_passes_into_box",
        "deep_progressions",
        "op_xgchain",
        "transition_xg",
        "transition_obv",
        "lbp_received",
        "f3_lbp_received",
        "pressures",
        "counterpressures",
        "pressure_regains",
        "offensive_total",
        "defensive_bonus",
    ],
    team_share=[
        "np_xg",
        "np_shots",
        "dribbles",
        "touches_inside_box",
        "op_xgchain",
        "pressures",
        "counterpressures",
        "pressure_regains",
    ],
    ratios={
        "np_xg_per_shot": (["np_xg"], ["np_shots"]),
        "transition_xg_share": (["transition_xg"], ["np_xg"]),
    },
    ratios_360={
        **ratio_360_family(
            ["lbp_to_space_2", "lbp_to_space_5", "lbp_to_space_10"], "_received", "ball_receipts_360"
        ),
        **ratio_360_family(
            ["f3_lbp_to_space_2", "f3_lbp_to_space_5", "f3_lbp_to_space_10"], "_received", "f3_ball_receipts_360"
        ),
        **ratio_360_family(
            ["ball_receipts_in_space_2", "ball_receipts_in_space_5", "ball_receipts_in_space_10"],
            "",
            "ball_receipts_360",
        ),
        **ratio_360_family(
            ["f3_ball_receipts_in_space_2", "f3_ball_receipts_in_space_5", "f3_ball_receipts_in_space_10"],
            "",
            "f3_ball_receipts_360",
        ),
    },
    weighted_means={
        "average_f3_space_received_in": "f3_ball_receipts_360",
        "avg_player_possession_directness_in_control": "minutes",
    },
)

ROLE_METRICS: dict[Role, RoleMetrics] = {Role.PIVOT: PIVOT_METRICS, Role.WINGER: WINGER_METRICS}


def source_column(name: str) -> str:
    return name if name in PLAIN_COLUMNS else metric_column(name)


def raw_columns(metrics: RoleMetrics) -> list[str]:
    names = set(metrics.counts)
    for numerators, denominators in metrics.ratios.values():
        names.update(numerators + denominators)
    for numerator, denominator in metrics.ratios_360.values():
        names.update([numerator, denominator])
    names.update(metrics.weighted_means.values())
    columns = {source_column(name) for name in names} | {MINUTES_COLUMN}
    columns.update(source_column(name) for name in metrics.weighted_means)
    return sorted(columns)


def sum_columns(frame: pd.DataFrame, columns: list[str], keys: list[str]) -> pd.DataFrame:
    return frame.groupby(keys)[columns].sum(min_count=1)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator != 0)


def weighted_mean(rows: pd.DataFrame, value: str, weight: str, keys: list[str]) -> pd.Series:
    valid = rows[value].notna() & rows[weight].notna()
    product = (rows[value] * rows[weight]).where(valid)
    valid_weight = rows[weight].where(valid)
    grouped = pd.DataFrame({**{key: rows[key] for key in keys}, "product": product, "weight": valid_weight})
    totals = grouped.groupby(keys)[["product", "weight"]].sum(min_count=1)
    return safe_divide(totals["product"], totals["weight"])


def scope_features(rows: pd.DataFrame, metrics: RoleMetrics, keys: list[str]) -> pd.DataFrame:
    totals = sum_columns(rows, raw_columns(metrics), keys)
    share_columns = [f"{name}_team_on_pitch" for name in metrics.team_share]
    extra = sum_columns(rows, share_columns, keys)
    minutes = totals[MINUTES_COLUMN]
    parts: list[pd.Series] = [minutes.rename("minutes")]
    for name in metrics.counts:
        parts.append((totals[source_column(name)] / minutes * 90).rename(f"{name}_p90"))
    for name in metrics.team_share:
        share = safe_divide(totals[source_column(name)], extra[f"{name}_team_on_pitch"])
        parts.append(share.rename(f"{name}_team_share"))
    for name, (numerators, denominators) in metrics.ratios.items():
        numerator = totals[[source_column(item) for item in numerators]].sum(axis=1, min_count=1)
        denominator = totals[[source_column(item) for item in denominators]].sum(axis=1, min_count=1)
        parts.append(safe_divide(numerator, denominator).rename(name))
    for name, (numerator, denominator) in metrics.ratios_360.items():
        parts.append(safe_divide(totals[source_column(numerator)], totals[source_column(denominator)]).rename(name))
    for name, weight in metrics.weighted_means.items():
        parts.append(weighted_mean(rows, source_column(name), source_column(weight), keys).rename(name))
    return pd.concat(parts, axis=1).copy()


def aggregate_role_players(enriched: pd.DataFrame, classification: pd.DataFrame, role: Role) -> pd.DataFrame:
    metrics = ROLE_METRICS[role]
    eligible = classification[(classification["role"] == role) & (classification["status"] != Status.OUT)]
    eligible = eligible[CLASSIFICATION_COLUMNS].copy()
    eligible["seasons_in_role"] = eligible.groupby("player_id")["season"].transform("nunique")
    role_rows = enriched[enriched["position"].isin(ROLE_POSITIONS[role])]
    scoped = {"role": role_rows, "all": enriched}
    features = [
        scope_features(rows, metrics, SEASON_KEYS).add_suffix(f"_{scope}") for scope, rows in scoped.items()
    ]
    wide = pd.concat(features, axis=1).copy().reset_index()
    return eligible.merge(wide, on=SEASON_KEYS, how="left", validate="one_to_one").reset_index(drop=True)
