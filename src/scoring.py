import re

import numpy as np
import pandas as pd

from src.aggregation import ROLE_METRICS, SEASON_KEYS, scope_features
from src.normalization import MINUTES_COLUMN
from src.reliability import constant_means, season_means, shrink_values
from src.positions import MIN_ROLE_GAMES, MIN_SEASON_MINUTES, MIN_SHARE, ROLE_POSITIONS, TOLERANCE, Role, Status
from src.team_style import attach_team_style

SCOPE_MODES = ["rule", "role", "all"]
GROUP_KEYS = ["season", "role"]
DEFAULT_TOP_N = 10
SAFETY_RANK = 5
SAFETY_PERCENTILE = 90
FAMILY_PREFIX = "fam_"
SUBFAMILY_PREFIX = "sub_"
FAMILY_SUMMARY_SIZE = 3
PLUTO_FAMILY = "pluto_models"
OVERALL_RANK = 5
OVERALL_ELIGIBLE = "overall_eligible"
SINGLE_PIVOT_MIN_SHARE = 0.5
SINGLE_PIVOT_BADGES = [(SINGLE_PIVOT_MIN_SHARE, "Single pivot"), (0.2, "Mixed"), (0.0, "Double pivot")]
EXTRA_LIST_SIZE = 8
BRIEF_WEAKNESS_THRESHOLD = 40
PLUTO_STEMS = {"offensive_total": "offensive_total_p90", "defensive_bonus": "defensive_bonus_p90"}
PLUTO_RAW_COLUMNS = list(PLUTO_STEMS.values())
PLUTO_PERCENTILE_COLUMNS = [f"pct_{name}" for name in PLUTO_STEMS]
BRIEF_WEAKNESS_COLUMNS = ["brief_weakness_flag", "brief_weakness"]

PIVOT_LIKE_POSITIONS = {
    "Left Center Midfield",
    "Right Center Midfield",
    "Center Defensive Midfield",
    "Left Defensive Midfield",
    "Right Defensive Midfield",
}
WINGER_LIKE_POSITIONS = ROLE_POSITIONS[Role.WINGER] | {
    "Left Attacking Midfield",
    "Right Attacking Midfield",
    "Left Wing Back",
    "Right Wing Back",
}
LIKE_POSITIONS: dict[Role, set[str]] = {Role.PIVOT: PIVOT_LIKE_POSITIONS, Role.WINGER: WINGER_LIKE_POSITIONS}
LIKE_MIN_SHARE = 0.5
MAIN_MIN_MINUTES_RATIO = 1 - TOLERANCE
WATCH_MIN_MINUTES_RATIO = 0.6
WATCH_MAX_MINUTES_RATIO = 1 - TOLERANCE
WATCH_MIN_ROLE_SHARE = MIN_SHARE * (1 - TOLERANCE)
LIST_KEYS = [*GROUP_KEYS, "low_minutes"]
DEFAULT_SORT = ["brief_weakest_link", "overall_score"]
WEAKEST_LINK_TIE = "weakest_link_tie"
SCOPE_GAP_THRESHOLD = 15
SMALL_SAMPLE_FEW_GAMES = "few_role_games"
SMALL_SAMPLE_LOW_MINUTES = "low_minutes"
LIST_A_SORT = ["brief_mean", "overall_score"]

SCORE_BLOCKS: dict[Role, dict[str, dict[str, list[str]]]] = {
    Role.PIVOT: {
        "on_ball": {
            "passing_value": ["obv_pass_p90"],
            "buildup": ["op_xgbuildup_per_possession"],
            "progression": ["deep_progressions_team_share"],
        },
        "all_action": {
            "on_ball_volume": ["touches_team_share", "passes_team_share"],
            "defending": [
                "defensive_actions_team_share",
                "ball_recoveries_team_share",
                "tackles_team_share",
                "interceptions_team_share",
                "challenge_ratio",
                "defensive_actions_above_expectation_p90",
            ],
            "pressing": ["pressures_team_share", "counterpressures_team_share", "pressure_regains_team_share"],
        },
    },
    Role.WINGER: {
        "one_v_one": {
            "dribble_volume": ["dribbles_p90"],
            "carry_value": ["obv_dribble_carry_p90"],
        },
        "goal_threat": {
            "xg_volume": ["np_xg_p90"],
            "shot_volume": ["np_shots_p90"],
            "box_presence": ["touches_inside_box_p90"],
        },
    },
}

BRIEF_BLOCKS: dict[Role, list[str]] = {role: list(blocks) for role, blocks in SCORE_BLOCKS.items()}

DESCRIPTIVE_STEMS: dict[Role, list[str]] = {
    Role.PIVOT: [
        "pressured_action_fails_p90",
        "counterpressured_action_fails_p90",
        "dispossessions_p90",
        "turnovers_p90",
        "expected_defensive_actions_p90",
        "dribbled_past_p90",
    ],
    Role.WINGER: ["transition_xg_share", "np_xg_per_shot"],
}

LOWER_IS_BETTER = {
    "dribbled_past_p90",
    "pressured_action_fails_per_touch",
    "counterpressured_action_fails_per_touch",
    "dispossessions_per_touch",
    "turnovers_per_touch",
    "obv_conceded_responsibility_weighted_p90",
    "defensive_bonus_p90",
}

FAMILY_RULES: dict[Role, dict[str, tuple[str, ...]]] = {
    Role.PIVOT: {
        "pluto_models": (r"offensive_total", r"defensive_bonus"),
        "press_resistance": (r"pressured_action_fails", r"counterpressured_action_fails", r"dispossessions", r"turnovers"),
        "pressing": (r"pressures", r"counterpressures", r"pressure_regains"),
        "space_360": (
            r"lbp_received",
            r"ball_receipts_in_space",
            r"fhalf_ball_receipts_in_space",
            r"average_space_received",
            r"lbp",
            r"fhalf_lbp",
            r"obv_lbp",
            r"obv_passes_360",
            r"average_lbp",
        ),
        "defensive_responsibility": (
            r"defensive_actions_above_expectation",
            r"defensive_responsibility_actions",
            r"obv_conceded",
        ),
        "defensive_actions": (
            r"tackles",
            r"interceptions",
            r"ball_recoveries",
            r"fhalf_ball_recoveries",
            r"clearances",
            r"defensive_actions(?!_above_expectation)",
            r"obv_defensive_action",
            r"challenge_ratio",
            r"aerial_ratio",
        ),
        "chance_creation": (r"op_key_passes", r"op_passes_into_box"),
        "involvement": (r"touches", r"passes", r"avg_player_possession_directness"),
        "progression": (
            r"xgbuildup",
            r"op_xgbuildup",
            r"obv_pass",
            r"obv_p90",
            r"obv_dribble_carry",
            r"deep_progressions",
            r"deep_completions",
            r"forward_passes",
            r"op_f3_passes",
            r"successful_long_balls",
            r"through_balls",
            r"passing_ratio",
        ),
    },
    Role.WINGER: {
        "pluto_models": (r"offensive_total", r"defensive_bonus"),
        "dribbling": (r"dribbles", r"obv_dribble_carry", r"fouls_won"),
        "shooting": (
            r"np_xg",
            r"np_shots",
            r"touches_inside_box",
            r"obv_shot",
            r"goals",
            r"np_goals",
            r"np_psxg",
            r"penalties_won",
        ),
        "transition": (r"transition_xg", r"transition_obv"),
        "space_360": (
            r"lbp_received",
            r"f3_lbp_received",
            r"lbp_to_space",
            r"f3_lbp_to_space",
            r"ball_receipts_in_space",
            r"f3_ball_receipts_in_space",
            r"average_f3_space_received",
        ),
        "pressing": (r"pressures", r"counterpressures", r"pressure_regains"),
        "chance_creation": (r"op_key_passes", r"op_passes_into_box", r"op_xa", r"assists", r"op_xgchain", r"obv_pass", r"obv_p90"),
        "progression": (r"deep_progressions", r"op_f3_passes", r"avg_player_possession_directness"),
    },
}

LOW_RELIABILITY_FAMILIES: dict[Role, set[str]] = {Role.PIVOT: {"defensive_responsibility"}, Role.WINGER: set()}
LOW_RELIABILITY_LABEL = "(low reliability)"

ID_COLUMNS = ["season", "player_id", "player_name", "main_team", "role", "status"]
CARD_CONTEXT_COLUMNS = [
    "seasons_in_role",
    "minutes_role",
    "minutes_all",
    "role_share",
    "single_pivot_share",
    "scope_used",
]
TEAM_COLUMNS = [
    "team_x_index",
    "team_x_rank",
    "dominant_score",
    "possession_score",
    "build_slowly_score",
    "pressing_score",
    "single_pivot_formation_share",
]


def aggregated_stems(role: Role) -> list[str]:
    metrics = ROLE_METRICS[role]
    stems = [
        *[f"{name}_p90" for name in metrics.counts],
        *[f"{name}_team_share" for name in metrics.team_share],
        *metrics.ratios,
        *metrics.ratios_360,
        *metrics.weighted_means,
    ]
    return sorted(stems)


def scored_stems(role: Role) -> list[str]:
    return [stem for stem in aggregated_stems(role) if stem not in DESCRIPTIVE_STEMS[role]]


def assign_families(stems: list[str], rules: dict[str, tuple[str, ...]]) -> dict[str, list[str]]:
    families: dict[str, list[str]] = {name: [] for name in rules}
    unassigned = []
    ambiguous = []
    for stem in stems:
        owners = [
            name for name, patterns in rules.items() if any(re.match(f"{pattern}(_|$)", stem) for pattern in patterns)
        ]
        if not owners:
            unassigned.append(stem)
        elif len(owners) > 1:
            ambiguous.append(stem)
        else:
            families[owners[0]].append(stem)
    empty = [name for name, members in families.items() if not members]
    if unassigned or ambiguous or empty:
        raise ValueError(
            f"Family rules leave stems unassigned {unassigned}, in several families {ambiguous} or families empty {empty}"
        )
    return families


FAMILIES: dict[Role, dict[str, list[str]]] = {
    role: assign_families(scored_stems(role), FAMILY_RULES[role]) for role in Role
}


def block_stems(blocks: dict[str, dict[str, list[str]]]) -> list[str]:
    return sorted({stem for subfamilies in blocks.values() for stems in subfamilies.values() for stem in stems})


def subfamily_column(block: str, subfamily: str) -> str:
    return f"{SUBFAMILY_PREFIX}{block}__{subfamily}"


def all_stems(role: Role) -> list[str]:
    return aggregated_stems(role)


def validate_stems(table: pd.DataFrame, role: Role) -> None:
    missing = [
        f"{stem}_{scope}"
        for stem in all_stems(role)
        for scope in ["role", "all"]
        if f"{stem}_{scope}" not in table.columns
    ]
    if missing:
        raise ValueError(f"Missing metric columns for role {role}: {missing}")
    outside = sorted(set(block_stems(SCORE_BLOCKS[role])) - set(scored_stems(role)))
    if outside:
        raise ValueError(f"Score block stems not aggregated or descriptive for role {role}: {outside}")


def scope_used(table: pd.DataFrame, mode: str) -> pd.Series:
    if mode not in SCOPE_MODES:
        raise ValueError(f"Unknown scope mode {mode!r}, expected one of {SCOPE_MODES}")
    if mode == "rule":
        return pd.Series("all", index=table.index, dtype=object).where(~table["enough_role_minutes"], "role")
    return pd.Series(mode, index=table.index, dtype=object)


def scope_values(table: pd.DataFrame, stems: list[str], scope: pd.Series) -> pd.DataFrame:
    is_role = scope == "role"
    values = {
        stem: table[f"{stem}_role"].where(is_role, table[f"{stem}_all"]) for stem in stems
    }
    return pd.DataFrame(values, index=table.index)


def scope_minutes(table: pd.DataFrame, scope: pd.Series) -> pd.Series:
    return table["minutes_role"].where(scope == "role", table["minutes_all"])


def shrunk_population(table: pd.DataFrame, values: pd.DataFrame, minutes: pd.Series, shrinkage: pd.Series) -> pd.DataFrame:
    return shrink_values(values, minutes, shrinkage, season_means(values, table["season"]))


def flip_lower_is_better(percentiles: pd.DataFrame) -> pd.DataFrame:
    flipped = percentiles.copy()
    for stem in LOWER_IS_BETTER & set(percentiles.columns):
        flipped[stem] = 100 - flipped[stem]
    return flipped


def percentile_table(table: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    groups = [table[key] for key in GROUP_KEYS]
    return flip_lower_is_better(values.groupby(groups).rank(pct=True) * 100)


def percentile_against(population: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for stem in candidates.columns:
        reference = np.sort(population[stem].dropna().to_numpy())
        observed = candidates[stem].to_numpy(dtype=float)
        below = np.searchsorted(reference, observed, side="left")
        ties = np.searchsorted(reference, observed, side="right") - below
        average_rank = below + (ties + 2) / 2
        percentile = pd.Series(average_rank / (len(reference) + 1) * 100, index=candidates.index)
        columns[stem] = percentile.where(candidates[stem].notna() & (len(reference) > 0))
    return flip_lower_is_better(pd.DataFrame(columns, index=candidates.index))


def block_scores(percentiles: pd.DataFrame, blocks: dict[str, dict[str, list[str]]]) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for block, subfamilies in blocks.items():
        subscores = pd.DataFrame(
            {name: percentiles[stems].mean(axis=1, skipna=True) for name, stems in subfamilies.items()},
            index=percentiles.index,
        )
        columns[block] = subscores.mean(axis=1, skipna=True)
        columns[f"{block}_n_metrics"] = percentiles[block_stems({block: subfamilies})].notna().sum(axis=1)
        if len(subfamilies) > 1:
            for name in subfamilies:
                columns[subfamily_column(block, name)] = subscores[name]
    return pd.DataFrame(columns, index=percentiles.index)


def family_scores(percentiles: pd.DataFrame, families: dict[str, list[str]]) -> pd.DataFrame:
    columns = {
        f"{FAMILY_PREFIX}{family}": percentiles[stems].mean(axis=1, skipna=True) for family, stems in families.items()
    }
    return pd.DataFrame(columns, index=percentiles.index)


def family_label(column: str, role: Role) -> str:
    family = column.removeprefix(FAMILY_PREFIX)
    label = family.replace("_", " ")
    return f"{label} {LOW_RELIABILITY_LABEL}" if family in LOW_RELIABILITY_FAMILIES[role] else label


def family_summary(scores: pd.Series, best: bool, role: Role) -> str:
    ranked = scores.dropna().sort_values(ascending=not best, kind="stable").head(FAMILY_SUMMARY_SIZE)
    return ", ".join(f"{family_label(name, role)} {value:.0f}" for name, value in ranked.items())


def brief_weakness_text(brief_scores: pd.Series) -> str:
    weak = brief_scores[brief_scores < BRIEF_WEAKNESS_THRESHOLD]
    if weak.empty:
        return ""
    return "Weak on brief requirement: " + ", ".join(f"{block} (score {value:.0f}/100)" for block, value in weak.items())


def single_pivot_badge(share: float) -> str:
    if np.isnan(share):
        return ""
    return next(label for threshold, label in SINGLE_PIVOT_BADGES if share >= threshold)


def add_single_pivot_badge(result: pd.DataFrame, role: Role) -> pd.DataFrame:
    badges = result["single_pivot_share"].map(single_pivot_badge) if role == Role.PIVOT else ""
    return result.assign(single_pivot_badge=badges)


def single_pivot_rank(result: pd.DataFrame) -> pd.Series:
    is_single = result["single_pivot_share"] >= SINGLE_PIVOT_MIN_SHARE
    single_scores = result["brief_weakest_link"].where(is_single)
    return single_scores.groupby(result["season"]).rank(ascending=False, method="min")


def add_single_pivot_rank(result: pd.DataFrame, role: Role) -> pd.DataFrame:
    ranks = single_pivot_rank(result) if role == Role.PIVOT else np.nan
    return result.assign(single_pivot_rank=ranks)


def candidate_single_pivot_rank(candidates: pd.DataFrame, population: pd.DataFrame) -> pd.Series:
    singles = population[population["single_pivot_share"] >= SINGLE_PIVOT_MIN_SHARE]
    ranks = candidate_ranks(candidates, singles, ["brief_weakest_link"])["brief_weakest_link"]
    return ranks.where(candidates["single_pivot_share"] >= SINGLE_PIVOT_MIN_SHARE)


def overall_columns(families: pd.DataFrame) -> list[str]:
    return [column for column in families.columns if column != f"{FAMILY_PREFIX}{PLUTO_FAMILY}"]


def evaluate_percentiles(percentiles: pd.DataFrame, role: Role) -> pd.DataFrame:
    blocks = block_scores(percentiles, SCORE_BLOCKS[role])
    families = family_scores(percentiles, FAMILIES[role])
    result = pd.concat([blocks, families], axis=1)
    result["brief_weakest_link"] = blocks[BRIEF_BLOCKS[role]].min(axis=1, skipna=True)
    result["brief_mean"] = blocks[BRIEF_BLOCKS[role]].mean(axis=1, skipna=True)
    result["brief_weakness"] = blocks[BRIEF_BLOCKS[role]].apply(brief_weakness_text, axis=1)
    result["brief_weakness_flag"] = result["brief_weakness"] != ""
    for name, stem in PLUTO_STEMS.items():
        result[f"pct_{name}"] = percentiles[stem]
    overall_inputs = pd.concat([families[overall_columns(families)], result[PLUTO_PERCENTILE_COLUMNS]], axis=1)
    result["overall_score"] = overall_inputs.mean(axis=1, skipna=True)
    result[OVERALL_ELIGIBLE] = result["overall_score"].where(~result["brief_weakness_flag"])
    shown = families[overall_columns(families)]
    result["strengths"] = shown.apply(family_summary, axis=1, best=True, role=role)
    result["weaknesses"] = shown.apply(family_summary, axis=1, best=False, role=role)
    return result


def add_ranks(result: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    ranked = result.copy()
    groups = [ranked[key] for key in keys]
    for column in ["brief_weakest_link", "brief_mean", "overall_score"]:
        ranked[f"{column}_rank"] = ranked.groupby(groups)[column].rank(ascending=False, method="min")
    return ranked


def score_role_table(table: pd.DataFrame, role: Role, shrinkage: pd.Series, mode: str = "rule") -> pd.DataFrame:
    validate_stems(table, role)
    scope = scope_used(table, mode)
    values = scope_values(table, all_stems(role), scope)
    shrunk = shrunk_population(table, values[scored_stems(role)], scope_minutes(table, scope), shrinkage)
    percentiles = percentile_table(table, shrunk)
    evaluated = evaluate_percentiles(percentiles, role)
    raw = values[[*DESCRIPTIVE_STEMS[role], *PLUTO_RAW_COLUMNS]]
    base_columns = [*ID_COLUMNS, "seasons_in_role", "role_games", "minutes_role", "minutes_all", "role_share", "single_pivot_share", "sub_share"]
    team_columns = [column for column in TEAM_COLUMNS if column in table.columns]
    result = pd.concat(
        [table[base_columns], scope.rename("scope_used"), evaluated, raw, table[team_columns]],
        axis=1,
    )
    return add_ranks(add_single_pivot_rank(add_single_pivot_badge(result, role), role), GROUP_KEYS)


def reason_flag(mask: pd.Series, label: str) -> pd.Series:
    return mask.map({True: label, False: ""})


def entry_reasons(
    ranks: pd.DataFrame, values: pd.DataFrame, role: Role, top_n: int, tie: pd.Series | None = None
) -> pd.Series:
    no_weak_block = ~values["brief_weakness_flag"].astype(bool)
    reasons = pd.DataFrame(index=ranks.index)
    reasons["brief_weakest_link"] = reason_flag(
        ranks["brief_weakest_link"] <= top_n, f"brief_weakest_link_top{top_n}"
    )
    reasons["brief_mean"] = reason_flag((ranks["brief_mean"] <= top_n) & no_weak_block, f"brief_mean_top{top_n}")
    reasons["overall"] = reason_flag(
        ranks[OVERALL_ELIGIBLE] <= OVERALL_RANK, f"overall_score_top{OVERALL_RANK}_no_weak_block"
    )
    for block in BRIEF_BLOCKS[role]:
        reasons[f"{block}_rank"] = reason_flag(
            (ranks[block] <= SAFETY_RANK) & no_weak_block, f"top{SAFETY_RANK}_{block}"
        )
        reasons[f"{block}_high"] = reason_flag(
            (values[block] >= SAFETY_PERCENTILE) & no_weak_block, f"{block}_ge{SAFETY_PERCENTILE}"
        )
    if tie is not None:
        reasons[WEAKEST_LINK_TIE] = reason_flag(
            tie & ~(ranks["brief_weakest_link"] <= top_n) & no_weak_block, WEAKEST_LINK_TIE
        )
    return reasons.apply(lambda row: "+".join(reason for reason in row if reason), axis=1)


def rank_columns(role: Role) -> list[str]:
    return ["brief_weakest_link", "brief_mean", OVERALL_ELIGIBLE, *BRIEF_BLOCKS[role]]


def nth_highest(values: pd.Series, n: int) -> float:
    return float(values.dropna().nlargest(n).iloc[-1])


def tie_thresholds(population: pd.DataFrame, top_n: int, tie_margins: dict[str, float]) -> pd.Series:
    tenth = population.groupby("season")["brief_weakest_link"].apply(nth_highest, n=top_n)
    return tenth - pd.Series(tie_margins)


def weakest_link_tie(
    candidates: pd.DataFrame, population: pd.DataFrame, top_n: int, tie_margins: dict[str, float] | None
) -> pd.Series | None:
    if tie_margins is None:
        return None
    thresholds = candidates["season"].map(tie_thresholds(population, top_n, tie_margins))
    return candidates["brief_weakest_link"] >= thresholds


def shortlist_reasons(
    scored: pd.DataFrame, role: Role, top_n: int, tie_margins: dict[str, float] | None = None
) -> pd.Series:
    enough_games = scored["role_games"] >= MIN_ROLE_GAMES
    pool, few_games = scored[enough_games], scored[~enough_games]
    groups = [pool[key] for key in GROUP_KEYS]
    ranks = pd.DataFrame(
        {column: pool.groupby(groups)[column].rank(ascending=False, method="min") for column in rank_columns(role)}
    )
    parts = [entry_reasons(ranks, pool, role, top_n, weakest_link_tie(pool, pool, top_n, tie_margins))]
    if len(few_games):
        few_ranks = candidate_ranks(few_games, pool, rank_columns(role))
        parts.append(
            entry_reasons(few_ranks, few_games, role, top_n, weakest_link_tie(few_games, pool, top_n, tie_margins))
        )
    return pd.concat(parts).reindex(scored.index).fillna("")


def candidate_ranks(candidates: pd.DataFrame, population: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    ranks = pd.DataFrame(np.nan, index=candidates.index, columns=columns)
    for season in candidates["season"].unique():
        in_season = (candidates["season"] == season).to_numpy()
        for column in columns:
            reference = np.sort(population.loc[population["season"] == season, column].dropna().to_numpy())
            observed = candidates.loc[in_season, column].to_numpy(dtype=float)
            ranks.loc[in_season, column] = 1 + len(reference) - np.searchsorted(reference, observed, side="right")
    return ranks.where(candidates[columns].notna())


def build_shortlist(
    scored: pd.DataFrame, role: Role, top_n: int = DEFAULT_TOP_N, tie_margins: dict[str, float] | None = None
) -> pd.DataFrame:
    reasons = shortlist_reasons(scored, role, top_n, tie_margins)
    shortlisted = scored.assign(shortlist_reason=reasons)
    keep = (shortlisted["shortlist_reason"] != "") & (shortlisted["role_games"] >= MIN_ROLE_GAMES)
    return shortlisted[keep].copy()


def score_and_shortlist(
    table: pd.DataFrame,
    role: Role,
    shrinkage: pd.Series,
    mode: str = "rule",
    top_n: int = DEFAULT_TOP_N,
    tie_margins: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scored = score_role_table(table, role, shrinkage, mode)
    return scored, build_shortlist(scored, role, top_n, tie_margins)


def shortlist_sensitivity(
    table: pd.DataFrame, role: Role, shrinkage: pd.Series, top_n: int = DEFAULT_TOP_N
) -> pd.DataFrame:
    members: dict[str, dict[str, set[str]]] = {}
    names = table.set_index(["season", "player_id"])["player_name"]
    for mode in SCOPE_MODES:
        _, shortlist = score_and_shortlist(table, role, shrinkage, mode, top_n)
        members[mode] = {
            season: set(rows["player_id"]) for season, rows in shortlist.groupby("season")
        }
    rows = []
    for season in sorted(members["rule"]):
        rule, role_mode, all_mode = (members[mode].get(season, set()) for mode in SCOPE_MODES)
        groups = {
            "in_all_three": rule & role_mode & all_mode,
            "role_enters": role_mode - rule,
            "role_leaves": rule - role_mode,
            "all_enters": all_mode - rule,
            "all_leaves": rule - all_mode,
        }
        for comparison, player_ids in groups.items():
            player_names = sorted(names.loc[[(season, player_id) for player_id in player_ids]]) if player_ids else []
            rows.append(
                {
                    "season": season,
                    "role": role,
                    "comparison": comparison,
                    "count": len(player_ids),
                    "players": ", ".join(player_names),
                }
            )
    return pd.DataFrame(rows)


def out_of_position_candidates(
    enriched: pd.DataFrame, classification: pd.DataFrame, role: Role, watch: bool
) -> pd.DataFrame:
    like_rows = enriched[enriched["position"].isin(LIKE_POSITIONS[role])]
    like_minutes = like_rows.groupby(SEASON_KEYS)[MINUTES_COLUMN].sum().rename(f"{role}_like_minutes").reset_index()
    out_of_role = classification[(classification["role"] == role) & (classification["share_status"] == Status.OUT)]
    candidates = out_of_role.merge(like_minutes, on=SEASON_KEYS, how="inner")
    candidates[f"{role}_like_share"] = candidates[f"{role}_like_minutes"] / candidates["minutes"]
    min_minutes = candidates["season"].map(MIN_SEASON_MINUTES)
    if watch:
        in_window = (candidates["minutes"] >= min_minutes * WATCH_MIN_MINUTES_RATIO) & (
            candidates["minutes"] < min_minutes * MAIN_MIN_MINUTES_RATIO
        )
    else:
        in_window = candidates["minutes"] >= min_minutes * MAIN_MIN_MINUTES_RATIO
    keep = (candidates[f"{role}_like_share"] >= LIKE_MIN_SHARE) & in_window
    return candidates[keep].assign(low_minutes=watch).reset_index(drop=True)


def low_minutes_candidates(classification: pd.DataFrame, role: Role) -> pd.DataFrame:
    out_of_role = classification[(classification["role"] == role) & (classification["status"] == Status.OUT)]
    min_minutes = out_of_role["season"].map(MIN_SEASON_MINUTES)
    keep = (
        (out_of_role["role_share"] >= WATCH_MIN_ROLE_SHARE)
        & (out_of_role["minutes"] >= min_minutes * WATCH_MIN_MINUTES_RATIO)
        & (out_of_role["minutes"] < min_minutes * WATCH_MAX_MINUTES_RATIO)
        & (out_of_role["role_games"] >= MIN_ROLE_GAMES)
    )
    return out_of_role[keep].assign(low_minutes=True).reset_index(drop=True)


def small_sample_candidates(classification: pd.DataFrame, role: Role) -> pd.DataFrame:
    in_role = classification[(classification["role"] == role) & (classification["role_share"] >= WATCH_MIN_ROLE_SHARE)]
    min_minutes = in_role["season"].map(MIN_SEASON_MINUTES)
    below_pool = in_role["minutes"] < min_minutes * MAIN_MIN_MINUTES_RATIO
    very_low_minutes = in_role["minutes"] < min_minutes * WATCH_MIN_MINUTES_RATIO
    enough_games = in_role["role_games"] >= MIN_ROLE_GAMES
    keep = below_pool & ((very_low_minutes & enough_games) | (~very_low_minutes & ~enough_games))
    selected = in_role[keep]
    reason = pd.Series(SMALL_SAMPLE_LOW_MINUTES, index=selected.index).where(
        selected["role_games"] >= MIN_ROLE_GAMES, SMALL_SAMPLE_FEW_GAMES
    )
    return selected.assign(small_sample=reason).reset_index(drop=True)


def small_sample_watchlist(
    enriched: pd.DataFrame,
    classification: pd.DataFrame,
    table: pd.DataFrame,
    scored: pd.DataFrame,
    role: Role,
    team_style: pd.DataFrame,
    shrinkage: pd.Series,
    tie_margins: dict[str, float] | None = None,
    top_n: int = DEFAULT_TOP_N,
) -> pd.DataFrame:
    reasons = shortlist_reasons(scored, role, top_n, tie_margins)
    few_games = (reasons != "") & (scored["role_games"] < MIN_ROLE_GAMES)
    in_pool = scored[few_games].assign(shortlist_reason=reasons[few_games], small_sample=SMALL_SAMPLE_FEW_GAMES)
    candidates = small_sample_candidates(classification, role)
    outside = score_candidates(
        candidates, enriched, table, role, team_style, shrinkage, top_n=top_n, tie_margins=tie_margins
    )
    entering = entering_candidates(outside).rename(columns={"entry_reason": "shortlist_reason"})
    return pd.concat([in_pool, entering], ignore_index=True)


def scope_weakest_links(table: pd.DataFrame, role: Role, shrinkage: pd.Series) -> pd.DataFrame:
    columns = {
        f"weakest_link_{mode}": score_role_table(table, role, shrinkage, mode)["brief_weakest_link"] for mode in ["role", "all"]
    }
    return pd.concat([table[SEASON_KEYS], pd.DataFrame(columns, index=table.index)], axis=1)


def candidate_scope_weakest_links(
    candidates: pd.DataFrame, enriched: pd.DataFrame, table: pd.DataFrame, role: Role, shrinkage: pd.Series
) -> pd.DataFrame:
    stems = scored_stems(role)
    keys = pd.MultiIndex.from_frame(candidates[SEASON_KEYS])
    scoped = {"role": (enriched[enriched["position"].isin(ROLE_POSITIONS[role])], "role_minutes"), "all": (enriched, "minutes")}
    columns = {}
    for mode, (rows, minutes_column) in scoped.items():
        selected = rows.merge(candidates[SEASON_KEYS], on=SEASON_KEYS, how="inner")
        features = scope_features(selected, ROLE_METRICS[role], SEASON_KEYS)[stems].reindex(keys).set_axis(candidates.index)
        aggregated = pd.concat([candidates[["season"]], candidates[minutes_column].rename("minutes"), features], axis=1)
        percentiles = candidate_percentiles(table, role, aggregated, shrinkage, mode)
        columns[f"weakest_link_{mode}"] = evaluate_percentiles(percentiles, role)["brief_weakest_link"]
    return pd.concat([candidates[SEASON_KEYS], pd.DataFrame(columns, index=candidates.index)], axis=1)


def candidate_percentiles(
    table: pd.DataFrame,
    role: Role,
    candidates: pd.DataFrame,
    shrinkage: pd.Series,
    mode: str,
) -> pd.DataFrame:
    stems = scored_stems(role)
    scope = scope_used(table, mode)
    population = scope_values(table, stems, scope)
    population_minutes = scope_minutes(table, scope)
    parts = []
    for season in sorted(candidates["season"].unique()):
        in_population = (table["season"] == season).to_numpy()
        in_candidates = (candidates["season"] == season).to_numpy()
        reference = population[in_population]
        mean_row = reference.mean()
        shrunk_reference = shrink_values(
            reference, population_minutes[in_population], shrinkage, constant_means(mean_row, reference.index)
        )
        selected = candidates.loc[in_candidates]
        shrunk_candidates = shrink_values(
            selected[stems], selected["minutes"], shrinkage, constant_means(mean_row, selected.index)
        )
        parts.append(percentile_against(shrunk_reference, shrunk_candidates))
    return pd.concat(parts).reindex(candidates.index)


def score_candidates(
    candidates: pd.DataFrame,
    enriched: pd.DataFrame,
    table: pd.DataFrame,
    role: Role,
    team_style: pd.DataFrame,
    shrinkage: pd.Series,
    mode: str = "rule",
    top_n: int = DEFAULT_TOP_N,
    tie_margins: dict[str, float] | None = None,
) -> pd.DataFrame:
    stems = scored_stems(role)
    rows = enriched.merge(candidates[SEASON_KEYS], on=SEASON_KEYS, how="inner")
    features = scope_features(rows, ROLE_METRICS[role], SEASON_KEYS)[[*stems, *DESCRIPTIVE_STEMS[role]]].reset_index()
    aggregated = candidates.merge(features, on=SEASON_KEYS, how="left", validate="one_to_one")
    percentiles = candidate_percentiles(table, role, aggregated, shrinkage, mode)
    evaluated = evaluate_percentiles(percentiles, role)
    result = pd.concat([aggregated.drop(columns=stems), evaluated, aggregated[PLUTO_RAW_COLUMNS]], axis=1).assign(
        scope_used="all"
    )
    population = score_role_table(table, role, shrinkage, mode)
    ranks = candidate_ranks(result, population, rank_columns(role))
    result["brief_weakest_link_rank"] = ranks["brief_weakest_link"]
    result["brief_mean_rank"] = ranks["brief_mean"]
    result["overall_score_rank"] = candidate_ranks(result, population, ["overall_score"])["overall_score"]
    result["entry_reason"] = entry_reasons(
        ranks, result, role, top_n, weakest_link_tie(result, population, top_n, tie_margins)
    )
    result["single_pivot_rank"] = (
        candidate_single_pivot_rank(result, population) if role == Role.PIVOT else np.nan
    )
    return attach_team_style(add_single_pivot_badge(result, role), team_style)


def top_per_group(
    scored: pd.DataFrame, top_n: int, sort_columns: list[str] = DEFAULT_SORT, keys: list[str] = LIST_KEYS
) -> pd.DataFrame:
    ordered = scored.sort_values(
        [*keys, *sort_columns], ascending=[True] * len(keys) + [False] * len(sort_columns)
    )
    return ordered.groupby(keys).head(top_n).reset_index(drop=True)


def entering_candidates(scored: pd.DataFrame) -> pd.DataFrame:
    return scored[scored["entry_reason"] != ""]


def out_of_position_list(
    enriched: pd.DataFrame,
    classification: pd.DataFrame,
    table: pd.DataFrame,
    role: Role,
    team_style: pd.DataFrame,
    shrinkage: pd.Series,
    top_n: int,
    mode: str,
    entry_rule: bool,
    sort_columns: list[str],
) -> pd.DataFrame:
    parts = []
    for watch in [False, True]:
        candidates = out_of_position_candidates(enriched, classification, role, watch)
        scored = score_candidates(candidates, enriched, table, role, team_style, shrinkage, mode)
        parts.append(entering_candidates(scored) if entry_rule else scored)
    return top_per_group(pd.concat(parts, ignore_index=True), top_n, sort_columns)


def out_of_position_midfielders(
    enriched: pd.DataFrame,
    classification: pd.DataFrame,
    table: pd.DataFrame,
    team_style: pd.DataFrame,
    shrinkage: pd.Series,
    top_n: int = EXTRA_LIST_SIZE,
    mode: str = "rule",
) -> pd.DataFrame:
    return out_of_position_list(enriched, classification, table, Role.PIVOT, team_style, shrinkage, top_n, mode, False, LIST_A_SORT)


def out_of_position_wingers(
    enriched: pd.DataFrame,
    classification: pd.DataFrame,
    table: pd.DataFrame,
    team_style: pd.DataFrame,
    shrinkage: pd.Series,
    top_n: int = EXTRA_LIST_SIZE,
    mode: str = "rule",
) -> pd.DataFrame:
    return out_of_position_list(enriched, classification, table, Role.WINGER, team_style, shrinkage, top_n, mode, True, DEFAULT_SORT)


def low_minutes_watchlist(
    enriched: pd.DataFrame,
    classification: pd.DataFrame,
    table: pd.DataFrame,
    role: Role,
    team_style: pd.DataFrame,
    shrinkage: pd.Series,
    top_n: int = EXTRA_LIST_SIZE,
    mode: str = "rule",
) -> pd.DataFrame:
    candidates = low_minutes_candidates(classification, role)
    scored = score_candidates(candidates, enriched, table, role, team_style, shrinkage, mode)
    return top_per_group(entering_candidates(scored), top_n)


def shortlist_card(shortlist: pd.DataFrame, role: Role, season: str) -> pd.DataFrame:
    context = [column for column in CARD_CONTEXT_COLUMNS if role == Role.PIVOT or column != "single_pivot_share"]
    columns = [
        "player_name",
        "main_team",
        "status",
        *context,
        *(["single_pivot_badge", "single_pivot_rank"] if role == Role.PIVOT else []),
        "brief_weakest_link",
        "brief_mean",
        "overall_score",
        *SCORE_BLOCKS[role],
        *PLUTO_PERCENTILE_COLUMNS,
        *PLUTO_RAW_COLUMNS,
        *BRIEF_WEAKNESS_COLUMNS,
        "brief_weakest_link_rank",
        "brief_mean_rank",
        "overall_score_rank",
        "shortlist_reason",
        "strengths",
        "weaknesses",
        *[column for column in TEAM_COLUMNS if column in shortlist.columns],
        *DESCRIPTIVE_STEMS[role],
    ]
    selected = shortlist[(shortlist["season"] == season) & (shortlist["role"] == role)]
    return selected[columns].sort_values(DEFAULT_SORT, ascending=False).reset_index(drop=True)


def extra_list_card(
    extra: pd.DataFrame, role: Role, season: str, sort_columns: list[str] = DEFAULT_SORT
) -> pd.DataFrame:
    columns = [
        "player_name",
        "main_team",
        "status",
        "minutes",
        "role_share",
        *[column for column in ["pivot_like_share", "winger_like_share"] if column in extra.columns],
        *(["single_pivot_share", "single_pivot_badge", "single_pivot_rank"] if role == Role.PIVOT else []),
        "low_minutes",
        "brief_weakest_link",
        "brief_mean",
        "overall_score",
        *SCORE_BLOCKS[role],
        *PLUTO_PERCENTILE_COLUMNS,
        *PLUTO_RAW_COLUMNS,
        *BRIEF_WEAKNESS_COLUMNS,
        "entry_reason",
        "strengths",
        "weaknesses",
        *[column for column in TEAM_COLUMNS if column in extra.columns],
    ]
    selected = extra[(extra["season"] == season) & (extra["role"] == role)]
    return selected[columns].sort_values(sort_columns, ascending=False).reset_index(drop=True)


def family_definitions() -> pd.DataFrame:
    rows = []
    for role, families in FAMILIES.items():
        for family, stems in families.items():
            rows.append(
                {
                    "role": role,
                    "family": family,
                    "n_stems": len(stems),
                    "low_reliability": family in LOW_RELIABILITY_FAMILIES[role],
                    "lower_is_better": ", ".join(stem for stem in stems if stem in LOWER_IS_BETTER),
                    "stems": ", ".join(stems),
                }
            )
        if DESCRIPTIVE_STEMS[role]:
            rows.append(
                {
                    "role": role,
                    "family": "descriptive (not scored)",
                    "n_stems": len(DESCRIPTIVE_STEMS[role]),
                    "low_reliability": False,
                    "lower_is_better": "",
                    "stems": ", ".join(DESCRIPTIVE_STEMS[role]),
                }
            )
    return pd.DataFrame(rows)


def player_view(shortlists: pd.DataFrame) -> pd.DataFrame:
    seasons = sorted(shortlists["season"].unique())
    flags = shortlists.assign(present=True).pivot_table(
        index=["player_id", "player_name"], columns="season", values="present", aggfunc="any", fill_value=False
    )
    flags = flags.reindex(columns=seasons, fill_value=False)
    keys = ["player_id", "player_name"]
    best_weakest = shortlists.groupby(keys)["brief_weakest_link"].max().rename("best_brief_weakest_link")
    best_overall = shortlists.groupby(keys)["overall_score"].max().rename("best_overall_score")
    teams = shortlists.groupby(keys)["main_team"].agg(lambda x: ", ".join(sorted(set(x))))
    view = flags.join(best_weakest).join(best_overall).join(teams.rename("teams")).reset_index()
    view["seasons"] = view[seasons].apply(lambda row: ", ".join(season for season in seasons if row[season]), axis=1)
    return view.sort_values(["best_brief_weakest_link", "best_overall_score"], ascending=False).reset_index(drop=True)
