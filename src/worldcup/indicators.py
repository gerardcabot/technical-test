import numpy as np
import pandas as pd

from src.worldcup.data import STAGE_ORDER, load_events, load_matches
from src.worldcup.minutes import SHOOTOUT_PERIOD, MatchTimeline
from src.worldcup.outliers import position_group
from src.worldcup.tournament import is_knockout, outcome_value, teams_of

BLOCKS: dict[str, list[str]] = {
    "shooting": ["np_xg", "np_shots"],
    "creation": ["xa", "key_passes", "passes_into_box"],
    "progression": [
        "xt_open",
        "prog_passes",
        "prog_carries",
        "passes_final_third",
        "carries_final_third",
        "carries_into_box",
        "dribbles_completed",
    ],
    "pressing": ["pressures", "counterpressures"],
    "defending": ["tackles", "ball_recoveries", "clearances"],
    "set_piece": ["xt_setpiece_pass"],
    "goalkeeping": ["gk_prevented"],
    "possession_volume": ["passes_completed"],
}
GOAL_UNIT_BLOCKS = {
    "shooting": "np_xg",
    "creation": "xa",
    "progression": "xt_open",
    "set_piece": "xt_setpiece_pass",
    "goalkeeping": "gk_prevented",
}
VALUE_COLUMNS = ["np_xg", "xa", "xt_open"]
BOOTSTRAP_SAMPLES = 2000
SEED = 7


def spearman(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series) -> float:
    return float(pd.Series(np.asarray(a, float)).rank().corr(pd.Series(np.asarray(b, float)).rank()))


def zscore(values: pd.Series) -> pd.Series:
    spread = values.std(ddof=0)
    return (values - values.mean()) / spread if spread > 0 else values * 0.0


def gini(values: np.ndarray) -> float:
    x = np.sort(np.clip(values, 0, None))
    n, total = len(x), x.sum()
    if n == 0 or total <= 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * total))


def possession_seconds(timelines: dict[int, MatchTimeline]) -> pd.DataFrame:
    rows = []
    for match_id, timeline in timelines.items():
        played = [e for e in load_events(match_id) if e["period"] < SHOOTOUT_PERIOD]
        seconds: dict[str, float] = {}
        for index, event in enumerate(played):
            following = played[index + 1] if index + 1 < len(played) else None
            if following is not None and following["period"] == event["period"]:
                end = timeline.game_seconds(following)
            else:
                end = timeline.period_offsets[event["period"]] + timeline.period_lengths[event["period"]]
            team = event["possession_team"]["name"]
            seconds[team] = seconds.get(team, 0.0) + max(0.0, end - timeline.game_seconds(event))
        total = sum(seconds.values())
        rows += [{"match_id": match_id, "team": t, "possession_share": s / total} for t, s in seconds.items()]
    return pd.DataFrame(rows)


def match_results() -> pd.DataFrame:
    rows = []
    for match in load_matches():
        home, away = teams_of(match)
        score = {home: match["home_score"], away: match["away_score"]}
        for team, opponent in ((home, away), (away, home)):
            rows.append(
                {
                    "match_id": match["match_id"],
                    "team": team,
                    "opponent": opponent,
                    "stage": match["competition_stage"]["name"],
                    "outcome": outcome_value(score[team], score[opponent], is_knockout(match)),
                    "goal_difference": score[team] - score[opponent],
                }
            )
    return pd.DataFrame(rows)


def with_goalkeeping(player_match: pd.DataFrame) -> pd.DataFrame:
    gk_prevented = (player_match.gk_np_xg_faced - player_match.gk_np_goals_conceded).rename("gk_prevented")
    return pd.concat([player_match, gk_prevented], axis=1)


def team_match_blocks(player_match: pd.DataFrame, possession: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for block in BLOCKS.values() for m in block]
    named = with_goalkeeping(player_match[player_match.team != ""])
    team = named.groupby(["match_id", "team"])[metrics].sum().reset_index()
    team = team.merge(match_results(), on=["match_id", "team"]).merge(possession, on=["match_id", "team"])
    opponent = team[["match_id", "team", *metrics, "possession_share"]].rename(
        columns={c: f"opp_{c}" for c in [*metrics, "possession_share"]} | {"team": "opponent"}
    )
    team = team.merge(opponent, on=["match_id", "opponent"])
    for metric in metrics:
        team[f"diff_{metric}"] = team[metric] - team[f"opp_{metric}"]
    team["np_xg_difference"] = team.np_xg - team.opp_np_xg
    team["possession_difference"] = team.possession_share - team.opp_possession_share
    for block, block_metrics in BLOCKS.items():
        own, other = [], []
        for metric in block_metrics:
            pooled = zscore(pd.concat([team[metric], team[f"opp_{metric}"]], ignore_index=True))
            own.append(pooled.iloc[: len(team)].to_numpy())
            other.append(pooled.iloc[len(team) :].to_numpy())
        team[f"block_{block}"] = np.mean(own, axis=0)
        team[f"opp_block_{block}"] = np.mean(other, axis=0)
        team[f"diff_{block}"] = team[f"block_{block}"] - team[f"opp_block_{block}"]
    return team


def indicator_correlations(team: pd.DataFrame, samples: int = BOOTSTRAP_SAMPLES, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    matches = team.match_id.unique()
    rows_of = {m: np.flatnonzero(team.match_id.to_numpy() == m) for m in matches}
    draws = [np.concatenate([rows_of[m] for m in rng.choice(matches, len(matches))]) for _ in range(samples)]
    items = (
        [(f"block:{block}", f"diff_{block}") for block in BLOCKS]
        + [(f"metric:{m}", f"diff_{m}") for block in BLOCKS.values() for m in block if len(block) > 1]
        + [("possession", "possession_difference")]
    )
    results = []
    for name, column in items:
        values = team[column].to_numpy()
        outcome = team.outcome.to_numpy()
        boot = [spearman(values[d], outcome[d]) for d in draws]
        results.append(
            {
                "indicator": name,
                "rho_outcome": spearman(values, outcome),
                "ci_low": float(np.nanpercentile(boot, 2.5)),
                "ci_high": float(np.nanpercentile(boot, 97.5)),
                "rho_goal_difference": spearman(values, team.goal_difference),
                "rho_np_xg_difference": spearman(values, team.np_xg_difference),
            }
        )
    return pd.DataFrame(results).sort_values("rho_outcome", ascending=False, ignore_index=True)


def team_profiles(team: pd.DataFrame) -> pd.DataFrame:
    means = team.groupby("team")[[f"block_{b}" for b in BLOCKS] + ["possession_share"]].mean()
    profile = pd.DataFrame({b: zscore(means[f"block_{b}"]) for b in BLOCKS})
    profile["possession_share"] = zscore(means.possession_share)
    return profile


def value_share_by_block(player_match: pd.DataFrame) -> pd.DataFrame:
    named = with_goalkeeping(player_match[player_match.team != ""])
    totals = named.groupby("team")[list(GOAL_UNIT_BLOCKS.values())].sum()
    totals.columns = list(GOAL_UNIT_BLOCKS)
    positive = totals.clip(lower=0)
    return positive.div(positive.sum(axis=1), axis=0)


def value_share_by_position(player_match: pd.DataFrame) -> pd.DataFrame:
    named = player_match.loc[player_match.team != "", ["team", "position", *VALUE_COLUMNS]]
    value = named.assign(value=named[VALUE_COLUMNS].sum(axis=1), group=named.position.map(position_group))
    table = value.pivot_table(index="team", columns="group", values="value", aggfunc="sum").fillna(0.0)
    return table.div(table.sum(axis=1), axis=0)


def value_concentration(player_match: pd.DataFrame, min_minutes: float = 135) -> pd.DataFrame:
    selected = (player_match.stage == "Group Stage") & (player_match.team != "")
    group_stage = player_match.loc[selected, ["team", "player_id", "player", "minutes", *VALUE_COLUMNS]]
    players = (
        group_stage.assign(value=group_stage[VALUE_COLUMNS].sum(axis=1))
        .groupby(["team", "player_id", "player"])
        .agg(minutes=("minutes", "sum"), value=("value", "sum"))
        .reset_index()
    )
    rows = []
    for team, squad in players[players.minutes >= min_minutes].groupby("team"):
        value = squad.value.clip(lower=0).sort_values(ascending=False)
        rows.append(
            {
                "team": team,
                "eligible_players": len(squad),
                "top_player": squad.loc[value.index[0], "player"],
                "top_player_id": int(squad.loc[value.index[0], "player_id"]),
                "top1_share": value.iloc[0] / value.sum(),
                "top3_share": value.iloc[:3].sum() / value.sum(),
                "gini": gini(value.to_numpy()),
            }
        )
    return pd.DataFrame(rows).set_index("team").sort_values("top1_share", ascending=False)


def stage_reached_rank(player_match: pd.DataFrame) -> pd.Series:
    named = player_match[player_match.team != ""]
    return named.groupby("team").stage_reached.first().map(STAGE_ORDER)
