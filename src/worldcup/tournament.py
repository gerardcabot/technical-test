from collections.abc import Callable
from functools import lru_cache
from math import exp, factorial

import numpy as np
import pandas as pd

from src.worldcup.minutes import SHOOTOUT_PERIOD

GROUP_STAGE = "Group Stage"
THIRD_PLACE = "3rd Place Final"
KNOCKOUT_ROUNDS = ["Round of 16", "Quarter-finals", "Semi-finals", "Final"]
TITLE_SCALE = 16.0
PENALTY_XG = 0.7835
MAX_GOALS = 12
SIMULATIONS = 200_000
TITLE_IF_QUALIFIED = 1 / 16


def outcome_value(goals_for: int, goals_against: int, knockout: bool) -> float:
    if goals_for > goals_against:
        return 1.0
    if goals_for == goals_against:
        return 0.5 if knockout else 1 / 3
    return 0.0


def teams_of(match: dict) -> tuple[str, str]:
    return match["home_team"]["home_team_name"], match["away_team"]["away_team_name"]


def is_knockout(match: dict) -> bool:
    return match["competition_stage"]["name"] != GROUP_STAGE


def shootout_win_probability(kick_probability: float) -> Callable[[int, int, int, int], float]:
    @lru_cache(maxsize=None)
    def probability(kicks_a: int, goals_a: int, kicks_b: int, goals_b: int) -> float:
        if kicks_a <= 5 and kicks_b <= 5:
            if goals_a > goals_b + (5 - kicks_b):
                return 1.0
            if goals_b > goals_a + (5 - kicks_a):
                return 0.0
        elif kicks_a == kicks_b and goals_a != goals_b:
            return 1.0 if goals_a > goals_b else 0.0
        if kicks_a > 30:
            return 0.5
        if kicks_a == kicks_b:
            return kick_probability * probability(kicks_a + 1, goals_a + 1, kicks_b, goals_b) + (
                1 - kick_probability
            ) * probability(kicks_a + 1, goals_a, kicks_b, goals_b)
        return kick_probability * probability(kicks_a, goals_a, kicks_b + 1, goals_b + 1) + (
            1 - kick_probability
        ) * probability(kicks_a, goals_a, kicks_b + 1, goals_b)

    return probability


def shootout_credits(match: dict, events: list[dict], kick_probability: float = PENALTY_XG) -> list[dict]:
    kicks = [e for e in events if e["type"]["name"] == "Shot" and e["period"] == SHOOTOUT_PERIOD]
    if not kicks:
        return []
    home, away = teams_of(match)
    first = kicks[0]["team"]["name"]
    second = away if first == home else home
    keepers = {
        e["team"]["name"]: e["player"]["id"]
        for e in events
        if e["type"]["name"] == "Goal Keeper" and e["period"] == SHOOTOUT_PERIOD
    }
    probability = shootout_win_probability(kick_probability)
    taken = {first: 0, second: 0}
    scored = {first: 0, second: 0}
    credits: list[dict] = []
    for kick in kicks:
        team = kick["team"]["name"]
        opponent = second if team == first else first
        before = probability(taken[first], scored[first], taken[second], scored[second])
        outcome = kick["shot"]["outcome"]["name"]
        taken[team] += 1
        scored[team] += int(outcome == "Goal")
        change_first = probability(taken[first], scored[first], taken[second], scored[second]) - before
        change_team = change_first if team == first else -change_first
        if outcome.startswith("Saved"):
            credits.append({"match_id": match["match_id"], "player_id": keepers[opponent], "shootout_value": -change_team})
        else:
            credits.append({"match_id": match["match_id"], "player_id": kick["player"]["id"], "shootout_value": change_team})
    return credits


def poisson_pmf(lam: float) -> np.ndarray:
    return np.array([exp(-lam) * lam**k / factorial(k) for k in range(MAX_GOALS + 1)])


class EqualStrength:
    def __init__(self, p_draw: float, goals_per_team: float) -> None:
        pmf = poisson_pmf(goals_per_team)
        joint = np.outer(pmf, pmf)
        i, j = np.indices(joint.shape)
        self.cells = np.stack([i.ravel(), j.ravel()], axis=1)
        flat = joint.ravel()
        self.conditional = [
            np.where(mask.ravel(), flat, 0) / flat[mask.ravel()].sum() for mask in (i > j, i == j, i < j)
        ]
        self.outcome_p = [(1 - p_draw) / 2, p_draw, (1 - p_draw) / 2]

    def sample(self, rng: np.random.Generator, home: str, away: str, n: int) -> tuple[np.ndarray, np.ndarray]:
        outcome = rng.choice(3, size=n, p=self.outcome_p)
        scores = np.empty((n, 2), dtype=int)
        for k in range(3):
            rows = np.where(outcome == k)[0]
            scores[rows] = self.cells[rng.choice(len(self.cells), size=len(rows), p=self.conditional[k])]
        return scores[:, 0], scores[:, 1]

    def p_advance(self, team: str, opponent: str) -> float:
        return 0.5


def group_stage_matches(matches: list[dict]) -> list[dict]:
    return [m for m in matches if m["competition_stage"]["name"] == GROUP_STAGE]


def equal_strength_model(matches: list[dict]) -> EqualStrength:
    group = group_stage_matches(matches)
    p_draw = sum(m["home_score"] == m["away_score"] for m in group) / len(group)
    goals_per_team = sum(m["home_score"] + m["away_score"] for m in group) / (2 * len(group))
    return EqualStrength(p_draw, goals_per_team)


def team_groups(matches: list[dict]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for _ in range(3):
        for match in group_stage_matches(matches):
            home, away = teams_of(match)
            label = (
                match["home_team"].get("home_team_group")
                or match["away_team"].get("away_team_group")
                or labels.get(home)
                or labels.get(away)
            )
            if label:
                labels[home] = label
                labels[away] = label
    return labels


def group_qualification_swing(matches: list[dict], model: EqualStrength, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = team_groups(matches)
    rows: list[dict] = []
    for group in sorted(set(groups.values())):
        games = [m for m in group_stage_matches(matches) if groups[teams_of(m)[0]] == group]
        teams = sorted({t for m in games for t in teams_of(m)})
        index = {t: k for k, t in enumerate(teams)}
        for matchday in (1, 2, 3):
            simulated = []
            for match in games:
                home, away = teams_of(match)
                if match["match_week"] < matchday:
                    simulated.append((match, np.full(n, match["home_score"]), np.full(n, match["away_score"])))
                else:
                    simulated.append((match, *model.sample(rng, home, away, n)))
            points, goal_difference, goals_scored = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4))
            for match, home_goals, away_goals in simulated:
                h, a = (index[t] for t in teams_of(match))
                points[:, h] += np.where(home_goals > away_goals, 3, np.where(home_goals == away_goals, 1, 0))
                points[:, a] += np.where(away_goals > home_goals, 3, np.where(home_goals == away_goals, 1, 0))
                goal_difference[:, h] += home_goals - away_goals
                goal_difference[:, a] += away_goals - home_goals
                goals_scored[:, h] += home_goals
                goals_scored[:, a] += away_goals
            ranking_key = points * 1e6 + (goal_difference + 100) * 1e3 + goals_scored + rng.random((n, 4))
            qualified = np.zeros((n, 4), dtype=bool)
            np.put_along_axis(qualified, np.argsort(-ranking_key, axis=1)[:, :2], True, axis=1)
            for match, home_goals, away_goals in simulated:
                if match["match_week"] != matchday:
                    continue
                home, away = teams_of(match)
                for team, own, other in ((home, home_goals, away_goals), (away, away_goals, home_goals)):
                    q = qualified[:, index[team]]
                    rows.append(
                        {
                            "match_id": match["match_id"],
                            "team": team,
                            "matchday": matchday,
                            "p_qualify": q.mean(),
                            "swing": q[own > other].mean() - q[own < other].mean(),
                        }
                    )
    return pd.DataFrame(rows)


def knockout_bracket(matches: list[dict]) -> list[str]:
    slots = [list(teams_of(m)) for m in matches if m["competition_stage"]["name"] == KNOCKOUT_ROUNDS[0]]
    for stage in KNOCKOUT_ROUNDS[1:]:
        merged = []
        for match in (m for m in matches if m["competition_stage"]["name"] == stage):
            pair = set(teams_of(match))
            merged.append([t for slot in slots if pair & set(slot) for t in slot])
        slots = merged
    return slots[0]


def reach_probabilities(bracket: list[str], p_advance: Callable[[str, str], float]) -> dict[str, list[float]]:
    reach = {t: [1.0] for t in bracket}
    for round_index in range(4):
        size = 2 ** (round_index + 1)
        following: dict[str, float] = {}
        for start in range(0, len(bracket), size):
            block = bracket[start : start + size]
            left, right = block[: size // 2], block[size // 2 :]
            for side, other in ((left, right), (right, left)):
                for team in side:
                    following[team] = reach[team][round_index] * sum(
                        reach[o][round_index] * p_advance(team, o) for o in other
                    )
        for team in bracket:
            reach[team].append(following[team])
    return reach


def title_probability_if_won(bracket: list[str], p_advance: Callable[[str, str], float], team: str, round_index: int) -> float:
    reach = reach_probabilities(bracket, p_advance)
    position = bracket.index(team)
    probability = 1.0
    for later in range(round_index + 1, 4):
        size = 2 ** (later + 1)
        start = (position // size) * size
        block = bracket[start : start + size]
        other = block[size // 2 :] if position - start < size // 2 else block[: size // 2]
        mass = sum(reach[o][later] for o in other)
        probability *= sum(reach[o][later] * p_advance(team, o) for o in other) / mass
    return probability


def title_leverage(matches: list[dict], model: EqualStrength, n: int = SIMULATIONS, seed: int = 1) -> pd.DataFrame:
    swings = group_qualification_swing(matches, model, n, seed)
    bracket = knockout_bracket(matches)
    rows: list[dict] = []
    for match in matches:
        stage = match["competition_stage"]["name"]
        for team in teams_of(match):
            if stage == GROUP_STAGE:
                swing = swings[(swings.match_id == match["match_id"]) & (swings.team == team)].iloc[0]
                leverage = swing.swing * TITLE_IF_QUALIFIED
            elif stage == THIRD_PLACE:
                leverage = 0.0
            else:
                leverage = title_probability_if_won(bracket, model.p_advance, team, KNOCKOUT_ROUNDS.index(stage))
            rows.append({"match_id": match["match_id"], "team": team, "stage": stage, "weight": leverage * TITLE_SCALE})
    return pd.DataFrame(rows)
