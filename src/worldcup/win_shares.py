import pandas as pd

from src.worldcup.data import load_events, load_matches
from src.worldcup.metrics import SET_PIECES, WON_OUTCOMES
from src.worldcup.minutes import SHOOTOUT_PERIOD
from src.worldcup.tournament import is_knockout, outcome_value, shootout_credits, teams_of
from src.worldcup.xt import PITCH_LENGTH, PITCH_WIDTH, xt_added, xt_at

SHOOTOUT_WIN = 0.5
LOSER_PRIORITY = ["Dispossessed", "Miscontrol", "Pass", "Dribble", "Carry", "Ball Receipt*"]
ACTIONS = ["open_pass", "set_piece_pass", "carry", "shot", "ball_won", "ball_lost", "shot_block", "goalkeeper"]
KEYS = ["match_id", "team", "player_id"]


def opponent_xt(location: list[float]) -> float:
    return xt_at([PITCH_LENGTH - location[0], PITCH_WIDTH - location[1]])


def wins_ball(event: dict) -> bool:
    kind = event["type"]["name"]
    if kind == "Interception":
        return event["interception"]["outcome"]["name"] in WON_OUTCOMES
    if kind == "Duel" and event["duel"]["type"]["name"] == "Tackle":
        return event["duel"].get("outcome", {}).get("name") in WON_OUTCOMES
    return False


def is_loser_candidate(event: dict, winner_team: int) -> bool:
    return event["team"]["id"] != winner_team and "player" in event and event["type"]["name"] in LOSER_PRIORITY


def ball_loser(event: dict, index: int, events: list[dict], by_id: dict[str, dict]) -> dict | None:
    team = event["team"]["id"]
    related = [by_id[r] for r in event.get("related_events", []) if r in by_id]
    candidates = [r for r in related if is_loser_candidate(r, team)]
    if candidates:
        return min(candidates, key=lambda r: LOSER_PRIORITY.index(r["type"]["name"]))
    for previous in reversed(events[:index]):
        if previous["possession"] != event["possession"] and previous["team"]["id"] == team:
            return None
        if is_loser_candidate(previous, team):
            return previous
    return None


def on_ball_value(event: dict) -> tuple[str, float] | None:
    kind = event["type"]["name"]
    start = event["location"]
    if kind == "Pass" and "outcome" not in event["pass"]:
        details = event["pass"]
        action = "set_piece_pass" if details.get("type", {}).get("name") in SET_PIECES else "open_pass"
        return action, xt_added(start, details["end_location"])
    if kind == "Carry":
        return "carry", xt_added(start, event["carry"]["end_location"])
    if kind == "Shot":
        return "shot", event["shot"]["statsbomb_xg"] - xt_at(start)
    return None


def blocked_shot_xg(event: dict, by_id: dict[str, dict]) -> float | None:
    shots = [by_id[r] for r in event.get("related_events", []) if r in by_id and by_id[r]["type"]["name"] == "Shot"]
    return shots[0]["shot"]["statsbomb_xg"] if shots else None


def action_row(match_id: int, event: dict, action: str, value: float) -> dict:
    return {
        "match_id": match_id,
        "team": event["team"]["name"],
        "player_id": event["player"]["id"],
        "event_id": event["id"],
        "action": action,
        "value": value,
    }


def match_actions(match_id: int, events: list[dict]) -> list[dict]:
    by_id = {e["id"]: e for e in events}
    rows: list[dict] = []
    for index, event in enumerate(events):
        if event["period"] >= SHOOTOUT_PERIOD or "player" not in event or event.get("location") is None:
            continue
        on_ball = on_ball_value(event)
        if on_ball is not None:
            rows.append(action_row(match_id, event, *on_ball))
        if wins_ball(event):
            value = opponent_xt(event["location"])
            rows.append(action_row(match_id, event, "ball_won", value))
            loser = ball_loser(event, index, events, by_id)
            if loser is not None:
                rows.append(action_row(match_id, loser, "ball_lost", -value))
        if event["type"]["name"] == "Block":
            xg = blocked_shot_xg(event, by_id)
            if xg is not None:
                rows.append(action_row(match_id, event, "shot_block", xg))
    return rows


def team_results(match: dict, events: list[dict]) -> list[dict]:
    home, away = teams_of(match)
    knockout = is_knockout(match)
    kicks = [e for e in events if e["type"]["name"] == "Shot" and e["period"] == SHOOTOUT_PERIOD]
    shootout_goals = {home: 0, away: 0}
    for kick in kicks:
        shootout_goals[kick["team"]["name"]] += int(kick["shot"]["outcome"]["name"] == "Goal")
    sides = ((home, away, match["home_score"], match["away_score"]), (away, home, match["away_score"], match["home_score"]))
    return [
        {
            "match_id": match["match_id"],
            "team": team,
            "opponent": opponent,
            "stage": match["competition_stage"]["name"],
            "result": outcome_value(goals_for, goals_against, knockout),
            "shootout": SHOOTOUT_WIN if kicks and shootout_goals[team] > shootout_goals[opponent] else 0.0,
        }
        for team, opponent, goals_for, goals_against in sides
    ]


def goalkeeper_actions(player_match: pd.DataFrame) -> pd.DataFrame:
    keepers = player_match[player_match.gk_np_xg_faced > 0]
    return keepers[KEYS].assign(action="goalkeeper", value=keepers.gk_np_xg_faced - keepers.gk_np_goals_conceded)


def tournament_actions(player_match: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    actions: list[dict] = []
    results: list[dict] = []
    shootouts: list[dict] = []
    for match in load_matches():
        events = load_events(match["match_id"])
        actions += match_actions(match["match_id"], events)
        results += team_results(match, events)
        shootouts += shootout_credits(match, events)
    actions_frame = pd.concat([pd.DataFrame(actions), goalkeeper_actions(player_match)], ignore_index=True)
    return actions_frame, pd.DataFrame(results), pd.DataFrame(shootouts)


def match_roster(player_match: pd.DataFrame) -> pd.DataFrame:
    return player_match[player_match.minutes > 0][KEYS].drop_duplicates()


def positive_shares(values: pd.Series) -> pd.Series:
    positive = values.clip(lower=0)
    total = positive.sum()
    if total == 0:
        return pd.Series(1 / len(values), index=values.index)
    return positive / total


def shootout_shares(shootouts: pd.DataFrame, roster: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    winners = results[results.shootout > 0][["match_id", "team", "shootout"]]
    kicks = shootouts.merge(roster, on=["match_id", "player_id"]).merge(winners, on=["match_id", "team"])
    kicks["credit"] = kicks.shootout_value.clip(lower=0)
    credits = kicks.groupby(KEYS, as_index=False).agg(credit=("credit", "sum"), shootout=("shootout", "first"))
    team_credit = credits.groupby(["match_id", "team"]).credit.transform("sum")
    return credits.assign(ws_shootout=credits.shootout * credits.credit / team_credit)[[*KEYS, "ws_shootout"]]


def match_win_shares(
    actions: pd.DataFrame,
    results: pd.DataFrame,
    shootouts: pd.DataFrame,
    roster: pd.DataFrame,
    weights: pd.DataFrame,
) -> pd.DataFrame:
    values = actions.groupby(KEYS, as_index=False).value.sum()
    frame = roster.merge(values, on=KEYS, how="left").fillna({"value": 0.0}).merge(results, on=["match_id", "team"])
    frame["share"] = frame.groupby(["match_id", "team"]).value.transform(positive_shares)
    frame["ws_open"] = frame.share * frame.result
    frame = frame.merge(shootout_shares(shootouts, roster, results), on=KEYS, how="left").fillna({"ws_shootout": 0.0})
    frame = frame.merge(weights[["match_id", "team", "weight"]], on=["match_id", "team"])
    return frame.assign(
        win_shares_no_shootout=frame.ws_open * frame.weight,
        shootout_part=frame.ws_shootout * frame.weight,
    )


def action_breakdown(actions: pd.DataFrame) -> pd.DataFrame:
    breakdown = actions.groupby(["player_id", "action"]).value.sum().unstack(fill_value=0.0)
    breakdown = breakdown.reindex(columns=ACTIONS, fill_value=0.0)
    return breakdown.assign(total=breakdown.sum(axis=1))


def tournament_win_shares(
    per_match: pd.DataFrame, actions: pd.DataFrame, players: pd.DataFrame, min_minutes: float
) -> pd.DataFrame:
    parts = ["win_shares_no_shootout", "shootout_part"]
    totals = per_match.groupby("player_id")[parts].sum()
    final = per_match[per_match.stage == "Final"].groupby("player_id")[parts].sum()
    table = players[players.minutes >= min_minutes][["player", "team", "position", "minutes"]].join(totals)
    table[parts] = table[parts].fillna(0.0)
    table.insert(4, "win_shares", table.win_shares_no_shootout + table.shootout_part)
    final = final.reindex(table.index, fill_value=0.0)
    table["final_share"] = final.sum(axis=1) / table.win_shares.where(table.win_shares != 0)
    table["final_share_no_shootout"] = final.win_shares_no_shootout / table.win_shares_no_shootout.where(
        table.win_shares_no_shootout != 0
    )
    table = table.join(action_breakdown(actions)).fillna({a: 0.0 for a in [*ACTIONS, "total"]})
    return table.sort_values("win_shares", ascending=False)
