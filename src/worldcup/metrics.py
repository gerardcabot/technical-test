from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.worldcup.data import STAGE_NAME, load_events, load_lineups, load_matches, team_stage_reached
from src.worldcup.minutes import SHOOTOUT_PERIOD, MatchTimeline
from src.worldcup.xt import xt_added

SET_PIECES = {"Throw-in", "Free Kick", "Goal Kick", "Corner", "Kick Off"}
ON_BALL = {"Pass", "Ball Receipt*", "Carry", "Dribble", "Shot"}
SAVE_TYPES = {"Shot Saved", "Penalty Saved", "Shot Saved to Post", "Shot Saved Off Target", "Save"}
WON_OUTCOMES = {"Won", "Success In Play", "Success Out"}
LOSS_TYPES = {"Miscontrol", "Dispossessed"}
AERIAL_KEYS = ("pass", "shot", "clearance", "miscontrol")
FINAL_THIRD_X = 80
HALFWAY_X = 60


@dataclass(frozen=True)
class Credit:
    match_id: int
    player_id: int
    period: int
    parity: int
    seconds: float
    metric: str
    value: float


CreditCallback = Callable[[dict, int, str, float], None]


def distance_to_goal_m(location: list[float]) -> float:
    return float(np.hypot((120 - location[0]) * 105 / 120, (40 - location[1]) * 68 / 80))


def is_progressive(start: list[float], end: list[float]) -> bool:
    gain = distance_to_goal_m(start) - distance_to_goal_m(end)
    start_own_half, end_own_half = start[0] < HALFWAY_X, end[0] < HALFWAY_X
    if start_own_half and end_own_half:
        return gain >= 30
    if start_own_half != end_own_half:
        return gain >= 15
    return gain >= 10


def in_box(location: list[float]) -> bool:
    return location[0] >= 102 and 18 <= location[1] <= 62


def enters_final_third(start: list[float], end: list[float]) -> bool:
    return start[0] < FINAL_THIRD_X <= end[0]


def enters_box(start: list[float], end: list[float]) -> bool:
    return in_box(end) and not in_box(start)


def possession_parity(events: list[dict]) -> dict[int, int]:
    order: dict[int, int] = {}
    per_team = Counter()
    for event in events:
        possession = event["possession"]
        if possession not in order:
            team = event["possession_team"]["name"]
            order[possession] = per_team[team] % 2
            per_team[team] += 1
    return order


def match_credits(events: list[dict], timeline: MatchTimeline) -> list[Credit]:
    by_id = {e["id"]: e for e in events}
    parity = possession_parity(events)
    credits: list[Credit] = []

    def credit(event: dict, player_id: int, metric: str, value: float = 1.0) -> None:
        seconds = timeline.game_seconds(event) if event["period"] < SHOOTOUT_PERIOD else timeline.total_seconds
        credits.append(
            Credit(timeline.match_id, player_id, event["period"], parity[event["possession"]], seconds, metric, value)
        )

    keeper_of_shot: dict[str, int] = {}
    for event in events:
        if event["type"]["name"] != "Goal Keeper":
            continue
        for related in event.get("related_events", []):
            if related in by_id and by_id[related]["type"]["name"] == "Shot":
                keeper_of_shot[related] = event["player"]["id"]
        if event["period"] < SHOOTOUT_PERIOD and event["goalkeeper"]["type"]["name"] in SAVE_TYPES:
            credit(event, event["player"]["id"], "saves")

    teams = list({e["team"]["name"] for e in events if e["type"]["name"] == "Starting XI"})
    for shot in (e for e in events if e["type"]["name"] == "Shot"):
        credits_for_shot(shot, teams, by_id, keeper_of_shot, timeline, credit)

    for event in events:
        if event["type"]["name"] == "Own Goal Against" and event["period"] < SHOOTOUT_PERIOD:
            credit(event, event["player"]["id"], "own_goals")
            keeper = timeline.goalkeeper_at_event.get(event["id"], {}).get(event["team"]["name"])
            if keeper is not None:
                credit(event, keeper, "gk_own_goals_conceded")

    credit_possession_chains(events, credit)
    for event in events:
        if event["period"] < SHOOTOUT_PERIOD and "player" in event:
            credit_action(event, credit)
    return credits


def credits_for_shot(
    shot: dict,
    teams: list[str],
    by_id: dict[str, dict],
    keeper_of_shot: dict[str, int],
    timeline: MatchTimeline,
    credit: CreditCallback,
) -> None:
    details = shot["shot"]
    shooter = shot["player"]["id"]
    xg = details["statsbomb_xg"]
    goal = details["outcome"]["name"] == "Goal"
    if shot["period"] == SHOOTOUT_PERIOD:
        outcome = details["outcome"]["name"]
        credit(shot, shooter, "so_taken")
        credit(shot, shooter, "so_scored", float(goal))
        saved = outcome.startswith("Saved")
        credit(shot, shooter, "so_saved", float(saved))
        credit(shot, shooter, "so_missed", float(not goal and not saved))
        keeper = keeper_of_shot.get(shot["id"])
        if keeper is not None:
            credit(shot, keeper, "gk_so_faced")
            credit(shot, keeper, "gk_so_saved", float(saved))
            credit(shot, keeper, "gk_so_conceded", float(goal))
        return
    opponent = next(t for t in teams if t != shot["team"]["name"])
    keeper = timeline.goalkeeper_at_event.get(shot["id"], {}).get(opponent)
    prefix = "pen" if details["type"]["name"] == "Penalty" else "np"
    credit(shot, shooter, f"{prefix}_shots")
    credit(shot, shooter, f"{prefix}_xg", xg)
    credit(shot, shooter, f"{prefix}_goals", float(goal))
    credit(shot, shooter, "goals", float(goal))
    if keeper is not None:
        credit(shot, keeper, f"gk_{prefix}_shots_faced")
        credit(shot, keeper, f"gk_{prefix}_xg_faced", xg)
        credit(shot, keeper, f"gk_{prefix}_goals_conceded", float(goal))
    if prefix == "np" and details.get("key_pass_id") in by_id:
        passer = by_id[details["key_pass_id"]]["player"]["id"]
        credit(shot, passer, "xa", xg)
        credit(shot, passer, "key_passes")


def credit_possession_chains(events: list[dict], credit: CreditCallback) -> None:
    by_possession: dict[int, list[dict]] = defaultdict(list)
    for event in events:
        if event["period"] < SHOOTOUT_PERIOD:
            by_possession[event["possession"]].append(event)
    for chain in by_possession.values():
        team = chain[0]["possession_team"]["name"]
        on_ball = [e for e in chain if e["type"]["name"] in ON_BALL and e["team"]["name"] == team and "player" in e]
        for index, shot in enumerate(on_ball):
            if shot["type"]["name"] != "Shot" or shot["shot"]["type"]["name"] == "Penalty":
                continue
            xg = shot["shot"]["statsbomb_xg"]
            sequence = on_ball[: index + 1]
            for player_id in {e["player"]["id"] for e in sequence}:
                credit(shot, player_id, "xg_chain", xg)
            excluded = final_actions(sequence, shot["shot"].get("key_pass_id"))
            for player_id in {e["player"]["id"] for i, e in enumerate(sequence) if i not in excluded}:
                credit(shot, player_id, "xg_buildup", xg)


def final_actions(sequence: list[dict], key_pass_id: str | None) -> set[int]:
    excluded: set[int] = set()
    position = len(sequence) - 1
    shooter = sequence[position]["player"]["id"]
    while position >= 0 and sequence[position]["player"]["id"] == shooter:
        excluded.add(position)
        position -= 1
    if position >= 0 and sequence[position]["id"] == key_pass_id:
        passer = sequence[position]["player"]["id"]
        while position >= 0 and sequence[position]["player"]["id"] == passer:
            excluded.add(position)
            position -= 1
    return excluded


def credit_action(event: dict, credit: CreditCallback) -> None:
    kind = event["type"]["name"]
    player_id = event["player"]["id"]
    if any((event.get(key) or {}).get("aerial_won") for key in AERIAL_KEYS):
        credit(event, player_id, "aerials_won")
    if kind in ON_BALL:
        credit(event, player_id, "touches")
    if kind == "Pass":
        credit_pass(event, player_id, credit)
    elif kind == "Carry":
        start, end = event["location"], event["carry"]["end_location"]
        gain = xt_added(start, end)
        credit(event, player_id, "xt_carry", gain)
        credit(event, player_id, "xt_open", gain)
        if is_progressive(start, end):
            credit(event, player_id, "prog_carries")
        if enters_final_third(start, end):
            credit(event, player_id, "carries_final_third")
        if enters_box(start, end):
            credit(event, player_id, "carries_into_box")
    elif kind == "Pressure":
        credit(event, player_id, "pressures")
        if event.get("counterpress"):
            credit(event, player_id, "counterpressures")
    elif kind == "Ball Recovery":
        if not event.get("ball_recovery", {}).get("recovery_failure", False):
            credit(event, player_id, "ball_recoveries")
    elif kind == "Interception":
        credit(event, player_id, "interceptions")
        if event["interception"]["outcome"]["name"] in WON_OUTCOMES:
            credit(event, player_id, "interceptions_won")
    elif kind == "Duel" and event["duel"]["type"]["name"] == "Tackle":
        credit(event, player_id, "tackles")
        if event["duel"].get("outcome", {}).get("name") in WON_OUTCOMES:
            credit(event, player_id, "tackles_won")
    elif kind == "Duel" and event["duel"]["type"]["name"] == "Aerial Lost":
        credit(event, player_id, "aerials_lost")
    elif kind in LOSS_TYPES:
        credit(event, player_id, "losses")
    elif kind == "Dribbled Past":
        credit(event, player_id, "dribbled_past")
    elif kind == "Block":
        credit(event, player_id, "blocks")
    elif kind == "Clearance":
        credit(event, player_id, "clearances")
    elif kind == "Dribble":
        credit(event, player_id, "dribbles_attempted")
        if event["dribble"]["outcome"]["name"] == "Complete":
            credit(event, player_id, "dribbles_completed")


def credit_pass(event: dict, player_id: int, credit: CreditCallback) -> None:
    details = event["pass"]
    complete = "outcome" not in details
    set_piece = details.get("type", {}).get("name", "Open") in SET_PIECES
    start, end = event["location"], details["end_location"]
    if details.get("goal_assist"):
        credit(event, player_id, "assists")
    if not set_piece:
        credit(event, player_id, "passes_attempted")
        if event.get("under_pressure"):
            credit(event, player_id, "pressured_passes_attempted")
            if complete:
                credit(event, player_id, "pressured_passes_completed")
    if not complete:
        return
    gain = xt_added(start, end)
    if set_piece:
        credit(event, player_id, "xt_setpiece_pass", gain)
        return
    credit(event, player_id, "passes_completed")
    credit(event, player_id, "xt_pass", gain)
    credit(event, player_id, "xt_open", gain)
    if is_progressive(start, end):
        credit(event, player_id, "prog_passes")
    if enters_final_third(start, end):
        credit(event, player_id, "passes_final_third")
    if enters_box(start, end):
        credit(event, player_id, "passes_into_box")


def clock_seconds(clock: str) -> int:
    minutes, seconds = clock.split(":")
    return int(minutes) * 60 + int(seconds)


def main_positions(timelines: dict[int, MatchTimeline]) -> pd.DataFrame:
    lineup_seconds: dict[int, Counter] = defaultdict(Counter)
    event_counts: dict[int, Counter] = defaultdict(Counter)
    for match_id in timelines:
        events = load_events(match_id)
        for event in events:
            if "player" in event and "position" in event:
                event_counts[event["player"]["id"]][event["position"]["name"]] += 1
        last_period = max(timelines[match_id].period_lengths)
        end_clock = max(
            e["minute"] * 60 + e["second"]
            for e in events
            if e["type"]["name"] == "Half End" and e["period"] == last_period
        )
        for team in load_lineups(match_id):
            for player in team["lineup"]:
                for spell in player["positions"]:
                    start = clock_seconds(spell["from"])
                    end = clock_seconds(spell["to"]) if spell["to"] else end_clock
                    if spell["to_period"] is not None and spell["to_period"] >= SHOOTOUT_PERIOD:
                        end = end_clock
                    if end > start:
                        lineup_seconds[player["player_id"]][spell["position"]] += end - start
    rows = []
    for player_id in set(lineup_seconds) | set(event_counts):
        from_lineup = lineup_seconds[player_id].most_common(1)[0][0] if lineup_seconds[player_id] else None
        from_events = event_counts[player_id].most_common(1)[0][0] if event_counts[player_id] else None
        rows.append({"player_id": player_id, "position": from_lineup or from_events})
    return pd.DataFrame(rows)


def player_names() -> dict[int, str]:
    names: dict[int, str] = {}
    for match in load_matches():
        for team in load_lineups(match["match_id"]):
            for player in team["lineup"]:
                names[player["player_id"]] = player["player_name"]
    return names


def credits_frame(timelines: dict[int, MatchTimeline]) -> pd.DataFrame:
    rows = [c for match_id, t in timelines.items() for c in match_credits(load_events(match_id), t)]
    return pd.DataFrame([c.__dict__ for c in rows])


def add_per90(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    minutes = frame["minutes"].where(frame["minutes"] > 0)
    per90 = pd.DataFrame({f"{m}_p90": frame[m] / minutes * 90 for m in metrics}, index=frame.index)
    return pd.concat([frame, per90], axis=1)


def player_match_table(credits: pd.DataFrame, minutes: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    wide = credits.groupby(["match_id", "player_id", "metric"]).value.sum().unstack(fill_value=0.0).reset_index()
    metrics = [c for c in wide.columns if c not in ("match_id", "player_id")]
    table = minutes.merge(wide, on=["match_id", "player_id"], how="outer")
    table[metrics] = table[metrics].fillna(0.0)
    table["minutes"] = table["minutes"].fillna(0.0)
    table["team"] = table["team"].fillna("")
    stage_of_match = {m["match_id"]: m["competition_stage"]["name"] for m in load_matches()}
    reached = team_stage_reached()
    table["player"] = table.player_id.map(player_names())
    table["position"] = table.player_id.map(positions.set_index("player_id").position)
    table["stage"] = table.match_id.map(stage_of_match)
    table["stage_reached"] = table.team.map(lambda t: STAGE_NAME.get(reached.get(t, -1), ""))
    return add_per90(table, metrics)


def player_tournament_table(player_match: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in player_match.columns if f"{c}_p90" in player_match.columns]
    named_team = player_match[player_match.team != ""].groupby("player_id").team.first()
    table = player_match.groupby("player_id").agg(
        player=("player", "first"),
        position=("position", "first"),
        minutes=("minutes", "sum"),
        matches=("minutes", lambda s: int((s > 0).sum())),
        starts=("started", lambda s: int(s.fillna(False).astype(bool).sum())),
        **{m: (m, "sum") for m in metrics},
    ).reset_index()
    table.insert(2, "team", table.player_id.map(named_team).fillna(""))
    reached = team_stage_reached()
    table.insert(4, "stage_reached", table.team.map(lambda t: STAGE_NAME.get(reached.get(t, -1), "")))
    return add_per90(table, metrics)
