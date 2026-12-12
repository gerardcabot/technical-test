from dataclasses import dataclass, field

import pandas as pd

from src.worldcup.data import load_events, match_ids

SHOOTOUT_PERIOD = 5
SENDING_OFF_CARDS = {"Red Card", "Second Yellow"}


@dataclass
class OnPitchInterval:
    player_id: int
    team: str
    start: float
    end: float


@dataclass
class MatchTimeline:
    match_id: int
    period_lengths: dict[int, float]
    period_offsets: dict[int, float]
    intervals: list[OnPitchInterval] = field(default_factory=list)
    starters: set[int] = field(default_factory=set)
    goalkeeper_at_event: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def total_seconds(self) -> float:
        return sum(self.period_lengths.values())

    def game_seconds(self, event: dict) -> float:
        return self.period_offsets[event["period"]] + timestamp_seconds(event["timestamp"])


def timestamp_seconds(timestamp: str) -> float:
    hours, minutes, seconds = timestamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def sending_off_card(event: dict) -> bool:
    card = (event.get("foul_committed") or {}).get("card") or (event.get("bad_behaviour") or {}).get("card")
    return card is not None and card["name"] in SENDING_OFF_CARDS


def build_timeline(match_id: int, events: list[dict]) -> MatchTimeline:
    lengths = {
        e["period"]: timestamp_seconds(e["timestamp"])
        for e in events
        if e["type"]["name"] == "Half End" and e["period"] < SHOOTOUT_PERIOD
    }
    offsets: dict[int, float] = {}
    elapsed = 0.0
    for period in sorted(lengths):
        offsets[period] = elapsed
        elapsed += lengths[period]
    timeline = MatchTimeline(match_id=match_id, period_lengths=lengths, period_offsets=offsets)

    on_since: dict[int, float] = {}
    team_of: dict[int, str] = {}
    goalkeeper: dict[str, int] = {}

    def take_off(player_id: int, at: float) -> None:
        if player_id in on_since:
            start = on_since.pop(player_id)
            timeline.intervals.append(OnPitchInterval(player_id, team_of[player_id], start, at))

    for event in events:
        if event["period"] == SHOOTOUT_PERIOD:
            continue
        kind = event["type"]["name"]
        team = event["team"]["name"]
        if kind == "Starting XI":
            for slot in event["tactics"]["lineup"]:
                player_id = slot["player"]["id"]
                on_since[player_id] = 0.0
                team_of[player_id] = team
                timeline.starters.add(player_id)
                if slot["position"]["name"] == "Goalkeeper":
                    goalkeeper[team] = player_id
        elif kind == "Tactical Shift":
            for slot in event["tactics"]["lineup"]:
                if slot["position"]["name"] == "Goalkeeper":
                    goalkeeper[team] = slot["player"]["id"]
        elif kind == "Substitution":
            leaving = event["player"]["id"]
            entering = event["substitution"]["replacement"]["id"]
            take_off(leaving, timeline.game_seconds(event))
            on_since[entering] = timeline.game_seconds(event)
            team_of[entering] = team
            if goalkeeper.get(team) == leaving:
                goalkeeper[team] = entering
        elif kind == "Player Off":
            take_off(event["player"]["id"], timeline.game_seconds(event))
        elif kind == "Player On" and event["player"]["id"] not in on_since:
            on_since[event["player"]["id"]] = timeline.game_seconds(event)
        if sending_off_card(event):
            take_off(event["player"]["id"], timeline.game_seconds(event))
        timeline.goalkeeper_at_event[event["id"]] = dict(goalkeeper)

    for player_id in list(on_since):
        take_off(player_id, timeline.total_seconds)
    return timeline


def interval_seconds_by_period(timeline: MatchTimeline, interval: OnPitchInterval) -> dict[int, float]:
    seconds: dict[int, float] = {}
    for period, length in timeline.period_lengths.items():
        low = timeline.period_offsets[period]
        overlap = min(interval.end, low + length) - max(interval.start, low)
        if overlap > 0:
            seconds[period] = overlap
    return seconds


def player_minutes(timeline: MatchTimeline) -> pd.DataFrame:
    rows: dict[int, dict] = {}
    for interval in timeline.intervals:
        row = rows.setdefault(
            interval.player_id,
            {
                "match_id": timeline.match_id,
                "player_id": interval.player_id,
                "team": interval.team,
                "started": interval.player_id in timeline.starters,
                **{f"min_p{p}": 0.0 for p in (1, 2, 3, 4)},
            },
        )
        for period, seconds in interval_seconds_by_period(timeline, interval).items():
            row[f"min_p{period}"] += seconds / 60
    frame = pd.DataFrame(rows.values())
    frame["minutes"] = frame[[f"min_p{p}" for p in (1, 2, 3, 4)]].sum(axis=1)
    return frame


def all_timelines() -> dict[int, MatchTimeline]:
    return {match_id: build_timeline(match_id, load_events(match_id)) for match_id in match_ids()}


def all_player_minutes(timelines: dict[int, MatchTimeline]) -> pd.DataFrame:
    return pd.concat([player_minutes(t) for t in timelines.values()], ignore_index=True)
