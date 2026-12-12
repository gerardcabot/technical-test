import numpy as np
import pandas as pd

from src.worldcup.minutes import SHOOTOUT_PERIOD, MatchTimeline
from src.worldcup.reliability import HALF_A_PERIODS

SHARE_METRICS = ("passes_attempted", "passes_completed", "pressures", "losses")


def on_pitch_shares(credits: pd.DataFrame, timelines: dict[int, MatchTimeline]) -> pd.DataFrame:
    played = credits[(credits.period < SHOOTOUT_PERIOD) & credits.metric.isin(SHARE_METRICS)]
    played = played.assign(half=np.where(played.period.isin(HALF_A_PERIODS), "A", "B"))
    rows: list[dict] = []
    for match_id, timeline in timelines.items():
        match_credits = played[played.match_id == match_id]
        team_of = {i.player_id: i.team for i in timeline.intervals}
        teams = match_credits.player_id.map(team_of)
        seconds = match_credits.seconds.to_numpy()
        players = sorted({i.player_id for i in timeline.intervals})
        for player_id in players:
            on_pitch = np.zeros(len(match_credits), dtype=bool)
            for interval in (i for i in timeline.intervals if i.player_id == player_id):
                on_pitch |= (seconds >= interval.start) & (seconds <= interval.end)
            team_rows = match_credits[on_pitch & (teams == team_of[player_id]).to_numpy()]
            own = match_credits[match_credits.player_id == player_id]
            numerator = own.groupby(["metric", "half"]).value.sum()
            denominator = team_rows.groupby(["metric", "half"]).value.sum()
            for metric in SHARE_METRICS:
                for half in ("A", "B"):
                    rows.append(
                        {
                            "match_id": match_id,
                            "player_id": player_id,
                            "metric": metric,
                            "half": half,
                            "player": float(numerator.get((metric, half), 0.0)),
                            "team": float(denominator.get((metric, half), 0.0)),
                        }
                    )
    return pd.DataFrame(rows)
