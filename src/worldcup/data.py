import json
from functools import cache
from pathlib import Path

import numpy as np

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
WORLDCUP_DIR = RAW_DIR / "worldcup_2022"
XT_GRID_PATH = RAW_DIR / "xt" / "open_xt_12x8_v1.json"
COMPETITION_ID = 43
SEASON_ID = 106

STAGE_ORDER = {
    "Group Stage": 0,
    "Round of 16": 1,
    "Quarter-finals": 2,
    "Semi-finals": 3,
    "3rd Place Final": 3,
    "Final": 4,
}
STAGE_NAME = {0: "Group Stage", 1: "Round of 16", 2: "Quarter-finals", 3: "Semi-finals", 4: "Final"}


@cache
def load_matches() -> list[dict]:
    path = WORLDCUP_DIR / "matches" / str(COMPETITION_ID) / f"{SEASON_ID}.json"
    return json.loads(path.read_text())


def match_ids() -> list[int]:
    return sorted(m["match_id"] for m in load_matches())


def load_events(match_id: int) -> list[dict]:
    return json.loads((WORLDCUP_DIR / "events" / f"{match_id}.json").read_text())


def load_lineups(match_id: int) -> list[dict]:
    return json.loads((WORLDCUP_DIR / "lineups" / f"{match_id}.json").read_text())


@cache
def load_xt_grid() -> np.ndarray:
    return np.array(json.loads(XT_GRID_PATH.read_text()))


def team_stage_reached() -> dict[str, int]:
    reached: dict[str, int] = {}
    for match in load_matches():
        stage = STAGE_ORDER[match["competition_stage"]["name"]]
        for side in ("home_team", "away_team"):
            team = match[side][f"{side}_name"]
            reached[team] = max(reached.get(team, 0), stage)
    return reached
