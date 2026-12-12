import pandas as pd

from src.normalization import metric_column

GAME_KEY = "game_statsbomb_id"
TEAM_KEY = "team_statsbomb_id"
PLAYER_TEAM_KEY = "team_id_statsbomb_api"
SINGLE_PIVOT_FORMATIONS = {433, 4141}

DIMENSIONS: dict[str, dict[str, int]] = {
    "dominant": {"np_xgd": 1, "points_per_game": 1, "field_tilt": 1},
    "possession": {"possession": 1, "time_in_control": 1},
    "build_slowly": {
        "passes_per_possession": 1,
        "avg_team_possession_directness": -1,
        "long_ball_share": -1,
        "pace_towards_goal": -1,
    },
    "pressing": {"counterpressures": 1, "counterpressure_regains": 1, "ppda": -1},
}
DIMENSION_COLUMNS = [f"{dimension}_score" for dimension in DIMENSIONS]
TEAM_GAME_COLUMNS = [
    GAME_KEY,
    TEAM_KEY,
    "season",
    "team_name",
    "team_match_np_xgd",
    "team_match_possession",
    "team_match_time_in_control",
    "team_match_passes",
    "team_match_possessions",
    "team_match_avg_team_possession_directness",
    "team_match_pace_towards_goal",
    "team_match_counterpressures",
    "team_match_counterpressure_regains",
    "team_match_ppda",
]
FEATURE_COLUMNS = [feature for features in DIMENSIONS.values() for feature in features]
ATTACHED_COLUMNS = [*DIMENSION_COLUMNS, "team_x_index", "team_x_rank", "single_pivot_formation_share"]


def game_points(games: pd.DataFrame) -> pd.DataFrame:
    home_points = games["home_score"].gt(games["away_score"]) * 3 + games["home_score"].eq(games["away_score"])
    away_points = games["away_score"].gt(games["home_score"]) * 3 + games["home_score"].eq(games["away_score"])
    home = pd.DataFrame({GAME_KEY: games[GAME_KEY], TEAM_KEY: games["home_team_statsbomb_id"], "points": home_points})
    away = pd.DataFrame({GAME_KEY: games[GAME_KEY], TEAM_KEY: games["away_team_statsbomb_id"], "points": away_points})
    return pd.concat([home, away], ignore_index=True)


def team_match_player_sums(player_games: pd.DataFrame) -> pd.DataFrame:
    columns = [metric_column(name) for name in ["op_f3_passes", "long_balls", "passes"]]
    sums = player_games.groupby([GAME_KEY, PLAYER_TEAM_KEY])[columns].sum()
    sums.index = sums.index.set_names([GAME_KEY, TEAM_KEY])
    sums.columns = ["op_f3_passes", "long_balls", "player_passes"]
    sums["opponent_op_f3_passes"] = sums.groupby(GAME_KEY)["op_f3_passes"].transform("sum") - sums["op_f3_passes"]
    return sums.reset_index()


def dominant_formation(player_games: pd.DataFrame) -> pd.DataFrame:
    formation = player_games.groupby([GAME_KEY, PLAYER_TEAM_KEY])["formation"].agg(lambda values: values.mode().iat[0])
    formation.index = formation.index.set_names([GAME_KEY, TEAM_KEY])
    return formation.rename("match_formation").reset_index()


def team_match_table(
    games: pd.DataFrame, team_games: pd.DataFrame, player_games: pd.DataFrame
) -> pd.DataFrame:
    keys = [GAME_KEY, TEAM_KEY]
    available = team_games.loc[team_games[GAME_KEY].isin(games[GAME_KEY]), TEAM_GAME_COLUMNS]
    return (
        available.merge(game_points(games), on=keys, how="left", validate="one_to_one")
        .merge(team_match_player_sums(player_games), on=keys, how="left", validate="one_to_one")
        .merge(dominant_formation(player_games), on=keys, how="left", validate="one_to_one")
    )


def season_features(matches: pd.DataFrame) -> pd.DataFrame:
    grouped = matches.assign(
        single_pivot_formation=matches["match_formation"].isin(SINGLE_PIVOT_FORMATIONS),
        total_op_f3_passes=matches["op_f3_passes"] + matches["opponent_op_f3_passes"],
    ).groupby(["season", "team_name"])
    sums = grouped[
        ["op_f3_passes", "total_op_f3_passes", "team_match_passes", "team_match_possessions", "long_balls", "player_passes"]
    ].sum()
    means = grouped.agg(
        np_xgd=("team_match_np_xgd", "mean"),
        points_per_game=("points", "mean"),
        possession=("team_match_possession", "mean"),
        time_in_control=("team_match_time_in_control", "mean"),
        avg_team_possession_directness=("team_match_avg_team_possession_directness", "mean"),
        pace_towards_goal=("team_match_pace_towards_goal", "mean"),
        counterpressures=("team_match_counterpressures", "mean"),
        counterpressure_regains=("team_match_counterpressure_regains", "mean"),
        ppda=("team_match_ppda", "mean"),
        single_pivot_formation_share=("single_pivot_formation", "mean"),
        matches=("game_statsbomb_id", "nunique"),
    )
    derived = pd.DataFrame(
        {
            "field_tilt": sums["op_f3_passes"] / sums["total_op_f3_passes"],
            "passes_per_possession": sums["team_match_passes"] / sums["team_match_possessions"],
            "long_ball_share": sums["long_balls"] / sums["player_passes"],
        }
    )
    return pd.concat([means, derived], axis=1).reset_index()


def zscore_within_season(features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    grouped = features.groupby("season")[columns]
    return (features[columns] - grouped.transform("mean")) / grouped.transform(lambda values: values.std(ddof=0))


def dimension_scores(features: pd.DataFrame) -> pd.DataFrame:
    z_scores = zscore_within_season(features, FEATURE_COLUMNS)
    scores = {
        f"{dimension}_score": pd.concat([z_scores[feature] * sign for feature, sign in signs.items()], axis=1).mean(
            axis=1
        )
        for dimension, signs in DIMENSIONS.items()
    }
    return pd.DataFrame(scores)


def build_team_style(games: pd.DataFrame, team_games: pd.DataFrame, player_games: pd.DataFrame) -> pd.DataFrame:
    features = season_features(team_match_table(games, team_games, player_games))
    scores = dimension_scores(features)
    table = pd.concat([features, scores], axis=1)
    table["team_x_index"] = table[DIMENSION_COLUMNS].mean(axis=1)
    table["team_x_rank"] = table.groupby("season")["team_x_index"].rank(ascending=False, method="min").astype(int)
    ordered = ["season", "team_name", "matches", *FEATURE_COLUMNS, *DIMENSION_COLUMNS, "team_x_index", "team_x_rank"]
    return table[[*ordered, "single_pivot_formation_share"]]


def attach_team_style(player_aggregates: pd.DataFrame, team_style: pd.DataFrame) -> pd.DataFrame:
    style = team_style[["season", "team_name", *ATTACHED_COLUMNS]].rename(columns={"team_name": "main_team"})
    return player_aggregates.merge(style, on=["season", "main_team"], how="left", validate="many_to_one")
