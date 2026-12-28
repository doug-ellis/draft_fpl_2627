"""Check forecasts against past seasons: python transfer/backtest.py

Holds out each season in turn, trains on the other two, and forecasts every gameweek from 9
to 38 using only earlier matches (plus the transfers made before that week's deadline, where
the model uses them). evaluate_model.py splits rows at random instead, which mixes weeks of
the same season into training and testing.
"""
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import pandas as pd
from sklearn.linear_model import ElasticNet

import two_speed
import wrangle_data_funcs as wrangle
from modelling_funcs import create_model, predict_scores
from predict_gw_scores import (
    TRANSFER_FEATURES,
    attach_target_week,
    fit_light_model,
    get_features,
    get_training_df,
    predict_two_speed,
    take_snapshot,
)

YEARS = [24, 25, 26]
GWS = range(9, 39)
ALPHA = 0.6
MIN_MINUTES = 30  # a week, on average over the previous five gameweeks

# name -> (which fitted model, fixture weight or None if the opponent is in the model)
MODELS = {
    "Single, full fixture adjustment": ("single", 1.0),
    "Single, half the adjustment": ("single", 0.5),
    "Single, half the adjustment, transfers": ("single with transfers", 0.5),
    "Two-speed": ("two-speed", None),
    "Two-speed, transfers": ("two-speed with transfers", None),
}

# Several functions load the same season, which means 38 downloads each time.
load_season = lru_cache(maxsize=None)(wrangle.import_data_from_vastaav)
wrangle.import_data_from_vastaav = lambda year, n_gws: load_season(year, n_gws).copy()


def get_fixture_rounds(season_df, gw, team_names):
    """The gameweek's fixtures as a list of {team: (opponent, 1 if at home else 0)}. There is more than one if a team
    plays twice, because a dict only holds one match per team."""
    week_df = season_df[season_df["gw"] == gw].sort_values("kickoff_time")
    was_home = wrangle.get_was_home_bool(week_df)
    rounds = []
    for fixture in week_df["fixture"].unique():
        rows = week_df["fixture"] == fixture
        # Named from the opponent on each side: the team column can be wrong for players who moved.
        away = team_names[week_df.loc[rows & was_home, "opponent_team"].iloc[0]]
        home = team_names[week_df.loc[rows & ~was_home, "opponent_team"].iloc[0]]
        fixtures = next((r for r in rounds if home not in r and away not in r), None)
        if fixtures is None:
            fixtures = {}
            rounds.append(fixtures)
        fixtures.update({home: (away, 1), away: (home, 0)})
    return rounds


def select_regulars(season_df, gw):
    minutes = season_df[season_df["gw"].between(gw - 5, gw - 1)].groupby("full_name")["minutes"].sum() / 5
    return minutes[minutes >= MIN_MINUTES].index


def forecast_season(year, training_df, two_speed_training_df):
    """One row per regular player and gameweek: the actual points and each model's forecast."""
    season_df = wrangle.get_gw_df(38, year)
    form_df = wrangle.get_ewma_df(year, 38, ALPHA)
    points_scored, points_conceded = wrangle.get_rolled_fpl_points(season_df, year)
    team_names = wrangle.get_teamcodes(year)
    features = get_features()
    fitted = {
        "single": (features, *create_model(training_df, features, ElasticNet, test=False)[::2]),
        "single with transfers": fit_light_model(training_df, features + TRANSFER_FEATURES, "elasticnet"),
        "two-speed": fit_light_model(two_speed_training_df, two_speed.FEATURES, "elasticnet"),
        "two-speed with transfers": fit_light_model(
            two_speed_training_df, two_speed.FEATURES + TRANSFER_FEATURES, "elasticnet"),
    }
    player_form_df = two_speed.get_player_form(season_df[~two_speed.missed_through_ban(season_df)])
    team_strengths_df = two_speed.get_team_strengths(season_df, team_names)

    weeks = []
    for gw in GWS:
        snapshot, team_form = take_snapshot(form_df.drop(columns=["ewma_team_goals_nw_opponent", "ewma_team_points_nw_opponent"]), gw)
        transfers = form_df[form_df["gw"] == gw].drop_duplicates("full_name").set_index("full_name")
        for feature in TRANSFER_FEATURES:
            snapshot[feature] = snapshot["full_name"].map(transfers[f"{feature}_gw"]).fillna(0)
        player_form, team_strengths = two_speed.take_snapshot(player_form_df, team_strengths_df, gw)
        matches = []
        for venues in get_fixture_rounds(season_df, gw, team_names):
            fixtures = {team: opponent for team, (opponent, _) in venues.items()}
            home_by_team = {team: home for team, (_, home) in venues.items()}
            match_df = attach_target_week(snapshot, team_form, gw, year, fixtures).dropna(subset=features)
            difficulty = wrangle.get_fixture_diff_index(wrangle.attach_target_week_points_by_team(
                points_scored[points_scored["gw"] == gw - 1], points_conceded[points_conceded["gw"] == gw - 1],
                gw, year, fixtures))
            two_speed_df = two_speed.attach_features(match_df, player_form, team_strengths, home_by_team)
            for name, (model, weight) in MODELS.items():
                if weight is None:
                    pred_df = predict_two_speed(two_speed_df, team_strengths, fitted[model])
                else:
                    pred_df = wrangle.integrate_fixture_diff_index(
                        predict_scores(match_df.copy(), *fitted[model]), difficulty, weight)
                # Blank if the opponent had no match last week. The web app does the same.
                match_df[name] = pred_df["predicted_points_adj"].fillna(pred_df["predicted_points"]).values
            matches.append(match_df[["full_name", "position", *MODELS]])
        # Forecasts and points are both totals over a double gameweek.
        week_df = pd.concat(matches).groupby(["full_name", "position"], as_index=False).sum()
        actual = season_df[season_df["gw"] == gw].groupby("full_name")["total_points"].sum()
        week_df = week_df[week_df["full_name"].isin(select_regulars(season_df, gw))]
        weeks.append(week_df.assign(year=year, gw=gw, actual=week_df["full_name"].map(actual)).dropna(subset=["actual"]))
    return pd.concat(weeks, ignore_index=True)


def score(results_df):
    """RMSE per gameweek, and rank correlation per gameweek and position, each averaged."""
    rows = {}
    for name in MODELS:
        squared_error = (results_df[name] - results_df["actual"]) ** 2
        rmse = squared_error.groupby([results_df["year"], results_df["gw"]]).mean() ** 0.5
        rank = pd.Series([group[name].corr(group["actual"], method="spearman")
                          for _, group in results_df.groupby(["year", "gw", "position"])])
        rows[name] = {"RMSE (lower is better)": rmse.mean(), "Rank correlation (higher is better)": rank.mean()}
    return pd.DataFrame(rows).T


def main():
    # From the average points scored, which the multiplier does not use, if few teams play twice.
    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
    with ThreadPoolExecutor(len(YEARS)) as pool:
        list(pool.map(lambda year: load_season(year, 38), YEARS))
    training_df = get_training_df(YEARS, 38, "ewma", ALPHA)
    two_speed_training_df = two_speed.get_training_df(YEARS, 38)
    others = lambda df, year: df[df["year"] != year + 2000]
    results = [forecast_season(year, others(training_df, year), others(two_speed_training_df, year)) for year in YEARS]
    results_df = pd.concat(results, ignore_index=True)
    print(f"{len(results_df):,} forecasts, GW{GWS[0]}-{GWS[-1]} of {len(YEARS)} seasons.\n")
    print(score(results_df).round(3).to_string())
    for year, season_df in results_df.groupby("year"):
        print(f"\n20{year - 1}-{year}\n{score(season_df).round(3).to_string()}")


if __name__ == "__main__":
    main()
