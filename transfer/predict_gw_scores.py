import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from xgboost import XGBRegressor
from urllib3.util.retry import Retry

import two_speed
from modelling_funcs import compute_feature_contributions, create_model, predict_scores
from wrangle_data_funcs import (
    attach_target_week_points_by_team,
    build_fpl_points_snapshot,
    clean_name,
    combine_names,
    get_ewma_df,
    get_fixture_dict,
    get_fixture_diff_index,
    get_fixture_venues,
    get_form_without_absences,
    get_fpl_points_by_team,
    get_gw_df,
    get_live_fixture_rounds,
    get_rolling_df,
    get_teamcodes,
    get_transfer_features,
    integrate_fixture_diff_index,
    lag_data_for_training,
)

CLASSIC_BOOTSTRAP_URL = 'https://fantasy.premierleague.com/api/bootstrap-static/'
TRANSFER_FEATURES = ['sell', 'buy']
# Settings for the two-speed model, and for any first-week model with the transfer features.
# Models not listed keep their defaults.
LIGHT_MODEL_PARAMS = {'elasticnet': {'alpha': 0.02, 'l1_ratio': 0.5}}

def get_training_df(training_years, n_gws, avg_type, alpha=0.3, rolling_gws=4):
    training_dfs = []
    for year in training_years:
        if avg_type=='ewma':
            gw_df = get_ewma_df(year, n_gws, alpha)
        elif avg_type=='rolling':
            gw_df = get_rolling_df(year, n_gws, rolling_gws)
        training_df = lag_data_for_training(gw_df).dropna(subset=['total_points_nw'])
        non_zero_players = training_df.groupby('full_name').sum().query('total_points_nw>0').index
        training_df_f = training_df.query('gw>10 and full_name in @non_zero_players')
        training_dfs.append(training_df_f.assign(year=year+2000))
    training_df_f = pd.concat(training_dfs, ignore_index=True)
    return training_df_f

def build_prediction_snapshot(year, anchor_gw, avg_type, alpha=0.3, rolling_gws=4, skip_absences=False):
    """Player/team 'current form' snapshot, anchored to real played data as of
    anchor_gw-1. Expensive (fetches/derives EWMA or rolling features) -- build once
    and reuse across every target week in a forecast horizon via attach_target_week,
    since it doesn't depend on which future week is being forecast (no real data
    exists yet for future weeks to re-derive form from).

    skip_absences (EWMA only) leaves long absences out of each player's own form. His club
    and all team figures still use every match."""
    if avg_type=='ewma':
        full_df = get_ewma_df(year, anchor_gw-1, alpha).drop(['ewma_team_goals_nw_opponent', 'ewma_team_points_nw_opponent'], axis=1)
    elif avg_type=='rolling':
        full_df = get_rolling_df(year, anchor_gw-1, rolling_gws).drop(['ewma_team_goals_nw_opponent', 'ewma_team_points_nw_opponent'], axis=1)

    prediction_snapshot, opp_team_df = take_snapshot(full_df, anchor_gw)
    if skip_absences:
        form_df = get_form_without_absences(get_gw_df(anchor_gw-1, year), alpha)
        for col in form_df:
            prediction_snapshot[col] = prediction_snapshot['full_name'].map(form_df[col])
    return prediction_snapshot, opp_team_df

def take_snapshot(full_df, anchor_gw):
    """Each player's and each team's latest row before anchor_gw."""
    # Last week's transfers say nothing about the week being forecast.
    full_df = full_df.query(f'gw<={anchor_gw-1}').drop(columns=['sell_gw', 'buy_gw'])

    # Teams can blank in anchor_gw-1; keep each player's latest available snapshot up to anchor_gw-1.
    prediction_snapshot = (
        full_df
        .sort_values(['full_name', 'gw'])
        .groupby('full_name', as_index=False)
        .tail(1)
        .copy()
    )

    # Each team's own latest team-level snapshot, independent of which player it's read off of
    # (players on the same team can have different "latest available" gws after the tail(1) above).
    opp_team_df = (
        full_df[['team', 'gw', 'ewma_team_goals', 'ewma_team_points']]
        .sort_values(['team', 'gw'])
        .groupby('team', as_index=False)
        .tail(1)
        .drop(columns='gw')
    )
    return prediction_snapshot, opp_team_df

def attach_target_week(prediction_snapshot, opp_team_df, target_gw, year, fixture_dict=None):
    """Cheap per-week step: attaches target_gw's fixture/opponent onto the fixed
    anchor snapshot (the FPL API already knows the full season's schedule in advance).
    Pass fixture_dict for a past season, which the API no longer has."""
    prediction_df = prediction_snapshot.copy()
    if fixture_dict is None:
        fixture_dict = get_fixture_dict(target_gw, year)
    prediction_df['team_name_nw_opponent'] = prediction_df['team'].map(fixture_dict)
    prediction_df = prediction_df.merge(opp_team_df, left_on='team_name_nw_opponent', right_on='team', suffixes=('', '_nw_opponent'))
    return prediction_df

def get_prediction_df(year, gw, avg_type, alpha=0.3, rolling_gws=4):
    """Backward-compatible single-week wrapper."""
    prediction_snapshot, opp_team_df = build_prediction_snapshot(year, gw, avg_type, alpha, rolling_gws)
    return attach_target_week(prediction_snapshot, opp_team_df, gw, year)

def test_model(training_df_f, features, model_func, **kwargs):
    _, metrics_dict, _ = create_model(training_df_f, features, model_func, test=True, **kwargs)
    rmse_dict = {pos: (m['rmse'] if m else None) for pos, m in metrics_dict.items()}
    print(rmse_dict)
    return rmse_dict

def train_full_model(training_df, features, prediction_df, model_func):
    model_dict, _, scaler_dict = create_model(training_df, features, model_func, test=False)
    pred_df = predict_scores(prediction_df.dropna(subset=features).copy(), features, model_dict, scaler_dict)
    return pred_df

def get_light_settings(model_name):
    # Goalkeepers are sent off too rarely to learn from: the model took a red card as a good
    # sign, and in one case forecast 440 points. min_spread guards against other rare events.
    return {'model_params': LIGHT_MODEL_PARAMS.get(model_name), 'min_spread': 0.001, 'ignored': {'GK': ['red_cards']}}

def fit_light_model(training_df, features, model_name):
    """A model with a lighter penalty than the single-speed one: (features, model_dict, scaler_dict)."""
    model_dict, _, scaler_dict = create_model(
        training_df, features, get_model_func(model_name), test=False, **get_light_settings(model_name))
    return features, model_dict, scaler_dict

def predict_two_speed(prediction_df, team_strengths, fitted):
    """predicted_points_adj is the forecast for the real opponent and venue, which the model
    takes into account itself. predicted_points is for an average opponent on neutral ground."""
    neutral_df = predict_scores(two_speed.neutral_fixture(prediction_df, team_strengths), *fitted)
    prediction_df = predict_scores(prediction_df.copy(), *fitted)
    prediction_df['predicted_points_adj'] = prediction_df['predicted_points']
    prediction_df['predicted_points'] = neutral_df['predicted_points']
    prediction_df['fixture_diff_index'] = get_fixture_ratio(prediction_df)
    return prediction_df

def get_fixture_ratio(pred_df):
    ratio = pred_df['predicted_points_adj'] / pred_df['predicted_points']
    return ratio.where(pred_df['predicted_points'] >= 0.1, 1.0)

def add_up_matches(match_df):
    """One row per player from one row per player and match. The forecasts are totals over a double
    gameweek; the other columns, such as the opponent, describe the first match."""
    if not match_df['full_name'].duplicated().any():
        return match_df
    totals = match_df.groupby('full_name')[['predicted_points', 'predicted_points_adj']].sum()
    pred_df = match_df.drop_duplicates('full_name').copy()
    for col in totals:
        pred_df[col] = pred_df['full_name'].map(totals[col])
    pred_df['fixture_diff_index'] = get_fixture_ratio(pred_df)
    return pred_df

def add_up_contributions(contributions_df):
    """One row per player, so that each feature and the intercept cover every match of the gameweek."""
    if not contributions_df.index.duplicated().any():
        return contributions_df
    return contributions_df.groupby(['full_name', 'position', 'team'], sort=False).sum().reset_index(['position', 'team'])

def build_retry_session(total_retries=3, backoff_factor=0.5):
    retry = Retry(
        total=total_retries,
        connect=total_retries,
        read=total_retries,
        status=total_retries,
        allowed_methods=frozenset(["GET"]),
        status_forcelist=[429, 500, 502, 503, 504],
        backoff_factor=backoff_factor,
        raise_on_status=False,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session

def fetch_ownership_and_bootstrap(league_id, session):
    """One-time network fetch: league ownership + the draft bootstrap-static response
    (also used for its 'events' field to auto-detect end of season -- see
    get_end_of_season_gw). Reuse across every week in a forecast horizon rather than
    refetching per week; ownership doesn't vary week to week within one run."""
    league_url = f'https://draft.premierleague.com/api/league/{league_id}/element-status'
    r = session.get(league_url, timeout=20)
    r.raise_for_status()
    r = r.json()
    ownership_df = pd.json_normalize(r['element_status'])

    url = 'https://draft.premierleague.com/api/bootstrap-static'
    req = session.get(url, timeout=20)
    req.raise_for_status()
    req = req.json()
    players_df = pd.json_normalize(req['elements'])
    players_df['full_name'] = combine_names(players_df['first_name'], players_df['second_name']).apply(clean_name)
    merge_name_df = players_df[['id', 'full_name']]
    ownership_df_name = ownership_df.merge(merge_name_df, how='left', left_on='element', right_on='id')
    ownership_df_to_merge = ownership_df_name[['full_name', 'owner']]

    return ownership_df_to_merge, req['events']

def merge_ownership(pred_df, ownership_df_to_merge):
    """Cheap per-week merge against the already-fetched ownership table."""
    return pred_df.merge(ownership_df_to_merge, on='full_name', how='left')

def merge_ownership_data(pred_df, league_id, session):
    """Backward-compatible single-call wrapper."""
    ownership_df_to_merge, _events = fetch_ownership_and_bootstrap(league_id, session)
    return merge_ownership(pred_df, ownership_df_to_merge)

def fetch_live_transfers(pred_gw, session):
    """This week's transfers in the classic game: (full_name, sell and buy per player, time
    fetched in UTC), or None with a warning if they cannot be used for pred_gw."""
    try:
        response = session.get(CLASSIC_BOOTSTRAP_URL, timeout=20)
        response.raise_for_status()
        bootstrap = response.json()
        next_gw = next((e['id'] for e in bootstrap['events'] if e['is_next']), None)
        if next_gw != pred_gw:
            print(f"WARNING: transfers NOT used. The site only has them for the next deadline (GW{next_gw}), not GW{pred_gw}.")
            return None
        players_df = pd.DataFrame(bootstrap['elements'])
        managers = bootstrap['total_players']
        sell, buy = get_transfer_features(
            pd.to_numeric(players_df['transfers_in_event']), pd.to_numeric(players_df['transfers_out_event']),
            pd.to_numeric(players_df['selected_by_percent']) / 100 * managers, managers)
        names = combine_names(players_df['first_name'], players_df['second_name']).apply(clean_name)
    except (requests.RequestException, KeyError, TypeError, ValueError) as e:
        print(f"WARNING: transfers NOT used. They could not be fetched ({type(e).__name__}: {e}).")
        return None
    transfers_df = pd.DataFrame({'full_name': names, 'sell': sell, 'buy': buy})
    return transfers_df, datetime.now(timezone.utc)

def attach_transfers(prediction_df, transfers_df):
    """Adds sell and buy by cleaned name. A player without a unique match gets 0 for both."""
    transfers_df = transfers_df.drop_duplicates('full_name', keep=False)
    prediction_df = prediction_df.merge(transfers_df, on='full_name', how='left')
    unmatched = prediction_df[prediction_df['sell'].isna() & (prediction_df['minutes'] >= 30)].drop_duplicates('full_name')
    print(f"Transfers: {len(unmatched)} regular players (30+ recent minutes) not matched"
          + (f", so counted as 0: {', '.join(unmatched['full_name'])}" if len(unmatched) else "."))
    return prediction_df.fillna({'sell': 0, 'buy': 0})

def get_end_of_season_gw(events):
    """events: the 'events' field from the draft bootstrap-static response, a dict
    shaped {"current": N, "data": [...]} (NOT a bare list, unlike classic FPL's
    bootstrap-static -- confirmed against the live API). Returns the last gameweek."""
    return max(e['id'] for e in events['data'])

# def get_fixture_difficulty_df(year, gw, n_gws):
#     gw_df = get_gw_df(gw-1, year)
#     points_conceded_gw_df = get_fpl_points_conceded_df(gw_df, year).rename(columns={'team': 'opponent_team'})

#     points_conceded_rolled = roll(points_conceded_gw_df, 'opponent_team', 
#         ['points_conceded_GK', 'points_conceded_DEF', 'points_conceded_MID', 'points_conceded_FWD'],
#         {'points_conceded_GK': 'avg_points_conceded_GK_opponent', 'points_conceded_DEF': 'avg_points_conceded_DEF_opponent',
#         'points_conceded_MID': 'avg_points_conceded_MID_opponent', 'points_conceded_FWD': 'avg_points_conceded_FWD_opponent'}, 
#         ['opponent_team', 'gw'], n_gws)

#     points_conceded_rolled_gw = points_conceded_rolled.query(f'gw=={gw-1}')
#     fixture_dict = get_fixture_dict(gw, year)
#     points_conceded_rolled_gw['team'] = points_conceded_rolled_gw['opponent_team'].map(fixture_dict)
#     points_conceded_rolled_gw.set_index('team')
#     return points_conceded_rolled_gw

SINGLE_FORM_DEFAULTS = {'alpha': 0.6, 'rolling_gws': 4, 'avg_type': 'ewma', 'fixture_weight': 0.5}

def parse_args():
    parser = argparse.ArgumentParser(description="Predict FPL Draft scores for a target GW.")
    parser.add_argument("--training-years", nargs="+", type=int, default=[24, 25, 26], help="Training season suffixes, e.g. 24 25 26.")
    parser.add_argument("--training-n-gws", type=int, default=38, help="Number of GWs to include from each training year.")
    parser.add_argument("--pred-year", type=int, default=27, help="Prediction season suffix, e.g. 27 for 2026-27.")
    parser.add_argument("--pred-gw", type=int, required=True, help="Target gameweek to predict.")
    parser.add_argument("--end-gw", type=int, default=None, help="Last gameweek to forecast (inclusive). Default: auto-detected end of season.")
    parser.add_argument("--form", choices=["single", "two-speed"], default="two-speed", help="two-speed: a long memory for ability, a short one for playing time, with the opponent in the model. single: one memory length for everything, then a fixture adjustment.")
    parser.add_argument("--alpha", type=float, help="Only with --form single (default 0.6). EWMA alpha if using ewma averaging.")
    parser.add_argument("--rolling-gws", type=int, help="Only with --form single (default 4). Rolling window size if using rolling averaging.")
    parser.add_argument("--avg-type", choices=["rolling", "ewma"], help="Only with --form single (default ewma). Feature averaging strategy.")
    parser.add_argument("--model", choices=["elasticnet", "ridge", "lasso", "linear", "xgboost"], default="elasticnet", help="Model family.")
    parser.add_argument("--fixture-weight", type=float, help="Only with --form single (default 0.5). How much of the fixture adjustment to apply: 0 is none, 1 is the full 0.5-1.5 multiplier.")
    parser.add_argument("--skip-absences", action="store_true", help="Only with --form single and ewma averaging. Leave long absences (3+ matches missed by a regular starter) out of players' form.")
    parser.add_argument("--transfers", choices=["on", "off"], default="on", help="Use this week's transfers in the classic game for the first gameweek of the forecast. Needs --pred-gw to be the next deadline.")
    parser.add_argument("--league-id", type=int, default=3875, help="Draft league ID for ownership pull.")
    parser.add_argument("--output-dir", default="outputs", help="Output folder under transfer/ unless absolute path is provided.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip train/test RMSE printout.")
    args = parser.parse_args()
    given = [name for name in SINGLE_FORM_DEFAULTS if getattr(args, name) is not None]
    if args.form == "two-speed" and given:
        parser.error(f"{', '.join('--' + name.replace('_', '-') for name in given)} can only be used with --form single")
    for name, default in SINGLE_FORM_DEFAULTS.items():
        if name not in given:
            setattr(args, name, default)
    if args.skip_absences and (args.form != "single" or args.avg_type != "ewma"):
        parser.error("--skip-absences can only be used with --form single and --avg-type ewma")
    return args

def get_features():
    return [
        'xP', 'assists', 'bonus', 'bps', 'clean_sheets', 'creativity',
        'expected_assists', 'expected_goal_involvements', 'expected_goals',
        'expected_goals_conceded', 'goals_conceded', 'goals_scored',
        'ict_index', 'influence', 'minutes', 'own_goals', 'penalties_missed',
        'penalties_saved', 'red_cards', 'saves', 'starts', 'threat',
        'ewma_total_points', 'value', 'yellow_cards',
        'ewma_team_goals', 'ewma_team_points', 'ewma_team_goals_nw_opponent',
        'ewma_team_points_nw_opponent',
    ]

def get_model_func(model_name):
    model_map = {
        "elasticnet": ElasticNet,
        "ridge": Ridge,
        "lasso": Lasso,
        "linear": LinearRegression,
        "xgboost": XGBRegressor,
    }
    return model_map[model_name]

def build_horizon_summary(simple_frames, horizon_gws):
    """simple_frames: dict of target_gw -> pred_df_simple (columns: full_name,
    position, team, predicted_points, predicted_points_adj, fixture_diff_index,
    owner), as accumulated in main()'s per-week loop. Builds one wide row per player
    across the whole horizon, entirely from already-computed in-memory frames (no
    disk re-read). Emits both the raw model output (predicted_points) and the
    fixture-difficulty-adjusted output (predicted_points_adj) per GW and in total."""
    base_cols = ['full_name', 'position', 'team', 'owner']
    per_gw = {}
    per_gw_adj = {}
    identity_frames = []

    for target_gw in horizon_gws:
        df = simple_frames[target_gw]
        identity_frames.append(df[base_cols])
        per_gw[target_gw] = df.set_index('full_name')['predicted_points']
        per_gw_adj[target_gw] = df.set_index('full_name')['predicted_points_adj']

    # A player's position/team/owner can in principle shift between weeks (e.g. an
    # ownership change mid-horizon); use the LATEST week's values as the canonical
    # identity row.
    identity = pd.concat(identity_frames).drop_duplicates(subset='full_name', keep='last')

    horizon_df = identity.set_index('full_name')
    for target_gw in horizon_gws:
        horizon_df[f'gw{target_gw}_predicted_points'] = per_gw[target_gw]
        horizon_df[f'gw{target_gw}_predicted_points_adj'] = per_gw_adj[target_gw]

    gw_cols = [f'gw{gw}_predicted_points' for gw in horizon_gws]
    adj_cols = [f'gw{gw}_predicted_points_adj' for gw in horizon_gws]
    horizon_df['total_predicted_points'] = horizon_df[gw_cols].sum(axis=1, skipna=True)
    horizon_df['total_predicted_points_adj'] = horizon_df[adj_cols].sum(axis=1, skipna=True)
    horizon_df['n_gws_with_fixture'] = horizon_df[adj_cols].notna().sum(axis=1)
    n_gws_safe = horizon_df['n_gws_with_fixture'].replace(0, pd.NA)
    horizon_df['avg_predicted_points'] = horizon_df['total_predicted_points'] / n_gws_safe
    horizon_df['avg_predicted_points_adj'] = horizon_df['total_predicted_points_adj'] / n_gws_safe

    per_gw_cols = [col for gw in horizon_gws for col in
                   (f'gw{gw}_predicted_points', f'gw{gw}_predicted_points_adj')]
    out_cols = ['position', 'team', 'owner',
                'total_predicted_points', 'avg_predicted_points',
                'total_predicted_points_adj', 'avg_predicted_points_adj',
                'n_gws_with_fixture'] + per_gw_cols
    horizon_df = horizon_df[out_cols].reset_index()
    horizon_df = horizon_df.sort_values('total_predicted_points_adj', ascending=False)
    return horizon_df

def main():
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (base_dir / output_dir).resolve()
    prediction_output_dir = output_dir / "predictions"
    fixture_output_dir = output_dir / "fixture_difficulty"
    contributions_output_dir = output_dir / "feature_contributions"
    prediction_output_dir.mkdir(parents=True, exist_ok=True)
    fixture_output_dir.mkdir(parents=True, exist_ok=True)
    contributions_output_dir.mkdir(parents=True, exist_ok=True)

    is_two_speed = args.form == "two-speed"
    features = two_speed.FEATURES if is_two_speed else get_features()
    model_func = get_model_func(args.model)
    session = build_retry_session()

    if is_two_speed:
        training_df = two_speed.get_training_df(args.training_years, args.training_n_gws)
    else:
        training_df = get_training_df(args.training_years, args.training_n_gws, args.avg_type, args.alpha, args.rolling_gws)
    if not args.skip_eval:
        _ = test_model(training_df, features, model_func, **(get_light_settings(args.model) if is_two_speed else {}))

    # --- build-once work: fit the model and anchor every "current form"/ownership
    # snapshot to the last real played week (args.pred_gw), regardless of horizon length ---
    if is_two_speed:
        fitted = fit_light_model(training_df, features, args.model)
        season_df = get_gw_df(args.pred_gw - 1, args.pred_year)
        # Matches missed through suspension say nothing about whether a player will be picked afterwards.
        player_form, team_strengths = two_speed.take_snapshot(
            two_speed.get_player_form(season_df[~two_speed.missed_through_ban(season_df)]),
            two_speed.get_team_strengths(season_df, get_teamcodes(args.pred_year)), args.pred_gw)
    else:
        model_dict, _, scaler_dict = create_model(training_df, features, model_func, test=False)
        fitted = features, model_dict, scaler_dict
    # The two-speed model also starts from this snapshot, so the output files keep all their columns.
    prediction_snapshot, opp_team_df = build_prediction_snapshot(
        args.pred_year, args.pred_gw, args.avg_type, args.alpha, args.rolling_gws, args.skip_absences)
    points_scored_rolled_gw, points_conceded_rolled_gw = build_fpl_points_snapshot(
        args.pred_year, args.pred_gw, n_gws=10)
    ownership_df_to_merge, events = fetch_ownership_and_bootstrap(args.league_id, session)

    # Transfers improve the next gameweek but not later ones, so the first week has its own model.
    live_transfers = fetch_live_transfers(args.pred_gw, session) if args.transfers == "on" else None
    first_fitted = fitted
    if live_transfers is not None:
        transfers_df, transfers_fetched_at = live_transfers
        first_fitted = fit_light_model(training_df, features + TRANSFER_FEATURES, args.model)

    end_gw = args.end_gw if args.end_gw is not None else get_end_of_season_gw(events)
    if end_gw < args.pred_gw:
        raise ValueError(f"--end-gw ({end_gw}) is before --pred-gw ({args.pred_gw}).")
    horizon_gws = list(range(args.pred_gw, end_gw + 1))

    # --- per-week cheap work: only the fixture/opponent context varies ---
    simple_frames = {}
    matches_by_gw = {}  # gameweek -> number of matches counted for each club
    contributions_path = None
    for target_gw in horizon_gws:
        # The single-speed model counts one match per club. The two-speed one has a row per player and
        # match until add_up_matches().
        rounds = (get_live_fixture_rounds(target_gw, args.pred_year) if is_two_speed
                  else [get_fixture_venues(target_gw, args.pred_year)])
        matches_by_gw[target_gw] = Counter(team for venues in rounds for team in venues)
        match_dfs, points_by_team_dfs = [], []
        for venues in rounds:
            fixture_dict = {team: opponent for team, (opponent, _) in venues.items()}
            match_df = attach_target_week(prediction_snapshot, opp_team_df, target_gw, args.pred_year, fixture_dict)
            if is_two_speed:
                home_by_team = {team: home for team, (_, home) in venues.items()}
                match_df = two_speed.attach_features(match_df, player_form, team_strengths, home_by_team)
            match_dfs.append(match_df)
            points_by_team_df = attach_target_week_points_by_team(
                points_scored_rolled_gw, points_conceded_rolled_gw, target_gw, args.pred_year, fixture_dict)
            # Clubs without a match in the first round have a blank row, so do not repeat it.
            points_by_team_dfs.append(points_by_team_df[points_by_team_df.index.get_level_values('team').notna()]
                                      if points_by_team_dfs else points_by_team_df)
        prediction_df = pd.concat(match_dfs, ignore_index=True).dropna(subset=features)
        fixture_diff_index = get_fixture_diff_index(pd.concat(points_by_team_dfs))

        def forecast(df, fitted):
            if is_two_speed:
                return merge_ownership(add_up_matches(predict_two_speed(df, team_strengths, fitted)), ownership_df_to_merge)
            df = merge_ownership(predict_scores(df.copy(), *fitted), ownership_df_to_merge)
            return integrate_fixture_diff_index(df, fixture_diff_index, args.fixture_weight)

        first_week_input = prediction_df
        pred_df = forecast(prediction_df, fitted)
        if live_transfers is not None and target_gw == args.pred_gw:
            without = pred_df.set_index('full_name')
            first_week_input = attach_transfers(prediction_df, transfers_df)
            pred_df = forecast(first_week_input, first_fitted)
            for col in ('predicted_points', 'predicted_points_adj'):
                pred_df[f'{col}_no_transfers'] = pred_df['full_name'].map(without[col])
            first_week_df = pred_df

        pred_df_simple = pred_df[['full_name', 'position', 'team', 'predicted_points', 'predicted_points_adj', 'fixture_diff_index', 'owner']]
        pred_df.to_csv(prediction_output_dir / f"predicted_gw{target_gw}.csv", index=False)
        pred_df_simple.to_csv(prediction_output_dir / f'predicted_gw{target_gw}_simple.csv', index=False)
        fixture_diff_index.to_csv(fixture_output_dir / f'fixture_difficulty_gw{target_gw}.csv')

        # One feature-contribution breakdown per run (i.e. per --pred-gw), not per week
        # in the horizon -- it's meant to explain *this run's* predictions, anchored to
        # target_gw == args.pred_gw, the same real-data snapshot every week in the
        # horizon is built from.
        if target_gw == args.pred_gw:
            try:
                if is_two_speed:
                    contributions_df = add_up_contributions(compute_feature_contributions(
                        first_week_input, *first_fitted, total_col='predicted_points_adj'))
                else:
                    contributions_df = compute_feature_contributions(pred_df, *first_fitted)
                contributions_path = contributions_output_dir / f"feature_contributions_gw{target_gw}.csv"
                contributions_df.to_csv(contributions_path)
            except TypeError as e:
                print(f"Skipping feature-contribution export ({e})")

        simple_frames[target_gw] = pred_df_simple

    horizon_df = build_horizon_summary(simple_frames, horizon_gws)
    if is_two_speed:
        horizon_df = horizon_df.assign(**{f'gw{gw}_matches': horizon_df['team'].map(lambda team: matches_by_gw[gw][team])
                                          for gw in horizon_gws})
    if live_transfers is not None:
        extra_cols = ['predicted_points_no_transfers', 'predicted_points_adj_no_transfers', *TRANSFER_FEATURES]
        horizon_df = horizon_df.join(first_week_df.set_index('full_name')[extra_cols].add_prefix(f'gw{args.pred_gw}_'), on='full_name')
        horizon_df['transfers_fetched_at'] = transfers_fetched_at.isoformat(timespec='seconds')
    horizon_df.to_csv(
        prediction_output_dir / f"predicted_horizon_gw{horizon_gws[0]}_to_{horizon_gws[-1]}.csv", index=False)

    print(f"\nForecast {len(horizon_gws)} gameweek(s): {horizon_gws[0]} to {horizon_gws[-1]}.")
    if live_transfers is not None:
        print(f"GW{args.pred_gw} includes transfers up to {transfers_fetched_at.astimezone():%a %d %b, %H:%M}.")
    if contributions_path is not None:
        print(f"Feature contributions for GW{args.pred_gw}: {contributions_path}")

if __name__ == "__main__":
    main()