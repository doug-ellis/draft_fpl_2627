import pandas as pd
import requests
import unidecode
from pathlib import Path
from sklearn.preprocessing import StandardScaler

PLAYER_VALUE_COLS = ['xP', 'assists', 'bonus', 'bps',
       'clean_sheets', 'creativity', 'expected_assists',
       'expected_goal_involvements', 'expected_goals',
       'expected_goals_conceded', 'goals_conceded', 'goals_scored',
       'ict_index', 'influence', 'minutes',
       'own_goals', 'penalties_missed', 'penalties_saved',
       'red_cards', 'saves', 'starts',
       'threat', 'total_points', 'transfers_balance',
       'transfers_in', 'transfers_out', 'value', 'yellow_cards']

def import_data_from_vastaav(year, n_gws):
    year_range = f'20{year-1}-{year}'
    _local_root = Path(__file__).parent / "outputs" / "scraped_data" / "data"
    gw_df_list = []
    for i in range(1, n_gws+1):
        local_path = _local_root / year_range / "gws" / f"gw{i}.csv"
        if local_path.exists():
            gw_df = pd.read_csv(local_path, index_col=0)
        else:
            gw_url = f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/refs/heads/master/data/{year_range}/gws/gw{i}.csv"
            gw_df = pd.read_csv(gw_url, index_col=0)
        gw_df['gw'] = i
        gw_df_list.append(gw_df)

    gw_df = pd.concat(gw_df_list)
    return gw_df.reset_index()

def get_team_goals(was_home, team_h_score, team_a_score):
    if was_home:
        return team_h_score
    else:
        return team_a_score
def get_opponent_goals(was_home, team_h_score, team_a_score):
    if was_home:
        return team_a_score
    else:
        return team_h_score
def get_team_points(was_home, team_h_score, team_a_score):
    if was_home:
        return 3 if team_h_score > team_a_score else 0 if team_h_score < team_a_score else 1
    else:
        return 3 if team_a_score > team_h_score else 0 if team_a_score < team_h_score else 1
def get_opponent_points(team_points):
    if team_points == 3:
        return 0
    elif team_points == 0:
        return 3
    else:
        return 1

def add_team_data(gw_df):
    gw_df['team_goals'] = gw_df.apply(lambda row: get_team_goals(row['was_home'], row['team_h_score'], row['team_a_score']), axis=1)
    gw_df['opponent_goals'] = gw_df.apply(lambda row: get_opponent_goals(row['was_home'], row['team_h_score'], row['team_a_score']), axis=1)
    gw_df['team_points'] = gw_df.apply(lambda row: get_team_points(row['was_home'], row['team_h_score'], row['team_a_score']), axis=1)
    gw_df['opponent_points'] = gw_df['team_points'].apply(get_opponent_points)
    return gw_df

def combine_names(first_name, second_name):
    full_name = first_name + '_' + second_name    
    return full_name

def clean_name(name):
    name = name.replace(" ", "_")
    name = name.replace("-", "_")
    name = unidecode.unidecode(name)
    return name.strip().lower()

def ewma(gw_df, groupby_col, value_cols, alpha, rename_dict, remerge_cols):
    # Ensure the DataFrame is sorted by 'full_name' and 'gw'
    gw_df_sorted = gw_df.sort_values([groupby_col, 'gw']).reset_index()

    # Apply EWMA within each group
    ewma_gw_df = (
        gw_df_sorted
        .groupby(groupby_col, group_keys=False)
        [value_cols]
        .apply(lambda x: x.ewm(alpha=alpha, adjust=False).mean())
    )
    ewma_gw_df.rename(columns=rename_dict, inplace=True)
    ewma_gw_df = gw_df_sorted[remerge_cols].join(ewma_gw_df)
    return ewma_gw_df

def roll(gw_df, groupby_col, value_cols, rename_dict, remerge_cols, rolling_gws):
    # Ensure the DataFrame is sorted by 'full_name' and 'gw'
    gw_df_sorted = gw_df.sort_values([groupby_col, 'gw']).reset_index()

    # Apply rolling mean within each group
    rolling_gw_df = (
        gw_df_sorted
        .groupby(groupby_col, group_keys=False)
        [value_cols]
        .apply(lambda x: x.rolling(window=rolling_gws, min_periods=1).mean())
    )
    rolling_gw_df.rename(columns=rename_dict, inplace=True)
    rolling_gw_df = gw_df_sorted[remerge_cols].join(rolling_gw_df)
    return rolling_gw_df

def get_teams_df(gw_df):
    gw_df_teams = gw_df[['team', 'gw', 'team_goals', 'team_points']]
    gw_df_teams = gw_df_teams.groupby(['team', 'gw']).first().reset_index()
    return gw_df_teams

def get_teamcodes(year):
    teams_url = f'https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/refs/heads/master/data/20{year-1}-{year}/teams.csv'
    teams = pd.read_csv(teams_url)
    teamcode_dict = dict(zip(teams['id'], teams['name']))
    return teamcode_dict

def get_team_strength_df(year):
    """Season-level FPL team strength ratings, indexed by team name.

    Always fetched fresh from vaastav's GitHub repo, same as get_teamcodes() (its
    paired function, also used to name-map opponent_team below) -- deliberately NOT
    using a locally-cached teams.csv the way import_data_from_vastaav does for
    per-gameweek data: a local teams.csv can go stale (e.g. still listing a
    relegated team) if it isn't rescraped after squads/promotions change, which would
    silently produce NaN strength values for any current team missing from it.
    These ratings are a single per-season snapshot (not per-gameweek), which is fine
    since they're meant to change slowly. strength_attack_*/strength_defence_* can be
    0 pre-season/early in a season, before FPL has computed them.
    """
    year_range = f'20{year-1}-{year}'
    teams_url = f'https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/refs/heads/master/data/{year_range}/teams.csv'
    teams_df = pd.read_csv(teams_url)

    strength_cols = ['name', 'strength_overall_home', 'strength_overall_away',
                      'strength_attack_home', 'strength_attack_away',
                      'strength_defence_home', 'strength_defence_away']
    return teams_df[strength_cols].set_index('name')

def get_was_home_bool(gw_df):
    """Robustly coerces the raw was_home column (bool or "True"/"False" string,
    depending on how it was read) to an actual boolean Series."""
    return (gw_df['was_home'] == True) | (gw_df['was_home'].astype(str) == 'True')

def add_team_strength_features(gw_df, year):
    """Adds venue-appropriate own-team and opponent strength columns to gw_df.

    Uses each row's own team + venue (was_home) to pick that team's home/away rating,
    and the opponent's venue is the mirror image (they're playing the opposite venue).
    """
    strength_df = get_team_strength_df(year)
    teamcode_dict = get_teamcodes(year)
    opponent_name = gw_df['opponent_team'].map(teamcode_dict)
    was_home = get_was_home_bool(gw_df)

    stat_cols = {
        'overall': ('strength_overall_home', 'strength_overall_away'),
        'attack': ('strength_attack_home', 'strength_attack_away'),
        'defence': ('strength_defence_home', 'strength_defence_away'),
    }
    for stat, (home_col, away_col) in stat_cols.items():
        team_home_vals = gw_df['team'].map(strength_df[home_col])
        team_away_vals = gw_df['team'].map(strength_df[away_col])
        gw_df[f'team_strength_{stat}'] = team_home_vals.where(was_home, team_away_vals)

        # Opponent plays at the opposite venue from the player's own team.
        opp_home_vals = opponent_name.map(strength_df[home_col])
        opp_away_vals = opponent_name.map(strength_df[away_col])
        gw_df[f'opponent_strength_{stat}'] = opp_away_vals.where(was_home, opp_home_vals)

    return gw_df

def get_transfer_features(transfers_in, transfers_out, owners, managers):
    """(sell, buy): net transfers as a share of the player's owners before this week's
    transfers, each from 0 to 0.5. Heavy selling is an early sign of injury or being
    dropped. The 0.001 * managers term keeps players with very few owners from getting
    extreme values. Both are 0 where the data is missing."""
    net_in = transfers_in - transfers_out
    before = (owners - net_in).clip(lower=0)
    rate = (net_in / (before + 0.001 * managers)).clip(-0.5, 0.5).fillna(0)
    return (-rate).clip(lower=0), rate.clip(lower=0)

def add_transfer_features(gw_df):
    """Adds each row's own-gameweek transfers as sell_gw and buy_gw."""
    # A double gameweek repeats a player's figures on each row, so count them once.
    # Every manager has 15 players.
    managers = gw_df.drop_duplicates(['gw', 'element']).groupby('gw')['selected'].sum() / 15
    gw_df['sell_gw'], gw_df['buy_gw'] = get_transfer_features(
        gw_df['transfers_in'], gw_df['transfers_out'], gw_df['selected'], gw_df['gw'].map(managers))
    return gw_df

def merge_ewma_dfs(ewma_gw_df_players, ewma_gw_df_teams, year):
    teamcode_dict = get_teamcodes(year)
    ewma_gw_df_players['opponent_team_name'] = ewma_gw_df_players['opponent_team'].map(teamcode_dict)
    ewma_gw_df = ewma_gw_df_players.merge(ewma_gw_df_teams, on=['team', 'gw'], how='left')

    ewma_gw_df_opponent_team = ewma_gw_df_teams.rename(columns={'team': 'opponent_team_name', 
                                                            'ewma_team_goals': 'ewma_team_goals_nw_opponent',
                                                            'ewma_team_points': 'ewma_team_points_nw_opponent'})
    ewma_gw_df = ewma_gw_df.merge(ewma_gw_df_opponent_team, on=['opponent_team_name', 'gw'], how='left')
    return ewma_gw_df

def lag_feature(ewma_gw_df, feature):
    new_feature = (
    ewma_gw_df
    .sort_values(['full_name', 'gw'])
    .groupby('full_name')[feature]
    .shift(-1))
    return new_feature

def get_ewma_df(year, gw, ewma_alpha):
    gw_df = import_data_from_vastaav(year, gw)
    gw_df = add_team_data(gw_df)

    gw_df['full_name'] = gw_df['name'].apply(clean_name)
    gw_df = add_team_strength_features(gw_df, year)
    gw_df = add_transfer_features(gw_df)
    # Normalize was_home to a clean 0/1 int so it can be carried through as its own
    # feature (home advantage is a real effect, currently not otherwise exposed).
    gw_df['was_home'] = get_was_home_bool(gw_df).astype(int)

    # Strength ratings and was_home are already stable/per-fixture values, not noisy
    # per-gw stats, so they're carried through unmodified rather than EWMA'd/rolled.
    strength_cols = ['team_strength_attack', 'team_strength_defence', 'team_strength_overall',
                      'opponent_strength_attack', 'opponent_strength_defence', 'opponent_strength_overall']
    merge_cols_players = ['full_name', 'gw', 'total_points', 'position', 'team', 'opponent_team', 'was_home', 'sell_gw', 'buy_gw'] + strength_cols
    ewma_gw_df_players = ewma(gw_df, 'full_name', PLAYER_VALUE_COLS, ewma_alpha, {'total_points': 'ewma_total_points'}, merge_cols_players)

    gw_df_teams = get_teams_df(gw_df)
    team_value_cols = ['team_goals', 'team_points']
    merge_cols_teams = ['team', 'gw']
    ewma_gw_df_teams = ewma(gw_df_teams, 'team', team_value_cols, ewma_alpha, {'team_goals': 'ewma_team_goals',
                                                                            'team_points': 'ewma_team_points'}, merge_cols_teams)
    merged_ewma_df = merge_ewma_dfs(ewma_gw_df_players, ewma_gw_df_teams, year)
    return merged_ewma_df

def missed_long_absence(season_df, min_missed=3, before=5, regular_minutes=60):
    """True for each match in an absence: 3 or more matches in a row with 0 minutes, by a player who
    averaged 60+ minutes over his last 5 matches (at least 3) before it. Needs a unique index."""
    df = season_df.sort_values(['full_name', 'gw', 'kickoff_time'])
    missed = pd.Series(False, index=df.index)
    for _, minutes in df.groupby('full_name')['minutes']:
        start = None
        for i in range(len(minutes) + 1):
            out = i < len(minutes) and minutes.iloc[i] == 0
            if out and start is None:
                start = i
            elif not out and start is not None:
                earlier = minutes.iloc[max(0, start - before):start]
                if i - start >= min_missed and len(earlier) >= 3 and earlier.mean() >= regular_minutes:
                    missed[minutes.index[start:i]] = True
                start = None
    return missed.reindex(season_df.index)

def get_form_without_absences(season_df, ewma_alpha):
    """Each player's form columns, by name, averaged over every match outside a long absence."""
    form_df = ewma(season_df[~missed_long_absence(season_df)], 'full_name', PLAYER_VALUE_COLS, ewma_alpha,
                   {'total_points': 'ewma_total_points'}, ['full_name'])
    return form_df.drop_duplicates('full_name', keep='last').set_index('full_name')

def get_rolling_df(year, gw, rolling_gws):
    gw_df = import_data_from_vastaav(year, gw)
    gw_df = add_team_data(gw_df)

    gw_df['full_name'] = gw_df['name'].apply(clean_name)
    gw_df = add_team_strength_features(gw_df, year)
    gw_df = add_transfer_features(gw_df)
    # Normalize was_home to a clean 0/1 int so it can be carried through as its own
    # feature (home advantage is a real effect, currently not otherwise exposed).
    gw_df['was_home'] = get_was_home_bool(gw_df).astype(int)

    # Strength ratings and was_home are already stable/per-fixture values, not noisy
    # per-gw stats, so they're carried through unmodified rather than EWMA'd/rolled.
    strength_cols = ['team_strength_attack', 'team_strength_defence', 'team_strength_overall',
                      'opponent_strength_attack', 'opponent_strength_defence', 'opponent_strength_overall']
    merge_cols_players = ['full_name', 'gw', 'total_points', 'position', 'team', 'opponent_team', 'was_home', 'sell_gw', 'buy_gw'] + strength_cols
    ewma_gw_df_players = roll(gw_df, 'full_name', PLAYER_VALUE_COLS, {'total_points': 'ewma_total_points'}, merge_cols_players, rolling_gws)

    gw_df_teams = get_teams_df(gw_df)
    team_value_cols = ['team_goals', 'team_points']
    merge_cols_teams = ['team', 'gw']
    ewma_gw_df_teams = roll(gw_df_teams, 'team', team_value_cols, {'team_goals': 'ewma_team_goals',
                                                                            'team_points': 'ewma_team_points'}, merge_cols_teams, rolling_gws)
    merged_ewma_df = merge_ewma_dfs(ewma_gw_df_players, ewma_gw_df_teams, year)
    return merged_ewma_df

def lag_data_for_training(merged_ewma_df):
    merged_ewma_df['total_points_nw'] = lag_feature(merged_ewma_df, 'total_points')
    merged_ewma_df['opponent_nw'] = lag_feature(merged_ewma_df, 'opponent_team_name')
    # The transfers made before the match being predicted. Not a leak: they are known by the deadline.
    merged_ewma_df['sell'] = lag_feature(merged_ewma_df, 'sell_gw')
    merged_ewma_df['buy'] = lag_feature(merged_ewma_df, 'buy_gw')
    return merged_ewma_df

def scale_df(df, features):
    scaler = StandardScaler()
    scaler.fit(df[features])
    df[features] = scaler.transform(df[features])
    return df, scaler

def get_fixture_venues(gw, year):
    """{team: (opponent, 1 if at home else 0)}. Holds one match per team."""
    teamcode_dict = get_teamcodes(year)
    fixtures_url = 'https://fantasy.premierleague.com/api/fixtures/'
    r = requests.get(fixtures_url, timeout=20).json()
    fixtures_df = pd.json_normalize(r)
    fixtures_df_gw = fixtures_df.query(f'event=={gw}')
    h_teams = fixtures_df_gw['team_h'].map(teamcode_dict)
    a_teams = fixtures_df_gw['team_a'].map(teamcode_dict)
    return {**{h: (a, 1) for h, a in zip(h_teams, a_teams)}, **{a: (h, 0) for h, a in zip(h_teams, a_teams)}}

def get_live_fixture_rounds(gw, year):
    """The gameweek's fixtures as a list of {team: (opponent, 1 if at home else 0)}, in the same form
    as get_fixture_rounds() in backtest.py. There is a second dict only if a team plays twice."""
    teamcode_dict = get_teamcodes(year)
    fixtures = requests.get('https://fantasy.premierleague.com/api/fixtures/', timeout=20).json()
    rounds = [{}]
    for fixture in sorted((f for f in fixtures if f['event'] == gw), key=lambda f: f['kickoff_time'] or ''):
        home, away = teamcode_dict[fixture['team_h']], teamcode_dict[fixture['team_a']]
        venues = next((r for r in rounds if home not in r and away not in r), None)
        if venues is None:
            venues = {}
            rounds.append(venues)
        venues.update({home: (away, 1), away: (home, 0)})
    return rounds

def get_fixture_dict(gw, year):
    return {team: opponent for team, (opponent, _) in get_fixture_venues(gw, year).items()}

def get_gw_df(gw, year):
    gw_df = import_data_from_vastaav(year, gw)
    gw_df = add_team_data(gw_df)
    gw_df['full_name'] = gw_df['name'].apply(clean_name)
    return gw_df

def get_fpl_points_scored_df(gw_df, year):
    points_scored_groupby_cols = ['gw', 'team', 'position']
    points_scored_df = gw_df.groupby(points_scored_groupby_cols
                                            ).sum(numeric_only=True)[['total_points', 'minutes']]

    points_scored_df['total_points'] = points_scored_df['total_points'] / (points_scored_df['minutes'] / 90)
    points_scored_df = points_scored_df.drop('minutes', axis=1)

    points_scored_df_combined = pd.DataFrame(index=points_scored_df.loc[:,:, 'DEF'].index)
    for pos in ['GK', 'DEF', 'MID', 'FWD']:
        points_scored_df_pos = points_scored_df.loc[:,:, pos]
        points_scored_df_pos = points_scored_df_pos.rename(columns={'total_points': f'points_scored_{pos}'})
        points_scored_df_combined = points_scored_df_combined.merge(points_scored_df_pos, left_index=True, right_index=True)

    return points_scored_df_combined.reset_index()[['team', 'gw'] + [f'points_scored_{pos}' for pos in ['GK', 'DEF', 'MID', 'FWD']]]

def get_fpl_points_conceded_df(gw_df, year):
    points_conceded_groupby_cols = ['gw', 'opponent_team', 'position']
    points_conceded_df = gw_df.groupby(points_conceded_groupby_cols
                                            ).sum(numeric_only=True)[['total_points', 'minutes']]
    
    points_conceded_df['total_points'] = points_conceded_df['total_points'] / (points_conceded_df['minutes'] / 90)
    points_conceded_df = points_conceded_df.drop('minutes', axis=1)

    points_conceded_df_combined = pd.DataFrame(index=points_conceded_df.loc[:,:, 'DEF'].index)
    for pos in ['GK', 'DEF', 'MID', 'FWD']:
        points_conceded_df_pos = points_conceded_df.loc[:,:, pos]
        points_conceded_df_pos = points_conceded_df_pos.rename(columns={'total_points': f'points_conceded_{pos}'})
        points_conceded_df_combined = points_conceded_df_combined.merge(points_conceded_df_pos, left_index=True, right_index=True)

    teamcode_dict = get_teamcodes(year)
    points_conceded_df_combined = points_conceded_df_combined.reset_index(names=['gw', 'team'])
    points_conceded_df_combined['team'] = points_conceded_df_combined['team'].map(teamcode_dict)
    return points_conceded_df_combined[['team', 'gw'] + [f'points_conceded_{pos}' for pos in ['GK', 'DEF', 'MID', 'FWD']]]

def get_rolled_fpl_points(gw_df, year, n_gws=10):
    """Points scored and conceded by position, per team and gameweek, averaged over the
    n_gws up to and including that gameweek."""
    points_scored_gw_df = get_fpl_points_scored_df(gw_df, year)
    points_conceded_gw_df = get_fpl_points_conceded_df(gw_df, year).rename(columns={'team': 'opponent_team'})

    points_scored_rolled = roll(points_scored_gw_df, 'team',
        ['points_scored_GK', 'points_scored_DEF', 'points_scored_MID', 'points_scored_FWD'],
        {'points_scored_GK': 'avg_points_scored_GK', 'points_scored_DEF': 'avg_points_scored_DEF',
        'points_scored_MID': 'avg_points_scored_MID', 'points_scored_FWD': 'avg_points_scored_FWD'},
        ['team', 'gw'], n_gws)

    points_conceded_rolled = roll(points_conceded_gw_df, 'opponent_team',
        ['points_conceded_GK', 'points_conceded_DEF', 'points_conceded_MID', 'points_conceded_FWD'],
        {'points_conceded_GK': 'avg_points_conceded_GK_opponent', 'points_conceded_DEF': 'avg_points_conceded_DEF_opponent',
        'points_conceded_MID': 'avg_points_conceded_MID_opponent', 'points_conceded_FWD': 'avg_points_conceded_FWD_opponent'},
        ['opponent_team', 'gw'], n_gws)
    return points_scored_rolled, points_conceded_rolled

def build_fpl_points_snapshot(year, anchor_gw, n_gws=10):
    """Rolled scored/conceded-points-by-position, anchored to real played data as of
    anchor_gw-1. Expensive (fetches per-gw CSVs) -- build once and reuse across every
    target week in a forecast horizon via attach_target_week_points_by_team, since it
    doesn't depend on which future week is being forecast."""
    points_scored_rolled, points_conceded_rolled = get_rolled_fpl_points(get_gw_df(anchor_gw-1, year), year, n_gws)
    points_scored_rolled_gw = points_scored_rolled.query(f'gw=={anchor_gw-1}')
    points_conceded_rolled_gw = points_conceded_rolled.query(f'gw=={anchor_gw-1}')
    return points_scored_rolled_gw, points_conceded_rolled_gw

def attach_target_week_points_by_team(points_scored_rolled_gw, points_conceded_rolled_gw, target_gw, year, fixture_dict=None):
    """Cheap per-week step: maps the fixed anchor scored/conceded snapshot onto
    target_gw's fixture list (who plays whom that week), which the FPL API already
    knows in advance. Pass fixture_dict for a past season, which the API no longer has."""
    points_conceded_rolled_gw = points_conceded_rolled_gw.copy()
    if fixture_dict is None:
        fixture_dict = get_fixture_dict(target_gw, year)
    points_conceded_rolled_gw['team'] = points_conceded_rolled_gw['opponent_team'].map(fixture_dict)

    fpl_points_by_team = points_conceded_rolled_gw.merge(points_scored_rolled_gw, left_on=['team', 'gw'],
                                                        right_on=['team', 'gw'], how='left')
    return fpl_points_by_team.set_index(['team', 'gw', 'opponent_team'])

def get_fpl_points_by_team(year, gw, n_gws=10):
    """Backward-compatible single-week wrapper."""
    points_scored_rolled_gw, points_conceded_rolled_gw = build_fpl_points_snapshot(year, gw, n_gws)
    return attach_target_week_points_by_team(points_scored_rolled_gw, points_conceded_rolled_gw, gw, year)

def get_fixture_diff_index(fpl_points_by_team):
    multiplier_cols = []
    for col in fpl_points_by_team.columns:
        median_score = fpl_points_by_team[col].median()
        fpl_points_by_team[f'{col}_multiplier'] = fpl_points_by_team[col] / median_score
        multiplier_cols.append(f'{col}_multiplier')

    for pos in ['GK', 'DEF', 'MID', 'FWD']:
        fpl_points_by_team[f'fixture_diff_{pos}_multiplier'] = (
            fpl_points_by_team[f'avg_points_conceded_{pos}_opponent_multiplier']
        ).clip(lower=0.5, upper=1.5)
    
    return fpl_points_by_team

def integrate_fixture_diff_index(pred_df, fixture_diff_index, weight=0.5):
    """weight: how much of the fixture adjustment to use, from 0 (none) to 1 (all of it).
    The multipliers rest on about 10 noisy games, so by default only half is applied. The
    saved fixture_diff_index is the multiplier actually used."""
    fixture_diff_index_multiplier = fixture_diff_index[[f'fixture_diff_{pos}_multiplier' for pos in ['GK', 'DEF', 'MID', 'FWD']]]
    fixture_diff_index_multiplier = fixture_diff_index_multiplier.rename(columns={f'fixture_diff_{pos}_multiplier': pos for pos in ['GK', 'DEF', 'MID', 'FWD']})
    fixture_diff_index_multiplier_melt = fixture_diff_index_multiplier.reset_index().drop(
        ['gw', 'opponent_team'], axis=1).melt(id_vars='team', var_name='position', value_name='fixture_diff_index')
    pred_df = pred_df.merge(fixture_diff_index_multiplier_melt, on=['team', 'position'], how='left')
    pred_df['fixture_diff_index'] = 1 + weight * (pred_df['fixture_diff_index'] - 1)
    pred_df['predicted_points_adj'] = pred_df['predicted_points'] * pred_df['fixture_diff_index']
    return pred_df