"""Features for the two-speed model: a long memory for how good a player is, a short one for
whether he will play, and the strength of both teams in the match being predicted."""
import pandas as pd

import wrangle_data_funcs as wrangle

ABILITY_STATS = ['assists', 'bonus', 'bps', 'clean_sheets', 'creativity', 'expected_assists',
                 'expected_goal_involvements', 'expected_goals', 'expected_goals_conceded', 'goals_conceded',
                 'goals_scored', 'ict_index', 'influence', 'minutes', 'own_goals', 'penalties_missed',
                 'penalties_saved', 'red_cards', 'saves', 'starts', 'threat', 'total_points', 'value', 'yellow_cards']
PLAYING_TIME_FEATURES = ['fast_minutes', 'fast_starts', 'mid_minutes', 'last_minutes']
FIXTURE_FEATURES = ['own_attack', 'own_defence', 'opp_attack', 'opp_defence', 'home']
# xP is left out because it is zero for 27 of the 38 gameweeks in the public 2025-26 data.
PLAYER_FEATURES = [{'total_points': 'ewma_total_points'}.get(stat, stat) for stat in ABILITY_STATS] + PLAYING_TIME_FEATURES
FEATURES = PLAYER_FEATURES + FIXTURE_FEATURES

SLOW, MID, FAST = 0.1, 0.3, 0.6


def smooth(df, group, columns, alpha, adjust):
    return df.groupby(group, group_keys=False)[columns].apply(lambda x: x.ewm(alpha=alpha, adjust=adjust).mean())


def missed_through_ban(season_df):
    """True for each match a player missed through suspension, worked out from his cards.
    After a red card: up to 3 matches in a row with 0 minutes. After a 5th yellow by GW19: 1.
    After a 10th by GW32: 2. Playing ends the ban."""
    df = season_df.sort_values(['full_name', 'gw', 'kickoff_time'])
    missed = pd.Series(False, index=df.index)
    for _, rows in df.groupby('full_name'):
        left = yellows = 0
        for row in rows[['minutes', 'red_cards', 'yellow_cards', 'gw']].itertuples():
            if left and row.minutes == 0:
                missed[row.Index] = True
                left -= 1
            else:
                left = 0
            before, yellows = yellows, yellows + row.yellow_cards
            if row.red_cards:
                left = 3
            elif before < 5 <= yellows and row.gw <= 19:
                left = 1
            elif before < 10 <= yellows and row.gw <= 32:
                left = 2
    return missed.reindex(season_df.index)


def get_player_form(season_df):
    """One row per player and match, in order, with their form after that match."""
    df = season_df.sort_values(['full_name', 'gw', 'kickoff_time']).reset_index(drop=True)
    form_df = df[['full_name', 'gw', 'position', 'fixture', 'total_points']].copy()
    form_df['home'] = wrangle.get_was_home_bool(df).astype(int)
    form_df[PLAYER_FEATURES[:len(ABILITY_STATS)]] = smooth(df, 'full_name', ABILITY_STATS, SLOW, adjust=True)
    form_df[['fast_minutes', 'fast_starts']] = smooth(df, 'full_name', ['minutes', 'starts'], FAST, adjust=False)
    form_df['mid_minutes'] = smooth(df, 'full_name', ['minutes'], MID, adjust=False)['minutes']
    form_df['last_minutes'] = df['minutes']
    return form_df


def get_team_strengths(season_df, team_names):
    """One row per team and match, in order, with the team's strength after that match (attack,
    defence) and before it (attack_before, defence_before). Higher defence is worse: it is what
    opponents create and score."""
    df = season_df.assign(home=wrangle.get_was_home_bool(season_df).astype(int))
    sides = df.groupby(['gw', 'fixture', 'home'], as_index=False).agg(
        kickoff_time=('kickoff_time', 'first'), opponent=('opponent_team', 'first'),
        goals=('team_goals', 'first'), expected_goals=('expected_goals', 'sum'))
    sides['match_attack'] = 0.7 * sides['expected_goals'] + 0.3 * sides['goals']
    # A team is named from its opponent's rows: the team column can be wrong for players who moved.
    other = sides[['fixture', 'home', 'opponent', 'match_attack']].rename(
        columns={'opponent': 'team', 'match_attack': 'match_defence'})
    other['home'] = 1 - other['home']
    sides = sides.merge(other, on=['fixture', 'home'])
    sides['team'] = sides['team'].map(team_names)
    sides = sides.sort_values(['team', 'gw', 'kickoff_time']).reset_index(drop=True)
    sides[['attack', 'defence']] = smooth(sides, 'team', ['match_attack', 'match_defence'], SLOW, adjust=True)
    sides[['attack_before', 'defence_before']] = sides.groupby('team')[['attack', 'defence']].shift(1)
    return sides[['team', 'gw', 'fixture', 'home', 'attack', 'defence', 'attack_before', 'defence_before']]


def get_season_training_df(season_df, team_names):
    """Each row is a player's form after one match, and the points, transfers, venue and teams of
    their next one."""
    season_df = wrangle.add_transfer_features(season_df.copy())
    form_df = get_player_form(season_df)
    transfers = season_df.drop_duplicates(['full_name', 'gw']).set_index(['full_name', 'gw'])[['sell_gw', 'buy_gw']]
    form_df = form_df.join(transfers, on=['full_name', 'gw'])
    following = form_df.groupby('full_name')[['total_points', 'fixture', 'home', 'sell_gw', 'buy_gw']].shift(-1)
    df = form_df.drop(columns=['total_points', 'fixture', 'home', 'sell_gw', 'buy_gw']).assign(
        total_points_nw=following['total_points'], fixture=following['fixture'], home=following['home'],
        sell=following['sell_gw'], buy=following['buy_gw']).dropna(subset=['total_points_nw'])

    strengths = get_team_strengths(season_df, team_names)[['fixture', 'home', 'attack_before', 'defence_before']]
    df = df.merge(strengths.rename(columns={'attack_before': 'own_attack', 'defence_before': 'own_defence'}),
                  on=['fixture', 'home'], how='left')
    opponents = strengths.assign(home=1 - strengths['home'])
    df = df.merge(opponents.rename(columns={'attack_before': 'opp_attack', 'defence_before': 'opp_defence'}),
                  on=['fixture', 'home'], how='left')
    # The same rows as the single-speed model.
    scorers = df.groupby('full_name')['total_points_nw'].sum().loc[lambda points: points > 0].index
    return df[(df['gw'] > 10) & df['full_name'].isin(scorers)]


def get_training_df(training_years, n_gws):
    return pd.concat([get_season_training_df(wrangle.get_gw_df(n_gws, year), wrangle.get_teamcodes(year)).assign(year=year + 2000)
                      for year in training_years], ignore_index=True)


def take_snapshot(form_df, strengths_df, anchor_gw):
    """(each player's form, each team's strength) after their latest match before anchor_gw,
    indexed by name. A team with no match last week keeps its earlier strength."""
    latest = lambda df, key: df[df['gw'] < anchor_gw].drop_duplicates(key, keep='last').set_index(key)
    return latest(form_df, 'full_name')[PLAYER_FEATURES], latest(strengths_df, 'team')[['attack', 'defence']]


def attach_features(prediction_df, player_form, team_strengths, home_by_team):
    """Adds the features to rows that already have team and team_name_nw_opponent, replacing the
    single-speed columns of the same name."""
    prediction_df = prediction_df.copy()
    for feature in PLAYER_FEATURES:
        prediction_df[feature] = prediction_df['full_name'].map(player_form[feature])
    for side, column in (('own', 'team'), ('opp', 'team_name_nw_opponent')):
        for stat in ('attack', 'defence'):
            prediction_df[f'{side}_{stat}'] = prediction_df[column].map(team_strengths[stat])
    prediction_df['home'] = prediction_df['team'].map(home_by_team)
    return prediction_df


def neutral_fixture(prediction_df, team_strengths):
    """The same players against an average opponent, at neither home nor away."""
    return prediction_df.assign(opp_attack=team_strengths['attack'].mean(), opp_defence=team_strengths['defence'].mean(), home=0.5)
