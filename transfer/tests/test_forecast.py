"""The weekly forecast. No network."""
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "transfer"), str(ROOT / "midseason_draft")]
import predict_gw_scores as predict
import prepare
import two_speed
import wrangle_data_funcs as wrangle

POSITIONS = ["GK", "DEF", "MID", "FWD"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("tests must not use the network")
    monkeypatch.setattr(socket.socket, "connect", blocked)


# --- Fixture adjustment ---

def adjusted(**kwargs):
    """Three clubs whose full multipliers are 1.5, 1.0 and 0.5, with a 4-point player each."""
    difficulty = pd.DataFrame({"team": ["A", "B", "C"], "gw": 16, "opponent_team": ["X", "Y", "Z"],
                               **{f"fixture_diff_{pos}_multiplier": [1.5, 1.0, 0.5] for pos in POSITIONS}})
    players = pd.DataFrame({"team": ["A", "B", "C"], "position": ["MID", "GK", "FWD"], "predicted_points": 4.0})
    return wrangle.integrate_fixture_diff_index(players, difficulty.set_index(["team", "gw", "opponent_team"]), **kwargs)


@pytest.mark.parametrize("kwargs, multipliers", [
    ({}, [1.25, 1.0, 0.75]),
    ({"weight": 1.0}, [1.5, 1.0, 0.5]),
    ({"weight": 0}, [1.0, 1.0, 1.0]),
])
def test_fixture_weight(kwargs, multipliers):
    df = adjusted(**kwargs)
    assert df["fixture_diff_index"].tolist() == multipliers
    assert df["predicted_points_adj"].tolist() == [4 * m for m in multipliers]


def test_draft_board_keeps_its_own_model(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: commands.append(args))
    monkeypatch.setattr(prepare, "FORECAST_INFO", tmp_path / "info1.json")
    monkeypatch.setattr(prepare, "SKIP_ABSENCES_INFO", tmp_path / "info2.json")
    prepare.run_forecast(20)
    plain, skipping = commands
    for args in commands:
        assert args[args.index("--form") + 1] == "single"
        assert args[args.index("--fixture-weight") + 1] == "1.0"
        assert args[args.index("--transfers") + 1] == "off"
        assert Path(args[args.index("--output-dir") + 1]).is_absolute()
    assert "--skip-absences" not in plain and "--skip-absences" in skipping
    assert plain[plain.index("--output-dir") + 1] != skipping[skipping.index("--output-dir") + 1]


# --- Transfer features ---

@pytest.mark.parametrize("bought, sold, owners, expected", [
    (0, 100, 900, (100 / 1010, 0)),  # 1,000 owners before, plus 10 for the 10,000 managers
    (100, 0, 1100, (0, 100 / 1010)),
    (0, 0, 0, (0, 0)),
    (0, 900, 100, (0.5, 0)),
    (5000, 0, 5000, (0, 0.5)),
    (None, 100, 900, (0, 0)),
    (0, 100, None, (0, 0)),
])
def test_transfer_features(bought, sold, owners, expected):
    columns = [pd.Series([value], dtype=float) for value in (bought, sold, owners)]
    sell, buy = wrangle.get_transfer_features(*columns, managers=10_000)
    assert (sell[0], buy[0]) == pytest.approx(expected)


def test_double_gameweek_transfers_count_once():
    rows = [("a", 1, 0, 100, 900), ("a", 1, 0, 100, 900), ("b", 2, 0, 0, 14_100)]  # 15,000 picks: 1,000 managers
    df = pd.DataFrame(rows, columns=["name", "element", "transfers_in", "transfers_out", "selected"]).assign(gw=5)
    assert wrangle.add_transfer_features(df)["sell_gw"].tolist() == pytest.approx([100 / 1001, 100 / 1001, 0])


# --- The whole forecast, on a made-up season ---

CLUBS = [f"Club{n}" for n in range(1, 7)]
SQUAD = ["GK", "DEF", "DEF", "MID", "MID", "FWD"]
STATS = ["xP", "assists", "bonus", "bps", "clean_sheets", "creativity", "expected_assists", "expected_goal_involvements",
         "expected_goals", "expected_goals_conceded", "goals_conceded", "goals_scored", "ict_index", "influence",
         "own_goals", "penalties_missed", "penalties_saved", "red_cards", "saves", "starts", "threat", "value", "yellow_cards"]


def opponents(gw):
    """Round robin: club index -> (opponent index, at home)."""
    order = [0] + [1 + (n + gw) % 5 for n in range(5)]
    return {a: (b, home) for i in range(3) for a, b, home in ((order[i], order[5 - i], True), (order[5 - i], order[i], False))}


def make_season(year, n_gws):
    rng = np.random.default_rng(year)
    rows = []
    for gw in range(1, n_gws + 1):
        goals = rng.integers(0, 4, len(CLUBS))
        for club, (opponent, home) in opponents(gw).items():
            for n, position in enumerate(SQUAD):
                sold = int(rng.integers(0, 400))
                rows.append({"name": f"First{club} Last{n}", "element": club * 10 + n, "position": position, "team": CLUBS[club],
                             "gw": gw, "fixture": gw * 100 + min(club, opponent), "kickoff_time": f"2026-08-{gw:02d}T15:00:00Z",
                             "opponent_team": opponent + 1, "was_home": home, "minutes": 90,
                             "team_h_score": goals[club if home else opponent], "team_a_score": goals[opponent if home else club],
                             **{stat: rng.random() for stat in STATS}, "total_points": 6 - sold / 80 + rng.random(),
                             "transfers_in": 0, "transfers_out": sold, "transfers_balance": -sold, "selected": 1000})
    return pd.DataFrame(rows)


def bootstrap(next_gw):
    elements = [{"first_name": f"First{club}", "second_name": f"Last{n}", "transfers_in_event": 0,
                 "transfers_out_event": 900 if (club, n) == (0, 3) else 0, "selected_by_percent": "10.0"}
                for club in range(len(CLUBS)) for n in range(len(SQUAD))]
    return {"events": [{"id": gw, "is_next": gw == next_gw} for gw in range(1, 39)], "total_players": 10_000, "elements": elements}


class Response:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Runs the forecast for GW14-16. Returns the horizon table and the folder it wrote to."""
    names = {n + 1: club for n, club in enumerate(CLUBS)}
    venues = lambda gw, year: {CLUBS[club]: (CLUBS[opponent], int(home)) for club, (opponent, home) in opponents(gw).items()}
    strength = pd.DataFrame(1000, index=CLUBS, columns=[f"strength_{stat}_{venue}" for stat in ("overall", "attack", "defence")
                                                        for venue in ("home", "away")])
    monkeypatch.setattr(wrangle, "import_data_from_vastaav", make_season)
    monkeypatch.setattr(wrangle, "get_teamcodes", lambda year: names)
    monkeypatch.setattr(wrangle, "get_team_strength_df", lambda year: strength)
    monkeypatch.setattr(predict, "get_teamcodes", lambda year: names)
    monkeypatch.setattr(predict, "get_fixture_venues", venues)
    monkeypatch.setattr(predict, "get_live_fixture_rounds", lambda gw, year: [venues(gw, year)])
    monkeypatch.setattr(predict, "fetch_ownership_and_bootstrap", lambda league_id, session: (
        pd.DataFrame({"full_name": ["first0_last0"], "owner": [1]}), {"data": [{"id": 38}]}))

    def run(folder, *args, get=lambda *a, **k: Response(bootstrap(14))):
        monkeypatch.setattr(predict, "build_retry_session", lambda: SimpleNamespace(get=get))
        monkeypatch.setattr(sys, "argv", ["predict", "--pred-gw", "14", "--end-gw", "16", "--training-n-gws", "18",
                                          "--skip-eval", "--output-dir", str(tmp_path / folder), *args])
        predict.main()
        return pd.read_csv(tmp_path / folder / "predictions" / "predicted_horizon_gw14_to_16.csv").set_index("full_name").sort_index()
    return run


def test_training_rows_use_the_target_gameweeks_transfers(run):
    season = make_season(25, 18).set_index(["name", "gw"])
    df = predict.get_training_df([25], 18, "ewma", 0.6)
    assert len(df)
    for row in df[df["full_name"] == "first2_last1"].itertuples():
        target = season.loc[("First2 Last1", row.gw + 1)]
        managers = 1000 * len(CLUBS) * len(SQUAD) / 15
        assert row.total_points_nw == target["total_points"]
        assert row.sell == pytest.approx(min(target["transfers_out"] / (1000 + target["transfers_out"] + 0.001 * managers), 0.5))
        assert row.buy == 0


@pytest.mark.parametrize("form", ["single", "two-speed"])
def test_only_the_first_gameweek_changes(run, tmp_path, form):
    on, off = run("on", "--form", form), run("off", "--form", form, "--transfers", "off")
    old = list(off.columns)
    assert [c for c in on if c not in old] == [
        "gw14_predicted_points_no_transfers", "gw14_predicted_points_adj_no_transfers", "gw14_sell", "gw14_buy",
        "transfers_fetched_at"]
    for gw in (15, 16):
        for suffix in ("", "_adj"):
            assert on[f"gw{gw}_predicted_points{suffix}"].equals(off[f"gw{gw}_predicted_points{suffix}"])
    assert not np.allclose(on["gw14_predicted_points"], off["gw14_predicted_points"])
    for suffix in ("", "_adj"):
        assert on[f"gw14_predicted_points{suffix}_no_transfers"].equals(off[f"gw14_predicted_points{suffix}"])

    # The player being sold is marked down, and the contributions show it.
    sold = "first0_last3"
    assert on["gw14_sell"].idxmax() == sold and on.loc[sold, "gw14_sell"] == pytest.approx(900 / 1910)
    assert on.loc[sold, "gw14_predicted_points"] < on.loc[sold, "gw14_predicted_points_no_transfers"]
    parts = pd.read_csv(tmp_path / "on" / "feature_contributions" / "feature_contributions_gw14.csv").set_index("full_name")
    assert parts.loc[sold, "sell"] < 0
    total = "predicted_points" if form == "single" else "predicted_points_adj"
    assert parts.loc[sold, total] == pytest.approx(on.loc[sold, f"gw14_{total}"])
    simple = pd.read_csv(tmp_path / "on" / "predictions" / "predicted_gw14_simple.csv")
    assert list(simple) == list(pd.read_csv(tmp_path / "off" / "predictions" / "predicted_gw14_simple.csv"))


def failed_request(*args, **kwargs):
    raise requests.ConnectionError("no connection")


@pytest.mark.parametrize("get", [lambda *a, **k: Response(bootstrap(15)), failed_request, lambda *a, **k: Response({})])
def test_unusable_transfers_fall_back_with_a_warning(run, capsys, get):
    df = run("fallback", get=get)
    assert "WARNING: transfers NOT used" in capsys.readouterr().out
    pd.testing.assert_frame_equal(df, run("off", "--transfers", "off"))


def test_unmatched_and_duplicate_names_count_as_no_transfers(capsys):
    players = pd.DataFrame({"full_name": ["known", "twice", "missing"], "minutes": 90.0})
    transfers = pd.DataFrame({"full_name": ["known", "twice", "twice"], "sell": [0.2, 0.3, 0.4], "buy": 0.0})
    assert predict.attach_transfers(players, transfers)["sell"].tolist() == [0.2, 0, 0]
    assert "2 regular players" in capsys.readouterr().out


@pytest.mark.parametrize("stat, scale, position, ignored", [
    ("own_goals", 100_000, "GK", True),  # almost constant in training
    ("red_cards", 1, "GK", True),
    ("red_cards", 1, "DEF", False),
])
def test_rare_events_cannot_swamp_a_forecast(stat, scale, position, ignored):
    training_df = pd.concat([make_season(year, 18) for year in (24, 25)], ignore_index=True)
    training_df = training_df.rename(columns={"total_points": "total_points_nw"}).assign(
        ewma_total_points=1.0, ewma_team_goals=1.0, ewma_team_points=1.0, ewma_team_goals_nw_opponent=1.0,
        ewma_team_points_nw_opponent=1.0, sell=0.0, buy=0.0)
    training_df[stat] = training_df["total_points_nw"] / scale
    fitted = predict.fit_light_model(training_df, predict.get_features() + predict.TRANSFER_FEATURES, "elasticnet")
    club = training_df.head(len(SQUAD))
    forecast = lambda df: predict.predict_scores(df.copy(), *fitted)["predicted_points"].iloc[SQUAD.index(position)]
    assert (forecast(club.assign(**{stat: 0.6})) == forecast(club)) == ignored


# --- Two-speed ---

def two_speed_data(season_df):
    season_df = wrangle.add_team_data(season_df.assign(full_name=season_df["name"].map(wrangle.clean_name)))
    return season_df, {n + 1: club for n, club in enumerate(CLUBS)}


def test_features_and_their_smoothing():
    assert len(two_speed.ABILITY_STATS) == 24 and "xP" not in two_speed.FEATURES
    assert set(two_speed.PLAYER_FEATURES[:24]) == {f for f in predict.get_features() if f != "xP" and "ewma_team" not in f}
    season_df, _ = two_speed_data(make_season(25, 3))
    season_df["minutes"] = season_df["gw"].map({1: 90, 2: 0, 3: 30})
    last = two_speed.get_player_form(season_df).query("gw == 3").iloc[0]
    assert last["minutes"] == pytest.approx((90 * 0.81 + 0 * 0.9 + 30) / (0.81 + 0.9 + 1))
    assert last["fast_minutes"] == pytest.approx(90 * 0.16 + 30 * 0.6)
    assert last["mid_minutes"] == pytest.approx(90 * 0.49 + 30 * 0.3)
    assert last["last_minutes"] == 30


def with_matches(season_df, name, matches):
    """matches: gameweek -> values to set for one player, who otherwise has no cards."""
    season_df = season_df.copy()
    player = season_df["full_name"] == name
    season_df.loc[player, ["red_cards", "yellow_cards"]] = 0
    for gw, values in matches.items():
        season_df.loc[player & (season_df["gw"] == gw), list(values)] = list(values.values())
    return season_df


BANNED = "first2_last1"
OUT = {"minutes": 0, "starts": 0, "total_points": 0}


def missed_gws(matches, n_gws=38):
    season_df = with_matches(two_speed_data(make_season(25, n_gws))[0], BANNED, matches)
    # Shuffled, because the result must line up with the rows it was given.
    season_df = season_df.sample(frac=1, random_state=1)
    missed = two_speed.missed_through_ban(season_df)
    assert missed.index.equals(season_df.index) and missed.dtype == bool
    assert not missed[season_df["full_name"] != BANNED].any()
    return sorted(season_df.loc[missed, "gw"])


@pytest.mark.parametrize("n_missed", [1, 2, 3])
def test_form_after_a_red_card_ban_is_as_before_it(n_missed):
    season_df, names = two_speed_data(make_season(25, 10 + n_missed))
    season_df = with_matches(season_df, BANNED, {10: {"red_cards": 1}, **{11 + n: OUT for n in range(n_missed)}})
    strengths = two_speed.get_team_strengths(season_df, names)
    form = lambda df, gw: two_speed.take_snapshot(two_speed.get_player_form(df), strengths, gw)[0].loc[BANNED]
    after = form(season_df[~two_speed.missed_through_ban(season_df)], 11 + n_missed)
    pd.testing.assert_series_equal(after, form(season_df, 11))
    assert after["last_minutes"] == 90 and form(season_df, 11 + n_missed)["last_minutes"] == 0


@pytest.mark.parametrize("matches, expected", [
    ({10: {"red_cards": 1}, 11: OUT, 12: OUT, 13: OUT, 14: OUT}, [11, 12, 13]),  # then left out
    ({10: {"red_cards": 1}, 11: OUT, 13: OUT}, [11]),  # playing in GW12 ends the ban
    ({**{gw: {"yellow_cards": 1} for gw in (1, 2, 3, 4, 19)}, 20: OUT, 21: OUT}, [20]),
    ({**{gw: {"yellow_cards": 1} for gw in (1, 2, 3, 4, 20)}, 21: OUT}, []),
    ({**{gw: {"yellow_cards": 1} for gw in (*range(1, 10), 32)}, 33: OUT, 34: OUT, 35: OUT}, [33, 34]),
    ({**{gw: {"yellow_cards": 1} for gw in (*range(1, 10), 33)}, 34: OUT}, []),
    ({10: OUT, 11: OUT}, []),  # no cards
])
def test_matches_missed_through_a_ban(matches, expected):
    assert missed_gws(matches) == expected


def test_bans_change_only_the_player_form_of_the_two_speed_forecast(run, monkeypatch):
    """GW13 is missed after a red card in GW12. The other clubs and the training data do not change."""
    def season(year, n_gws):
        df = make_season(year, n_gws)
        if year != 27:
            return df
        df = with_matches(df.assign(full_name=df["name"].map(wrangle.clean_name)), BANNED, {12: {"red_cards": 1}, 13: OUT})
        return df.drop(columns="full_name")
    monkeypatch.setattr(wrangle, "import_data_from_vastaav", season)
    seen = []
    get_strengths = two_speed.get_team_strengths
    monkeypatch.setattr(two_speed, "get_team_strengths", lambda df, names: seen.append(len(df)) or get_strengths(df, names))

    fixed = run("fixed", "--transfers", "off")
    full_season = 13 * len(CLUBS) * len(SQUAD)
    assert seen[-1] == full_season
    single = run("single", "--form", "single", "--transfers", "off")
    ignore_bans = lambda df: pd.Series(False, index=df.index)
    monkeypatch.setattr(two_speed, "missed_through_ban", ignore_bans)
    old = run("old", "--transfers", "off")
    assert seen[-1] == full_season
    pd.testing.assert_frame_equal(fixed.drop(index=BANNED), old.drop(index=BANNED))
    points = [f"gw{gw}_predicted_points_adj" for gw in (14, 15, 16)]
    assert (fixed.loc[BANNED, points] != old.loc[BANNED, points]).all()

    monkeypatch.setattr(two_speed, "missed_through_ban", lambda df: pytest.fail("single does not look at bans"))
    pd.testing.assert_frame_equal(single, run("single again", "--form", "single", "--transfers", "off"))


# --- Long absences ---

def absent_gws(minutes_by_gw, n_gws=16):
    season_df = with_matches(two_speed_data(make_season(25, n_gws))[0], BANNED,
                             {gw: {"minutes": minutes} for gw, minutes in minutes_by_gw.items()})
    season_df = season_df.sample(frac=1, random_state=1)
    missed = wrangle.missed_long_absence(season_df)
    assert missed.index.equals(season_df.index) and missed.dtype == bool
    assert not missed[season_df["full_name"] != BANNED].any()
    return sorted(season_df.loc[missed, "gw"])


@pytest.mark.parametrize("minutes, expected", [
    ({8: 0, 9: 0, 10: 0}, [8, 9, 10]),
    ({8: 0, 9: 0}, []),
    ({14: 0, 15: 0, 16: 0}, [14, 15, 16]),  # still out
    ({**{gw: 59 for gw in range(1, 8)}, 8: 0, 9: 0, 10: 0}, []),  # a substitute
    ({1: 0, 2: 0, 3: 0, 4: 0}, []),  # no form before it
    ({3: 0, 4: 0, 5: 0}, []),  # only 2 matches before it
    ({4: 0, 5: 0, 6: 0}, [4, 5, 6]),
    ({5: 0, 6: 0, 7: 0, 13: 0, 14: 0, 15: 0}, [5, 6, 7, 13, 14, 15]),
])
def test_long_absences(minutes, expected):
    assert absent_gws(minutes) == expected


def test_skip_absences_changes_only_the_form_of_players_with_one(run, monkeypatch):
    """GW10-13 are missed. The form should be as after GW9, with the team columns still from GW13."""
    def season(year, n_gws):
        df = make_season(year, n_gws)
        if year != 27:
            return df
        df = with_matches(df.assign(full_name=df["name"].map(wrangle.clean_name)), BANNED, {gw: OUT for gw in range(10, 14)})
        return df.drop(columns="full_name")
    monkeypatch.setattr(wrangle, "import_data_from_vastaav", season)

    plain, opponents_plain = predict.build_prediction_snapshot(27, 14, "ewma", 0.1)
    skipping, opponents_skipping = predict.build_prediction_snapshot(27, 14, "ewma", 0.1, skip_absences=True)
    before, _ = predict.build_prediction_snapshot(27, 10, "ewma", 0.1)
    pd.testing.assert_frame_equal(opponents_plain, opponents_skipping)
    is_absent = plain["full_name"] == BANNED
    pd.testing.assert_frame_equal(plain[~is_absent], skipping[~is_absent])
    form = [{"total_points": "ewma_total_points"}.get(col, col) for col in wrangle.PLAYER_VALUE_COLS]
    pd.testing.assert_frame_equal(plain.drop(columns=form), skipping.drop(columns=form))
    now, then = (df.set_index("full_name").loc[BANNED, form].astype(float) for df in (skipping, before))
    pd.testing.assert_series_equal(now, then)
    assert now["minutes"] == 90 and plain.set_index("full_name").loc[BANNED, "minutes"] < 90

    options = ["--form", "single", "--alpha", "0.1", "--transfers", "off"]
    skipped = run("skip", *options, "--skip-absences")
    monkeypatch.setattr(wrangle, "missed_long_absence", lambda df: pytest.fail("only used with --skip-absences"))
    normal = run("normal", *options)
    pd.testing.assert_frame_equal(skipped.drop(index=BANNED), normal.drop(index=BANNED))
    assert skipped.loc[BANNED, "gw14_predicted_points"] != normal.loc[BANNED, "gw14_predicted_points"]


@pytest.mark.parametrize("options", [[], ["--form", "single", "--avg-type", "rolling"]])
def test_skip_absences_needs_single_and_ewma(monkeypatch, capsys, options):
    monkeypatch.setattr(sys, "argv", ["predict", "--pred-gw", "14", "--skip-absences", *options])
    with pytest.raises(SystemExit):
        predict.parse_args()
    assert "--skip-absences can only be used with" in capsys.readouterr().err


def test_team_strength():
    season_df, names = two_speed_data(make_season(25, 1))
    strengths = two_speed.get_team_strengths(season_df, names).set_index("team")
    opponent, _ = opponents(1)[0]
    for club, other in ((0, opponent), (opponent, 0)):
        rows = season_df[season_df["team"] == CLUBS[club]]
        attack = 0.7 * rows["expected_goals"].sum() + 0.3 * rows["team_goals"].iloc[0]
        assert strengths.loc[CLUBS[club], "attack"] == pytest.approx(attack)
        assert strengths.loc[CLUBS[other], "defence"] == pytest.approx(attack)  # higher is worse


def test_future_matches_do_not_change_earlier_features():
    season_df, names = two_speed_data(make_season(25, 14))
    changed = season_df.copy()
    changed.loc[changed["gw"] >= 13, ["minutes", "expected_goals", "total_points", "team_goals", "starts"]] = 50.0
    snapshots = [two_speed.take_snapshot(two_speed.get_player_form(df), two_speed.get_team_strengths(df, names), 13)
                 for df in (season_df, changed)]
    for before, after in zip(*snapshots):
        pd.testing.assert_frame_equal(before, after)
    # A training row for a GW13 match may only see that match's points.
    rows = [two_speed.get_season_training_df(df, names).query("gw == 12")[two_speed.FEATURES] for df in (season_df, changed)]
    assert len(rows[0])
    pd.testing.assert_frame_equal(*rows)


def test_training_rows_use_the_next_opponent_and_venue():
    season_df, names = two_speed_data(make_season(25, 18))
    strengths = two_speed.get_team_strengths(season_df, names).set_index(["team", "gw"])
    df = two_speed.get_season_training_df(season_df, names)
    points = season_df.set_index(["full_name", "gw"])
    assert sorted(df["gw"].unique()) == list(range(11, 18))
    for row in df[df["full_name"] == "first2_last1"].itertuples():
        opponent, home = opponents(row.gw + 1)[2]
        assert row.home == home
        assert row.total_points_nw == points.loc[("first2_last1", row.gw + 1), "total_points"]
        # Every club plays every week, so strength before the next match is strength after this one.
        assert (row.own_attack, row.own_defence) == tuple(strengths.loc[(CLUBS[2], row.gw), ["attack", "defence"]])
        assert (row.opp_attack, row.opp_defence) == tuple(strengths.loc[(CLUBS[opponent], row.gw), ["attack", "defence"]])
        target = points.loc[("first2_last1", row.gw + 1)]
        assert row.sell == pytest.approx(min(target["transfers_out"] / (1000 + target["transfers_out"] + 2.4), 0.5))


def test_club_without_a_match_last_week_keeps_its_strengths():
    season_df, names = two_speed_data(make_season(25, 12))
    fixture = season_df.query("gw == 12 and team == 'Club1'")["fixture"].iloc[0]
    season_df = season_df[season_df["fixture"] != fixture]
    strengths = two_speed.get_team_strengths(season_df, names)
    _, latest = two_speed.take_snapshot(two_speed.get_player_form(season_df), strengths, 13)
    assert set(latest.index) == set(CLUBS) and latest.notna().all().all()
    assert latest.loc["Club1", "attack"] == strengths.query("team == 'Club1' and gw == 11")["attack"].iloc[0]


def test_two_speed_outputs(run, tmp_path):
    two, single = run("two"), run("single", "--form", "single")
    assert set(two.columns) - set(single.columns) == {"gw14_matches", "gw15_matches", "gw16_matches"}
    assert set(single.columns) <= set(two.columns)
    folder = "predictions/predicted_gw15.csv"
    new, old = pd.read_csv(tmp_path / "two" / folder), pd.read_csv(tmp_path / "single" / folder)
    assert set(old.columns) <= set(new.columns)
    assert (tmp_path / "two" / "fixture_difficulty" / "fixture_difficulty_gw15.csv").exists()
    # The fixture is in the model, so the ratio describes it rather than being applied on top.
    expected = (new["predicted_points_adj"] / new["predicted_points"]).where(new["predicted_points"] >= 0.1, 1)
    assert new["fixture_diff_index"].tolist() == pytest.approx(expected.tolist())
    assert not np.allclose(new["predicted_points_adj"], new["predicted_points"])


# --- Double and blank gameweeks ---

def change_fixtures(monkeypatch, by_gw):
    """by_gw: gameweek -> its list of rounds, for the weeks that differ from the round robin."""
    usual = predict.get_live_fixture_rounds
    monkeypatch.setattr(predict, "get_live_fixture_rounds", lambda gw, year: by_gw.get(gw) or usual(gw, year))


def match(home, away):
    return {home: (away, 1), away: (home, 0)}


@pytest.mark.parametrize("transfers", ["on", "off"])
def test_double_gameweek_is_the_sum_of_both_matches(run, tmp_path, monkeypatch, transfers):
    first = {**match("Club1", "Club2"), **match("Club3", "Club4"), **match("Club5", "Club6")}
    second = match("Club3", "Club1")
    columns = [f"gw14_predicted_points{adj}{suffix}" for adj in ("", "_adj")
               for suffix in (("", "_no_transfers") if transfers == "on" else ("",))]
    results = {}
    for name, rounds in (("one", [first]), ("other", [second]), ("both", [first, second])):
        with monkeypatch.context() as patch:
            change_fixtures(patch, {14: rounds})
            results[name] = run(name, "--transfers", transfers)
    one, other, both = results["one"], results["other"], results["both"]
    twice = both["team"].isin(["Club1", "Club3"])
    assert twice.sum() == 12 and both.index.is_unique and len(both) == 36
    for column in columns:
        np.testing.assert_allclose(both.loc[twice, column], (one[column] + other[column])[twice])
        np.testing.assert_allclose(both.loc[~twice, column], one.loc[~twice, column])
    assert both["gw14_matches"].tolist() == [2 if t else 1 for t in twice]
    assert both["gw15_predicted_points_adj"].equals(one["gw15_predicted_points_adj"])

    week = pd.read_csv(tmp_path / "both" / "predictions" / "predicted_gw14.csv").set_index("full_name")
    assert week.index.is_unique
    expected = (week["predicted_points_adj"] / week["predicted_points"]).where(week["predicted_points"] >= 0.1, 1)
    np.testing.assert_allclose(week["fixture_diff_index"], expected)
    parts = pd.read_csv(tmp_path / "both" / "feature_contributions" / "feature_contributions_gw14.csv").set_index("full_name")
    assert parts.index.is_unique
    np.testing.assert_allclose(parts["predicted_points_adj"], week["predicted_points_adj"][parts.index])
    np.testing.assert_allclose(parts.drop(columns=["position", "team", "predicted_points_adj"]).sum(axis=1),
                               parts["predicted_points_adj"])


def test_blank_gameweek_has_no_forecast_and_no_matches(run, monkeypatch):
    change_fixtures(monkeypatch, {15: [{**match("Club1", "Club2"), **match("Club3", "Club4")}]})
    df = run("blank")
    blank = df["team"].isin(["Club5", "Club6"])
    assert df.loc[blank, "gw15_predicted_points"].isna().all() and (df.loc[blank, "gw15_matches"] == 0).all()
    assert df.loc[~blank, "gw15_predicted_points"].notna().all() and (df.loc[~blank, "gw15_matches"] == 1).all()


def test_single_form_never_uses_the_second_match(run, monkeypatch):
    before = run("before", "--form", "single")
    monkeypatch.setattr(predict, "get_live_fixture_rounds", lambda gw, year: pytest.fail("single counts one match a week"))
    pd.testing.assert_frame_equal(before.drop(columns="transfers_fetched_at"),
                                  run("after", "--form", "single").drop(columns="transfers_fetched_at"))


def test_live_fixture_rounds(monkeypatch):
    fixture = lambda event, home, away, day: {"event": event, "team_h": home, "team_a": away,
                                              "kickoff_time": day and f"2027-02-{day}T15:00:00Z"}
    fixtures = [fixture(24, 3, 1, "20"), fixture(24, 1, 2, "16"), fixture(24, 3, 4, "17"), fixture(25, 1, 4, "23"),
                fixture(None, 2, 4, None)]
    monkeypatch.setattr(wrangle, "get_teamcodes", lambda year: {1: "A", 2: "B", 3: "C", 4: "D"})
    monkeypatch.setattr(wrangle.requests, "get", lambda url, timeout: Response(fixtures))
    assert wrangle.get_live_fixture_rounds(24, 27) == [
        {"A": ("B", 1), "B": ("A", 0), "C": ("D", 1), "D": ("C", 0)}, {"C": ("A", 1), "A": ("C", 0)}]
    assert wrangle.get_live_fixture_rounds(25, 27) == [wrangle.get_fixture_venues(25, 27)]
    assert wrangle.get_live_fixture_rounds(26, 27) == [{}]


@pytest.mark.parametrize("option", [["--alpha", "0.6"], ["--rolling-gws", "4"], ["--avg-type", "ewma"], ["--fixture-weight", "0"]])
def test_single_only_options(monkeypatch, capsys, option):
    monkeypatch.setattr(sys, "argv", ["predict", "--pred-gw", "14", *option])
    with pytest.raises(SystemExit):
        predict.parse_args()
    assert f"{option[0]} can only be used with --form single" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["predict", "--pred-gw", "14", "--form", "single", *option])
    assert predict.parse_args().form == "single"


def test_single_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["predict", "--pred-gw", "14", "--form", "single"])
    args = predict.parse_args()
    assert (args.alpha, args.rolling_gws, args.avg_type, args.fixture_weight) == (0.6, 4, "ewma", 0.5)


def test_fixture_venues(monkeypatch):
    fixtures = [{"event": 14, "team_h": 1, "team_a": 2}, {"event": 15, "team_h": 2, "team_a": 1}]
    monkeypatch.setattr(wrangle, "get_teamcodes", lambda year: {1: "A", 2: "B"})
    monkeypatch.setattr(wrangle.requests, "get", lambda url, timeout: Response(fixtures))
    assert wrangle.get_fixture_venues(14, 27) == {"A": ("B", 1), "B": ("A", 0)}
    assert wrangle.get_fixture_dict(15, 27) == {"A": "B", "B": "A"}
