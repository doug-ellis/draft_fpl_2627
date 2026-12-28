import json

import pandas as pd
import pytest

import draft_logic as logic
import prepare


def fixture(fixture_id, event, home=1, away=2, finished=True, provisional=True):
    return {"id": fixture_id, "event": event, "team_h": home, "team_a": away, "finished": finished,
            "finished_provisional": provisional, "team_h_score": 2, "team_a_score": 1}


def write_gw(folder, gw, fixture_ids, minutes=1980, home_score=2):
    pd.DataFrame([{"name": "A", "element": 1, "fixture": i, "minutes": minutes, "team_h_score": home_score,
                   "team_a_score": 1} for i in fixture_ids]).to_csv(folder / f"gw{gw}.csv", index=False)


def test_complete_gameweek(tmp_path):
    fixtures = [fixture(1, 1), fixture(2, 1, finished=False)]  # match 2 is only provisionally finished
    write_gw(tmp_path, 1, [1, 2])
    assert prepare.check_gameweek(1, fixtures, tmp_path) == []


@pytest.mark.parametrize("written, message", [
    (None, "not scraped"),
    ({"fixture_ids": [1]}, "match 2 missing"),
    ({"fixture_ids": [1, 2], "minutes": 900}, "900 player-minutes"),
    ({"fixture_ids": [1, 2], "home_score": 0}, "score differs"),
])
def test_partial_gameweek(tmp_path, written, message):
    if written:
        write_gw(tmp_path, 1, **written)
    assert message in "; ".join(prepare.check_gameweek(1, [fixture(1, 1), fixture(2, 1)], tmp_path))


def test_anchor_choice(tmp_path):
    fixtures = [fixture(gw, gw) for gw in range(1, 20)]
    for gw in range(1, 19):
        write_gw(tmp_path, gw, [gw])
    assert prepare.choose_anchor(None, fixtures, tmp_path) == 19
    write_gw(tmp_path, 19, [19])
    assert prepare.choose_anchor(None, fixtures, tmp_path) == 20
    assert prepare.choose_anchor(17, fixtures, tmp_path) == 17
    prepare.check_scraped_data(20, fixtures, tmp_path)
    (tmp_path / "gw18.csv").unlink()
    with pytest.raises(SystemExit, match="GW18: not scraped"):
        prepare.check_scraped_data(20, fixtures, tmp_path)


def test_fixture_warnings():
    fixtures = [fixture(gw, gw) for gw in range(20, 39) if gw != 30] + [fixture(99, 25), fixture(98, None)]
    notes = prepare.warn_about_fixtures(fixtures, {1: "A", 2: "B"})
    assert len(notes) == 5
    assert "GW30: A have no match" in notes and "GW25: B have 2 matches (forecast counts 1)" in notes


def live(*rows):
    df = pd.DataFrame(rows, columns=["player_id", "code", "full_name", "club", "position"])
    df["key"] = df["full_name"].str.lower().str.replace(" ", "_")
    return df


def forecast(*rows):
    df = pd.DataFrame(rows, columns=["full_name", "team", "position"])
    for gw in range(19, 39):
        df[f"gw{gw}_predicted_points"] = df[f"gw{gw}_predicted_points_adj"] = 1.0
    return df


def test_matching():
    live_df = live((1, 11, "Same Name", "A", "MID"), (2, 12, "Moved Man", "B", "MID"),
                   (3, 13, "New Spelling", "A", "DEF"), (4, 14, "New Signing", "A", "FWD"))
    forecast_df = forecast(("same_name", "A", "MID"), ("moved_man", "A", "FWD"), ("old_spelling", "A", "DEF"),
                           ("sam_name", "A", "MID"), ("gone", "A", "MID"))
    df, report = prepare.match_forecast(live_df, forecast_df, {"old_spelling": 13, "sam_name": 11, "gone": 99})
    assert df["ros_points"].tolist() == [19, 19, 19, 0]
    assert df["no_forecast"].tolist() == [False, False, False, True]
    assert df.loc[1, ["club", "position"]].tolist() == ["B", "MID"]
    text = "\n".join(report)
    for expected in ("Changed: Moved Man is now B MID", "matched to New Spelling by player code",
                     "old spelling of Same Name", "gone (A, 19.0 points): NOT IN THE DRAFT GAME",
                     "No forecast: New Signing"):
        assert expected in text


def test_duplicate_names_need_unique_club_and_position():
    live_df = live((1, 11, "Two Men", "A", "MID"), (2, 12, "Two Men", "B", "DEF"))
    df, report = prepare.match_forecast(live_df, forecast(("two_men", "B", "DEF")), {})
    assert df["ros_points"].tolist() == [0, 19]
    assert any("Duplicate name" in line for line in report)
    _, report = prepare.match_forecast(live_df, forecast(("two_men", "C", "DEF")), {})
    assert any("NOT MATCHED" in line for line in report)


def test_unavailable_players_score_zero():
    df = pd.DataFrame({"status": ["a", "i", "u", "u"], "ros_points": [5.0] * 4, "full_name": list("abcd"),
                       "news": ["", "Knee injury", "Has joined Como permanently", "not included in squad."]})
    df, unclear = prepare.zero_unavailable(df)
    assert df["ros_points"].tolist() == [5, 5, 0, 0]
    assert unclear["full_name"].tolist() == ["d"]


def test_failed_standings_removes_old_order(tmp_path, monkeypatch):
    path = tmp_path / "pick_order.json"
    path.write_text("{}")
    monkeypatch.setattr(prepare, "load_standings", lambda: pd.DataFrame({"owner_name": ["Doug"], "rank": [1]}))
    with pytest.raises(SystemExit, match="--order"):
        prepare.save_pick_order(path)
    assert not path.exists()


# --- Long absences ---

OUT8 = [0] * 8


def season(**players):
    """name -> (price, minutes per gameweek). 60+ minutes is a start."""
    return pd.DataFrame([{"full_name": name, "gw": gw, "kickoff_time": f"2026-{gw:02d}", "minutes": m,
                          "starts": int(m >= 60), "value": price * 10 if gw == len(minutes) else 100}
                         for name, (price, minutes) in players.items() for gw, m in enumerate(minutes, start=1)])


def adjust(season_df, forecast_points=38.0, skip_points=76.0, overrides=(), statuses=None):
    """Runs the rule in the same order as main(). Returns the board by name."""
    names = list(season_df["full_name"].unique())
    board_df = pd.DataFrame({"player_id": range(1, len(names) + 1), "name": names, "full_name": names,
                             "forecast_name": names, "ros_points": forecast_points, "news": "",
                             "status": [(statuses or {}).get(name, "a") for name in names]})
    skip_df = pd.DataFrame({"full_name": names})
    for gw in logic.ROS_GWS:
        skip_df[f"gw{gw}_predicted_points"] = skip_df[f"gw{gw}_predicted_points_adj"] = skip_points / 19
    board_df = prepare.add_absences(board_df, prepare.summarise_absences(season_df), skip_df)
    board_df, _ = prepare.zero_unavailable(logic.apply_absence_credit(board_df))
    overrides_df = pd.DataFrame(overrides, columns=["player_id", "name", "games_missed", "ros_points", "note"])
    board_df = logic.apply_no_start_penalty(board_df, overrides_df["player_id"])
    return logic.apply_overrides(board_df, overrides_df).set_index("name")


def test_absence_summary():
    df = prepare.summarise_absences(season(
        back=(7.5, [90] * 7 + OUT8 + [20, 0, 90, 90]), out=(9.4, [90, 0, 90, 90, 90] + [0] * 9),
        twice=(6.0, [90] * 5 + [0] * 3 + [90] * 5 + [0] * 4 + [15]), regular=(5.0, [90] * 19)))
    assert list(df.index) == ["back", "out", "twice"]
    assert df.loc["back"].tolist() == [7.5, 8, 4, 2, 7]
    assert df.loc["out"].tolist() == [9.4, 9, 0, 0, 4]
    assert df.loc["twice"].tolist() == [6.0, 4, 1, 0, 10]  # the latest one


@pytest.mark.parametrize("price, credit", [(4.0, 0), (4.5, 0), (5.5, 0.5), (6.5, 1), (9.4, 1)])
def test_credit_by_price(price, credit):
    p = adjust(season(a=(price, [90] * 5 + OUT8 + [90] * 10))).loc["a"]  # back for 10 matches
    assert p["credit"] == pytest.approx(credit)
    assert p["ros_points"] == pytest.approx(38 + 38 * credit)
    assert bool(p["return_note"]) == (credit > 0)


def test_players_without_a_long_absence_are_unchanged():
    df = adjust(season(regular=(9.0, [90] * 12), short=(9.0, [90] * 10 + [0, 0]), sub=(9.0, [20] * 8 + [0] * 4)),
                forecast_points=0.1 + 0.2)
    assert (df["ros_points"] == 0.1 + 0.2).all() and (df["return_note"] == "").all()


def test_penalty_for_no_starts():
    df = adjust(season(out=(6.5, [90] * 7 + OUT8), sub=(6.5, [90] * 7 + OUT8 + [20, 0]),
                       started=(6.5, [90] * 7 + OUT8 + [90, 20]), cheap=(4.5, [90] * 7 + OUT8)))
    assert df["ros_points"].tolist() == pytest.approx([64, 72, 76, 32])
    assert df["return_note"].tolist() == [
        "missed 8, still out, £6.5m: 38.0 -> 76.0, less 3 games = 64.0",
        "missed 8, 2 back (0 starts), £6.5m: 38.0 -> 76.0, less 1 game = 72.0",
        "missed 8, 2 back (1 start), £6.5m: 38.0 -> 76.0",
        "missed 8, still out, £4.5m: 38.0 -> 38.0, less 3 games = 32.0"]


def test_overrides_replace_the_penalty():
    absent = (6.5, [90] * 7 + OUT8)
    df = adjust(season(a=absent, b=absent, c=absent, d=absent),
                overrides=[(1, "a", 0, None, ""), (2, "b", 5, None, ""), (3, "c", None, 40, "")])
    assert df["ros_points"].tolist() == pytest.approx([76, 76 * 14 / 19, 40, 64])
    assert "less" not in "".join(df["return_note"][:3])


def test_credit_never_lowers_a_player():
    p = adjust(season(a=(9.0, [90] * 7 + OUT8 + [90])), skip_points=19.0).loc["a"]
    assert p["ros_points"] == 38 and p["return_note"] == ""


def test_absent_player_who_left_the_league_scores_zero():
    p = adjust(season(a=(9.0, [90] * 7 + OUT8)), statuses={"a": "u"}).loc["a"]
    assert p["ros_points"] == 0 and p["return_note"] == ""


def test_only_this_seasons_data_is_read(monkeypatch):
    paths = []

    def read_csv(path, **kwargs):
        paths.append(str(path))
        return pd.DataFrame({"name": ["A B"], "minutes": [90], "value": [50], "was_home": [True], "team_h_score": [1],
                             "team_a_score": [0], "starts": [1], "kickoff_time": ["x"]})
    monkeypatch.setattr(pd, "read_csv", read_csv)
    prepare.summarise_absences(prepare.get_gw_df(16, prepare.PRED_YEAR))
    assert len(paths) == 16 and all("2026-27" in path for path in paths)


def test_forecast_name_is_the_one_in_the_scraped_data():
    live_df = live((1, 11, "New Spelling", "A", "DEF"), (2, 12, "New Signing", "A", "FWD"))
    df, _ = prepare.match_forecast(live_df, forecast(("old_spelling", "A", "DEF")), {"old_spelling": 11})
    assert df.loc[0, "forecast_name"] == "old_spelling" and pd.isna(df.loc[1, "forecast_name"])


def test_absence_lists(capsys):
    rows = [{"player_id": p * 100 + i, "name": f"{pos}{i}", "position": pos, "ros_points": 100.0 - i, "status": "a",
             "override_note": "", "return_note": "", "credit": None}
            for p, pos in enumerate(logic.POSITIONS) for i in range(60)]
    before_df = logic.compute_vor(pd.DataFrame(rows))
    facts = {"price": 7.5, "missed": 8, "back": 4, "starts": 3, "played_before": 7, "games_off": 0}
    rows[50] |= facts | {"ros_points": 95.0, "credit": 1.0, "forecast": 50.0, "skip_points": 95.0, "return_note": "x"}
    rows[110] |= facts | {"price": 4.5, "played_before": 9, "credit": 0.0, "forecast": 50.0, "skip_points": 99.0}
    rows[111] |= facts | {"price": 4.5, "credit": 0.0, "forecast": 49.0, "skip_points": 49.5}
    prepare.print_absences(logic.compute_vor(pd.DataFrame(rows)), before_df)
    adjusted, not_adjusted = capsys.readouterr().out.split("Not adjusted")
    assert "GK50" in adjusted and "short record" in adjusted and "DEF" not in adjusted
    assert "DEF50" in not_adjusted and "DEF51" not in not_adjusted and "GK50" not in not_adjusted
    assert "short record" not in not_adjusted


def test_reuse_needs_both_forecasts_from_the_same_run(tmp_path, monkeypatch):
    first, second = tmp_path / "1.json", tmp_path / "2.json"
    monkeypatch.setattr(prepare, "FORECAST_INFO", first)
    monkeypatch.setattr(prepare, "SKIP_ABSENCES_INFO", second)
    info = lambda gw: json.dumps({"anchor_gw": gw, "alpha": prepare.ALPHA, "created": "now"})
    first.write_text(info(20))
    with pytest.raises(SystemExit, match="no complete pair"):
        prepare.check_reusable_forecast(20)
    second.write_text(info(19))
    with pytest.raises(SystemExit, match="not made together"):
        prepare.check_reusable_forecast(20)
    second.write_text(info(20))
    prepare.check_reusable_forecast(20)
    with pytest.raises(SystemExit, match="is from GW20, not GW19"):
        prepare.check_reusable_forecast(19)


def test_a_failed_second_forecast_leaves_nothing_to_reuse(tmp_path, monkeypatch):
    infos = [tmp_path / "1.json", tmp_path / "2.json"]
    monkeypatch.setattr(prepare, "FORECAST_INFO", infos[0])
    monkeypatch.setattr(prepare, "SKIP_ABSENCES_INFO", infos[1])
    for path in infos:
        path.write_text("{}")

    def fail_second(command, **kwargs):
        if "--skip-absences" in command:
            raise RuntimeError
    monkeypatch.setattr(prepare.subprocess, "run", fail_second)
    with pytest.raises(RuntimeError):
        prepare.run_forecast(20)
    assert not any(path.exists() for path in infos)
