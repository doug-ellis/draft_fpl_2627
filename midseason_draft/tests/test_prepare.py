import pandas as pd
import pytest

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
