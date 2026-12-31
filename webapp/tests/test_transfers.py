"""Player comparisons, live data handling and the job runner. No network."""
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main  # noqa: F401  (puts the other folders on the path)
import league_data as ld
import transfer_logic as tl
from jobs import Job, Step
from pages import transfers, update_data
from squad_selection import get_best_11, get_owner_dict

TODAY = date(2026, 12, 24)
DATES = {17: date(2026, 12, 26), 18: date(2026, 12, 30), 19: date(2027, 1, 2)}


# --- A small league ---

def make_players(squads, free=()):
    """squads: owner -> list of (position, points). Same points every week. IDs count up from 1."""
    players, ids, next_id = {}, {}, 1
    for owner, group in [*squads.items(), (None, free)]:
        ids[owner] = []
        for position, points in group:
            points = points if isinstance(points, dict) else {17: points, 18: points, 19: points}
            players[next_id] = {"player_id": next_id, "name": f"P{next_id}", "position": position, "club": "Club",
                                "status": "a", "news": "", "owner": owner, "points": points}
            ids[owner].append(next_id)
            next_id += 1
    return players, ids


SQUAD = ([("GK", 4), ("GK", 2)] + [("DEF", p) for p in (5, 4, 3, 2, 1)] + [("MID", p) for p in (6, 5, 4, 3, 1)]
         + [("FWD", p) for p in (5, 3, 1)])


# --- Availability ---

@pytest.mark.parametrize("status, chance, news, expected", [
    ("a", None, "", [1, 1, 1]),
    ("a", 100, "", [1, 1, 1]),
    ("d", 75, "Knock - 75% chance of playing", [0.75, 1, 1]),
    ("i", 0, "Hamstring injury - Unknown return date", [0, 0, 0]),
    ("i", 0, "Knee injury - Expected back 29 Dec", [0, 1, 1]),
    ("s", 0, "Suspended until 2 Jan", [0, 0, 1]),
    ("i", 0, "Expected back 14 Feb", [0, 0, 0]),
    ("u", 0, "Joined another club", [0, 0, 0]),
])
def test_availability(status, chance, news, expected):
    assert list(tl.availability(status, chance, news, DATES, TODAY).values()) == expected


def test_return_date_crosses_new_year_and_ignores_other_text():
    assert tl.return_date("Suspended until 2 Jan", TODAY) == date(2027, 1, 2)
    assert tl.return_date("Expected back 20 Dec", TODAY) == date(2026, 12, 20)
    assert tl.return_date("Expected back 28 Dec", date(2027, 1, 3)) == date(2026, 12, 28)
    assert tl.return_date("Unknown return date", TODAY) is None


# --- Best XI ---

def test_best_xi_matches_the_notebook_for_every_team():
    """Against get_best_11 on a committed forecast, for all ten squads."""
    predictions = pd.read_csv(sorted(ld.PREDICTIONS_DIR.glob("predicted_gw17*.csv"))[0])
    predictions = predictions[predictions["owner"].notna()]
    teams = 0
    for _, squad in predictions.groupby("owner"):
        _, expected = get_best_11(squad)
        players = {i: {"position": p.position, "points": {17: p.predicted_points_adj}}
                   for i, p in enumerate(squad.itertuples())}
        points, starters, _ = tl.best_xi(players, players, 17)
        assert points == pytest.approx(expected["predicted_points_adj"].sum())
        assert len(starters) == 11
        teams += 1
    assert teams == len(get_owner_dict())


# --- Comparing players ---

def test_better_player_counts_even_if_they_would_not_start():
    players, ids = make_players({"Doug": SQUAD}, [("DEF", 1.9), ("DEF", 0.5), ("DEF", 6)])
    mine = [i for i in ids["Doug"] if players[i]["position"] == "DEF"]  # forecast 5, 4, 3, 2, 1
    score = {i: p["points"][17] for i, p in players.items()}
    pick_ups, drops, keeps = tl.compare_position(mine, ids[None], score)
    assert [(score[i], beats) for i, beats in pick_ups] == [(6, 5), (1.9, 1), (0.5, 0)]
    assert [(score[i], better) for i, better in drops] == [(1, 2), (2, 1), (3, 1), (4, 1), (5, 1)]
    assert keeps == []


def test_players_nobody_beats_are_kept_and_ties_do_not_count():
    players, ids = make_players({"Doug": [("GK", 4), ("GK", 2)]}, [("GK", 2)])
    score = {i: p["points"][17] for i, p in players.items()}
    pick_ups, drops, keeps = tl.compare_position(ids["Doug"], ids[None], score)
    assert pick_ups == [(3, 0)] and drops == [] and keeps == [(2, 0), (1, 0)]


def test_weakest_player_in_a_position():
    players, ids = make_players({"Will": SQUAD})
    assert players[tl.weakest(ids["Will"], players, "FWD", [17, 18])]["points"][17] == 1
    assert tl.weakest([], players, "FWD", [17]) is None


def test_load_matches_joins_on_the_permanent_code():
    """Against a separate sum over the scraped files."""
    import prepare
    matches, last = ld.load_matches(prepare.SEASON_DIR, 16, {n: f"T{n}" for n in range(1, 21)})
    assert last == 16
    raw = pd.read_csv(prepare.SEASON_DIR / "players_raw.csv")
    everything = pd.concat(pd.read_csv(prepare.SEASON_DIR / "gws" / f"gw{gw}.csv") for gw in range(1, 17))
    for player_id in everything.groupby("element")["total_points"].sum().nlargest(20).index:
        code = raw.loc[raw["id"] == player_id, "code"].iloc[0]
        rows = everything[everything["element"] == player_id]
        for ours, theirs in ld.MATCH_STATS.items():
            assert sum(m[ours] for m in matches[code]) == pytest.approx(rows[theirs].sum())


# --- Plan ---

def test_plan_shows_the_difference_in_forecast_points():
    players, ids = make_players({"Doug": SQUAD}, [("DEF", 1.9)])
    squad = ids["Doug"]
    steps, final = tl.evaluate_plan(squad, [(squad[6], ids[None][0])], players, [17, 18])
    assert steps[0]["gains"] == pytest.approx({17: 0.9, 18: 0.9})  # a bench upgrade still counts
    assert ids[None][0] in final and squad[6] not in final and len(final) == 15


def test_repeating_a_player_makes_a_backup():
    players, ids = make_players({"Doug": SQUAD}, [("FWD", 9), ("FWD", 8)])
    squad, (first, second) = ids["Doug"], ids[None]
    for plan in ([(squad[14], first), (squad[14], second)], [(squad[14], first), (squad[13], first)]):
        steps, final = tl.evaluate_plan(squad, plan, players, [17])
        assert [s["backup_for"] for s in steps] == [None, 1]
        assert first in final and len(set(final)) == 15 and second not in final


def test_plan_problems_do_not_change_the_squad():
    players, ids = make_players({"Doug": SQUAD, "Will": SQUAD}, [("FWD", 9)])
    squad = ids["Doug"]
    steps, final = tl.evaluate_plan(squad, [(999, ids[None][0]), (squad[14], ids["Will"][14]), (squad[0], ids[None][0])],
                                    players, [17])
    assert "no longer have" in steps[0]["problem"]
    assert "Will now has" in steps[1]["problem"]
    assert "same position" in steps[2]["problem"]
    assert final == squad


# --- Building the week ---

FULL = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
TYPES = {"GK": 1, "DEF": 2, "MID": 3, "FWD": 4}


@pytest.fixture
def raw():
    """The live responses for ten full squads and five free agents."""
    owners = [int(entry) for entry in get_owner_dict()]
    positions = FULL * len(owners) + ["GK", "DEF", "MID", "FWD", "FWD"]
    elements = [{"id": i, "code": 1000 + i, "first_name": f"First{i}", "second_name": f"Last{i}", "web_name": f"Last{i}",
                 "team": 1 + i % 2, "element_type": TYPES[pos], "status": "a", "news": "",
                 "chance_of_playing_next_round": None, "draft_rank": i} for i, pos in enumerate(positions, start=1)]
    event = lambda gw, day, month, year: {"id": gw, "waivers_time": f"{year}-{month:02d}-{day - 1:02d}T11:00:00Z",
                                          "deadline_time": f"{year}-{month:02d}-{day:02d}T11:00:00Z"}
    events = [event(17, 26, 12, 2026), event(18, 29, 12, 2026), event(19, 2, 1, 2027), event(20, 5, 1, 2027)]
    fixtures = [{"event": gw, "team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 4,
                 "kickoff_time": kickoff, "finished": False, "finished_provisional": False}
                for gw, kickoff in ((17, "2026-12-26T15:00:00Z"), (18, "2026-12-30T15:00:00Z"), (19, "2027-01-02T15:00:00Z"),
                                    (20, "2027-01-06T15:00:00Z"), (21, "2027-01-16T15:00:00Z"),
                                    (22, "2027-01-23T15:00:00Z"))]
    entries = [{"id": 10 + n, "entry_id": entry, "waiver_pick": len(owners) - n} for n, entry in enumerate(owners)]
    doug = next(e["id"] for e in entries if get_owner_name(e["entry_id"]) == "Doug")
    other = next(e["id"] for e in entries if e["id"] != doug)
    return {
        "bootstrap": {"elements": elements, "events": {"data": events},
                      "teams": [{"id": 1, "name": "Arsenal", "short_name": "ARS"}, {"id": 2, "name": "Spurs", "short_name": "TOT"}],
                      "element_types": [{"id": v, "singular_name_short": {"GK": "GKP"}.get(k, k)} for k, v in TYPES.items()]},
        "details": {"league": {"drafts": [{"event": 1, "draft_completed": True}, {"event": 20, "draft_completed": None}]},
                    "league_entries": entries,
                    "matches": [{"event": 17, "league_entry_1": other, "league_entry_2": doug}]},
        "element_status": {"element_status": [
            {"element": i, "owner": owners[(i - 1) // 15] if i <= 150 else None, "status": "o" if i <= 150 else "a"}
            for i in range(1, len(elements) + 1)]},
        "transactions": None, "classic": None,
        "game": {"current_event": 16, "next_event": 17, "waivers_processed": False},
        "fixtures": fixtures}


def get_owner_name(entry_id):
    return {int(k): v for k, v in get_owner_dict().items()}[entry_id]


def write_forecast(folder, raw, gw=17):
    rows = [{"full_name": f"{e['first_name']}_{e['second_name']}".lower(), "web_name": e["web_name"],
             "position": next(k for k, v in TYPES.items() if v == e["element_type"]),
             "team": raw["bootstrap"]["teams"][e["team"] - 1]["name"],
             **{f"gw{g}_predicted_points{suffix}": 3.0 for g in range(gw, 39) for suffix in ("", "_adj")}}
            for e in raw["bootstrap"]["elements"]]
    path = folder / f"predicted_horizon_gw{gw}_to_38.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


NOW = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)


def write_results(folder, last_gw=16):
    """Player 1 plays every week. Their scraped ID differs from their ID in the draft game."""
    (folder / "gws").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"id": 501, "code": 1001}]).to_csv(folder / "players_raw.csv", index=False)
    for gw in range(1, last_gw + 1):
        pd.DataFrame([{"element": 501, "opponent_team": 2, "was_home": True, "kickoff_time": "2026-08-15T14:00:00Z",
                       **{column: 1 for column in ld.MATCH_STATS.values()}}]).to_csv(folder / "gws" / f"gw{gw}.csv", index=False)
    return folder


def build(raw, folder, now=NOW):
    return ld.build_week(raw, now=now, predictions_dir=folder, codes_by_name={},
                         season_dir=write_results(folder / "season"))


def test_week_stops_at_the_redraft(raw, tmp_path):
    write_forecast(tmp_path, raw)
    week = build(raw, tmp_path)
    assert (week.gw, week.last_gw, week.redraft_gw) == (17, 19, 20)
    assert week.horizon(6) == [17, 18, 19] and week.horizon(1) == [17]
    assert all(len(squad) == 15 for squad in week.squads.values()) and len(week.free_agents) == 5
    assert week.waiver_order[0] == get_owner_name(int(list(get_owner_dict())[-1]))
    assert week.opponent and week.opponent != "Doug"
    assert week.waivers_open
    assert week.next_gws(6) == [17, 18, 19, 20, 21, 22]  # shown, though they do not count
    assert week.players[1]["points"] == {gw: 3.0 for gw in range(17, 39)}
    assert week.fixtures["Arsenal", 17] == [("TOT", "H", 2)]
    assert week.notes == []
    assert week.stats_gw == 16 and len(week.players[1]["matches"]) == 16 and week.players[2]["matches"] == []
    assert week.players[1]["matches"][-1]["opponent"] == "TOT" and week.players[1]["before_fixtures"][17] == 3.0


def test_suspended_player_has_his_normal_forecast_after_the_ban(raw, tmp_path):
    write_forecast(tmp_path, raw)
    raw["bootstrap"]["elements"][0].update(status="s", chance_of_playing_next_round=0, news="Suspended until 30 Dec")
    week = build(raw, tmp_path)
    assert [week.players[1]["points"][gw] for gw in week.next_gws(6)] == [0.0, 3.0, 3.0, 3.0, 3.0, 3.0]


def test_missing_results_are_flagged(raw, tmp_path):
    write_forecast(tmp_path, raw)
    folder = write_results(tmp_path / "old", last_gw=15)
    week = ld.build_week(raw, now=NOW, predictions_dir=tmp_path, codes_by_name={}, season_dir=folder)
    assert week.stats_gw == 15 and any("stats stop at GW15" in note for note in week.notes)
    week = ld.build_week(raw, now=NOW, predictions_dir=tmp_path, codes_by_name={}, season_dir=tmp_path / "none")
    assert week.stats_gw is None and any("no scraped results" in note for note in week.notes)


def test_week_after_the_redraft_runs_on(raw, tmp_path):
    write_forecast(tmp_path, raw)
    raw["details"]["league"]["drafts"][1]["draft_completed"] = "2027-01-03T22:00:00Z"
    assert build(raw, tmp_path).horizon(6) == [17, 18, 19, 20, 21, 22]


def test_redraft_due_before_the_next_gameweek_is_flagged(raw, tmp_path):
    write_forecast(tmp_path, raw)
    raw["game"] = {"current_event": 19, "next_event": 20, "waivers_processed": False}
    week = build(raw, tmp_path, datetime(2027, 1, 3, 12, tzinfo=timezone.utc))
    assert week.horizon(3) == [20, 21, 22]
    assert any("resets every squad" in note for note in week.notes)


def test_injury_lowers_adjusted_but_not_predicted_points(raw, tmp_path):
    write_forecast(tmp_path, raw)
    raw["bootstrap"]["elements"][0].update(status="i", chance_of_playing_next_round=0, news="Knee - Expected back 29 Dec")
    player = build(raw, tmp_path).players[1]
    assert [player["points"][gw] for gw in (17, 18, 19)] == [0, 3, 3] and player["before_fixtures"][17] == 3


def test_doubtful_players_use_the_forecast_without_transfers(raw, tmp_path):
    path = write_forecast(tmp_path, raw)
    raw["bootstrap"]["elements"][0].update(status="d", chance_of_playing_next_round=50, news="Knock - 50% chance of playing")
    old = build(raw, tmp_path)  # files from before transfers were added
    assert [old.players[i]["points"][17] for i in (1, 2)] == [1.5, 3] and old.transfers_time is None
    assert "does not count FPL transfers" in transfers.transfers_text(old)

    pd.read_csv(path).assign(gw17_predicted_points_no_transfers=5.0, gw17_predicted_points_adj_no_transfers=4.0,
                             transfers_fetched_at="2026-12-24T09:30:00+00:00").to_csv(path, index=False)
    week = build(raw, tmp_path)
    doubtful, fit = week.players[1], week.players[2]
    assert [doubtful["points"][gw] for gw in (17, 18)] == [2, 3] and doubtful["before_fixtures"][17] == 5
    assert fit["points"][17] == 3 and fit["before_fixtures"][17] == 3
    assert week.transfers_time == datetime(2026, 12, 24, 9, 30, tzinfo=timezone.utc)
    assert "shortly before waivers close" in transfers.transfers_text(week)


def test_waivers_close_by_time_or_by_the_site(raw, tmp_path):
    write_forecast(tmp_path, raw)
    assert not build(raw, tmp_path, datetime(2026, 12, 25, 11, 1, tzinfo=timezone.utc)).waivers_open
    raw["game"]["waivers_processed"] = True
    assert not build(raw, tmp_path).waivers_open


def test_old_forecast_is_used_with_a_warning_and_a_missing_one_stops(raw, tmp_path):
    with pytest.raises(ld.DataError, match="Data page"):
        build(raw, tmp_path)
    write_forecast(tmp_path, raw, gw=16)
    week = build(raw, tmp_path)
    assert week.forecast_gw == 16 and any("made for GW16" in note for note in week.notes)
    write_forecast(tmp_path, raw, gw=18)  # a later forecast says nothing about GW17
    assert build(raw, tmp_path).forecast_gw == 16


def test_blank_and_double_gameweeks_are_flagged(raw, tmp_path):
    write_forecast(tmp_path, raw)
    raw["fixtures"].append({**raw["fixtures"][0], "event": 18})
    assert any("GW18: 2 matches" in note for note in build(raw, tmp_path).notes)


def test_fixture_note_compares_the_matches_counted_with_the_live_fixtures(raw, tmp_path):
    path = write_forecast(tmp_path, raw)
    raw["fixtures"].append({**raw["fixtures"][0], "event": 18})  # a double
    raw["fixtures"] = [f for f in raw["fixtures"] if f["event"] != 19]  # and a blank
    counted = {f"gw{gw}_matches": {18: 2, 19: 0}.get(gw, 1) for gw in range(17, 39)}
    pd.read_csv(path).assign(**counted).to_csv(path, index=False)
    assert build(raw, tmp_path).notes == []
    pd.read_csv(path).assign(gw18_matches=1).to_csv(path, index=False)
    note, = build(raw, tmp_path).notes
    assert "Arsenal (GW18: 2 now, 1 in the forecast), Spurs (GW18" in note and "GW19" not in note
    assert "again on the Data page" in note


def test_a_blank_scores_nothing(raw, tmp_path):
    path = write_forecast(tmp_path, raw)
    pd.read_csv(path).assign(gw18_predicted_points=None, gw18_predicted_points_adj=None).to_csv(path, index=False)
    player = build(raw, tmp_path).players[1]
    assert [player["points"][gw] for gw in (17, 18, 19)] == [3, 0, 3]


def test_player_without_a_forecast_is_named(raw, tmp_path):
    path = write_forecast(tmp_path, raw)
    first = next(i for i, p in build(raw, tmp_path).players.items() if p["owner"] == "Doug")
    df = pd.read_csv(path)
    df[df["web_name"] != f"Last{first}"].to_csv(path, index=False)
    assert any(f"No forecast for Last{first}," in note for note in build(raw, tmp_path).notes)


# --- The live fetch ---

def test_live_data_is_cached_and_survives_an_outage():
    calls = []

    def fetch():
        calls.append(1)
        if len(calls) == 2:
            raise requests.ConnectionError
        return {"n": len(calls)}

    live = ld.LiveData(fetch)
    assert live.get() == live.get() == {"n": 1} and len(calls) == 1
    assert live.get(force=True) == {"n": 1} and live.error
    assert live.get(force=True) == {"n": 3} and live.error is None


def test_live_data_without_any_data_raises():
    def fetch():
        raise requests.Timeout
    with pytest.raises(ld.DataError, match="could not be reached"):
        ld.LiveData(fetch).get()


def test_scrape_windows(raw):
    raw["game"]["current_event"] = 17
    first = ld.scrape_windows(raw, NOW)[0]
    assert first["gw"] == 17 and first["unfinished"] == 1
    assert first["ready"] == datetime(2026, 12, 26, 17, 15, tzinfo=timezone.utc)
    assert first["before"] == datetime(2026, 12, 29, 11, tzinfo=timezone.utc)


# --- Jobs ---

def script(folder, name, text):
    path = folder / name
    path.write_text(text)
    return path


def wait(job, seconds=20):
    end = time.time() + seconds
    while job.running:
        assert time.time() < end, job.lines
        time.sleep(0.02)


def test_job_runs_steps_in_order(tmp_path):
    job = Job()
    one = script(tmp_path, "one.py", "import os; print('one', os.getcwd())")
    assert job.start("data", [Step("One", [one], cwd=tmp_path), Step("Two", ["-c", "print('two')"])])
    wait(job)
    assert job.exit_code == 0 and job.lines == [f"one {tmp_path}", "two"]


def test_only_one_job_at_a_time_and_stop_ends_it(tmp_path):
    job = Job()
    slow = script(tmp_path, "slow.py", "import time; print('started'); time.sleep(60)")
    assert job.start("data", [Step("Slow", [slow]), Step("Never", ["-c", "print('never')"])])
    assert not job.start("board", [Step("Other", ["-c", ""])])
    while not job.lines:
        time.sleep(0.02)
    job.stop()
    wait(job)
    assert job.stopped and job.exit_code != 0 and "never" not in job.lines
    assert job.start("board", [Step("Other", ["-c", ""])])
    wait(job)
    assert job.exit_code == 0 and not job.stopped


def test_failure_ends_the_job_and_skips_later_steps():
    job = Job()
    job.start("data", [Step("Bad", ["-c", "raise SystemExit('broken')"]), Step("Never", ["-c", "print('never')"])])
    wait(job)
    assert job.exit_code == 1 and job.lines == ["broken"]


def test_failed_check_stops_before_the_step():
    job = Job()
    job.start("data", [Step("Forecasting", ["-c", "print('never')"], check=lambda: "GW16 is not ready.")])
    wait(job)
    assert job.exit_code == 1 and job.lines == ["STOPPED before forecasting: GW16 is not ready."]


def test_scrape_progress_counts_only_new_files(tmp_path):
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
    (tmp_path / "a" / "gw.csv").write_text("")
    started = time.time() + 5
    (tmp_path / "b" / "gw.csv").write_text("")
    import os
    os.utime(tmp_path / "b" / "gw.csv", (started + 1, started + 1))
    assert update_data.scrape_progress(started, tmp_path) == (1, 3)
    assert update_data.scrape_progress(started, tmp_path / "missing") is None


def test_forecast_uses_the_weekly_script_without_scraping():
    step = update_data.forecast_step(17)
    assert step.args[0].name == "run_weekly_update.py" and step.args[0].exists()
    assert "--skip-scrape" in step.args


def test_scrape_text(raw):
    raw["game"]["current_event"] = 17
    info = {"current": 17, "next": 18, "windows": ld.scrape_windows(raw, NOW)[:2], "problems": {17: ["1 of 1 matches not finished"]}}
    text, due = update_data.scrape_text(info)
    assert "GW17 has 1 match to finish. Scrape after" in text and " and before " in text and not due
    info["windows"][0]["unfinished"] = 0
    text, due = update_data.scrape_text({**info, "problems": {17: ["not scraped"]}})
    assert text.startswith("GW17 needs scraping before ") and "(" not in text and due
    assert "(too early)" in update_data.scrape_text({**info, "problems": {17: ["too early"]}})[0]
    text, due = update_data.scrape_text({**info, "problems": {17: []}})
    assert text.startswith("GW17 is scraped. Scrape GW18 after ") and not due
    assert update_data.scrape_text({"current": 0, "windows": [], "problems": {}}) == ("There are no results yet.", False)


def test_forecast_waits_for_every_earlier_week(monkeypatch, tmp_path, raw):
    import prepare
    monkeypatch.setattr(ld.live, "get", lambda force=False: raw)
    monkeypatch.setattr(prepare, "check_gameweek", lambda gw, fixtures, folder: ["half done"] if gw == 16 else [])
    assert "GW16 is not ready" in update_data.missing_results(17)
    assert update_data.missing_results(16) is None
