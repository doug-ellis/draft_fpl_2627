"""The planner's rule, and the plan it shares with the Data page. No network."""
import asyncio
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from shiny._connection import MockConnection

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main
import league_data as ld
import planner
import transfer_logic as tl
import transfer_session
from pages import update_data
from squad_selection import get_owner_dict

# The best XI is 44 points (4-4-2) and the bench 5, every week. IDs count up from 1, so the goalkeepers
# are 1-2, the defenders 3-7, the midfielders 8-12 and the forwards 13-15. Free agents start at 16.
SQUAD = ([("GK", 4), ("GK", 2)] + [("DEF", p) for p in (5, 4, 3, 2, 1)] + [("MID", p) for p in (6, 5, 4, 3, 1)]
         + [("FWD", p) for p in (5, 3, 1)])
MINE = list(range(1, 16))


def make_week(free=(), n_weeks=6, **changes):
    """free: (position, points, other fields). points: one number for every week, or a list by week."""
    gws = list(range(18, 18 + n_weeks))
    players = {}
    for number, (position, points, *extra) in enumerate([*SQUAD, *free], start=1):
        points = dict(zip(gws, points if isinstance(points, list) else [points] * n_weeks))
        players[number] = {"player_id": number, "name": f"P{number}", "position": position, "club": f"Club{number}",
                           "status": "a", "news": "", "owner": ld.ME if number <= 15 else None, "on_waivers": False,
                           "availability": dict.fromkeys(gws, 1.0), "points": points, "before_fixtures": dict(points),
                           "no_forecast": False, "matches": [], "transfers_in": None, **(extra[0] if extra else {})}
    now = datetime.now(timezone.utc)
    week = dict(gw=18, last_gw=gws[-1], redraft_gw=None, waivers_time=now + timedelta(days=2), deadline=now + timedelta(days=3),
                waivers_open=True, players=players, squads={**dict.fromkeys(get_owner_dict().values(), []), ld.ME: MINE},
                waiver_order=list(get_owner_dict().values()), opponent=None,
                fixtures={(p["club"], gw): [("OPP", "H", 3)] for p in players.values() for gw in gws}, moves=[],
                forecast_gw=18, forecast_time=now, transfers_time=None, stats_gw=17, notes=[])
    return ld.Week(**{**week, **changes})


def advise(week):
    return planner.recommend(week, MINE)


def pairs(moves):
    return [m.pair for m in moves]


# --- Value ---

def test_value_by_hand():
    players = make_week(n_weeks=2).players
    players[1]["points"][19] = 0  # the other goalkeeper starts, for 2, and the bench loses his 2
    assert planner.squad_points(MINE, players, [18, 19]) == {18: (44, 5), 19: (42, 3)}
    assert planner.squad_value(MINE, players, [18, 19]) == pytest.approx((44 + 0.1 * 5) + 0.5 * (42 + 0.1 * 3))


def test_a_good_next_week_beats_a_slightly_better_fifth_week():
    move = advise(make_week([("GK", [2, 2, 2, 2, 6.5, 2]), ("GK", [6, 2, 2, 2, 2, 2])])).now[0]
    assert move.pair == (2, 17) and move.gain == pytest.approx(2 + 0.1 * 2)
    assert move.xi_change == {18: 2, 19: 0, 20: 0, 21: 0, 22: 0, 23: 0}


def test_bench_gains_count_a_tenth_and_need_the_minimum():
    move = advise(make_week([("GK", 4)], n_weeks=2)).now[0]
    assert move.gain == pytest.approx(0.1 * 2 * 1.5) and set(move.xi_change.values()) == {0}
    assert "bench" in move.reason
    assert pairs(advise(make_week([("GK", [4.5, 2])], n_weeks=2)).now) == [(2, 16)]
    for points, moves in ((4.0, 0), (3.6, 0)):  # 0.2 and 0.16
        assert len(advise(make_week([("GK", points)], n_weeks=1)).now) == moves
    exactly = make_week([("GK", 4)], n_weeks=1)
    exactly.players[2]["points"][18] = 1.5
    assert pairs(advise(exactly).now) == [(2, 16)]  # exactly 0.25


def test_limits_on_moves():
    free = [(position, 9 + n) for position in ("DEF", "MID", "FWD") for n in range(4)]
    week = make_week(free)
    advice = advise(week)
    assert len(advice.now) == planner.MAX_MOVES
    outs, ins = zip(*pairs(advice.now))
    assert len(set(outs)) == len(set(ins)) == 5 and not set(outs) & set(ins) and set(outs) <= set(MINE)
    gains = [m.gain for m in advice.now]
    assert gains == sorted(gains, reverse=True)
    squad = MINE
    for move in advice.now:
        assert week.players[move.player_out]["position"] == week.players[move.player_in]["position"]
        squad = planner.swap(squad, *move.pair)
    assert len(set(squad)) == 15 and advice.after == tl.xi_points(squad, week.players, advice.gws)
    # Only two of the three goalkeepers on offer: the ones added are not dropped for the third.
    assert len(advise(make_week([("GK", 7), ("GK", 8), ("GK", 9)])).now) == 2


def test_candidates():
    free = [("MID", 5 - n / 10) for n in range(10)] + [("MID", [0, 0, 0, 0, 0, 9 - n]) for n in range(4)]
    week = make_week(free)
    assert planner.find_candidates(week.free_agents, week.players, week.horizon(6)) == {*range(16, 24), 26, 27, 28}


# --- Backups ---

def test_backups_drop_the_same_player_and_are_not_another_main_target():
    week = make_week([("FWD", 9), ("FWD", 8.9), ("FWD", 6), ("FWD", 5.9), ("FWD", 5.8), ("FWD", 5.7), ("FWD", 1.1)])
    advice = advise(week)
    assert pairs(advice.now)[:2] == [(15, 16), (14, 17)]
    targets = {m.player_in for m in advice.now + advice.later}
    for move in advice.now:
        assert len(move.backups) <= 3 and all(b.gain >= planner.MIN_GAIN for b in move.backups)
        assert all(b.player_out == move.player_out and b.player_in not in targets for b in move.backups)
    assert advice.now[0].backups
    week.waivers_open = False
    assert advise(week).now and not any(m.backups for m in advise(week).now)


def test_backup_for_an_injured_player_must_beat_him_when_fit():
    week = make_week([("FWD", 9), ("FWD", 4)])
    week.players[13].update(status="i", points=dict.fromkeys(week.horizon(6), 0.0))  # 5 when fit
    first = advise(week).now[0]
    assert first.pair == (13, 16) and first.backups == []


# --- Now, or can wait ---

@pytest.mark.parametrize("change, rank, expected", [(0.049, 6, True), (0.05, 6, False), (0.049, 5, False), (0, 60, True)])
def test_can_wait_limits(change, rank, expected):
    assert planner.can_wait(planner.Move(1, 2, 1.0, {18: change, 19: 3}), rank, [18, 19]) == expected


@pytest.mark.parametrize("rank, chance", [(1, 0.34), (2, 0.34), (3, 0.16), (5, 0.16), (6, 0.09), (10, 0.09), (11, 0.06),
                                          (20, 0.06), (21, 0.02), (50, 0.02), (51, None)])
def test_rival_chance(rank, chance):
    assert planner.rival_chance(rank) == chance


def test_rank_is_within_the_position_by_total_forecast():
    week = make_week([("MID", 3), ("DEF", 1), ("MID", [0, 0, 0, 0, 0, 30])])
    assert planner.rank_in_position(week.free_agents, week.players, week.horizon(6)) == {16: 2, 17: 1, 18: 1}


@pytest.mark.parametrize("points, first_gw", [([1, 1, 5, 1, 1, 1], 20), (4, None)])
def test_moves_that_can_wait(points, first_gw):
    position = "GK" if first_gw is None else "FWD"
    week = make_week([(position, points)])
    find = lambda rank: planner.find_moves(MINE, {16}, {16: rank}, week.players, week.horizon(6))
    now, later, _, squad = find(6)
    assert now == [] and squad == MINE  # set aside, so not in the squad
    assert [(m.player_in, m.first_gw, m.rank) for m in later] == [(16, first_gw, 6)]
    now, later, _, squad = find(5)
    assert [m.player_in for m in now] == [16] and later == [] and 16 in squad


def test_a_waiting_move_is_dropped_if_the_final_squad_does_not_need_it():
    # Both cover the same week: 16 is set aside first, then 17 is worth more to the squad straight away.
    week = make_week([("GK", 4), ("GK", [8, 4, 4, 4, 4, 4])])
    week.players[2]["points"] = dict.fromkeys(week.horizon(6), 0.0)
    now, later, _, _ = planner.find_moves(MINE, {16, 17}, {16: 6, 17: 1}, week.players, week.horizon(6))
    assert pairs(now) == [(2, 17)] and later == []


# --- Injured players ---

@pytest.mark.parametrize("status, checked", [("i", True), ("s", True), ("a", False), ("u", False)])
def test_injured_star_is_checked_first(status, checked):
    week = make_week([("FWD", 4)])
    week.players[13].update(status=status, news="Knock", points=dict.fromkeys(week.horizon(6), 0.0))
    advice = advise(week)
    assert pairs(advice.check) == ([(13, 16)] if checked else [])
    # The rest carries on as if the star could not be dropped: the free agent replaces another forward.
    assert pairs(advice.now) == ([(15, 16)] if checked else [(13, 16)])
    assert 13 not in [out for out, _ in planner.add_to_plan((), advice.now)] or not checked


def test_injured_player_who_is_worse_when_fit_is_not_checked():
    week = make_week([("FWD", 6)])
    week.players[13].update(status="i", points=dict.fromkeys(week.horizon(6), 0.0))
    assert pairs(advise(week).now) == [(13, 16)] and advise(week).check == []


# --- Waivers, the redraft and blanks ---

def test_dropped_players_are_left_out_only_after_waivers_close():
    week = make_week([("FWD", 9, {"on_waivers": True}), ("FWD", 8)])
    assert advise(week).now[0].player_in == 16
    week.waivers_open = False
    assert 16 not in [m.player_in for m in advise(week).now] and advise(week).now[0].player_in == 17


def test_weeks_stop_at_the_redraft_and_nothing_is_recommended_when_it_is_due():
    free = [("FWD", [1, 1, 50, 50, 50, 50])]
    assert advise(make_week(free)).now
    advice = advise(make_week(free, last_gw=19, redraft_gw=20))
    assert advice.gws == [18, 19] == list(advice.before) and advice.now == []
    advice = advise(make_week([("FWD", 50)], redraft_gw=18))
    assert advice.redraft_due and not (advice.now or advice.later or advice.check or advice.gaps)


def test_reasons():
    week = make_week([("FWD", [9, 0.5, 9, 9, 9, 9])])
    week.fixtures["Club15", 20] = []
    week.players[15]["points"][20] = 0.0
    assert advise(week).now[0].reason == "Covers your blank in GW20. Starts in 5 of the next 6 weeks."
    assert advise(make_week([("FWD", 9)])).now[0].reason == "Starts in each of the next 6 weeks."
    assert planner.name_weeks([18, 19, 21]) == "GW18-19, GW21"


# --- Gaps ---

def gaps(week):
    return [(planner.gap_text(g), g.covered) for g in advise(week).gaps]


def test_no_gaps():
    assert gaps(make_week()) == []


def test_short_position_merges_consecutive_weeks():
    week = make_week()
    for player_id in (3, 4, 5):
        week.fixtures["Club%d" % player_id, 20] = week.fixtures["Club%d" % player_id, 21] = []
    week.players[8]["availability"][18] = week.players[9]["availability"][18] = 0.74
    week.players[10]["availability"][18] = 0.75
    assert gaps(week) == [("DEF, GW20-21: only 2 likely to play", False)]
    week.players[10]["availability"][18] = 0.7
    week.players[3]["availability"][23] = week.players[4]["availability"][23] = week.players[5]["availability"][23] = 0.0
    assert [text for text, _ in gaps(week)] == [
        "DEF, GW20-21: only 2 likely to play", "DEF, GW23: only 2 likely to play", "MID, GW18: only 2 likely to play"]


def test_weak_position_and_cover():
    # Replacing the third forward adds one point or more only from 3.0: the XI's weakest place is worth 2.
    assert gaps(make_week([("FWD", 2.9)])) == []
    assert gaps(make_week([("FWD", 3)])) == [("FWD, GW18-23: a free agent would add up to 1.0 points a week", True)]
    week = make_week([("FWD", 3, {"status": "a", "on_waivers": True})], waivers_open=False)
    assert gaps(week) == []  # he cannot be added
    # A week too far ahead for a move to be worth making now.
    assert gaps(make_week([("FWD", [0, 0, 0, 0, 0, 3])])) == [("FWD, GW23: a free agent would add 1.0 points", False)]


# --- The plan ---

def test_add_to_plan_keeps_backups_with_their_move_and_skips_duplicates():
    week = make_week([("FWD", 9), ("FWD", 6), ("FWD", 2.6), ("MID", 9)])
    advice = advise(week)
    first = advice.now[0]
    assert first.backups
    plan = planner.add_to_plan((), advice.now)
    assert plan[:1 + len(first.backups)] == (first.pair, *pairs(first.backups))
    assert planner.add_to_plan(plan, advice.now) == plan == planner.add_to_plan(plan[:1 + len(first.backups)], advice.now)
    steps, squad = tl.evaluate_plan(MINE, plan, week.players, advice.gws)
    assert [s["backup_for"] is None for s in steps] == [pair in pairs(advice.now) for pair in plan]
    assert not any(s["problem"] for s in steps)
    assert tl.xi_points(squad, week.players, advice.gws) == advice.after


# --- The pages, in a real session without a browser ---

class Browser(MockConnection):
    def __init__(self):
        super().__init__()
        self.shown, self.messages = {}, []

    async def send(self, message):
        message = json.loads(message)
        self.messages.append(message)
        self.shown.update(message.get("values", {}))

    def html(self, name):
        return (self.shown.get(name) or {}).get("html", "")

    def set(self, method="update", **inputs):
        self.cause_receive(json.dumps({"method": method, "data": {k.replace("__", "-"): v for k, v in inputs.items()}}))

    def open(self, page):
        outputs = ("planner-header", "planner-body", "transfers-header", "transfers-plan_view", "transfers-players_GK", "transfers-players_FWD")
        self.set("init", page=page, **{"transfers-rank_by": "six", "transfers-fit_only": True, "transfers-position": "All",
                                       "transfers-find": ""}, **{f".clientdata_output_{name}_hidden": False for name in outputs})


async def until(condition):
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out")


@pytest.fixture(scope="module")
def loop():
    """One for every test, because Shiny keeps a lock that belongs to the first loop it sees."""
    with asyncio.Runner() as runner:
        yield runner


@pytest.fixture
def browse(monkeypatch, loop):
    """Runs a test with as many browser sessions as it asks for. builds counts the data loads."""
    builds = []
    # One of the moves is a "Check first", so not part of Add all.
    week = make_week([("FWD", 9), ("FWD", 6), ("FWD", 2.6), ("MID", 9), ("DEF", 3)])
    week.players[3].update(status="i", news="Hamstring - Unknown return date", points=dict.fromkeys(week.horizon(6), 0.0))
    monkeypatch.setattr(ld.live, "get", lambda force=False: None)
    monkeypatch.setattr(ld, "build_week", lambda raw: builds.append(1) or week)

    def browse(test, n=1):
        async def run():
            browsers = [Browser() for _ in range(n)]
            sessions = [main.private_app._create_session(browser) for browser in browsers]
            tasks = [asyncio.create_task(session._run()) for session in sessions]
            try:
                await asyncio.wait_for(test(*browsers), 30)
            finally:
                for browser in browsers:
                    browser.cause_disconnect()
                await asyncio.gather(*tasks)
        loop.run(run())
        assert transfer_session._sessions == {}
    browse.builds, browse.week = builds, week
    return browse


def test_planner_page_adds_to_the_shared_plan(browse):
    advice = advise(browse.week)
    first = advice.now[0]
    assert len(advice.now) > 1 and first.backups and pairs(advice.check)

    async def test(one, two):
        one.open("planner"), two.open("planner")
        await until(lambda: "Add all to plan" in one.html("planner-body") and "Add all to plan" in two.html("planner-body"))
        assert "Check first" in one.html("planner-body") and "your waiver position" in one.html("planner-header")
        n_builds = len(browse.builds)
        assert n_builds == 2  # one for each browser

        one.set(**{"planner-add": {"out": str(first.player_out), "in": str(first.player_in)}})
        await until(lambda: "In plan" in one.html("planner-body"))
        await until(lambda: "Backup, if move 1 fails" in one.html("transfers-plan_view"))
        one.set(**{"planner-add_all:shiny.action": 1})
        await until(lambda: "All in your plan" in one.html("planner-body"))
        name = f"P{advice.now[-1].player_in}"
        await until(lambda: name in one.html("transfers-plan_view"))
        copied = one.html("transfers-plan_view").split("hidden")[1].split("</pre>")[0]
        assert copied.count("Drop") == len(planner.add_to_plan((), advice.now))
        assert f"Drop P{advice.check[0].player_out}," not in copied

        one.set(**{"planner-open_plan:shiny.action": 1})
        await until(lambda: any("transfers" in json.dumps(m.get("inputMessages", "")) for m in one.messages))
        one.set(page="transfers")
        await asyncio.sleep(0.3)
        assert len(browse.builds) == n_builds  # the other page uses the same data
        assert "Press Add on a free agent" in two.html("transfers-plan_view")  # the other browser has its own plan
        assert "In plan" not in two.html("planner-body")
    browse(test, 2)


def test_either_page_loads_the_data_and_others_do_not(browse):
    async def test(browser):
        browser.open("live_draft")
        await asyncio.sleep(0.3)
        assert browse.builds == []
        browser.set(page="transfers")
        await until(lambda: "your GW18 opponent" in browser.html("transfers-header"))
    browse(test)


def test_each_position_has_its_own_table(browse):
    async def test(browser):
        browser.open("transfers")
        await until(lambda: browser.html("transfers-players_GK") and browser.html("transfers-players_FWD"))
        rows = {pos: browser.html(f"transfers-players_{pos}") for pos in ("GK", "FWD")}
        for pos, html in rows.items():
            shown = {int(i) for i in re.findall(r'data-player="(\d+)"', html)}
            assert shown and {browse.week.players[i]["position"] for i in shown} == {pos}
            assert {i for i in MINE if browse.week.players[i]["position"] == pos} <= shown
    browse(test)


def test_buttons_start_one_job_each_and_ask_before_an_early_scrape(browse, monkeypatch, tmp_path):
    window = {"gw": 17, "ready": datetime(2026, 12, 28, 18, tzinfo=timezone.utc), "before": None, "unfinished": 0}
    started = []
    monkeypatch.setattr(update_data, "data_status", lambda: {"current": 17, "next": 18, "windows": [window], "problems": {17: ["not scraped"]}})
    monkeypatch.setattr(update_data, "SCRAPER", tmp_path)
    monkeypatch.setattr(update_data, "SCRAPED_DIR", tmp_path)
    monkeypatch.setattr(update_data.job, "start", lambda kind, steps: started.append([step.label for step in steps]) or True)

    async def test(browser):
        browser.set("init", page="transfers", **{".clientdata_output_transfers-update-scrape_info_hidden": False})
        await until(lambda: "GW17 needs scraping" in browser.html("transfers-update-scrape_info"))
        browser.set(**{"transfers-update-forecast:shiny.action": 1})
        await until(lambda: started == [["Forecasting GW18"]])
        browser.set(**{"transfers-update-scrape:shiny.action": 1})
        await until(lambda: started[1:] == [["Scraping"]])
        window["unfinished"] = 2
        browser.set(**{"transfers-update-scrape:shiny.action": 2})
        await until(lambda: "Scrape anyway" in json.dumps(browser.messages))
        assert len(started) == 2
        browser.set(**{"transfers-update-scrape_ok:shiny.action": 1})
        await until(lambda: started[2:] == [["Scraping"]])
    browse(test)


def test_planner_page_without_moves(browse, monkeypatch):
    weeks = {"No move is worth making this week.": make_week(),
             "resets every squad": make_week([("FWD", 50)], redraft_gw=18, notes=["The redraft resets every squad."])}
    for text, week in weeks.items():
        monkeypatch.setattr(ld, "build_week", lambda raw, week=week: week)

        async def test(browser):
            browser.open("planner")
            await until(lambda: text in browser.html("planner-body") + browser.html("planner-header"))
            await asyncio.sleep(0.3)
            assert "Add to plan" not in browser.html("planner-body")
        browse(test)
