import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main  # noqa: F401  (puts the other folders on the path)
import league_stats as ls

NAMES = {100 + i: f"T{i}" for i in range(10)}


def make_details(rng, finished=5, started=6):
    matches = []
    for gw in range(1, 9):
        teams = rng.sample(range(10), 10)
        for a, b in zip(teams[::2], teams[1::2]):
            played = gw <= started
            matches.append({"event": gw, "finished": gw <= finished, "started": played, "league_entry_1": a, "league_entry_2": b,
                            "league_entry_1_points": rng.randint(20, 40) if played else 0,
                            "league_entry_2_points": rng.randint(20, 40) if played else 0})
    return {"matches": matches, "league_entries": [{"id": i, "entry_id": 100 + i} for i in range(10)]}


@pytest.mark.parametrize("seed", range(20))
def test_results_luck_and_awards(seed):
    details = make_details(random.Random(seed))
    results = ls.finished_results(details, NAMES)
    assert {r["gw"] for r in results} == {1, 2, 3, 4, 5} and len(results) == 50
    table = ls.luck_table(results)
    assert [r["deserved"] for r in table] == sorted((r["deserved"] for r in table), reverse=True)
    for row in table:
        mine = [r for r in results if r["owner"] == row["owner"]]
        assert row["actual"] == sum(r["league_points"] for r in mine)
        deserved = 0
        for r in mine:  # the same thing, worked out by playing everyone each week
            others = [o["points"] for o in results if o["gw"] == r["gw"] and o["owner"] != r["owner"]]
            deserved += sum(3 if r["points"] > p else 1.5 if r["points"] == p else 0 for p in others) / 9
        assert row["deserved"] == pytest.approx(deserved)
    awards = ls.weekly_awards(results, 5)
    week = [r for r in results if r["gw"] == 5]
    assert all(r["points"] == max(x["points"] for x in week) for r in awards["top_score"])
    assert all(r["points"] < r["rival_points"] for r in awards["unluckiest_loss"])
    assert all(r["points"] > r["rival_points"] for r in awards["luckiest_win"] + awards["biggest_thrashing"])


def test_luck_table_places():
    def match(gw, a, a_points, b, b_points):
        won = 3 if a_points > b_points else 0
        return [{"gw": gw, "owner": a, "points": a_points, "rival": b, "rival_points": b_points, "league_points": won},
                {"gw": gw, "owner": b, "points": b_points, "rival": a, "rival_points": a_points, "league_points": 3 - won}]
    table = ls.luck_table(match(1, "A", 50, "B", 40) + match(1, "C", 30, "D", 20))
    # A and C both won, and A scored more. B lost with the second-best score.
    assert [(r["owner"], r["place"], r["deserved_place"]) for r in table] == [("A", 1, 1), ("B", 3, 2), ("C", 2, 3), ("D", 4, 4)]


def test_all_draws_give_no_winner_awards():
    results = [{"gw": 1, "owner": o, "points": 30, "rival": r, "rival_points": 30, "league_points": 1}
               for o, r in (("A", "B"), ("B", "A"))]
    awards = ls.weekly_awards(results, 1)
    assert len(awards["top_score"]) == 2 and not awards["luckiest_win"] and not awards["unluckiest_loss"]


def test_transfers_follow_ownership():
    def move(n, gw, player_in, player_out, result="a"):
        return {"id": n, "added": f"2026-10-{n:02}T00:00:00Z", "event": gw, "entry": 100, "result": result,
                "element_in": player_in, "element_out": player_out}
    points = {(p, g): p * 100 + g for p in (1, 2, 3, 4) for g in range(1, 9)}
    moves = [move(1, 2, 1, 2), move(2, 4, 3, 1), move(3, 4, 4, 3), move(4, 5, 2, 4, result="do"), move(5, 6, 2, 4)]
    pickups, drops = ls.transfer_verdicts(ls.squad_moves(moves, [], NAMES), points, draft_gws=[1, 7], last_gw=8)
    found = {(r["player"], r["from_gw"], r["to_gw"]): r["points"] for r in pickups}
    # 3 came and went within GW4. The refused move does nothing. GW7 is a new draft.
    assert found == {(1, 2, 3): 205, (4, 4, 5): 809, (2, 6, 6): 206}
    found = {(r["player"], r["from_gw"], r["to_gw"]): r["points"] for r in drops}
    assert found == {(2, 2, 5): 814, (1, 4, 6): 315, (3, 4, 6): 915, (4, 6, 6): 406}


def test_weekly_swaps_and_their_awards():
    def move(n, gw, player_in, player_out, entry=100, result="a"):
        return {"id": n, "added": f"2026-10-{n:02}T00:00:00Z", "event": gw, "entry": entry, "result": result,
                "element_in": player_in, "element_out": player_out}

    def swaps(moves, trades=()):
        found = ls.weekly_swaps(moves, ls.squad_moves(moves, trades, NAMES), points, NAMES, 3)
        return [(s["gw"], s["owner"], s["in"], s["out"], s["gain"]) for s in found]
    points = {(p, g): p for p in range(1, 10) for g in range(1, 5)}
    assert swaps([move(1, 2, 5, 1), move(2, 2, 6, 2, result="do"), move(3, 4, 6, 2)]) == [(2, "T0", 5, 1, 4)]
    assert swaps([move(1, 2, 5, 1), move(2, 2, 9, 5)]) == [(2, "T0", 9, 1, 8)]  # 5 came and went
    assert swaps([move(1, 2, 5, 1), move(2, 2, 1, 5)]) == []  # back where it started
    assert swaps([move(1, 2, 5, 1), move(2, 2, 1, 3)]) == [(2, "T0", 5, 3, 2)]  # 1 came back, for 3
    trade = {"event": 2, "offered_entry": 100, "received_entry": 101, "response_time": "2026-10-20T00:00:00Z", "state": "p",
             "tradeitem_set": [{"element_in": 8, "element_out": 5}]}
    assert swaps([move(1, 2, 5, 1), move(2, 2, 4, 6)], [trade]) == [(2, "T0", 4, 6, -2)]  # 5 was traded away

    moves = [move(1, 2, 5, 1), move(2, 2, 6, 2, 101), move(3, 2, 3, 9, 102), move(4, 3, 7, 7 - 1, 102)]
    rows = ls.weekly_swaps(moves, ls.squad_moves(moves, [], NAMES), points, NAMES, 3)
    awards = ls.swap_awards(rows, 2)
    assert [s["owner"] for s in awards["best_pickup"]] == ["T0", "T1"] and [s["out"] for s in awards["worst_drop"]] == [9]
    assert len(ls.swap_awards(rows, 3)["best_pickup"]) == 1 and ls.swap_awards(rows, 3)["worst_drop"] == []
    assert ls.swap_awards(rows, 1) == {"best_pickup": [], "worst_drop": []}


def test_transfer_rankings():
    def move(n, gw, player_in, player_out):
        return {"added": f"2026-10-{n:02}T00:00:00Z", "event": gw, "entry": 100, "result": "a",
                "element_in": player_in, "element_out": player_out}
    points = {(1, g): 5 for g in range(1, 11)} | {(2, g): 6 for g in range(5, 11)} | {(3, 10): 17} | {(4, 9): 1, (4, 10): 30}
    moves = [move(1, 1, 1, 11), move(2, 5, 2, 12), move(3, 10, 3, 13), move(4, 7, 4, 14)]
    pickups, _ = ls.transfer_verdicts(ls.squad_moves(moves, [], NAMES), points, [1], 10)
    # 1 has the most points, but 4 and 2 the most per week. 3 has had only one week.
    assert [(m["player"], m["per_week"]) for m in ls.top_per_week(pickups, 5)] == [(4, 7.75), (2, 6), (1, 5)]
    assert [m["player"] for m in ls.top_per_week(pickups, 2)] == [4, 2]
    # 4's big week was his fourth, so it does not count here.
    found = [(m["player"], m["from_gw"], m["early_to_gw"], m["early_points"]) for m in ls.top_early(pickups, 5)]
    assert found == [(2, 5, 7, 18), (3, 10, 10, 17), (1, 1, 3, 15), (4, 7, 9, 1)]


def test_draft_report():
    points = {(p, 20): 10 for p in range(1, 31)} | {(15, 20): 40, (3, 20): 0}
    rows = ls.draft_report([(p, 100, p) for p in range(1, 31)], points, NAMES, 20, 20)
    assert rows[0]["player"] == 15 and rows[0]["gain"] == 30 and rows[-1]["player"] == 3


def test_public_code_never_touches_forecasts():
    folder = Path(ls.__file__).parent
    for path in (folder / "league_stats.py", folder / "pages" / "league.py"):
        code = path.read_text(encoding="utf-8")
        for word in ("build_week", "find_forecast", "predictions", "planner", "transfer_session", "draft_board", "watchlist"):
            assert not re.search(word, code), f"{path.name} mentions {word}"


def test_trades_end_ownership_but_are_not_listed():
    points = {(p, g): p * 100 + g for p in (1, 2, 3) for g in range(1, 7)}
    pickup = {"id": 1, "added": "2026-10-01T00:00:00Z", "event": 2, "entry": 100, "result": "a", "element_in": 1, "element_out": 2}
    trade = {"id": 1, "event": 4, "offered_entry": 100, "received_entry": 101, "response_time": "2026-10-20T00:00:00Z",
             "state": "p", "tradeitem_set": [{"element_in": 3, "element_out": 1}]}

    def verdicts(state):
        pickups, drops = ls.transfer_verdicts(ls.squad_moves([pickup], [{**trade, "state": state}], NAMES), points, [1], 6)
        return ([(r["owner"], r["player"], r["from_gw"], r["to_gw"]) for r in found] for found in (pickups, drops))
    assert list(verdicts("p")) == [[("T0", 1, 2, 3)], [("T0", 2, 2, 6)]]
    assert list(verdicts("v")) == [[("T0", 1, 2, 6)], [("T0", 2, 2, 6)]]


def test_squad_report():
    def move(gw, player_in, player_out, day):
        return {"added": f"2026-10-{day:02}", "event": gw, "entry": 100, "result": "a", "element_in": player_in, "element_out": player_out}
    trade = {"event": 3, "offered_entry": 100, "received_entry": 101, "response_time": "2026-10-09", "state": "p",
             "tradeitem_set": [{"element_in": 3, "element_out": 2}]}
    # 1 leaves for GW2 and is back for GW4. 5 leaves and returns within GW2. GW5 is after the report ends.
    moves = [move(2, 9, 1, 1), move(2, 9, 5, 2), move(2, 5, 9, 3), move(4, 1, 9, 10), move(5, 9, 5, 11)]
    history = ls.squad_moves(moves, [trade], NAMES)
    points = {(p, gw): p * 10 + gw for p in (1, 2, 3, 5) for gw in range(1, 6)}
    first, second = ls.squad_report({101: [3], 100: [1, 2, 5]}, points, NAMES, 4, history)
    assert (first["owner"], first["points"], first["kept"], first["after"]) == ("T0", 350, 278, 72)
    assert first["players"] == [
        {"player": 5, "points": 210, "kept": 210, "after": 0, "changes": []},
        {"player": 2, "points": 90, "kept": 43, "after": 47, "changes": [(3, "traded")]},
        {"player": 1, "points": 50, "kept": 25, "after": 25, "changes": [(2, "dropped"), (4, "back")]}]
    assert second["players"] == [{"player": 3, "points": 130, "kept": 63, "after": 67, "changes": [(3, "traded")]}]
