import json
import re
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main  # noqa: F401  (puts the other folders on the path)
import league_history
from gameweek_points import GameweekPoints
from pages import league
from squad_selection import get_owner_dict

ENTRIES = [int(entry) for entry in get_owner_dict()]


def make_raw(finished=True, **changes):
    matches = [{"event": 1, "finished": finished, "started": finished, "league_entry_1": i, "league_entry_1_points": 30 + i,
                "league_entry_2": i + 1, "league_entry_2_points": 20} for i in range(0, 10, 2)]
    return {"details": {"matches": matches, "league_entries": [{"id": i, "entry_id": e} for i, e in enumerate(ENTRIES)],
                        "league": {"drafts": [{"event": 1}, {"event": 20}]}},
            "bootstrap": {"teams": [{"id": 1, "short_name": "ARS"}],
                          "elements": [{"id": 7, "code": 70, "web_name": "Saka", "team": 1}]},
            "classic": {"elements": [{"id": 9, "code": 70}]},
            "transactions": {"transactions": []}, "trades": {"trades": []}, **changes}


@pytest.fixture
def history(tmp_path):
    (tmp_path / "original_squads.json").write_text(json.dumps({str(e): [7] for e in ENTRIES}))
    return tmp_path


def test_points_are_matched_by_code_and_fetched_once():
    fetched = []
    source = GameweekPoints(lambda gw: fetched.append(gw) or {9: gw * 10, 8: 1})
    raw = make_raw()
    for gws in ([1], [1, 2]):
        points = source.get(gws, raw["bootstrap"]["elements"], raw["classic"]["elements"])
    assert points == {(7, 1): 10, (7, 2): 20} and fetched == [1, 2]


def test_page_survives_missing_data(history):
    def fail(gw):
        raise requests.ConnectionError
    good = GameweekPoints(lambda gw: {9: 6})
    full = league.build_league(make_raw(), good, history)
    assert full.last_gw == 1 and full.swaps == [] and full.pickups == [] and full.drafted[0]["points"] == 6
    no_moves = league.build_league(make_raw(trades=None), good, history)
    assert no_moves.pickups is None and no_moves.swaps is None and no_moves.drafted is None and no_moves.results
    for raw, source in ((make_raw(classic=None), good), (make_raw(), GameweekPoints(fail))):
        part = league.build_league(raw, source, history)
        assert part.results and part.pickups is None and part.drafted is None
    assert league.build_league(make_raw(finished=False), good, history).last_gw is None


@pytest.mark.parametrize("points", [[(0, 0.0)], [(3, 3.0), (0, 1.5)], [(31, 34.7), (12, 9.33)], [(90, 71.2), (40, 41.0)]])
def test_luck_chart_fits_its_axis(points):
    rows = [{"owner": f"T{i}", "actual": a, "deserved": d, "luck": a - d, "place": i + 1, "deserved_place": i + 1} for i, (a, d) in enumerate(points)]
    html = str(league.luck_chart(rows))
    places = [float(p) for p in re.findall(r"left: ?([-\d.]+)%", html)]
    assert places and all(0 <= p <= 100 for p in places)
    assert html.count('class="dot actual"') == len(rows) + 1  # one each, and the legend's


@pytest.mark.parametrize("place, deserved_place, shown", [(3, 1, "up\">▲2<"), (1, 4, "down\">▼3<"), (2, 2, "\">–<")])
def test_place_change(place, deserved_place, shown):
    assert shown in str(league.place_change({"place": place, "deserved_place": deserved_place}))


@pytest.mark.parametrize("points, longest, width", [(5, 10, "50.0%"), (10, 10, "100.0%"), (-1, 10, "0.0%"), (0, 0, "0.0%")])
def test_move_bar(points, longest, width):
    assert f"width: {width}" in str(league.move_bar("Saka", "Doug · GW1", points, longest, 1))


def test_swap_card_puts_the_award_winner_first():
    row = {"owner": "Doug", "in": 1, "out": 2, "in_points": 3, "out_points": 12, "gain": -9}
    html = str(league.swap_card("worst_drop", [row], {1: "Saka", 2: "Isak"}.get, 12))
    assert "lost 9 points" in html and html.index("Isak") < html.index("Saka")
    assert re.findall(r"width: ([\d.]+)%", html) == ["100.0", "25.0"]
    html = str(league.swap_card("best_pickup", [{**row, "in_points": 1, "out_points": 0, "gain": 1}], {1: "Saka", 2: "Isak"}.get, 12))
    assert "gained 1 point<" in html and html.index("Saka") < html.index("Isak")


def test_week_chart():
    def row(owner, points, rival, rival_points, league_points):
        return {"owner": owner, "points": points, "rival": rival, "rival_points": rival_points, "league_points": league_points}
    html = str(league.week_chart([row("A", 20, "B", 40, 0), row("B", 40, "A", 20, 3), row("C", 30, "D", 30, 1)]))
    assert re.findall(r'tip-row (won|lost|drew)"', html) == ["won", "drew", "lost"]
    assert re.findall(r"height: ([\d.]+)%", html) == ["100.0", "75.0", "50.0"]
    assert "Beat A (20)" in html and "Drew with D (30)" in html and "Lost to B (40)" in html


def test_split_bar():
    html = str(league.split_bar("Saka", "Saka", "", {"points": 30, "kept": 10, "after": 20}, 40))
    assert 'class="kept" style="width: 25.0%"' in html and 'class="after" style="width: 50.0%"' in html
    assert "%" not in str(league.split_bar("Saka", "Saka", "", {"points": -1, "kept": -1, "after": 0}, 0))
    assert league.change_note([(5, "dropped"), (9, "back")]) == "Dropped GW5, back GW9" and league.change_note([]) == ""


def test_saved_moves_survive_fpl_clearing_its_copy(history):
    raw = {"transactions": {"transactions": [{"id": 1, "result": "a"}]}, "trades": {"trades": []}}
    league_history.save(raw, history)
    raw["transactions"]["transactions"] = [{"id": 2, "result": "a"}]
    league_history.save(raw, history)
    assert [t["id"] for t in league_history.read_saved("transactions", history)] == [1, 2]
