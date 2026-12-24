from collections import Counter

import pandas as pd
import pytest

import draft_logic as logic
from conftest import OWNERS, make_player


def horizon(rows, first_gw=19):
    """rows: name -> (adjusted, raw) per week, as a number or {gw: value}."""
    records = []
    for name, (adj, raw) in rows.items():
        record = {"full_name": name}
        for gw in range(first_gw, 39):
            record[f"gw{gw}_predicted_points_adj"] = adj.get(gw, 1.0) if isinstance(adj, dict) else adj
            record[f"gw{gw}_predicted_points"] = raw.get(gw, 1.0) if isinstance(raw, dict) else raw
        records.append(record)
    return pd.DataFrame(records)


def board(n=60):
    rows = [make_player(p * 100 + i + 1, pos) | {"ros_points": 100.0 - i}
            for p, pos in enumerate(logic.POSITIONS) for i in range(n)]
    return pd.DataFrame(rows).drop(columns="vor")


def overrides(*rows):
    return pd.DataFrame(rows, columns=["player_id", "name", "games_missed", "ros_points", "note"])


# --- ros_points ---

def test_ros_points_excludes_gw19():
    points, _ = logic.compute_ros_points(horizon({"a": ({19: 1000.0}, {19: 1000.0})}))
    assert points[0] == 19


def test_ros_points_blank_weeks():
    nan = float("nan")
    points, fallback = logic.compute_ros_points(horizon({
        "blank": ({25: nan}, {25: nan}),
        "adjustment_missing": ({25: nan}, {25: 3.0}),
    }))
    assert points.tolist() == [18, 21]
    assert fallback.tolist() == [0, 1]


def test_ros_points_missing_column():
    with pytest.raises(ValueError, match="gw38"):
        logic.compute_ros_points(horizon({"a": (1.0, 1.0)}).drop(columns="gw38_predicted_points_adj"))


# --- Overrides and VOR ---

def test_vor_replacement_levels():
    df = logic.compute_vor(board())
    for pos, rank in {"GK": 15, "DEF": 42, "MID": 45, "FWD": 22}.items():
        in_pos = df[df["position"] == pos].reset_index(drop=True)
        assert in_pos.loc[rank - 1, "vor"] == 0
        assert in_pos.loc[0, "vor"] == rank - 1
    assert df["vor"].is_monotonic_decreasing


def test_overrides_apply_before_vor():
    # Zeroing the best GK moves the replacement level down one place.
    df = logic.compute_vor(logic.apply_overrides(board(), overrides((1, "Player1", None, 0, "out"))))
    gks = df[df["position"] == "GK"].set_index("player_id")
    assert gks.loc[1, "ros_points"] == 0
    assert gks.loc[16, "vor"] == 0
    assert gks.loc[1, "override_note"] == "set to 0: out"


def test_games_missed_scales_and_ros_points_wins():
    df = logic.apply_overrides(board(), overrides((1, "player1", 19, None, None), (2, "Player2", 9.5, None, ""),
                                                  (3, "Player3", 5, 12, ""))).set_index("player_id")
    assert df.loc[1, "ros_points"] == 0
    assert df.loc[2, "ros_points"] == pytest.approx(99 / 2)
    assert df.loc[3, "ros_points"] == 12


@pytest.mark.parametrize("row, message", [
    ((9999, "Player1", 1, None, ""), "unknown player_id"),
    ((1, "Haaland", 1, None, ""), "not 'Haaland'"),
    ((1, None, 1, None, ""), "not"),
    ((1, "Player1", 20, None, ""), "games_missed must be"),
    ((1, "Player1", None, None, ""), "needs games_missed or ros_points"),
    ((1, "Player1", None, "lots", ""), "not a number"),
])
def test_bad_overrides_are_rejected(row, message):
    with pytest.raises(ValueError, match=message):
        logic.apply_overrides(board(), overrides(row))


# --- Order ---

def test_snake_order(order):
    slots = logic.snake_order(order)
    assert len(slots) == 150
    assert set(Counter(slots).values()) == {15}
    assert slots[:10] == order
    assert slots[9] == slots[10] and slots[19] == slots[20]
    assert slots[10:20] == order[::-1]
    assert slots[140:] == order
    assert [logic.round_of(i) for i in (0, 9, 10, 149)] == [1, 1, 2, 15]


def test_reverse_standings():
    df = pd.DataFrame({"owner_name": OWNERS, "rank": range(1, 11)}).sample(frac=1, random_state=1)
    assert logic.reverse_standings(df, OWNERS) == OWNERS[::-1]


@pytest.mark.parametrize("ranks", [[1, 2, 3, 4, 5, 6, 7, 8, 9, 9], [1, 2, 3, 4, 5, 6, 7, 8, 9, None]])
def test_unclean_standings_are_rejected(ranks):
    with pytest.raises(ValueError):
        logic.reverse_standings(pd.DataFrame({"owner_name": OWNERS, "rank": ranks}), OWNERS)


def test_missing_owner_is_rejected():
    with pytest.raises(ValueError):
        logic.reverse_standings(pd.DataFrame({"owner_name": OWNERS[:9], "rank": range(1, 10)}), OWNERS)


def test_parse_order():
    assert logic.parse_order(", ".join(OWNERS).lower(), OWNERS) == OWNERS
    for bad in ("Doug,Dave", "Nobody," + ",".join(OWNERS[1:]), ",".join(OWNERS[:9] + ["Lucas"])):
        with pytest.raises(ValueError):
            logic.parse_order(bad, OWNERS)


# --- Eligibility and recommendations ---

def test_position_quotas(players):
    squad = [1, 2, 101, 102, 103, 104, 105]
    assert logic.open_positions(squad, players) == ["MID", "FWD"]


def test_check_pick_rejects_taken_and_full(order, players):
    assert "already taken by Lucas" in logic.check_pick(1, order, [1], players)
    # Lucas has picks 1, 20, 21, 40, 41. Give Lucas three forwards by pick 21.
    picks = [301] + list(range(101, 119)) + [302, 303] + list(range(201, 219))
    assert logic.snake_order(order)[len(picks)] == "Lucas"
    assert "already has 3 FWD" in logic.check_pick(304, order, picks, players)
    assert logic.check_pick(240, order, picks, players) is None


def squad_of(gk, defs, mids, fwds):
    return [*range(1, 1 + gk), *range(101, 101 + defs), *range(201, 201 + mids), *range(301, 301 + fwds)]


@pytest.mark.parametrize("counts, legal", [
    ((1, 4, 4, 2), True), ((1, 3, 5, 2), True), ((1, 5, 2, 3), True), ((1, 5, 4, 1), True), ((1, 5, 5, 3), True),
    ((1, 4, 4, 1), False),  # only ten
    ((2, 4, 4, 1), False),  # eleven players, but two are goalkeepers
    ((1, 5, 5, 0), False), ((1, 2, 5, 3), False), ((0, 5, 5, 3), False),
])
def test_starting_xi(players, counts, legal):
    assert logic.has_starting_xi(squad_of(*counts), players) == legal


def test_second_goalkeeper_waits_for_a_starting_xi(players):
    assert "GK" in logic.recommendable_positions([], players)
    assert "GK" not in logic.recommendable_positions(squad_of(1, 0, 0, 0), players)
    assert logic.recommendable_positions(squad_of(1, 5, 5, 0), players) == ["FWD"]
    assert "GK" in logic.recommendable_positions(squad_of(1, 4, 4, 2), players)
    assert logic.recommendable_positions(squad_of(1, 5, 5, 3), players) == ["GK"]


def test_recommend_highest_vor(order, players):
    best, eligible = logic.recommend(order, [], players)
    assert best["player_id"] == 301
    assert len(eligible) == len(players)
    assert logic.recommend(order, [301], players)[0]["player_id"] == 201


def test_full_draft_fills_every_squad_with_no_club_limit(order, players):
    picks = []
    for _ in range(150):
        best, _ = logic.recommend(order, picks, players)
        assert logic.check_pick(best["player_id"], order, picks, players) is None
        picks.append(best["player_id"])
    assert len(set(picks)) == 150
    for owner in order:
        squad = logic.get_squad(owner, order, picks)
        assert Counter(players[i]["position"] for i in squad) == logic.POS_QUOTA
        assert Counter(players[i]["club"] for i in squad) == {"Club A": 15}
        second_gk = [i for i, p in enumerate(squad) if players[p]["position"] == "GK"][1]
        assert logic.has_starting_xi(squad[:second_gk], players)


# --- Names ---

@pytest.fixture
def named():
    rows = [make_player(1, "MID", 5, "Ødegaard", "Martin Ødegaard"),
            make_player(2, "MID", 1, "Wilson", "Harry Wilson"),
            make_player(3, "FWD", 9, "Wilson", "Callum Wilson"),
            make_player(4, "DEF", 20, "Wilson-Esbrand", "Josh Wilson-Esbrand"),
            make_player(5, "MID", 3, "B.Fernandes", "Bruno Borges Fernandes"),
            make_player(6, "DEF", 3, "O'Reilly", "Nico O'Reilly")]
    return {p["player_id"]: p for p in rows}


@pytest.mark.parametrize("query, expected", [
    ("odegaard", [1]), ("ØDEGAARD", [1]), ("wilson", [3, 2, 4]), ("callum wil", [3]), ("b fernandes", [5]),
    ("bruno", [5]), ("wilson esb", [4]), ("oreilly", [6]), ("#2", [2]), ("#99", []), ("nobody", []), ("--", []),
])
def test_find_players(named, query, expected):
    assert [p["player_id"] for p in logic.find_players(query, named)] == expected


# --- Sync ---

ENTRY = {owner: 100 + i for i, owner in enumerate(OWNERS)}
OWNER_BY_ENTRY = {entry: owner for owner, entry in ENTRY.items()}


def payload(order, ids):
    slots = logic.snake_order(order)
    return {"choices": [{"index": i + 1, "element": player_id, "entry": ENTRY[slots[i]]}
                        for i, player_id in enumerate(ids)]}


def test_sync_returns_only_new_picks(order, players):
    site = payload(order, [1, 2, 3, None])
    site["choices"].reverse()
    assert logic.validate_sync(site, order, [1], players, OWNER_BY_ENTRY) == [2, 3]
    assert logic.validate_sync({"choices": []}, order, [], players, OWNER_BY_ENTRY) == []


def test_sync_without_index_uses_round_and_pick(order, players):
    site = payload(order, list(range(1, 11)) + [101, 102])
    for choice in site["choices"]:
        number = choice.pop("index")
        choice["round"], choice["pick"] = (number - 1) // 10 + 1, (number - 1) % 10 + 1
    assert logic.validate_sync(site, order, [], players, OWNER_BY_ENTRY)[-2:] == [101, 102]


def test_sync_skips_comparison_for_added_players(order, players):
    players[-1] = make_player(-1, "MID")
    assert logic.validate_sync(payload(order, [999, 2]), order, [-1], players, OWNER_BY_ENTRY) == [2]


@pytest.mark.parametrize("site_ids, picks, message", [
    ([1], [1, 2], "lists 1 picks but you have recorded 2"),
    ([5, 2], [1], "pick 1 is Player5 on the site"),
    ([1, 1], [], "already taken"),
    ([1, 999], [], "not on the board"),
    ([1, None, 3], [], "without gaps"),
])
def test_sync_mismatches(order, players, site_ids, picks, message):
    with pytest.raises(logic.SyncError, match=message):
        logic.validate_sync(payload(order, site_ids), order, picks, players, OWNER_BY_ENTRY)


def test_sync_wrong_owner(order, players):
    with pytest.raises(logic.SyncError, match="belongs to"):
        logic.validate_sync(payload(order[::-1], [1]), order, [], players, OWNER_BY_ENTRY)


@pytest.mark.parametrize("bad", [None, [], {}, {"choices": None}, {"choices": [{}]}, {"choices": ["x"]},
                                 {"choices": [{"index": "1", "element": 1, "entry": 100}]}])
def test_sync_malformed(order, players, bad):
    with pytest.raises(logic.SyncError):
        logic.validate_sync(bad, order, [], players, OWNER_BY_ENTRY)
