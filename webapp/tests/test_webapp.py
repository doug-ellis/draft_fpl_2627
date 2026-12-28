import sys
from collections import Counter
from html import unescape
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main
from pages import live_draft, prepare_board

import draft_logic as logic
import draft_session as ds
import state

ORDER = list(state.OWNERS)


@pytest.fixture
def store(tmp_path):
    rows = [{"player_id": p * 100 + i + 1, "name": f"{pos}{i}", "full_name": f"First {pos}{i}", "club": "Club",
             "position": pos, "ros_points": 100.0 - i, "vor": 50.0 - i, "status": "a", "news": ""}
            for p, pos in enumerate(logic.POSITIONS) for i in range(60)]
    pd.DataFrame(rows).to_csv(tmp_path / "draft_board.csv", index=False)
    return state.DraftStore(tmp_path)


def next_number(store):
    return len(store.session.picks) + 1


def test_every_page_loads():
    html = main.private_app.ui["html"] if isinstance(main.private_app.ui, dict) else str(main.private_app.ui)
    for page in main.PRIVATE_PAGES:
        assert callable(page.module.page_server)
        assert f'data-value="{page.id}"' in html


def test_double_click_and_old_screens_are_ignored(store):
    store.start(False, ORDER)
    token = store.token
    store.pick(1, token, 1)
    with pytest.raises(ds.DraftError, match="out of date"):
        store.pick(2, token, 1)
    with pytest.raises(ds.DraftError, match="out of date"):
        store.undo(token, 1)
    store.start(True, ORDER)
    with pytest.raises(ds.DraftError, match="out of date"):
        store.pick(1, token, 1)
    assert store.session.picks == []


def test_mock_and_real_saves_are_separate(store, tmp_path):
    store.start(False, ORDER)
    store.pick(1, store.token, 1)
    real = (tmp_path / ds.SAVE_NAME).read_text(encoding="utf-8")
    for _ in range(2):  # the second start replaces the first mock
        store.start(True, ORDER, auto_opponents=True)
        assert len(store.session.picks) == 3
    assert (tmp_path / ds.SAVE_NAME).read_text(encoding="utf-8") == real
    assert not list(tmp_path.glob("draft_save_*"))
    store.resume(False)
    assert store.session.picks == [1] and not store.is_mock


def test_new_real_draft_keeps_a_backup(store, tmp_path):
    store.start(False, ORDER)
    store.pick(1, store.token, 1)
    store.start(False, ORDER)
    assert store.session.picks == []
    assert len(list(tmp_path.glob("draft_save_*.json"))) == 1


@pytest.mark.parametrize("auto", [True, False])
def test_full_mock(store, tmp_path, auto):
    store.start(True, state.mock_order(ORDER, 7), auto_opponents=auto)
    n_turns = 0
    while not store.session.is_complete:
        draft = store.session
        if auto:
            assert draft.on_clock == ds.ME
        best = logic.recommend(draft.order, draft.picks, draft.players)[0]
        store.pick(best["player_id"], store.token, next_number(store))
        n_turns += 1
        if n_turns == 5:  # leave and come back
            picks = list(draft.picks)
            store.close()
            store.resume(True)
            assert store.session.picks == picks and store.auto_opponents == auto
    assert n_turns == (15 if auto else 150)
    results = pd.read_csv(tmp_path / "mock" / "draft_results.csv")
    assert results["player_id"].is_unique
    for _, squad in results.groupby("owner"):
        assert Counter(squad["position"]) == logic.POS_QUOTA
    store.undo(store.token, next_number(store))
    assert store.session.on_clock == ds.ME or not auto


def test_resume_with_a_corrected_order(store):
    store.start(False, ORDER)
    # Lucas (1st) takes three forwards with picks 1, 20 and 21; Dave (2nd) takes one with pick 22.
    for i, player_id in enumerate([301, *range(101, 119), 302, 303, 304]):
        store.pick(player_id, store.token, i + 1)
    store.close()
    swapped = [ORDER[1], ORDER[0], *ORDER[2:]]
    store.resume(False, swapped)
    assert store.session.squad("Dave") == [301, 302, 303]


def test_early_second_goalkeeper_needs_confirmation(store):
    store.start(True, state.mock_order(ORDER, 1), auto_opponents=True)
    store.pick(1, store.token, 1)
    number, picks = next_number(store), list(store.session.picks)
    keeper = next(i for i in range(2, 60) if i not in picks)
    with pytest.raises(ds.NeedsConfirmation, match="already have a goalkeeper"):
        store.pick(keeper, store.token, number)
    with pytest.raises(ds.NeedsConfirmation):
        store.add_player("New Keeper", "Club", "GK", store.token, number)
    assert store.session.picks == picks
    store.pick(keeper, store.token, number, confirmed=True)
    assert store.session.picks[len(picks)] == keeper


def test_mock_order():
    assert state.mock_order(ORDER) == ORDER
    for slot in (1, 5, 10):
        order = state.mock_order(ORDER, slot)
        assert order[slot - 1] == ds.ME and sorted(order) == sorted(ORDER)


def test_rebuild_is_blocked_only_by_a_real_draft(store):
    assert not store.real_draft_in_progress()
    store.start(True, ORDER)
    store.pick(1, store.token, 1)
    assert not store.real_draft_in_progress()
    store.start(False, ORDER)
    assert store.real_draft_in_progress()
    store.close()
    assert not store.real_draft_in_progress()  # opened, but nothing picked
    store.start(False, ORDER)
    store.pick(1, store.token, 1)
    store.close()
    assert store.real_draft_in_progress()


# --- Overrides ---

def row(player_id, name, games_missed="", ros_points="", note=""):
    return dict(player_id=player_id, name=name, games_missed=games_missed, ros_points=ros_points, note=note)


def test_overrides_round_trip(store, tmp_path):
    board = pd.read_csv(tmp_path / "draft_board.csv", keep_default_na=False)
    path = tmp_path / "overrides.csv"
    rows = [row("1", "GK0", "6", note='back "soon", maybe'), row("2", "GK1"), row("3", "GK2", ros_points="40")]
    assert prepare_board.save_overrides(rows, board, path) == 2
    saved = prepare_board.load_overrides(path)
    assert saved == {"1": rows[0], "3": rows[2]}
    applied = logic.apply_overrides(board, pd.read_csv(path)).set_index("player_id")
    assert applied.loc[3, "ros_points"] == 40
    assert prepare_board.save_overrides([], board, path) == 0
    assert path.read_text(encoding="utf-8").strip() == "player_id,name,games_missed,ros_points,note"


@pytest.mark.parametrize("bad", [row("1", "GK0", "25"), row("1", "GK0", "lots"), row("1", "GK0", note="only a note"),
                                 row("999", "Nobody", "1")])
def test_invalid_overrides_are_not_written(store, tmp_path, bad):
    board = pd.read_csv(tmp_path / "draft_board.csv", keep_default_na=False)
    path = tmp_path / "overrides.csv"
    path.write_text("unchanged", encoding="utf-8")
    with pytest.raises(ValueError):
        prepare_board.save_overrides([bad], board, path)
    assert path.read_text(encoding="utf-8") == "unchanged"


def test_return_note_is_shown_next_to_the_player(store, monkeypatch):
    monkeypatch.setattr(live_draft, "store", store)
    store.start(False, ORDER)
    players = [store.session.players[i] for i in (1, 2, 3)]
    note = "missed 8, 4 back (3 starts), £7.5m: 46.6 -> 92.4"
    players[0]["return_note"], players[1]["return_note"] = note, ""  # the third has none, as on an older board
    html = str(live_draft.player_table(lambda name: name, players, store.session))
    assert note in unescape(html) and html.count("return-note") == 1
