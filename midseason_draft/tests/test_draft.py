import builtins
import json
import random
from collections import Counter

import pandas as pd
import pytest
import requests

import draft
import draft_session
from conftest import OWNERS, make_player
from squad_selection import get_owner_dict


@pytest.fixture
def type_in(monkeypatch):
    """Feeds lines to input(); running out acts like closing the window."""
    def feed(*lines):
        remaining = iter(lines)

        def fake_input(prompt=""):
            try:
                return next(remaining)
            except StopIteration:
                raise EOFError from None
        monkeypatch.setattr(builtins, "input", fake_input)
    return feed


@pytest.fixture
def game(order, players, tmp_path):
    return draft.Draft(players, "hash", order, tmp_path)


def saved(tmp_path):
    return json.loads((tmp_path / "draft_save.json").read_text(encoding="utf-8"))


def run_until_input_ends(game):
    with pytest.raises(draft.Quit):
        game.run()


def test_blank_never_picks_for_others_but_accepts_my_recommendation(game, type_in):
    type_in("", "", "#1", "#2", "#3", "")
    run_until_input_ends(game)
    assert game.slots[3] == "Doug"
    assert game.picks == [1, 2, 3, 301]


def test_taken_player_and_unknown_name_are_not_recorded(game, type_in, capsys):
    type_in("#1", "#1", "zzz")
    run_until_input_ends(game)
    assert game.picks == [1]
    assert "already taken by Lucas" in capsys.readouterr().out


def test_ambiguous_name_shows_list(game, type_in, capsys):
    game.players[901] = make_player(901, "MID", name="Wilson", full_name="Harry Wilson")
    game.players[902] = make_player(902, "FWD", name="Wilson", full_name="Callum Wilson")
    type_in("wilson", "", "wilson", "2")
    run_until_input_ends(game)
    assert game.picks == [902]
    assert "Harry Wilson" in capsys.readouterr().out


def test_single_remaining_match_is_not_guessed(game, type_in):
    game.players[901] = make_player(901, "MID", name="Wilson", full_name="Harry Wilson")
    game.players[902] = make_player(902, "FWD", name="Wilson", full_name="Callum Wilson")
    type_in("#901", "wilson", "")
    run_until_input_ends(game)
    assert game.picks == [901]


def test_save_undo_and_resume_restore_exact_state(game, type_in, players, tmp_path, monkeypatch):
    game.record(1)
    after_one = saved(tmp_path)
    game.record(2)
    type_in("New Guy", "Club B", "mid")
    game.ask_for_missing_player()
    assert game.picks == [1, 2, -1]

    type_in("resume")
    base_players = {i: p for i, p in players.items() if i > 0}
    state = draft.load_saved(tmp_path / "draft_save.json", base_players, "hash")
    resumed = draft.Draft(base_players, "hash", state["order"], tmp_path, state["picks"], state["added"])
    assert (resumed.picks, resumed.players, resumed.slots) == (game.picks, game.players, game.slots)

    resumed.undo()
    assert -1 not in resumed.players
    resumed.undo()
    assert saved(tmp_path) == after_one
    resumed.undo()
    resumed.undo()
    assert resumed.picks == []


def test_new_draft_keeps_the_old_save(game, type_in, players, tmp_path):
    game.record(1)
    type_in("", "new")
    assert draft.load_saved(tmp_path / "draft_save.json", players, "hash") is None
    assert len(list(tmp_path.glob("draft_save_*.json"))) == 1


def test_resume_warnings(game, type_in, players, tmp_path, capsys):
    game.record(1)
    type_in("resume")
    assert draft.load_saved(tmp_path / "draft_save.json", players, "other")["picks"] == [1]
    assert "board has changed" in capsys.readouterr().out
    type_in("resume", "quit")
    with pytest.raises(draft.Quit):
        draft.load_saved(tmp_path / "draft_save.json", {2: players[2]}, "hash")
    (tmp_path / "draft_save.json").write_text("{half", encoding="utf-8")
    type_in("resume", "quit")
    with pytest.raises(draft.Quit):
        draft.load_saved(tmp_path / "draft_save.json", players, "hash")


def test_changed_order_must_fit_saved_picks(order, players):
    with pytest.raises(draft.DraftError, match="do not fit"):
        draft.check_replay(order, {"picks": [1, 1], "added": []}, players)
    draft.check_replay(order, {"picks": [1, 2], "added": []}, players)


def test_add_rejects_full_position(game, type_in):
    game.picks = [301, *range(101, 119), 302, 303, *range(201, 219)]
    type_in("New Guy", "Club B", "FWD")
    with pytest.raises(draft.DraftError, match="already has 3 FWD"):
        game.ask_for_missing_player()
    assert len(game.picks) == 39 and -1 not in game.players


def test_failed_save_does_not_stop_the_draft(game, monkeypatch, capsys):
    monkeypatch.setattr(draft_session.os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError("locked")))
    monkeypatch.setattr(draft_session.time, "sleep", lambda s: None)
    game.record(1)
    assert game.picks == [1]
    assert "Could not save" in capsys.readouterr().out


def test_goalkeeper_reminder(game, capsys):
    for player_id in (101, 102, 103):
        game.record(player_id)
    game.record(1)
    assert "watchlist until you have a full starting XI" in capsys.readouterr().out


def test_confirm_order(type_in, order):
    type_in("", "n", "Doug", ",".join(OWNERS[::-1]), "y")
    assert draft.confirm_order(order, OWNERS) == OWNERS[::-1]


def test_full_draft(game, type_in, tmp_path):
    """Doug accepts every recommendation; everyone else is typed in, with an undo on the way."""
    lines = []
    picks = []
    for slot in game.slots:
        best = draft.logic.recommend(game.order, picks, game.players)[0]["player_id"]
        picks.append(best)
        lines.append("" if slot == "Doug" else f"#{best}")
        if len(picks) == 40:
            lines += ["undo", "undo", lines[-2], lines[-1]]
    type_in(*lines, "undo", lines[-1], "")
    game.run()
    results = pd.read_csv(tmp_path / "draft_results.csv")
    assert results["player_id"].tolist() == picks
    assert results["player_id"].is_unique
    for _, squad in results.groupby("owner"):
        assert Counter(squad["position"]) == {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}


# --- Sync ---

class Response:
    def __init__(self, body):
        self.text = body

    def raise_for_status(self):
        pass

    def json(self):
        return json.loads(self.text)


def site(game, ids):
    entries = {owner: int(entry) for entry, owner in get_owner_dict().items()}
    return json.dumps({"choices": [{"index": i + 1, "element": p, "entry": entries[game.slots[i]]}
                                   for i, p in enumerate(ids)]})


def test_sync_records_after_confirmation(game, type_in, monkeypatch, tmp_path):
    monkeypatch.setattr(requests, "get", lambda *a, **k: Response(site(game, [1, 2, 3])))
    game.record(1)
    type_in("n")
    game.handle("sync")
    assert game.picks == [1]
    type_in("")
    game.handle("sync")
    assert game.picks == [1, 2, 3] == saved(tmp_path)["picks"]


@pytest.mark.parametrize("body", ["<html>busy</html>", "{}", '{"choices": [{"element": 1}]}'])
def test_sync_bad_response_changes_nothing(game, monkeypatch, tmp_path, body, capsys):
    monkeypatch.setattr(requests, "get", lambda *a, **k: Response(body))
    game.record(1)
    game.handle("sync")
    assert game.picks == [1]
    assert "Carry on typing" in capsys.readouterr().out
    assert (tmp_path / "sync_response.json").read_text(encoding="utf-8") == body


def test_sync_timeout_changes_nothing(game, monkeypatch, capsys):
    def slow(*args, timeout, **kwargs):
        assert sum(timeout) <= 5
        raise requests.Timeout("too slow")
    monkeypatch.setattr(requests, "get", slow)
    game.record(1)
    game.handle("sync")
    assert game.picks == [1]
    assert "Carry on typing" in capsys.readouterr().out


# --- Shared session behaviour ---

def test_change_in_another_program_is_not_overwritten(game, players, order, tmp_path):
    game.record(1)
    other = draft_session.DraftSession(dict(players), "hash", order, tmp_path, picks=[1])
    other.record(2)
    with pytest.raises(draft.DraftError, match="another window"):
        game.record(3)
    with pytest.raises(draft.DraftError, match="another window"):
        game.undo()
    assert game.picks == [1]
    assert saved(tmp_path)["picks"] == [1, 2]


def test_record_many_is_all_or_nothing(game):
    with pytest.raises(draft.DraftError, match="already taken"):
        game.record_many([1, 2, 1])
    assert game.picks == []


def test_simulated_draft_is_legal_and_undo_returns_to_my_pick(players, order, tmp_path):
    rng = random.Random(1)
    session = draft_session.DraftSession(players, "hash", order, tmp_path)
    session.simulate_until_my_turn(rng)
    assert len(session.picks) == 3
    assert session.undo_to_my_last_pick() == []  # I have not picked yet
    while not session.is_complete:
        session.record(draft.logic.recommend(order, session.picks, players)[0]["player_id"])
        session.simulate_until_my_turn(rng)
    assert len(set(session.picks)) == 150
    for owner in order:
        assert Counter(players[i]["position"] for i in session.squad(owner)) == draft.logic.POS_QUOTA
    before = list(session.picks)
    session.undo_to_my_last_pick()
    assert session.on_clock == "Doug" and session.picks == before[:143]


def with_one_goalkeeper(game, n_picks):
    """Doug (4th) takes goalkeeper 1 first; everyone then fills up legally to n_picks."""
    game.record_many([201, 202, 203, 1])
    while len(game.picks) < n_picks:
        game.record_many([draft.logic.recommend(game.order, game.picks, game.players)[0]["player_id"]])


def test_early_second_goalkeeper_needs_confirmation(game, type_in):
    with_one_goalkeeper(game, 16)
    assert game.on_clock == "Doug"
    keeper = next(i for i in range(2, 60) if i not in game.picks)
    type_in("n", "New Keeper", "Club B", "GK", "n", "y")
    game.handle(f"#{keeper}")
    game.handle("add")
    assert len(game.picks) == 16
    game.handle(f"#{keeper}")
    assert game.picks[-1] == keeper


def test_goalkeeper_check_applies_only_to_my_early_picks(game):
    game.record_many([201, 202, 203])
    game.check_early_goalkeeper("GK")  # my first
    game.record_many([1])
    game.check_early_goalkeeper("GK")  # someone else's turn
    allowed = []
    while not game.is_complete:
        if game.on_clock == "Doug":
            allowed.append((draft.logic.has_starting_xi(game.squad(), game.players), not game.is_early_goalkeeper("GK")))
        game.record_many([draft.logic.recommend(game.order, game.picks, game.players)[0]["player_id"]])
    # Refused exactly until the XI is complete, or once there are two goalkeepers anyway.
    assert all(ok for xi, ok in allowed if xi) and not any(ok for xi, ok in allowed if not xi)
    assert (False, False) in allowed and (True, True) in allowed


def test_return_note_is_shown_next_to_the_player(capsys):
    note = "missed 8, 4 back (3 starts), £7.5m: 46.6 -> 92.4"
    returned = make_player(1, "FWD", status="d", news="Knock") | {"return_note": note}
    assert note in draft.describe(returned) and "Knock" in draft.describe(returned)
    without = make_player(2, "FWD")  # as for a player entered with `add`
    draft.print_players([returned, without, without | {"return_note": ""}])
    lines = capsys.readouterr().out.splitlines()
    assert note in lines[0] and lines[1] == lines[2] and "(" not in lines[1]
