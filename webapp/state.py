"""The draft that is open in the app. There is one, shared by every browser tab."""
import json
import random
import uuid

from shiny import reactive

import draft_logic as logic
import draft_session as ds
from squad_selection import get_owner_dict

OWNERS = list(get_owner_dict().values())


class DraftStore:
    def __init__(self, outputs_dir=ds.OUTPUTS_DIR):
        self.outputs_dir = outputs_dir
        self.session = None
        self.is_mock = False
        # Changes whenever a draft is opened, so a click meant for another draft is ignored.
        self.token = ""
        self.rng = random.Random()
        self._version = reactive.value(0)
        self._open_token = reactive.value("")

    # --- Reactivity ---

    def watch(self):
        """Call inside a render or effect to rerun it whenever the draft changes."""
        self._version.get()

    def watch_open(self):
        """Like watch(), but only for a draft being opened or closed. Returns the token."""
        return self._open_token.get()

    def changed(self):
        self._open_token.set(self.token)  # does nothing if it is the same
        with reactive.isolate():
            self._version.set(self._version.get() + 1)

    # --- Files ---

    def save_dir(self, is_mock):
        return self.outputs_dir / "mock" if is_mock else self.outputs_dir

    def load_players(self):
        path = self.outputs_dir / "draft_board.csv"
        if not path.exists():
            raise ds.DraftError("There is no board yet. Build one on the Prepare page.")
        return ds.load_board(path)

    def table_order(self):
        """The round-1 order prepare.py worked out, or None."""
        path = self.outputs_dir / "pick_order.json"
        return json.loads(path.read_text(encoding="utf-8"))["order"] if path.exists() else None

    def saved(self, is_mock):
        """(state, problem) for the saved draft, or (None, None) if there is none."""
        path = self.save_dir(is_mock) / ds.SAVE_NAME
        if not path.exists():
            return None, None
        return ds.read_save(path, self.load_players()[0])

    def real_draft_in_progress(self):
        """True while rebuilding the board could change a real draft part-way through."""
        if self.session is not None and not self.is_mock:
            return True
        path = self.save_dir(False) / ds.SAVE_NAME
        if not path.exists():
            return False
        try:
            n_picks = len(json.loads(path.read_text(encoding="utf-8"))["picks"])
        except (OSError, ValueError, KeyError, TypeError):
            return True
        return 0 < n_picks < logic.N_ROUNDS * logic.N_TEAMS

    # --- Opening and closing ---

    def _open(self, session, is_mock):
        self.session = session
        self.is_mock = is_mock
        self.token = uuid.uuid4().hex
        self._let_opponents_pick()
        self.changed()

    def start(self, is_mock, order, auto_opponents=False):
        """Starts a new draft. An existing real save is kept as a backup; a mock is replaced."""
        players, board_hash = self.load_players()
        save_path = self.save_dir(is_mock) / ds.SAVE_NAME
        if save_path.exists():
            if is_mock:
                save_path.unlink()
            else:
                ds.set_save_aside(save_path)
        settings = {"auto_opponents": True} if is_mock and auto_opponents else {}
        self._open(ds.DraftSession(players, board_hash, order, self.save_dir(is_mock), settings=settings), is_mock)

    def resume(self, is_mock, order=None):
        state, problem = self.saved(is_mock)
        if state is None:
            raise ds.DraftError(f"This draft cannot be resumed: {problem or 'there is no saved draft'}.")
        players, board_hash = self.load_players()
        order = order or state["order"]
        ds.check_replay(order, state, players)
        self._open(ds.DraftSession(players, board_hash, order, self.save_dir(is_mock), picks=state["picks"],
                                   added=state["added"], settings=state.get("settings")), is_mock)

    def close(self):
        self.session = None
        self.token = ""
        self.changed()

    # --- Actions ---

    @property
    def auto_opponents(self):
        return self.is_mock and bool(self.session.settings.get("auto_opponents"))

    def check_current(self, token, pick_number):
        """Refuses clicks from an out-of-date screen, including the second half of a double click."""
        if self.session is None or token != self.token or pick_number != len(self.session.picks) + 1:
            raise ds.DraftError("That screen was out of date, so nothing was recorded.")

    def _let_opponents_pick(self):
        if self.auto_opponents:
            self.session.simulate_until_my_turn(self.rng)

    def _after_change(self):
        if self.session.is_complete:
            self.session.write_results()

    def pick(self, player_id, token, pick_number, confirmed=False):
        """Raises NeedsConfirmation for an early second goalkeeper, unless confirmed."""
        self.check_current(token, pick_number)
        if not confirmed:
            self.session.check_early_goalkeeper(self.session.players[player_id]["position"])
        self.session.record(player_id)
        self._let_opponents_pick()
        self._after_change()
        self.changed()

    def add_player(self, name, club, position, token, pick_number, confirmed=False):
        self.check_current(token, pick_number)
        if not confirmed:
            self.session.check_early_goalkeeper(position)
        self.session.add_player(name.strip(), club, position)
        self._let_opponents_pick()
        self._after_change()
        self.changed()

    def record_synced(self, player_ids, token, pick_number):
        self.check_current(token, pick_number)
        self.session.record_many(player_ids)
        self._after_change()
        self.changed()

    def undo(self, token, pick_number):
        self.check_current(token, pick_number)
        removed = self.session.undo_to_my_last_pick() if self.auto_opponents else self.session.undo()
        self.changed()
        return removed


def mock_order(table_order, my_slot=None):
    """The table order, or the same order with me moved to a chosen slot (1 to 10)."""
    order = list(table_order or OWNERS)
    if my_slot is not None:
        order.remove(ds.ME)
        order.insert(my_slot - 1, ds.ME)
    return order


store = DraftStore()
