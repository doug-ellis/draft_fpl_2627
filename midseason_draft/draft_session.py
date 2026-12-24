"""One draft in progress: its picks, its save file and the actions on it.

Shared by the terminal (draft.py) and the web app (webapp/), so both follow the same
rules and can resume each other's drafts. Nothing here prints or asks for input:
problems are raised as DraftError with a message fit to show the user.
"""
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

import draft_logic as logic

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR.parent / "transfer") not in sys.path:
    sys.path.append(str(BASE_DIR.parent / "transfer"))
from squad_selection import get_owner_dict

OUTPUTS_DIR = BASE_DIR / "outputs"
SAVE_NAME = "draft_save.json"
ME = "Doug"
CHOICES_URL = "https://draft.premierleague.com/api/draft/3875/choices"
SYNC_TIMEOUT = (2, 3)  # seconds to connect, then to respond

# Simulated teams choose among their best few players, usually the best.
SIMULATED_WEIGHTS = [40, 25, 15, 12, 8]


class DraftError(Exception):
    """The action was refused and nothing changed."""


class NeedsConfirmation(DraftError):
    """The action is legal but probably a mistake. Nothing changed; ask, then repeat it."""


# --- Files ---

def write_text_safely(path, text, attempts=5):
    """Writes to a temporary file, then swaps it in, so a crash cannot leave half a
    file. OneDrive can lock files briefly, so the swap is retried."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    for attempt in range(attempts):
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.2)


def load_board(path):
    board_df = pd.read_csv(path, keep_default_na=False)
    for col in ("ros_points", "vor"):
        board_df[col] = pd.to_numeric(board_df[col])
    players = {p["player_id"]: p for p in board_df.to_dict("records")}
    return players, hashlib.sha1(path.read_bytes()).hexdigest()


def read_save(save_path, players):
    """Returns (state, problem). Exactly one of them is None."""
    try:
        state = json.loads(save_path.read_text(encoding="utf-8"))
        known = set(players) | {p["player_id"] for p in state["added"]}
        unknown = [i for i in state["picks"] if i not in known]
        state["order"], state["board_hash"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"the file cannot be read ({e})"
    if unknown:
        return None, f"it includes players missing from this board: {unknown}"
    return state, None


def set_save_aside(save_path):
    """Renames a save so a new draft can start. Returns the backup's path."""
    backup = save_path.with_name(f"draft_save_{datetime.now():%Y%m%d_%H%M%S_%f}.json")
    save_path.rename(backup)
    return backup


def check_replay(order, state, players):
    """If the order was changed on resume, the saved picks must still be legal under it."""
    players = {**players, **{p["player_id"]: p for p in state["added"]}}
    for i, player_id in enumerate(state["picks"]):
        problem = logic.check_pick(player_id, order, state["picks"][:i], players)
        if problem:
            raise DraftError(f"The saved picks do not fit this order. Pick {i + 1}: {problem} Nothing was changed.")


# --- Mock drafts ---

def simulate_pick(order, picks, players, rng):
    """A plausible pick for whoever is next, following the same rules as recommendations."""
    _, eligible = logic.recommend(order, picks, players)
    options = eligible[:len(SIMULATED_WEIGHTS)]
    return rng.choices(options, weights=SIMULATED_WEIGHTS[:len(options)])[0]["player_id"]


class DraftSession:
    def __init__(self, players, board_hash, order, save_dir, picks=None, added=None, settings=None):
        self.players = players
        self.board_hash = board_hash
        self.order = order
        self.save_dir = save_dir
        self.picks = list(picks or [])
        self.settings = settings or {}
        for player in added or []:
            self.players[player["player_id"]] = player
        self.slots = logic.snake_order(order)
        self.save_error = None
        self._text_on_disk = self._read_disk()

    # --- Saving ---

    @property
    def save_path(self):
        return self.save_dir / SAVE_NAME

    def _read_disk(self):
        try:
            return self.save_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    def _check_not_changed_elsewhere(self):
        """Stops the terminal and the web app from overwriting each other's picks."""
        try:
            on_disk = self._read_disk()
        except OSError:
            return  # briefly locked; the save itself will retry
        if on_disk != self._text_on_disk:
            raise DraftError("This draft was changed in another window or program. Nothing was recorded here. "
                             "Leave this draft and resume it to load the latest picks.")

    def save(self):
        """Saves the draft. A failure is kept in save_error rather than raised, because
        losing the save file must not stop the draft."""
        state = {
            "board_hash": self.board_hash,
            "order": self.order,
            "picks": self.picks,
            "added": [p for player_id, p in self.players.items() if player_id < 0],
            "settings": self.settings,
        }
        text = json.dumps(state, indent=1)
        try:
            write_text_safely(self.save_path, text)
            self._text_on_disk = text
            self.save_error = None
        except OSError as e:
            self.save_error = f"Could not save ({e}). The draft continues and will retry after the next pick."

    # --- Views ---

    @property
    def is_complete(self):
        return len(self.picks) == len(self.slots)

    @property
    def on_clock(self):
        return None if self.is_complete else self.slots[len(self.picks)]

    def squad(self, owner=ME):
        return logic.get_squad(owner, self.order, self.picks)

    def picks_until_mine(self):
        """0 if it is my turn, None if I have no picks left."""
        remaining = self.slots[len(self.picks):]
        return remaining.index(ME) if ME in remaining else None

    def goalkeeper_reminder(self):
        n_gk = sum(self.players[i]["position"] == "GK" for i in self.squad())
        if n_gk != 1:
            return None
        if not logic.has_starting_xi(self.squad(), self.players):
            return "Take the other goalkeepers off your site watchlist until you have a full starting XI."
        return "Make sure goalkeepers are back on your site watchlist."

    def is_early_goalkeeper(self, position):
        """True if my next pick would be a second goalkeeper before I have a full starting XI."""
        if position != "GK" or self.on_clock != ME:
            return False
        squad = self.squad()
        return ("GK" in logic.open_positions(squad, self.players) and "GK" not in
                logic.recommendable_positions(squad, self.players))

    def check_early_goalkeeper(self, position):
        """Call before recording a pick made by hand. Not used for sync, which reports what
        has already happened on the site."""
        if self.is_early_goalkeeper(position):
            mine = next(self.players[i]["name"] for i in self.squad() if self.players[i]["position"] == "GK")
            raise NeedsConfirmation(f"You already have a goalkeeper ({mine}). Your rule is no second one until "
                                    "you have a full starting XI.")

    # --- Actions: each one is saved ---

    def record_many(self, player_ids):
        """Records picks in order, or none of them if any is illegal."""
        self._check_not_changed_elsewhere()
        picks = list(self.picks)
        for player_id in player_ids:
            if len(picks) == len(self.slots):
                raise DraftError("All picks are already in.")
            problem = logic.check_pick(player_id, self.order, picks, self.players)
            if problem:
                raise DraftError(problem)
            picks.append(player_id)
        self.picks = picks
        self.save()

    def record(self, player_id):
        self.record_many([player_id])

    def undo(self, n_picks=1):
        """Removes the last picks. Returns the removed players, latest first."""
        self._check_not_changed_elsewhere()
        removed = []
        for _ in range(min(n_picks, len(self.picks))):
            player_id = self.picks.pop()
            removed.append(self.players[player_id])
            if player_id < 0:
                del self.players[player_id]
        if removed:
            self.save()
        return removed

    def undo_to_my_last_pick(self):
        """For simulated opponents: goes back to the last time I was on the clock."""
        mine = [i for i, _ in enumerate(self.picks) if self.slots[i] == ME]
        return self.undo(len(self.picks) - mine[-1]) if mine else []

    def simulate_until_my_turn(self, rng):
        picks = list(self.picks)
        while len(picks) < len(self.slots) and self.slots[len(picks)] != ME:
            picks.append(simulate_pick(self.order, picks, self.players, rng))
        new_picks = picks[len(self.picks):]
        if new_picks:
            self.record_many(new_picks)
        return new_picks

    def add_player(self, name, club, position):
        """Records a pick for someone who joined the game after prepare.py ran."""
        if not name.strip() or position not in logic.POSITIONS:
            raise DraftError("A name and a position (GK, DEF, MID, FWD) are needed.")
        player_id = min([0, *self.players]) - 1
        self.players[player_id] = {
            "player_id": player_id, "name": name, "full_name": name, "club": club, "position": position,
            "ros_points": 0.0, "vor": 0.0, "status": "a", "news": "",
        }
        try:
            self.record(player_id)
        except DraftError:
            del self.players[player_id]
            raise
        return player_id

    def fetch_new_site_picks(self):
        """Reads picks made on the site since the last one here. Records nothing."""
        import requests

        body = None
        try:
            response = requests.get(CHOICES_URL, timeout=SYNC_TIMEOUT)
            body = response.text
            response.raise_for_status()
            owner_by_entry = {int(entry): owner for entry, owner in get_owner_dict().items()}
            return logic.validate_sync(response.json(), self.order, self.picks, self.players, owner_by_entry)
        except (requests.RequestException, ValueError, logic.SyncError) as e:
            if body is not None:
                try:
                    write_text_safely(self.save_dir / "sync_response.json", body)
                except OSError:
                    pass
            raise DraftError(f"Sync failed: {e}. Nothing was recorded. Carry on typing.") from e

    def write_results(self):
        rows = []
        for i, player_id in enumerate(self.picks):
            p = self.players[player_id]
            rows.append({"pick": i + 1, "round": logic.round_of(i), "owner": self.slots[i],
                         **{col: p[col] for col in ("player_id", "name", "full_name", "club", "position",
                                                    "ros_points", "vor")}})
        path = self.save_dir / "draft_results.csv"
        write_text_safely(path, pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"))
        return path
