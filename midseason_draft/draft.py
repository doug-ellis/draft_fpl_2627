"""Interactive draft assistant. Works offline once prepare.py has written the board."""
import argparse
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
sys.path.append(str(BASE_DIR.parent / "transfer"))
from squad_selection import get_owner_dict

OUTPUTS_DIR = BASE_DIR / "outputs"
ME = "Doug"
CHOICES_URL = "https://draft.premierleague.com/api/draft/3875/choices"
SYNC_TIMEOUT = (2, 3)  # seconds to connect, then to respond
MAX_LISTED = 15
COMMANDS = "undo, squad, board, add, sync, quit"


class Quit(Exception):
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive mid-season draft assistant.")
    parser.add_argument("--order", help='Round-1 order, first pick first: "Name1,Name2,..."')
    parser.add_argument("--save-dir", type=Path, default=OUTPUTS_DIR,
                        help="Where to save the draft. Use a different folder for a mock draft.")
    return parser.parse_args()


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


# --- Display ---

def describe(player):
    flag = "" if player["status"] == "a" else f"  ! {player['news'] or 'status ' + player['status']}"
    return f"{player['name']} ({player['club']}, {player['position']}){flag}"


def print_players(players, numbered=False):
    for i, p in enumerate(players, start=1):
        number = f"{i:>3}. " if numbered else "     "
        flag = "" if p["status"] == "a" else f"  ! {p['news'] or 'status ' + p['status']}"
        print(f"{number}{p['name']:<22.22} {p['position']:<4} {p['club']:<15.15} "
              f"{p['ros_points']:>6.1f} {p['vor']:>7.1f}{flag}")


def print_table_header():
    print(f"     {'Name':<22} {'Pos':<4} {'Club':<15} {'Points':>6} {'VOR':>7}")


class Draft:
    def __init__(self, players, board_hash, order, save_dir, picks=None, added=None):
        self.players = players
        self.board_hash = board_hash
        self.order = order
        self.save_dir = save_dir
        self.picks = picks or []
        for player in added or []:
            self.players[player["player_id"]] = player
        self.slots = logic.snake_order(order)

    # --- State changes: every one is saved ---

    def save(self):
        state = {
            "board_hash": self.board_hash,
            "order": self.order,
            "picks": self.picks,
            "added": [p for player_id, p in self.players.items() if player_id < 0],
        }
        try:
            write_text_safely(self.save_dir / "draft_save.json", json.dumps(state, indent=1))
        except OSError as e:
            print(f"  WARNING: could not save ({e}). The draft continues and will retry after the next pick.")

    def record(self, player_id):
        owner = self.slots[len(self.picks)]
        self.picks.append(player_id)
        self.save()
        print(f"  >> Pick {len(self.picks)}: {owner} takes {describe(self.players[player_id])}")
        if owner == ME and self.players[player_id]["position"] == "GK":
            self.remind_goalkeepers()

    def undo(self):
        if not self.picks:
            print("  Nothing to undo.")
            return
        player_id = self.picks.pop()
        print(f"  Undid pick {len(self.picks) + 1}: {self.players[player_id]['name']}")
        if player_id < 0:
            del self.players[player_id]
        self.save()

    # --- Views ---

    def my_squad(self):
        return logic.get_squad(ME, self.order, self.picks)

    def remind_goalkeepers(self):
        n_gk = sum(self.players[i]["position"] == "GK" for i in self.my_squad())
        if n_gk != 1:
            return
        if logic.round_of(len(self.picks)) < logic.SECOND_GK_ROUND:
            print(f"  REMINDER: take the other goalkeepers off your site watchlist until round {logic.SECOND_GK_ROUND}.")
        else:
            print("  REMINDER: make sure goalkeepers are back on your site watchlist.")

    def show_squad(self, owner=ME):
        squad = logic.get_squad(owner, self.order, self.picks)
        print(f"  {owner}'s squad ({len(squad)}/{logic.N_ROUNDS}):")
        for pos in logic.POSITIONS:
            names = [f"{self.players[i]['name']} ({self.players[i]['club']})"
                     for i in squad if self.players[i]["position"] == pos]
            print(f"    {pos:<4}{len(names)}/{logic.POS_QUOTA[pos]}  {', '.join(names)}")

    def show_board(self):
        print_table_header()
        print_players(logic.rank_players(self.players, self.picks, logic.POSITIONS)[:30], numbered=True)

    def show_my_turn(self):
        best, eligible = logic.recommend(self.order, self.picks, self.players)
        self.show_squad()
        self.remind_goalkeepers()
        print("\n  Top 5 in each open position:")
        print_table_header()
        shown_positions = [pos for pos in logic.POSITIONS if any(p["position"] == pos for p in eligible)]
        for pos in shown_positions:
            print_players([p for p in eligible if p["position"] == pos][:5])
        print("\n  Top 10 overall:")
        print_table_header()
        print_players(eligible[:10], numbered=True)
        print(f"\n  RECOMMENDED: {describe(best)}")
        return best

    # --- Input ---

    def choose_player(self, text):
        """Resolves typed text to a player, or None. Never guesses between matches."""
        matches = logic.find_players(text, self.players)
        if not matches:
            print("  No match. Try part of the name, #ID, or 'add' for a player missing from the board.")
            return None
        if len(matches) == 1:
            return matches[0]
        shown = matches[:MAX_LISTED]
        for i, p in enumerate(shown, start=1):
            taken = "  [taken]" if p["player_id"] in self.picks else ""
            print(f"  {i:>3}. {p['full_name']} - {describe(p)}{taken}")
        if len(matches) > len(shown):
            print(f"  ...and {len(matches) - len(shown)} more. Type more of the name to narrow it down.")
        answer = ask("  Which number? (Enter to cancel): ")
        if answer.isdigit() and 1 <= int(answer) <= len(shown):
            return shown[int(answer) - 1]
        print("  Cancelled.")
        return None

    def try_pick(self, text):
        player = self.choose_player(text)
        if player is None:
            return
        problem = logic.check_pick(player["player_id"], self.order, self.picks, self.players)
        if problem:
            print(f"  Not allowed: {problem}")
            return
        self.record(player["player_id"])

    def add_player(self):
        """Records a pick for someone who joined the game after prepare.py ran."""
        name = ask("  Name of the missing player (Enter to cancel): ")
        if not name:
            return
        similar = logic.find_players(name, self.players)
        if similar:
            print(f"  Already on the board: {', '.join(p['full_name'] for p in similar[:5])}")
            if ask("  Add a different player anyway? (y/n): ").lower() != "y":
                return
        club = ask("  Club: ")
        position = ask("  Position (GK, DEF, MID, FWD): ").upper()
        if position not in logic.POSITIONS:
            print("  Not a position. Nothing added.")
            return
        player_id = min([0, *self.players]) - 1
        self.players[player_id] = {
            "player_id": player_id, "name": name, "full_name": name, "club": club, "position": position,
            "ros_points": 0.0, "vor": 0.0, "status": "a", "news": "",
        }
        problem = logic.check_pick(player_id, self.order, self.picks, self.players)
        if problem:
            del self.players[player_id]
            print(f"  Not allowed: {problem}")
            return
        self.record(player_id)

    def sync(self):
        """Offers to record picks read from the site. Changes nothing if anything looks wrong."""
        import requests

        start = time.monotonic()
        body = None
        try:
            response = requests.get(CHOICES_URL, timeout=SYNC_TIMEOUT)
            body = response.text
            response.raise_for_status()
            owner_by_entry = {int(entry): owner for entry, owner in get_owner_dict().items()}
            new_picks = logic.validate_sync(response.json(), self.order, self.picks, self.players, owner_by_entry)
        except (requests.RequestException, ValueError, logic.SyncError) as e:
            print(f"  Sync failed: {e}\n  Nothing was recorded. Carry on typing.")
            if body is not None:
                try:
                    write_text_safely(self.save_dir / "sync_response.json", body)
                except OSError:
                    pass
            return
        print(f"  Site read in {time.monotonic() - start:.1f}s.")
        if not new_picks:
            print("  No new picks.")
            return
        for number, player_id in enumerate(new_picks, start=len(self.picks) + 1):
            print(f"    {number:>3}. {self.slots[number - 1]:<8} {describe(self.players[player_id])}")
        if ask(f"  Record these {len(new_picks)} pick(s)? (Enter = yes, n = no): ").lower() not in ("", "y", "yes"):
            print("  Nothing was recorded.")
            return
        had_gk = any(self.players[i]["position"] == "GK" for i in self.my_squad())
        self.picks += new_picks
        self.save()
        print(f"  Recorded. {len(self.picks)} picks so far.")
        if not had_gk:
            self.remind_goalkeepers()

    def handle(self, text, recommended=None):
        """Acts on one line of input."""
        command = text.lower()
        if command == "quit":
            raise Quit
        if command == "undo":
            self.undo()
        elif command == "squad":
            self.show_squad()
        elif command == "board":
            self.show_board()
        elif command == "add":
            self.add_player()
        elif command == "sync":
            self.sync()
        elif text:
            self.try_pick(text)
        elif recommended is not None:
            self.record(recommended["player_id"])
        else:
            print("  Type the player they picked. A blank entry is not recorded.")

    def run(self):
        print(f"\nCommands: {COMMANDS}")
        shown_for = None  # picks when the turn was last shown, so commands do not reprint it
        best = None
        while True:
            if len(self.picks) == len(self.slots):
                self.show_squad()
                answer = ask("\nAll picks are in. Enter to finish, or 'undo': ").lower()
                if answer == "":
                    break
                if answer == "quit":
                    raise Quit
                if answer == "undo":
                    self.undo()
                continue
            owner = self.slots[len(self.picks)]
            if shown_for != self.picks:
                shown_for = list(self.picks)
                turn = "  <-- YOUR PICK" if owner == ME else ""
                print(f"\n{'=' * 70}\nRound {logic.round_of(len(self.picks))}, pick {len(self.picks) + 1}/"
                      f"{len(self.slots)}: {owner}{turn}")
                if owner == ME:
                    best = self.show_my_turn()
                else:
                    wait = self.slots[len(self.picks):].index(ME) if ME in self.slots[len(self.picks):] else None
                    print(f"  Your next pick is {wait} away." if wait else "  You have no picks left.")
            if owner == ME:
                self.handle(ask(f"Enter = {best['name']}, or type a name: "), recommended=best)
            else:
                self.handle(ask(f"{owner} picked: "))
        self.write_results()

    def write_results(self):
        rows = []
        for i, player_id in enumerate(self.picks):
            p = self.players[player_id]
            rows.append({"pick": i + 1, "round": logic.round_of(i), "owner": self.slots[i],
                         **{col: p[col] for col in ("player_id", "name", "full_name", "club", "position",
                                                    "ros_points", "vor")}})
        path = self.save_dir / "draft_results.csv"
        write_text_safely(path, pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"))
        print(f"\nSaved all {len(rows)} picks to {path}")


def ask(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        raise Quit from None


def confirm_order(order, owners):
    """Shows the order until it has been confirmed. The official draft room is always right."""
    while True:
        if order:
            print("\nRound-1 order:")
            for i, owner in enumerate(order, start=1):
                print(f"  {i:>2}. {owner}{'  <-- you' if owner == ME else ''}")
            answer = ask("Does this match the official draft room? (y/n): ").lower()
            if answer in ("y", "yes"):
                return order
            if answer not in ("n", "no"):
                continue
        text = ask(f"Type the order, first pick first, separated by commas.\nOwners: {', '.join(owners)}\n> ")
        try:
            order = logic.parse_order(text, owners)
        except ValueError as e:
            print(f"  {e}")
            order = None


def load_saved(save_path, players, board_hash):
    """Returns the saved state if the user resumes it, or None for a new draft."""
    try:
        state = json.loads(save_path.read_text(encoding="utf-8"))
        n_picks = len(state["picks"])
        known = set(players) | {p["player_id"] for p in state["added"]}
        unknown = [i for i in state["picks"] if i not in known]
        problem = f"it includes players missing from this board: {unknown}" if unknown else None
    except (ValueError, KeyError, TypeError) as e:
        n_picks, state, problem = 0, None, f"the file cannot be read ({e})"

    if problem:
        print(f"\nThere is a saved draft, but {problem}.")
        prompt = "Type 'new' to set it aside and start again, or 'quit': "
    else:
        print(f"\nFound a saved draft with {n_picks} picks.")
        if state["board_hash"] != board_hash:
            print("  WARNING: the board has changed since then, so recommendations may differ.")
        prompt = "Type 'resume' or 'new' (the old save is kept as a backup): "
    while True:
        answer = ask(prompt).lower()
        if answer == "quit":
            raise Quit
        if answer == "resume" and not problem:
            return state
        if answer == "new":
            backup = save_path.with_name(f"draft_save_{datetime.now():%Y%m%d_%H%M%S}.json")
            save_path.rename(backup)
            print(f"  Old draft kept as {backup.name}")
            return None


def check_replay(order, state, players):
    """If the order was changed on resume, the saved picks must still be legal under it."""
    if not state:
        return
    players = {**players, **{p["player_id"]: p for p in state["added"]}}
    for i, player_id in enumerate(state["picks"]):
        problem = logic.check_pick(player_id, order, state["picks"][:i], players)
        if problem:
            raise SystemExit(f"The saved picks do not fit this order. Pick {i + 1}: {problem}\n"
                             "Nothing was changed. Run draft.py again with the right order.")


def main():
    # Player names contain characters some Windows consoles cannot show.
    sys.stdout.reconfigure(errors="replace")
    args = parse_args()
    owners = list(get_owner_dict().values())
    board_path = OUTPUTS_DIR / "draft_board.csv"
    if not board_path.exists():
        raise SystemExit("outputs/draft_board.csv does not exist. Run prepare.py first.")
    players, board_hash = load_board(board_path)
    save_dir = args.save_dir.resolve()
    save_path = save_dir / "draft_save.json"

    try:
        order = logic.parse_order(args.order, owners) if args.order else None
    except ValueError as e:
        raise SystemExit(f"--order: {e}") from e

    try:
        state = load_saved(save_path, players, board_hash) if save_path.exists() else None
        if order is None and state:
            order = state["order"]
        order_path = OUTPUTS_DIR / "pick_order.json"
        if order is None and order_path.exists():
            order = json.loads(order_path.read_text(encoding="utf-8"))["order"]
        order = confirm_order(order, owners)
        check_replay(order, state, players)
        draft = Draft(players, board_hash, order, save_dir,
                      picks=state["picks"] if state else None, added=state["added"] if state else None)
        draft.run()
    except Quit:
        print("\nStopped. Every pick is saved after it is made; run draft.py again to resume.")


if __name__ == "__main__":
    main()
