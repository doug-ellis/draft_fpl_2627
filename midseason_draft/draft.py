"""Interactive draft assistant. Works offline once prepare.py has written the board."""
import argparse
import json
import sys
import time
from pathlib import Path

import draft_logic as logic
from draft_session import (
    ME,
    OUTPUTS_DIR,
    SAVE_NAME,
    DraftError,
    DraftSession,
    NeedsConfirmation,
    check_replay,
    load_board,
    read_save,
    set_save_aside,
)
from squad_selection import get_owner_dict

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


# --- Display ---

def notes(player):
    flag = "" if player["status"] == "a" else f"  ! {player['news'] or 'status ' + player['status']}"
    # Missing for players entered with `add`, and on a board made before this column existed.
    returned = player.get("return_note")
    return flag + (f"  ({returned})" if returned else "")


def describe(player):
    return f"{player['name']} ({player['club']}, {player['position']}){notes(player)}"


def print_players(players, numbered=False):
    for i, p in enumerate(players, start=1):
        number = f"{i:>3}. " if numbered else "     "
        print(f"{number}{p['name']:<22.22} {p['position']:<4} {p['club']:<15.15} "
              f"{p['ros_points']:>6.1f} {p['vor']:>7.1f}{notes(p)}")


def print_table_header():
    print(f"     {'Name':<22} {'Pos':<4} {'Club':<15} {'Points':>6} {'VOR':>7}")


class Draft(DraftSession):
    """A draft session that talks through the terminal."""

    # --- State changes ---

    def save(self):
        super().save()
        if self.save_error:
            print(f"  WARNING: {self.save_error}")

    def record(self, player_id):
        owner = self.on_clock
        super().record(player_id)
        print(f"  >> Pick {len(self.picks)}: {owner} takes {describe(self.players[player_id])}")
        if owner == ME and self.players[player_id]["position"] == "GK":
            self.remind_goalkeepers()

    def undo(self, n_picks=1):
        removed = super().undo(n_picks)
        if not removed:
            print("  Nothing to undo.")
        for i, player in enumerate(removed):
            print(f"  Undid pick {len(self.picks) + len(removed) - i}: {player['name']}")
        return removed

    # --- Views ---

    def remind_goalkeepers(self):
        reminder = self.goalkeeper_reminder()
        if reminder:
            print(f"  REMINDER: {reminder}")

    def show_squad(self, owner=ME):
        squad = self.squad(owner)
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
        if self.goalkeeper_is_intended(player["position"]):
            self.record(player["player_id"])

    def goalkeeper_is_intended(self, position):
        """Asks before recording an early second goalkeeper for me."""
        try:
            self.check_early_goalkeeper(position)
        except NeedsConfirmation as e:
            print(f"  {e}")
            if ask("  Record it anyway? (y/n): ").lower() not in ("y", "yes"):
                print("  Nothing was recorded.")
                return False
        return True

    def ask_for_missing_player(self):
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
        if self.goalkeeper_is_intended(position):
            self.add_player(name, club, position)

    def sync(self):
        """Offers to record picks read from the site. Changes nothing if anything looks wrong."""
        start = time.monotonic()
        new_picks = self.fetch_new_site_picks()
        print(f"  Site read in {time.monotonic() - start:.1f}s.")
        if not new_picks:
            print("  No new picks.")
            return
        for number, player_id in enumerate(new_picks, start=len(self.picks) + 1):
            print(f"    {number:>3}. {self.slots[number - 1]:<8} {describe(self.players[player_id])}")
        if ask(f"  Record these {len(new_picks)} pick(s)? (Enter = yes, n = no): ").lower() not in ("", "y", "yes"):
            print("  Nothing was recorded.")
            return
        had_gk = any(self.players[i]["position"] == "GK" for i in self.squad())
        self.record_many(new_picks)
        print(f"  Recorded. {len(self.picks)} picks so far.")
        if not had_gk:
            self.remind_goalkeepers()

    def handle(self, text, recommended=None):
        """Acts on one line of input."""
        try:
            self.act_on(text, recommended)
        except DraftError as e:
            print(f"  Not done: {e}")

    def act_on(self, text, recommended):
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
            self.ask_for_missing_player()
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
            if self.is_complete:
                self.show_squad()
                answer = ask("\nAll picks are in. Enter to finish, or 'undo': ").lower()
                if answer == "":
                    break
                if answer == "quit":
                    raise Quit
                if answer == "undo":
                    self.handle("undo")
                continue
            owner = self.on_clock
            if shown_for != self.picks:
                shown_for = list(self.picks)
                turn = "  <-- YOUR PICK" if owner == ME else ""
                print(f"\n{'=' * 70}\nRound {logic.round_of(len(self.picks))}, pick {len(self.picks) + 1}/"
                      f"{len(self.slots)}: {owner}{turn}")
                if owner == ME:
                    best = self.show_my_turn()
                else:
                    wait = self.picks_until_mine()
                    print(f"  Your next pick is {wait} away." if wait else "  You have no picks left.")
            if owner == ME:
                self.handle(ask(f"Enter = {best['name']}, or type a name: "), recommended=best)
            else:
                self.handle(ask(f"{owner} picked: "))
        print(f"\nSaved all {len(self.picks)} picks to {self.write_results()}")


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
    state, problem = read_save(save_path, players)
    if problem:
        print(f"\nThere is a saved draft, but {problem}.")
        prompt = "Type 'new' to set it aside and start again, or 'quit': "
    else:
        print(f"\nFound a saved draft with {len(state['picks'])} picks.")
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
            backup = set_save_aside(save_path)
            print(f"  Old draft kept as {backup.name}")
            return None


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
    save_path = save_dir / SAVE_NAME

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
        if state:
            check_replay(order, state, players)
        draft = Draft(players, board_hash, order, save_dir,
                      picks=state["picks"] if state else None, added=state["added"] if state else None,
                      settings=state.get("settings") if state else None)
        draft.run()
    except DraftError as e:
        raise SystemExit(f"{e}\nRun draft.py again with the right order.") from e
    except Quit:
        print("\nStopped. Every pick is saved after it is made; run draft.py again to resume.")


if __name__ == "__main__":
    main()
