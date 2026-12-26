"""Comparing players and planning transfers, as pure functions: no network, files or user interface.

`players` is a dict of player_id -> dict with at least: player_id, name, position, club,
status, news, owner (None for a free agent), points, a dict of gameweek -> forecast points
after allowing for injuries.
"""
import re
from datetime import date

POSITIONS = ["GK", "DEF", "MID", "FWD"]
# The same formations as get_best_11 in transfer/squad_selection.py.
FORMATIONS = [(d, m, f) for d in range(3, 6) for m in range(3, 6) for f in range(1, 4) if d + m + f == 10]
FIT_CHANCE = 0.75
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


# --- Availability ---

def return_date(news, today):
    """The date in 'Expected back 29 Dec' or 'Suspended until 2 Jan', or None."""
    match = re.search(r"(?:expected back|suspended until) (\d{1,2}) ([a-z]{3})", news, re.IGNORECASE)
    if not match or match[2].lower() not in MONTHS:
        return None
    day, month = int(match[1]), MONTHS.index(match[2].lower()) + 1
    options = []
    for year in (today.year - 1, today.year, today.year + 1):
        try:
            options.append(date(year, month, day))
        except ValueError:  # 29 Feb
            pass
    # The news gives no year. A date up to two months ago is an old notice; otherwise it is ahead.
    ahead = [d for d in options if (d - today).days >= -60]
    return min(ahead) if ahead else None


def availability(status, chance, news, match_dates, today):
    """Chance of playing in each gameweek. match_dates: gameweek -> date of the club's match,
    soonest first. Players with a doubt are only marked down for the next match."""
    gws = list(match_dates)
    if status == "u":
        return {gw: 0.0 for gw in gws}
    back = return_date(news, today)
    if back:
        return {gw: float(match_dates[gw] is not None and match_dates[gw] >= back) for gw in gws}
    chance = 1.0 if chance is None else chance / 100
    if status in ("i", "s") and chance == 0:
        return {gw: 0.0 for gw in gws}  # no return date is known
    return {gw: chance if gw == gws[0] else 1.0 for gw in gws}


# --- Best XI ---

def best_xi(squad, players, gw):
    """(points, starters, formation). Counts an empty slot as 0, so a thin squad still works."""
    by_pos = {pos: [] for pos in POSITIONS}
    for player_id in squad:
        by_pos[players[player_id]["position"]].append((players[player_id]["points"].get(gw, 0.0), -player_id))
    for options in by_pos.values():
        options.sort(reverse=True)

    def total(pos, n):
        return sum(points for points, _ in by_pos[pos][:n])

    formation = max(FORMATIONS, key=lambda f: total("DEF", f[0]) + total("MID", f[1]) + total("FWD", f[2]))
    counts = dict(zip(POSITIONS, (1, *formation)))
    starters = [-player_id for pos in POSITIONS for _, player_id in by_pos[pos][:counts[pos]]]
    return sum(total(pos, n) for pos, n in counts.items()), starters, formation


def xi_points(squad, players, gws):
    return {gw: best_xi(squad, players, gw)[0] for gw in gws}


# --- Comparing players ---

def horizon_points(player, gws):
    return sum(player["points"].get(gw, 0.0) for gw in gws)


def compare_position(mine, available, score):
    """Sorts one position for the page. score: player_id -> number, higher is better.
    Returns (pick_ups, drops, keeps): pick_ups best first as (player_id, how many of mine it
    beats); drops weakest first as (player_id, how many available players beat it); keeps are
    those nobody available beats."""
    pick_ups = [(i, sum(score[i] > score[j] for j in mine)) for i in sorted(available, key=lambda i: (-score[i], i))]
    ranked = [(j, sum(score[i] > score[j] for i in available)) for j in sorted(mine, key=lambda j: (score[j], j))]
    return pick_ups, [r for r in ranked if r[1]], [r for r in ranked if not r[1]]


def weakest(squad, players, position, gws):
    """The owner's player in this position with the lowest forecast, or None."""
    return min((i for i in squad if players[i]["position"] == position), default=None,
               key=lambda i: horizon_points(players[i], gws))


# --- Plan ---

def evaluate_plan(squad, plan, players, gws):
    """Works down an ordered list of (player_out, player_in).

    A move whose player has already been dropped or added by an earlier one is a backup:
    the game only makes it if the earlier move fails, so it does not change the projected
    squad. gains is the difference in forecast points each week. Returns (steps, final squad)."""
    current = list(squad)
    steps = []
    done = []  # (step number, out, in) of the moves expected to happen
    for number, (player_out, player_in) in enumerate(plan, start=1):
        step = {"out": player_out, "in": player_in, "backup_for": None, "problem": None, "gains": None}
        clash = next((d for d in done if player_out == d[1] or player_in == d[2]), None)
        if player_out not in squad:
            step["problem"] = "You no longer have the player to drop."
        elif players[player_in]["owner"] is not None:
            step["problem"] = f"{players[player_in]['owner']} now has this player."
        elif players[player_out]["position"] != players[player_in]["position"]:
            step["problem"] = "The two players must have the same position."
        else:
            step["gains"] = {gw: players[player_in]["points"].get(gw, 0.0) - players[player_out]["points"].get(gw, 0.0)
                             for gw in gws}
            if clash:
                step["backup_for"] = clash[0]
            else:
                done.append((number, player_out, player_in))
                current = [player_in if i == player_out else i for i in current]
        steps.append(step)
    return steps, current


def position_points(squad, players, gw):
    """Best-XI points split by position."""
    totals = dict.fromkeys(POSITIONS, 0.0)
    for player_id in best_xi(squad, players, gw)[1]:
        totals[players[player_id]["position"]] += players[player_id]["points"].get(gw, 0.0)
    return totals
