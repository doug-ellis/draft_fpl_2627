"""Recommends transfers several weeks ahead, as pure functions: no network, files or user interface.

`week` is a league_data.Week. Players are the same dicts as in transfer_logic.py, plus
before_fixtures and on_waivers.
"""
from dataclasses import dataclass, field

import transfer_logic as tl

WEEKS = 6
# The weights and the minimum gain were chosen by testing on past seasons. Forecasts get worse further ahead.
WEEK_DECAY = 0.5
BENCH_WEIGHT = 0.1
MIN_GAIN = 0.25
MAX_MOVES = 5
MAX_BACKUPS = 3
BEST_OVERALL, BEST_IN_A_WEEK = 8, 3  # free agents considered in each position

# (lowest rank in his position by forecast, chance that another team takes him in a week), from how often other
# teams in this league took players of each rank in GW2-16 of 2026-27. Lower ranks are under 1%.
RIVAL_CHANCES = [(2, 0.34), (5, 0.16), (10, 0.09), (20, 0.06), (50, 0.02)]
WAIT_RANK = 6  # the best rank that can wait
STARTS_GAIN = 0.05  # added to the best XI: less than this can wait

MIN_FIT = {"GK": 1, "DEF": 3, "MID": 3, "FWD": 1}
WEAK_GAIN = 1.0


@dataclass
class Move:
    player_out: int
    player_in: int
    gain: float  # change in squad_value
    xi_change: dict  # gameweek -> change in best XI points, without the weights
    rank: int = 0  # among free agents in his position
    first_gw: int | None = None  # when he first adds to the best XI, for a move that can wait
    reason: str = ""
    backups: list = field(default_factory=list)  # Moves that drop the same player

    @property
    def pair(self):
        return self.player_out, self.player_in


@dataclass
class Gap:
    position: str
    gws: list
    fit: list | None  # how many are likely to play each week, if too few
    gains: list | None  # what the best free agent would add each week, if a lot
    covered: bool  # by the moves to make now


@dataclass
class Advice:
    gws: list
    redraft_due: bool = False  # every squad is about to be reset, so there is nothing to recommend
    now: list = field(default_factory=list)
    later: list = field(default_factory=list)
    check: list = field(default_factory=list)  # would drop an injured player who is better when fit
    gaps: list = field(default_factory=list)
    before: dict = field(default_factory=dict)  # gameweek -> best XI points
    after: dict = field(default_factory=dict)  # the same after the moves to make now


# --- Value ---

def squad_points(squad, players, gws):
    """gameweek -> (best XI points, bench points)."""
    result = {}
    for gw in gws:
        xi = tl.best_xi(squad, players, gw)[0]
        result[gw] = xi, sum(players[i]["points"].get(gw, 0.0) for i in squad) - xi
    return result


def weighted_total(by_gw):
    """by_gw: a number for each gameweek, soonest first."""
    return sum(WEEK_DECAY ** k * number for k, number in enumerate(by_gw))


def squad_value(squad, players, gws):
    return weighted_total(xi + BENCH_WEIGHT * bench for xi, bench in squad_points(squad, players, gws).values())


def swap(squad, player_out, player_in):
    return [player_in if i == player_out else i for i in squad]


# --- Free agents ---

def rank_in_position(ids, players, gws):
    """player_id -> rank in his position by total forecast, from 1."""
    ranks, counts = {}, dict.fromkeys(tl.POSITIONS, 0)
    for i in sorted(ids, key=lambda i: (-tl.horizon_points(players[i], gws), i)):
        counts[players[i]["position"]] += 1
        ranks[i] = counts[players[i]["position"]]
    return ranks


def rival_chance(rank):
    """None means under 1%."""
    return next((chance for lowest, chance in RIVAL_CHANCES if rank <= lowest), None)


def get_available(week):
    """Players someone dropped have to go through waivers, so they cannot be added once those close."""
    return [i for i in week.free_agents if week.waivers_open or not week.players[i]["on_waivers"]]


def find_candidates(available, players, gws):
    points = lambda i, gw: players[i]["points"].get(gw, 0.0)
    candidates = set()
    for position in tl.POSITIONS:
        ids = [i for i in available if players[i]["position"] == position]
        candidates.update(sorted(ids, key=lambda i: (-weighted_total(points(i, gw) for gw in gws), i))[:BEST_OVERALL])
        for gw in gws:
            candidates.update(sorted(ids, key=lambda i: (-points(i, gw), i))[:BEST_IN_A_WEEK])
    return candidates


# --- Moves ---

def total_when_fit(player, gws):
    return sum(player.get("before_fixtures", {}).get(gw, 0.0) for gw in gws)


def needs_check(move, players, gws):
    """Whether the player to drop is only worse because he is injured. The forecast is 0 in every
    week for a player with no known return date, however short the injury."""
    out, new = players[move.player_out], players[move.player_in]
    return out["status"] not in ("a", "u") and total_when_fit(out, gws) > total_when_fit(new, gws)


def rank_swaps(squad, candidates, locked, players, gws):
    """Every swap in the same position, best first. locked: players in the squad who cannot be dropped."""
    before = squad_points(squad, players, gws)
    value = squad_value(squad, players, gws)
    moves = []
    for player_in in candidates:
        for player_out in squad:
            if player_out in locked or players[player_out]["position"] != players[player_in]["position"]:
                continue
            after = squad_points(swap(squad, player_out, player_in), players, gws)
            # Rounded so that a gain of exactly the minimum is not lost to a floating point error.
            gain = weighted_total(xi + BENCH_WEIGHT * bench for xi, bench in after.values()) - value
            moves.append(Move(player_out, player_in, round(gain, 9),
                              {gw: round(after[gw][0] - before[gw][0], 9) for gw in gws}))
    # Between equal gains, drop the player who would be worse when fit.
    return sorted(moves, key=lambda m: (-m.gain, total_when_fit(players[m.player_out], gws), m.player_in, m.player_out))


def can_wait(move, rank, gws):
    return move.xi_change[gws[0]] < STARTS_GAIN and rank >= WAIT_RANK


def find_moves(squad, candidates, ranks, players, gws):
    """(moves to make now, moves that can wait, moves to check first, squad after the first of these)."""
    candidates, locked = set(candidates), set()
    now, waiting, check, spare = [], [], [], []
    swaps = rank_swaps(squad, candidates, locked, players, gws)
    while len(now) < MAX_MOVES:
        swaps = [m for m in swaps if m.player_in in candidates and m.player_out not in locked and m.gain >= MIN_GAIN]
        if not swaps:
            break
        best = swaps[0]
        best.rank = ranks[best.player_in]
        if needs_check(best, players, gws):
            check.append(best)
            locked.add(best.player_out)
            continue
        candidates.discard(best.player_in)
        if can_wait(best, best.rank, gws):
            waiting.append(best.player_in)
            continue
        now.append(best)
        spare.append([m for m in swaps[1:] if m.player_out == best.player_out and not needs_check(m, players, gws)])
        best.reason = explain(best, squad, players, gws)
        squad = swap(squad, *best.pair)
        locked.add(best.player_in)
        swaps = rank_swaps(squad, candidates, locked, players, gws)

    later = []
    for player_in in waiting:
        options = rank_swaps(squad, [player_in], locked, players, gws)
        best = next((m for m in options if not needs_check(m, players, gws)), None)
        if best and best.gain >= MIN_GAIN and can_wait(best, ranks[player_in], gws):
            best.rank = ranks[player_in]
            best.first_gw = next((gw for gw in gws if best.xi_change[gw] >= STARTS_GAIN), None)
            later.append(best)

    targets = {m.player_in for m in now + later}
    for move, options in zip(now, spare):
        move.backups = [m for m in options if m.player_in not in targets][:MAX_BACKUPS]
    return now, later, check, squad


def explain(move, squad, players, gws):
    """One line on why. squad: before the move."""
    out, new = players[move.player_out], players[move.player_in]
    after = swap(squad, *move.pair)
    starts = [gw for gw in gws if new["points"].get(gw, 0.0) > 0 and move.player_in in tl.best_xi(after, players, gw)[1]]
    if not starts:
        return "Improves your bench, but does not make your best XI."
    weeks = f"the next {len(gws)} weeks"
    text = (f"Starts in {name_weeks(starts)}." if len(gws) == 1 else f"Starts in each of {weeks}." if starts == gws
            else f"Starts in {len(starts)} of {weeks}.")
    blanks = [gw for gw in starts if out.get("match_counts", {}).get(gw, 1) == 0]
    return f"Covers your blank in {name_weeks(blanks)}. {text}" if blanks else text


def name_weeks(gws):
    """'GW24', 'GW24-25' or 'GW24, GW26'."""
    runs = []
    for gw in gws:
        if runs and gw == runs[-1][-1] + 1:
            runs[-1].append(gw)
        else:
            runs.append([gw])
    return ", ".join(f"GW{run[0]}" if len(run) == 1 else f"GW{run[0]}-{run[-1]}" for run in runs)


# --- Gaps ---

def find_gap(squad, available, position, gw, week):
    """(how many are likely to play if too few, what a free agent would add if a lot). Each is None if fine."""
    players = week.players
    mine = [i for i in squad if players[i]["position"] == position]
    fit = sum(bool(week.fixtures.get((players[i]["club"], gw))) and players[i]["availability"][gw] >= tl.FIT_CHANCE
              for i in mine)
    points = lambda i: players[i]["points"].get(gw, 0.0)
    best = max((i for i in available if players[i]["position"] == position and i not in squad), key=points, default=None)
    gain = 0.0
    if best is not None and mine:
        after = swap(squad, min(mine, key=points), best)
        gain = round(tl.best_xi(after, players, gw)[0] - tl.best_xi(squad, players, gw)[0], 9)
    return fit if fit < MIN_FIT[position] else None, gain if gain >= WEAK_GAIN else None


def find_gaps(squad, squad_after, available, week, gws):
    """Consecutive weeks with the same kind of gap are merged."""
    gaps = []
    for position in tl.POSITIONS:
        last = None  # (gameweek, kind) of the latest gap
        for gw in gws:
            fit, gain = find_gap(squad, available, position, gw, week)
            if fit is None and gain is None:
                continue
            covered = find_gap(squad_after, available, position, gw, week) == (None, None)
            kind = fit is not None, gain is not None, covered
            if last != (gw - 1, kind):
                gaps.append(Gap(position, [], None if fit is None else [], None if gain is None else [], covered))
            last = gw, kind
            gaps[-1].gws.append(gw)
            if fit is not None:
                gaps[-1].fit.append(fit)
            if gain is not None:
                gaps[-1].gains.append(gain)
    return gaps


def gap_text(gap):
    """'DEF, GW24-25: only 2 likely to play'."""
    parts = []
    if gap.fit:
        low, high = min(gap.fit), max(gap.fit)
        parts.append(f"only {low if low == high else f'{low}-{high}'} likely to play" if high else "nobody likely to play")
    if gap.gains:
        parts.append(f"a free agent would add up to {max(gap.gains):.1f} points a week" if len(gap.gains) > 1
                     else f"a free agent would add {gap.gains[0]:.1f} points")
    return f"{gap.position}, {name_weeks(gap.gws)}: {', and '.join(parts)}"


# --- Everything the page shows ---

def recommend(week, squad):
    gws = week.horizon(WEEKS)
    if week.redraft_gw == week.gw:
        return Advice(gws, redraft_due=True)
    # explain() needs to know who has no match.
    players = {i: {**p, "match_counts": {gw: len(week.fixtures.get((p["club"], gw), [])) for gw in gws}}
               for i, p in week.players.items()}
    available = get_available(week)
    now, later, check, squad_after = find_moves(
        squad, find_candidates(available, players, gws), rank_in_position(week.free_agents, players, gws), players, gws)
    if not week.waivers_open:
        for move in now:
            move.backups = []
    return Advice(gws, False, now, later, check, find_gaps(squad, squad_after, available, week, gws),
                  tl.xi_points(squad, players, gws), tl.xi_points(squad_after, players, gws))


def add_to_plan(plan, moves):
    """The plan with each move and then its backups added, leaving out what is already there."""
    plan = list(plan)
    for move in moves:
        if move.pair not in plan:
            plan += [m.pair for m in (move, *move.backups) if m.pair not in plan]
    return tuple(plan)
