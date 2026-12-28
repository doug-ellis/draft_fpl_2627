"""Statistics for the public League page, from FPL league data only. Nothing here may read a forecast."""
from collections import defaultdict

from league_points import compute_expected_league_points
import pandas as pd

EARLY_GWS = 3  # a move's first gameweeks, ranked on their own
MIN_GWS_PER_WEEK = 4  # shorter spells are left out of points per week, or one good week would top it


def finished_results(details, owner_names):
    """[{gw, owner, points, rival, rival_points, league_points}], two rows a match, for gameweeks that are over.
    owner_names: entry ID -> name."""
    names = {e["id"]: owner_names[e["entry_id"]] for e in details["league_entries"] if e["entry_id"] in owner_names}
    unfinished = {m["event"] for m in details["matches"] if not m["finished"]}
    rows = []
    for m in details["matches"]:
        if m["event"] in unfinished:
            continue
        for a, b in ((1, 2), (2, 1)):
            points, rival_points = m[f"league_entry_{a}_points"], m[f"league_entry_{b}_points"]
            rows.append({"gw": m["event"], "owner": names[m[f"league_entry_{a}"]], "points": points,
                         "rival": names[m[f"league_entry_{b}"]], "rival_points": rival_points,
                         "league_points": 3 if points > rival_points else int(points == rival_points)})
    return rows


def luck_table(results):
    """[{owner, actual, deserved, luck, place, deserved_place}], most deserved points first.
    Deserved: 3 for the week's best score down to 0 for the worst.
    Teams level on league points are placed by total points scored, as FPL does."""
    df = pd.DataFrame(results).rename(columns={"owner": "owner_name", "points": "actual_points"})
    df = compute_expected_league_points(df)
    totals = df.groupby("owner_name")[["league_points", "expected_league_points", "actual_points"]].sum()
    rows = [{"owner": owner, "actual": int(actual), "deserved": deserved, "luck": actual - deserved,
             "scored": scored} for owner, actual, deserved, scored in totals.itertuples()]
    for place, row in enumerate(sorted(rows, key=lambda r: (-r["actual"], -r["scored"])), 1):
        row["place"] = place
    rows.sort(key=lambda r: (-r["deserved"], r["place"]))
    for place, row in enumerate(rows, 1):
        row["deserved_place"] = place
    return rows


def weekly_awards(results, gw):
    """{award: rows of `results`}. More than one row is a tie, and an empty list means nobody qualified."""
    week = [r for r in results if r["gw"] == gw]
    wins = [r for r in week if r["league_points"] == 3]
    losses = [r for r in week if r["league_points"] == 0]

    def best(rows, key):
        top = max(map(key, rows), default=None)
        return [r for r in rows if key(r) == top]
    return {"top_score": best(week, lambda r: r["points"]),
            "unluckiest_loss": best(losses, lambda r: r["points"]),
            "luckiest_win": best(wins, lambda r: -r["points"]),
            "biggest_thrashing": best(wins, lambda r: r["points"] - r["rival_points"])}


def transfer_verdicts(transactions, points, owner_names, draft_gws, last_gw, trades=()):
    """(pickups, drops): [{owner, player, from_gw, to_gw, points, per_week, early_to_gw, early_points}].

    points: {(draft player ID, gw): FPL points}. draft_gws: the first gameweek of every draft; each one resets squads.
    A pickup earns what the player scored while that team had him. A drop costs what he scored
    until that team took him back or squads were next reset. A trade ends or restarts both, but is not listed itself."""
    moves = [(t["event"], t["added"], t["entry"], t["element_in"], t["element_out"], ("in", "out"))
             for t in transactions if t["result"] == "a"]
    for t in trades:
        if t["state"] == "p":  # processed, so not refused or withdrawn
            for item in t["tradeitem_set"]:
                sides = (t["offered_entry"], item["element_in"], item["element_out"]), \
                        (t["received_entry"], item["element_out"], item["element_in"])
                moves += [(t["event"], t["response_time"], *side, ("traded", "traded")) for side in sides]
    history = defaultdict(list)  # (owner, player) -> [(gw, "in", "out" or "traded")]
    for gw, _, entry, player_in, player_out, kinds in sorted(moves):
        owner = owner_names.get(entry)
        if owner:
            history[owner, player_in].append((gw, kinds[0]))
            history[owner, player_out].append((gw, kinds[1]))
    pickups, drops = [], []
    for (owner, player), moves in history.items():
        for i, (gw, kind) in enumerate(moves):
            if kind == "traded":
                continue
            ends = [g - 1 for g in draft_gws if g > gw] + [last_gw]
            if i + 1 < len(moves):
                ends.append(moves[i + 1][0] - 1)
            to_gw = min(ends)
            if to_gw < gw:
                continue  # reversed within the same gameweek, or not played yet
            scores = [points.get((player, g), 0) for g in range(gw, to_gw + 1)]
            row = {"owner": owner, "player": player, "from_gw": gw, "to_gw": to_gw, "points": sum(scores),
                   "per_week": sum(scores) / len(scores), "early_to_gw": min(to_gw, gw + EARLY_GWS - 1),
                   "early_points": sum(scores[:EARLY_GWS])}
            (pickups if kind == "in" else drops).append(row)
    return pickups, drops


def top_per_week(moves, count):
    """The moves with the most points per week, among those that lasted long enough to judge."""
    long_enough = [m for m in moves if m["to_gw"] - m["from_gw"] + 1 >= MIN_GWS_PER_WEEK]
    return sorted(long_enough, key=lambda m: (-m["per_week"], -m["points"]))[:count]


def top_early(moves, count):
    """The moves with the most points in their first gameweeks."""
    return sorted(moves, key=lambda m: (-m["early_points"], -m["per_week"]))[:count]


def draft_report(picks, points, owner_names, first_gw, last_gw, neighbours=10):
    """[{owner, player, pick, points, expected, gain}], best steal first; the worst busts are at the end.

    picks: [(pick number, entry ID, player ID)]. Expected: the average of the players picked up to
    `neighbours` places before or after."""
    picks = sorted(picks)
    scored = [sum(points.get((player, g), 0) for g in range(first_gw, last_gw + 1)) for _, _, player in picks]
    rows = []
    for i, (number, entry, player) in enumerate(picks):
        near = scored[max(0, i - neighbours):i] + scored[i + 1:i + 1 + neighbours]
        expected = sum(near) / len(near)
        rows.append({"owner": owner_names[entry], "player": player, "pick": number, "points": scored[i],
                     "expected": expected, "gain": scored[i] - expected})
    return sorted(rows, key=lambda r: -r["gain"])


def squad_report(squads, points, owner_names, last_gw):
    """[{owner, points, best, best_points, worst, worst_points, to_gw}], best squad first, for the squads as drafted.
    squads: {entry ID: player IDs}. For a draft whose pick order is not known."""
    rows = []
    for entry, squad in squads.items():
        scored = {player: sum(points.get((player, gw), 0) for gw in range(1, last_gw + 1)) for player in squad}
        best, worst = max(scored, key=scored.get), min(scored, key=scored.get)
        rows.append({"owner": owner_names[entry], "points": sum(scored.values()), "best": best, "best_points": scored[best],
                     "worst": worst, "worst_points": scored[worst], "to_gw": last_gw})
    return sorted(rows, key=lambda r: -r["points"])
