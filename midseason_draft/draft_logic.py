"""Pure draft logic: no network access, printing or input.

A draft is fully described by its round-1 order plus the list of player IDs picked
so far. Squads, availability and whose turn it is are always derived from those two,
so undo and resume cannot drift out of step.

`players` is a dict of player_id -> dict with at least: player_id, name, full_name,
club, position, ros_points, vor, status, news.
"""
import re

import pandas as pd
import unidecode

POSITIONS = ["GK", "DEF", "MID", "FWD"]
POS_QUOTA = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
N_ROUNDS = sum(POS_QUOTA.values())
N_TEAMS = 10

# The replacement level for a position is the ros_points of the player at this rank.
REPLACEMENT_RANK = {"GK": 15, "DEF": 42, "MID": 45, "FWD": 22}

# The redrafted squads play these gameweeks. GW19 is never counted.
ROS_GWS = list(range(20, 39))

# Credit for a long absence: how much of the drop in a player's forecast is given back, by price.
NO_CREDIT_PRICE, FULL_CREDIT_PRICE = 4.5, 6.5
# Games taken off a player with no starts since his latest long absence began.
GAMES_OFF_STILL_OUT = 3
GAMES_OFF_SUBSTITUTE_ONLY = 1

# Fewest of each position in a legal starting XI (the game's own limits).
XI_MINIMUM = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
XI_SIZE = 11


# --- Building the board ---

def compute_ros_points(horizon_df):
    """Sums the fixture-adjusted forecast over ROS_GWS only, whatever the anchor was.

    transfer/ leaves the adjusted value blank if the opponent has no recent
    points-conceded data (e.g. it had no match in the last gameweek), even though the
    player does have a fixture. The unadjusted forecast is used for those weeks. Only
    weeks with no forecast at all count as 0.

    Returns (ros_points, number of weeks per player that used the unadjusted value)."""
    adj_cols = [f"gw{gw}_predicted_points_adj" for gw in ROS_GWS]
    raw_cols = [f"gw{gw}_predicted_points" for gw in ROS_GWS]
    missing = [col for col in adj_cols + raw_cols if col not in horizon_df.columns]
    if missing:
        raise ValueError(f"Forecast is missing columns: {missing[:4]}")
    adj = horizon_df[adj_cols].set_axis(ROS_GWS, axis=1)
    raw = horizon_df[raw_cols].set_axis(ROS_GWS, axis=1)
    fallback_weeks = (adj.isna() & raw.notna()).sum(axis=1)
    return adj.fillna(raw).fillna(0).sum(axis=1), fallback_weeks


def price_credit(price):
    return ((price - NO_CREDIT_PRICE) / (FULL_CREDIT_PRICE - NO_CREDIT_PRICE)).clip(0, 1)


def apply_absence_credit(board_df):
    """Gives players with a long absence some or all of what it took off their forecast.

    Needs `price` and `missed` (blank if there was no long absence) and `skip_points`, the
    forecast with absences left out. Adds `forecast` (the points before this), `credit` and
    `credited`. Never lowers anyone."""
    board_df = board_df.copy()
    board_df["forecast"] = board_df["ros_points"]
    board_df["credit"] = price_credit(board_df["price"]).where(board_df["missed"].notna())
    gain = (board_df["skip_points"] - board_df["forecast"]).clip(lower=0)
    board_df["ros_points"] += (board_df["credit"] * gain).fillna(0)
    board_df["credited"] = board_df["ros_points"]
    return board_df


def apply_no_start_penalty(board_df, override_ids):
    """Takes games off players with no starts since their latest long absence began, unless they
    have an override, which replaces this. Adds `games_off`, and `return_note` for every player
    changed by the credit or the penalty."""
    board_df = board_df.copy()
    counted = board_df["missed"].notna() & (board_df["status"] != "u")
    no_starts = counted & (board_df["starts"] == 0) & ~board_df["player_id"].isin(override_ids)
    board_df["games_off"] = 0
    board_df.loc[no_starts, "games_off"] = GAMES_OFF_SUBSTITUTE_ONLY
    board_df.loc[no_starts & (board_df["back"] == 0), "games_off"] = GAMES_OFF_STILL_OUT
    board_df["ros_points"] *= (len(ROS_GWS) - board_df["games_off"]) / len(ROS_GWS)

    changed = counted & ((board_df["credited"] != board_df["forecast"]) | (board_df["games_off"] > 0))
    board_df["return_note"] = ""
    for i, p in board_df[changed].iterrows():
        board_df.at[i, "return_note"] = return_note(p)
    return board_df


def return_note(p):
    since = f"{p['back']:.0f} back ({p['starts']:.0f} start{'' if p['starts'] == 1 else 's'})" if p["back"] else "still out"
    note = f"missed {p['missed']:.0f}, {since}, £{p['price']:.1f}m: {p['forecast']:.1f} -> {p['credited']:.1f}"
    if p["games_off"]:
        note += f", less {p['games_off']} game{'' if p['games_off'] == 1 else 's'} = {p['ros_points']:.1f}"
    return note


def apply_overrides(board_df, overrides_df):
    """Applies manual adjustments. Raises ValueError listing every bad row, since a
    mistyped ID would otherwise silently change the wrong player."""
    board_df = board_df.copy()
    board_df["override_note"] = ""
    index_by_id = dict(zip(board_df["player_id"], board_df.index))
    problems = []
    seen = set()
    for row_num, row in enumerate(overrides_df.to_dict("records"), start=2):
        where = f"overrides.csv line {row_num}"
        player_id = pd.to_numeric(row["player_id"], errors="coerce")
        if pd.isna(player_id) or player_id not in index_by_id:
            problems.append(f"{where}: unknown player_id {row['player_id']!r}")
            continue
        if player_id in seen:
            problems.append(f"{where}: player_id {int(player_id)} appears twice")
            continue
        seen.add(player_id)
        i = index_by_id[player_id]
        name = "" if pd.isna(row["name"]) else normalise(str(row["name"]))
        known_names = (normalise(board_df.at[i, "name"]), normalise(board_df.at[i, "full_name"]))
        if not name or not any(name in known for known in known_names):
            problems.append(f"{where}: player_id {int(player_id)} is {board_df.at[i, 'full_name']}, "
                            f"not {row['name']!r}")
            continue

        note = "" if pd.isna(row["note"]) else str(row["note"])
        if not pd.isna(row["ros_points"]):
            ros_points = pd.to_numeric(row["ros_points"], errors="coerce")
            if pd.isna(ros_points):
                problems.append(f"{where}: ros_points {row['ros_points']!r} is not a number")
                continue
            board_df.at[i, "ros_points"] = float(ros_points)
            effect = f"set to {ros_points:g}"
        elif not pd.isna(row["games_missed"]):
            games_missed = pd.to_numeric(row["games_missed"], errors="coerce")
            if pd.isna(games_missed) or not 0 <= games_missed <= len(ROS_GWS):
                problems.append(f"{where}: games_missed must be 0 to {len(ROS_GWS)}, not {row['games_missed']!r}")
                continue
            board_df.at[i, "ros_points"] *= (len(ROS_GWS) - games_missed) / len(ROS_GWS)
            effect = f"misses {games_missed:g}"
        else:
            problems.append(f"{where}: needs games_missed or ros_points")
            continue
        board_df.at[i, "override_note"] = f"{effect}: {note}" if note else effect
    if problems:
        raise ValueError("\n".join(problems))
    return board_df


def compute_vor(board_df):
    """Adds `vor` and sorts by it. Run once, before the draft, over all players."""
    board_df = board_df.copy()
    levels = {}
    for pos, rank in REPLACEMENT_RANK.items():
        points = board_df.loc[board_df["position"] == pos, "ros_points"].sort_values(ascending=False)
        if len(points) < rank:
            raise ValueError(f"Only {len(points)} {pos} players; need at least {rank}.")
        levels[pos] = points.iloc[rank - 1]
    board_df["vor"] = board_df["ros_points"] - board_df["position"].map(levels)
    return board_df.sort_values(["vor", "ros_points", "player_id"], ascending=[False, False, True],
                                ignore_index=True)


# --- Pick order ---

def reverse_standings(standings_df, owners):
    """Round-1 order: bottom of the table first. Needs every owner, ranked 1 to 10."""
    if (len(standings_df) != len(owners) or set(standings_df["owner_name"]) != set(owners)
            or sorted(standings_df["rank"]) != list(range(1, len(owners) + 1))):
        raise ValueError("The league table does not have every owner ranked 1 to "
                         f"{len(owners)} without ties.")
    return standings_df.sort_values("rank", ascending=False)["owner_name"].tolist()


def parse_order(text, owners):
    """Reads 'Name1,Name2,...', ignoring case. Every owner must appear exactly once."""
    by_lower = {owner.lower(): owner for owner in owners}
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name.lower() not in by_lower]
    if unknown:
        raise ValueError(f"Unknown owner(s): {', '.join(unknown)}. Owners are: {', '.join(owners)}")
    order = [by_lower[name.lower()] for name in names]
    if sorted(order) != sorted(owners):
        raise ValueError(f"The order must list all {len(owners)} owners exactly once.")
    return order


def snake_order(order):
    """Owner for each of the 150 picks."""
    slots = []
    for round_index in range(N_ROUNDS):
        slots += order if round_index % 2 == 0 else order[::-1]
    return slots


def round_of(pick_index):
    return pick_index // N_TEAMS + 1


# --- Draft state ---

def get_squad(owner, order, picks):
    """Player IDs picked by one owner, in pick order."""
    return [player_id for slot_owner, player_id in zip(snake_order(order), picks) if slot_owner == owner]


def open_positions(squad, players):
    counts = {pos: 0 for pos in POSITIONS}
    for player_id in squad:
        counts[players[player_id]["position"]] += 1
    return [pos for pos in POSITIONS if counts[pos] < POS_QUOTA[pos]]


def check_pick(player_id, order, picks, players):
    """Reason the next pick cannot be this player, or None if it is legal."""
    player = players[player_id]
    slots = snake_order(order)
    if player_id in picks:
        i = picks.index(player_id)
        return f"{player['name']} was already taken by {slots[i]} (pick {i + 1})."
    owner = slots[len(picks)]
    if player["position"] not in open_positions(get_squad(owner, order, picks), players):
        return f"{owner} already has {POS_QUOTA[player['position']]} {player['position']} players."
    return None


def has_starting_xi(squad, players):
    """True if the squad can field a legal XI. Squad quotas already match the most that
    can start in each outfield position, so only the minimums and the total matter."""
    counts = {pos: sum(players[player_id]["position"] == pos for player_id in squad) for pos in POSITIONS}
    if any(counts[pos] < XI_MINIMUM[pos] for pos in POSITIONS):
        return False
    return 1 + counts["DEF"] + counts["MID"] + counts["FWD"] >= XI_SIZE


def recommendable_positions(squad, players):
    """Open positions, minus GK if there is one already but not yet a full starting XI."""
    positions = open_positions(squad, players)
    has_gk = any(players[player_id]["position"] == "GK" for player_id in squad)
    if has_gk and not has_starting_xi(squad, players):
        positions = [pos for pos in positions if pos != "GK"]
    return positions


def rank_players(players, taken, positions):
    """Available players in the given positions, best VOR first."""
    taken = set(taken)
    available = [p for p in players.values() if p["player_id"] not in taken and p["position"] in positions]
    return sorted(available, key=lambda p: (-p["vor"], -p["ros_points"], p["player_id"]))


def recommend(order, picks, players):
    """(best player, all eligible players best first) for whoever picks next."""
    owner = snake_order(order)[len(picks)]
    positions = recommendable_positions(get_squad(owner, order, picks), players)
    eligible = rank_players(players, picks, positions)
    if not eligible:
        raise ValueError(f"No eligible players left for {owner}.")
    return eligible[0], eligible


# --- Names ---

def normalise(text):
    """Lower case, no accents, and punctuation treated as spaces."""
    text = unidecode.unidecode(text).lower().replace("'", "")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def find_players(query, players):
    """Every player matching the text, exact names first. '#123' matches draft ID 123.
    Includes players already taken, so the caller can say so rather than offer a
    different player with a similar name."""
    query = query.strip()
    if re.fullmatch(r"#\d+", query):
        player = players.get(int(query[1:]))
        return [player] if player else []
    wanted = normalise(query)
    if not wanted:
        return []
    matches = []
    for player in players.values():
        names = (normalise(player["name"]), normalise(player["full_name"]))
        if any(wanted in name for name in names):
            matches.append((wanted not in names, -player["vor"], player["player_id"]))
    return [players[player_id] for _, _, player_id in sorted(matches)]


# --- Sync ---

class SyncError(Exception):
    """The site's pick list could not be used. Nothing should be recorded."""


def validate_sync(payload, order, picks, players, owner_by_entry):
    """Returns the player IDs picked on the site beyond `picks`, or raises SyncError.

    Every check must pass for the whole response, so a surprise in the format (it could
    not be seen before the draft) can never record a wrong pick."""
    try:
        choices = payload["choices"]
        made = {}
        for choice in choices:
            if choice["element"] is None:
                continue  # a slot that has not been picked yet
            number = choice["index"] if "index" in choice else (choice["round"] - 1) * N_TEAMS + choice["pick"]
            element, entry = choice["element"], choice["entry"]
            if not all(type(value) is int for value in (number, element, entry)):
                raise SyncError("the response has values of an unexpected type")
            if number in made:
                raise SyncError(f"pick {number} is listed twice")
            made[number] = (element, entry)
    except (KeyError, TypeError) as e:
        raise SyncError(f"the response is not in the expected format ({type(e).__name__}: {e})") from e

    slots = snake_order(order)
    if sorted(made) != list(range(1, len(made) + 1)) or len(made) > len(slots):
        raise SyncError("the site's picks are not numbered 1, 2, 3... without gaps")
    if len(made) < len(picks):
        raise SyncError(f"the site lists {len(made)} picks but you have recorded {len(picks)}")

    result = list(picks)
    for number in range(1, len(made) + 1):
        element, entry = made[number]
        owner = owner_by_entry.get(entry)
        if owner != slots[number - 1]:
            raise SyncError(f"pick {number} belongs to {owner or f'entry {entry}'} on the site, "
                            f"but to {slots[number - 1]} here")
        if number <= len(picks):
            recorded = picks[number - 1]
            # Players entered with `add` have a made-up negative ID, so cannot be compared.
            if recorded > 0 and recorded != element:
                site_name = players[element]["name"] if element in players else f"player #{element}"
                raise SyncError(f"pick {number} is {site_name} on the site, "
                                f"but {players[recorded]['name']} here")
            continue
        if element not in players:
            raise SyncError(f"pick {number} is player #{element}, who is not on the board (use add)")
        problem = check_pick(element, order, result, players)
        if problem:
            raise SyncError(f"pick {number}: {problem}")
        result.append(element)
    return result[len(picks):]
