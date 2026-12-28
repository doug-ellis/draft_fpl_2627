"""Live league data joined to the weekly forecast, for the transfer pages."""
import json
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

import transfer_logic as tl
from squad_selection import get_owner_dict

TRANSFER_DIR = Path(__file__).resolve().parent.parent / "transfer"
PREDICTIONS_DIR = TRANSFER_DIR / "outputs" / "predictions"
ME = "Doug"
LAST_GW = 38
CACHE_SECONDS = 300
# Saved by auto_update.py. Shown only if the site cannot be reached and there is nothing newer.
SNAPSHOT = Path(__file__).resolve().parent / "fpl_snapshot.json"

DRAFT = "https://draft.premierleague.com/api/"
CLASSIC = "https://fantasy.premierleague.com/api/"
URLS = {
    "bootstrap": DRAFT + "bootstrap-static",
    "details": DRAFT + "league/3875/details",
    "element_status": DRAFT + "league/3875/element-status",
    "transactions": DRAFT + "draft/league/3875/transactions",
    "trades": DRAFT + "draft/league/3875/trades",
    "game": DRAFT + "game",
    "classic": CLASSIC + "bootstrap-static/",
    "fixtures": CLASSIC + "fixtures/",
}
# Only decoration comes from these, so the page still works without them.
OPTIONAL = {"transactions", "trades", "classic"}


class DataError(Exception):
    """The page cannot be shown. The message says why and what to do."""


def fetch_all():
    def fetch(item):
        name, url = item
        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            return name, response.json()
        except (requests.RequestException, ValueError):
            if name in OPTIONAL:
                return name, None
            raise
    with ThreadPoolExecutor(len(URLS)) as pool:
        return dict(pool.map(fetch, URLS.items()))


class LiveData:
    """The last successful fetch, shared by every tab."""

    def __init__(self, fetch=fetch_all, snapshot=None):
        self._fetch = fetch
        self._snapshot = snapshot
        self._lock = threading.Lock()
        self.raw = None
        self.fetched_at = 0.0
        self.error = None  # why the latest attempt failed, if it did

    def get(self, force=False):
        """Raw responses, at most CACHE_SECONDS old unless the site cannot be reached."""
        with self._lock:
            if self.raw is None or force or time.time() - self.fetched_at > CACHE_SECONDS:
                try:
                    self.raw = self._fetch()
                    self.fetched_at = time.time()
                    self.error = None
                except (requests.RequestException, ValueError) as e:
                    self.error = f"{type(e).__name__}"
                    if self.raw is None and self._snapshot and self._snapshot.exists():
                        saved = json.loads(self._snapshot.read_text(encoding="utf-8"))
                        self.raw, self.fetched_at = saved["raw"], saved["fetched_at"]
                    if self.raw is None:
                        raise DataError("The FPL site could not be reached, and there is no earlier data to show. "
                                        "Check your connection and press Refresh.") from e
            return self.raw


live = LiveData(snapshot=SNAPSHOT)


# --- Forecast ---

def find_forecast(gw, predictions_dir=PREDICTIONS_DIR):
    """(first gameweek, path) of the newest season forecast usable for gw."""
    found = []
    for path in predictions_dir.glob("predicted_horizon_gw*_to_*.csv"):
        match = re.fullmatch(r"predicted_horizon_gw(\d+)_to_(\d+)\.csv", path.name)
        if match and int(match[1]) <= gw <= int(match[2]):
            found.append((int(match[1]), path))
    if not found:
        raise DataError(f"There is no forecast covering GW{gw}. Make one on the Data page.")
    return max(found)


def weekly_points(horizon_df, gws, before_fixtures=False, no_transfers=False):
    """Fixture-adjusted forecast per week, falling back to the unadjusted one where it is blank.
    no_transfers: use the forecast that ignores FPL transfers, for the week that has one."""
    columns = {}
    for gw in gws:
        base, adj = f"gw{gw}_predicted_points", f"gw{gw}_predicted_points_adj"
        if no_transfers and f"{base}_no_transfers" in horizon_df:
            base, adj = f"{base}_no_transfers", f"{adj}_no_transfers"
        if before_fixtures and base in horizon_df:
            columns[gw] = horizon_df[base]
        elif not before_fixtures and adj in horizon_df:
            columns[gw] = horizon_df[adj].fillna(horizon_df[base])
    return pd.DataFrame(columns, index=horizon_df.index).fillna(0.0)


def read_transfers_time(horizon_df):
    """When the transfers in the forecast were fetched, or None if it has none."""
    if "transfers_fetched_at" not in horizon_df or horizon_df.empty:
        return None
    return parse_time(horizon_df["transfers_fetched_at"].iloc[0])


# --- This season's matches ---

# Our name -> the scraped column
MATCH_STATS = {"minutes": "minutes", "starts": "starts", "points": "total_points", "goals": "goals_scored",
               "assists": "assists", "xg": "expected_goals", "xa": "expected_assists", "clean_sheets": "clean_sheets",
               "saves": "saves", "xgc": "expected_goals_conceded", "dc": "defensive_contribution", "bonus": "bonus"}


def load_matches(season_dir, last_gw, team_names):
    """({player code: matches, oldest first}, latest gameweek found) from the scraped data."""
    paths = {gw: season_dir / "gws" / f"gw{gw}.csv" for gw in range(1, last_gw + 1)}
    paths = {gw: path for gw, path in paths.items() if path.exists()}
    if not paths or not (season_dir / "players_raw.csv").exists():
        return {}, None
    raw = pd.read_csv(season_dir / "players_raw.csv", usecols=["id", "code"])
    code_by_id = dict(zip(raw["id"], raw["code"]))
    matches = defaultdict(list)
    for gw, path in paths.items():
        df = pd.read_csv(path).sort_values("kickoff_time")
        for row in df.to_dict("records"):
            matches[code_by_id.get(row["element"])].append({
                "gw": gw, "opponent": team_names.get(row["opponent_team"], "?"), "venue": "H" if row["was_home"] else "A",
                **{ours: row[theirs] for ours, theirs in MATCH_STATS.items()}})
    return dict(matches), max(paths)


# --- Putting it together ---

def parse_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


@dataclass
class Week:
    gw: int
    last_gw: int  # the last week worth planning for: the redraft or the end of the season
    redraft_gw: int | None
    waivers_time: datetime
    deadline: datetime
    waivers_open: bool
    players: dict
    squads: dict  # owner -> player IDs
    waiver_order: list  # owners, first choice first
    opponent: str | None
    fixtures: dict  # (club, gw) -> [(opponent short name, "H"/"A", difficulty)]
    moves: list  # recent accepted transactions, latest first
    forecast_gw: int
    forecast_time: datetime
    transfers_time: datetime | None  # when the FPL transfers in this week's forecast were fetched
    stats_gw: int | None  # the latest gameweek in the scraped stats
    notes: list

    def horizon(self, n_weeks):
        return list(range(self.gw, min(self.gw + n_weeks - 1, self.last_gw) + 1))

    def next_gws(self, n_weeks):
        """Ignores the redraft."""
        return list(range(self.gw, min(self.gw + n_weeks - 1, LAST_GW) + 1))

    @property
    def free_agents(self):
        return [i for i, p in self.players.items() if p["owner"] is None and p["status"] != "u"]


def read_fixtures(raw):
    """(fixtures by club and week, date of each club's last match in each week)."""
    teams = {t["id"]: t for t in raw["bootstrap"]["teams"]}
    fixtures, dates = defaultdict(list), {}
    for f in sorted(raw["fixtures"], key=lambda f: f["kickoff_time"] or ""):
        if f["event"] is None:
            continue
        home, away = teams[f["team_h"]], teams[f["team_a"]]
        fixtures[home["name"], f["event"]].append((away["short_name"], "H", f["team_h_difficulty"]))
        fixtures[away["name"], f["event"]].append((home["short_name"], "A", f["team_a_difficulty"]))
        if f["kickoff_time"]:
            dates[home["name"], f["event"]] = dates[away["name"], f["event"]] = parse_time(f["kickoff_time"]).date()
    return dict(fixtures), dates


def fixtures_note(horizon_df, fixtures, clubs, gws):
    """Which clubs' matches the forecast counts wrongly, or None. Forecasts made before gw<N>_matches
    was added count one match a week."""
    live = {(club, gw): len(fixtures.get((club, gw), [])) for gw in gws for club in sorted(clubs)}
    columns = [f"gw{gw}_matches" for gw in gws]
    if not set(columns) <= set(horizon_df):
        odd = [f"{club} (GW{gw}: {n} matches)" for (club, gw), n in live.items() if n != 1]
        return "The forecast assumes one match a week, which is wrong for " + ", ".join(odd) + "." if odd else None
    counted = horizon_df.groupby("team")[columns].max()
    odd = [f"{club} (GW{gw}: {n} now, {counted.at[club, f'gw{gw}_matches']} in the forecast)"
           for (club, gw), n in live.items() if club in counted.index and n != counted.at[club, f"gw{gw}_matches"]]
    return ("The fixtures have changed since the forecast was made. The number of matches differs for " + ", ".join(odd)
            + ". Make the forecast again on the Data page.") if odd else None


def build_week(raw, now=None, predictions_dir=PREDICTIONS_DIR, codes_by_name=None, season_dir=None):
    """Everything the page shows, from the raw responses and the forecast file."""
    import prepare  # slow to import: it loads the model code

    now = now or datetime.now(timezone.utc)
    gw = raw["game"]["next_event"]
    if gw is None:
        raise DataError("The season has no more gameweeks to plan for.")
    event = next(e for e in raw["bootstrap"]["events"]["data"] if e["id"] == gw)
    details = raw["details"]
    pending_drafts = [d["event"] for d in details["league"].get("drafts", [])
                      if not d["draft_completed"] and d["event"] >= gw]
    redraft_gw = min(pending_drafts) if pending_drafts else None
    notes = []
    if redraft_gw == gw:
        notes.append(f"The redraft for GW{gw} has not happened yet, and it resets every squad. Any move made now "
                     "will be wiped.")
    # Points after a redraft are worth nothing to the current squad.
    last_gw = redraft_gw - 1 if redraft_gw and redraft_gw > gw else LAST_GW

    # Players and their forecasts
    forecast_gw, path = find_forecast(gw, predictions_dir)
    horizon_df = pd.read_csv(path)
    points = weekly_points(horizon_df, range(gw, LAST_GW + 1))
    before_fixtures = weekly_points(horizon_df, range(gw, LAST_GW + 1), before_fixtures=True)
    # Anyone with a doubt is already marked down by their chance of playing. They are usually being
    # sold too, so counting transfers as well would mark them down twice.
    doubt_points = weekly_points(horizon_df, range(gw, LAST_GW + 1), no_transfers=True)
    doubt_before_fixtures = weekly_points(horizon_df, range(gw, LAST_GW + 1), before_fixtures=True, no_transfers=True)
    season_dir = season_dir or prepare.SEASON_DIR
    live_df = prepare.build_live_players(raw["bootstrap"])
    if codes_by_name is None:
        codes_by_name = prepare.load_codes_by_name(season_dir, forecast_gw - 1)
    row_by_live, _ = prepare.match_rows(live_df, horizon_df, codes_by_name, points.sum(axis=1))

    owner_names = {int(entry): name for entry, name in get_owner_dict().items()}
    status_by_id = {s["element"]: s for s in raw["element_status"]["element_status"]}
    chances = {e["id"]: e["chance_of_playing_next_round"] for e in raw["bootstrap"]["elements"]}
    transfers_in = {e["code"]: e["transfers_in_event"] for e in (raw["classic"] or {"elements": []})["elements"]}
    fixtures, dates = read_fixtures(raw)
    matches, stats_gw = load_matches(season_dir, gw - 1, {t["id"]: t["short_name"] for t in raw["bootstrap"]["teams"]})
    gws = range(gw, LAST_GW + 1)
    players = {}
    for i, p in zip(live_df.index, live_df.to_dict("records")):
        row = row_by_live.get(i)
        fit = p["status"] == "a"
        forecast = (points if fit else doubt_points).loc[row].to_dict() if row is not None else {}
        match_dates = {g: dates.get((p["club"], g)) for g in gws}
        playing = tl.availability(p["status"], chances[p["player_id"]], p["news"], match_dates, now.date())
        ownership = status_by_id.get(p["player_id"], {})
        players[p["player_id"]] = {
            **{key: p[key] for key in ("player_id", "name", "full_name", "club", "position", "status", "news")},
            "owner": owner_names.get(ownership.get("owner")),
            "on_waivers": ownership.get("owner") is None and ownership.get("status") not in ("a", None),
            "no_forecast": row is None,
            "availability": playing,
            "points": {g: forecast.get(g, 0.0) * playing[g] for g in gws},
            "before_fixtures": (before_fixtures if fit else doubt_before_fixtures).loc[row].to_dict()
            if row is not None else {},
            "matches": matches.get(p["code"], []),
            "transfers_in": transfers_in.get(p["code"]),
        }

    squads = {name: [i for i, p in players.items() if p["owner"] == name] for name in owner_names.values()}
    if any(len(squad) != 15 for squad in squads.values()):
        notes.append("Some teams do not have 15 players on the site at the moment, so treat the lists with care.")
    no_forecast = [players[i]["name"] for i in squads[ME] if players[i]["no_forecast"]]
    if no_forecast:
        notes.append(f"No forecast for {', '.join(no_forecast)}, so they count as 0.")
    if forecast_gw != gw:
        notes.append(f"The forecast was made for GW{forecast_gw}, so it misses the latest results. "
                     f"Update it for GW{gw} on the Data page.")
    if stats_gw != gw - 1:
        notes.append(f"The stats stop at GW{stats_gw}. Scrape GW{gw - 1} on the Data page." if stats_gw else
                     "There are no scraped results, so the stats are blank. Scrape them on the Data page.")
    note = fixtures_note(horizon_df, fixtures, {p["club"] for p in players.values()}, [g for g in gws if g < gw + 6])
    if note:
        notes.append(note)

    # The league
    entry_names = {e["id"]: owner_names.get(e["entry_id"]) for e in details["league_entries"]}
    by_waiver = sorted(details["league_entries"], key=lambda e: e["waiver_pick"] or 99)
    waiver_order = [owner_names[e["entry_id"]] for e in by_waiver if e["entry_id"] in owner_names]
    opponent = None
    for match in details["matches"]:
        sides = [entry_names.get(match["league_entry_1"]), entry_names.get(match["league_entry_2"])]
        if match["event"] == gw and ME in sides:
            opponent = sides[1 - sides.index(ME)]
    accepted = [t for t in (raw["transactions"] or {"transactions": []})["transactions"] if t["result"] == "a"]
    moves = [{"time": parse_time(t["added"]), "gw": t["event"], "owner": owner_names.get(t["entry"], "?"),
              "in": players.get(t["element_in"], {}).get("name", "?"),
              "out": players.get(t["element_out"], {}).get("name", "?"),
              "kind": "waiver" if t["kind"] == "w" else "free agent"}
             for t in sorted(accepted, key=lambda t: t["added"], reverse=True)[:25]]
    waivers_time = parse_time(event["waivers_time"])
    return Week(
        gw=gw, last_gw=last_gw, redraft_gw=redraft_gw, waivers_time=waivers_time,
        deadline=parse_time(event["deadline_time"]),
        waivers_open=now < waivers_time and not raw["game"]["waivers_processed"],
        players=players, squads=squads, waiver_order=waiver_order, opponent=opponent, fixtures=fixtures, moves=moves,
        forecast_gw=forecast_gw, forecast_time=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc),
        transfers_time=read_transfers_time(horizon_df) if forecast_gw == gw else None,
        stats_gw=stats_gw, notes=notes)


# --- Scraped data ---

def scrape_windows(raw, now=None):
    """For each gameweek from the current one on: when its matches end and when the next deadline
    makes the scraper move on. [{gw, ready, before, unfinished}]"""
    now = now or datetime.now(timezone.utc)
    events = {e["id"]: e for e in raw["bootstrap"]["events"]["data"]}
    windows = []
    for gw in range(max(raw["game"]["current_event"] or 1, 1), LAST_GW + 1):
        matches = [f for f in raw["fixtures"] if f["event"] == gw]
        kickoffs = [parse_time(f["kickoff_time"]) for f in matches if f["kickoff_time"]]
        if not kickoffs:
            continue
        windows.append({
            "gw": gw, "ready": max(kickoffs) + timedelta(hours=2, minutes=15),
            "before": parse_time(events[gw + 1]["deadline_time"]) if gw + 1 in events else None,
            "unfinished": sum(not (f["finished"] or f["finished_provisional"]) for f in matches),
        })
    return windows
