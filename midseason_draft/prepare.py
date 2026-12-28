"""Builds the ranked player list for the mid-season draft. See README.md."""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import draft_logic as logic

BASE_DIR = Path(__file__).resolve().parent
TRANSFER_DIR = BASE_DIR.parent / "transfer"
sys.path.append(str(TRANSFER_DIR))
from league_points import load_standings
from predict_gw_scores import build_retry_session
from squad_selection import get_owner_dict
from wrangle_data_funcs import clean_name, combine_names, get_gw_df, missed_long_absence

SEASON_DIR = TRANSFER_DIR / "outputs" / "scraped_data" / "data" / "2026-27"
OUTPUTS_DIR = BASE_DIR / "outputs"
FORECAST_DIR = OUTPUTS_DIR / "forecast"
FORECAST_INFO = FORECAST_DIR / "forecast_info.json"
# The same forecast with long absences left out of players' form.
SKIP_ABSENCES_DIR = OUTPUTS_DIR / "forecast_skip_absences"
SKIP_ABSENCES_INFO = SKIP_ABSENCES_DIR / "forecast_info.json"

DRAFT_BOOTSTRAP_URL = "https://draft.premierleague.com/api/bootstrap-static"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
POSITION_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

PRED_YEAR = 27
ALPHA = 0.1
LAST_GW = 38
DEFAULT_ANCHOR_GW = 20
FALLBACK_ANCHOR_GW = 19
# A full match is 22 x 90 = 1980 player-minutes; the lowest so far this season is 1888.
MIN_FIXTURE_MINUTES = 1700
WATCHLIST_SIZE = 150
# With fewer matches than this before an absence, the forecast without it is less certain.
SHORT_RECORD_MATCHES = 8
TOP_N = 100

BOARD_COLS = ["player_id", "name", "full_name", "club", "position", "ros_points", "vor",
              "status", "news", "no_forecast", "override_note", "return_note"]


def parse_args():
    parser = argparse.ArgumentParser(description="Build the mid-season draft board.")
    parser.add_argument("--anchor-gw", type=int, choices=range(2, DEFAULT_ANCHOR_GW + 1), metavar="2-20",
                        help="First gameweek to forecast; needs complete data for every week before it. "
                             "Default: 20 if GW19 is finished and scraped, otherwise 19.")
    parser.add_argument("--reuse-forecast", action="store_true",
                        help="Keep the last forecast and refresh only news, overrides, VOR and pick order.")
    return parser.parse_args()


# --- Data checks ---

def check_gameweek(gw, fixtures, gws_dir):
    """Reasons this gameweek's scraped data is not complete. Empty if it is."""
    gw_fixtures = [f for f in fixtures if f["event"] == gw]
    unfinished = [f for f in gw_fixtures if not (f["finished"] or f["finished_provisional"])]
    if unfinished or not gw_fixtures:
        return [f"{len(unfinished)} of {len(gw_fixtures)} matches not finished"]
    path = gws_dir / f"gw{gw}.csv"
    if not path.exists():
        return ["not scraped"]
    gw_df = pd.read_csv(path)
    problems = []
    for f in gw_fixtures:
        rows = gw_df[gw_df["fixture"] == f["id"]]
        if rows.empty:
            problems.append(f"match {f['id']} missing from the scraped data")
        elif ((rows["team_h_score"] != f["team_h_score"]) | (rows["team_a_score"] != f["team_a_score"])).any():
            problems.append(f"match {f['id']} score differs from the final score; scraped too early?")
        elif rows["minutes"].sum() < MIN_FIXTURE_MINUTES:
            problems.append(f"match {f['id']} has only {rows['minutes'].sum()} player-minutes; scraped too early?")
    return problems


def choose_anchor(requested, fixtures, gws_dir):
    if requested is not None:
        print(f"Anchor GW{requested} (from --anchor-gw).")
        return requested
    problems = check_gameweek(DEFAULT_ANCHOR_GW - 1, fixtures, gws_dir)
    if not problems:
        print(f"Anchor GW{DEFAULT_ANCHOR_GW}: GW{DEFAULT_ANCHOR_GW - 1} is finished and scraped.")
        return DEFAULT_ANCHOR_GW
    print(f"Anchor GW{FALLBACK_ANCHOR_GW}: GW{DEFAULT_ANCHOR_GW - 1} is not usable ({'; '.join(problems)}).")
    return FALLBACK_ANCHOR_GW


def check_scraped_data(anchor_gw, fixtures, gws_dir):
    """Stops if any gameweek the forecast needs is incomplete. Without this, transfer/
    would quietly look for a missing file on GitHub, or use a half-scraped one."""
    problems = {gw: check_gameweek(gw, fixtures, gws_dir) for gw in range(1, anchor_gw)}
    problems = {gw: p for gw, p in problems.items() if p}
    if problems:
        lines = [f"  GW{gw}: {'; '.join(p)}" for gw, p in problems.items()]
        raise SystemExit(f"\nSTOPPED: a forecast from GW{anchor_gw} needs complete data for GW1-{anchor_gw - 1}.\n"
                         + "\n".join(lines) + "\nSee 'Refreshing the data' in midseason_draft/README.md.\n"
                         f"For a rehearsal only: --anchor-gw {min(problems)}")
    if any(f["event"] == anchor_gw - 1 and not f["finished"] for f in fixtures):
        print(f"  Note: GW{anchor_gw - 1} is not officially final yet, so bonus points may be missing.")


def warn_about_fixtures(fixtures, team_names):
    """The forecast assumes one match per club per week, so say if that is not the case."""
    notes = []
    for gw in logic.ROS_GWS:
        counts = {team_id: 0 for team_id in team_names}
        for f in fixtures:
            if f["event"] == gw:
                counts[f["team_h"]] += 1
                counts[f["team_a"]] += 1
        notes += [f"GW{gw}: {team_names[team_id]} have {'no match' if n == 0 else f'{n} matches (forecast counts 1)'}"
                  for team_id, n in counts.items() if n != 1]
    notes += [f"Unscheduled: {team_names[f['team_h']]} v {team_names[f['team_a']]} (not in the forecast)"
              for f in fixtures if f["event"] is None]
    if notes:
        print("\nFIXTURE WARNINGS (consider overrides):")
        print("\n".join(f"  {note}" for note in notes))
    return notes


# --- Forecast ---

def horizon_path(anchor_gw, forecast_dir=FORECAST_DIR):
    return forecast_dir / "predictions" / f"predicted_horizon_gw{anchor_gw}_to_{LAST_GW}.csv"


def run_forecast(anchor_gw):
    # The board keeps its own model whatever the weekly defaults are: one memory length, a
    # long one, and the full fixture adjustment, without transfers.
    # The output path must be absolute: transfer/ resolves relative ones inside itself,
    # which would overwrite the weekly predictions.
    command = [
        sys.executable, str(TRANSFER_DIR / "predict_gw_scores.py"),
        "--pred-gw", str(anchor_gw), "--end-gw", str(LAST_GW), "--pred-year", str(PRED_YEAR),
        "--form", "single", "--alpha", str(ALPHA), "--fixture-weight", "1.0", "--transfers", "off", "--skip-eval",
        "--output-dir"]
    print("Running the forecast...", flush=True)
    subprocess.run([*command, str(FORECAST_DIR.resolve())], cwd=TRANSFER_DIR, check=True)
    # Until both are done, neither can be reused: they must come from the same data.
    for path in (FORECAST_INFO, SKIP_ABSENCES_INFO):
        path.unlink(missing_ok=True)
    print("Running it again with long absences left out...", flush=True)
    subprocess.run([*command, str(SKIP_ABSENCES_DIR.resolve()), "--skip-absences"], cwd=TRANSFER_DIR, check=True)
    info = json.dumps({"anchor_gw": anchor_gw, "alpha": ALPHA, "created": f"{datetime.now():%Y-%m-%d %H:%M}"})
    for path in (FORECAST_INFO, SKIP_ABSENCES_INFO):
        path.write_text(info, encoding="utf-8")


def check_reusable_forecast(anchor_gw):
    if not (FORECAST_INFO.exists() and SKIP_ABSENCES_INFO.exists()):
        raise SystemExit("STOPPED: there is no complete pair of forecasts to reuse. Run without --reuse-forecast.")
    info, skip_info = (json.loads(path.read_text(encoding="utf-8")) for path in (FORECAST_INFO, SKIP_ABSENCES_INFO))
    if info != skip_info:
        raise SystemExit("STOPPED: the two saved forecasts were not made together. Run without --reuse-forecast.")
    if info["anchor_gw"] != anchor_gw or info["alpha"] != ALPHA:
        raise SystemExit(f"STOPPED: the saved forecast is from GW{info['anchor_gw']}, not GW{anchor_gw}. "
                         f"Run without --reuse-forecast, or add --anchor-gw {info['anchor_gw']} to keep it.")
    print(f"Reusing the GW{anchor_gw} forecast made {info['created']}.")


# --- Players ---

def build_live_players(bootstrap):
    team_names = {t["id"]: t["name"] for t in bootstrap["teams"]}
    elements = pd.DataFrame(bootstrap["elements"])
    return pd.DataFrame({
        "player_id": elements["id"],
        "code": elements["code"],
        "name": elements["web_name"],
        "full_name": elements["first_name"] + " " + elements["second_name"],
        "key": combine_names(elements["first_name"], elements["second_name"]).apply(clean_name),
        "club": elements["team"].map(team_names),
        "position": elements["element_type"].map(POSITION_MAP),
        "status": elements["status"],
        "news": elements["news"].fillna(""),
    })


def load_codes_by_name(season_dir, last_gw):
    """Every cleaned name used in the scraped data -> the player's permanent code. Unlike
    IDs, codes are the same in the classic and draft games, and survive a name change."""
    raw = pd.read_csv(season_dir / "players_raw.csv", usecols=["id", "code"])
    code_by_id = dict(zip(raw["id"], raw["code"]))
    codes = {}
    for gw in range(1, last_gw + 1):
        gw_df = pd.read_csv(season_dir / "gws" / f"gw{gw}.csv", usecols=["name", "element"])
        codes.update(zip(gw_df["name"].apply(clean_name), gw_df["element"].map(code_by_id)))
    return codes


def match_rows(live_df, horizon_df, codes_by_name, points):
    """Pairs forecast rows with live players: by name, then by code for names that changed.
    `points` is only used in the report. Returns ({live index: forecast row}, report lines)."""
    report = []

    live_names = live_df["key"]
    duplicated = set(live_names[live_names.duplicated()]) | set(
        horizon_df.loc[horizon_df["full_name"].duplicated(), "full_name"])
    row_by_live = {}  # live index -> forecast row
    unmatched = []
    for row, forecast in horizon_df.iterrows():
        candidates = live_df[live_names == forecast["full_name"]]
        if forecast["full_name"] in duplicated:
            # The same name twice: only accept a match that club and position make unique.
            candidates = candidates[(candidates["club"] == forecast["team"])
                                    & (candidates["position"] == forecast["position"])]
            same_forecast = horizon_df[(horizon_df["full_name"] == forecast["full_name"])
                                       & (horizon_df["team"] == forecast["team"])
                                       & (horizon_df["position"] == forecast["position"])]
            accepted = len(candidates) == 1 and len(same_forecast) == 1
            report.append(f"Duplicate name {forecast['full_name']} ({forecast['team']}, {forecast['position']}): "
                          + ("matched by club and position" if accepted else "NOT MATCHED, needs an override"))
            if accepted:
                row_by_live[candidates.index[0]] = row
        elif len(candidates) == 1:
            row_by_live[candidates.index[0]] = row
        else:
            unmatched.append(row)

    for row in unmatched:
        forecast = horizon_df.loc[row]
        label = f"Unmatched forecast name {forecast['full_name']} ({forecast['team']}, {points[row]:.1f} points): "
        same_player = live_df[live_df["code"] == codes_by_name.get(forecast["full_name"])]
        if same_player.empty:
            report.append(label + "NOT IN THE DRAFT GAME, ignored")
        elif same_player.index[0] in row_by_live:
            report.append(label + f"old spelling of {same_player.iloc[0]['full_name']}, who is already matched")
        else:
            row_by_live[same_player.index[0]] = row
            report.append(label + f"matched to {same_player.iloc[0]['full_name']} by player code")
    return row_by_live, report


def match_forecast(live_df, horizon_df, codes_by_name):
    """Adds ros_points, no_forecast and forecast_name (the name in the scraped data) to the live
    players. Returns (df, report lines)."""
    live_df = live_df.copy()
    horizon_df = horizon_df.reset_index(drop=True)
    points, fallback_weeks = logic.compute_ros_points(horizon_df)
    row_by_live, report = match_rows(live_df, horizon_df, codes_by_name, points)

    forecast_row = pd.Series(row_by_live, dtype="Int64").reindex(live_df.index)
    live_df["no_forecast"] = forecast_row.isna()
    live_df["forecast_name"] = forecast_row.map(horizon_df["full_name"])
    live_df["ros_points"] = forecast_row.map(points).astype(float).fillna(0.0)

    for i, row in row_by_live.items():
        live, forecast = live_df.loc[i], horizon_df.loc[row]
        if live["club"] != forecast["team"] or live["position"] != forecast["position"]:
            report.append(f"Changed: {live['full_name']} is now {live['club']} {live['position']}; the forecast "
                          f"used {forecast['team']} {forecast['position']}")
    n_fallback = int((fallback_weeks > 0).sum())
    if n_fallback:
        report.append(f"{n_fallback} players have weeks with no fixture adjustment (an opponent had no match in the "
                      "last gameweek); the unadjusted forecast was used for those weeks")
    for _, p in live_df[live_df["no_forecast"]].iterrows():
        report.append(f"No forecast: {p['full_name']} ({p['club']}, {p['position']}), 0 points")
    return live_df, report


def summarise_absences(season_df):
    """One row for each player with a long absence, by the name in the scraped data: his latest
    price, and his latest long absence and the matches either side of it."""
    df = season_df.assign(in_absence=missed_long_absence(season_df)).sort_values(["full_name", "gw", "kickoff_time"])
    df = df[df.groupby("full_name")["in_absence"].transform("any")]
    rows = {}
    for name, matches in df.groupby("full_name"):
        in_absence = matches["in_absence"].tolist()
        end = len(in_absence) - in_absence[::-1].index(True)
        start = end - 1
        while in_absence[start - 1]:  # an absence never includes the first match
            start -= 1
        rows[name] = {"price": matches["value"].iloc[-1] / 10, "missed": end - start, "back": len(matches) - end,
                      "starts": matches["starts"].iloc[start:].sum(),
                      "played_before": (matches["minutes"].iloc[:start] > 0).sum()}
    return pd.DataFrame.from_dict(rows, orient="index", dtype=float,
                                  columns=["price", "missed", "back", "starts", "played_before"])


def add_absences(board_df, absences, skip_horizon_df):
    """Adds the columns that logic.apply_absence_credit() needs."""
    points, _ = logic.compute_ros_points(skip_horizon_df)
    board_df = board_df.join(absences, on="forecast_name")
    board_df["skip_points"] = board_df["forecast_name"].map(dict(zip(skip_horizon_df["full_name"], points)))
    return board_df


def zero_unavailable(board_df):
    """Players with status 'u' are out of the game, so score 0 unless overridden. Usually
    they have left the league, but not always: returns the ones whose news says otherwise."""
    board_df = board_df.copy()
    unavailable = board_df["status"] == "u"
    left = board_df["news"].str.contains("joined|departed|returned to", case=False)
    unclear = board_df[unavailable & ~left]
    board_df.loc[unavailable, "ros_points"] = 0.0
    return board_df, unclear


# --- Outputs ---

def format_players(df):
    lines = []
    for rank, p in df.iterrows():
        flag = "" if p["status"] == "a" else f"  ! {p['news'] or 'status ' + p['status']}"
        override = f"  [{p['override_note']}]" if p["override_note"] else ""
        returned = f"  ({p['return_note']})" if p["return_note"] else ""
        lines.append(f"  {rank + 1:>3}. {p['name']:<20.20} {p['position']:<4} {p['club']:<15.15} "
                     f"{p['ros_points']:>6.1f} {p['vor']:>7.1f}{flag}{returned}{override}")
    return "\n".join(lines)


def print_reports(board_df):
    header = f"       {'Name':<20} {'Pos':<4} {'Club':<15} {'Points':>6} {'VOR':>7}   (numbers are overall VOR rank)"
    for pos in logic.POSITIONS:
        print(f"\nTop 10 {pos}\n{header}\n{format_players(board_df[board_df['position'] == pos].head(10))}")
    top = board_df.head(TOP_N)
    flagged = top[top["status"] != "a"]
    todo = flagged[flagged["override_note"] == ""]
    done = flagged[flagged["override_note"] != ""]
    print("\nFlagged players in the top 100 with NO override (ranked as if they miss nothing, "
          "apart from any games taken off in brackets):")
    print(format_players(todo) if len(todo) else "  none")
    if len(done):
        print(f"\nFlagged players in the top 100 with an override:\n{format_players(done)}")


def overall_ranks(board_df):
    """player_id -> rank, for a board sorted by compute_vor()."""
    return {player_id: rank for rank, player_id in enumerate(board_df["player_id"], start=1)}


def print_absences(board_df, before_df):
    """before_df: the same board without the absence rule, but with the same overrides."""
    old_rank, new_rank = overall_ranks(before_df), overall_ranks(board_df)

    def describe(p):
        short = "  short record" if p["played_before"] < SHORT_RECORD_MATCHES else ""
        override = f"  [{p['override_note']}]" if p["override_note"] else ""
        return short + override

    header = (f"  {'Name':<20} {'Price':>5} {'Credit':>6} {'Back':>4} {'Starts':>6} {'Before':>6} "
              f"{'Forecast':>8} {'Without':>7}")
    print("\nPLAYERS WITH A LONG ABSENCE\n  Back, Starts: matches and starts since returning. Before: matches played before "
          "it.\n  Forecast: as it was. Without: with the absence left out.")

    def facts(p):
        return (f"  {p['name']:<20.20} {p['price']:>5.1f} {p['credit']:>6.0%} {p['back']:>4.0f} {p['starts']:>6.0f} "
                f"{p['played_before']:>6.0f} {p['forecast']:>8.1f} {p['skip_points']:>7.1f}")

    print(f"\nAdjusted:\n{header} {'Off':>3} {'Points':>6} {'Old rank':>8} {'New rank':>8}")
    adjusted = board_df[board_df["return_note"] != ""]
    for _, p in adjusted.iterrows():
        print(f"{facts(p)} {p['games_off']:>3} {p['ros_points']:>6.1f} {old_rank[p['player_id']]:>8} "
              f"{new_rank[p['player_id']]:>8}{describe(p)}")
    if adjusted.empty:
        print("  none")

    print(f"\nNot adjusted, or only in part, but in the top {TOP_N} with the absence left out (use overrides.csv):\n"
          f"{header} {'Points':>6} {'Rank':>5} {'Would be':>8}")
    partial = board_df[(board_df["credit"] < 1) & (board_df["status"] != "u")]
    found = False
    for i, p in partial.iterrows():
        what_if = board_df.copy()
        what_if.at[i, "ros_points"] = p["skip_points"]
        rank = overall_ranks(logic.compute_vor(what_if))[p["player_id"]]
        if rank <= TOP_N:
            found = True
            print(f"{facts(p)} {p['ros_points']:>6.1f} {new_rank[p['player_id']]:>5} {rank:>8}{describe(p)}")
    if not found:
        print("  none")


def write_watchlist(board_df, path):
    lines = [f"{i:>3}. {p['name']} ({p['club']}, {p['position']})"
             for i, (_, p) in enumerate(board_df.head(WATCHLIST_SIZE).iterrows(), start=1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_pick_order(path):
    path.unlink(missing_ok=True)  # never leave an out-of-date order behind
    try:
        order = logic.reverse_standings(load_standings(), list(get_owner_dict().values()))
    except Exception as e:
        raise SystemExit(f"\nSTOPPED: the board is saved, but I could not work out the pick order.\n  {e}\n"
                         'Copy it from the draft room: python midseason_draft/draft.py --order "Name1,Name2,..."') from e
    path.write_text(json.dumps({"created": f"{datetime.now():%Y-%m-%d %H:%M}", "order": order}, indent=1),
                    encoding="utf-8")
    print(f"\nRound-1 order if the table stays as it is now: {', '.join(order)}")


def main():
    sys.stdout.reconfigure(errors="replace")
    args = parse_args()
    session = build_retry_session()

    def fetch(url):
        response = session.get(url, timeout=20)
        response.raise_for_status()
        return response.json()

    fixtures = fetch(FIXTURES_URL)
    anchor_gw = choose_anchor(args.anchor_gw, fixtures, SEASON_DIR / "gws")
    check_scraped_data(anchor_gw, fixtures, SEASON_DIR / "gws")
    if args.reuse_forecast:
        check_reusable_forecast(anchor_gw)
    else:
        run_forecast(anchor_gw)

    bootstrap = fetch(DRAFT_BOOTSTRAP_URL)
    warn_about_fixtures(fixtures, {t["id"]: t["name"] for t in bootstrap["teams"]})
    board_df, report = match_forecast(build_live_players(bootstrap), pd.read_csv(horizon_path(anchor_gw)),
                                      load_codes_by_name(SEASON_DIR, anchor_gw - 1))
    print("\nName matching:")
    print("\n".join(f"  {line}" for line in report) if report else "  every name matched")

    before_df, _ = zero_unavailable(board_df)
    board_df = logic.apply_absence_credit(add_absences(
        board_df, summarise_absences(get_gw_df(anchor_gw - 1, PRED_YEAR)),
        pd.read_csv(horizon_path(anchor_gw, SKIP_ABSENCES_DIR))))
    board_df, unclear = zero_unavailable(board_df)
    if len(unclear):
        print("\nSet to 0 as unavailable, but may still be at their club (use ros_points in overrides.csv to restore):")
        for _, p in unclear.iterrows():
            print(f"  {p['full_name']} ({p['club']}, id {p['player_id']}): {p['news'] or 'no news'}")
    try:
        overrides_df = pd.read_csv(BASE_DIR / "overrides.csv")
        override_ids = pd.to_numeric(overrides_df["player_id"], errors="coerce")
        board_df = logic.apply_overrides(logic.apply_no_start_penalty(board_df, override_ids), overrides_df)
        before_df = logic.apply_overrides(before_df, overrides_df)
    except ValueError as e:
        raise SystemExit(f"\nSTOPPED: fix overrides.csv, then rerun with --reuse-forecast.\n{e}") from e
    board_df = logic.compute_vor(board_df)

    print_reports(board_df)
    print_absences(board_df, logic.compute_vor(before_df))
    board_df[BOARD_COLS].round({"ros_points": 3, "vor": 3}).to_csv(
        OUTPUTS_DIR / "draft_board.csv", index=False, encoding="utf-8")
    write_watchlist(board_df, OUTPUTS_DIR / "watchlist.txt")
    save_pick_order(OUTPUTS_DIR / "pick_order.json")
    print(f"Saved draft_board.csv, watchlist.txt and pick_order.json in {OUTPUTS_DIR}")
    if anchor_gw < FALLBACK_ANCHOR_GW:
        print(f"\nREHEARSAL ONLY: this board uses data up to GW{anchor_gw - 1}. Rerun prepare.py on draft day.")


if __name__ == "__main__":
    main()
