"""The weekly update without a PC: scrape finished gameweeks, make the forecast, and say whether to deploy.
Run by .github/workflows/update.yml. Safe to run at any time: it does nothing while matches are being played."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WEBAPP_DIR = Path(__file__).resolve().parent
for folder in (WEBAPP_DIR, WEBAPP_DIR.parent / "transfer", WEBAPP_DIR.parent / "midseason_draft"):
    sys.path.append(str(folder))

import pandas as pd

import league_data as ld
import prepare

SCRAPED_DIR = ld.TRANSFER_DIR / "outputs" / "scraped_data"
SCRAPER_DIR = ld.TRANSFER_DIR.parent.parent / "Fantasy-Premier-League"
SEASON = prepare.SEASON_DIR.name
MIN_PLAYERS = 400
REBUILD = f"""from collector import collect_gw
import sys
collect_gw(int(sys.argv[1]), "data/{SEASON}/players/", "data/{SEASON}/gws/", "data/{SEASON}/")"""


def say(updated, new_results=False):
    """Tells the workflow what to do next."""
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"updated={str(updated).lower()}\nnew_results={str(new_results).lower()}\n")


def unscraped(next_gw, fixtures, gws_dir):
    """{gameweek: what is wrong} for the gameweeks before next_gw."""
    problems = {gw: prepare.check_gameweek(gw, fixtures, gws_dir) for gw in range(1, next_gw)}
    return {gw: p for gw, p in problems.items() if p}


def is_final(gw, fixtures):
    return all(f["finished"] for f in fixtures if f["event"] == gw)


def scrape(next_gw, fixtures):
    env = {**os.environ, "PYTHONPATH": str(SCRAPER_DIR), "PYTHONIOENCODING": "utf-8"}
    # A half-scraped week would otherwise count twice in the scraper's own merged file, which nothing here reads.
    (prepare.SEASON_DIR / "gws" / "merged_gw.csv").unlink(missing_ok=True)
    (prepare.SEASON_DIR / "gws").mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(SCRAPER_DIR / "global_scraper.py")], cwd=SCRAPED_DIR, env=env, check=True)
    # The scraper only saves the gameweek that is live. Any other one can be rebuilt from the players' histories.
    for gw in unscraped(next_gw, fixtures, prepare.SEASON_DIR / "gws"):
        print(f"Rebuilding GW{gw}")
        subprocess.run([sys.executable, "-c", REBUILD, str(gw)], cwd=SCRAPED_DIR, env=env, check=True)


def save_snapshot(raw):
    """What the site shows if it cannot reach FPL itself."""
    ld.SNAPSHOT.write_text(json.dumps({"fetched_at": time.time(), "raw": raw}), encoding="utf-8")


def main():
    raw = ld.fetch_all()
    fixtures, next_gw = raw["fixtures"], raw["game"]["next_event"]
    if next_gw is None:
        print("The season is over.")
        return say(False)
    if not is_final(next_gw - 1, fixtures):
        print(f"GW{next_gw - 1} is not final yet. Nothing to do until its last bonus points are in.")
        return say(False)

    gws_dir = prepare.SEASON_DIR / "gws"
    missing = unscraped(next_gw, fixtures, gws_dir)
    if missing:
        print("To scrape:", missing)
        scrape(next_gw, fixtures)
        still_missing = unscraped(next_gw, fixtures, gws_dir)
        if still_missing:
            raise SystemExit(f"STOPPED: the results are still incomplete after scraping: {still_missing}")

    started = time.time()
    subprocess.run([sys.executable, "predict_gw_scores.py", "--pred-gw", str(next_gw), "--pred-year", SEASON[-2:],
                    "--skip-eval"], cwd=ld.TRANSFER_DIR, check=True)
    gw, path = ld.find_forecast(next_gw)
    n_players = len(pd.read_csv(path))
    if gw != next_gw or path.stat().st_mtime < started - 5 or n_players < MIN_PLAYERS:
        raise SystemExit(f"STOPPED: the new forecast looks wrong ({path.name}, {n_players} players).")
    save_snapshot(raw)
    print(f"GW{next_gw} forecast made for {n_players} players.")
    say(True, bool(missing))


if __name__ == "__main__":
    main()
