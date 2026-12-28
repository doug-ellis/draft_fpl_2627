"""What every player scored in each finished gameweek, straight from FPL."""
import threading
from concurrent.futures import ThreadPoolExecutor

import requests

URL = "https://fantasy.premierleague.com/api/event/{}/live/"


def fetch_gameweek(gw):
    """{main game player ID: points}"""
    response = requests.get(URL.format(gw), timeout=15)
    response.raise_for_status()
    return {e["id"]: e["stats"]["total_points"] for e in response.json()["elements"]}


class GameweekPoints:
    """Shared by all visitors. A finished gameweek is fetched once and kept."""

    def __init__(self, fetch=fetch_gameweek):
        self._fetch = fetch
        self._lock = threading.Lock()
        self._weeks = {}

    def get(self, gws, draft_elements, classic_elements):
        """{(draft player ID, gw): points}. The two games number players differently but share `code`."""
        with self._lock:
            missing = [gw for gw in gws if gw not in self._weeks]
            if missing:
                with ThreadPoolExecutor(6) as pool:
                    self._weeks.update(zip(missing, pool.map(self._fetch, missing)))
            weeks = {gw: self._weeks[gw] for gw in gws}
        codes = {e["id"]: e["code"] for e in classic_elements}
        draft_ids = {e["code"]: e["id"] for e in draft_elements}
        return {(draft_ids[codes[i]], gw): points for gw, week in weeks.items() for i, points in week.items()
                if codes.get(i) in draft_ids}


gameweek_points = GameweekPoints()
