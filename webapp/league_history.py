"""The league's moves, kept in webapp/league_history because FPL may clear its own copy at a redraft.
Run it to save the latest: python webapp/league_history.py"""
import json
from pathlib import Path

HISTORY_DIR = Path(__file__).resolve().parent / "league_history"


def read_saved(name, folder=HISTORY_DIR):
    """name: "transactions" or "trades"."""
    path = folder / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))[name] if path.exists() else []


def merged(name, response, folder=HISTORY_DIR):
    """The saved moves plus those in FPL's response, whose version wins."""
    by_id = {move["id"]: move for move in [*read_saved(name, folder), *response[name]]}
    return [by_id[i] for i in sorted(by_id)]


def read_original_squads(folder=HISTORY_DIR):
    """{entry ID: draft player IDs} after the August draft. Worked back on 28 December 2026 from ownership,
    transactions and trades, because FPL had already cleared the picks. The pick order is lost."""
    path = folder / "original_squads.json"
    return {int(entry): squad for entry, squad in json.loads(path.read_text(encoding="utf-8")).items()}


def save(raw, folder=HISTORY_DIR):
    for name in ("transactions", "trades"):
        if raw[name] is None:
            raise SystemExit(f"STOPPED: FPL did not return the {name}. Try again.")
    for name in ("transactions", "trades"):
        moves = merged(name, raw[name], folder)
        (folder / f"{name}.json").write_text(json.dumps({name: moves}, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"{len(moves)} {name} saved.")


if __name__ == "__main__":
    import main  # noqa: F401  (puts the other folders on the path)
    import league_data
    save(league_data.fetch_all())
