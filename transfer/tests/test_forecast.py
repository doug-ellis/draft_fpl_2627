"""The weekly forecast. No network."""
import socket
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "transfer"), str(ROOT / "midseason_draft")]
import prepare
import wrangle_data_funcs as wrangle

POSITIONS = ["GK", "DEF", "MID", "FWD"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("tests must not use the network")
    monkeypatch.setattr(socket.socket, "connect", blocked)


# --- Fixture adjustment ---

def adjusted(**kwargs):
    """Three clubs whose full multipliers are 1.5, 1.0 and 0.5, with a 4-point player each."""
    difficulty = pd.DataFrame({"team": ["A", "B", "C"], "gw": 16, "opponent_team": ["X", "Y", "Z"],
                               **{f"fixture_diff_{pos}_multiplier": [1.5, 1.0, 0.5] for pos in POSITIONS}})
    players = pd.DataFrame({"team": ["A", "B", "C"], "position": ["MID", "GK", "FWD"], "predicted_points": 4.0})
    return wrangle.integrate_fixture_diff_index(players, difficulty.set_index(["team", "gw", "opponent_team"]), **kwargs)


@pytest.mark.parametrize("kwargs, multipliers", [
    ({}, [1.25, 1.0, 0.75]),
    ({"weight": 1.0}, [1.5, 1.0, 0.5]),
    ({"weight": 0}, [1.0, 1.0, 1.0]),
])
def test_fixture_weight(kwargs, multipliers):
    df = adjusted(**kwargs)
    assert df["fixture_diff_index"].tolist() == multipliers
    assert df["predicted_points_adj"].tolist() == [4 * m for m in multipliers]


def test_draft_board_keeps_its_own_model(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: commands.append(args))
    monkeypatch.setattr(prepare, "FORECAST_INFO", tmp_path / "forecast_info.json")
    prepare.run_forecast(20)
    args = commands[0]
    assert args[args.index("--fixture-weight") + 1] == "1.0"
