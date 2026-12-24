import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OWNERS = ["Lucas", "Dave", "Will", "Doug", "Marcus", "Rory D", "Richard", "Arthur", "Tobias", "Rory B"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("tests must not use the network")
    monkeypatch.setattr(socket.socket, "connect", blocked)


def make_player(player_id, position, vor=0.0, name=None, full_name=None, club="Club A", status="a", news=""):
    name = name or f"Player{player_id}"
    return {"player_id": player_id, "name": name, "full_name": full_name or f"First {name}", "club": club,
            "position": position, "ros_points": vor + 50, "vor": vor, "status": status, "news": news}


@pytest.fixture
def order():
    return list(OWNERS)


@pytest.fixture
def players():
    """60 players per position, all at one club, so any club limit would show up."""
    result = {}
    for p, position in enumerate(["GK", "DEF", "MID", "FWD"]):
        for i in range(60):
            player_id = p * 100 + i + 1
            result[player_id] = make_player(player_id, position, vor=60 - i + p / 10)
    return result
