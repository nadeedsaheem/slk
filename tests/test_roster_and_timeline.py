"""Unit tests for M4.1 roster loading, validation, and substitution timeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from matchvision.classification.roster import (
    RosterValidationError,
    get_on_pitch_player_ids,
    load_roster,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_template_roster_succeeds_and_rejects_verified_flag() -> None:
    path = REPO_ROOT / "configs" / "rosters" / "efootball_template_roster.json"
    roster = load_roster(path, require_verified=False)
    assert roster.is_template is True
    assert roster.verification_status == "unverified_template"
    assert roster.players == []

    with pytest.raises(RosterValidationError, match="unverified template"):
        load_roster(path, require_verified=True)


def test_duplicate_jersey_number_on_same_team_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad_roster.json"
    bad.write_text(
        json.dumps(
            {
                "match_id": "m1",
                "domain": "real_broadcast",
                "is_template": False,
                "verification_status": "verified",
                "teams": [{"team_id": "h", "name": "Home", "side": "home"}],
                "players": [
                    {"roster_player_id": "h1", "full_name": "A", "jersey_number": 9, "team_id": "h"},
                    {"roster_player_id": "h2", "full_name": "B", "jersey_number": 9, "team_id": "h"},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RosterValidationError, match="Duplicate jersey"):
        load_roster(bad)


def test_substitution_timeline_updates_on_pitch_players(tmp_path: Path) -> None:
    roster_file = tmp_path / "roster.json"
    roster_file.write_text(
        json.dumps(
            {
                "match_id": "m2",
                "domain": "real_broadcast",
                "is_template": False,
                "verification_status": "verified",
                "teams": [{"team_id": "h", "name": "Home", "side": "home"}],
                "players": [
                    {"roster_player_id": "p1", "full_name": "Starter", "jersey_number": 7, "team_id": "h", "is_starter": True},
                    {"roster_player_id": "p2", "full_name": "Sub", "jersey_number": 19, "team_id": "h", "is_starter": False},
                ],
                "timeline_events": [
                    {"event_type": "sub_out", "roster_player_id": "p1", "frame_index": 1000},
                    {"event_type": "sub_in", "roster_player_id": "p2", "frame_index": 1000},
                ],
            }
        ),
        encoding="utf-8",
    )
    roster = load_roster(roster_file, require_verified=True)
    assert get_on_pitch_player_ids(roster, frame_index=500) == {"p1"}
    assert get_on_pitch_player_ids(roster, frame_index=1000) == {"p2"}
    assert get_on_pitch_player_ids(roster, frame_index=2000) == {"p2"}
