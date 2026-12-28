"""Match roster loader, validator, and substitution timeline queries (Phase M4.1)."""

from __future__ import annotations

import json
from pathlib import Path

from matchvision.classification.models import (
    MatchRoster,
    PlayerEntry,
    RosterTimelineEvent,
    TeamEntry,
)

VALID_SIDES = ("home", "away")
VALID_ROLES = ("outfield", "goalkeeper")
VALID_DOMAINS = ("efootball", "real_broadcast")
VALID_EVENTS = ("start", "sub_in", "sub_out", "red_card")
VALID_VERIFICATION = ("unverified_template", "verified")


class RosterValidationError(ValueError):
    """Raised when a match roster file fails schema or domain validation."""


def validate_roster(roster: MatchRoster) -> None:
    """Validate structural integrity, unique IDs, jersey numbers, and timeline events."""
    if not roster.match_id.strip():
        raise RosterValidationError("Roster match_id must be non-empty.")
    if roster.domain not in VALID_DOMAINS:
        raise RosterValidationError(
            f"Invalid roster domain '{roster.domain}'. Expected one of {VALID_DOMAINS}."
        )
    if roster.verification_status not in VALID_VERIFICATION:
        raise RosterValidationError(
            f"Invalid verification_status '{roster.verification_status}'. "
            f"Expected one of {VALID_VERIFICATION}."
        )
    if roster.is_template and roster.verification_status == "verified":
        raise RosterValidationError(
            "Template roster cannot be marked as verification_status='verified'."
        )

    team_ids: set[str] = set()
    sides_seen: set[str] = set()
    for team in roster.teams:
        if team.team_id in team_ids:
            raise RosterValidationError(f"Duplicate team_id '{team.team_id}'.")
        if team.side not in VALID_SIDES:
            raise RosterValidationError(
                f"Team '{team.team_id}' has invalid side '{team.side}'. Expected {VALID_SIDES}."
            )
        if team.side in sides_seen:
            raise RosterValidationError(f"Duplicate team side '{team.side}'.")
        team_ids.add(team.team_id)
        sides_seen.add(team.side)

    player_ids: set[str] = set()
    global_ids: set[str] = set()
    team_jerseys: set[tuple[str, int]] = set()
    for player in roster.players:
        if player.team_id not in team_ids:
            raise RosterValidationError(
                f"Player '{player.roster_player_id}' references unknown team_id '{player.team_id}'."
            )
        if player.role not in VALID_ROLES:
            raise RosterValidationError(
                f"Player '{player.roster_player_id}' has invalid role '{player.role}'."
            )
        if not (1 <= player.jersey_number <= 99):
            raise RosterValidationError(
                f"Player '{player.roster_player_id}' jersey_number {player.jersey_number} "
                "must be between 1 and 99."
            )
        if player.roster_player_id in player_ids:
            raise RosterValidationError(
                f"Duplicate roster_player_id '{player.roster_player_id}'."
            )
        if player.global_player_id in global_ids:
            raise RosterValidationError(
                f"Duplicate global_player_id '{player.global_player_id}'."
            )
        key = (player.team_id, player.jersey_number)
        if key in team_jerseys:
            raise RosterValidationError(
                f"Duplicate jersey number #{player.jersey_number} on team '{player.team_id}'."
            )
        player_ids.add(player.roster_player_id)
        global_ids.add(player.global_player_id)
        team_jerseys.add(key)

    for ev in roster.timeline_events:
        if ev.event_type not in VALID_EVENTS:
            raise RosterValidationError(
                f"Invalid timeline event_type '{ev.event_type}'. Expected {VALID_EVENTS}."
            )
        if ev.roster_player_id not in player_ids:
            raise RosterValidationError(
                f"Timeline event references unknown roster_player_id '{ev.roster_player_id}'."
            )
        if ev.frame_index < 0:
            raise RosterValidationError("Timeline event frame_index must be >= 0.")


def load_roster(
    roster_path: str | Path,
    require_verified: bool = False,
) -> MatchRoster:
    """Load and validate a match roster JSON file.

    When `require_verified=True`, rejects unverified template rosters so placeholder
    data is never silently treated as official ground truth.
    """
    path = Path(roster_path)
    if not path.exists():
        raise RosterValidationError(f"Roster file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    teams = [
        TeamEntry(
            team_id=str(t["team_id"]),
            name=str(t["name"]),
            side=str(t["side"]),
            primary_kit_color_hex=t.get("primary_kit_color_hex"),
            gk_kit_color_hex=t.get("gk_kit_color_hex"),
        )
        for t in raw.get("teams", [])
    ]
    players = [
        PlayerEntry(
            roster_player_id=str(p["roster_player_id"]),
            global_player_id=str(p.get("global_player_id", p["roster_player_id"])),
            full_name=str(p["full_name"]),
            jersey_number=int(p["jersey_number"]),
            team_id=str(p["team_id"]),
            role=str(p.get("role", "outfield")),
            is_starter=bool(p.get("is_starter", True)),
        )
        for p in raw.get("players", [])
    ]
    events = [
        RosterTimelineEvent(
            event_type=str(e["event_type"]),
            roster_player_id=str(e["roster_player_id"]),
            frame_index=int(e["frame_index"]),
            timestamp_sec=float(e["timestamp_sec"]) if e.get("timestamp_sec") is not None else None,
            notes=str(e.get("notes", "")),
        )
        for e in raw.get("timeline_events", [])
    ]

    roster = MatchRoster(
        match_id=str(raw["match_id"]),
        domain=str(raw["domain"]),
        is_template=bool(raw.get("is_template", False)),
        verification_status=str(raw.get("verification_status", "unverified_template")),
        teams=teams,
        players=players,
        timeline_events=events,
        notes=str(raw.get("notes", "")),
    )
    validate_roster(roster)

    if require_verified and (roster.is_template or roster.verification_status != "verified"):
        raise RosterValidationError(
            f"Roster '{roster.match_id}' is an unverified template; "
            "cannot be used as verified ground truth."
        )
    return roster


def get_on_pitch_player_ids(roster: MatchRoster, frame_index: int) -> set[str]:
    """Return roster_player_ids eligible to be on pitch at `frame_index`."""
    on_pitch: set[str] = {p.roster_player_id for p in roster.players if p.is_starter}
    applicable = sorted(
        (ev for ev in roster.timeline_events if ev.frame_index <= frame_index),
        key=lambda e: (e.frame_index, e.event_type),
    )
    for ev in applicable:
        if ev.event_type in {"start", "sub_in"}:
            on_pitch.add(ev.roster_player_id)
        elif ev.event_type in {"sub_out", "red_card"}:
            on_pitch.discard(ev.roster_player_id)
    return on_pitch
