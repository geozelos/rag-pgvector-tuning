"""Compare installed pgvector extension versions."""

from __future__ import annotations


def parse_version(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return (0,)
    parts: list[int] = []
    for piece in str(raw).split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            break
    return tuple(parts) if parts else (0,)


def version_at_least(installed: str | None, minimum: tuple[int, ...]) -> bool:
    return parse_version(installed) >= minimum