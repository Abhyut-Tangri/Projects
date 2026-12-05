"""Content-addressed store for untouched payloads. Bytes are written once, never modified."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from autopsy.core.schema import RawPayload, Source


class RawStore:
    def __init__(self, root: Path, con: duckdb.DuckDBPyConnection) -> None:
        self.root = Path(root)
        self.con = con

    def save(
        self,
        source: Source,
        url: str,
        body: bytes,
        *,
        source_game_id: str | None = None,
        content_type: str | None = None,
        http_status: int | None = None,
        fetched_at: datetime | None = None,
    ) -> RawPayload:
        """Store bytes (idempotent by sha256) and index them. Returns the payload record."""
        payload_id = hashlib.sha256(body).hexdigest()
        rel = Path(source.value) / payload_id[:2] / payload_id
        dest = self.root / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(body)
            tmp.replace(dest)
        record = RawPayload(
            payload_id=payload_id,
            source=source,
            source_game_id=source_game_id,
            url=url,
            fetched_at=fetched_at or datetime.now(UTC).replace(tzinfo=None),
            byte_length=len(body),
            path=str(rel),
            content_type=content_type,
            http_status=http_status,
        )
        self.con.execute(
            "INSERT OR IGNORE INTO raw_payloads VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                record.payload_id,
                record.source.value,
                record.source_game_id,
                record.url,
                record.fetched_at,
                record.byte_length,
                record.path,
                record.content_type,
                record.http_status,
            ],
        )
        return record

    def load(self, payload_id: str) -> bytes:
        """Read bytes back and verify integrity against the id."""
        row = self.con.execute(
            "SELECT path FROM raw_payloads WHERE payload_id = ?", [payload_id]
        ).fetchone()
        if row is None:
            raise KeyError(payload_id)
        body = (self.root / row[0]).read_bytes()
        if hashlib.sha256(body).hexdigest() != payload_id:
            raise ValueError(f"raw payload {payload_id} is corrupted on disk")
        return body
