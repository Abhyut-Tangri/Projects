import pytest

from autopsy.core.db import connect
from autopsy.core.schema import Source
from autopsy.ingest.raw_store import RawStore


def test_save_load_idempotent_and_verified(tmp_path) -> None:
    con = connect()
    store = RawStore(tmp_path, con)
    a = store.save(Source.ESPN, "http://x/1", b'{"a":1}', source_game_id="1")
    b = store.save(Source.ESPN, "http://x/1", b'{"a":1}', source_game_id="1")
    assert a.payload_id == b.payload_id
    assert con.execute("SELECT count(*) FROM raw_payloads").fetchone() == (1,)
    assert store.load(a.payload_id) == b'{"a":1}'
    (tmp_path / a.path).write_bytes(b"tampered")
    with pytest.raises(ValueError):
        store.load(a.payload_id)
