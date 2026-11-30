import hashlib

import pytest

from src.research import restore_candidate as restore


def test_object_restore_checks_payload_and_keeps_cache_intact(tmp_path,monkeypatch):
    monkeypatch.setattr(restore,'ROOT',tmp_path)
    data=b'[]'
    oid=hashlib.md5(data).hexdigest()+'.dir'
    cached=tmp_path/'.dvc/cache/files/md5'/oid[:2]/oid[2:]
    cached.parent.mkdir(parents=True)
    cached.write_bytes(data)
    output=tmp_path/'index'
    restore.fetch(oid,output,'local')
    assert output.read_bytes()==data and not output.samefile(cached)
    cached.write_bytes(b'invalid')
    with pytest.raises(ValueError,match='checksum'):
        restore.fetch(oid,output,'local')
    with pytest.raises(ValueError,match='object id'):
        restore.fetch('../escape',output,'local')
