import pytest

from ftw_cli.files import replacing


def test_replacing_swaps_in_the_new_file(tmp_path):
    out = tmp_path / "out.txt"
    out.write_text("old")
    with replacing(out) as staged:
        assert staged.parent != tmp_path and staged.name == out.name
        staged.write_text("new")
    assert out.read_text() == "new"
    assert list(tmp_path.iterdir()) == [out]


def test_replacing_keeps_the_old_file_when_the_block_fails(tmp_path):
    out = tmp_path / "out.txt"
    out.write_text("old")
    with pytest.raises(RuntimeError, match="boom"), replacing(out) as staged:
        staged.write_text("partial")
        raise RuntimeError("boom")
    assert out.read_text() == "old"
    assert list(tmp_path.iterdir()) == [out]


def test_replacing_creates_a_missing_parent(tmp_path):
    out = tmp_path / "a" / "b" / "out.txt"
    with replacing(out) as staged:
        staged.write_text("new")
    assert out.read_text() == "new"
