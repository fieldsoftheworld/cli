import pytest

rasterio = pytest.importorskip("rasterio")

import numpy as np

from ftw_cli import cog


def test_write_makes_a_cog_with_overviews_tags_and_descriptions(tmp_path):
    out = tmp_path / "scores.tif"
    data = np.random.default_rng(0).integers(0, 255, (2, 1100, 1300), dtype=np.uint8)
    profile = {
        "crs": "EPSG:32615",
        "transform": rasterio.transform.from_origin(400_000, 4_650_000, 10, 10),
        "width": 1300,
        "height": 1100,
    }

    cog.write(out, data, profile, tags={"FTW_MODEL": "m"}, descriptions=("a", "b"))

    with rasterio.open(out) as ds:
        assert ds.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
        assert ds.overviews(1)
        assert ds.block_shapes[0] == (512, 512)
        assert ds.tags()["FTW_MODEL"] == "m"
        assert ds.descriptions == ("a", "b")
        assert (ds.read() == data).all()
    # Portolan (PTL-DAT-009/010) needs statistics inside the file, not in a .aux.xml.
    with rasterio.Env(GDAL_PAM_ENABLED="NO"), rasterio.open(out) as ds:
        for band in (1, 2):
            stats = ds.tags(band)
            assert float(stats["STATISTICS_MAXIMUM"]) == data[band - 1].max()
            assert "STATISTICS_STDDEV" in stats and "STATISTICS_VALID_PERCENT" in stats
    assert list(tmp_path.iterdir()) == [out]  # the temporary GeoTIFF is gone


def test_a_failed_write_keeps_the_earlier_file(tmp_path, monkeypatch):
    out = tmp_path / "scores.tif"
    data = np.zeros((1, 64, 64), dtype=np.uint8)
    profile = {
        "crs": "EPSG:32615",
        "transform": rasterio.transform.from_origin(400_000, 4_650_000, 10, 10),
        "width": 64,
        "height": 64,
    }
    cog.write(out, data, profile)
    before = out.read_bytes()

    def broken_copy(src, dst, **options):
        dst.write_bytes(b"II*\x00partial")
        raise OSError("disk full")

    monkeypatch.setattr("rasterio.shutil.copy", broken_copy)
    with pytest.raises(OSError, match="disk full"):
        cog.write(out, data + 1, profile)
    assert out.read_bytes() == before
    assert list(tmp_path.iterdir()) == [out]
