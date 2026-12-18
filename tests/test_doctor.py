import sys

from ftw_cli.cli import doctor


def test_checks_report_ok_missing_and_failed(monkeypatch):
    def missing() -> str:
        raise doctor.Missing("pip install 'ftw-cli[inference]'")

    def broken() -> str:
        raise KeyError("a bug, not a missing extra")

    monkeypatch.setattr(
        doctor, "CHECKS", {"fine": lambda: "1.0", "extra": missing, "bug": broken}
    )
    rows = {r["check"]: r for r in doctor.run()}
    assert rows["fine"] == {"check": "fine", "status": "ok", "detail": "1.0"}
    assert rows["extra"]["status"] == "missing"
    assert rows["bug"]["status"] == "failed"


def test_a_missing_extra_names_its_packages_and_install_command(monkeypatch):
    for package in ("rasterio", "exactextract"):
        monkeypatch.setitem(sys.modules, package, None)
    monkeypatch.setattr(doctor, "CHECKS", {"stats extra": doctor.stats})
    assert doctor.run() == [
        {
            "check": "stats extra",
            "status": "missing",
            "detail": "missing rasterio, exactextract: pip install 'ftw-cli[stats]'",
        }
    ]
