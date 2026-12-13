"""Offline tests for the Colab controller. No GPU, CLI credentials or billable requests."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"pipeline"))
import colab_batch as batch
import colab_field as field


def test_cap_and_restart():
    assert field.LIMIT < field.CAP == 35
    assert field.remaining(50, 50, 0, 2.73, 60) == field.MAX_SECONDS-60
    assert field.remaining(50, 18, 0, 2.73, 30) == 0
    assert field.remaining(50, 50, 31, 2.73, 3600) < 0
    for rate in (0, -1, float("nan"), 9):
        with pytest.raises(RuntimeError):
            field.remaining(50, 50, 0, rate, 1)
    compile(field.SETUP, "setup", "exec")


def test_failure_shutdown(tmp_path, monkeypatch):
    monkeypatch.setattr(field, "WORK", tmp_path)
    monkeypatch.setattr(field, "LEDGER", tmp_path/"meter.json")
    monkeypatch.setattr(field.time, "sleep", lambda _: None)
    seq = iter([(50, 2.73, 1), (50, 0, 0)])
    monkeypatch.setattr(field.colab_pilot, "usage", lambda cli: next(seq))
    session = field.Session("fake", "L4", dict(initial=50, accrued=0.))
    commands = []
    def command(*args, **kwargs):
        commands.append(args[0])
        if args[0] == "upload":
            raise RuntimeError("No upload")
    monkeypatch.setattr(session, "command", command)
    monkeypatch.setattr(field.subprocess, "run", lambda args, **kw: commands.append(args[1]))
    with pytest.raises(RuntimeError, match="No upload"):
        session.run(["wfi01"], tmp_path/"test.tar")
    assert commands == ["new", "exec", "upload", "stop"]
    assert field.read(field.LEDGER)["running"] is None


def test_checkpoint_integrity(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(field, "REPORTS", tmp_path)
    monkeypatch.setattr(field.subprocess, "run", lambda *a, **kw: None)
    p = tmp_path/"transfer"
    p.write_bytes((ROOT/"results/run3/wfi02.json").read_bytes())
    gate = field.read(ROOT/"results/wfi07_cuda.json")
    digest = field.fingerprint(p)
    assert field.READY.findall(f"REPORT wfi02 {digest} 1.2\n") == [("wfi02", digest)]
    with pytest.raises(ValueError, match="hash"):
        field.accept("wfi02", p, "0"*64, gate)
    with pytest.raises(ValueError, match="this session"):
        field.accept("wfi02", p, digest, dict(gate, seconds=0))
    assert not (tmp_path/"wfi02.json").exists()
    field.accept("wfi02", p, digest, gate)
    assert field.read(tmp_path/"summary.json")["detectors"] == ["wfi02"]


def test_overlap_order(tmp_path, monkeypatch):
    run = batch.run3
    events = []
    monkeypatch.setenv("BLINK_WORKERS", "6")
    monkeypatch.setattr(run, "REPORTS", tmp_path)
    monkeypatch.setattr(run, "disk_check", lambda n: None)
    monkeypatch.setattr(run.run3_search, "gate", lambda: events.append("gate"))
    monkeypatch.setattr(run, "prepare_search", lambda d, _: events.append(d+" ready"))
    monkeypatch.setattr(run, "stage", lambda d, *args: events.append(d+" later"))
    monkeypatch.setattr(run.run3_search, "run", lambda d, p: events.append(d+" search"))
    monkeypatch.setattr(run, "follow", lambda d, *args: events.append(d+" follow"))
    def finish(d, retain, checked):
        assert checked and not retain
        events.append(d+" saved")
        (tmp_path/f"{d}.json").write_text("{}")
    monkeypatch.setattr(run, "finish", finish)
    batch.batch(["wfi01", "wfi03"])
    assert events[0] == "gate"
    for d in ("wfi01", "wfi03"):
        assert events.index(d+" ready") < events.index(d+" search") < events.index(d+" follow")
        assert events.index(d+" later") < events.index(d+" follow") < events.index(d+" saved")
        assert events.count(d+" follow") == 4
    assert events.index("wfi01 saved") < events.index("wfi03 search")


def test_sleep_and_broken_stream(tmp_path, monkeypatch):
    monkeypatch.setattr(field, "WORK", tmp_path)
    session = field.Session("fake", "L4", dict(initial=50, accrued=0.))
    session.wall_start -= 1200
    assert 1200 <= session.elapsed() < 1210
    accepted = []
    monkeypatch.setattr(session, "measure", lambda: None)
    monkeypatch.setattr(session, "download", lambda name: name)
    def fetch(*args, **kwargs):
        if "wfi12" in args[3]:
            Path(args[-1]).write_text("a"*64)
        else:
            raise field.subprocess.CalledProcessError(1, "download")
    monkeypatch.setattr(session, "command", fetch)
    monkeypatch.setattr(field, "accept", lambda *args: accepted.append(args))
    pending = {"wfi13", "wfi12", "wfi14"}
    session.recover_finished(pending)
    assert accepted == [("wfi12", "results/run3/wfi12.json", "a"*64, None)]
    assert pending == {"wfi13", "wfi14"}
