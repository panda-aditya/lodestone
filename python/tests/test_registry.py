import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from lodestone.chain import extends
from lodestone.check_registry import old_text
from lodestone.registry import Registry, RegistryError, code_version, config_hash

T0 = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
HNSW = {"index": "hnsw", "M": 16, "ef_construction": 200, "dataset": "sift-128-euclidean"}


def test_trials_chain_and_reload(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    reg = Registry(path)
    a = reg.record("hnsw", HNSW, {"recall_at_10": 0.95}, now=T0)
    b = reg.record("hnsw", {**HNSW, "M": 32}, {"recall_at_10": 0.97}, now=T0)
    assert (a.seq, b.seq) == (1, 2)
    assert b.prev_hash == a.hash
    again = Registry(path)
    assert [t.hash for t in again.trials] == [a.hash, b.hash]
    assert again.distinct_configs() == 2


def test_key_order_does_not_change_the_config_hash() -> None:
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_editing_a_past_line_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    reg = Registry(path)
    reg.record("hnsw", HNSW, {"recall_at_10": 0.95}, now=T0)
    reg.record("hnsw", {**HNSW, "M": 32}, {"recall_at_10": 0.97}, now=T0)
    lines = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["metrics"]["recall_at_10"] = 0.99
    lines[0] = json.dumps(row, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="hash"):
        Registry(path)


def test_deleting_a_middle_line_breaks_the_chain(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    reg = Registry(path)
    for m in (8, 16, 32):
        reg.record("hnsw", {**HNSW, "M": m}, {"recall_at_10": 0.9}, now=T0)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="chain broken"):
        Registry(path)


def test_a_rerun_is_a_correction_with_a_reason(tmp_path: Path) -> None:
    reg = Registry(tmp_path / "trials.jsonl")
    first = reg.record_run("hnsw", HNSW, {"recall_at_10": 0.95}, now=T0)
    with pytest.raises(RegistryError, match="already trial 1"):
        reg.record_run("hnsw", HNSW, {"recall_at_10": 0.96}, now=T0)
    fixed = reg.record_run(
        "hnsw", HNSW, {"recall_at_10": 0.96}, correcting="queries were not warmed up", now=T0
    )
    assert fixed.corrects == first.seq
    assert [t.seq for t in reg.current()] == [2]
    assert reg.distinct_configs() == 1


def test_a_correction_must_keep_the_configuration(tmp_path: Path) -> None:
    reg = Registry(tmp_path / "trials.jsonl")
    reg.record("hnsw", HNSW, {"recall_at_10": 0.95}, now=T0)
    with pytest.raises(RegistryError, match="keep the configuration"):
        reg.record("hnsw", {**HNSW, "M": 8}, {"recall_at_10": 0.9}, corrects=1, now=T0)
    with pytest.raises(RegistryError, match="does not exist"):
        reg.record("hnsw", HNSW, {"recall_at_10": 0.9}, corrects=5, now=T0)


def test_naive_timestamps_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timezone"):
        Registry(tmp_path / "trials.jsonl").record("x", {}, {}, now=datetime(2026, 1, 1))


def test_append_only_check(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    reg = Registry(path)
    reg.record("hnsw", HNSW, {"recall_at_10": 0.95}, now=T0)
    old = path.read_text(encoding="utf-8")
    reg.record("hnsw", {**HNSW, "M": 32}, {"recall_at_10": 0.97}, now=T0)
    new = path.read_text(encoding="utf-8")
    assert extends(old, new)
    assert not extends(new, old)  # the last trial dropped
    assert extends("", new)


def test_old_text_reads_a_committed_file_and_refuses_unknown_revisions(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tmp_path, capture_output=True, text=True, check=True
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (tmp_path / "registry").mkdir()
    (tmp_path / "registry" / "trials.jsonl").write_text("one\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    rev = git("rev-parse", "HEAD")
    assert old_text(rev, repo=tmp_path) == "one\n"
    assert old_text("", repo=tmp_path) is None
    assert old_text("0" * 40, repo=tmp_path) is None
    with pytest.raises(SystemExit, match="cannot find"):
        old_text("f" * 40, repo=tmp_path)
    assert code_version(tmp_path) == rev


def test_code_version_ignores_the_registry_but_not_other_changes(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tmp_path, capture_output=True, text=True, check=True
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (tmp_path / "registry").mkdir()
    (tmp_path / "registry" / "trials.jsonl").write_text("one\n", encoding="utf-8")
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    rev = git("rev-parse", "HEAD")
    # Appending a trial is what recording does; it must not make the next one dirty.
    (tmp_path / "registry" / "trials.jsonl").write_text("one\ntwo\n", encoding="utf-8")
    assert code_version(tmp_path) == rev
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert code_version(tmp_path) == rev + "-dirty"
