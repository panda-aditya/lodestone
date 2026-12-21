"""The trial registry: an append-only record of every configuration ever tried (D-027).

Each trial is one JSON line in ``registry/trials.jsonl``, committed to the repository.
A trial is recorded *before* its result is used: in a report, a README figure or a
decision about what to try next. Lines are hash-chained (:mod:`lodestone.chain`), so
editing, deleting or reordering a past line makes the registry refuse to load, and CI
checks that every push only appends (``python -m lodestone.check_registry``).

A mistake is corrected by appending a trial that names the one it corrects and keeps its
configuration; the old line stays. Running a configuration again is refused unless the
rerun says why, so a rerun can never quietly replace a result.

The format is Praxis's (github.com/panda-aditya/praxis, MIT).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lodestone import chain

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = REPO_ROOT / "registry" / "trials.jsonl"


class RegistryError(chain.ChainError):
    pass


def config_hash(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(chain.canonical(config).encode()).hexdigest()[:16]


def code_version(repo: Path = REPO_ROOT) -> str:
    """The commit the code ran at, with ``-dirty`` if the working tree had changes.

    ``LODESTONE_GIT_DIR`` names the git directory explicitly, for a checkout whose
    ``.git`` pointer git cannot follow, such as a Windows worktree read from WSL2. It
    applies to this repository only, never to another one passed as `repo`.
    """
    git = ["git"]
    git_dir = os.environ.get("LODESTONE_GIT_DIR")
    if git_dir and repo.resolve() == REPO_ROOT.resolve():
        git += [
            f"--git-dir={git_dir}",
            f"--work-tree={repo}",
            "-c",
            "core.filemode=false",
            "-c",
            "core.autocrlf=true",
        ]
    sha = subprocess.run(
        [*git, "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        # The registry's own file is left out: a run that records several trials
        # would otherwise mark every one after the first as dirty (D-068).
        [
            *git,
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            ".",
            ":(exclude)registry/trials.jsonl",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def to_iso(ts: datetime) -> str:
    """ISO 8601 in UTC to the second; text comparison orders these correctly."""
    if ts.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return ts.astimezone(UTC).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class Trial:
    seq: int
    recorded_at: str
    name: str
    config: dict[str, Any]
    config_hash: str
    metrics: dict[str, float]
    code_version: str
    corrects: int | None
    note: str
    prev_hash: str
    hash: str


class Registry:
    def __init__(self, path: Path | None = None):
        self.path = path or REGISTRY_PATH
        self.trials: list[Trial] = [Trial(**row) for row in chain.read(self.path, RegistryError)]

    def _reload(self) -> None:
        self.trials = Registry(self.path).trials  # raises if the file was tampered with

    def record(
        self,
        name: str,
        config: Mapping[str, Any],
        metrics: Mapping[str, float],
        code_version: str = "",
        corrects: int | None = None,
        note: str = "",
        now: datetime | None = None,
    ) -> Trial:
        """Append one trial, holding the lock while the file is re-read and written."""
        with chain.locked(self.path, error=RegistryError):
            self._reload()
            return self._append(name, config, metrics, code_version, corrects, note, now)

    def record_run(
        self,
        name: str,
        config: Mapping[str, Any],
        metrics: Mapping[str, float],
        code_version: str = "",
        correcting: str | None = None,
        now: datetime | None = None,
    ) -> Trial:
        """A new trial for a new configuration; for one already tried, a correction of
        the trial standing for it, which must give its reason in `correcting`."""
        with chain.locked(self.path, error=RegistryError):
            self._reload()
            before = self.latest_for(config)
            if before is not None and not correcting:
                raise RegistryError(
                    f"{name}: this configuration is already trial {before.seq}; a rerun is "
                    "recorded as a correction, with the reason for it"
                )
            corrects = None if before is None else before.seq
            return self._append(
                name, config, metrics, code_version, corrects, correcting or "", now
            )

    def _append(
        self,
        name: str,
        config: Mapping[str, Any],
        metrics: Mapping[str, float],
        code_version: str,
        corrects: int | None,
        note: str,
        now: datetime | None,
    ) -> Trial:
        if corrects is not None:
            if not 1 <= corrects <= len(self.trials):
                raise RegistryError(f"trial {corrects} does not exist")
            if self.trials[corrects - 1].config_hash != config_hash(config):
                raise RegistryError(
                    "a correction must keep the configuration of the trial it corrects; "
                    "a new configuration is a new trial"
                )
        body = {
            "seq": len(self.trials) + 1,
            "recorded_at": to_iso(now or datetime.now(UTC)),
            "name": name,
            "config": json.loads(chain.canonical(config)),
            "config_hash": config_hash(config),
            "metrics": {k: float(v) for k, v in sorted(metrics.items())},
            "code_version": code_version,
            "corrects": corrects,
            "note": note,
            "prev_hash": self.trials[-1].hash if self.trials else chain.GENESIS,
        }
        trial = Trial(**chain.append(self.path, body))
        self.trials.append(trial)
        return trial

    def current(self) -> list[Trial]:
        """Trials as they stand: a corrected trial is replaced by its latest correction."""
        replaced = {t.corrects for t in self.trials if t.corrects is not None}
        return [t for t in self.trials if t.seq not in replaced]

    def latest_for(self, config: Mapping[str, Any]) -> Trial | None:
        h = config_hash(config)
        found = [t for t in self.current() if t.config_hash == h]
        return found[-1] if found else None

    def distinct_configs(self) -> int:
        """Every configuration ever tried; a correction does not un-try one."""
        return len({t.config_hash for t in self.trials})
