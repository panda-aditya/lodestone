"""Check that the trial registry only ever grows.

Usage: python -m lodestone.check_registry [--against REV]

Loads ``registry/trials.jsonl`` (which verifies its hash chain) and, when ``--against``
names a git revision that has it, checks that the current file keeps that revision's
file unchanged as its prefix. CI runs it against the commit before the push, or the
base of a pull request.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from lodestone.chain import extends
from lodestone.registry import REPO_ROOT, Registry

REL = "registry/trials.jsonl"


def old_text(rev: str, repo: Path = REPO_ROOT, rel: str = REL) -> str | None:
    """The file at `rev`, or None when there is no baseline (no revision, the all-zero
    revision of a new branch, or a revision without the file). A revision that is given
    but cannot be found is an error, not a missing baseline."""
    if not rev or set(rev) == {"0"}:
        return None
    found = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    if found.returncode != 0:
        raise SystemExit(f"cannot find revision {rev} to compare {rel} against")
    done = subprocess.run(
        ["git", "show", f"{rev}:{rel}"], cwd=repo, capture_output=True, check=False
    )
    return done.stdout.decode("utf-8") if done.returncode == 0 else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lodestone.check_registry")
    ap.add_argument("--against", default="")
    args = ap.parse_args(argv)
    path = REPO_ROOT / REL
    reg = Registry(path)  # raises on a broken chain
    new = path.read_text(encoding="utf-8") if path.exists() else ""
    old = old_text(args.against)
    if old is not None and not extends(old, new):
        raise SystemExit(f"{REL} was changed or truncated since {args.against}: append only")
    print(f"{REL}: {len(reg.trials)} trials, {reg.distinct_configs()} configurations, ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
