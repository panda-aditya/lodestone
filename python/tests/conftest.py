"""Fixtures shared by every test."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def no_inherited_git_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeps the tests' throwaway repositories from reaching a real one.

    With GIT_DIR or GIT_WORK_TREE set, `git init` and `git config` act on the repository
    those name whatever the current directory is, so a test would write its own settings
    into it.
    """
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
