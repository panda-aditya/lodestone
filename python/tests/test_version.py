"""The version is written in three places; this keeps them from drifting apart."""

import re
import tomllib
from pathlib import Path

import lodestone

ROOT = Path(__file__).resolve().parents[2]


def test_python_and_pyproject_versions_match() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == lodestone.__version__


def test_python_and_cmake_versions_match() -> None:
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    match = re.search(r"project\(lodestone VERSION (\S+)", cmake)
    assert match is not None
    assert match.group(1) == lodestone.__version__
