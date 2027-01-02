"""The SDK gets into a folder that already holds the programs the installer has put there (GitHub issue 1)."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from kononect.studio import sdk_bootstrap_script

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform != "win32" or shutil.which("git") is None, reason="needs Windows PowerShell and git")


def _git(*a: str, cwd: Path) -> str:
    who = ("-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "init.defaultBranch=main")
    return subprocess.run(["git", *who, *a], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def origin(tmp_path: Path) -> str:
    """A small repository named like the real one. Its `install.ps1` writes down how it was called."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "install.ps1").write_text("Set-Content -Path (Join-Path $PSScriptRoot 'ran.txt') -Value ($args -join ' ')\n")
    (work / "README.md").write_text("first\n")
    _git("init", "-q", "-b", "main", cwd=work)
    _git("add", ".", cwd=work)
    _git("commit", "-q", "-m", "first", cwd=work)
    _git("clone", "-q", "--bare", str(work), str(tmp_path / "kononect.git"), cwd=tmp_path)
    return (tmp_path / "kononect").as_posix()


def _run(target: Path, url: str) -> subprocess.CompletedProcess[str]:
    script = sdk_bootstrap_script(target, "-NonInteractive -SkipModels", url)
    return subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script], capture_output=True, text=True, timeout=60, env=dict(os.environ))


def test_folder_with_programs_in_it(tmp_path: Path, origin: str) -> None:
    target = tmp_path / "It's my Kononect"
    (target / "tools").mkdir(parents=True)
    (target / "tools" / "Studio.exe").write_text("program")
    r = _run(target, origin)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (target / "ran.txt").read_text().split() == ["-NonInteractive", "-SkipModels"]
    assert (target / "tools" / "Studio.exe").read_text() == "program"

    # an update later on
    work = tmp_path / "work"
    (work / "README.md").write_text("second\n")
    _git("commit", "-q", "-am", "second", cwd=work)
    _git("push", "-q", origin + ".git", "main", cwd=work)
    r = _run(target, origin)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (target / "README.md").read_text() == "second\n"


def test_installation_that_broke_off_is_completed(tmp_path: Path, origin: str) -> None:
    target = tmp_path / "Kononect"
    target.mkdir()
    (target / "README.md").write_text("half a file")
    _git("init", "-q", cwd=target)
    r = _run(target, origin)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (target / "README.md").read_text() == "first\n"


def test_another_project_is_left_alone(tmp_path: Path, origin: str) -> None:
    target = tmp_path / "other"
    target.mkdir()
    (target / "README.md").write_text("mine")
    _git("init", "-q", cwd=target)
    _git("remote", "add", "origin", "https://example.invalid/me/other.git", cwd=target)
    r = _run(target, origin)
    assert r.returncode != 0 and "another project" in r.stdout + r.stderr
    assert (target / "README.md").read_text() == "mine" and not (target / "install.ps1").exists()


def test_installer_does_not_clone() -> None:
    cs = "".join((ROOT / "installer" / "KononectInstaller" / f).read_text(encoding="utf-8") for f in ("MainWindow.axaml.cs", "SdkFetcher.cs"))
    assert not re.search(r'"clone |\$"clone ', cs) and "SdkFetcher.FetchAsync" in cs
