"""getenv sources configure.sh once per (config, directory, script, environment)."""

import os

import pytest

from py_alf import simulation
from py_alf.simulation import getenv


@pytest.fixture
def alf_dir(tmp_path, monkeypatch):
    """A directory whose configure.sh counts its runs and exports its argument."""
    monkeypatch.setattr(simulation, "_CONFIGURED_ENV", {})
    (tmp_path / "configure.sh").write_text('echo x >> calls; export FOO="$1"\n')
    return tmp_path


def _runs(alf_dir):
    return (alf_dir / "calls").read_text().count("x")


def test_repeat_calls_source_once_and_return_copies(alf_dir):
    first = getenv("A", alf_dir)
    first["MUTATED"] = "1"
    second = getenv("A", alf_dir)
    assert second["FOO"] == "A"
    assert "MUTATED" not in second
    assert _runs(alf_dir) == 1


def test_config_environment_or_script_change_reruns(alf_dir, monkeypatch):
    getenv("A", alf_dir)
    getenv("B", alf_dir)
    monkeypatch.setenv("ALF_PROBE_KEY", "1")
    getenv("B", alf_dir)
    script = alf_dir / "configure.sh"
    st = os.stat(script)
    os.utime(script, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    getenv("B", alf_dir)
    assert _runs(alf_dir) == 4
