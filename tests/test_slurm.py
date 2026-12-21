"""Tests for SLURM job state, timeout detection and logs in py_alf.slurm."""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from py_alf import slurm
from py_alf.slurm import _sanitise_nodelist, is_timeout, job_log, queued_arrays


@pytest.fixture(autouse=True)
def _clear_status_caches():
    """Keep the module-level status caches from leaking between tests."""
    from py_alf import slurm

    slurm._terminal_status_cache.clear()
    slurm._submitit_timeout_cache.clear()
    yield


# --- job_log ---


def test_job_log_names_submitits_stdout_in_a_flat_folder(tmp_path):
    assert job_log("42_0", tmp_path) == tmp_path / "42_0_0_log.out"
    assert job_log("42_0", tmp_path, stream="err") == tmp_path / "42_0_0_log.err"


def test_job_log_fills_in_an_array_folder_template(tmp_path):
    """One folder per array: %A is the array id, shared by all its tasks."""
    template = tmp_path / "jobs" / "L8" / "%A"
    assert job_log("4811203_7", template) == (
        tmp_path / "jobs" / "L8" / "4811203" / "4811203_7_0_log.out"
    )


def test_is_timeout_reads_the_log_through_the_template(tmp_path):
    folder = tmp_path / "jobs" / "L8" / "77"
    folder.mkdir(parents=True)
    (folder / "77_1_0_log.out").write_text("... this job is timed-out ...")
    assert is_timeout("77_1", tmp_path / "jobs" / "L8" / "%A")


# --- job_states parent-ID queries ---


def _mock_subprocess(stdout: str):
    result = MagicMock()
    result.stdout = stdout
    result.returncode = 0
    return patch("py_alf.slurm.subprocess.run", return_value=result)


def test_get_slurm_status_bulk_queries_parent_id_for_array_tasks():
    """squeue is called with the array parent ID, not individual task IDs."""
    from py_alf.slurm import job_states

    squeue_output = (
        "99000 99000_0 COMPLETED 01:00:00 node01\n"
        "99000 99000_1 RUNNING   00:30:00 node02\n"
    )
    with _mock_subprocess(squeue_output) as mock_run:
        result = job_states(["99000_0", "99000_1"])

    first_cmd = mock_run.call_args_list[0][0][0]
    j_arg = first_cmd[first_cmd.index("-j") + 1]
    queried = j_arg.split(",")
    assert "99000" in queried
    assert "99000_0" not in queried
    assert "99000_1" not in queried

    assert result["99000_0"]["status"] == "COMPLETED"
    assert result["99000_1"]["status"] == "RUNNING"


def test_get_slurm_status_bulk_non_array_job_passed_through():
    """Non-array job IDs are forwarded to squeue unchanged."""
    from py_alf.slurm import job_states

    squeue_output = "77777 77777 PENDING 0:00 (Priority)\n"
    with _mock_subprocess(squeue_output) as mock_run:
        job_states(["77777"])

    first_cmd = mock_run.call_args_list[0][0][0]
    j_arg = first_cmd[first_cmd.index("-j") + 1]
    assert "77777" in j_arg.split(",")


def test_sacct_fallback_filters_by_job_id():
    """The sacct fallback asks for specific jobs, never the whole day's history."""
    from py_alf.slurm import _job_states_sacct

    sacct_output = "88000_0|COMPLETED|01:00:00|node01\n"
    with _mock_subprocess(sacct_output) as mock_run:
        _job_states_sacct(["88000_0"])

    cmd = mock_run.call_args_list[0][0][0]
    assert cmd[0] == "sacct"
    assert "-j" in cmd, "sacct must be filtered by job id"
    assert "88000" in cmd[cmd.index("-j") + 1].split(",")


def test_sacct_fallback_ignores_substep_rows():
    """sacct's .batch/.extern sub-steps must not leak into the status map."""
    from py_alf.slurm import _job_states_sacct

    sacct_output = (
        "88001 COMPLETED 01:00:00 node01\n"
        "88001.batch FAILED 01:00:00 node01\n"
        "88001.extern COMPLETED 01:00:00 node01\n"
    )
    with _mock_subprocess(sacct_output):
        result = _job_states_sacct(["88001"])

    assert set(result) == {"88001"}
    assert result["88001"]["status"] == "COMPLETED"


def test_terminal_status_is_cached_and_not_requeried():
    """A finished job is served from cache, sparing SLURM a query per refresh."""
    from py_alf.slurm import job_states

    squeue_output = "99100 99100 RUNNING 00:30:00 node07\n"
    with _mock_subprocess(squeue_output):
        first = job_states(["99100"])
    assert first["99100"]["status"] == "RUNNING"

    # Still RUNNING → not cached, so the next refresh must query again.
    with _mock_subprocess(squeue_output) as mock_run:
        job_states(["99100"])
    assert mock_run.call_count > 0

    # Now it completes; squeue no longer lists it and sacct reports the state.
    with _mock_subprocess("99100 COMPLETED 01:00:00 node07\n"):
        done = job_states(["99100"])
    assert done["99100"]["status"] == "COMPLETED"

    # Terminal states are immutable — no further subprocess calls.
    with _mock_subprocess("") as mock_run:
        cached = job_states(["99100"])
    assert mock_run.call_count == 0
    assert cached["99100"]["status"] == "COMPLETED"


def test_terminal_cache_still_queries_unfinished_jobs():
    """A mixed session queries only the jobs that can still change."""
    from py_alf.slurm import job_states

    with _mock_subprocess("99200 COMPLETED 01:00:00 node01\n"):
        job_states(["99200"])

    squeue_output = "99201 99201 RUNNING 00:10:00 node02\n"
    with _mock_subprocess(squeue_output) as mock_run:
        result = job_states(["99200", "99201"])

    queried = mock_run.call_args_list[0][0][0]
    j_arg = queried[queried.index("-j") + 1].split(",")
    assert j_arg == ["99201"], "cached terminal job must be excluded from the query"
    assert result["99200"]["status"] == "COMPLETED"
    assert result["99201"]["status"] == "RUNNING"


def _results(*answers):
    """``subprocess.run`` answering each call in turn with ``(returncode, stdout)``."""
    return patch(
        "py_alf.slurm.subprocess.run",
        side_effect=[
            MagicMock(returncode=rc, stdout=out, stderr="error") for rc, out in answers
        ],
    )


def test_a_failed_squeue_falls_back_to_sacct():
    """squeue exits non-zero for ids the controller forgot; sacct answers."""
    from py_alf.slurm import job_states

    sacct = "99300_0 COMPLETED 01:00:00 node01\n99300_1 RUNNING 00:10:00 node02\n"
    with _results((1, ""), (0, sacct)) as run:
        result = job_states(["99300_0", "99300_1"])

    assert run.call_args_list[1][0][0][0] == "sacct"
    assert result["99300_0"]["status"] == "COMPLETED"
    assert result["99300_1"]["status"] == "RUNNING"


def test_failed_squeue_and_sacct_leave_the_state_unknown_and_uncached():
    """Neither answered, so the job may be live: ERROR, and asked again next time."""
    from py_alf.slurm import job_states

    with _results((1, ""), (1, "")):
        result = job_states(["99400"])
    assert result["99400"]["status"] == "ERROR"

    with _results((1, ""), (0, "99400 COMPLETED 01:00:00 node01\n")) as run:
        assert job_states(["99400"])["99400"]["status"] == "COMPLETED"
    assert run.call_count == 2


def test_a_failed_sacct_after_squeue_marks_only_the_jobs_it_was_asked_for():
    from py_alf.slurm import job_states

    with _results((0, "99500 99500 RUNNING 00:10:00 node01\n"), (1, "")):
        result = job_states(["99500", "99501"])

    assert result["99500"]["status"] == "RUNNING"
    assert result["99501"]["status"] == "ERROR"


def test_a_job_sacct_does_not_list_is_unknown():
    """An answer without the job (aged out of accounting) is no error."""
    from py_alf.slurm import job_states

    with _results((0, ""), (0, "")):
        assert job_states(["99600"])["99600"]["status"] == "UNKNOWN"


# --- is_timeout ---


def test_submitit_timeout_detected_from_log(tmp_path):
    from py_alf.slurm import is_timeout

    (tmp_path / "77_0_log.out").write_text("... this job is timed-out ...")
    assert is_timeout("77", tmp_path) is True


def test_submitit_missing_log_is_not_cached(tmp_path):
    """A log that lags the job's state change must not pin "not timed out"."""
    from py_alf.slurm import is_timeout

    assert is_timeout("78", tmp_path) is False

    # The log lands on a later refresh; the timeout must now be reported.
    (tmp_path / "78_0_log.out").write_text("... this job is timed-out ...")
    assert is_timeout("78", tmp_path) is True


def test_submitit_present_log_is_cached(tmp_path):
    """Once read, the log is not read again -- its verdict cannot change."""
    from py_alf.slurm import is_timeout

    log = tmp_path / "79_0_log.out"
    log.write_text("nothing interesting")
    assert is_timeout("79", tmp_path) is False

    with patch.object(Path, "read_text", side_effect=AssertionError("re-read")):
        assert is_timeout("79", tmp_path) is False


# --- _sanitise_nodelist ---


def test_sanitise_nodelist_returns_real_node():
    assert _sanitise_nodelist("compute01") == "compute01"
    assert _sanitise_nodelist("node[001-004]") == "node[001-004]"


def test_sanitise_nodelist_rejects_pending_reason():
    assert _sanitise_nodelist("(Priority)") is None
    assert _sanitise_nodelist("(Resources)") is None
    assert _sanitise_nodelist("(None)") is None


def test_sanitise_nodelist_rejects_sacct_none_literal():
    assert _sanitise_nodelist("None") is None
    assert _sanitise_nodelist("N/A") is None
    assert _sanitise_nodelist("none") is None


def test_sanitise_nodelist_rejects_empty_and_none():
    assert _sanitise_nodelist("") is None
    assert _sanitise_nodelist(None) is None


# --- queued_arrays ---


def test_queued_arrays_reads_squeue_array_ids():
    result = MagicMock(stdout="4811203\n4811203\n77\n\n")
    with patch("py_alf.slurm.subprocess.run", return_value=result) as run:
        assert queued_arrays() == {"4811203", "77"}
    assert run.call_args.kwargs["check"] is True


def test_queued_arrays_raises_when_squeue_fails():
    """An unanswered query must never read as an empty queue."""
    failure = subprocess.CalledProcessError(1, "squeue")
    with (
        patch("py_alf.slurm.subprocess.run", side_effect=failure),
        pytest.raises(subprocess.CalledProcessError),
    ):
        queued_arrays()


# --- queued_tasks: array elements, not arrays --------------------------------


@pytest.mark.parametrize(
    ("job_id", "count"),
    [
        ("123", 1),
        ("123_4", 1),
        ("123_[0-2999]", 3000),
        ("123_[0-2999%128]", 3000),
        ("123_[7]", 1),
        ("123_[0-9,12,20-28:2%4]", 16),
        ("123_[oddity]", 1),
    ],
)
def test_task_count_reads_pending_array_ranges(job_id, count):
    assert slurm.task_count(job_id) == count


def test_queued_tasks_sums_running_elements_and_pending_ranges():
    done = MagicMock(stdout="77\n123_4\n123_5\n123_[6-2999%128]\n\n")
    with patch("py_alf.slurm.subprocess.run", return_value=done) as run:
        assert slurm.queued_tasks() == 1 + 2 + 2994
    assert "-r" in run.call_args.args[0]


def test_queued_tasks_raises_when_squeue_fails():
    failure = subprocess.CalledProcessError(1, "squeue")
    with (
        patch("py_alf.slurm.subprocess.run", side_effect=failure),
        pytest.raises(subprocess.CalledProcessError),
    ):
        slurm.queued_tasks()
