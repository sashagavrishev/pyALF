"""Launch, status and reconcile for a grid of chains; see :mod:`py_alf.campaign`."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .._io import existing, map_io
from ..alf_source import ALF_source
from ..bins import read_bin_counts
from ..cluster_submission import ClusterSubmitter
from ..simulation import Simulation
from ..slurm import (
    ACTIVE_STATES,
    cancel,
    is_timeout,
    job_log,
    job_states,
    queued_arrays,
    queued_tasks,
)
from .chain import Chain
from .ledger import DEFAULT_COUNTING_OBS, Ledger
from .packing import pack
from .policy import SegmentPolicy
from .worker import (
    SegmentPlan,
    measured_hours_per_bin,
    measured_hours_per_bin_many,
    run_pack,
    run_segment,
)

# Progress hook for a long scan: ``(n_settled, phase)``.
ProgressFn = Callable[[int, str], None]

# Folder under ``jobs_dir`` for pack arrays, and their job-name suffix.
PACK_FOLDER = "packs"

# Hours per bin for a chain with neither a measurement nor a cost model; it only
# sizes that chain's first segment.
DEFAULT_HOURS_PER_BIN = 1.0


@dataclass
class ChainStatus:
    """Plain data describing one chain's progress."""

    chain_id: str
    sim_dir: str
    # The launcher's grid coordinates, carried through unread.
    point: dict[str, Any]
    bins: int
    target_bins: int
    segments: int
    active_job: str | None
    last_state: str | None
    timed_out: bool
    verdict: str  # done | active | resumable | suspect | unstarted
    # False when SLURM gave no answer for one of the chain's segments: it may be
    # live whatever ``active_job`` and ``verdict`` say.
    scheduler_answered: bool = True

    @property
    def complete(self) -> bool:
        return self.bins >= self.target_bins


@dataclass
class Campaign:
    """A named grid of chains, its target, and the policy that paces it.

    ``submitter`` is used as given, so the memory request, partition limits and
    executor are the caller's to decide; only the per-array job name and
    requeue budget are set here.
    """

    name: str
    chains: list[Chain]
    target_bins: int
    submitter: ClusterSubmitter
    ledger_path: Path
    policy: SegmentPolicy = field(default_factory=SegmentPolicy)
    job_name_prefix: str | None = None
    # The observable whose bins count as progress, and the hours-per-bin
    # estimate for a chain that has not measured itself yet.
    counting_obs: str = DEFAULT_COUNTING_OBS
    cost_model: Callable[[dict], float] | None = None
    # Sort key, from a chain's parameters, of the order a pack runs its chains
    # in; None keeps the packer's order, longest first.
    pack_order: Callable[[dict], Any] | None = None
    # Provenance labels recorded in the ledger; nothing is resolved from them.
    experiment: str = ""
    env_name: str = ""
    # Each array's submitit files go to ``jobs_dir/<array_key>/<array id>/``;
    # None leaves them in the submitter's own ``submit_dir``.
    jobs_dir: Path | None = None
    # Chain ids the last launch left unsubmitted under its ``max_queued`` cap.
    deferred: list[str] = field(default_factory=list, init=False, repr=False)

    # --- construction -------------------------------------------------------

    @classmethod
    def from_ledger(
        cls,
        ledger_path: str | Path,
        submitter: ClusterSubmitter,
        *,
        alf_src: ALF_source | None = None,
        machine: str = "GNU",
        cost_model: Callable[[dict], float] | None = None,
        **kwargs,
    ) -> Campaign:
        """Reopen a campaign from its ledger alone.

        The ledger stores each chain's parameters, seeds and ``sim_dir``, which
        is enough to rebuild the ``Simulation`` objects -- so ``status`` and
        ``reconcile`` work from a cron job or a fresh shell without replaying the
        launcher's command line. ``sim_root`` is recovered from the recorded
        ``sim_dir`` so the rebuilt chain resolves to the very same directory.

        ``machine`` and ``alf_src`` say where to find the binary those rebuilt
        simulations would run.
        """
        ledger = Ledger.load(ledger_path)
        alf_src = alf_src if alf_src is not None else ALF_source()
        chains = []
        for cid, record in ledger.chains.items():
            sim = Simulation(
                alf_src,
                record["ham_name"],
                dict(record["params"]),
                mc_seed=record["mc_seed"],
                machine=machine,
                sim_root=str(Path(record["sim_dir"]).parent),
                hdf5=True,
            )
            chains.append(
                Chain(
                    chain_id=cid,
                    sim=sim,
                    target_bins=record["target_bins"],
                    point=record["point"],
                    array_key=record["array_key"],
                )
            )
        return cls(
            name=ledger.name,
            chains=chains,
            target_bins=ledger.target_bins,
            submitter=submitter,
            ledger_path=Path(ledger_path),
            policy=SegmentPolicy(**ledger.data.get("policy", {})),
            counting_obs=ledger.counting_obs,
            cost_model=cost_model,
            experiment=ledger.data.get("experiment", ""),
            env_name=ledger.data.get("env", ""),
            **kwargs,
        )

    def groups(self) -> dict[str, list[Chain]]:
        """Chains bundled into SLURM arrays.

        One array per ``array_key`` -- by convention one parameter point, whose
        chains share a cost and therefore a wall-time request, since submitit
        applies a single set of SLURM parameters to a whole array.
        """
        out: dict[str, list[Chain]] = {}
        for chain in self.chains:
            out.setdefault(chain.array_key, []).append(chain)
        return out

    # --- estimation ---------------------------------------------------------

    def hours_per_bin_for(
        self, chain: Chain, measured_by_dir: dict[str, float | None] | None = None
    ) -> float:
        """Best hours-per-bin estimate for ``chain``.

        Measurement from the chain's own history wins; failing that the
        injected cost model, and only then a flat guess. ``measured_by_dir``
        holds measurements already read, by sim_dir.
        """
        if measured_by_dir is None:
            measured = measured_hours_per_bin(chain.sim_dir)
        else:
            measured = measured_by_dir.get(str(chain.sim_dir))
        if measured:
            return measured
        if self.cost_model is None:
            return DEFAULT_HOURS_PER_BIN
        return self.cost_model(chain.sim.sim_dict)

    # --- launching ----------------------------------------------------------

    def launch(
        self,
        segments: int | None = None,
        dry_run: bool = False,
        verbose: bool = True,
        known_bins: dict[str, int] | None = None,
        max_queued: int | None = None,
        queued: int | None = None,
    ) -> Ledger:
        """Queue the campaign: one SLURM array per group of chains.

        ``segments`` is the number of *attempts* a task may make: the first run
        plus the requeues submitit is allowed to perform. Chains that are
        already complete, or that still have an active job, are left alone -- so
        relaunching a campaign tops up only what needs it. ``known_bins`` holds counts
        already resolved by :meth:`status`, by chain id; other chains are read.

        ``max_queued`` caps the tasks (array elements) the user may hold in SLURM:
        whole arrays are submitted, long chains then the longest packs first,
        while ``queued`` (default: counted from ``squeue``) plus the new tasks
        stays within it. The rest are recorded unsubmitted and listed in
        :attr:`deferred`; the next launch or :meth:`reconcile` submits them.

        Raises ``RuntimeError`` if SLURM does not answer for a chain's jobs, or
        holds an array under ``jobs_dir`` that the ledger never recorded.
        """
        if not self.chains:
            raise SystemExit("Campaign has no chains; check the parameter grid.")
        ledger = Ledger.load_or_new(
            self.ledger_path,
            name=self.name,
            target_bins=self.target_bins,
            policy=vars(self.policy),
            counting_obs=self.counting_obs,
            experiment=self.experiment,
            env_name=self.env_name,
        )
        self._refuse_unrecorded_arrays(ledger, dry_run)
        ledger.upsert_chains(self.chains)
        room = self._queue_room(max_queued, queued)
        self.deferred = []
        deferred_tasks = 0
        active = self._active_chain_ids(ledger)
        active |= self._unrecorded_active(
            ledger, [c for c in self.chains if c.chain_id not in active]
        )

        rules = self.submitter.partition_rules or {}
        budget = self.policy.pack_budget(rules)
        solo: dict[str, list[tuple[Chain, int, float]]] = {}
        small: list[tuple[Chain, int, float]] = []
        runnable_by_key: dict[str, list[tuple[Chain, int]]] = {}
        for key, chains in self.groups().items():
            idle = [c for c in chains if c.chain_id not in active]
            runnable = self._runnable(idle, known_bins or {}, ledger)
            if not runnable:
                if verbose:
                    print(f"[{key or self.name}] nothing to submit.")
                continue
            runnable_by_key[key] = runnable
        # One batch over the whole grid: chains with no sim_dir yet cost nothing.
        measured = measured_hours_per_bin_many(
            [
                str(c.sim_dir)
                for runnable in runnable_by_key.values()
                for c, _ in runnable
            ]
        )
        for key, runnable in runnable_by_key.items():
            for chain, bins in runnable:
                hpb = self.hours_per_bin_for(chain, measured)
                hours = self.policy.chain_hours(self.target_bins - bins, hpb)
                if hours < budget:
                    small.append((chain, bins, hpb))
                else:
                    solo.setdefault(key, []).append((chain, bins, hpb))

        for key, plans in solo.items():
            # One array shares one wall-time request, so the array asks for the
            # neediest chain's budget; every worker then trims its own CPU_MAX
            # down from that ceiling.
            ceiling = max(
                self.policy.cpu_max(self.target_bins - bins, hpb, rules)
                for _, bins, hpb in plans
            )
            attempts = segments or max(
                self.policy.segments_needed(self.target_bins - bins, hpb, rules)
                for _, bins, hpb in plans
            )
            if len(plans) > room:
                self.deferred += [chain.chain_id for chain, _, _ in plans]
                deferred_tasks += len(plans)
                continue
            room -= len(plans)

            if verbose or dry_run:
                print(
                    f"[{key or self.name}] {len(plans)} chain(s), "
                    f"{attempts} attempt(s), CPU_MAX ceiling {ceiling:.2f} h"
                )
            if dry_run:
                for chain, bins, hpb in plans:
                    print(
                        f"    {chain.chain_id} {Path(chain.sim_dir).name} "
                        f"bins={bins}/{self.target_bins} hpb={hpb * 60:.2f} min"
                    )
                continue

            self._submit_array(key, plans, ceiling, attempts, rules, ledger, verbose)

        if small:
            left = self._launch_packs(
                small, segments, rules, ledger, dry_run, verbose, room
            )
            self.deferred += [chain.chain_id for p in left for chain, _, _ in p]
            deferred_tasks += len(left)

        if self.deferred and (verbose or dry_run):
            print(
                f"Deferred by the queue cap of {max_queued:,} tasks: "
                f"{len(self.deferred):,} chain(s) in {deferred_tasks:,} task(s); "
                "the next launch or reconcile submits them"
            )
        if not dry_run:
            ledger.save()
            if verbose:
                print(f"Ledger: {ledger.path}")
        return ledger

    def _queue_room(self, max_queued: int | None, queued: int | None) -> float:
        """Tasks a launch may still add under ``max_queued``; unbounded without one."""
        if max_queued is None:
            return math.inf
        if queued is None:
            queued = queued_tasks() if self.submitter.executor == "slurm" else 0
        return max_queued - queued

    def _refuse_unrecorded_arrays(self, ledger: Ledger, dry_run: bool) -> None:
        """Raise if SLURM holds an array with a job folder that no segment names.

        submitit creates an array's folder as soon as ``sbatch`` returns, before
        ``jobid.txt`` or the ledger record, so such an array was submitted by an
        interrupted launch, and its chains cannot be told apart from idle ones.
        A dry run that cannot reach squeue skips the check.
        """
        if self.jobs_dir is None or self.submitter.executor != "slurm":
            return
        recorded = {
            j.split("_")[0]
            for record in ledger.chains.values()
            for j in _segment_jobs(record)
        }
        folders = {folder.name for folder in self._array_folders()} - recorded
        if not folders:
            return
        try:
            queued = self._queued_arrays()
        except RuntimeError:
            if dry_run:
                return
            raise
        if unrecorded := sorted(folders & queued):
            raise RuntimeError(
                f"array(s) {', '.join(unrecorded)} under {self.jobs_dir} are queued "
                "but not in the ledger: an interrupted launch submitted them. Let "
                "them end or cancel them before launching again."
            )

    def _live_jobs(self, records: dict[str, dict[str, Any]]) -> set[str]:
        """Segment job ids SLURM still holds, from one bulk query."""
        jobs = [j for record in records.values() for j in _segment_jobs(record)]
        if self.submitter.executor != "slurm" or not jobs:
            return set()
        states = job_states(jobs)
        if any((states.get(j) or {}).get("status") == "ERROR" for j in jobs):
            raise RuntimeError(
                "SLURM did not answer, so it is unknown which jobs are live"
            )
        return {j for j in jobs if (states.get(j) or {}).get("status") in ACTIVE_STATES}

    def _active_chain_ids(self, ledger: Ledger) -> set[str]:
        """This campaign's chains with a segment SLURM still holds."""
        records = {c.chain_id: ledger.chains[c.chain_id] for c in self.chains}
        live = self._live_jobs(records)
        return {
            cid for cid, record in records.items() if live & set(_segment_jobs(record))
        }

    def _unrecorded_active(self, ledger: Ledger, chains: list[Chain]) -> set[str]:
        """Chains whose ``jobid.txt`` names a live job the ledger never recorded.

        An interrupted launch can submit an array and stop before saving the
        ledger; submitting those chains again would run two ALF processes in one
        directory. The job found is recorded, so later scans see it.
        """
        if self.submitter.executor != "slurm" or not chains:
            return set()
        # A chain with no sim_dir has no jobid.txt; skip it without a stat each.
        present = existing([str(c.sim_dir) for c in chains])
        chains = [c for c in chains if str(c.sim_dir) in present]

        def _read(chain: Chain) -> tuple[str, str | None]:
            try:
                text = (Path(chain.sim_dir) / "jobid.txt").read_text().strip()
            except OSError:
                return chain.chain_id, None
            return chain.chain_id, text or None

        found = {
            cid: jid
            for cid, jid in map_io(_read, chains)
            if jid and jid not in _segment_jobs(ledger.chains[cid])
        }
        if not found:
            return set()
        states = job_states(sorted(set(found.values())))
        if any((states.get(j) or {}).get("status") == "ERROR" for j in found.values()):
            raise RuntimeError(
                "SLURM did not answer, so it is unknown which jobs are live"
            )
        live = {
            cid
            for cid, jid in found.items()
            if (states.get(jid) or {}).get("status") in ACTIVE_STATES
        }
        for cid in live:
            ledger.add_segment(cid, {"job_id": found[cid], "recovered": True})
        return live

    def _launch_packs(
        self,
        plans: list[tuple[Chain, int, float]],
        segments: int | None,
        rules: dict,
        ledger: Ledger,
        dry_run: bool,
        verbose: bool,
        room: float = math.inf,
    ) -> list[list[tuple[Chain, int, float]]]:
        """Submit chains shorter than the pack budget as packs, one task each.

        Packs are sorted by length and cut into arrays of ``max_array_tasks``,
        each asking for its longest pack, so similar packs share a request.
        At most ``room`` packs are submitted, longest first; the rest are returned.
        A pack runs its chains in ``pack_order``, if one is set.
        """
        policy = self.policy
        sized = [
            (
                chain.chain_id,
                (chain, bins, hpb),
                policy.chain_hours(self.target_bins - bins, hpb)
                + policy.pack_overhead_hours,
            )
            for chain, bins, hpb in plans
        ]
        hours_of = {key: hours for key, _, hours in sized}
        packs = pack(sized, policy.pack_budget(rules))
        if self.pack_order is not None:
            order = self.pack_order
            for p in packs:
                p.sort(key=lambda plan: (order(plan[0].sim.sim_dict), plan[0].chain_id))
        packs.sort(key=lambda p: -sum(hours_of[c.chain_id] for c, _, _ in p))
        attempts = segments or policy.max_segments
        start = 0
        while start < len(packs) and room >= 1:
            size = int(min(policy.max_array_tasks, len(packs) - start, room))
            chunk = packs[start : start + size]
            start += size
            room -= size
            longest = max(sum(hours_of[c.chain_id] for c, _, _ in p) for p in chunk)
            hours = min(max(policy.min_hours, longest), policy.max_hours(rules))
            if verbose or dry_run:
                print(
                    f"[{PACK_FOLDER}] {len(chunk)} pack(s) of "
                    f"{sum(len(p) for p in chunk)} chain(s), "
                    f"{attempts} attempt(s), {hours:.2f} h each",
                    flush=True,
                )
            if dry_run:
                continue
            self._submit_packs(chunk, hours, attempts, rules, ledger, verbose)
        return packs[start:]

    def _submit_packs(
        self,
        packs: list[list[tuple[Chain, int, float]]],
        hours: float,
        attempts: int,
        rules: dict,
        ledger: Ledger,
        verbose: bool,
    ) -> None:
        for p in packs:
            for chain, _, hpb in p:
                chain.sim.sim_dict = {**chain.sim.sim_dict, "CPU_MAX": float(hours)}
                chain.sim.segment_plan = SegmentPlan(
                    target_bins=self.target_bins,
                    hours_per_bin=hpb,
                    partition_rules=rules,
                    policy=self.policy,
                    chain_id=chain.chain_id,
                    cpu_max_ceiling=float(hours),
                    counting_obs=self.counting_obs,
                )
        if verbose:
            print(f"    staging {sum(len(p) for p in packs):,} chain(s)", flush=True)
        job_name = self._job_name(PACK_FOLDER)
        jobs = self.submitter.submit_packs(
            [[c.sim for c, _, _ in p] for p in packs],
            hours,
            runner=run_pack,
            job_properties={} if job_name is None else {"name": job_name},
            submit_dir=None
            if self.jobs_dir is None
            else self.jobs_dir / PACK_FOLDER / "%A",
            max_requeues=max(1, attempts),
        )
        array = jobs[0].job_id.split("_")[0]
        for p, job in zip(packs, jobs, strict=True):
            for chain, _, _ in p:
                ledger.add_segment(
                    chain.chain_id,
                    {
                        "job_id": job.job_id,
                        "cpu_max_planned": float(hours),
                        "jobs_subdir": f"{PACK_FOLDER}/{array}",
                    },
                )
        if verbose:
            print(f"    array {array}; saving the ledger", flush=True)
        # Saved per array, as _submit_array does.
        ledger.save()

    def _runnable(
        self, chains: list[Chain], known: dict[str, int], ledger: Ledger | None = None
    ) -> list[tuple[Chain, int]]:
        """Idle chains short of the target, each with the bin count that decided it.

        The count is returned rather than recomputed by the caller: sizing the
        array's budget needs the same number, and re-reading the whole grid to
        get it would double the launch's filesystem cost. Counts the ledger
        settles, as :meth:`_resolve_bins` takes them for an idle chain, are not
        read, and a chain with no sim_dir has 0 bins without opening anything.
        """
        counts = dict(known)
        if ledger is not None:
            for c in chains:
                if c.chain_id in counts or c.chain_id not in ledger.chains:
                    continue
                settled = _settled_bins(ledger.chains[c.chain_id], ledger.target_bins)
                if settled is not None:
                    counts[c.chain_id] = settled
        unread = [c for c in chains if c.chain_id not in counts]
        present = existing([str(c.sim_dir) for c in unread])
        on_disk = [c for c in unread if str(c.sim_dir) in present]
        read = read_bin_counts(
            [os.path.join(c.sim_dir, "data.h5") for c in on_disk], self.counting_obs
        )
        counts.update(dict.fromkeys((c.chain_id for c in unread), 0))
        counts.update(zip((c.chain_id for c in on_disk), read, strict=True))
        bins = [counts[c.chain_id] for c in chains]
        return [
            (c, b) for c, b in zip(chains, bins, strict=True) if b < self.target_bins
        ]

    def _submit_array(
        self,
        key: str,
        plans: list[tuple[Chain, int, float]],
        ceiling: float,
        attempts: int,
        rules: dict,
        ledger: Ledger,
        verbose: bool,
    ) -> None:
        # submitit's requeue budget counts timed-out requeues only; a
        # preemption requeue does not use it up.
        job_properties: dict[str, Any] = {}
        job_name = self._job_name(key)
        if job_name is not None:
            job_properties["name"] = job_name
        chains = [c for c, _, _ in plans]

        for chain, _, hpb in plans:
            chain.sim.sim_dict = {**chain.sim.sim_dict, "CPU_MAX": float(ceiling)}
            chain.sim.segment_plan = SegmentPlan(
                target_bins=self.target_bins,
                hours_per_bin=hpb,
                partition_rules=rules,
                policy=self.policy,
                chain_id=chain.chain_id,
                cpu_max_ceiling=float(ceiling),
                counting_obs=self.counting_obs,
            )

        jobs = self.submitter.submit(
            sims=[c.sim for c in chains],
            job_properties=job_properties,
            max_requeues=max(1, attempts),
            submit_dir=None if self.jobs_dir is None else self.jobs_dir / key / "%A",
            runner=run_segment,
            prep=False,
            # launch has already left out every chain with an active job, so a
            # leftover RUNNING is debris from an interrupted attempt.
            skip_active=False,
            stale_running="remove",
        )
        if not jobs:
            return

        # Pair each chain with its job through the jobid.txt ``submit`` wrote
        # into the chain's own directory.
        submitted = {job.job_id for job in jobs}
        for chain in chains:
            jobid_file = Path(chain.sim_dir) / "jobid.txt"
            job_id = jobid_file.read_text().strip() if jobid_file.exists() else None
            if job_id not in submitted:
                continue
            ledger.add_segment(
                chain.chain_id,
                {
                    "job_id": job_id,
                    "cpu_max_planned": float(ceiling),
                },
            )
        # Saved per array: a later array failing must not leave this one
        # live but unrecorded, where a relaunch would submit it again.
        ledger.save()
        if verbose:
            print(f"    array {jobs[0].job_id.split('_')[0]}")

    def job_folder(self, array_key: str, job_id: str) -> Path:
        """Folder holding submitit's files for *job_id*, from array *array_key*."""
        if self.jobs_dir is None:
            return Path(self.submitter.submit_dir)
        return self.jobs_dir / array_key / job_id.split("_")[0]

    def segment_folder(self, record: dict[str, Any], job_id: str) -> Path:
        """Folder holding *job_id*'s files for the chain *record*.

        A pack's segment names its folder; older segments sit under the chain's
        ``array_key``.
        """
        if self.jobs_dir is not None:
            for s in record.get("segments", []):
                if s.get("job_id") == job_id and s.get("jobs_subdir"):
                    return self.jobs_dir / s["jobs_subdir"]
        return self.job_folder(record.get("array_key", ""), job_id)

    def _job_name(self, key: str) -> str | None:
        if self.job_name_prefix is None:
            return None
        return f"{self.job_name_prefix}_{key}" if key else self.job_name_prefix

    # --- inspection ---------------------------------------------------------

    def _resolve_bins(
        self,
        ledger: Ledger,
        states: dict[str, dict[str, str | None]],
        deep: bool = False,
        on_progress: ProgressFn | None = None,
    ) -> dict[str, int]:
        """Every chain's bin count, from the ledger where it is settled, else from disk.

        A chain the ledger records at its target is finished, and an idle chain
        holds the ``bins_after`` its last segment reported, since nothing has
        written to it since. Live chains, and idle ones whose worker died before
        reporting, are read as one batch. ``deep`` reads every chain, for when
        the data may have changed underneath the ledger.
        """
        known: dict[str, int] = {}
        needs_read: list[str] = []

        for chain_id, record in ledger.chains.items():
            target = record.get("target_bins", ledger.target_bins)
            cached = record.get("bins")
            if not deep and isinstance(cached, int) and cached >= target:
                known[chain_id] = cached
                continue
            if not deep and not _has_active_job(record, states):
                reported = _bins_reported_by_worker(record)
                if reported is not None:
                    known[chain_id] = reported
                    continue
            needs_read.append(chain_id)

        # Settled from the ledger, so reported in one step.
        if on_progress is not None:
            on_progress(len(known), "cached")

        if needs_read:
            counts = read_bin_counts(
                [
                    str(Path(ledger.chains[cid]["sim_dir"]) / "data.h5")
                    for cid in needs_read
                ],
                self.counting_obs,
                on_progress=(
                    None if on_progress is None else lambda n: on_progress(n, "reading")
                ),
            )
            known.update(zip(needs_read, counts, strict=True))

        return known

    def status(
        self,
        ledger: Ledger | None = None,
        deep: bool = False,
        persist: bool = True,
        on_progress: ProgressFn | None = None,
        strict: bool = False,
    ) -> list[ChainStatus]:
        """Per-chain progress and a verdict, judged by bins rather than job state.

        ``deep`` reads every ``data.h5`` instead of trusting the ledger's
        counts. ``persist`` writes the counts back to the ledger.
        ``on_progress(n, phase)`` reports each chain exactly once, as it is
        settled.

        A chain whose job states SLURM did not answer for has
        ``scheduler_answered`` False and may be live under any verdict.
        ``strict`` raises ``RuntimeError`` instead, before anything is saved, for
        a caller about to act on which chains are idle.
        """
        ledger = ledger or Ledger.load(self.ledger_path)
        if on_progress is not None:
            # Names the scan of segment records, which settles no chain itself.
            on_progress(0, "scanning")
        absorbed = ledger.absorb_segment_records(skip_finished=not deep)

        all_jobs = [
            s["job_id"]
            for record in ledger.chains.values()
            for s in record.get("segments", [])
            if s.get("job_id")
        ]
        if on_progress is not None and all_jobs:
            on_progress(0, "slurm")
        states = job_states(all_jobs) if all_jobs else {}
        unanswered = (
            {j for j in all_jobs if _unanswered(j, states)}
            if self.submitter.executor == "slurm"
            else set()
        )
        if strict and unanswered:
            raise RuntimeError(
                f"SLURM did not answer for {len(unanswered)} job(s), so it is "
                "unknown which chains are live"
            )
        bins_by_id = self._resolve_bins(
            ledger, states, deep=deep, on_progress=on_progress
        )
        moved = ledger.record_bins(bins_by_id)
        if persist and (moved or absorbed):
            ledger.save()

        def _chain_status(item: tuple[str, dict]) -> ChainStatus:
            chain_id, record = item
            bins = bins_by_id.get(chain_id, 0)
            segments = record.get("segments", [])
            active = next(
                (
                    s["job_id"]
                    for s in segments
                    if (states.get(s.get("job_id")) or {}).get("status")
                    in ACTIVE_STATES
                ),
                None,
            )
            last_state = None
            timed_out = False
            if segments and segments[-1].get("job_id"):
                jid = segments[-1]["job_id"]
                last_state = (states.get(jid) or {}).get("status")
                if last_state in {"FAILED", "COMPLETED"}:
                    folder = self.segment_folder(record, jid)
                    timed_out = is_timeout(jid, folder, status=last_state)
                    if timed_out:
                        last_state = "TIMEOUT"

            if bins >= ledger.target_bins:
                verdict = "done"
            elif active:
                verdict = "active"
            elif not segments or (bins == 0 and _all_cancelled(segments, states)):
                # A job cancelled before it ran is no sign of a crash.
                verdict = "unstarted"
            elif bins > 0:
                verdict = "resumable"
            else:
                verdict = "suspect"

            return ChainStatus(
                chain_id=chain_id,
                sim_dir=record["sim_dir"],
                point=record["point"],
                bins=bins,
                target_bins=ledger.target_bins,
                segments=len(segments),
                active_job=active,
                last_state=last_state,
                timed_out=timed_out,
                verdict=verdict,
                scheduler_answered=not unanswered.intersection(_segment_jobs(record)),
            )

        # What is left per chain is at most one submitit log read, an
        # independent filesystem probe, so they share the I/O pool.
        return map_io(_chain_status, list(ledger.chains.items()))

    # --- repair -------------------------------------------------------------

    def reconcile(
        self,
        submit: bool = True,
        force: bool = False,
        segments: int | None = None,
        verbose: bool = True,
        max_queued: int | None = None,
        queued: int | None = None,
    ) -> list[ChainStatus]:
        """Resubmit chains that neither ``CPU_MAX`` nor a requeue carried home.

        Covers a chain that was cancelled, lost its node, or ran out of requeue
        budget. ``suspect`` chains, short and holding no bins at all, are only
        resubmitted with ``force``: they are more likely crashing than slow.
        ``max_queued`` and ``queued`` cap the submission as in :meth:`launch`,
        which this tops up; :attr:`deferred` lists what still waits.
        """
        ledger = Ledger.load(self.ledger_path)
        # status() absorbs the worker records and saves the ledger itself; strict,
        # as a chain SLURM did not answer for could be live.
        statuses = self.status(ledger, strict=True)

        wanted = {"resumable", "unstarted"} | ({"suspect"} if force else set())
        needy = {s.chain_id for s in statuses if s.verdict in wanted}
        suspects = [s for s in statuses if s.verdict == "suspect"]
        self.deferred = []

        if verbose:
            counts: dict[str, int] = {}
            for s in statuses:
                counts[s.verdict] = counts.get(s.verdict, 0) + 1
            print("  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
            for s in suspects:
                print(
                    f"  suspect {s.chain_id} {Path(s.sim_dir).name}: 0 bins after "
                    f"{s.segments} segment(s), last state {s.last_state}"
                    + ("" if force else " -- not resubmitted (use --force)")
                )

        if not submit or not needy:
            return statuses

        subset = replace(self, chains=[c for c in self.chains if c.chain_id in needy])
        subset.launch(
            segments=segments,
            verbose=verbose,
            known_bins={s.chain_id: s.bins for s in statuses},
            max_queued=max_queued,
            queued=queued,
        )
        self.deferred = subset.deferred
        return statuses

    # --- housekeeping -------------------------------------------------------

    def log_path(
        self, chain_id: str, stream: str = "out", ledger: Ledger | None = None
    ) -> Path | None:
        """submitit's log of the chain's latest segment; None before its first.

        Pass ``ledger`` when looking up many chains, so it is loaded once.
        """
        record = (ledger or Ledger.load(self.ledger_path)).chains[chain_id]
        jobs = _segment_jobs(record)
        if not jobs:
            return None
        return job_log(jobs[-1], self.segment_folder(record, jobs[-1]), stream)

    def _queued_arrays(self) -> set[str]:
        """This user's array ids SLURM still holds; raises if squeue fails."""
        if self.submitter.executor != "slurm":
            return set()
        try:
            return queued_arrays()
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                f"squeue failed, so no job can be ruled out: {exc}"
            ) from exc

    def _array_folders(self) -> list[Path]:
        if self.jobs_dir is None or not self.jobs_dir.is_dir():
            return []
        return sorted(p for p in self.jobs_dir.glob("*/*") if p.is_dir())

    def cancel(self, dry_run: bool = False) -> list[str]:
        """Cancel every array of this campaign SLURM still holds; return their ids.

        Arrays are known from the ledger and from the job folders, so one the
        ledger never recorded is cancelled too.
        """
        chains = Ledger.load(self.ledger_path).chains
        ours = {
            j.split("_")[0] for record in chains.values() for j in _segment_jobs(record)
        }
        ours |= {folder.name for folder in self._array_folders()}
        arrays = sorted(self._queued_arrays() & ours)
        if arrays and not dry_run:
            cancel(arrays)
        return arrays

    def prune(self, dry_run: bool = False) -> list[Path]:
        """Delete job files nothing reads any more; return what goes.

        An array folder no chain's latest segment points to goes entirely. One
        that is still pointed to keeps its log, which timeout detection reads,
        and loses submitit's pickles. A folder whose array SLURM still holds is
        left alone, recorded in the ledger or not.
        """
        folders = self._array_folders()
        if not folders:
            return []
        queued = self._queued_arrays()
        latest = {
            self.segment_folder(record, jobs[-1])
            for record in Ledger.load(self.ledger_path).chains.values()
            if (jobs := _segment_jobs(record))
        }

        removed: list[Path] = []
        for folder in folders:
            if folder.name in queued:
                continue
            if folder not in latest:
                removed.append(folder)
                if not dry_run:
                    shutil.rmtree(folder)
                continue
            for pickle in sorted(folder.glob("*.pkl")):
                removed.append(pickle)
                if not dry_run:
                    pickle.unlink()
        return removed


def _segment_jobs(record: dict[str, Any]) -> list[str]:
    """Job ids of a chain's segments, oldest first."""
    return [s["job_id"] for s in record.get("segments", []) if s.get("job_id")]


def _unanswered(job_id: str, states: dict[str, dict]) -> bool:
    """True if SLURM gave no answer for *job_id*, which could then be live."""
    return (states.get(job_id) or {}).get("status") == "ERROR"


def _all_cancelled(segments: list[dict[str, Any]], states: dict[str, dict]) -> bool:
    """True if every segment was cancelled and none reached its worker's record."""
    return all(
        (states.get(s.get("job_id")) or {}).get("status") == "CANCELLED"
        and "bins_after" not in s
        for s in segments
    )


def _has_active_job(record: dict[str, Any], states: dict[str, dict]) -> bool:
    """True if any of this chain's segments is still queued or running."""
    return any(
        (states.get(s.get("job_id")) or {}).get("status") in ACTIVE_STATES
        for s in record.get("segments", [])
    )


def _bins_reported_by_worker(record: dict[str, Any]) -> int | None:
    """Highest ``bins_after`` this chain's workers recorded, or None if none did.

    For an idle chain this is what stands on disk. The maximum, because a
    requeued attempt that crashed early can record fewer bins than an earlier one.
    """
    reported = [
        s["bins_after"]
        for s in record.get("segments", [])
        if isinstance(s.get("bins_after"), int)
    ]
    return max(reported) if reported else None


def _settled_bins(record: dict[str, Any], target_bins: int) -> int | None:
    """An idle chain's bin count from the ledger alone, or None if it must be read.

    The same trust :meth:`Campaign._resolve_bins` places in the ledger without
    ``deep``: a cached count at the target, else what the last worker reported.
    """
    cached = record.get("bins")
    if isinstance(cached, int) and cached >= record.get("target_bins", target_bins):
        return cached
    return _bins_reported_by_worker(record)
