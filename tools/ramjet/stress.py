"""Benchmark ramjet's automatic test scheduling on a fixed mix of test files."""

import argparse
import json
import logging
import os
import statistics
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import as_completed, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import modal

from tools.ramjet import build, common, lineage, progress, run, sync, test, times
from tools.ramjet.logger import (
    bold,
    CONTINUED,
    detail_level,
    dim,
    log,
    magenta,
    VERBATIM,
)
from tools.ramjet.recipe import MAX_JOBS


FILES = (
    "test_binary_ufuncs",
    "test_maskedtensor",
    "test_stateless_rng",
    "test_sort_and_select",
    "test_shape_ops",
    "functorch/test_eager_transforms",
    "nn/test_load_state_dict",
    "nn/test_module_hooks",
)
# What gets a machine its build image, the builder's usage and its timing key ...
Prepare = Callable[[run.Resources], tuple[lineage.Build, build.Usage, str]]
# ... once every machine is checked for a snapshot, before any of them builds
Plan = Callable[[str, Path, Sequence[run.Resources]], Prepare]


@dataclass
class Trial:
    meter: progress.Meter
    history: times.History
    ci_seconds: dict[str, float]
    cancelled: threading.Event = field(default_factory=threading.Event)
    app: modal.App | None = None
    collected: dict[str, list[str]] = field(default_factory=dict)
    executions: int = 0
    retried: bool = False
    initial_plan: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    timings: test.RunTimes | None = None

    def finish(
        self,
        state: progress.Running,
        verdicts: dict[str, tuple[str, str]],
        report: dict[str, Any],
        sampled: int,
    ) -> None:
        expected = Counter(nid for ids in self.collected.values() for nid in ids)
        planned = Counter(nid for shard in state.shards for nid in shard.nodeids())
        missing = [name for name in FILES if not self.collected.get(name)]
        if missing:
            log.error("stress did not collect tests in %s", ", ".join(missing))
            return
        if expected != planned or planned != Counter(verdicts.keys()):
            log.error("stress test IDs changed between collection and execution")
            return
        if self.executions != len(verdicts):
            log.error(
                "stress expected %d test runs, got %d", len(verdicts), self.executions
            )
            return
        if self.retried:
            log.error("stress detected retried tests")
            return
        stats = []
        for ran in state.back:
            if isinstance(ran, Exception):
                continue
            number = ran["shard"]
            last = state.started.get(number)
            if last and last.container != ran["container"]:
                state.restarted.add(number)
            stats.append(
                {
                    "shard": number,
                    "pool": state.shards[number - 1].pool,
                    "tests": state.sizes[number - 1],
                    "container": ran["container"],
                    "seconds": ran["seconds"],
                    "cores": ran["cores"],
                }
            )
        outcomes = sorted((nid, outcome) for nid, (outcome, _) in verdicts.items())
        self.result = {
            "tests": len(verdicts),
            "outcome_digest": times.digest(json.dumps(outcomes)),
            "initial_plan": self.initial_plan,
            "shards": len(state.shards),
            "shard_stats": stats,
            "restarted_shards": sorted(state.restarted),
            "sampled": sampled,
            **report,
        }


def _resources(options: argparse.Namespace) -> list[run.Resources]:
    single = options.gpu or options.cpu or options.memory
    return [
        test.resources(gpu, options.cpu, options.memory)
        for gpu in ((options.gpu,) if single else (None, "L4"))
    ]


def _worker_sources() -> dict[Path, bytes]:
    # Modal mounts these from the worktree each time an app starts.
    package = Path(__file__).resolve().parent
    paths = [package.parent / "__init__.py", *package.rglob("*.py")]
    return {path: path.read_bytes() for path in paths}


@dataclass
class Machine:
    resources: run.Resources
    rate: Decimal
    image: lineage.Build
    build_key: str
    ci_seconds: dict[str, float]
    history: times.History = field(default_factory=times.History)
    trials: list[dict[str, Any]] = field(default_factory=list)
    active: Trial | None = None
    # Each trial's, from when it starts: one that has no row in trials was cut
    meters: list[progress.Meter] = field(default_factory=list)
    complete: bool = False

    def record(self, trial: Trial, code: int, cost: Decimal) -> bool:
        meter, bill = trial.meter, trial.meter.end()
        timings = trial.timings
        row: dict[str, Any] = {
            "phase": "warm" if self.trials else "cold",
            "exit_code": code,
            "seconds": round(meter.asked - meter.began, 3),
            "container_seconds": round(bill.seconds, 3),
            "cost_usd": float(cost) if bill.known else None,
            "cost_incomplete": bill.uncovered > 0,
            "seconds_by_phase": meter.spent,
            "timing_hits": timings.hits if timings else 0,
            **trial.result,
        }
        self.trials.append(row)
        if (
            code
            or not trial.result
            or row["flaky"]
            or row["restarted_shards"]
            or not timings
        ):
            log.error("stress needs a complete run without failures or retries")
            return False
        seen = {doing for doing, _ in meter.observed}
        if not (bill.seconds and {"collecting", "running"} <= seen):
            log.error("stress could not measure container usage in both phases")
            return False
        if not bill.known:
            said = "no cost for this %s run: Modal showed no container for some shards"
            log.warning(said, self.resources.gpu or "CPU")
        # A duplicate attempt or missing timestamp makes a duration unusable.
        counts = row["outcomes"]
        measured = sum(map(len, timings.observed.values()))
        if not counts["passed"] or measured != counts["passed"] + counts["skipped"]:
            log.error("stress needs one timing per passed or skipped test")
            return False
        if len(self.trials) == 1:
            # Freeze the first run's timings. Every repeat sees the same inputs.
            record = times.decode(
                times.encode(timings.profile, timings.observed), timings.profile
            )
            if not record or timings.hits:
                log.error("stress could not seed the timing history")
                return False
            self.history.merge(record)
        elif row["outcome_digest"] != self.trials[0]["outcome_digest"]:
            log.error("stress test IDs or outcomes changed between runs")
            return False
        elif row["sampled"] or timings.hits != counts["passed"]:
            log.error("stress did not reuse the warm timing history")
            return False
        return True


def _measure(
    machines: list[Machine],
    asked: list[test.Asked],
    commit: str,
    directory: Path,
    sources: dict[Path, bytes],
    rounds: int,
) -> bool:
    cancelled = threading.Event()
    labels = [m.resources.gpu or "CPU" for m in machines]
    scheduled = labels.copy()
    announcements = threading.Lock()
    announced = -1

    def stopped() -> bool:
        if not cancelled.is_set() and _worker_sources() != sources:
            log.error("ramjet source changed during stress")
            cancelled.set()
        return cancelled.is_set()

    def sequence(machine: Machine) -> None:
        nonlocal announced
        resources = machine.resources
        name = resources.gpu or "CPU"
        for index in range(rounds):
            with announcements:
                if cancelled.is_set():
                    return
                if index > announced:
                    announced = index
                    round_name = f"{index}/{rounds - 1} warm" if index else "cold"
                    log.info("testing %s on: %s", round_name, ", ".join(scheduled))
            phase = f"warm {index}/{rounds - 1}" if index else "cold"
            log.debug("stress %s %s", name, phase)
            work = directory / f"{name}-{index}"
            work.mkdir()
            meter = progress.Meter(resources.gpu, machine.rate)
            machine.meters.append(meter)
            trial = Trial(meter, machine.history, machine.ci_seconds, cancelled)
            machine.active = trial
            try:
                code = test.run_tests(
                    machine.image,
                    commit,
                    resources,
                    asked,
                    [],
                    work,
                    {},
                    False,
                    machine.rate,
                    Decimal(0),
                    build_key=machine.build_key,
                    trial=trial,
                )
            except modal.exception.Error as error:
                log.error("stress %s %s failed: %s", name, phase, error)
                code = 1
            finally:
                trial.app = None
                meter.end()  # the trial's bill: what Modal says later changes nothing
            if cancelled.is_set():
                return
            cost = meter.dollars(meter.asked)
            machine.active = None
            valid = machine.record(trial, code, cost)
            if stopped():
                return
            if not valid:
                with announcements:
                    scheduled.remove(name)
                    log.error("dropping %s from stress", name)
                return
        machine.complete = True

    if stopped():
        return False
    if len(machines) == 1:
        sequence(machines[0])
        return not cancelled.is_set()

    with (
        progress.display(labels),
        ThreadPoolExecutor(max_workers=len(machines)) as pool,
    ):
        try:
            jobs = [pool.submit(copy_context().run, sequence, m) for m in machines]
            for job in as_completed(jobs):
                job.result()
                if cancelled.is_set():
                    return False
            return True
        finally:
            # Ctrl-C only reaches the main thread. Stop apps before joining workers.
            cancelled.set()
            for machine in machines:
                trial = machine.active
                app = trial.app if trial else None
                if app is not None:
                    try:
                        app.stop()
                    except Exception as error:
                        log.warning("could not stop stress app: %s", error)


def _duration(seconds: float) -> str:
    minutes, seconds_left = divmod(int(seconds + 0.5), 60)
    return f"{minutes}m {seconds_left:02d}s"


def _summary(report: dict[str, Any], total: Decimal, builds: Decimal) -> None:
    total, builds = round(total, 2), round(builds, 2)
    partial = "partial " if report["cost_incomplete"] else ""
    if report["total_cost_usd"] is None:
        words = magenta("cost unknown"), magenta(f"${builds:.2f}")
        log.info("stress results %s %s (%s builds)", dim("•"), *words)
    else:
        log.info(
            "stress results %s %s total (%s tests + %s builds)",
            dim("•"),
            magenta(f"{partial}~${total:.2f}"),
            magenta(f"{partial}${total - builds:.2f}"),
            magenta(f"${builds:.2f}"),
        )
    first = True
    for name, machine in report["machines"].items():
        if not machine["complete"]:
            continue
        cold, *warm = machine["trials"]
        price = "cost unknown"
        if cold["cost_usd"] is not None:
            price = f"{'partial ' * cold['cost_incomplete']}${cold['cost_usd']:.4f}"
        rows = [("Cold", _duration(cold["seconds"]), price, "")]
        if warm:
            seconds = [row["seconds"] for row in warm]
            took = statistics.median(seconds)
            # A run whose cost is unknown has none: the median is of the others
            priced = [row for row in warm if row["cost_usd"] is not None]
            cost = None
            if priced:
                cost = statistics.median(row["cost_usd"] for row in priced)
            low, high = min(seconds), max(seconds)
            short = any(row["cost_incomplete"] for row in priced)
            lacks = len(warm) - len(priced)
            machine["warm"] = {
                "median_seconds": took,
                "min_seconds": low,
                "max_seconds": high,
                "median_cost_usd": cost,
                "cost_incomplete": short,
                "unknown_costs": lacks,
            }
            spread = ""
            if len(warm) > 1:
                span = f"{_duration(low)} – {_duration(high)}"
                gap = f" • {lacks} cost unknown" if priced and lacks else ""
                spread = "  " + dim(f"(median of {len(warm)} • {span}{gap})")
            price = "cost unknown"
            if cost is not None:
                price = f"{'partial ' * short}${cost:.4f}"
            rows.append(("Warm", _duration(took), price, spread))
        if not first:
            log.info("", extra=VERBATIM)
        first = False
        specs = (
            common.count(machine["cpu"], "core"),
            f"{machine['memory'] / 1024:g} GiB",
            common.count(cold["tests"], "test"),
        )
        label = {**CONTINUED, "margin": name, "margin_style": bold}
        log.info(" %s", dim(" • ").join(specs), extra=label)
        width = max(len(duration) for _, duration, _, _ in rows)
        for phase, duration, price, spread in rows:
            log.info(
                " %s    %s  %s%s",
                phase,
                bold(duration.rjust(width)),
                magenta(price),
                spread,
                extra=CONTINUED,
            )


def benchmark(options: argparse.Namespace, plan: Plan) -> int:
    os.chdir(common.repo_root())
    asked = test.resolve([f"test/{name}.py" for name in FILES])
    selected = _resources(options)
    rates = modal.Workspace.from_context().billing.rates()
    targets = {r: run.hourly_rate(r, rates, kind="") for r in selected}
    # What a builder costs at most, for a build that is interrupted
    burst = run.Resources(None, MAX_JOBS, run.MAX_GIB * 1024)
    peak = run.hourly_rate(burst, rates)
    root = common.ramjet_dir()
    directory = Path(tempfile.mkdtemp(prefix="stress-", dir=root))
    path = directory / "report.json"
    machines: list[Machine] = []
    finished = summarized = False
    meter: progress.Meter | None = None
    builds = Decimal(0)
    report: dict[str, Any] = {
        "files": FILES,
        "rounds": options.rounds,
        "parallel": len(targets) > 1,
        "machines": {},
        "complete": False,
    }
    ci = test._ci_times(FILES)
    missing = [r.gpu or "CPU" for r in targets if len(ci[bool(r.gpu)]) < len(FILES)]
    if missing:
        log.warning(
            "using fallback estimates for missing CI file times on %s",
            ", ".join(missing),
        )
    token = detail_level.set(logging.DEBUG)
    try:
        with build.locked(root):
            sources = _worker_sources()
            commit = sync.snapshot_tree()
            report["head"] = common.git("rev-parse", "HEAD")
            report["tree"] = common.git("rev-parse", f"{commit}^{{tree}}")
            prepare = plan(commit, root, list(targets))
            for resources, rate in targets.items():
                name = resources.gpu or "CPU"
                log.debug("stress preparing %s", name)
                meter = progress.Meter(None, peak, containers=1)
                image, usage, key = prepare(resources)
                cost = build.cost(usage, rates)
                builds += cost
                meter = None
                machine = Machine(resources, rate, image, key, ci[bool(resources.gpu)])
                machines.append(machine)
                report["machines"][name] = {
                    **resources._asdict(),
                    "image_id": image.image_id,
                    "image_commit": image.commit,
                    "image_base": image.base,
                    "build_key": key,
                    "build_cost_usd": float(cost),
                    "hourly_rate_usd": float(rate),
                    "ci_seconds": machine.ci_seconds,
                    "trials": machine.trials,
                    "complete": False,
                }
        finished = _measure(machines, asked, commit, directory, sources, options.rounds)
    finally:
        detail_level.reset(token)
        total = builds
        interrupted = Decimal(0)
        if meter is not None:
            interrupted += meter.dollars(time.monotonic())
        # Each trial's last reading, once: the dollars, and whether they are known and
        # whole, are of the same bills. A trial that has no row was cut
        bills = [[each.end() for each in machine.meters] for machine in machines]
        every = [bill for own in bills for bill in own]
        cut = [b for m, own in zip(machines, bills) for b in own[len(m.trials) :]]
        for machine in machines:
            name = machine.resources.gpu or "CPU"
            report["machines"][name]["complete"] = machine.complete
        total += interrupted + sum(bill.dollars for bill in every)  # a cut build's too
        interrupted += sum(bill.dollars for bill in cut)
        if interrupted or cut:
            known = all(bill.known for bill in cut)
            report["interrupted_cost_usd"] = float(interrupted) if known else None
            report["interrupted_cost_incomplete"] = any(b.uncovered for b in cut)
        # Unknown as soon as one trial's bill is, and partial where one's is
        report["total_cost_usd"] = float(total) if all(b.known for b in every) else None
        report["cost_incomplete"] = any(bill.uncovered for bill in every)
        if finished:
            report["complete"] = all(machine.complete for machine in machines)
            if any(machine.complete for machine in machines):
                _summary(report, total, builds)
                summarized = True
        path.write_text(json.dumps(report, indent=2) + "\n")
        if not log.isEnabledFor(logging.INFO):
            log.log(log.getEffectiveLevel(), "stress report %s", path, extra=VERBATIM)
        elif summarized:
            log.info("", extra=VERBATIM)
            log.info(" %s", path, extra={**CONTINUED, "margin": "Report"})
        else:
            log.info("stress report %s", path)
    return 0 if report["complete"] else 1
