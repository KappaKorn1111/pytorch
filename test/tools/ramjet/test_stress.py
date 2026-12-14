# Owner(s): ["module: devx"]

import contextlib
import importlib.util
import io
import json
import logging
import re
import statistics
import sys
import tempfile
import threading
import time
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


HAS_MODAL = importlib.util.find_spec("modal") is not None
if HAS_MODAL:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from tools.ramjet import (
        __main__ as cli,
        build,
        lineage,
        logger,
        progress,
        stress,
        test,
        times,
    )

    sys.path.pop(0)


@unittest.skipUnless(HAS_MODAL, "requires modal")
@instantiate_parametrized_tests
class TestStress(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_warm_skip_cannot_mask_a_missing_pass(self):
        cpu = stress.run.Resources(None, 8, 32768)
        image = lineage.Build("id", "base", 0)
        machine = stress.Machine(cpu, Decimal(1), image, "key", {})
        kept = {"a": ["test_a"], "b": ["test_b"]}
        shard = test.Shard(tests=kept)
        verdicts = {"test_a": ("passed", ""), "test_b": ("skipped", "")}
        result = test.tallied(verdicts, dict.fromkeys(verdicts))

        def record(source):
            sources = {"a": times.digest(source), "b": times.digest("unchanged")}
            timings = test.RunTimes("cpu", sources, slow=True, history=machine.history)
            asked = [(n, name, test.Origin.FILE, (), ()) for n, name in enumerate(kept)]
            chosen = [test.Selection(*file) for file in asked]
            how = {"status": "ok", "alone": False}
            made = (test.CollectionResult(s, ids=kept[s.name], **how) for s in chosen)
            test.timed(list(made), timings)
            timings.record(shard, {"test_a": 500, "test_b": 1}, verdicts)
            meter = progress.Meter(None, machine.rate)
            meter.told(1, "collecting")
            meter.told(1, "running")
            meter.told(0, "running")
            trial = stress.Trial(meter, machine.history, {}, timings=timings)
            trial.result = {
                **result,
                "outcome_digest": "same",
                "sampled": 0,
                "restarted_shards": [],
            }
            return machine.record(trial, 0, Decimal(0))

        self.assertTrue(record("original"))
        self.assertTrue(record("original"))
        with self.assertLogs(stress.log, "ERROR"):
            self.assertFalse(record("changed"))
        self.assertEqual([t["timing_hits"] for t in machine.trials], [0, 1, 0])

    @parametrize(
        "flags,targets",
        [
            ([], [(None, 8, 32768), ("L4", 4, 16384)]),
            (["--cpu", "32"], [(None, 32, 131072)]),
            (["--gpu", "L4"], [("L4", 4, 16384)]),
            (["--gpu", "A10"], [("A10", 4, 16384)]),
            (["--memory", "16384"], [(None, 8, 16384)]),
            (["--gpu", "A10", "--cpu", "8"], [("A10", 8, 32768)]),
        ],
    )
    def test_targets(self, flags, targets):
        options, _ = cli.parse_args([*flags, "stress"])
        self.assertEqual(stress._resources(options), targets)

    def test_archs_before_builds(self):
        # Every machine is checked for the snapshot before any of them builds
        options, _ = cli.parse_args(["stress"])
        prepare = mock.Mock()
        checked = []

        def plan(commit, root, targets):
            checked.extend(targets)
            for target in targets:
                if target.gpu:
                    stress.run.check_archs(target.gpu, "9.0")
            return prepare

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(stress.common, "ramjet_dir", return_value=Path(tmp)),
            mock.patch.object(stress.sync, "snapshot_tree", return_value="HEAD"),
            mock.patch.object(stress.modal, "Workspace") as workspace,
            mock.patch.object(test, "_ci_times", return_value={False: {}, True: {}}),
            contextlib.chdir(Path.cwd()),
            self.assertLogs(stress.log, "ERROR") as logs,
            self.assertRaises(SystemExit),
        ):
            rates = ["cpu_hour_cost", "mem_gib_hour_cost", "gpu_hour_cost_l4"]
            rates += ["cpu_hour_cost_sandbox", "mem_gib_hour_cost_sandbox"]
            billing = workspace.from_context.return_value.billing
            billing.rates.return_value = dict.fromkeys(rates, Decimal(1))
            stress.benchmark(options, plan)
        self.assertIn("can't run on L4", " ".join(logs.output))
        self.assertEqual([target.gpu for target in checked], [None, "L4"])
        prepare.assert_not_called()

    def test_interrupted_build(self):
        # A build that is interrupted counts as what a builder costs at most: it can
        # burst to as many cores as the recipe has jobs
        options, _ = cli.parse_args(["stress"])
        plan = mock.Mock()
        plan.return_value.side_effect = KeyboardInterrupt
        names = ["cpu_hour_cost", "mem_gib_hour_cost", "gpu_hour_cost_l4"]
        names += ["cpu_hour_cost_sandbox", "mem_gib_hour_cost_sandbox"]
        rates = dict.fromkeys(names, Decimal(1))
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(stress.common, "ramjet_dir", return_value=Path(tmp)),
            mock.patch.object(stress.sync, "snapshot_tree", return_value="HEAD"),
            mock.patch.object(stress.modal, "Workspace") as workspace,
            mock.patch.object(test, "_ci_times", return_value={False: {}, True: {}}),
            mock.patch.object(stress, "MAX_JOBS", 3),
            mock.patch.object(stress.progress, "Meter") as meter,
            contextlib.chdir(Path.cwd()),
        ):
            workspace.from_context.return_value.billing.rates.return_value = rates
            meter.return_value.dollars.return_value = Decimal("1.5")
            with self.assertRaises(KeyboardInterrupt):
                stress.benchmark(options, plan)
            (written,) = Path(tmp).glob("stress-*/report.json")
            report = json.loads(written.read_text())
        burst = stress.run.Resources(None, 3, stress.run.MAX_GIB * 1024)
        peak = stress.run.hourly_rate(burst, rates)
        meter.assert_called_once_with(None, peak, containers=1)
        cost = report["interrupted_cost_usd"]
        self.assertEqual((cost, report["machines"]), (1.5, {}))

    @parametrize("problem", ["missing", "duplicate", "unreported", "empty"])
    def test_bad_coverage(self, problem):
        trial = stress.Trial(progress.Meter(None, Decimal(1)), times.History(), {})
        trial.collected = {name: [name] for name in stress.FILES}
        verdicts = dict.fromkeys(stress.FILES, ("passed", ""))
        ids = list(verdicts)
        if problem == "missing":
            ids.pop()
        elif problem == "duplicate":
            ids.append(ids[0])
        elif problem == "unreported":
            verdicts.pop(ids[0])
        else:
            trial.collected[ids[0]] = []
            del verdicts[ids.pop(0)]
        trial.executions = len(verdicts)
        state = progress.Running(trial.meter, [test.Shard(tests={"file": ids})])
        with self.assertLogs(stress.log, "ERROR"):
            trial.finish(state, verdicts, {}, 0)
        self.assertFalse(trial.result)

    def simulate(self, problem="", rounds=None, level="INFO", out="", late="", lone=()):
        flags = [] if rounds is None else ["--round", str(rounds)]
        options, _ = cli.parse_args(["stress", *flags])
        self.assertEqual(options.rounds, rounds or 4)
        image = lineage.Build("id", "base", 0)
        usage = build.Usage(7200, 0)
        prepare = mock.Mock(return_value=(image, usage, "key"))
        plan = mock.Mock(return_value=prepare)
        order = []
        cold = threading.Barrier(2, timeout=10)
        cpu_warm = threading.Event()
        gpu_app = mock.Mock()
        key = times.digest("case")
        group = times.Group("a" * 32, "b" * 32, "pool", False, False, ())
        rates = dict.fromkeys(
            (
                "cpu_hour_cost_sandbox",
                "mem_gib_hour_cost_sandbox",
                "cpu_hour_cost",
                "mem_gib_hour_cost",
                "gpu_hour_cost_l4",
            ),
            Decimal(1),
        )

        real, resolved = test.resolve, []

        def resolve(paths):
            resolved.append(real(paths))
            return resolved[-1]

        def dispatch(
            image,
            commit,
            resources,
            names,
            args,
            root,
            env,
            listing,
            rate,
            built,
            *,
            build_key,
            trial,
        ):
            self.assertEqual((commit, env, listing, built), ("tree", {}, False, 0))
            self.assertEqual([asked.name for asked in names], list(stress.FILES))
            self.assertIs(names, resolved[0])
            self.assertEqual(logger.detail_level.get(), logging.DEBUG)
            gpu = resources.gpu
            index = order.count(gpu)
            self.assertEqual(root.name, f"{gpu or 'CPU'}-{index}")
            order.append(gpu)
            stopped = threading.Event()
            if problem == "interrupt" and gpu:

                def stop():
                    stopped.set()
                    raise OSError("stop response lost")

                gpu_app.stop.side_effect = stop
                trial.app = gpu_app
            if not index:
                cold.wait()
            if gpu and problem == "startup":
                raise stress.modal.exception.Error("app failed to start")
            if gpu and problem == "collection":
                return 1
            if not problem and options.rounds > 1:
                if gpu and not index:
                    self.assertTrue(cpu_warm.wait(10))
                elif not gpu and index == 1:
                    cpu_warm.set()
            ms = 20 if gpu else 10
            self.assertEqual(
                trial.history.seconds(group, key), ms / 1000 if index else None
            )
            trial.timings = test.RunTimes(gpu or "cpu", {})
            if problem != "gap":
                trial.timings.observed = {group: {key: ms + index}}
            trial.timings.hits = int(index > 0 and problem != "unused")
            trial.result = {
                "tests": 1,
                "outcomes": {"passed": 1, "skipped": 0},
                "outcome_digest": "different"
                if problem == "drift" and index
                else "same",
                "sampled": 3 if problem == "resample" or not index else 0,
                "flaky": ["case"] if problem == "retry" else [],
                "restarted_shards": [1] if problem == "restart" else [],
            }
            meter = trial.meter
            meter.began = time.monotonic() - [150, 90, 110, 400][index]
            if problem != "unmetered":
                meter.told(1, "collecting")
                if problem != "stale":
                    meter.told(1, "running")
                meter.told(0, "running")
                meter.billed = [360, 180, 540, 1440][index]
            if out and (not gpu if late else gpu or problem == "interrupt"):
                # Shards are out as the trial ends, with a container seen at them or
                # with none, and then nothing counted. With late, the CPU trial's
                # alone, and seconds of it are uncovered
                meter.sent("running", "pool")
                meter.told(int(out == "seen"), "running", "pool")
                if out == "unseen":
                    meter.billed = 0.0
                if late:
                    meter.uncovered = 3.0
            if gpu and index in lone:
                # Shards went to a second class too, which no container is seen at,
                # and seconds of this trial are uncovered
                meter.sent("running", "solo")
                meter.uncovered = 3.0
            if problem == "interrupt":
                if late and not gpu:
                    # The trial ends, and Ctrl-C comes as stress writes its row:
                    # before the row is in, or just after
                    stops = mock.Mock(side_effect=KeyboardInterrupt)
                    after = type("Stops", (dict,), {"__bool__": stops})
                    before = mock.Mock(keys=stops)
                    trial.result = before if late == "before" else after(trial.result)
                    return 0
                if not gpu:
                    raise KeyboardInterrupt
                self.assertTrue(stopped.wait(10))
                return 130
            return int(problem == "failure" or (problem == "gpu" and gpu == "L4"))

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(stress.common, "ramjet_dir", return_value=Path(tmp)),
            mock.patch.object(
                stress.common,
                "git",
                return_value=str(Path(__file__).resolve().parents[3]),
            ),
            mock.patch.object(
                stress.sync, "snapshot_tree", return_value="tree"
            ) as snapshot,
            mock.patch.object(stress.modal, "Workspace") as workspace,
            mock.patch.object(
                stress,
                "_worker_sources",
                side_effect=lambda: problem == "edit" and len(order) >= 2,
            ),
            mock.patch.object(test, "_ci_times") as ci,
            mock.patch.object(test, "resolve", side_effect=resolve) as resolving,
            mock.patch.object(test, "run_tests", dispatch),
            self.assertLogs(stress.log, level) as logs,
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.chdir(Path.cwd()),
        ):
            ci.return_value = {False: {}, True: {}}
            workspace.from_context.return_value.billing.rates.return_value = rates
            if problem == "interrupt":
                with self.assertRaises(KeyboardInterrupt):
                    stress.benchmark(options, plan)
                gpu_app.stop.assert_called_once_with()
                status = 130
            else:
                status = stress.benchmark(options, plan)
            snapshot.assert_called_once()
            # The paths are read once, for the machines of every round
            resolving.assert_called_once()
            ci.assert_called_once_with(stress.FILES)
            machines = stress._resources(options)
            plan.assert_called_once_with("tree", Path(tmp), machines)
            self.assertEqual(prepare.call_count, len(machines))
            prepare.assert_has_calls([mock.call(m) for m in machines])
            self.assertEqual(output.getvalue(), "")
            messages = [record.getMessage() for record in logs.records]
            path = next(Path(tmp).glob("stress-*/report.json"))
            report = json.loads(path.read_text())
            if level != "INFO":
                self.assertEqual(messages[-1], f"stress report {path}")
                return status, order, "", report
            self.assertEqual(logs.records[0].levelno, logging.WARNING)
            self.assertEqual(
                messages.pop(0),
                "using fallback estimates for missing CI file times on CPU, L4",
            )
            announced = [
                r.levelno for r in logs.records if r.getMessage().startswith("testing ")
            ]
            started = max(order.count(gpu) for gpu in (None, "L4"))
            self.assertEqual(announced, [logging.INFO] * started)
            if not problem:
                expected = ["testing cold on: CPU, L4"]
                expected += [
                    f"testing {i}/{options.rounds - 1} warm on: CPU, L4"
                    for i in range(1, options.rounds)
                ]
                self.assertEqual(messages[:started], expected)
                self.assertTrue(messages[started].startswith("stress results "))
            elif problem == "gpu":
                dropped = messages.index("dropping L4 from stress")
                for message in messages[dropped + 1 :]:
                    if message.startswith("testing "):
                        self.assertTrue(message.endswith("on: CPU"))
            said = "no cost for this L4 run: Modal showed no container for some shards"
            self.assertEqual(messages.count(said), len(lone))
            formatter = logger._Formatter()
            lines = "\n".join(formatter.format(record) for record in logs.records)
            plain = re.sub(r"\033\[[\d;]*m", "", lines)
            _, heading, summary = plain.partition("stress results")
            self.assertEqual(plain.count(str(path)), 1)
            if heading:
                self.assertTrue(summary.endswith(f"\n\n               Report  {path}"))
            else:
                self.assertTrue(plain.endswith(f"info stress report {path}"))
            self.assertEqual(report["rounds"], options.rounds)
            return status, order, heading + summary, report

    @parametrize("level", ["WARNING", "ERROR"])
    def test_quiet_report(self, level):
        status, _, _, report = self.simulate(rounds=1, level=level)
        self.assertEqual(status, 0)
        self.assertTrue(report["complete"])

    @parametrize(
        "requested,total,warm",
        [
            (None, 46.70, "1m 50s  $6.0000  (median of 3 • 1m 30s – 6m 40s)"),
            (1, 10.10, None),
            (2, 13.15, "1m 30s  $2.0000"),
            (3, 22.30, "1m 40s  $4.0000  (median of 2 • 1m 30s – 1m 50s)"),
        ],
    )
    def test_repeat(self, requested, total, warm):
        status, order, summary, report = self.simulate(rounds=requested)
        rounds = requested or 4
        self.assertEqual(status, 0)
        self.assertCountEqual(order, [None, "L4"] * rounds)
        self.assertTrue(report["parallel"])
        self.assertTrue(report["complete"])
        self.assertAlmostEqual(report["total_cost_usd"], total)
        self.assertFalse(report["cost_incomplete"])
        expected = [
            f"stress results • ~${total:.2f} total (${total - 4:.2f} tests + $4.00 builds)",
            "                  CPU  8 cores • 32 GiB • 1 test",
            "                       Cold    2m 30s  $4.0000",
        ]
        if warm:
            expected.append(f"                       Warm    {warm}")
        expected += ["", "                   L4  4 cores • 16 GiB • 1 test"]
        self.assertEqual(summary.splitlines()[: len(expected)], expected)
        self.assertEqual(summary.count(" Warm "), 2 if warm else 0)
        self.assertEqual(list(report["machines"]), ["CPU", "L4"])
        for name in ("CPU", "L4"):
            machine = report["machines"][name]
            trials = machine["trials"]
            phases = ["cold"] + ["warm"] * (rounds - 1)
            self.assertEqual([t["phase"] for t in trials], phases)
            if not warm:
                self.assertNotIn("warm", machine)
                continue
            for key in ("seconds", "cost_usd"):
                median = statistics.median(t[key] for t in trials[1:])
                self.assertEqual(machine["warm"][f"median_{key}"], median)
            self.assertEqual(machine["warm"]["unknown_costs"], 0)

    @parametrize(
        "problem,attempts",
        [
            ("failure", 2),
            ("retry", 2),
            ("restart", 2),
            ("drift", 4),
            ("resample", 4),
            ("gap", 2),
            ("unused", 4),
            ("unmetered", 2),
            ("stale", 2),
            ("edit", 2),
        ],
    )
    def test_incomplete(self, problem, attempts):
        status, order, summary, report = self.simulate(problem)
        self.assertEqual(status, 1)
        self.assertFalse(summary)
        self.assertFalse(report["complete"])
        self.assertEqual(len(order), attempts)

    @parametrize("problem", ["gpu", "startup", "collection"])
    def test_partial(self, problem):
        status, order, summary, report = self.simulate(problem)
        self.assertEqual(status, 1)
        self.assertCountEqual(order, [None] * 4 + ["L4"])
        self.assertFalse(report["complete"])
        self.assertFalse(report["machines"]["L4"]["complete"])
        self.assertNotIn("L4", summary)
        self.assertIn("CPU", summary)

    def test_cost_states(self):
        # What Modal says counts for no time here, so each trial has seconds that
        # are uncovered: its bill is partial, and so are the medians and the total
        with mock.patch.object(progress, "FRESH_SECONDS", 0):
            status, _, summary, report = self.simulate()
        self.assertEqual((status, report["cost_incomplete"]), (0, True))
        self.assertAlmostEqual(report["total_cost_usd"], 46.70)
        self.assertNotIn("interrupted_cost_usd", report)  # each trial has its row
        expected = [
            "stress results • partial ~$46.70 total (partial $42.70 tests + $4.00 builds)",
            "                  CPU  8 cores • 32 GiB • 1 test",
            "                       Cold    2m 30s  partial $4.0000",
            "                       Warm    1m 50s  partial $6.0000  (median of 3 • 1m 30s – 6m 40s)",
        ]
        self.assertEqual(summary.splitlines()[:4], expected)
        for machine in report["machines"].values():
            self.assertTrue(machine["warm"]["cost_incomplete"])
            self.assertEqual({t["cost_incomplete"] for t in machine["trials"]}, {True})
        # A trial whose containers were never seen at its shards has no bill: its
        # machine is dropped, and the total is unknown with it
        status, order, summary, report = self.simulate("unseen", out="unseen")
        self.assertEqual(status, 1)
        self.assertCountEqual(order, [None] * 4 + ["L4"])
        (trial,) = report["machines"]["L4"]["trials"]
        self.assertEqual((trial["cost_usd"], trial["cost_incomplete"]), (None, False))
        total = report["total_cost_usd"], report["cost_incomplete"]
        self.assertEqual(total, (None, False))
        first = summary.splitlines()[0]
        self.assertEqual(first, "stress results • cost unknown ($4.00 builds)")
        self.assertNotIn("L4", summary)
        cold = report["machines"]["CPU"]["trials"][0]
        self.assertEqual((cold["cost_usd"], cold["cost_incomplete"]), (4.0, False))
        # Containers were seen in both phases, but none at the shards of a second
        # class, in the cold L4 trial and in one warm one: the machine stays. Those
        # two have no cost, the median is of the other two, and it is whole
        status, order, summary, report = self.simulate("lone", lone=(0, 2))
        self.assertEqual((status, report["complete"]), (0, True))
        self.assertCountEqual(order, [None, "L4"] * 4)
        costs = [t["cost_usd"] for t in report["machines"]["L4"]["trials"]]
        self.assertEqual(costs, [None, 1.05, None, 8.4])
        partial = [t["cost_incomplete"] for t in report["machines"]["L4"]["trials"]]
        self.assertEqual(partial, [True, False, True, False])
        warm = report["machines"]["L4"]["warm"]
        found = warm["median_cost_usd"], warm["cost_incomplete"], warm["unknown_costs"]
        self.assertEqual(found, (statistics.median([1.05, 8.4]), False, 1))
        total = report["total_cost_usd"], report["cost_incomplete"]
        self.assertEqual(total, (None, True))
        expected = [
            "stress results • cost unknown ($4.00 builds)",
            "                  CPU  8 cores • 32 GiB • 1 test",
            "                       Cold    2m 30s  $4.0000",
            "                       Warm    1m 50s  $6.0000  (median of 3 • 1m 30s – 6m 40s)",
            "",
            "                   L4  4 cores • 16 GiB • 1 test",
            "                       Cold    2m 30s  cost unknown",
            "                       Warm    1m 50s  $4.7250  (median of 3 • 1m 30s – 6m 40s • 1 cost unknown)",
        ]
        self.assertEqual(summary.splitlines()[:8], expected)
        # In every warm trial: there is no median cost, and the line says so once
        status, _, summary, report = self.simulate("lone", lone=(1, 2, 3))
        self.assertEqual((status, report["complete"]), (0, True))
        warm = report["machines"]["L4"]["warm"]
        found = warm["median_cost_usd"], warm["cost_incomplete"], warm["unknown_costs"]
        self.assertEqual(found, (None, False, 3))
        expected = [
            "                       Cold    2m 30s  $2.1000",
            "                       Warm    1m 50s  cost unknown  (median of 3 • 1m 30s – 6m 40s)",
        ]
        self.assertEqual(summary.splitlines()[6:8], expected)
        # The only warm trial
        status, _, summary, report = self.simulate("lone", rounds=2, lone=(1,))
        lacks = report["machines"]["L4"]["warm"]["unknown_costs"]
        self.assertEqual((status, lacks), (0, 1))
        line = "                       Warm    1m 30s  cost unknown"
        self.assertEqual(summary.splitlines()[7], line)

    def test_trial_bill(self):
        # One clock for a trial's meter, from when it is made to the trial's end
        patcher = mock.patch.object(progress.time, "monotonic", return_value=100.0)
        clock = patcher.start()
        self.addCleanup(mock.patch.stopall)
        key = times.digest("case")
        group = times.Group("a" * 32, "b" * 32, "pool", False, False, ())
        real, meters = progress.Meter, []

        def made(gpu, rate):
            meters.append(real(gpu, rate, began=clock(), asked=clock()))
            return meters[-1]

        def measure(*events, ends, cut=False):
            """A machine after one trial, a dollar a container-second, whose meter
            got these: when, what, and what with. The trial ends at ends, or is cut
            there by Ctrl-C."""
            cpu = stress.run.Resources(None, 8, 32768)
            image = lineage.Build("id", "base", 0)
            machine = stress.Machine(cpu, Decimal(3600), image, "key", {})
            clock.return_value = 100.0

            def dispatch(*given, trial, **more):
                for clock.return_value, call, *args in events:
                    getattr(trial.meter, call)(*args)
                clock.return_value = ends
                if cut:
                    raise KeyboardInterrupt
                trial.timings = test.RunTimes("cpu", {})
                trial.timings.observed = {group: {key: 10}}
                rest = {"tests": 1, "outcome_digest": "", "sampled": 3}
                rest |= {"flaky": [], "restarted_shards": []}
                trial.result = {"outcomes": {"passed": 1, "skipped": 0}, **rest}
                return 0

            stops = self.assertRaises(KeyboardInterrupt)
            with (
                tempfile.TemporaryDirectory() as tmp,
                mock.patch.object(stress, "_worker_sources", return_value={}),
                mock.patch.object(test, "run_tests", dispatch),
                mock.patch.object(progress, "Meter", made),
                self.assertLogs(stress.log, "INFO") as logs,
                stops if cut else contextlib.nullcontext(),
            ):
                stress._measure([machine], [], "tree", Path(tmp), {}, 1)
            return machine, [record.getMessage() for record in logs.records]

        def row(machine):
            (trial,) = machine.trials
            keys = ("seconds", "container_seconds", "cost_usd", "cost_incomplete")
            return tuple(trial[key] for key in keys)

        # A class collects, with one container, and then runs shards, with two
        events = [(100.0, "sent", "collecting", "pool")]
        events += [(102.0, "told", 1, "collecting", "pool")]
        events += [(104.0, "told", 1, "collecting", "pool")]
        events += [(105.0, "sent", "running", "pool")]
        seen = (106.0, "told", 2, "running", "pool")
        said = "no cost for this CPU run: Modal showed no container for some shards"
        # The trial ends 3 s after Modal last said: the two bill for those
        machine, logs = measure(*events, seen, ends=109.0)
        self.assertEqual(row(machine), (9.0, 10.0, 10.0, False))
        self.assertNotIn(said, logs)
        self.assertEqual((machine.complete, len(machine.meters)), (True, 1))
        spent = {"waiting": 2.0, "collecting": 2.0, "running": 5.0}
        self.assertEqual(machine.trials[0]["seconds_by_phase"], spent)
        # What Modal says after the trial changes nothing of it
        clock.return_value = 200.0
        meters[-1].told(9, "running", "pool")
        self.assertEqual((meters[-1].asked, meters[-1].end().seconds), (109.0, 10.0))
        self.assertEqual(machine.trials[0]["seconds_by_phase"], spent)
        # A trial that Ctrl-C cuts is left as it was then: its bill, which stress
        # reads later for its totals, is that of the moment it was cut
        machine, _ = measure(*events, seen, ends=109.0, cut=True)
        clock.return_value = 300.0
        bill, at = machine.meters[-1].end(), meters[-1].asked
        self.assertEqual((bill.seconds, bill.uncovered, at), (10.0, 0, 109.0))
        # It ends 7 s after Modal last said: the two bill for 4 s of them, and the
        # trial is kept with a partial bill
        machine, _ = measure(*events, seen, ends=113.0)
        self.assertEqual(row(machine), (13.0, 12.0, 12.0, True))
        self.assertTrue(machine.complete)
        # The two containers are there, but no shard has reported from one: the
        # trial has no bill, and stress drops its machine
        machine, logs = measure(*events, (*seen, False), ends=109.0)
        self.assertEqual(row(machine), (9.0, 10.0, None, False))
        self.assertFalse(machine.complete)
        self.assertIn("stress could not measure container usage in both phases", logs)
        self.assertNotIn(said, logs)
        # A shard is seen at them, but shards went to a second class as well, which
        # has no container that was seen at them: the trial has no bill, and is kept
        other = (107.0, "sent", "running", "solo")
        machine, logs = measure(*events, seen, other, ends=109.0)
        self.assertEqual(row(machine), (9.0, 10.0, None, False))
        self.assertTrue(machine.complete)
        self.assertEqual(logs.count(said), 1)
        self.assertNotIn("dropping CPU from stress", logs)

    def test_interrupted(self):
        status, order, _, report = self.simulate("interrupt")
        self.assertEqual(status, 130)
        self.assertCountEqual(order, [None, "L4"])
        self.assertFalse(report["complete"])
        self.assertAlmostEqual(report["interrupted_cost_usd"], 6.1)
        self.assertAlmostEqual(report["total_cost_usd"], 10.1)
        partial = report["interrupted_cost_incomplete"], report["cost_incomplete"]
        self.assertEqual(partial, (False, False))
        # The trials that are cut count in what the total is. With shards out that
        # no container was seen at, they have no bill, and neither has the run:
        # also when nothing was counted for them
        _, _, _, report = self.simulate("interrupt", out="unseen")
        keys = ("interrupted_cost_usd", "interrupted_cost_incomplete")
        keys += ("total_cost_usd", "cost_incomplete")
        self.assertEqual([report[key] for key in keys], [None, False, None, False])
        # With seconds that are uncovered, their bill and the run's are partial
        with mock.patch.object(progress, "FRESH_SECONDS", 0):
            _, _, _, report = self.simulate("interrupt", out="seen")
        self.assertAlmostEqual(report["interrupted_cost_usd"], 6.1)
        self.assertAlmostEqual(report["total_cost_usd"], 10.1)
        self.assertEqual([report[key] for key in keys[1::2]], [True, True])
        # ... and with both, unknown and partial at once
        with mock.patch.object(progress, "FRESH_SECONDS", 0):
            _, _, _, report = self.simulate("interrupt", out="unseen")
        self.assertEqual([report[key] for key in keys], [None, True, None, True])
        # Ctrl-C as stress writes the row of a trial that has ended, before the row
        # is in: the trial is among those that were cut, once, with its dollars
        _, _, _, report = self.simulate("interrupt", late="before")
        self.assertAlmostEqual(report["interrupted_cost_usd"], 6.1)
        self.assertAlmostEqual(report["total_cost_usd"], 10.1)
        self.assertEqual(report["machines"]["CPU"]["trials"], [])
        # ... and with what they are worth: that trial's bill alone is unknown and
        # partial here, the other machine's is neither
        _, _, _, report = self.simulate("interrupt", out="unseen", late="before")
        self.assertEqual([report[key] for key in keys], [None, True, None, True])
        # Just after the row is in, the trial has its row and counts once, there
        _, _, _, report = self.simulate("interrupt", late="after")
        (row,) = report["machines"]["CPU"]["trials"]
        self.assertAlmostEqual(report["interrupted_cost_usd"] + row["cost_usd"], 6.1)
        self.assertAlmostEqual(report["total_cost_usd"], 10.1)
        _, _, _, report = self.simulate("interrupt", out="unseen", late="after")
        (row,) = report["machines"]["CPU"]["trials"]
        self.assertEqual((row["cost_usd"], row["cost_incomplete"]), (None, True))
        self.assertGreater(report["interrupted_cost_usd"], 0)
        self.assertEqual([report[key] for key in keys[1:]], [False, None, True])


if __name__ == "__main__":
    run_tests()
