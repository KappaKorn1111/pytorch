# Owner(s): ["module: devx"]

import contextlib
import importlib.util
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfWindows,
    TestCase,
)


HAS_MODAL = importlib.util.find_spec("modal") is not None
if HAS_MODAL:
    REPO_ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(REPO_ROOT))
    from tools.ramjet import worker

    sys.path.remove(str(REPO_ROOT))


def record(case, start, end, outcome="passed", rerun=0):
    return {
        "type": "run",
        "file": "test/test_a.py",
        "suite": "TestA",
        "case_name": case,
        "started_at": start,
        "ended_at": end,
        "outcome": outcome,
        "rerun_number": rerun,
    }


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipUnless(HAS_MODAL, "needs modal")
@instantiate_parametrized_tests
class TestWorkerSample(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_completed(self):
        rows = [
            record("test_pass", 4000, 4250),
            record("test_first", 1000, 4000),
            record("test_skip", 4250, 4255, "skipped"),
            record("test_xfail", 4255, 4300, "xfailed"),
            record("test_failure", 4300, 4500, "failed"),
            record("test_retry", 4500, 4800, rerun=1),
            record("test_repeated", 4800, 5000),
            record("test_ambiguous", 5000, 5200),
            record("test_bad_time", 5200, 5100),
            record("test_missing", 5200, None),
        ]
        ids = [("test/test_a.py", "TestA", row["case_name"]) for row in rows]
        sample = worker.Sample(Counter([*ids, ids[7]]))
        for key, row in zip(ids, rows):
            sample.record(key, row, "1/r")
        sample.record(ids[6], rows[6], "1/r")
        sample.record(
            ("test/test_a.py", "TestA", "test_other"),
            record("test_other", 0, 6000),
            "1/r",
        )
        self.assertEqual(sample.seconds(), [0.25, 0.005, 0.045])

    def test_inflight(self):
        first, second = [
            ("test/test_a.py", "TestA", case) for case in ("test_a", "test_b")
        ]
        sample = worker.Sample(Counter([first, second]))
        flight = {"started_at": 4.25, "rerun_number": 0}
        with mock.patch.object(worker.time, "time", return_value=5.5):
            self.assertEqual(sample.seconds((Path(), flight, first)), [])
            sample.record(first, record("test_a", 1000, 4200), "1/r")
            active = Path(), flight, second
            self.assertEqual(sample.seconds(active), [1.25])
            flight["rerun_number"] = 1
            self.assertEqual(sample.seconds(active), [])
            flight["rerun_number"] = 0
            sample.record(second, record("test_b", 4250, 5000), "2/s")
            self.assertEqual(sample.seconds(active), [0.75])
            # In the end a shard's sample has only the tests that ran once
            self.assertEqual(sample.by, {first: "1/r", second: "2/s"})
            self.assertEqual(sample.seconds(only=[first]), [])
            self.assertEqual(sample.seconds(only=[second]), [0.75])

    def test_reran(self):
        # The tests that may have run more than once, whatever the reports have:
        # one that run_test.py started a process for to run it again, and one
        # that two processes were handed. And the files: one where such a process
        # does not say which test it had, and one whose log says that a test's
        # command ran again
        nid, file = "test/test_a.py::TestA::test_a", "test/test_a.py"
        note = {"launch": 1, "file": file, "first": nid, "count": 1}
        retry = {**note, "retry": True}
        self.assertEqual(worker.reran([note], ()), (set(), set()))
        self.assertEqual(worker.reran([retry], ()), ({nid}, set()))
        self.assertEqual(worker.reran([{**retry, "count": 2}], ()), (set(), {file}))
        unnamed = {"file": file, "retry": True}
        self.assertEqual(worker.reran([unnamed], ()), (set(), {file}))
        handed = {**note, "target": nid}
        self.assertEqual(worker.reran([handed], ()), (set(), set()))
        self.assertEqual(worker.reran([handed, handed], ()), ({nid}, set()))
        self.assertEqual(worker.reran([], ["test_sub"]), (set(), {"test/test_sub.py"}))
        # ... one process on each backend is one run on each: a second on one
        # of them is not
        on = [{**handed, "backend": backend} for backend in ("nccl", "gloo")]
        self.assertEqual(worker.reran(on, ()), (set(), set()))
        self.assertEqual(worker.reran([*on, on[1]], ()), ({nid}, set()))
        # Every test of a file with a process that was handed a test, where a
        # launch was cut while the file ran, or where run_test.py said in the
        # launch that the file failed: a launch that only missed its target aside
        how = {"end": "stalled", "file": "test_a", "failed": {}, "subproc": []}
        for cut in (how, {**how, "end": "gave_up"}):
            self.assertEqual(worker.reran([handed], (), [cut]), (set(), {file}))
        self.assertEqual(worker.reran([note], (), [how]), (set(), set()))
        elsewhere = {**how, "file": "test_b"}
        self.assertEqual(worker.reran([handed], (), [elsewhere]), (set(), set()))
        failed = {"end": "exited", "file": None, "failed": {"test_a": ""}}
        failed["subproc"] = []
        self.assertEqual(worker.reran([handed], (), [failed]), (set(), {file}))
        self.assertEqual(worker.reran([note], (), [failed]), (set(), set()))
        missed = {**failed, "end": "missed"}
        self.assertEqual(worker.reran([handed], (), [missed]), (set(), set()))
        later = [{**failed, "failed": {}}, failed]
        self.assertEqual(worker.reran([handed], (), later), (set(), set()))
        # ... and of a file that the launch says runs each test in a process of
        # its own, as its command had it: though no process of it was handed a
        # test, or left a note at all
        each = {"subproc": ["test_a"]}
        for went in ({**how, **each}, {**failed, **each}):
            self.assertEqual(worker.reran([], (), [went]), (set(), {file}))
            self.assertEqual(worker.reran([note], (), [went]), (set(), {file}))
        # ... not in a launch where it neither failed nor ran as it was cut
        fine = {**failed, "failed": {}, **each}
        for went in (fine, {**missed, **each}, {**elsewhere, **each}):
            self.assertEqual(worker.reran([note], (), [went]), (set(), set()))

    def test_ended(self):
        # A run is the name's that may own what torchci names it. Where more than
        # one may, it is the one test's that the process which wrote it had
        # alone, as its note says: else it stays any of theirs
        a, b = (f"test/test_a.py::Test{n}::TestInner::test_x" for n in "AB")
        c = "test/test_a.py::TestC::test_c"
        may = worker.owners([a, b, c], True)
        key, other = worker.identity(a), worker.identity(c)
        self.assertEqual(may, {key: [a, b], other: [c]})
        alone = {"first": b, "count": 1}
        self.assertEqual(worker.whose(may, other, None), [c])
        self.assertEqual(worker.whose(may, key, None), [a, b])
        self.assertEqual(worker.whose(may, key, alone), [b])
        for said in ({"first": b, "count": 2}, {"first": c, "count": 1}, {"first": b}):
            self.assertEqual(worker.whose(may, key, said), [a, b], said)
        nobody = ("test/test_a.py", "X", "test_y")
        self.assertEqual(worker.whose(may, nobody, alone), [])

        def note(report, backend, **more):
            return {"launch": 1, "report": f"/r/{report}", "backend": backend, **more}

        # The names that have a run of their own, by the backend of the process
        # that wrote it, and on whichever: a run that stays more than one name's
        # is none's, and a report that no note names, or two, has no backend
        wrote = {"1/x.jsonl": {key, other}, "1/y.jsonl": {key}, "1/z.jsonl": {other}}
        notes = [note("x.jsonl", "nccl"), note("y.jsonl", "gloo", first=a, count=1)]
        found = worker.ended(wrote, notes, may)
        self.assertEqual(found, {None: {a, c}, "nccl": {c}, "gloo": {a}})
        twice = [*notes, note("y.jsonl", "mpi", first=b, count=1)]
        self.assertEqual(worker.ended(wrote, twice, may), {None: {c}, "nccl": {c}})

    @parametrize("sample", [True, False])
    def test_worker_messages(self, sample):
        tests = {"test_a": [f"test/test_a.py::TestA::test_{i}" for i in "abc"]}
        process = SimpleNamespace(pid=123, returncode=None)
        usage = SimpleNamespace(ru_utime=0, ru_stime=0)
        child = worker.Worker()
        child.fetched = True

        def launch(cmd, **kwargs):
            reports = next(
                arg.split("=", 1)[1]
                for arg in cmd
                if arg.startswith("--save-torchci-reports=")
            )
            Path(reports).mkdir(parents=True)
            rows = [record("test_a", 1000, 2000), record("test_b", 2000, 2250)]
            Path(reports, "run.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            # The process that wrote it left a note, as one that ran once does:
            # it ran no test twice, and its session ended
            notes = next(a.split("=", 1)[1] for a in cmd if "--ramjet-notes=" in a)
            note = {"report": str(Path(reports, "run.jsonl")), "retry": False}
            note |= {"repeats": False, "status": 0}
            Path(notes, "1-1").write_text(json.dumps(note))
            return process

        flight = {"started_at": 2.5, "rerun_number": 0}
        active = Path(), flight, worker.identity(tests["test_a"][2])
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.multiple(worker, ROOT=tmp, TELL_SECONDS=0),
            mock.patch.object(
                worker, "gauged", return_value=contextlib.nullcontext([])
            ),
            mock.patch.object(worker, "in_use", return_value=0),
            mock.patch.object(worker.Watch, "active_inflight", return_value=active),
            mock.patch.object(worker.modal, "Queue") as queue,
            mock.patch.object(worker.subprocess, "Popen", side_effect=launch),
            mock.patch.object(
                worker.os,
                "wait4",
                side_effect=[(0, 0, None), (0, 0, None), (123, 0, usage)],
            ),
            mock.patch.object(worker.time, "time", return_value=4.5),
        ):
            ran = child.run(3, tests, "qu-test", {}, 1, [], sample=sample)
        calls = queue.from_id.return_value.put.call_args_list
        messages = [call.args[0] for call in calls]
        self.assertEqual(len(messages[0]), 5)
        if sample:
            self.assertEqual([m[5] for m in messages[1:]], [[0.25, 2.0], [0.25, 2.0]])
            self.assertEqual(ran["sample_seconds"], [0.25])
        else:
            self.assertEqual([len(m) for m in messages], [5, 5])
            self.assertNotIn("sample_seconds", ran)


if __name__ == "__main__":
    run_tests()
