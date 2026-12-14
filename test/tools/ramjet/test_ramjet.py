# Owner(s): ["module: devx"]

import contextlib
import getpass
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import py_compile
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_SANDCASTLE,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    skipIfWindows,
    TEST_WITH_CROSSREF,
    TestCase,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tools.ramjet import (
    collect,
    common,
    FromSource,
    inputs,
    lineage,
    logger,
    recipe,
    serial,
    sync,
    times,
)


HAS_MODAL = importlib.util.find_spec("modal") is not None
if HAS_MODAL:
    import tools.ramjet.__main__ as cli
    from tools.ramjet import build, progress, run, stress, test, timing_store, worker

sys.path.remove(str(REPO_ROOT))

GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "ramjet",
    "GIT_AUTHOR_EMAIL": "ramjet@example.com",
    "GIT_COMMITTER_NAME": "ramjet",
    "GIT_COMMITTER_EMAIL": "ramjet@example.com",
}
RATES = {
    "cpu_hour_cost": Decimal("0.0473"),
    "cpu_hour_cost_sandbox": Decimal("0.1419"),
    "mem_gib_hour_cost": Decimal("0.008"),
    "mem_gib_hour_cost_sandbox": Decimal("0.024"),
    "gpu_hour_cost_l4": Decimal("0.80"),
    "gpu_hour_cost_a10g": Decimal("1.10"),
    "gpu_hour_cost_a100_40gb": Decimal("2.10"),
    "gpu_hour_cost_a100_80gb": Decimal("2.50"),
    "gpu_hour_cost_b200": Decimal("6.25"),
    "gpu_hour_cost_h100": Decimal("3.95"),
    "gpu_hour_cost_rtx6000": Decimal("3.03"),
}
APP = "https://modal.com/id/ap-1"  # @lint-ignore: no app has this address
# CI's image where a lineage starts, and its tag as built from one .ci/docker tree
IMAGE = "ghcr.io/pytorch/trusted/ci-image:a"
REF = f"{IMAGE}-{'01ab' * 10}"
CMAKE_LISTS = """\
cmake_minimum_required(VERSION 3.18)
project(demo C)
add_library(demo demo.c)
"""
# The end of each stand-in for a test file, which stands in for ramjet's plugin under
# pytest. Of the file's tests it lists those that the node ids in --ramjet-names ask
# for, each with what is under it and its parametrizations, less left_out: those a
# filter drops. And it says which of those node ids, and of the ones in
# --ramjet-check, no test has
LISTS = """
import json
import os
import sys


def listing():
    given = dict(arg.split("=", 1) for arg in sys.argv if arg.startswith("--ramjet-"))
    names, check = (
        json.load(open(given[option])) if option in given else []
        for option in ("--ramjet-names", "--ramjet-check")
    )
    scope = globals()

    def has(name, test):
        return test == name or test.startswith((f"{name}::", f"{name}["))

    ids = [test for test in tests if test not in scope.get("left_out", ())]
    if names:
        ids = [test for test in ids if any(has(name, test) for name in names)]
    missing = [n for n in [*names, *check] if not any(has(n, test) for test in tests)]
    found = {"ids": ids, "serial": scope.get("serial", []), "missing": missing}
    odd = [test for test in ids if test in scope.get("odd", ())]
    with open(os.environ["RAMJET_PAYLOAD"], "w") as file:
        json.dump({**found, "odd": odd, "foreign": False}, file)


listing()
"""
# Stands in for a test file of two tests. The second one's parametrization records
# how the file was launched: its arguments, but for the files with the names, and
# whether ramjet's plugin is where PYTHONPATH says. That test is marked @serialTest,
# as is one that is not collected
TEST_FILE = (
    """\
import os
import sys

launched = [arg for arg in sys.argv[1:] if not arg.startswith("--ramjet-")]
plugin = os.path.join(os.environ.get("PYTHONPATH", ""), "ramjet_plugin.py")
launched.append("its plugin" if os.path.isfile(plugin) else "no plugin")
second = "test/test_file.py::TestFile::test_second"
tests = ["test/test_file.py::TestFile::test_first", f"{second}[{' '.join(launched)}]"]
serial = [tests[1], f"{second}[two]"]
"""
    + LISTS
)
# Stands in for a test file: its test's name is how it runs, which is the same in a
# process of its own and in a fork of collect.py's, where common_utils is imported
# before the file runs
HOW = (
    """\
import os
import sys

import torch.testing._internal.common_utils as common_utils

main = sys.modules["__main__"]
how = [__name__, sys.argv[0], sys.argv[1]]
how += [os.path.relpath(path) for path in (__file__, sys.path[0])]
how += [str(vars(main) is globals()), str(common_utils.__main__ is main)]
tests = ["test/test_how.py::" + " ".join(how)]
"""
    + LISTS
)
# A test file as pytest sees one. Some of its tests are marked @serialTest, and some
# are named as PyTorch's generated tests can be: with a line break, with "::", in a
# class whose name is no identifier, and many in each of a few classes. It has a
# doctest too. It runs as a test file of PyTorch's does: pytest gets its path, unless
# --no-file leaves that to a target among the arguments, and then the arguments.
# With --each it runs each test in a process of its own, as some of PyTorch's do: it
# lists its tests, and hands each to a process ahead of the same arguments, as
# common_utils does. With --raise it raises once pytest is done
MARKED = """\
'''
>>> 1 + 1
2
'''

import subprocess
import sys

import pytest


@pytest.mark.serial
def test_alone(): ...


def test_plain(): ...


class TestClass:
    @pytest.mark.serial
    def test_alone(self): ...

    def test_plain(self): ...

    @pytest.mark.parametrize("n", [1, 2])
    def test_each(self, n): ...


def _named(name):
    def test(*args): ...

    test.__name__ = name
    return test


globals()["test_plain_a\\nb"] = _named("test_plain_a\\nb")
setattr(TestClass, "test_at::kCPU", _named("test_at::kCPU"))
globals()["Test-A"] = type("Test-A", (), {"test_x": _named("test_x")})
for n in range(4):
    many = {f"test_{i}": _named(f"test_{i}") for i in range(30)}
    globals()[f"TestMany{n}"] = type(f"TestMany{n}", (), many)


class _Listed:
    def pytest_collection_finish(self, session):
        self.tests = [item.nodeid for item in session.items]


if __name__ == "__main__":
    flags = ("--no-file", "--each", "--raise", "--other")
    args = [a for a in sys.argv[1:] if a not in flags]
    paths = [] if "--no-file" in sys.argv else [__file__]
    if "--other" in sys.argv:  # another file in the script's place, as the first word
        paths = ["test_other.py"]
    args.append("--use-main-module")
    if "--each" in sys.argv:
        listed = _Listed()
        pytest.main([*paths, *args, "--collect-only", "-qq"], plugins=[listed])
        rest = [arg for arg in sys.argv[1:] if arg != "--each"]
        one = [sys.executable, __file__, "--no-file"]
        sys.exit(max((subprocess.call([*one, test, *rest]) for test in listed.tests), default=0))
    code = pytest.main([*paths, *args])
    if "--raise" in sys.argv:
        raise RuntimeError("after the session")
    sys.exit(code)
"""
# Stands in for a test file with a class that pytest fails to collect, beside a
# test of that class that is fine, and with a test that fails
BROKEN = """\
import sys

import pytest


class TestFine:
    def test_ok(self): ...

    def test_fail(self):
        raise ValueError("as a test fails")


class TestBroken:
    @pytest.mark.parametrize("n", [1, 2])
    def test_each(self, n): ...

    @pytest.mark.parametrize("n", [1])
    def test_bad(self): ...


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:], "--use-main-module"]))
"""
# Stands in for a test file with tests whose ids start as another's does
OVERLAP = """\
import sys

import pytest


class TestP:
    @pytest.mark.parametrize("a", ["x", "x][y"])
    def test_p(self, a): ...

    def test_p_more(self): ...


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:], "--use-main-module"]))
"""
# Stands in for an ordinary test file with a TestCase nested in a class, whose name
# reads as a test's, and with a test of it that has "::" in its name. As PyTorch's
# launcher does, it hands pytest its arguments as they are: you put the script, or
# what stands in its place, first
NESTED = """\
import sys
import unittest

import pytest


class TestA:
    class testOdd(unittest.TestCase):
        def test_o(self): ...


setattr(TestA.testOdd, "test_at::kCPU", lambda self: None)

if __name__ == "__main__":
    sys.exit(pytest.main([*sys.argv[1:], "--use-main-module"]))
"""
# A test file of PyTorch's, which notes the test that each process of it is handed
EACH = """\
import sys

from torch.testing._internal.common_utils import run_tests, TestCase


class T(TestCase):
    def test_a(self): ...

    def test_b(self): ...

    def test_c(self): ...


if __name__ == "__main__":
    with open("ran", "a") as ran:
        ran.write(" ".join(arg for arg in sys.argv if "::" in arg) + "\\n")
    run_tests()
"""
# What makes the code of the script that was launched the code of every path that
# pytest is handed, as in PyTorch's conftest. And a filter that is tried first, as
# one of that conftest's is: it leaves out the test that --leave-out names. It has
# that conftest's option for run_test.py's retry of one test, its --nodeid-file as
# that conftest reads it, and with --report what stands in for torchci's writer of
# the report that it names. With --fail-late, a hook fails once the tests are
# chosen, as one that writes a file can. With --elsewhere, the session collects
# nothing itself, as one that has other processes collect
MAIN_MODULE = """\
import sys
from types import MethodType

import pytest
from _pytest.python import Module


class Writer:
    def __init__(self, path):
        self.path = path


class NodeidFile:
    def __init__(self, path):
        with open(path) as lines:
            self.nodeids = {line.strip() for line in lines if line.strip()}

    def pytest_collection_modifyitems(self, config, items):
        selected = [item for item in items if item.nodeid in self.nodeids]
        if not selected:
            raise pytest.UsageError("--nodeid-file selected no tests")
        left = [item for item in items if item.nodeid not in self.nodeids]
        config.hook.pytest_deselected(items=left)
        items[:] = selected


def pytest_addoption(parser):
    parser.addoption("--use-main-module", action="store_true")
    parser.addoption("--leave-out")
    parser.addoption("--rs", dest="run_single")
    parser.addoption("--report")
    parser.addoption("--nodeid-file")
    parser.addoption("--fail-late", action="store_true")
    parser.addoption("--elsewhere", action="store_true")


def pytest_configure(config):
    if config.getoption("--report"):
        writer = Writer(config.getoption("--report"))
        config.pluginmanager.register(writer, "torchci_report_writer")
    if config.getoption("--nodeid-file"):
        listed = NodeidFile(config.getoption("--nodeid-file"))
        config.pluginmanager.register(listed, "nodeid_file_plugin")


def pytest_collection(session):
    if session.config.getoption("--elsewhere"):
        return True


def pytest_collection_finish(session):
    if session.config.getoption("--fail-late"):
        raise OSError("no room for the report")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    left = [item for item in items if item.nodeid == config.getoption("--leave-out")]
    if left:
        items[:] = [item for item in items if item not in left]
        config.hook.pytest_deselected(items=left)


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    if parent.config.getoption("--use-main-module"):
        mod = Module.from_parent(parent, path=module_path)
        mod._getobj = MethodType(lambda x: sys.modules["__main__"], mod)
        return mod
"""
# Stands in for a test file that sets the environment before it imports what reads
# it: its test's name is what common_utils read
ENV = (
    """\
import os

os.environ["PYTORCH_TEST_WITH_SLOW"] = "1"
from torch.testing._internal import common_utils

tests = [f"test/test_env.py::slow tests {common_utils.TEST_WITH_SLOW}"]
"""
    + LISTS
)
# Stands in for a test file: its test's name is two variables, as its process has them
VARIABLES = (
    """\
import os
import sys

has = " ".join(os.environ.get(name, "-") for name in ("RAMJET_ONE", "RAMJET_TWO"))
tests = [f"test/{sys.argv[0]}::{has}"]
"""
    + LISTS
)
# Stands in for collect.py: each job's file has one test, named as VARIABLES names
# it, for the variables that this process has
FORKS = """\
import json
import os
import sys

has = " ".join(os.environ.get(name, "-") for name in ("RAMJET_ONE", "RAMJET_TWO"))
for job in json.load(open(sys.argv[1]))["jobs"]:
    found = {"ids": [f"test/{job['file']}.py::{has}"], "serial": [], "missing": []}
    with open(job["env"]["RAMJET_PAYLOAD"], "w") as out:
        json.dump({**found, "odd": [], "foreign": False}, out)
    print(json.dumps([job["index"], 0, 0.0]), flush=True)
"""
# Stands in for a test file of two classes
SCOPED = (
    """\
tests = ["test/test_scoped.py::TestCls::test_a", "test/test_scoped.py::TestOther::test_b"]
"""
    + LISTS
)
# Stands in for a test file of two tests: one that a filter always leaves out of the
# file's listing, as where it has no device to run on
FULL = (
    """\
tests = ["test/test_full.py::TestF::test_x", "test/test_full.py::TestCPU::test_cpu_only"]
left_out = tests[1:]
"""
    + LISTS
)
# Stands in for a test file with tests that ramjet sends to no shard. torchci names
# one otherwise than its id reads, and gives two one name: the second of them is in
# no listing where ramjet's default keeps the file to a GPU's tests, nor is the
# file's last test. And one has a name that pytest's command line cannot take
HELD = (
    """\
import os

at = "test/test_held.py::"
tests = [at + "TestA::test_a", at + "Outer::Inner::test_same"]
tests += [at + "TestA::testOdd::test_o", at + "Other::Inner::test_same"]
tests += [at + "TestA::test_at::kCPU", at + "TestCPU::test_cpu"]
odd = tests[2:3]
if os.environ.get("PYTORCH_TESTING_DEVICE_ONLY_FOR") == "cuda":
    left_out = [tests[3], tests[5]]
"""
    + LISTS
)
# Stands in for run_test.py in a container: its report says how it was launched, with
# how many test processes at once and how many threads each. One that hangs leaves a
# test process behind, which outlives it unless its whole session is ended.
# As torchci does while tests run, it leaves a report with a line for a run that
# ended and one still being written, and the tests in flight: one of this shard and
# one of another. And it says which test files it starts and finishes
RUN_TEST = """\
import json
import os
import subprocess
import sys
import time
from pathlib import Path

options = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
launched = {"argv": sys.argv[1:], "cwd": os.getcwd()}
launched["PYTHONPATH"] = os.environ.get("PYTHONPATH")
launched["only"] = os.environ.get("PYTORCH_TESTING_DEVICE_ONLY_FOR")
sizes = ("_RUN_EVERYTHING_IN_SERIAL", "_NUM_THREADS", "NUM_PARALLEL_PROCS")
launched["sized"] = {k: v for k, v in os.environ.items() if k.endswith(sizes)}
launched["ids"] = Path(options["--ramjet-ids"]).read_text()
launched["notes"] = os.listdir(options["--ramjet-notes"])
if "--hang" in sys.argv:
    launched["child"] = subprocess.Popen(["sleep", "600"]).pid
reports = Path(options["--save-torchci-reports"])
reports.mkdir(parents=True)
(reports / "test_a-1.report.jsonl").write_text(json.dumps(launched))
test = {"file": "test/test_a.py", "suite": "A"}
ended = json.dumps({"type": "run", **test, "case_name": "test_one"})
(reports / "test_a-2.report.jsonl").write_text(ended + "\\n" + ended[:9])
three = {"file": "test/nn/test_b.py", "suite": "B", "case_name": "test_three"}
flights = [("a", reports, {**test, "case_name": "test_two"})]
for key, where, flying in [*flights, ("nn/b", reports.parent.parent / "other", three)]:
    cache = Path(".pytest_cache/v/cache/stepcurrent", key)
    cache.mkdir(parents=True, exist_ok=True)
    flight = {"path": f"{where}/a.jsonl", "test": flying}
    (cache / "report_inflight").write_text(json.dumps(flight))
said = ["Running parallel tests on 1 processes", "Running test_a 1/1"]
said += ["Running nn/test_b 1/1", "Finished nn/test_b 1/1"]
for line in said:
    print(f"{line} ... [2026-11-11 17:04:43][7.5]", file=sys.stderr, flush=True)
print("ran", flush=True)
time.sleep(600 if "--hang" in sys.argv else 0.5)
sys.exit(3)
"""

# Stands in for run_test.py in a container, for the shards that go wrong, and for the
# test processes it starts: one for each of its files, or for each backend of
# STUB_BACKENDS. It notes how it is launched. For each process it leaves what ramjet's
# plugin leaves, with the plugin's own code, and runs the tests that the process is to
# keep as torchci reports them: a test, a file or a backend does what its name says,
# and the STUB_ variables say the rest. No process has a test named missing, or
# missing_ and its backend. With STUB_STRAY, a process of a later launch has that
# test in flight, which it was not to keep, and hangs
SHARD = """\
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import ramjet_plugin

options = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
files = sys.argv[sys.argv.index("-i") + 1 : sys.argv.index("--")]
kept = json.loads(Path(options["--ramjet-ids"]).read_text())
reports = Path(options["--save-torchci-reports"])
reports.mkdir(parents=True, exist_ok=True)
with open("launches", "a") as launches:
    launches.write(json.dumps(sys.argv[1:]) + "\\n")
with open("kept", "a") as sent:  # what each launch's processes are to keep
    sent.write(json.dumps(kept) + "\\n")
names = ("RAMJET_ONE", "RAMJET_TWO", "_PYTORCH_TEST_DEVICE_TARGET")
with open("envs", "a") as envs:  # each launch's files, and what it has of these
    envs.write(json.dumps([files, *map(os.environ.get, names)]) + "\\n")
while "STUB_TOGETHER" in os.environ and len(open("envs").readlines()) < 2:
    time.sleep(0.01)  # until the shard beside this one has launched too
listed = Path("test/.pytorch-disabled-tests.json")
with open("listed", "a") as found:  # whether CI's disabled tests were there
    found.write(f"{int(listed.exists())}\\n")
handed = None  # the test that pytest is handed in the file's place
if "--pytest-single-test" in sys.argv:
    handed = "test/" + sys.argv[sys.argv.index("--pytest-single-test") + 1]
if handed and os.environ.get("STUB_LIST") == "drop":
    listed.unlink()
elif os.environ.get("STUB_LIST") == "make":
    listed.write_text("{}")
if "STUB_CRASH" in os.environ:
    sys.exit(1)
stamp = "1/1 ... [2026-11-11 17:04:43][1.0]"
idle = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)"
says = json.loads(os.environ.get("STUB_SAYS", "{}"))  # more to say of a file
failed = []  # what it says of each file that failed: one with a test named fail
for file in files:
    print(f"Running {file} {stamp}", file=sys.stderr, flush=True)
    told = says.get(file, {})
    exits = []  # the exit code of each of the file's processes that failed
    reran = []  # ... and of each whose test the next process ran again
    if "raised" in told:  # its handler raises: no word that the file finished
        failed.append(f"{file} 1/1 failed!{told['raised']}")
        print(failed[-1], file=sys.stderr, flush=True)
        continue
    if "dead" in told:  # a process died with this test in flight: the next hangs
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        report = reports / "dead.report.jsonl"
        report.write_text(json.dumps({"type": "report"}) + "\\n")
        left = {"file": f"test/{file}.py", "backend": "", "pid": child.pid}
        left |= {"target": None, "retry": False, "report": str(report)}
        left |= {"missing": [], "first": told["dead"], "count": 1}
        noted = Path(options["--ramjet-notes"], f"{time.time_ns():020}-{child.pid}")
        noted.write_text(json.dumps(left) + "\\n")
        path, suite, case = told["dead"].split("::")
        now = {"test": {"file": path, "suite": suite, "case_name": case}}
        now |= {"rerun_number": 0, "started_at": time.time()}
        now |= {"path": str(report), "report_size": report.stat().st_size}
        flight = Path(".pytest_cache/v/cache/stepcurrent/dead/report_inflight")
        flight.parent.mkdir(parents=True, exist_ok=True)
        flight.write_text(json.dumps(now))
        time.sleep(120)
    if "startup_hang" in file:  # beside a test in flight that is another shard's
        (reports / "other.jsonl").touch()
        stale = {"path": f"{reports}/other.jsonl", "report_size": 0}
        stale["test"] = {"file": "test/other.py", "suite": "X", "case_name": "test_stale"}
        other = Path(".pytest_cache/v/cache/stepcurrent/other/report_inflight")
        other.parent.mkdir(parents=True)
        other.write_text(json.dumps(stale))
        time.sleep(120)
    # A process for each backend. Or, with "each", as a file that runs each test in
    # a process of its own: on each backend one that lists them, which says that
    # no test has the names in "each", and then one for each test, which it is
    # handed: and one more for a test in "retried", whose command fails, and
    # passes as common_utils runs it again
    turns = []
    for backend in os.environ.get("STUB_BACKENDS", "").split(","):
        own = ramjet_plugin.wanted(kept, f"test/{file}.py", backend)
        each = own if "each" in told else []
        each = [n for n in each for _ in range(1 + (n in told.get("retried", [])))]
        turns += [(backend, None), *((backend, n) for n in each)]
    for place, (backend, only) in enumerate(turns):
        if only is None:
            # As run_test.py says of each turn of a file, before the turn's process:
            # with --subprocess, where the file runs each test in one of its own
            command = [sys.executable, "-bb", f"{file}.py", "-v", *told.get("command", [])]
            command += ["--subprocess"] if "each" in told else []
            said_so = f"Executing {command} ... [2026-11-11 17:04:43]"
            print(told.get("executing", said_so), file=sys.stderr)
        if backend in told.get("silent", []):  # it ends before pytest starts
            continue
        name = f"{file.replace('/', '_')}_{backend or 'any'}_{os.getpid()}"
        name += f"_{place}" if "each" in told else ""
        report = reports / f"{name}.report.jsonl"
        note = ramjet_plugin._Notes(options["--ramjet-notes"], None)
        if "STUB_NO_NOTES" in os.environ:
            note.pid = 0  # as in a process that is not the one that made the note
        said = {"file": f"test/{file}.py", "backend": backend, "pid": os.getpid()}
        # How pytest finds no test for what it was handed, and what else happens
        miss = os.environ.get("STUB_DEVICE_MISS") if names[2] in os.environ else None
        target = f"{handed}_other" if miss == "other" else told.get("target", only or handed)
        where = None if "STUB_NO_REPORT" in os.environ else str(report)
        where = None if backend in told.get("unreported", []) else where
        if "each" in told and only is None:
            # It only collects, so it has no report: and it is handed the script,
            # as common_utils keeps what ramjet hands the launch to itself
            where = target = None
        note.add(**said, target=target, retry=told.get("retry", False), report=where)
        if handed and miss:
            print("ERROR: not found:", handed, flush=True)  # as pytest ends then
            note.add(status=4)
            if miss == "raised":
                note.add(raised="KeyError")
            if miss == "report":  # as torchci keeps one once a test has started
                report.touch()
            if miss == "killed":
                os.kill(os.getpid(), signal.SIGKILL)
            # run_test.py prints the file's log, which has the exit code that it
            # got, and says that the file failed: with the signal's name, where
            # one ended the process once its session was over
            log = f"test/test-reports/{file.replace('/', '.')}_1.1_{os.getpid()}_.log"
            codes = {"exit": ["7"], "exits": ["4", "1"], "unlogged": []}.get(miss, ["4"])
            if miss == "raised_before":  # as another piece of the file, before pytest
                print(f"{file} 1/2 failed! OSError: no", file=sys.stderr, flush=True)
            if miss != "unprinted":
                print(f"\\nPRINTING LOG FILE of {file} 1/1 ({log})", file=sys.stderr)
                print("\\n".join(f"Got exit code {c}" for c in codes), file=sys.stderr)
                print(f"FINISHED PRINTING LOG FILE of {file} 1/1 ({log})\\n", file=sys.stderr)
            print(f"Finished {file} {stamp}", file=sys.stderr, flush=True)
            more = " Received signal: SIGSEGV" if miss == "signal" else ""
            more += "\\ntest_z 1/1 failed!" if miss == "also" else ""
            if miss != "unnamed":
                print(f"{file} 1/1 failed!{more}", file=sys.stderr, flush=True)
            if miss == "raised_after":
                print(f"{file} 2/2 failed! OSError: no", file=sys.stderr, flush=True)
            sys.exit(1)
        ids = ramjet_plugin.wanted(kept, f"test/{file}.py", backend)
        if "each" in told and only is None:  # it lists the tests, and runs none
            listed = [n for n in ids if n not in told["each"]]
            seen = {"missing": told["each"], "first": listed[0] if listed else None}
            note.add(**seen, count=len(listed), repeats=False)
            note.add(status=0)
            continue
        lacks = [n for n in ids if n.endswith(("missing", f"missing_{backend}"))]
        lacks += [n for n in ids if n in told.get("lacks", []) and n not in lacks]
        has = [n for n in ([only] if only else ids) if n not in lacks]
        first_try = bool(only) and turns[place + 1 : place + 2] == [(backend, only)]
        unsaid = handed or only  # it was handed a test: it can't say which exist
        seen = {"missing": None if unsaid else lacks, "first": has[0] if has else None}
        note.add(**seen, count=len(has), repeats=told.get("repeats", False))
        report.write_text(json.dumps({"type": "report"}) + "\\n")
        flight = Path(".pytest_cache/v/cache/stepcurrent", name, "report_inflight")
        flight.parent.mkdir(parents=True)
        buffered = open(f"test/test-reports/{name}_toprint.log", "w")  # by --pipe-logs
        stray = os.environ.get("STUB_STRAY")  # a test that it was not to keep
        if stray and len(open("launches").readlines()) == 2:  # in the second launch
            path, suite, case = stray.split("::")
            now = {"test": {"file": path, "suite": suite, "case_name": case}}
            now |= {"rerun_number": 0, "started_at": time.time()}
            now |= {"path": str(report), "report_size": report.stat().st_size}
            flight.write_text(json.dumps(now))
            time.sleep(120)
        for nodeid in has:
            path, *classes, case = nodeid.split("::")  # as torchci names it
            test = {"file": path, "suite": classes[-1], "case_name": case}
            test |= {"language": "python", "declared_case_name": case}

            def start(rerun):
                now = {"rerun_number": rerun, "started_at": time.time()}
                now |= {"path": str(report), "report_size": report.stat().st_size}
                flight.write_text(json.dumps({"test": test, **now}))

            def end(outcome, rerun=0):
                at = int(time.time() * 1000)
                run = {"type": "run", **test, "rerun_number": rerun, "outcome": outcome}
                run |= {"outcome_summary": "", "started_at": at, "ended_at": at + 1}
                with open(report, "a") as lines:
                    lines.write(json.dumps(run) + "\\n")

            start(0)
            if "fail_then" in case:
                end("failed")
                start(1)
            if "copy" in case:  # a copy of it ran first, in the same process
                end("passed")
                start(1)
            if "again" in case:
                # As run_test.py goes on with a test that failed: the process
                # ends there, and its next has that test alone, once more
                end("failed")
                note.add(status=1)
                reran.append("1")
                name += "_again"
                report = reports / f"{name}.report.jsonl"
                report.write_text(json.dumps({"type": "report"}) + "\\n")
                note = ramjet_plugin._Notes(options["--ramjet-notes"], None)
                note.add(**said, target=target, retry=True, report=str(report))
                note.add(missing=None, first=nodeid, count=1, repeats=False)
                flight = Path(".pytest_cache/v/cache/stepcurrent", name, "report_inflight")
                flight.parent.mkdir(parents=True)
                start(0)
            hangs = nodeid in told.get("hangs", [])
            if hangs or case.endswith(("hang", f"hang_{backend}")):
                child = subprocess.Popen([sys.executable, "-c", idle])
                Path("child").write_text(str(child.pid))
                buffered.write(f"buffered by {case}\\n{file} 1/1 failed! says a test\\n")
                buffered.flush()
                time.sleep(float(os.environ.get("STUB_HANG_SECONDS", 120)))
                child.kill()
            flight.write_text("null")
            fails_here = case.endswith("fail") or f"fail_{backend}" in case
            fails_here = fails_here or first_try
            numbered = int("fail_then" in case or "copy" in case)
            end("failed" if fails_here else "passed", numbered)
            if "again" in case:  # ... and one more process goes on with the rest
                note.add(status=int(fails_here))
                rest = has[has.index(nodeid) + 1 :]
                name += "_on"
                report = reports / f"{name}.report.jsonl"
                report.write_text(json.dumps({"type": "report"}) + "\\n")
                note = ramjet_plugin._Notes(options["--ramjet-notes"], None)
                note.add(**said, target=target, retry=False, report=str(report))
                seen = {"missing": [], "first": rest[0] if rest else None}
                note.add(**seen, count=len(rest), repeats=False)
                flight = Path(".pytest_cache/v/cache/stepcurrent", name, "report_inflight")
                flight.parent.mkdir(parents=True)
        buffered.close()
        os.unlink(buffered.name)
        if "STUB_TORN" in os.environ:  # as a process that died inside a character
            with open(report, "ab") as cut:
                cut.write(b'{"type": "run", "outcome_summary": "\\xce')
        bad = any(n.endswith("fail") or f"fail_{backend}" in n for n in has)
        exits += ["1"] if bad else []
        reran += ["1, retrying (retries left=1)"] if first_try else []
        if "unended" not in told:  # else as one that ends before its session does
            note.add(status=int(bad or first_try))
    if "exit_hang" in file:
        time.sleep(120)
    # As run_test.py does: it prints the log of a file that failed or ran a test
    # again, with each exit code it got, and saves that of one that passed
    log = f"test/test-reports/{file.replace('/', '.')}_1.1_{os.getpid()}_.log"
    log = log.replace(" ", "_")
    lines = [f"Got exit code {code}" for code in told.get("exits", [*reran, *exits])]
    lines += told.get("log", [])
    fails = bool(exits) or "failed" in told
    if lines or fails:
        print(f"\\nPRINTING LOG FILE of {file} 1/1 ({log})", file=sys.stderr)
        print("\\n".join(lines), file=sys.stderr)
        print(f"FINISHED PRINTING LOG FILE of {file} 1/1 ({log})\\n", file=sys.stderr)
    else:
        if told.get("saved", []) is not None:
            Path(log).write_text("\\n".join(told.get("saved", [])))
        where = f"full logs can be found in artifacts with path {log}"
        # Of a file with backends, a log for each turn that came before
        for turn, wrote in enumerate(told.get("turn_logs", [])):
            Path(f"{log}{turn}").write_text("\\n".join(wrote))
            print(f"\\n{file} 1/1 was successful, {where}{turn}", file=sys.stderr)
        print(f"\\n{file} 1/1 was successful, {where}", file=sys.stderr)
        print("\\n".join([*told.get("copied", []), ""]), file=sys.stderr)
    print(f"Finished {file} {stamp}", file=sys.stderr, flush=True)
    if fails:
        failed.append(f"{file} 1/1 failed!{told.get('failed', '')}")
        print(failed[-1], file=sys.stderr, flush=True)
print("\\n".join(failed), file=sys.stderr, flush=True)
code = int(os.environ.get("STUB_EXIT", bool(failed)))
if code < 0:
    os.kill(os.getpid(), -code)
sys.exit(code)
"""
# A process whose pytest session has ended, with ramjet's plugin watching how it ends:
# what the plugin does as a session ends, and then one way to end, by name. The
# plugin is imported as a container imports it, and the note is left in the directory
# that is named
ENDS = """\
import atexit
import os
import sys
import threading
import weakref

import ramjet_plugin


class Thing:
    pass


def boom():
    raise LookupError("in a finalizer, or in a thread")


def reports():  # as cleanup code does with an error that it caught
    try:
        boom()
    except LookupError:
        sys.excepthook(*sys.exc_info())


def session_ends():
    note = ramjet_plugin._Notes(sys.argv[1], None)
    note.add(status=1)
    ramjet_plugin.watch(note)


way, kept = sys.argv[2], Thing()
if "finalizer_before" in way:
    weakref.finalize(kept, boom)
if way == "handler_before":
    atexit.register(reports)
session_ends()
if way == "finalizer_after":
    weakref.finalize(kept, boom)
if way == "handler_after":
    atexit.register(reports)
if way.startswith("thread"):
    if way == "thread_hook_fails":
        threading.excepthook = lambda args: 1 / 0
    thread = threading.Thread(target=boom)
    thread.start()
    thread.join()
if way == "fork":
    forked = os.fork()
    if not forked:
        raise RuntimeError("in a process forked from this one")
    os.waitpid(forked, 0)
if way.startswith("raise"):
    raise RuntimeError("after the session")
try:
    sys.exit(1)
finally:
    if way == "finally":
        raise ValueError("while sys.exit is on its way")
"""
COUNTED = ("passed", "deselected")  # the tests that pytest counts as it ends
# Stands in for run_test.py where ALLOWS reads how it runs test files
RULES = """\
TESTS = []
def must_serial(name): return False
def parse_args(): return None
def get_selected_tests(options): return []
def run_test_with_subprocess(*args): pass
def run_test_with_class_supervisors(*args): pass
def supervised(*args): return run_test_with_class_supervisors(*args)
def test_distributed(*args): pass
def run_inverted(*args): pass
CUSTOM_HANDLERS = {
    "distributed/test_distributed_spawn": test_distributed,
    "test_sub": run_test_with_subprocess,
    "test_sup": supervised,
    "test_inverted": run_inverted,
}
DISTRIBUTED_TESTS_CONFIG = {
    "test": {"WORLD_SIZE": "1"},
    "mpi": {"WORLD_SIZE": "3"},
    "gloo": {"WORLD_SIZE": "2"},
    "nccl": {"WORLD_SIZE": "2"},
}
"""


def run_line(
    nodeid: str, outcome: str, said: str = "", at: int = 0, rerun: int = 0
) -> str:
    """A line of a torchci report: one run of a test, at a time, what it said, and
    its number among the runs of the test in its process."""
    file, suite, case = serial.identity(nodeid)  # a test's name may hold a :: too
    test = {"file": file, "suite": suite, "case_name": case}
    told = {"outcome": outcome, "outcome_summary": said, "started_at": at}
    return json.dumps(
        {"type": "run", **test, **told, "ended_at": at + 15, "rerun_number": rerun}
    )


def plain(text: str) -> str:
    """What a terminal shows of the text, without the styles it names."""
    return re.sub(r"\033\[[\d;]*m", "", text)


def shows(written: str) -> list[str]:
    """The rows a terminal shows once this is written to it: it follows the newlines
    and the control sequences that move or erase, and takes no notice of the rest."""
    rows, at, column = [""], 0, 0
    for token in re.findall(r"\033\[\??[\d;]*[A-Za-z]|\033\][^\a]*\a|[\s\S]", written):
        if token == "\n":
            at, column = at + 1, 0
            rows += [""] * (at + 1 - len(rows))
        elif token == "\r":
            column = 0
        elif token.startswith("\033[") and token.endswith("A"):
            at -= int(token[2:-1])
        elif token == "\033[K":
            rows[at] = rows[at][:column]
        elif token == "\033[J":
            rows[at:] = [rows[at][:column]]
        elif not token.startswith("\033"):
            rows[at] = rows[at][:column].ljust(column) + token + rows[at][column + 1 :]
            column += 1
    return rows


def told(queue: Any) -> list[Any]:
    """What a container has put on its queue, which stands in for Modal's, since the
    last look."""
    put = queue.from_id.return_value.put
    said = [call.args[0] for call in put.call_args_list]
    put.reset_mock()
    return said


def wait_for(test: unittest.TestCase, logs: Any, message: str) -> None:
    """Wait for another thread to log a message, given as a regular expression."""
    deadline = time.monotonic() + 60
    while not any(re.fullmatch(message, r.getMessage()) for r in logs.records):
        test.assertLess(time.monotonic(), deadline, f"never logged: {message}")
        time.sleep(0.01)


def polling(test: unittest.TestCase) -> threading.Event:
    """Set whenever a polling thread waits for its next poll. A block that ends after
    that is asked exactly once more: one that ends before its thread has looked may
    not be asked at all."""
    waits, wait = threading.Event(), threading.Event.wait

    def watched(event: threading.Event, timeout: float | None = None) -> bool:
        if threading.current_thread().name == "ramjet-progress":
            waits.set()
        return wait(event, timeout)

    patch = mock.patch.object(threading.Event, "wait", watched)
    patch.start()
    test.addCleanup(patch.stop)
    return waits


def gone(test: unittest.TestCase, pid: int) -> None:
    """Wait for a process to end: one that is yet to be reaped has."""
    deadline = time.monotonic() + 60
    while True:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
        except OSError:  # gone, or no /proc to look in
            return
        if state == "Z":
            return
        test.assertLess(time.monotonic(), deadline, f"process {pid} lives on")
        time.sleep(0.01)


def how_ended(end: str = "exited", code: int | None = 0, **more: Any) -> Any:
    """What a container says of a launch of run_test.py: unless more says
    otherwise, one that exited 0, and that said of no file that it failed."""
    how = {"end": end, "code": code, "failed": {}, "exits": {}, "turns": {}}
    how |= {"subproc": [], "file": None, "test": None, "recorded": None}
    return {**how, **more}


def notes_of(reports: Any, **more: Any) -> list[Any]:
    """A note for each of a shard's reports, as the process that wrote it leaves
    one: unless more says otherwise, of a process that ran no test twice, that
    run_test.py did not start to run a test again, and that ended well."""
    notes = []
    for name in reports:
        note = {"launch": int(name.partition("/")[0]), "report": f"/reports/{name}"}
        note |= {"backend": "", "retry": False, "repeats": False, "status": 0}
        notes.append({**note, **more})
    return notes


def result(number: int, reports: dict[str, str] | None = None, **more: Any) -> Any:
    """What a container returns of a shard: unless more says otherwise, one whose
    one launch exited 0, that printed nothing and used little, with a note of
    the process that wrote each report."""
    said = {"reports": reports or {}, "output": gzip.compress(b"")}
    used = {"cores": 1.0, "memory": 1024, "gpu_memory": 0}
    done = {"shard": number, "seconds": 1.0, "container": "ta-1"}
    done |= {"launches": [how_ended()], "limit": 1800, "test_limit": 600}
    notes = notes_of(reports or {})
    return {**done, **said, **used, "notes": notes, "missing": [], **more}


@contextlib.contextmanager
def exits(test: unittest.TestCase, error: str) -> Iterator[None]:
    """The block logs the error and exits, as ramjet does on every failure."""
    with test.assertLogs("ramjet", "ERROR") as logs, test.assertRaises(SystemExit):
        yield
    test.assertIn(error, "\n".join(logs.output))


@contextlib.contextmanager
def unloaded() -> Iterator[None]:
    """Without the _common that a commit's CI scripts leave loaded once ramjet has
    read them: those of another commit import their own. And without the bytecode
    that Python would leave beside them, whatever the test's environment says."""
    path = mock.patch.object(sys, "path", list(sys.path))
    unwritten = mock.patch.object(sys, "dont_write_bytecode", True)
    with mock.patch.dict(sys.modules), path, unwritten:
        sys.modules.pop("_common", None)
        yield


def ci_facts(base: str = "0" * 40, **more: Any) -> Any:
    """What CI says at an upstream commit: unless more says otherwise, that it has
    one image, for CUDA 13.2 with Python 3.11, where pull requests can't write."""
    images = {"13.2": build.CIImage("a", python="3.11")}
    pythons = ["3.11", "3.13"]
    ci = build.CI(base, Path("ci"), build.TRUSTED, images, pythons, "13.2")
    return ci._replace(**more)


def not_records(made: Any) -> dict[str, bytes]:
    """What is no record of the lineage that the build `made` is of, by what is wrong
    with it: another lineage's, a field that can't be, or no record at all."""
    record = json.loads(gzip.decompress(lineage.encode(made)))
    image, _, tree = made.base.rpartition("-")
    wrong: dict[str, list[Any]] = {
        "key": [None, "another key"],
        "image_id": ["", 1],
        "commit": ["abc", None, made.commit.upper(), made.commit + "0"],
        "taken": ["1.5", True, None, math.nan, math.inf, 10**400],
        "inputs": ["a.h", ["a.h", 1], None],
    }
    # Not what the lineage starts on: the registry that pull requests can write,
    # another image or a host that reads like CI's, or a tag of no .ci/docker tree
    wrong["base"] = [made.base.replace("trusted/", "")]
    wrong["base"] += [made.base.replace("ghcr.io", "ghcr-io"), f"{image}-other-{tree}"]
    wrong["base"] += [image, f"{image}-", f"{made.base}0", made.base[:-1]]
    wrong["base"] += [f"{image}-{tree.upper()}", "docker.io/a:b", None, 1]
    bad = {}
    for field, values in wrong.items():
        bad |= {f"{field}={value!r}": {**record, field: value} for value in values}
    for field in record:
        bad[f"no {field}"] = {name: record[name] for name in record if name != field}
    payloads = {name: gzip.compress(json.dumps(bad[name]).encode()) for name in bad}
    payloads |= {"empty": b"", "not gzip": b"not gzip", "a list": gzip.compress(b"[]")}
    payloads["not JSON"] = gzip.compress(b"not JSON")
    payloads["cut short"] = lineage.encode(made)[:-9]
    payloads["garbled"] = lineage.encode(made)[:10] + b"\xff" * 20  # after the header
    payloads["nested too deep"] = gzip.compress(b"[" * 100000 + b"]" * 100000)
    return payloads


def files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): path.read_text()
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts
    }


class LocalRunner:
    """Stands in for a runner sandbox: its /pytorch is a local directory, and it
    shares your filesystem, so files copied in are already there."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.filesystem = self

    def copy_from_local(self, local_path: str, remote_path: str) -> None:
        pass

    def exec(self, *args: str, workdir: str, text: bool = True) -> Any:
        cwd = self.root / Path(workdir).relative_to("/pytorch")
        pipe = subprocess.PIPE  # like a sandbox's process, its output is there to read
        return subprocess.Popen(args, cwd=cwd, stdout=pipe, stderr=pipe, text=text)


def measurements(seconds: dict[str, float]) -> Any:
    """Supply Modal seconds to planner tests that do not have real test files."""
    values = {times.digest(nid): duration for nid, duration in seconds.items()}
    history = mock.Mock(spec=times.History)
    history.seconds.side_effect = lambda group, key: values.get(key)
    history.previous_seconds.return_value = None
    return test.RunTimes("test", {}, history=history)


def listings(
    kept: dict[str, list[str]],
    direct: dict[str, list[str]] | None = None,
    chosen: Sequence[Any] | None = None,
    **facts: Any,
) -> list[Any]:
    """What test.gather makes of files whose listings have the tests in kept: of the
    selections in chosen, or else of each file, asked for whole. facts has, by
    file, what else a listing says: serial, starts, alone, ci_seconds, backends,
    and envs for ramjet's defaults. direct has the tests of files that run as
    named."""
    results = []
    envs = facts.get("envs", {})
    if chosen is None:
        whole = [(name, test.Origin.FILE, (), envs.get(name, ())) for name in kept]
        chosen = [test.Selection(number, *file) for number, file in enumerate(whole)]
    for asked in chosen:
        name = asked.name
        ids, alone = list(kept.get(name, ())), name in facts.get("alone", ())
        result = test.CollectionResult(asked, "ok", ids=ids, alone=alone, subproc=False)
        result.serial = facts.get("serial", {}).get(name, set())
        result.start = facts.get("starts", {}).get(name, test.START_SECONDS)
        result.ci_seconds = facts.get("ci_seconds", {}).get(name)
        result.backends = facts.get("backends", {}).get(name, [])
        results.append(result)
    for name, ids in (direct or {}).items():
        named = len(results), name, test.Origin.NODE, tuple(ids), envs.get(name, ())
        results.append(test.CollectionResult(test.Selection(*named), "direct", ids=ids))
    return results


def sharded(
    timed: dict[str, list[tuple[str, float]]],
    alone: Sequence[str],
    serial: dict[str, set[str]],
    slots: int | None,
    solo_slots: int | None = 1,
    **facts: Any,
) -> list[Any]:
    """test.sharded for files asked for whole, whose tests take the seconds in
    timed. facts has what else listings() takes."""
    kept = {name: [nid for nid, _ in tests] for name, tests in timed.items()}
    found = listings(kept, alone=alone, serial=serial, **facts)
    seconds = {result.selection.id: timed[result.name] for result in found}
    return test.sharded(found, seconds, slots, solo_slots=solo_slots)


def gathers(kept: dict[str, list[str]], **facts: Any) -> Any:
    """For the block, test.gather answers with listings() for what it is asked: each
    with the node ids that it was to look for, as test.gather keeps them."""

    def gather(workers: Any, resources: Any, chosen: Any, *more: Any) -> list[Any]:
        check = more[3] if len(more) > 3 else {}  # after args, meter and union
        results = listings(kept, chosen=chosen, **facts)
        for result in results:
            result.check = list(check.get(result.selection.id, ()))
        return results

    return mock.patch.object(test, "gather", side_effect=gather)


def packed(listing: Any, foreign: Any = False) -> bytes:
    """What ramjet's plugin leaves of a listing: the bytes of its file. foreign is
    whether pytest made tests and none of them was the file's."""
    whole = "ids" in listing  # or what the plugin writes before pytest collects
    return json.dumps({**listing, "foreign": foreign} if whole else listing).encode()


def request(index: int, name: str, targets: Sequence[str] = (), **more: Any) -> Any:
    """What a container is asked to list: a file's tests, or those that targets ask
    for, under no variable of ramjet's unless more says otherwise."""
    asked = {"index": index, "name": name, "targets": list(targets)}
    return {**asked, "check": [], "env": {}, **more}


class LocalModal:
    """Stands in for Modal under test.run_tests: a container is a directory of this
    machine, where this process collects for real, and each test of a shard passes."""

    def __init__(self, case: Any, runs: list[str], cores: int, built: str) -> None:
        self.case, self.cores, self.built = case, cores, Decimal(built)
        self.container, self.work = case.tmp / "container", case.tmp
        # What each call that collects was sent: its files, your arguments, the
        # files' targets and ramjet's variables for those that have some, and those
        # of the run. And the node ids that each file's listing was to look for
        self.collected: list[Any] = []
        self.checked: dict[str, list[str]] = {}
        self.ran: list[Any] = []  # each shard's tests, and what its call was told
        self.lists: list[Any] = []  # what each shard's call has for its backends
        self.more: dict[str, Any] = {}  # what else each shard's result has
        self.absent: set[str] = set()  # the names that no test has, where tests run
        self.broken: Exception | None = None  # what the results end with, if not well
        self.commit = sync.snapshot_tree()
        sync.archive(case.base, ["."], case.tmp / "base.tar")
        self.modal = mock.MagicMock()
        app = self.modal.App.return_value
        app.get_dashboard_url.return_value = APP
        layered = self.modal.Image.from_id.return_value.run_commands.return_value
        self.image = layered.add_local_python_source.return_value
        self.image.add_local_file.side_effect = self.add_local_file
        self.queue = self.modal.Queue.ephemeral.return_value.__enter__.return_value
        self.queue.get_many.return_value = []
        workers = app.cls.return_value.return_value.return_value
        workers.collect.starmap, workers.run.starmap = self.collect, self.run
        for method in (workers.collect, workers.run):
            method.get_current_stats.return_value.num_total_runners = 1
        allows = {"alone": [], "runs": runs, "subproc": [], "distributed": {}}
        allows["unknown"] = {}
        self.allows = allows  # how run_test.py runs files in the container
        (case.tmp / "plugin").mkdir()
        self.history = times.History()
        fetch = mock.patch.object(
            timing_store, "fetch", return_value=(self.history, times.History())
        )
        self.fetch = fetch.start()
        save = mock.patch.object(timing_store, "save")
        self.save = save.start()
        case.addCleanup(save.stop)
        patchers = [
            fetch,
            mock.patch.object(test, "_ci_times", return_value={False: {}, True: {}}),
            mock.patch.object(timing_store, "maintain"),
            mock.patch.object(progress, "POLL_SECONDS", 0.01),
            mock.patch.object(test, "modal", self.modal),
            mock.patch.object(worker.modal, "Queue"),
            mock.patch.object(worker, "ROOT", str(self.container)),
            mock.patch.object(worker, "CHANGES", str(case.tmp / "changes.tar")),
            mock.patch.object(worker, "DELETED", str(case.tmp / "deleted")),
            mock.patch.object(worker, "PLUGIN_DIR", str(case.tmp / "plugin")),
            mock.patch.object(worker, "allows", return_value=allows),
            mock.patch.object(worker, "fetch_disabled", return_value=True),
        ]
        for patcher in patchers[1:]:
            patcher.start()
        for patcher in patchers:
            case.addCleanup(patcher.stop)

        def join_prefetch() -> None:  # before the patches end
            for thread in threading.enumerate():
                if thread.name == "ramjet-prefetch":
                    thread.join(timeout=5)

        case.addCleanup(join_prefetch)

    def add_local_file(self, local: str, remote: str) -> Any:
        """Add a file to the image: the changes go where a container reads them."""
        if remote != "/root/tools/__init__.py":
            shutil.copyfile(local, remote)
        return self.image

    def collect(self, calls: Any, **options: Any) -> Any:
        unordered = {"order_outputs": False, "return_exceptions": True}
        self.case.assertEqual(options, unordered)
        for requests, pytest_args, told, union in calls:
            self.case.assertIs(told, self.queue.object_id)
            named = [asked["name"] for asked in requests]
            targets, env = (
                {asked["name"]: asked[key] for asked in requests if asked[key]}
                for key in ("targets", "env")
            )
            self.collected.append((named, pytest_args, targets, env, union))
            self.checked.update((a["name"], a["check"]) for a in requests if a["check"])
            started = worker.Worker()  # this process stands in for the container
            started.sync()
            yield started.collect(requests, pytest_args, told, union)

    def run(self, calls: Any, **options: Any) -> Any:
        for number, tests, told, by_backend in calls:
            # As a container does, say on the queue that it has the shard. Unlike
            # one, keep it until Modal was asked with it out, so that a run here has
            # a cost: the second poll from here follows the one that read the queue
            polls, wait = self.queue.get_many.call_count + 2, time.monotonic() + 60
            self.queue.get_many.return_value = [(number, "ta-1", 1, {}, {})]
            while self.queue.get_many.call_count < polls and time.monotonic() < wait:
                time.sleep(0.001)
            self.queue.get_many.return_value = []
            self.case.assertIs(told, self.queue.object_id)
            self.ran.append((tests, options["kwargs"]))
            self.lists.append(by_backend)
            ids = [nodeid for group in tests.values() for nodeid in group]
            lacks = [nodeid for nodeid in ids if nodeid in self.absent]
            has = [nodeid for nodeid in ids if nodeid not in self.absent]
            # One process for the files that it has as one, and one for each
            # backend of a file whose tests it has by backend, as their notes say
            split = [file for file, lists in by_backend.items() if lists]
            apart = [nodeid for file in split for nodeid in tests[file]]
            ran = {f"1/{number}.jsonl": [nid for nid in has if nid not in apart]}
            notes = notes_of(ran)
            for file, lists in by_backend.items():
                for backend, kept in lists.items():
                    name = f"1/{number}-{file.replace('/', '.')}-{backend}.jsonl"
                    ran[name] = [nodeid for nodeid in kept if nodeid in has]
                    on = {"file": f"test/{file}.py", "backend": backend}
                    notes += notes_of([name], **on)
            reports = {
                name: "\n".join(run_line(nodeid, "passed") for nodeid in ids)
                for name, ids in ran.items()
            }
            more = {"missing": lacks, "notes": notes, **self.more}
            yield result(number, reports, **more)
        if self.broken:
            raise self.broken

    def run_tests(
        self,
        names: dict[str, list[str]] | list[str],
        args: Sequence[str] = (),
        *,
        listing: bool = False,
        environ: dict[str, str] | None = None,
        build_key: str = "test",
        debug: bool = False,
        work: Path | None = None,
        gpu: str | None = "L4",
        **more: Any,
    ) -> tuple[int, dict[str, Any], list[str]]:
        """Run the tests, or list them, on containers that are yet to start. Returns
        the exit code, the document but for what the run took and billed, and what it
        logged: with the lines of -v, if debug. names has each file's targets, and
        dir_files the files that a directory covers and no path names. Or names is
        the paths, as the command line has them."""
        del self.collected[:], self.ran[:], self.lists[:]
        self.checked.clear()
        covered = more.pop("dir_files", ())
        asked = [] if isinstance(names, dict) else test.resolve(names)
        for name, targets in names.items() if isinstance(names, dict) else ():
            whole = test.Origin.DIRECTORY if name in covered else test.Origin.FILE
            nodes = tuple(target for target in targets if "::" in target)
            asked.append(
                test.Asked(name, whole if f"test/{name}.py" in targets else None, nodes)
            )
        shutil.rmtree(self.container, ignore_errors=True)
        self.container.mkdir()
        base = ["tar", "-xf", self.case.tmp / "base.tar"]
        subprocess.run(base, cwd=self.container, check=True)
        self.work = work or Path(tempfile.mkdtemp(dir=self.case.tmp))
        sizes = test.DEFAULT_CPU_CORES, test.MIB_PER_CORE
        resources = run.resources(gpu, self.cores, None, *sizes)
        image = lineage.Build("im-1", self.case.base, taken=0.0)
        given = (image, self.commit, resources, asked, list(args), self.work)
        given += (environ or {}, listing, Decimal("3.60"), self.built)
        with self.case.assertLogs(test.log, "DEBUG") as logs:
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                code = test.run_tests(*given, build_key=build_key, **more)
        document = json.loads(stdout.getvalue())
        # The seconds are the run's, not its estimate's, and the dollars: those of
        # its build, and what its containers billed since
        self.case.assertLessEqual(document.pop("seconds"), 5)
        billed = document.pop("cost_usd")
        self.case.assertAlmostEqual(billed, float(self.built), delta=0.05)
        # Modal was asked all along, and what the build billed is apart as well
        rest = document.pop("cost_incomplete"), document.pop("build_cost_usd")
        self.case.assertEqual(rest, (False, float(self.built)))
        shown = [r for r in logs.records if debug or r.levelname != "DEBUG"]
        return code, document, [plain(record.getMessage()) for record in shown]


@skipIfWindows(msg="ramjet runs on Linux and macOS")
class TestRepo(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)
        patcher = mock.patch.dict(os.environ, GIT_ENV)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.repo)
        common.repo_root.cache_clear()  # each test has its own repo
        self.addCleanup(common.repo_root.cache_clear)
        common.git("init", "-q", "-b", "main")
        for path in ["kept.py", "edited.py", "deleted.py", "module"]:
            self.write(path, f"{path}\n")
        common.git("add", "--all")
        common.git("commit", "-q", "-m", "base")
        self.base = common.git("rev-parse", "HEAD")

    def write(self, path: str, text: str) -> None:
        (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / path).write_text(text)

    def edit(self) -> None:
        self.write("edited.py", "edited\n")
        self.write("new dir/new file.py", "added\n")
        (self.repo / "deleted.py").unlink()
        (self.repo / "module").unlink()
        self.write("module/__init__.py", "now a package\n")

    def test_snapshot_tree(self) -> None:
        index = Path(common.git("rev-parse", "--git-path", "index"))
        before = index.read_bytes()
        self.edit()
        commit = sync.snapshot_tree()
        self.assertEqual(index.read_bytes(), before)
        self.assertEqual(common.git("rev-parse", "HEAD"), self.base)
        self.assertEqual(common.git("rev-parse", f"{commit}^"), self.base)
        self.assertEqual(common.git("show", f"{commit}:new dir/new file.py"), "added")
        changes = {
            "deleted.py": "D",
            "edited.py": "M",
            "module": "D",
            "module/__init__.py": "A",
            "new dir/new file.py": "A",
        }
        self.assertEqual(sync.diff(self.base, commit), changes)
        self.assertEqual(sync.diff(commit, commit), {})

    def test_ramjet_dir(self) -> None:
        with mock.patch.object(tempfile, "tempdir", str(self.tmp)):
            path = common.ramjet_dir()
            user_dir = self.tmp / f"ramjet-{getpass.getuser()}"
            self.assertEqual(path.parent, user_dir)
            self.assertRegex(path.name, r"^repo-[0-9a-f]{8}$")
            self.assertEqual(user_dir.stat().st_mode & 0o777, 0o700)
            self.assertEqual(common.ramjet_dir(), path)
            with mock.patch("os.getuid", return_value=os.getuid() + 1):
                with exits(self, "another user"):
                    common.ramjet_dir()

    def test_merge_base(self) -> None:
        common.git("remote", "add", "origin", "https://github.com/someone/pytorch.git")
        with exits(self, "no git remote"):
            sync.merge_base("HEAD")
        common.git("remote", "add", "upstream", "git@github.com:pytorch/pytorch.git")
        common.git("update-ref", "refs/remotes/upstream/main", self.base)
        self.write("edited.py", "a local commit\n")
        common.git("commit", "-q", "-am", "local")
        self.edit()
        self.assertEqual(sync.merge_base(sync.snapshot_tree()), self.base)

    def test_bundle_reaches_a_partial_clone(self) -> None:
        # Like the builder's clone of pytorch/pytorch: it has the base, but no blobs
        builder = self.tmp / "builder"
        common.git("config", "uploadpack.allowFilter", "true")
        clone = ["clone", "-q", "--filter=blob:none", "--no-checkout"]
        common.git(*clone, self.repo.as_uri(), str(builder))
        self.edit()
        commit = sync.snapshot_tree()
        bundle = sync.bundle(commit, self.base, self.tmp)
        os.chdir(builder)
        common.git("fetch", "-q", str(bundle), "refs/worktree/ramjet")
        common.git("checkout", "-q", "--force", "--detach", "FETCH_HEAD")
        self.assertEqual(files(builder), files(self.repo))

    def test_transport_keeps_your_commits(self) -> None:
        # A builder that has the base, and commits of yours between it and the
        # worktree: one adds a file that the next deletes
        builder = self.tmp / "builder"
        common.git("clone", "-q", "--no-checkout", self.repo.as_uri(), str(builder))
        self.write("secret.txt", "a mistake\n")
        common.git("add", "secret.txt")
        common.git("commit", "-q", "-m", "one")
        blob, one = common.git("rev-parse", "HEAD:secret.txt", "HEAD").split()
        common.git("rm", "-q", "secret.txt")
        common.git("commit", "-q", "-m", "two")
        two = common.git("rev-parse", "HEAD")
        self.edit()
        commit = sync.snapshot_tree()
        sent = sync.transport(commit, self.base)
        bundle = sync.bundle(sent, self.base, self.tmp)
        os.chdir(builder)
        common.git("fetch", "-q", str(bundle), "refs/worktree/ramjet")
        common.git("checkout", "-q", "--force", "--detach", "FETCH_HEAD")
        # It gets your files, on the base, and nothing of what led to them
        self.assertEqual(files(builder), files(self.repo))
        history = common.git("rev-parse", "HEAD", "HEAD^@").split()
        self.assertEqual(history, [sent, self.base])
        for gone in (one, two, blob, commit):
            there = subprocess.run(["git", "cat-file", "-e", gone], capture_output=True)
            self.assertNotEqual(there.returncode, 0)

    def builder(
        self, usage: Any, read: str = "lib.cpp\n"
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Stand in for the builder, which reads lib.cpp to build, and for the builds
        that a workspace shares. Returns how each build was asked for, and those. What
        CI says, at the commit the worktree is based on, is in self.ci."""
        asked: list[dict[str, Any]] = []
        shared: dict[str, lineage.Build] = {}

        def built(start: Any, bundle: Any, _: Any, inputs: Path, **how: Any) -> Any:
            asked.append({"bundle": bundle, **how})
            return f"im-{len(asked)}", usage, frozenset(read.splitlines())

        def load(key: str, image: str, now: float) -> Any:
            """As build.load_shared: a record counts if it is one of this lineage."""
            raw = lineage.encode(shared[key]) if key in shared else b""
            return build.Shared(lineage.usable(lineage.decode(raw, key, image), now))

        def save(image: lineage.Build) -> None:
            shared[image.key] = image

        def toolchain(ci: Any, image: Any, python: str) -> Any:
            return mock.Mock(), f"{ci.registry}:{image.name}-{REF[-40:]}"

        self.ci = ci_facts(self.base, root=self.tmp / "ci")
        for patcher in [
            mock.patch.object(build, "facts", return_value=self.ci),
            mock.patch.object(build, "toolchain", toolchain),
            mock.patch.object(build, "build", side_effect=built),
            mock.patch.object(build, "load_shared", load),
            mock.patch.object(build, "save_shared", save),
            mock.patch.object(sync, "merge_base", return_value=self.base),
            mock.patch.object(cli.modal.Image, "from_id"),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)
        return asked, shared

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for(self) -> None:
        usage = build.Usage(180.0 * build.BUILDER_CORES, 180.0 * build.BUILDER_GIB)
        asked, _ = self.builder(usage)

        def image_for(days_later: float = 0, python: Any = None, ci: Any = None) -> Any:
            now = time.time() + days_later * 24 * 3600
            date = f"{now:.0f} +0000"  # git's clock too, which dates the snapshot
            env = {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
            with mock.patch.dict(os.environ, env):
                with mock.patch.object(cli.time, "time", return_value=now):
                    asks = sync.snapshot_tree(), self.tmp, ci or self.ci, "13.2"
                    return cli.image_for(*asks, python, {})

        self.write("lib.cpp", "int a;\n")
        first, used, toolchain = image_for()
        # The toolchain names the Python, and not where CI's image is pulled from
        self.assertEqual(toolchain, "a+python3.11")
        self.assertEqual((first.image_id, used), ("im-1", usage))
        # The build's record: what it read, and the image its lineage started on
        (record,) = self.tmp.glob("*.json.gz")
        self.assertEqual(lineage.read(record, first.key, IMAGE), first)
        self.assertEqual((first.inputs, first.base), (frozenset({"lib.cpp"}), REF))
        self.write("edited.py", "a Python edit\n")
        os.utime(record, (0, 0))  # old enough for a cleaner of /tmp to delete
        self.assertEqual(image_for(), (first, build.Usage(), toolchain))
        self.assertGreater(record.stat().st_mtime, 0)
        self.write("lib.cpp", "int b;\n")
        self.write(".ci/docker/README.md", "a new CI image tag\n")  # same lineage
        self.assertEqual(image_for()[0].image_id, "im-2")
        self.assertEqual(image_for(days_later=1)[0].image_id, "im-2")
        renewed = image_for(days_later=25.1)[0]
        self.assertEqual((renewed.image_id, renewed.base), ("im-3", REF))
        self.assertEqual(image_for(days_later=60)[0].image_id, "im-4")  # expired
        self.assertEqual(image_for(days_later=60, python="3.11")[0].image_id, "im-4")
        changed, _, other = image_for(days_later=60, python="3.13")
        self.assertEqual((changed.image_id, other), ("im-5", "a+python3.13"))
        # When CI's image moves on to another Python, a lineage that pins the one
        # it had goes on, and one that takes CI's goes with it
        moved = self.ci._replace(images={"13.2": build.CIImage("a", python="3.13")})
        pinned = image_for(days_later=60, python="3.11", ci=moved)
        self.assertEqual((pinned[0].image_id, pinned[2]), ("im-4", toolchain))
        self.assertEqual(image_for(days_later=60, ci=moved)[::2], (changed, other))
        # CI's image from where pull requests can write starts a lineage too, of
        # the same toolchain as far as the tests' timings go
        untrusted = self.ci._replace(registry=build.REGISTRY)
        pulled, _, same = image_for(days_later=60, ci=untrusted)
        self.assertEqual((pulled.image_id, same), ("im-6", toolchain))
        self.assertEqual(pulled.base, REF.replace("trusted/", ""))
        # A record that is there is read without asking the workspace for one
        with mock.patch.object(build, "load_shared") as lookup:
            self.assertEqual(image_for(days_later=60, ci=untrusted)[0], pulled)
        lookup.assert_not_called()
        # The builds that start from no image clone the repository
        clones = [how["clone"] for how in asked]
        self.assertEqual(clones, [True, False, False, True, True, True])
        self.assertEqual(len(list(self.tmp.glob("*.json.gz"))), 3)  # one per lineage

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_shared(self) -> None:
        usage = build.Usage(120.0 * build.BUILDER_CORES, 120.0 * build.BUILDER_GIB)
        asked, shared = self.builder(usage)
        self.write("test/test_foo.py", "def test_ok(): pass\n")
        commit = sync.snapshot_tree()

        def image_for() -> Any:
            """The image, the builder's usage, and the directory of a new worktree."""
            worktree = Path(tempfile.mkdtemp(dir=self.tmp))
            image, used, _ = cli.image_for(commit, worktree, self.ci, "13.2", None, {})
            return image, used, worktree

        # Python edits alone: the base they sit on is built, for the workspace to share
        base, used, _ = image_for()
        self.assertEqual((base.image_id, base.commit, used), ("im-1", self.base, usage))
        self.assertEqual((asked[0]["bundle"], asked[0]["clone"]), (None, True))
        (key,) = shared
        self.assertEqual((shared[key], key), (base, base.key))
        # Another worktree with such edits uses it as it is: no build, and no
        # record of its own to keep
        again, used, worktree = image_for()
        self.assertEqual((again, used, len(asked)), (base, build.Usage(), 1))
        self.assertEqual(list(worktree.iterdir()), [])
        # A shared build of a commit that this clone lacks is where a build starts,
        # which is not shared in its place and keeps what its lineage began on:
        # CI's image as an earlier .ci/docker made it
        earlier = f"{IMAGE}-{'89ab' * 10}"
        rest = "im-remote", "0" * 40, time.time(), base.inputs, key
        ahead = lineage.Build(*rest, earlier)
        shared[key] = ahead
        built, used, _ = image_for()
        self.assertEqual((built.image_id, built.base, used), ("im-2", earlier, usage))
        how = asked[1]
        self.assertEqual((how["clone"], how["ensure_commit"]), (False, self.base))
        # ... nor is a build when the workspace's couldn't be read
        unread = build.Shared(None, ok=False)
        with mock.patch.object(build, "load_shared", return_value=unread):
            image_for()
        self.assertEqual((len(asked), shared), (3, {key: ahead}))
        # One that began elsewhere than this lineage does is no record of it: in
        # the registry that pull requests can write, on another image, or on no
        # tree's. The base is built on CI's image again, and shared in its place
        elsewhere = [REF.replace("trusted/", ""), REF.replace(":a-", ":b-")]
        for began in (*elsewhere, f"{IMAGE}-", IMAGE, f"{REF}0"):
            shared[key] = lineage.Build(*rest, began)
            built = image_for()[0]
            self.assertEqual((built.base, asked[-1]["clone"]), (REF, True), began)
            self.assertEqual(shared[key], built)

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_advances(self) -> None:
        # A worktree that uses the workspace's base as it is keeps no record of it.
        # So when main moves ahead of that base with a change the build reads, it
        # still builds upstream's commit on it, for the workspace to share
        asked, shared = self.builder(build.Usage())
        self.write("test/test_foo.py", "def test_ok(): pass\n")
        worktree, home = (Path(tempfile.mkdtemp(dir=self.tmp)) for _ in range(2))
        edits = sync.snapshot_tree()
        base = cli.image_for(edits, worktree, self.ci, "13.2", None, {})[0]
        adopted = cli.image_for(edits, home, self.ci, "13.2", None, {})[0]
        self.assertEqual((adopted, list(home.iterdir()), len(asked)), (base, [], 1))
        self.write("lib.cpp", "int a;\n")
        common.git("add", "lib.cpp")
        common.git("commit", "-q", "-m", "upstream moves")
        ahead = common.git("rev-parse", "HEAD")
        ci = self.ci._replace(base=ahead)
        # The worktree that used the base builds it, and another without a record
        # then uses that
        for where in (home, Path(tempfile.mkdtemp(dir=self.tmp))):
            asks = sync.snapshot_tree(), where, ci, "13.2", None, {}
            image = cli.image_for(*asks)[0]
            self.assertEqual((image.image_id, image.commit), ("im-2", ahead))
        self.assertEqual((shared[base.key], image.base), (image, base.base))
        _, how = asked  # one build, of the base, and one more
        self.assertEqual((how["clone"], how["target"]), (False, ahead))
        self.assertEqual((how["changes"], how["prune"]), ({"lib.cpp": "A"}, True))
        # The one that built has a record of its build now, and reads that without
        # asking the workspace
        kept = lineage.read(home / f"{base.key}.json.gz", base.key, IMAGE)
        self.assertEqual(kept, image)
        with mock.patch.object(build, "load_shared") as lookup:
            again = cli.image_for(sync.snapshot_tree(), home, ci, "13.2", None, {})[0]
        self.assertEqual((again, lookup.called, len(asked)), (image, False, 2))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_forced(self) -> None:
        usage = build.Usage(60.0 * build.INCR_CORES, 60.0 * build.INCR_GIB)
        asked, shared = self.builder(usage)

        def image_for(force: bool, new: bool = False, ci: Any = None) -> Any:
            """The image and the builder's usage, in this worktree's directory or a
            new one's, and the commit they are for."""
            commit = sync.snapshot_tree()
            worktree = Path(tempfile.mkdtemp(dir=self.tmp)) if new else self.tmp
            asks = commit, worktree, ci or self.ci, "13.2", None, {}, force
            image, used, _ = cli.image_for(*asks)
            return image, used, commit

        def sent(commit: str) -> list[str]:
            """A commit's tree, and its parents."""
            return common.git("rev-parse", f"{commit}^{{tree}}", f"{commit}^@").split()

        # Python edits alone: forced, they are built, and no base of theirs is shared.
        # What is built has the worktree's files, as one commit on the base
        self.write("edited.py", "a Python edit\n")
        image, used, commit = image_for(force=True)
        self.assertEqual((image.image_id, used), ("im-1", usage))
        self.assertEqual(sent(image.commit), [sent(commit)[0], self.base])
        self.assertEqual((asked[0]["clone"], shared), (True, {}))
        # Another needs no build, and gets one when forced
        self.write("kept.py", "another Python edit\n")
        self.assertEqual(image_for(force=False)[:2], (image, build.Usage()))
        with self.assertLogs("ramjet", "INFO") as logs:
            image, used, commit = image_for(force=True)
        said = [record.getMessage() for record in logs.records]
        self.assertEqual(said, ["building pytorch: forced by --build-force"])
        self.assertEqual((image.image_id, used), ("im-2", usage))
        # ... on the commit the builder has from the last build
        self.assertEqual(sent(image.commit), [sent(commit)[0], asked[0]["target"]])
        how = asked[1]
        self.assertEqual((how["clone"], how["changes"]), (False, {"kept.py": "M"}))
        # A worktree that uses the workspace's base, with main ahead of it: forced, it
        # builds its edits on that base, which stays where it is
        base = image_for(force=False, new=True)[0]
        common.git("commit", "-q", "-am", "ahead")
        ahead = self.ci._replace(base=common.git("rev-parse", "HEAD"))
        image, used, commit = image_for(force=True, new=True, ci=ahead)
        self.assertEqual((image.image_id, used), ("im-4", usage))
        self.assertEqual(sent(image.commit), [sent(commit)[0], self.base])
        self.assertEqual(shared, {base.key: base})

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_follow_up(self) -> None:
        # A build that reads a file the edits change, which nothing foresaw: the
        # base is still built and shared as upstream has it, and the edits follow
        # as one commit on it, for this worktree alone
        usage = build.Usage(60.0 * build.INCR_CORES, 60.0 * build.INCR_GIB)
        asked, shared = self.builder(usage, read="lib.cpp\nedited.py\n")
        self.write("edited.py", "a Python edit\n")
        common.git("commit", "-q", "-am", "a local commit, which stays here")
        self.write("kept.py", "another Python edit\n")
        commit = sync.snapshot_tree()
        image, used, _ = cli.image_for(commit, self.tmp, self.ci, "13.2", None, {})
        (key,) = shared
        self.assertEqual((shared[key].commit, len(asked)), (self.base, 2))
        tree = common.git("rev-parse", f"{commit}^{{tree}}")
        sent = common.git("rev-parse", f"{image.commit}^{{tree}}", f"{image.commit}^@")
        self.assertEqual(sent.split(), [tree, self.base])
        self.assertEqual((image.image_id, asked[1]["target"]), ("im-2", image.commit))
        self.assertEqual((used, image.base), (usage + usage, REF))
        # The record is the worktree's build, not the base that the workspace shares
        self.assertEqual(lineage.read(self.tmp / f"{key}.json.gz", key, IMAGE), image)

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_pruned(self) -> None:
        # git can prune the commit a build was made from: only the last one sent
        # has a ref. Its record is then none, and the build starts over ...
        asked, shared = self.builder(build.Usage())
        self.write("lib.cpp", "int a;\n")

        def image_for() -> Any:
            asks = sync.snapshot_tree(), self.tmp, self.ci, "13.2", None, {}
            return cli.image_for(*asks)

        first = image_for()[0]
        Path(".git/objects", first.commit[:2], first.commit[2:]).unlink()
        self.write("lib.cpp", "int b;\n")  # the same files would make the same commit
        with self.assertLogs("ramjet", "WARNING") as logs:
            again = image_for()[0]
        self.assertIn("git pruned the commit of the last build", logs.output[0])
        clones = [how["clone"] for how in asked]
        self.assertEqual((again.image_id, clones), ("im-2", [True, True]))
        # ... or from the base that the workspace shares, when it has one
        Path(".git/objects", again.commit[:2], again.commit[2:]).unlink()
        base = "im-9", self.base, time.time(), frozenset({"lib.cpp"}), first.key, REF
        shared[first.key] = lineage.Build(*base)
        self.write("lib.cpp", "int c;\n")
        self.assertEqual(image_for()[0].image_id, "im-3")
        how = asked[2]
        self.assertEqual((how["clone"], how["changes"]), (False, {"lib.cpp": "A"}))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_failed_build(self) -> None:
        # A build whose image can't be saved, or that is interrupted as it is saved,
        # leaves the record of the last build as it was: that build's image with
        # that build's list. The builder has listed what this one read by then
        real = build.build
        asked, _ = self.builder(build.Usage())
        self.write("lib.cpp", "int a;\n")

        def image_for() -> Any:
            asks = sync.snapshot_tree(), self.tmp, self.ci, "13.2", None, {}
            return cli.image_for(*asks)

        def listed(remote: str, local: Path) -> None:
            local.write_text("other.cpp\n")  # by a build that read no lib.cpp

        first = image_for()[0]
        (record,) = self.tmp.glob("*.json.gz")
        kept = record.read_bytes()
        builder = mock.MagicMock()  # stands in for the sandbox of the real build
        builder.exec.return_value.stdout = []
        builder.exec.return_value.wait.return_value = 0
        builder.filesystem.copy_to_local.side_effect = listed
        self.write("lib.cpp", "int b;\n")
        for error in (OSError("no image"), KeyboardInterrupt()):
            builder.reset_mock()
            builder.snapshot_filesystem.side_effect = error
            sandboxes = mock.patch.object(build, "modal")
            with mock.patch.object(build, "build", real), sandboxes as modal:
                modal.Sandbox.create.return_value = builder
                self.assertRaises(type(error), image_for)
            builder.snapshot_filesystem.assert_called_once()
            builder.terminate.assert_called_once()
            self.assertEqual((self.tmp / "build.inputs").read_text(), "other.cpp\n")
            self.assertEqual(list(self.tmp.glob("*.json.gz")), [record])
            self.assertEqual(record.read_bytes(), kept)
        # ... so the next run still knows that the last image lacks the edit
        with self.assertLogs("ramjet", "INFO") as logs:
            again = image_for()[0]
        self.assertIn("building pytorch: build affected by lib.cpp", logs.output[-1])
        changes = asked[1]["changes"]
        self.assertEqual((again.image_id, changes), ("im-2", {"lib.cpp": "M"}))
        self.assertEqual(first.inputs, again.inputs)

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_failed_follow_up(self) -> None:
        # The base that the workspace shares is a build of its own. When the build
        # of the edits that follows it fails, having listed what it read, the base's
        # record is whole: its image with its list, on which the next run builds
        asked, shared = self.builder(build.Usage(), read="lib.cpp\nedited.py\n")
        self.write("edited.py", "a Python edit\n")
        succeeds = build.build

        def image_for() -> Any:
            asks = sync.snapshot_tree(), self.tmp, self.ci, "13.2", None, {}
            return cli.image_for(*asks)

        def follow_up_fails(*build: Any, **how: Any) -> Any:
            if asked:
                build[3].write_text("other.cpp\n")  # where its list comes to
                raise OSError("no image")
            return succeeds(*build, **how)

        with mock.patch.object(build, "build", follow_up_fails):
            self.assertRaises(OSError, image_for)
        (key,) = shared
        base = lineage.read(self.tmp / f"{key}.json.gz", key, IMAGE)
        self.assertEqual((base, len(asked)), (shared[key], 1))
        self.assertEqual((base.image_id, base.commit), ("im-1", self.base))
        self.assertEqual(base.inputs, {"lib.cpp", "edited.py"})
        with self.assertLogs("ramjet", "INFO") as logs:
            image = image_for()[0]
        self.assertIn("building pytorch: build affected by edited.py", logs.output[-1])
        how = asked[1]
        self.assertEqual((image.image_id, how["clone"]), ("im-2", False))
        self.assertEqual((how["changes"], shared[key]), ({"edited.py": "M"}, base))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_triton_pins(self) -> None:
        # A build reads the pins of the Triton that it installs: when the other
        # package's pin moves, its image is as good as it was
        asked, _ = self.builder(build.Usage())
        names = ("triton", "triton-xpu")
        pins = [f".ci/docker/ci_commit_pins/{name}.txt" for name in names]
        for config, (read, other) in [({}, pins), ({"USE_XPU": "1"}, pins[::-1])]:
            with self.subTest(config=config):
                asks = self.tmp, self.ci, "13.2", None, config
                first = cli.image_for(sync.snapshot_tree(), *asks)[0]
                self.write(other, f"moved, for {config}\n")
                self.assertEqual(cli.image_for(sync.snapshot_tree(), *asks)[0], first)
                self.write(read, f"moved, for {config}\n")
                with self.assertLogs("ramjet", "INFO") as logs:
                    built = cli.image_for(sync.snapshot_tree(), *asks)[0]
                self.assertIn(f"build affected by {read}", logs.output[-1])
                self.assertNotEqual(built.image_id, first.image_id)
        self.assertEqual(len(asked), 4)

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_recipe(self) -> None:
        # A lineage is one recipe's. With another, no record is found, in the
        # worktree or in the workspace: not the first one's, and after the first
        # is back, not the one that the other made
        asked, shared = self.builder(build.Usage())
        self.write("test/test_foo.py", "def test_ok(): pass\n")

        def image_for() -> Any:
            asks = sync.snapshot_tree(), self.tmp, self.ci, "13.2", None, {}
            return cli.image_for(*asks)

        first = image_for()[0]
        with mock.patch.object(recipe, "DIGEST", "of an edited recipe"):
            other = image_for()[0]
            self.assertEqual(image_for()[0], other)
        self.assertEqual((first.image_id, other.image_id), ("im-1", "im-2"))
        self.assertEqual([how["clone"] for how in asked], [True, True])
        self.assertEqual(image_for()[0], first)
        self.assertEqual(shared, {first.key: first, other.key: other})
        records = sorted(path.name for path in self.tmp.glob("*.json.gz"))
        self.assertEqual(records, sorted(f"{key}.json.gz" for key in shared))
        # ... nor in another worktree's directory, which has the workspace's alone
        fresh = Path(tempfile.mkdtemp(dir=self.tmp))
        asks = sync.snapshot_tree(), fresh, self.ci, "13.2", None, {}
        self.assertEqual((cli.image_for(*asks)[0], len(asked)), (first, 2))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_facts(self) -> None:
        # What CI says is read at the upstream commit that a branch is based on,
        # from that commit's files
        name = "pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11"
        older = name.replace("13.2", "12.6").replace("py3", "py3.11")
        unbuilt = name.replace("13.2", "11.8")  # no wheel is built with this CUDA
        workflow = f"docker-image-name: [\n  {name},\n  {older},\n  {unbuilt},\n]\n"
        cases = [(name, "3.11"), (older, "3.10"), (unbuilt, "3.9")]
        script = "".join(
            f"  {image})\n    ANACONDA_PYTHON_VERSION={python}\n    ;;\n"
            for image, python in cases
        )
        matrix = 'raise RuntimeError("this checks much of the tree")\n'
        matrix += 'CUDA_STABLE = "13.2"\n'
        matrix += 'FULL_PYTHON_VERSIONS = [\n    "3.11",\n    "3.14t",\n]\n'
        setup = "import sys\nfrom pathlib import Path\n\n"
        setup += "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
        setup += "from _common import PTX\n\n"
        setup += 'TORCH_CUDA_ARCH_LIST_TABLE = {"13.2": {86, 90}, "12.6": {80}}\n\n\n'
        setup += "def torch_cuda_arch_list(cuda, arch):\n"
        setup += "    archs = sorted(TORCH_CUDA_ARCH_LIST_TABLE[cuda])\n"
        setup += '    return ";".join(f"{cc // 10}.{cc % 10}" for cc in archs) + PTX\n'
        mirrored = ".github/workflows/docker-builds.yml"
        wheels = ".github/scripts/generate_binary_build_matrix.py"
        at_base = {
            mirrored: workflow,
            ".ci/docker/build.sh": script,
            ".ci/docker/requirements-ci.txt": "pytest\n",
            ".ci/docker/common/install_python.sh": "apt-get install python\n",
            wheels: matrix,
            ".ci/wheel/_common.py": 'PTX = "+PTX"\n',
            ".ci/wheel/linux/build_env_setup.py": setup,
        }

        def upstream(said: dict[str, str]) -> str:
            """A commit where CI's files say this."""
            for file in said:
                self.write(file, said[file])
            common.git("add", "--all")
            common.git("commit", "-q", "--allow-empty", "-m", "upstream")
            return common.git("rev-parse", "HEAD")

        base = upstream(at_base)
        # ... whatever the worktree's files say, each one something else, or can't
        yours = {
            mirrored: workflow.replace("13.2", "13.4"),
            ".ci/docker/build.sh": script.replace("3.11", "3.12"),
            ".ci/docker/requirements-ci.txt": "pytest==0\n",
            ".ci/docker/common/install_python.sh": "exit 1\n",
            wheels: matrix.replace("3.1", "3.9").replace("13.2", "13.4"),
            ".ci/wheel/_common.py": 'PTX = "+WRONG"\n',
            ".ci/wheel/linux/build_env_setup.py": "raise ImportError('yours')\n",
        }
        self.assertEqual([file for file in at_base if yours[file] == at_base[file]], [])
        for file in yours:
            self.write(file, yours[file])
        with unloaded():
            ci = build.facts(base, self.tmp)
            archs = build.official_archs(ci, "13.2")
        self.assertEqual((ci.base, ci.root), (base, self.tmp / "ci" / base))
        images = {"12.6": (older, "3.10"), "13.2": (name, "3.11")}
        self.assertEqual(ci.images, images)
        self.assertEqual(list(ci.images), ["12.6", "13.2"])  # oldest first
        self.assertEqual((ci.pythons, ci.stable_cuda), (["3.11", "3.14t"], "13.2"))
        self.assertEqual(archs, "8.6;9.0+PTX")
        self.assertEqual(files(ci.root), at_base)  # no other file of the commit
        # CI's image is pulled from where a pull request can't write, by the tag
        # that names the commit's .ci/docker, and gets a Python from that directory
        self.assertEqual(ci.registry, "ghcr.io/pytorch/trusted/ci-image")
        with mock.patch.object(recipe, "toolchain") as layers:
            build.toolchain(ci, ci.images["13.2"], "3.14t")
        tree = common.git("rev-parse", f"{base}:.ci/docker")
        told = ci.registry, name, "3.11", "3.14t", tree, ci.root / ".ci/docker"
        layers.assert_called_once_with(*told)
        # What is left of an earlier run's extraction is not built on
        with mock.patch.object(build.shutil, "rmtree"), exits(self, "cannot remove"):
            build.facts(base, self.tmp)
        # An upstream commit from before main's images had a registry of their
        # own is known by its docker-builds.yml: the one that every build went to
        was = workflow + "# as it was then\n"
        earlier = upstream(at_base | {mirrored: was})
        known = {hashlib.sha256(was.encode()).hexdigest()}
        with mock.patch.object(build, "BEFORE_TRUSTED", known):
            self.write(mirrored, workflow)  # yours is not asked
            with unloaded():
                ci = build.facts(earlier, self.tmp)
            self.assertEqual((ci.registry, ci.images), (build.REGISTRY, images))
            self.assertEqual(os.listdir(self.tmp / "ci"), [earlier])  # of one commit
            # ... and no other text is, whatever it says: not one with a line more
            later = upstream(at_base | {mirrored: was + "\n"})
            self.write(mirrored, was)
            with unloaded():
                self.assertEqual(build.facts(later, self.tmp).registry, build.TRUSTED)
        # One without CI's files has nothing to say
        with exits(self, "git archive"):
            build.facts(self.base, self.tmp)

    def test_snapshot_tree_refuses_secret_files(self) -> None:
        for name in ["id_rsa", "cert.pem", "credentials.json", ".netrc"]:
            with self.subTest(secret=name):
                path = self.repo / name
                path.write_text("secret\n")
                try:
                    with exits(self, "refusing to sync untracked secret"):
                        sync.snapshot_tree()
                finally:
                    path.unlink()

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_sync_files(self) -> None:
        runner = self.tmp / "runner"
        runner.mkdir()
        sync.archive(self.base, ["."], self.tmp / "base.tar")
        subprocess.run(["tar", "-xf", self.tmp / "base.tar"], cwd=runner, check=True)
        self.edit()
        commit = sync.snapshot_tree()
        run.sync_files(LocalRunner(runner), self.base, commit, self.tmp)
        self.assertEqual(files(runner), files(self.repo))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_run_tests(self) -> None:
        self.edit()
        self.write("test/test_file.py", TEST_FILE)
        self.write("test/test_broken.py", "raise ImportError('no such module')\n")
        self.write("test/test_empty.py", "tests = []\n" + LISTS)
        # Your arguments, then ramjet's own: its plugin, where PYTHONPATH says and
        # Modal's does not, which gets the test asked for in a file. pytest gets no
        # target
        launched = f"--use-pytest --collect-only {worker.SLOW_LIST} -k second -v"
        launched += f" -p {worker.PLUGIN} --verbosity=-1 its plugin"
        second = "test/test_file.py::TestFile::test_second"
        nodeid = f"{second}[{launched}]"
        modal_sets = {"PYTHONPATH": "/pkg/:/root/", "MODAL_TASK_ID": "ta-1"}
        patcher = mock.patch.dict(os.environ, modal_sets)
        patcher.start()
        self.addCleanup(patcher.stop)
        runs = ["test_file", "test_broken", "test_empty"]
        local = LocalModal(self, runs, cores=2, built="1.25")
        local.fetch.return_value = measurements({nodeid: 5.0}).history, times.History()
        classes = local.modal.App.return_value.cls
        names = {
            "test_file": [second],
            "test_broken": ["test/test_broken.py"],
            "test_elsewhere": ["test/test_elsewhere.py"],  # not run in the container
        }
        args, yours = ["-k", "second", "-v"], {"PATH": "/bin"}  # none for a container
        listed = local.run_tests(names, args, listing=True, environ=yours, debug=True)
        code, document, messages = listed
        # One call names every file. Its container has the tree's changes first
        self.assertEqual([named for named, *_ in local.collected], [list(names)])
        self.assertEqual(files(local.container), files(self.repo))
        # On a GPU a file runs only its tests for CUDA, unless told otherwise. That
        # is a variable of ramjet's for the file, which the call names beside those
        # of the whole run: the containers get yours alone. Automatic sizing starts
        # collection without a cap
        device = {"PYTORCH_TESTING_DEVICE_ONLY_FOR": test.DEFAULT_GPU_DEVICE_ONLY_FOR}
        whole = dict.fromkeys(["test_broken", "test_elsewhere"], device)
        self.assertEqual([call[3:] for call in local.collected], [(whole, device)])
        options = {
            "image": local.image,
            "timeout": worker.CALL_SECONDS,
            "gpu": "L4",
            "cpu": 2,
            "memory": 8192,
            "env": {},
            "scaledown_window": test.SCALEDOWN_SECONDS,
            "max_containers": None,
        }
        self.assertEqual(classes.call_args_list[0].kwargs, options)
        classes.return_value.assert_any_call(worker.SoloWorker)
        # The list's document: the shards, with about how long the longest takes and
        # what they cost, at $3.60 an hour, using five observed Modal seconds.
        seconds = round(test.START_SECONDS + 5)
        shard = {"seconds": seconds, "pool": "solo", "collected": True}
        shard["tests"] = [nodeid]
        estimate = {"seconds": seconds, "cost_usd": 0.03, "containers": 1}
        # What fails the run beside its tests: a file that couldn't be collected,
        # with the end of what it said, and a file named that run_test.py doesn't
        # run in the container
        unrun = "run_test.py doesn't run it in this container"
        broken = {"target": "test/test_broken.py", "status": "failed"}
        broken["reason"] = "python exited with 1"
        elsewhere = {"target": "test/test_elsewhere.py", "status": "excluded"}
        elsewhere |= {"reason": unrun, "diagnostic": ""}
        said = document["not_collected"][0].pop("diagnostic")
        self.assertTrue(said.endswith("ImportError: no such module\n"), said)
        left_out = [{"file": "test/test_elsewhere.py", "reason": unrun}]
        uncollected = {"not_collected": [broken, elsewhere], "excluded": left_out}
        expected = {"exit_code": 1, "tests": 1, "estimate": estimate, "shards": [shard]}
        # ... and no test that a listing has is kept from the shards
        expected |= {**uncollected, "not_run": [], "modal": APP}
        self.assertEqual((code, document), (1, expected))
        self.assertEqual(list(document), list(expected))  # in this order
        self.assertIn("collecting 3 files on L4", messages)
        failed = f"collecting test/test_broken.py failed: python exited with 1\n{said}"
        self.assertIn(failed.rstrip(), messages)
        self.assertIn(f"collecting test/test_elsewhere.py failed: {unrun}", messages)
        plan = [m for m in messages if "up to 1 container" in m and "~$0.03" in m]
        self.assertEqual(len(plan), 1)
        local.fetch.assert_called_once_with("l4x1-c2-m8192-p1-t4")
        local.save.assert_not_called()
        # Without --list the shard runs, with no variable of ramjet's: a test named
        # by its id does without. The file that couldn't be collected still fails
        # the run
        code, document, messages = local.run_tests(names, args, environ=yours)
        told = {"args": args, "threads": test.THREADS}
        self.assertEqual(local.ran, [({"test_file": [nodeid]}, told)])
        local.save.assert_called_once()
        profile, payload = local.save.call_args.args
        record = times.decode(payload, profile)
        self.assertIsNotNone(record)
        (group,) = record["groups"]
        self.assertEqual(group["times_ms"], {times.digest(nodeid): 15})
        self.assertEqual(group["pool"], "solo")
        (kept,) = local.work.glob("test-*")
        states = dict.fromkeys((*test.FINE, *test.FAILED, "not_run"), 0)
        tests = {"outcomes": {**states, "passed": 1}, "failures": [], "flaky": []}
        tests["shard_errors"] = []
        places = {**uncollected, "logs": str(kept), "modal": APP}
        ended = {"exit_code": 1, "tests": 1, **tests, **places}
        del document["not_collected"][0]["diagnostic"]
        self.assertEqual((code, document), (1, ended))
        self.assertRegex(messages[-4], r"^~\$1\.2\d for 1 test in \d+ s:$")
        self.assertEqual(messages[-3:], ["1 passed", str(kept), APP])
        saved = sorted(str(path.relative_to(kept)) for path in kept.rglob("*"))
        kept_files = ["reports", "reports/1.jsonl", "shard-1.log"]
        self.assertEqual(saved, [*kept_files, "shard-1.notes.jsonl"])
        # Runs that start in the same second keep a directory each
        clock = mock.Mock(wraps=time, strftime=mock.Mock(return_value="test-now-"))
        with mock.patch.object(test, "time", clock):
            for _ in range(2):
                local.run_tests(names, args, environ=yours, work=kept.parent)
        self.assertEqual(len(list(kept.parent.glob("test-now-*"))), 2)
        # --max-containers caps the containers of each class, unless it is 0
        caps = [(0, None, "unbounded"), (12, 12, "up to 12 containers")]
        for cap, most, said in caps:
            classes.reset_mock()
            asked = {"listing": True, "debug": True, "max_containers": cap}
            messages = local.run_tests(names, args, **asked)[2]
            capped = {call.kwargs["max_containers"] for call in classes.call_args_list}
            self.assertEqual(capped, {most})
            self.assertIn(said, "\n".join(messages))
        # With no test to run there is nothing to plan: the files are counted. Of
        # your variables, the containers get those that torch and its tests read
        none = {"test_file": ["test/test_file.py::TestNone"]}
        passed = {"TORCH_LOGS": "+dynamo, guards", "PYTORCH_TEST_WITH_SLOW": "1"}
        yours = {**passed, "PATH": "/bin", "CUDA_LAUNCH_BLOCKING": "1", "MY_TORCH": "1"}
        code, document, messages = local.run_tests(none, listing=True, environ=yours)
        logged = ["env: PYTORCH_TEST_WITH_SLOW=1", "     TORCH_LOGS='+dynamo, guards'"]
        gone = "collecting test/test_file.py::TestNone failed: no test has this name"
        self.assertEqual(messages, [*logged, gone, "found 0 tests in 1 file"])
        classes.assert_any_call(**{**options, "env": passed})
        # A class that the file lacks fails the run, and is named as missing
        empty = {"exit_code": 1, "tests": 0}
        estimate = {"seconds": 0, "cost_usd": 0.0, "containers": 0}
        planned = {"estimate": estimate, "shards": []}
        missing = {"target": none["test_file"][0], "status": "missing"}
        missing |= {"reason": "no test has this name", "diagnostic": ""}
        places = {"not_collected": [missing], "excluded": [], "modal": APP}
        listed = {**empty, **planned, **places, "not_run": []}
        self.assertEqual((code, document), (1, listed))
        # ... and a run still writes its document, without a directory of logs
        code, document, _ = local.run_tests(none, environ=yours)
        tests = {"outcomes": states, "failures": [], "flaky": [], "shard_errors": []}
        places |= {"logs": None}
        self.assertEqual((code, document), (1, {**empty, **tests, **places}))
        # A file that has no test is no failure: the files are counted
        whole = {"test_empty": ["test/test_empty.py"]}
        code, document, messages = local.run_tests(whole, listing=True)
        self.assertEqual((code, document["not_collected"]), (0, []))
        self.assertEqual(messages[-1], "found 0 tests in 1 file")
        # If Modal loses the call, no file is collected: the document names each
        lost = ConnectionError("container lost")
        with mock.patch.object(worker.Worker, "collect", side_effect=lost):
            code, document, messages = local.run_tests(names, args, listing=True)
        logged = ["env: PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda"]
        logged += [f"collecting failed:\n{lost!r}", "found 0 tests in 0 files"]
        self.assertEqual(messages, logged)
        # ... with how Modal failed, and the test named in one as unchecked
        uncollected = [(f"test/{name}.py", "lost", repr(lost)) for name in names]
        uncollected.insert(1, (second, "unchecked", ""))
        keys = ("target", "status", "diagnostic")
        gaps = [tuple(gap[key] for key in keys) for gap in document["not_collected"]]
        self.assertEqual((code, gaps), (1, uncollected))
        unsure = "could not be checked: Modal lost the call that listed it"
        self.assertEqual(document["not_collected"][1]["reason"], unsure)
        # Modal ends its app on Ctrl-C and swallows it: the Ctrl-C goes on all the same
        local.modal.App.return_value.run.return_value.__exit__.return_value = True
        with mock.patch.object(worker.Worker, "collect", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                local.run_tests(names, args)

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_timing_sources(self) -> None:
        self.write("test/test_shared.py", "before\n")
        commit = sync.snapshot_tree()
        self.write("test/test_shared.py", "after\n")
        self.assertEqual(
            test._sources(commit, ["missing", "test_shared"]),
            {"test_shared": times.digest("before\n")},
        )

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_stress_history(self) -> None:
        name = "test_binary_ufuncs"
        file = f"test/{name}.py"
        ids = [f"{file}::test_first", f"{file}::test_second"]
        self.write(file, f"tests = {ids!r}\n" + LISTS)
        local = LocalModal(self, [name], cores=4, built="0.00")
        local.container.mkdir()
        workspace = local.modal.Workspace.from_context.return_value
        workspace.billing.rates.return_value = RATES
        self.builder(build.Usage())
        seen = []
        timed = test.timed

        def observe(kept: Any, timings: Any, *args: Any, **kwargs: Any) -> Any:
            samples = timings.history.samples.values()
            seen.append([list(rows) for cases in samples for rows in cases.values()])
            return timed(kept, timings, *args, **kwargs)

        argv = ["ramjet", "--log-level=debug", "--cpu=4", "stress"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(cli, "setup_logger"),
            mock.patch.object(cli.stress, "FILES", (name,)),
            mock.patch.object(cli.stress, "modal", local.modal),
            mock.patch.object(common, "ramjet_dir", return_value=self.tmp),
            mock.patch.object(test, "timed", side_effect=observe),
            mock.patch.object(timing_store, "maintain") as maintain,
            self.assertLogs(cli.log, "DEBUG") as logs,
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            self.assertEqual(cli.main(), 0)
        local.fetch.assert_not_called()
        local.save.assert_not_called()
        maintain.assert_not_called()
        self.assertEqual(seen[0], [])
        self.assertEqual([len(rows) for rows in seen[1]], [1, 1])
        self.assertEqual(seen[1:], [seen[1]] * 3)
        self.assertEqual([files[name] for files, _ in local.ran], [ids] * 4)
        (path,) = self.tmp.glob("stress-*/report.json")
        info = [plain(r.getMessage()) for r in logs.records if r.levelname == "INFO"]
        debug = [plain(r.getMessage()) for r in logs.records if r.levelname == "DEBUG"]
        self.assertEqual(
            [msg for msg in info if msg.startswith("testing ")],
            [
                "testing cold on: CPU",
                "testing 1/3 warm on: CPU",
                "testing 2/3 warm on: CPU",
                "testing 3/3 warm on: CPU",
            ],
        )
        self.assertEqual(info[-1], f" {path}")
        for detail in (
            "stress preparing CPU",
            "stress CPU cold",
            "stress CPU warm 3/3",
            "2 passed",
            APP,
        ):
            self.assertIn(detail, debug)
            self.assertNotIn(detail, info)
        report = json.loads(path.read_text())
        self.assertTrue(report["complete"])
        self.assertFalse(report["parallel"])
        self.assertEqual(report["machines"]["CPU"]["image_base"], REF)
        trials = report["machines"]["CPU"]["trials"]
        self.assertEqual([row["phase"] for row in trials], ["cold"] + ["warm"] * 3)
        self.assertEqual(stdout.getvalue(), "")
        cost = f"${report['total_cost_usd']:.2f}"
        self.assertIn(
            f"stress results • ~{cost} total ({cost} tests + $0.00 builds)", info
        )
        self.assertTrue(any(line.startswith(" Cold ") for line in info))
        self.assertTrue(any(line.startswith(" Warm ") for line in info))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_shared_timings(self) -> None:
        file = "test/test_shared.py"
        ids = [f"{file}::test_case[{i}]" for i in range(8)]
        self.write(file, f"tests = {ids!r}\n" + LISTS)
        local = LocalModal(self, ["test_shared"], cores=4, built="0.00")
        names = {"test_shared": [file]}
        code, result, log = local.run_tests(names)
        self.assertEqual((code, result["outcomes"]["passed"]), (0, len(ids)))
        # A file that a listing found without backends has an empty entry: the
        # container need not ask run_test.py which backends it has
        self.assertEqual(local.lists, [{"test_shared": {}}])
        self.assertNotIn("Modal timings", "\n".join(log))
        profile, payload = local.save.call_args.args
        self.assertEqual(profile, "l4x1-c4-m16384-p3-t4")
        record = times.decode(payload, profile)
        self.assertIsNotNone(record)
        local.history.merge(record)
        self.assertEqual(sum(map(len, local.history.samples.values())), len(ids))
        _, listing, log = local.run_tests(names, listing=True, debug=True)
        self.assertIn("8 exact", "\n".join(log))
        self.assertEqual(listing["tests"], len(ids))
        _, _, log = local.run_tests(names, listing=True, debug=True, build_key="debug")
        self.assertIn("8 cold", "\n".join(log))
        local.save.assert_called_once()
        local.fetch.side_effect = OSError("unreadable volume")
        local.save.side_effect = OSError("unwritable volume")
        code, result, log = local.run_tests(names, debug=True)
        self.assertEqual((code, result["outcomes"]["passed"]), (0, len(ids)))
        self.assertIn("8 cold", "\n".join(log))
        self.assertIn("unwritable volume", "\n".join(log))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_filtered_cold_file(self) -> None:
        name = "distributed/tensor/test_dtensor_ops"
        file = f"test/{name}.py"
        ids = [f"{file}::T::test_{i}" for i in range(3240)]
        local = LocalModal(self, [name], cores=4, built="0.00")
        finish = mock.Mock(return_value={name: 2885})
        with (
            gathers({name: ids}, alone={name}),
            mock.patch.object(test, "_prefetch", return_value=finish),
        ):
            names = {name: [file]}
            _, whole, _ = local.run_tests(names, listing=True, no_periodic=True)
            _, filtered, _ = local.run_tests(names, ["-k", "test"], listing=True)
            # A class of it is no more the whole file than what a filter leaves
            _, by_class, _ = local.run_tests({name: [f"{file}::T"]}, listing=True)
            finish.return_value = {}
            _, scoped, _ = local.run_tests({name: [f"{file}::T"]}, listing=True)
        # A test named beside the file, where ramjet has no default: the file's
        # listing looks for it, and the file is still the whole file
        finish.return_value = {name: 2885}
        prefetched = mock.patch.object(test, "_prefetch", return_value=finish)
        with gathers({name: ids}, alone={name}) as gather, prefetched:
            how = {"listing": True, "no_periodic": True, "gpu": None}
            _, on_cpu, _ = local.run_tests(names, **how)
            _, looked, _ = local.run_tests({name: [file, ids[0]]}, **how)
        self.assertEqual(gather.call_args.args[6], {0: ids[:1]})
        self.assertEqual(looked["shards"], on_cpu["shards"])
        self.assertEqual(looked["estimate"], on_cpu["estimate"])
        self.assertEqual(len(whole["shards"]), 12)
        self.assertEqual(len(filtered["shards"]), 8)
        self.assertEqual(by_class["shards"], filtered["shards"])
        self.assertEqual(scoped["shards"], filtered["shards"])
        self.assertCountEqual(
            [nid for s in scoped["shards"] for nid in s["tests"]], ids
        )

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_named_tests_use_listed_splits(self) -> None:
        ids = [f"test/test_slow.py::T::test_{i}" for i in range(3)]
        names = {"test_slow": ids}
        local = LocalModal(self, list(names), cores=4, built="0.00")
        timings = measurements(dict.fromkeys(ids, 240))
        local.fetch.return_value = timings.history, times.History()
        _, listing, _ = local.run_tests(names, listing=True)
        code, result, _ = local.run_tests(names)
        self.assertEqual((code, result["tests"]), (0, len(ids)))
        self.assertEqual(listing["estimate"]["containers"], len(ids))
        self.assertCountEqual(
            [shard["tests"] for shard in listing["shards"]],
            [tests["test_slow"] for tests, _ in local.ran],
        )

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_sampling_with_history_and_overrides(self) -> None:
        file = "test/test_new.py"
        ids = [f"{file}::T::test_case[{i}]" for i in range(3000)]
        self.write(file, "pass\n")
        names = {"test_new": [file]}
        local = LocalModal(self, list(names), cores=4, built="0.00")
        with gathers({"test_new": ids}):
            local.run_tests(names, listing=True)
            self.assertFalse(local.ran)
            for cap in (0, 1):
                local.run_tests(names, max_containers=cap)
                self.assertFalse(any(told.get("sample") for _, told in local.ran))
            code, summary, logs = local.run_tests(names)
            self.assertEqual((code, summary["tests"]), (0, len(ids)))
            self.assertTrue(any(told.get("sample") for _, told in local.ran))
            self.assertNotIn("before sizing the remaining work", "\n".join(logs))
            self.assertNotIn("processes reported", "\n".join(logs))
            self.assertNotIn("after sampling, sending", "\n".join(logs))
            sent = [nid for tests, _ in local.ran for nid in tests["test_new"]]
            self.assertCountEqual(sent, ids)
            profile, payload = local.save.call_args.args
            local.history.merge(times.decode(payload, profile))
            self.assertEqual(sum(map(len, local.history.samples.values())), len(ids))
            local.run_tests(names)
            self.assertFalse(any(told.get("sample") for _, told in local.ran))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_run_tests_auto(self) -> None:
        batch = [f"test/a.py::TestA::test_{i}" for i in range(80)]
        tail = "test/b.py::TestB::test_slow"
        kept = {"a": batch, "b": [tail]}
        names = {name: [f"test/{name}.py"] for name in kept}
        local = LocalModal(self, list(names), cores=4, built="0.00")
        metrics = measurements({**dict.fromkeys(batch, 10), tail: 155})
        local.fetch.return_value = metrics.history, times.History()
        with gathers(kept):
            _, free, _ = local.run_tests(names, listing=True, max_containers=0)
            _, auto, _ = local.run_tests(names, listing=True)
            code, result, _ = local.run_tests(names)
        self.assertEqual(free["estimate"]["containers"], 3)
        self.assertEqual(auto["estimate"]["containers"], 2)
        self.assertEqual((code, result["outcomes"]["passed"]), (0, 81))
        self.assertCountEqual(
            [shard["tests"] for shard in auto["shards"]],
            [ids for tests, _ in local.ran for ids in tests.values()],
        )
        self.assertEqual(local.fetch.call_count, 3)  # One timing query per run
        workers = local.modal.App.return_value.cls.return_value.return_value
        workers.return_value.run.autoscaler.update.assert_called_once_with(
            max_containers=2
        )

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_run_tests_collected(self) -> None:
        # The shards' run is told which class collected: where that one gets no
        # shard, its containers bill on while they scale down. Tests that run as
        # named have no class that did
        self.write("test/test_file.py", TEST_FILE)
        local = LocalModal(self, ["test_file"], cores=2, built="0.00")
        fleets = []
        real = test.run

        def run(fleet: Any, *rest: Any) -> Any:
            fleets.append(fleet)
            return real(fleet, *rest)

        with mock.patch.object(test, "run", run):
            local.run_tests({"test_file": ["test/test_file.py"]})
            local.run_tests({"test_file": ["test/test_file.py::TestFile::test_first"]})
        listed, named = fleets
        self.assertIs(listed.collected, listed.pool)
        self.assertIsNone(named.collected)

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_single_device_target(self) -> None:
        file = "test/test_example.py"
        node = f"{file}::TestExampleCUDA::test_value_cuda"
        other = f"{file}::TestExampleCUDA::test_other_cuda"
        source = """\
class TestExample(TestCase):
    def test_value(self, device): pass
    def test_other(self, device): pass

instantiate_device_type_tests(TestExample, globals())
if __name__ == "__main__":
    run_tests()
"""
        self.write(file, source)
        self.write("test/test_twin.py", source)
        local = LocalModal(self, ["test_example", "test_twin"], cores=4, built="0.00")
        classes = local.modal.App.return_value.cls

        def target(ids: list[str], **kwargs: Any) -> str | None:
            more = kwargs.pop("more", {})
            code, _, _ = local.run_tests({"test_example": ids, **more}, **kwargs)
            self.assertEqual(code, 0)
            return classes.call_args.kwargs["env"].get(worker.DEVICE_TARGET)

        self.assertEqual(target([node]), node.removeprefix("test/"))
        self.assertIsNone(target([node, other]))
        self.assertIsNone(target([node, node]))
        self.assertIsNone(target([node + "[one]"]))
        self.assertIsNone(target([node], args=["-v"]))
        twin = {"test_twin": [node.replace("test_example", "test_twin")]}
        self.assertIsNone(target([node], more=twin))
        # Even if a file, folder or filter yields only one test, or a named
        # test overlaps its file, those requests must use normal generation.
        with gathers({"test_example": [node]}):
            self.assertIsNone(target([file]))
            self.assertIsNone(target([file], dir_files={"test_example"}))
            self.assertIsNone(target([file, node], dir_files={"test_example"}))
            self.assertIsNone(target([node], args=["-k", "value"]))
        self.assertIsNone(test._device_target(node, times.digest("different snapshot")))
        names = "names = dir(TestExampleCUDA)\nif __name__"
        conditional = "if enabled: instantiate_device_type_tests(Other, globals())\n"
        for unsafe in (
            source.replace("if __name__", names),
            conditional + source,
            source.replace("pass", "self.test_other_cuda()", 1),
            source.replace("pass", "hasattr(self, 'test_other_cuda')", 1),
        ):
            self.write(file, unsafe)
            self.assertIsNone(test._device_target(node, times.digest(unsafe)))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_run_tests_named(self) -> None:
        # No test of these is collected
        for name in ("test_direct", "test_direct_b", "distributed/test_dist"):
            self.write(f"test/{name}.py", "raise ImportError('not collected')\n")
        self.write("test/test_scoped.py", SCOPED)
        self.write("test/test_full.py", FULL)
        many = ["sub/test_under", *(f"many/test_{n}" for n in range(31))]
        for name in many:  # a test each
            self.write(f"test/{name}.py", VARIABLES)
        direct_a = "test/test_direct.py::TestD::test_one"
        direct_b = "test/test_direct_b.py::TestB::test_two"
        scoped, full = "test/test_scoped.py", "test/test_full.py"
        runs = ["test_direct", "test_direct_b", "test_scoped", "test_full"]
        runs += ["distributed/test_dist", *many]
        local = LocalModal(self, runs, cores=8, built="0.00")
        classes = local.modal.App.return_value.cls

        def ran() -> list[Any]:
            """Each shard's files, and the variables of ramjet's its call was given."""
            shards = [(sorted(tests), how.get("env", {})) for tests, how in local.ran]
            return sorted(shards, key=lambda s: (s[0], sorted(s[1].items())))

        def counts(document: Any) -> tuple[int, int]:
            """The tests of a run's document, and those that passed."""
            return document["tests"], document["outcomes"]["passed"]

        def both_ways(names: Any, **how: Any) -> tuple[list[int], list[Any]]:
            """A request listed and then run, without a cap: the exit codes, and
            what each came to. The list's estimate and shards, the tests sent with
            the variables of ramjet's for them, the calls that listed, and how
            often the timings were read."""
            codes, came = [], []
            for listing in (True, False):
                local.fetch.reset_mock()
                how |= {"listing": listing, "max_containers": 0}
                code, document, _ = local.run_tests(names, **how)
                codes.append(code)
                sent = [(tests, told.get("env", {})) for tests, told in local.ran]
                sent.sort(key=lambda shard: sorted(shard[1].items()))
                plan = document.get("estimate"), document.get("shards"), sent
                came.append((*plan, list(local.collected), local.fetch.call_count))
            return codes, came

        # Tests that are named by their ids need no collecting. Listing them starts
        # no container: it only reads the shared timing history
        code, document, _ = local.run_tests({"test_direct": [direct_a]}, listing=True)
        local.modal.App.assert_not_called()
        local.fetch.assert_called_once()
        shards = [(shard["pool"], shard["tests"]) for shard in document["shards"]]
        self.assertEqual((code, shards), (0, [("solo", [direct_a])]))
        self.assertEqual((document["tests"], document["modal"]), (1, None))
        # ... so nothing has looked for them, which the list says
        self.assertEqual([shard["collected"] for shard in document["shards"]], [False])
        # A run of few needs no times either: each file is a shard of its own, on
        # one class of containers
        local.fetch.reset_mock()
        two = {"test_direct": [direct_a], "test_direct_b": [direct_b]}
        code, document, _ = local.run_tests(two, ["-s", "-v"])
        self.assertEqual((code, *counts(document)), (0, 2, 2))
        self.assertEqual((local.collected, local.fetch.call_count), ([], 0))
        self.assertEqual(ran(), [(["test_direct"], {}), (["test_direct_b"], {})])
        self.assertEqual(classes.call_count, 1)
        self.assertIsNone(classes.call_args.kwargs["max_containers"])
        # Shards that ran without CI's list of disabled tests: one warning for all
        local.more = {"disabled_list": False}
        said = local.run_tests(two)[2]
        self.assertEqual(len([line for line in said if "CI has disabled" in line]), 1)
        local.more = {}
        # Results that end in an error fail the run, even with every test back
        local.broken = OSError("gone")
        code, document, said = local.run_tests(two)
        self.assertEqual((code, *counts(document)), (1, 2, 2))
        self.assertIn("Modal lost a shard: OSError('gone')", said)
        local.broken = None
        # A name that no test has, as the process that was to run it says: the run
        # fails for it, the name is with those that a listing lacks, and it is no
        # test of the run. The test named beside it runs
        typo = "test/test_direct.py::TestD::test_typo"
        local.absent = {typo}
        code, document, said = local.run_tests({"test_direct": [direct_a, typo]})
        self.assertEqual((code, *counts(document)), (1, 1, 1))
        lacking = {"target": typo, "status": "missing", "diagnostic": ""}
        lacking["reason"] = "no test has this name"
        gaps = document["not_collected"], document["failures"]
        self.assertEqual(gaps, ([lacking], []))
        self.assertIn(f"missing: {typo}", said)
        local.absent = set()
        # A test or a class that is named runs without ramjet's defaults for a GPU,
        # which the files of a directory get: in shards of their own. The containers
        # have neither default
        both = {"PYTORCH_TESTING_DEVICE_ONLY_FOR": "cuda"}
        both["PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"] = "GENERIC"
        mixed = {"test_direct": [direct_a], "test_scoped": [f"{scoped}::TestCls"]}
        mixed["test_full"] = [full]
        code, document, _ = local.run_tests(mixed, dir_files={"test_full"})
        self.assertEqual(classes.call_args.kwargs["env"], {})
        asked = {"test_scoped": [f"{scoped}::TestCls"]}, {"test_full": both}, both
        self.assertEqual(local.collected, [(["test_scoped", "test_full"], [], *asked)])
        shards = [(["test_direct"], {}), (["test_full"], both), (["test_scoped"], {})]
        self.assertEqual(ran(), shards)
        self.assertEqual((code, *counts(document)), (0, 3, 3))
        # A file's own tests and those named in it: the named ones run without the
        # defaults, but for those that the file's collection has
        cpu_only = f"{full}::TestCPU::test_cpu_only"
        same = {"test_full": [full, f"{full}::TestF::test_x", cpu_only]}
        same["test_scoped"] = [scoped, f"{scoped}::TestOther"]
        whole = {"test_full", "test_scoped"}
        code, document, _ = local.run_tests(same, dir_files=whole)
        self.assertEqual((code, *counts(document)), (0, 4, 4))
        shards = [(["test_full"], {}), (["test_full", "test_scoped"], both)]
        self.assertEqual(ran(), shards)
        # With a limit on the containers, the named tests are cut for it as the
        # file's own are: those of a listing for the slots that it leaves the
        # pool, and for the containers themselves those that run alone or as named
        with (
            mock.patch.object(test, "plan", wraps=test.plan) as planned,
            mock.patch.object(test, "sharded", wraps=test.sharded) as cut,
            mock.patch.object(test, "_pack_direct", wraps=test._pack_direct) as named,
        ):
            local.run_tests(same, dir_files=whole, max_containers=3)
        procs = planned.call_args.args[2]
        self.assertGreater(procs, 1)
        self.assertEqual(cut.call_args.args[2], 3 * procs)
        self.assertEqual(cut.call_args.kwargs, {"solo_slots": 3})
        self.assertEqual(named.call_args_list[0].args[2], 3)
        files = dict.fromkeys(["test_full", "test_scoped"], both)
        named = {"test_scoped": [f"{scoped}::TestOther"]}
        calls = [(list(files), [], {}, files, both)]
        calls += [(["test_scoped"], [], named, {}, both)]
        self.assertEqual((local.collected, local.checked), (calls, {}))
        # Their times are kept apart from the file's: under ramjet's PYTORCH_TEST_*
        # variable for the file's own tests, and under none for the named one
        saved = times.decode(*reversed(local.save.call_args.args))["groups"]
        generic = {"PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION": "GENERIC"}
        keys = sorted((g["pool"], *g["modes"], len(g["times_ms"])) for g in saved)
        kept = [("pool", lineage.key("test", generic), tests) for tests in (1, 2)]
        self.assertEqual(keys, [*kept, ("solo", lineage.key("test", {}), 1)])
        # Where ramjet has no default, as with your own values in their place, a
        # file's own tests cover those named in it: they are not listed again
        yours = dict.fromkeys(both, "")
        code, document, _ = local.run_tests(same, dir_files=whole, environ=yours)
        self.assertEqual((code, *counts(document)), (0, 3, 3))
        listed = [call[:3] for call in local.collected]
        self.assertEqual(listed, [(list(files), [], {})])
        self.assertEqual(ran(), [(["test_full", "test_scoped"], {})])
        # ... but each file's listing looks for them. One that the listing leaves
        # out, as the file's own would be, is there all the same. One that no test
        # has fails the run, and the list, while the others run
        nodes = {name: [i for i in ids if "::" in i] for name, ids in same.items()}
        self.assertEqual(local.checked, nodes)
        typo = f"{full}::TestF::test_typo"
        mistyped = {**same, "test_full": [*same["test_full"], typo]}
        for listing in (True, False):
            how = {"dir_files": whole, "environ": yours, "listing": listing}
            code, document, messages = local.run_tests(mistyped, **how)
            gaps = [(gap["target"], gap["status"]) for gap in document["not_collected"]]
            self.assertEqual((code, gaps), (1, [(typo, "missing")]))
            self.assertEqual(document["tests"], 3)
            self.assertIn(f"collecting {typo} failed: no test has this name", messages)
        self.assertEqual(ran(), [(["test_full", "test_scoped"], {})])
        self.assertEqual([call[:3] for call in local.collected], listed)
        # The same from the paths as you give them, whichever of the file and the
        # test named in it comes first: on a CPU as on a GPU with your own values,
        # the file's listing looks for the test, and nothing runs twice
        x = f"{full}::TestF::test_x"
        device = {"PYTORCH_TESTING_DEVICE_ONLY_FOR": "cuda"}
        dist = "test/distributed/test_dist.py::TestDist::test_one"
        with mock.patch.object(test, "TESTS", runs):
            for paths in ([full, x], [x, full]):
                for how in ({"gpu": None}, {"environ": yours}):
                    code, document, _ = local.run_tests(paths, **how)
                    self.assertEqual((code, *counts(document)), (0, 1, 1), (paths, how))
                    self.assertEqual(local.collected, [(["test_full"], [], {}, {}, {})])
                    self.assertEqual(local.checked, {"test_full": [x]})
                    self.assertEqual(ran(), [(["test_full"], {})])
                # Beside a directory, which alone brings the default for GENERIC, the
                # file keeps the one for its device, and the test named in it runs
                # once, with the file's own tests. One that the file's listing leaves
                # out runs under neither default, and nothing lists it
                code, document, _ = local.run_tests([*paths, cpu_only, "test/sub"])
                envs = {"test_full": device, "sub/test_under": both}
                first = (["test_full", "sub/test_under"], [], {}, envs, both)
                self.assertEqual((local.collected, local.checked), ([first], {}))
                shards = [(["sub/test_under"], both), (["test_full"], {})]
                self.assertEqual(ran(), [*shards, (["test_full"], device)])
                self.assertEqual((code, *counts(document)), (0, 3, 3))
            # A test named in full in a file that run_test.py runs once for each
            # backend: no listing for it either, and one shard with the test as named
            backends = [{"BACKEND": name} for name in ("gloo", "nccl")]
            local.allows["distributed"] = {"distributed/test_dist": backends}
            code, document, _ = local.run_tests([dist])
            self.assertEqual((code, *counts(document)), (0, 1, 1))
            self.assertEqual((local.collected, local.checked), ([], {}))
            sent = [tests for tests, _ in local.ran]
            self.assertEqual(sent, [{"distributed/test_dist": [dist]}])
            local.allows["distributed"] = {}
        # A call that Modal loses: nobody has looked for the test named beside its
        # file. The document has the file as lost, with how Modal failed, and the
        # name as one that could not be checked
        gone = ConnectionError("container lost")
        asked = {"test_full": [full, x]}
        with mock.patch.object(worker.Worker, "collect", side_effect=gone):
            code, document, _ = local.run_tests(asked, environ=yours, listing=True)
        why = "Modal lost the call that listed it"
        gaps = [(full, "lost", why, repr(gone))]
        gaps += [(x, "unchecked", f"could not be checked: {why}", "")]
        found = [tuple(gap.values()) for gap in document["not_collected"]]
        self.assertEqual((code, found), (1, gaps))
        # The node ids are listed after the files, in a call of their own, by the
        # class of containers that lists the files: the pool's where one call takes
        # the files, whatever the node ids add to them
        lists: list[str] = []

        def decorated(cls: Any) -> Any:
            """Stands in for a class on Modal, and notes which one is started."""

            def started() -> Any:
                lists.append("solo" if cls is worker.SoloWorker else "pool")
                return classes.return_value.return_value.return_value

            return started

        classes.return_value.side_effect = decorated
        for most, first in ((2, [list(files)]), (1, [[name] for name in files])):
            del lists[:]
            with mock.patch.object(test, "CALL_FILES", most):
                code, document, _ = local.run_tests(same, dir_files=whole, listing=True)
            called = [called for called, *_ in local.collected]
            self.assertEqual(called, [*first, ["test_scoped"]])
            self.assertEqual(lists, ["pool" if most == 2 else "solo"] * 2)
            shards = [(shard["pool"], shard["tests"]) for shard in document["shards"]]
            ids = [f"{scoped}::TestCls::test_a", f"{scoped}::TestOther::test_b"]
            planned = [("pool", [*ids, f"{full}::TestF::test_x"]), ("solo", [cpu_only])]
            self.assertEqual((code, shards), (0, planned))
        # ... as at the most that one call takes: 32 files, with the node ids of one
        # of them on top. With a file more, the files are for two calls, and the
        # class that only lists
        for extra, sizes, lister in ((30, [32, 1], "pool"), (31, [16, 17, 1], "solo")):
            del lists[:]
            asked = {name: [f"test/{name}.py"] for name in many[1 : extra + 1]} | same
            how = {"dir_files": set(asked), "listing": True}
            with mock.patch.object(worker, "AT_ONCE", 64):  # a process for each file
                code, document, _ = local.run_tests(asked, **how)
            self.assertEqual([len(called) for called, *_ in local.collected], sizes)
            self.assertEqual(local.collected[-1][0], ["test_scoped"])
            self.assertEqual((lists, code), ([lister] * 2, 0))
            self.assertEqual(document["tests"], extra + 4)
        classes.return_value.side_effect = None
        # A class that its file lacks fails the run, loudly. The tests beside it
        # still run: pytest gets no target that could end it
        missing = f"{scoped}::TestMissing"
        alone = {"test_direct": [direct_a], "test_scoped": [missing]}
        for named in (alone, {"test_scoped": [f"{scoped}::TestCls", missing]}):
            code, document, messages = local.run_tests(named)
            gaps = [(gap["target"], gap["status"]) for gap in document["not_collected"]]
            self.assertEqual((code, gaps), (1, [(missing, "missing")]))
            self.assertEqual(counts(document), (1, 1))
            said = f"collecting {missing} failed: no test has this name"
            self.assertIn(said, messages)
        # A file that run_test.py doesn't run in the containers: a directory leaves
        # it out, and the document says so. Naming it fails the run, once even if a
        # class of it is named too, which is not listed after that, and so does a
        # test named in it, also where its directory's listing is the one to look
        unrun, node = "test/test_unrun.py", "test/test_unrun.py::TestU::test_u"
        why = "run_test.py doesn't run it in this container"
        excluded = [{"file": unrun, "reason": why}]
        its, none = {"test_unrun"}, set()  # whether a directory covers the file
        cases = [
            ([unrun], its, {}, []),
            ([unrun], none, {}, [(unrun, "excluded")]),
            ([f"{unrun}::TestU"], none, {}, [(unrun, "excluded")]),
            ([unrun, f"{unrun}::TestU"], none, {}, [(unrun, "excluded")]),
            ([unrun, node], its, yours, [(node, "excluded")]),
        ]
        for paths, covered, variables, failed in cases:
            asked = {"test_unrun": paths, "test_full": [full]}
            how = {"dir_files": covered, "environ": variables}
            code, document, messages = local.run_tests(asked, **how)
            gaps = [(gap["target"], gap["status"]) for gap in document["not_collected"]]
            self.assertEqual((code, gaps), (int(bool(failed)), failed), paths)
            self.assertEqual(document["excluded"], excluded)
            self.assertEqual(counts(document), (1, 1))
            left_out = "left out 1 file that run_test.py doesn't run on L4" in messages
            self.assertEqual(left_out, not failed)
            said = [line for line in messages if line.endswith(f"failed: {why}")]
            self.assertEqual((len(said), len(local.collected)), (len(failed), 1), paths)
        # On a GPU a test named in such a file would run under defaults of its own,
        # apart from the directory's listing. That listing has said that the file
        # doesn't run there: so the test is neither listed nor sent, and fails the
        # list and the run with that reason. The plan is the one without it: as
        # many containers, the same shards, the same timings read
        beside = {"test_unrun": [unrun, node], "test_full": [full]}
        plans = []
        for asked in ({**beside, "test_unrun": [unrun]}, beside):
            for listing in (True, False):
                local.fetch.reset_mock()
                how = {"dir_files": its, "listing": listing, "max_containers": 0}
                code, document, messages = local.run_tests(asked, **how)
                gaps = [tuple(gap.values()) for gap in document["not_collected"]]
                failed = [(unrun, "excluded", why, "")] if asked is beside else []
                self.assertEqual((code, gaps), (len(failed), failed))
                said = f"collecting {unrun} failed: {why}" in messages
                self.assertEqual(said, asked is beside)
                self.assertEqual(len(local.collected), 1)  # the directory's listing
                planned = document.get("estimate"), document.get("shards")
                plans.append((*planned, ran(), local.fetch.call_count))
        self.assertEqual(plans[2:], plans[:2])
        self.assertEqual(plans[0][0]["containers"], 1)
        # ... also where run_test.py would run each test of the file in a process of
        # its own: tests named in it are not timed as such, and add no shard. Listed
        # or run, the request comes to what it does without them: the same call
        # that lists, the same timings read, the same test sent under the same
        # variable
        local.allows["subproc"] = ["test_unrun"]
        many_named = [f"{unrun}::TestU::test_{n}" for n in range(41)]
        made, real = [], test._timings

        def timings(*given: Any) -> Any:
            made.append(real(*given))
            return made[-1]

        with mock.patch.object(test, "_timings", timings):
            without = both_ways({**beside, "test_unrun": [unrun]}, dir_files=its)
            asked = {"test_unrun": [unrun, *many_named], "test_full": [full]}
            with_names = both_ways(asked, dir_files=its)
        self.assertEqual((without[0], with_names[0]), ([0, 0], [1, 1]))
        self.assertEqual(with_names[1], without[1])
        envs = {"test_unrun": both, "test_full": device}
        one_call = (["test_unrun", "test_full"], [], {}, envs, both)
        only_x = [({"test_full": [x]}, device)]
        self.assertEqual(with_names[1][1][2:], (only_x, [one_call], 1))
        self.assertEqual([timed.subproc for timed in made], [set()] * 4)
        local.allows["subproc"] = []
        # A name that its file's own listing lacks, on a run with a default: it runs
        # as named, apart from the file, in a container more. That is what running
        # a named test without a listing costs where the name is no test: the valid
        # name beside it is the file's, and adds nothing. Listed or run, the file's
        # one listing and the timings are read as without the names
        typo = f"{x}[typo]"
        whole_file, valid, with_typo = (
            both_ways({"test_full": [full, *nodes]}) for nodes in ([], [x], [x, typo])
        )
        self.assertEqual((whole_file[0], valid), ([0, 0], whole_file))
        (planned, went), (planned_typo, went_typo) = whole_file[1], with_typo[1]
        self.assertEqual((planned[3:], went[3:]), (planned_typo[3:], went_typo[3:]))
        one_call = (["test_full"], [], {}, {"test_full": device}, device)
        self.assertEqual(went[2:], (only_x, [one_call], 1))
        self.assertEqual(went_typo[2], [({"test_full": [typo]}, {}), *only_x])
        # ... and the list's plan has the container more, for 9 s and its handover
        shards = [(s["pool"], s["tests"], s["seconds"]) for s in planned_typo[1]]
        self.assertEqual(shards, [("pool", [x], 9), ("solo", [typo], 9)])
        self.assertEqual(planned_typo[1][:1], planned[1])
        widths = [plan[0]["containers"] for plan in (planned, planned_typo)]
        self.assertEqual((with_typo[0], widths), ([0, 0], [1, 2]))
        # --no-periodic adds its marker to yours
        asked = {"listing": True, "no_periodic": True}
        code, _, _ = local.run_tests({"test_full": [full]}, ["-m", "cuda"], **asked)
        marker = f"(cuda) and ({test.EXCLUDE_PERIODIC_MARKER})"
        self.assertEqual(code, 0)
        self.assertEqual([args for _, args, *_ in local.collected], [["-m", marker]])
        # A test named in full is listed with its file all the same where something
        # could leave it out, or make several of it: your arguments, --no-periodic,
        # or a variable of yours that selects tests, unless it is empty
        variables = ["PYTORCH_TESTING_DEVICE_ONLY_FOR"]
        variables += ["PYTORCH_TESTING_DEVICE_EXCEPT_FOR"]
        variables += ["PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"]
        asks: list[dict[str, Any]] = [{"args": ["-k", "one"]}, {"no_periodic": True}]
        asks += [{"environ": {name: "cuda"}} for name in variables]
        for how in asks:
            local.run_tests({"test_direct": [direct_a]}, listing=True, **how)
            listed = [named for named, *_ in local.collected]
            self.assertEqual(listed, [["test_direct"]], how)
        empty = dict.fromkeys(variables, "")
        local.run_tests({"test_direct": [direct_a]}, listing=True, environ=empty)
        self.assertEqual(local.collected, [])

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_run_tests_held_back(self) -> None:
        # ramjet reads how a test ended from torchci's records, which name a test
        # by its file, innermost class and name. A listing's test whose records it
        # could not tell from another's is sent to no shard: it did not run, which
        # the run's document says with why, and the list
        self.write("test/test_held.py", HELD)
        local = LocalModal(self, ["test_held"], cores=8, built="0.00")
        held, at = "test/test_held.py", "test/test_held.py::"
        ok, first = f"{at}TestA::test_a", f"{at}Outer::Inner::test_same"
        odd, second = f"{at}TestA::testOdd::test_o", f"{at}Other::Inner::test_same"
        unsaid, cpu = f"{at}TestA::test_at::kCPU", f"{at}TestCPU::test_cpu"
        misnamed = "torchci names it otherwise than its node id reads"
        alike = f"torchci's records cannot tell it from {json.dumps(first)}"

        def ran(document: Any) -> tuple[list[list[str]], int, dict[str, Any]]:
            """Each shard's tests, how many passed, and why the others did not run."""
            sent = sorted(tests["test_held"] for tests, _ in local.ran)
            passed = document["outcomes"]["passed"]
            self.assertEqual(document["tests"], passed + len(document["failures"]))
            states = {failure["outcome"] for failure in document["failures"]}
            self.assertEqual(states, {"not_run"})
            why = {f["nodeid"]: (f["message"], f["log"]) for f in document["failures"]}
            return sent, passed, why

        # The one that torchci names otherwise, and the second of two with one
        # name, in the listing's order: the first runs, and is the one named
        whole = {"test_held": [held]}
        code, document, messages = local.run_tests(whole, gpu=None)
        unrun = {odd: (misnamed, None), second: (alike, None)}
        every = [[ok, first, unsaid, cpu]]
        self.assertEqual((code, ran(document)), (1, (every, 4, unrun)))
        self.assertEqual(list(unrun), [f["nodeid"] for f in document["failures"]])
        said = [f"not run: {odd}", f"  {misnamed}", f"not run: {second}", f"  {alike}"]
        self.assertEqual([line for line in messages if line in said], said)
        # A list names them too, and fails as the run does
        code, document, _ = local.run_tests(whole, gpu=None, listing=True)
        not_run = [{"nodeid": nid, "reason": why} for nid, (why, _) in unrun.items()]
        self.assertEqual((code, document["not_run"]), (1, not_run))
        listed = [shard["tests"] for shard in document["shards"]]
        self.assertEqual((listed, document["tests"]), (every, 4))
        # In a file that runs each test in a process of its own, a test that
        # pytest's command line cannot name is not sent either
        local.allows["subproc"] = ["test_held"]
        code, document, _ = local.run_tests(whole, gpu=None)
        alone = "pytest's command line cannot name it, and its file runs each test in a process of its own"
        apart = {**unrun, unsaid: (alone, None)}
        self.assertEqual((code, ran(document)), (1, ([[ok, first, cpu]], 3, apart)))
        local.allows["subproc"] = []
        # With nothing left to send, the run still says which tests did not run
        named = {"test_held": [f"{at}TestA::testOdd"]}
        code, document, _ = local.run_tests(named, ["-k", "test_o"], gpu=None)
        self.assertEqual((code, ran(document)), (1, ([], 0, {odd: (misnamed, None)})))
        self.assertEqual((document["tests"], document["logs"]), (1, None))
        self.assertEqual(document["outcomes"]["not_run"], 1)
        # Tests that are named in full run as given, with no listing: both of the
        # two. torchci's records are then neither's, where no process says that
        # it had one of them alone: each did not run, and says why
        code, document, _ = local.run_tests({"test_held": [first, second]}, gpu=None)
        sent, passed, why = ran(document)
        self.assertEqual((code, local.collected, sent), (1, [], [[first, second]]))
        apart = [alike.replace(json.dumps(first), json.dumps(second)), alike]
        self.assertEqual((passed, [said for said, _ in why.values()]), (0, apart))
        # ... and where one of them is of the file's own listing and the other is
        # named in full, which the default for a GPU keeps out of that listing:
        # both run, each in a shard of its own
        code, document, _ = local.run_tests({"test_held": [held, second]})
        both = [[second], [ok, first, unsaid]]
        self.assertEqual((code, ran(document)), (1, (both, 4, {odd: (misnamed, None)})))
        # The second, listed for its class beside the file's own: it is not sent
        code, document, _ = local.run_tests({"test_held": [held, f"{at}Other"]})
        self.assertEqual((code, ran(document)), (1, ([[ok, first, unsaid]], 3, unrun)))
        self.assertEqual(len(local.collected), 2)
        # ... as a test is that torchci names as no other, listed so
        code, document, _ = local.run_tests({"test_held": [held, f"{at}TestCPU"]})
        both = [[ok, first, unsaid], [cpu]]
        self.assertEqual((code, ran(document)), (1, (both, 4, {odd: (misnamed, None)})))
        # The plan is checked before a shard is sent: one with a test in two
        # shards ends the run there
        planner = test.plan

        def twice(*args: Any, **kwargs: Any) -> Any:
            shards, cap = planner(*args, **kwargs)
            return [*shards, shards[0]], cap

        with mock.patch.object(test, "plan", twice), self.assertRaises(SystemExit):
            local.run_tests(whole, gpu=None)
        self.assertEqual(local.ran, [])
        # A stress trial ends before it runs: it needs each test of a listing
        trial = stress.Trial(progress.Meter(None, Decimal(1)), times.History(), {})
        sizes = test.DEFAULT_CPU_CORES, test.MIB_PER_CORE
        given: tuple[Any, ...] = (lineage.Build("im-1", self.base, taken=0.0),)
        given += (local.commit, run.resources(None, 8, None, *sizes))
        given += ([test.Asked("test_held", test.Origin.FILE)], [], local.work, {})
        del local.ran[:]
        with self.assertLogs(test.log, "ERROR") as logs:
            rate = Decimal("3.60")
            code = test.run_tests(*given, False, rate, rate, build_key="t", trial=trial)
        self.assertEqual((code, local.ran), (1, []))
        self.assertIn("stress needs each test of a listing to run", logs.output[-1])

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_backend_lists(self) -> None:
        # A file that run_test.py runs once on each backend is listed on each. A
        # shard of it has, for each backend, the tests that this backend's listing
        # found, which may be none: no backend keeps a test that only another has
        name = "distributed/test_dist"
        self.write(f"test/{name}.py", "raise ImportError('not collected')\n")
        local = LocalModal(self, [name], cores=8, built="0.00")
        at = f"test/{name}.py::T::test_"
        everywhere, gloo, nccl = f"{at}all", f"{at}gloo", f"{at}nccl"

        def listed(backend: str, *ids: str) -> Any:
            found = {"backend": backend, "status": "ok", "ids": list(ids)}
            found |= {"reason": "", "error": "", "serial": []}
            return {**found, "missing": [], "odd": []}

        parts = [listed("gloo", everywhere, gloo), listed("nccl", nccl, everywhere)]
        parts.append(listed("mpi"))
        with gathers({name: [everywhere, gloo, nccl]}, backends={name: parts}):
            code, _, _ = local.run_tests({name: [f"test/{name}.py"]}, gpu=None)
        lists = {"gloo": [everywhere, gloo], "nccl": [everywhere, nccl], "mpi": []}
        self.assertEqual((code, local.lists), (0, [{name: lists}]))
        # Tests that are named in full are in no listing: every backend keeps them
        code, _, _ = local.run_tests({name: [everywhere, gloo]}, gpu=None)
        self.assertEqual((code, local.lists), (0, [{}]))
        # ... whatever was listed. And a listing under other defaults of ramjet's
        # is not a shard's own: a shard that a listing found has an entry for each
        # of its files, an empty one for a file that it has no backends for
        defaults = (), (("A", "1"),)
        more = {"backends": {name: parts}, "envs": {name: defaults[1]}}
        found = test.listed_on(listings({name: [everywhere]}, **more))
        shards = [test.Shard(1.0, {name: [everywhere]}, env=env) for env in defaults]
        shards.append(test.Shard(1.0, {name: [everywhere]}, env=defaults[1]))
        shards[2].collected = False
        each = {"gloo": [everywhere], "nccl": [everywhere], "mpi": []}
        sent = [test.backend_lists(shard, found) for shard in shards]
        self.assertEqual(sent, [{name: {}}, {name: each}, {}])
        # A backend's listing has the tests of other shards too: a shard's entry
        # has its own, in its own order, and no other's
        wide = {(name, ()): {"gloo": {everywhere, gloo, nccl}, "nccl": {nccl}}}
        mine = test.Shard(1.0, {name: [nccl, everywhere]})
        own = {"gloo": [nccl, everywhere], "nccl": [nccl]}
        self.assertEqual(test.backend_lists(mine, wide), {name: own})
        # Two selections of one file under the same defaults, of which the second
        # has lost a test to the first: what a backend listed for the second does
        # not put that test back where the first's listing of it failed
        x, y = f"{at}x", f"{at}y"
        failed = {**listed("nccl"), "status": "failed"}
        one = listings({name: [x]}, backends={name: [listed("gloo", x), failed]})
        two = listings({name: [y]}, backends={name: [listed("nccl", x, y)]})
        found = test.listed_on([*one, *two])
        self.assertEqual(found, {(name, ()): {"gloo": {x}, "nccl": {y}}})

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_wider_plans(self) -> None:
        # The three ways a request plans more than it did when ramjet dropped a name
        # or a listing's tests, each at the least that makes the difference. A
        # container has one test process here, and costs a tenth of a cent for
        # each second billed
        wide = [f"test/test_wide.py::TestW::test_{n}" for n in range(24)]
        self.write("test/test_wide.py", f"tests = {wide!r}\n" + LISTS)
        plain, marked = (f"test/test_both.py::TestB::test_{case}" for case in "ab")
        both = f"tests = {[plain, marked]!r}\nserial = tests[1:]\n"
        self.write("test/test_both.py", both + LISTS)
        last = ["test/test_last.py::TestB::test_b"]
        self.write("test/test_last.py", f"tests = serial = {last!r}\n" + LISTS)
        runs = ["test_wide", "test_both", "test_last"]
        local = LocalModal(self, runs, cores=2, built="0.00")

        def planned(names: Any, **how: Any) -> tuple[Any, ...]:
            """What the list of a request plans, without a cap unless how has one:
            its exit code, the containers, their dollars, and each kind of shard
            there is, by pool, seconds and number of tests."""
            how = {"max_containers": 0, **how}
            code, document, _ = local.run_tests(names, listing=True, **how)
            estimate, shards = document["estimate"], document["shards"]
            kinds = {(s["pool"], s["seconds"], len(s["tests"])) for s in shards}
            return code, estimate["containers"], estimate["cost_usd"], sorted(kinds)

        # A name that no test has is sent, so that the run can say so. Beside the
        # test that it starts as, it is a test more, where only an equal name is
        # the same test: of a file whose tests take 4 s each until they are timed,
        # 89 named in full fill one container, and the 90th makes it two. 379
        # billed seconds become 406
        cold = [f"test/inductor/test_cold.py::TestC::test_{n}" for n in range(89)]
        one = 0, 1, 0.38, [("solo", 364, 89)]
        for more in ([], cold[:1]):
            named = {"inductor/test_cold": [*cold, *more]}
            self.assertEqual(planned(named, gpu=None), one)
        named = {"inductor/test_cold": [*cold, f"{cold[0]}[typo]"]}
        self.assertEqual(planned(named, gpu=None), (0, 2, 0.41, [("solo", 188, 45)]))
        # Tests that a listing lost are planned once it has them. A file with a test
        # that runs beside others and one that runs alone takes a container for
        # each: the listing with the last of them only took one
        whole = planned({"test_both": ["test/test_both.py"]})
        self.assertEqual(whole, (0, 2, 0.05, [("pool", 9, 1), ("solo", 9, 1)]))
        whole = planned({"test_last": ["test/test_last.py"]})
        self.assertEqual(whole, (0, 1, 0.02, [("solo", 9, 1)]))
        # Less work can make the automatic plan wider. 24 tests of two minutes run
        # two to a container beside a shard that takes four minutes anyway: 13
        # containers. Without that shard nothing takes that long, and each test has
        # a container: 24, done in half the time, for 13 billed seconds more
        timed = measurements(dict.fromkeys(wide, 120))
        local.fetch.return_value = timed.history, times.History()
        file = {"test_wide": ["test/test_wide.py"]}
        auto = {"max_containers": None, "dir_files": {"test_wide", "test_unrun"}}
        direct = [f"test/test_direct.py::TestD::test_{n}" for n in range(240)]
        beside = planned({**file, "test_direct": direct}, **auto)
        long = [("pool", 248, 2), ("solo", 248, 240)]
        self.assertEqual(beside, (0, 13, 3.42, long))
        alone = planned(file, **auto)
        self.assertEqual(alone, (0, 24, 3.43, [("pool", 128, 1)]))
        # ... which is the plan beside a file that run_test.py doesn't run there
        # and 240 tests named in it: they are no longer sent
        unrun = "test/test_unrun.py"
        barred = [unrun, *(f"{unrun}::TestU::test_{n}" for n in range(240))]
        unsent = planned({**file, "test_unrun": barred}, **auto)
        self.assertEqual(unsent, (1, *alone[1:]))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    @unittest.skipUnless(shutil.which("setsid"), "needs util-linux's setsid")
    def test_execute(self) -> None:
        (self.repo / "sub").mkdir()
        script = 'printf %s "$1" > out; echo to stdout; echo to stderr >&2; exit 3'
        command = ["sh", "-c", script, "sh", "a b"]
        said = io.TextIOWrapper(io.BytesIO())
        with mock.patch.object(run, "PID_FILE", str(self.tmp / "pid")):
            with mock.patch.object(sys, "stdout", said):
                self.assertEqual(run.execute(LocalRunner(self.repo), command, "sub"), 3)
        self.assertEqual((self.repo / "sub/out").read_text(), "a b")  # as given
        # Both of its streams, whole and in the order it wrote them
        self.assertEqual(said.buffer.getvalue(), b"to stdout\nto stderr\n")
        self.assertRegex((self.tmp / "pid").read_text(), r"^\d+\n$")


class TestLineage(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_build_config(self) -> None:
        environ = {
            "BUILD_TEST": "0",
            "CMAKE_PREFIX_PATH": "/opt/conda",
            "CUDA_PATH": "/usr/local/cuda",
            "DEBUG": "1",
            "MAX_JOBS": "8",
            "TORCH_CUDA_ARCH_LIST": "9.0",
            "USE_CUDA": "1",
        }
        names = ["BUILD_TEST", "DEBUG", "TORCH_CUDA_ARCH_LIST", "USE_CUDA"]
        config = {name: environ[name] for name in names}
        self.assertEqual(lineage.build_config(environ), config)
        # ... but for those that name a secret, which a KEY in a name alone is not
        secrets = ["BUILD_API_KEY", "USE_SECRET_TOKEN", "PYTORCHBOT_TOKEN"]
        secrets += ["TORCH_TCPSTORE_TLS_KEY"]
        yours = {**environ, **dict.fromkeys(secrets, "secret")}
        self.assertEqual(lineage.build_config(yours), config)
        public = ["PYTORCH_TESTING_DEVICE_ONLY_FOR_KEY", "TORCH_COMPILE_CACHE_KEY_TAG"]
        kept = [name for name in (*secrets, *public) if not lineage.is_secret_env(name)]
        self.assertEqual(kept, public)

    def test_key(self) -> None:
        config = {"USE_CUDA": "1", "DEBUG": "1"}
        key = lineage.key("ci-image:a", config)
        self.assertEqual(key, lineage.key("ci-image:a", dict(reversed(config.items()))))
        self.assertNotEqual(key, lineage.key("ci-image:b", config))
        self.assertNotEqual(key, lineage.key("ci-image:a", {"USE_CUDA": "1"}))
        # A lineage is one recipe's too
        made = lineage.key("ci-image:a", config, "a recipe")
        self.assertEqual(made, lineage.key("ci-image:a", config, "a recipe"))
        other = lineage.key("ci-image:a", config, "another")
        self.assertEqual(len({key, made, other}), 3)

    def test_usable_and_due(self) -> None:
        build = lineage.Build("im-1", "abc", taken=0.0)
        self.assertIsNone(lineage.usable(None, 0.0))
        self.assertIs(lineage.usable(build, lineage.EXPIRES_AFTER - 1), build)
        self.assertIsNone(lineage.usable(build, lineage.EXPIRES_AFTER))
        self.assertFalse(lineage.due(build, lineage.RENEW_AFTER))
        self.assertTrue(lineage.due(build, lineage.RENEW_AFTER + 1))

    def test_read_by_build(self) -> None:
        read = frozenset({"aten/src/ATen/native/Linear.cpp", "torchgen/gen.py"})
        xpu_pin = ".ci/docker/ci_commit_pins/triton-xpu.txt"
        cases = [
            ("torch/nn/modules/linear.py", "M", False),
            ("test/test_new.py", "A", False),
            ("torch/csrc/README.md", "M", False),
            ("aten/src/ATen/native/Linear.cpp", "M", True),
            ("torchgen/gen.py", "D", True),
            ("torch/csrc/new.cpp", "A", True),
            ("caffe2/CMakeLists.txt", "M", True),
            ("cmake/Modules/FindFoo.cmake", "M", True),
            ("setup.py", "M", True),
            (".ci/docker/ci_commit_pins/triton.txt", "M", True),  # a Triton pin bump
            (xpu_pin, "M", False),  # ... of the package that an XPU build installs
            (".ci/docker/triton_xpu_version.txt", "M", False),
            ("third_party/fbgemm", "M", True),  # a submodule bump
            ("torch/_native/ops.py", "M", True),
            ("tools/generate_torch_version.py", "M", True),  # what writes version.py
            ("tools/strtobool.py", "M", True),
            ("tools/metadata/version.py", "M", True),  # what pip asks for the version
            ("tools/nightly.py", "M", False),
        ]
        for path, status, builds in cases:
            with self.subTest(path=path, status=status):
                found = lineage.read_by_build({path: status}, read, {})
                self.assertEqual(found, [path] if builds else [])
                if builds:  # no less before a build has said what it reads
                    self.assertTrue(lineage.might_affect_build({path: status}, {}))
        changes = {
            "setup.py": "M",
            "torch/nn/functional.py": "M",
            "aten/src/ATen/native/Linear.cpp": "M",
        }
        found = lineage.read_by_build(changes, read, {})
        self.assertEqual(found, ["setup.py", "aten/src/ATen/native/Linear.cpp"])
        # The Triton pins that count are those of the package the build installs: a
        # moved XPU pin rebuilds an XPU image, and no other
        pins = {xpu_pin: "M", ".ci/docker/ci_commit_pins/triton.txt": "M"}
        for config, pin in [({"USE_XPU": "1"}, xpu_pin), ({"USE_XPU": "0"}, None)]:
            found = lineage.read_by_build(pins, read, config)
            self.assertEqual(found, [pin or ".ci/docker/ci_commit_pins/triton.txt"])
            xpu = lineage.might_affect_build({xpu_pin: "M"}, config)
            self.assertEqual(xpu, pin is not None)

    def test_records(self) -> None:
        commit, read = "0123456789abcdef" * 2 + "01234567", frozenset({"b.cpp", "a.h"})
        made = lineage.Build("im-1", commit, 1.5, read, "key", REF)
        raw = lineage.encode(made)
        self.assertEqual(lineage.decode(raw, "key", IMAGE), made)
        self.assertEqual(raw, lineage.encode(made))  # the same bytes each time
        record = json.loads(gzip.decompress(raw))
        self.assertEqual(record["inputs"], ["a.h", "b.cpp"])
        # A record of another lineage is none, and so is one that lacks a field or
        # has one that can't be, and what is no record at all
        wrong = not_records(made)
        for what, payload in wrong.items():
            with self.subTest(wrong=what):
                self.assertIsNone(lineage.decode(payload, "key", IMAGE))
        # A lineage keeps what it started on: CI's image as an earlier .ci/docker
        # made it is as good. One that starts in the registry which every build
        # goes to has its records too
        rest = "im-1", commit, 2, read, "key"
        earlier = lineage.Build(*rest, f"{IMAGE}-{'89ab' * 10}")
        self.assertEqual(lineage.decode(lineage.encode(earlier), "key", IMAGE), earlier)
        open_to_all = IMAGE.replace("trusted/", "")
        other = lineage.Build(*rest, f"{open_to_all}-{'0' * 40}")
        elsewhere = lineage.encode(other)
        self.assertEqual(lineage.decode(elsewhere, "key", open_to_all), other)
        self.assertIsNone(lineage.decode(elsewhere, "key", IMAGE))
        # In ramjet's directory a record replaces the last one whole
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch, "key.json.gz")
            self.assertIsNone(lineage.read(path, "key", IMAGE))
            lineage.write(path, made)
            lineage.write(path, earlier)
            self.assertEqual(lineage.read(path, "key", IMAGE), earlier)
            self.assertIsNone(lineage.read(path, "another key", IMAGE))
            self.assertEqual(os.listdir(scratch), ["key.json.gz"])
            with mock.patch.object(os, "replace", side_effect=OSError("full")):
                self.assertRaises(OSError, lineage.write, path, made)
            self.assertEqual(lineage.read(path, "key", IMAGE), earlier)
            for what, payload in wrong.items():
                path.write_bytes(payload)
                self.assertIsNone(lineage.read(path, "key", IMAGE), what)
            # One that is there and can't be read is no reason to build anew
            path.unlink()
            path.mkdir()
            with exits(self, f"cannot read the build record {path}"):
                lineage.read(path, "key", IMAGE)


@skipIfWindows(msg="ramjet runs on Linux and macOS")
class TestRecipe(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def loaded(self, file: Path, read: Any = None) -> Any:
        """The recipe at file, as ramjet loads its own. With read, in place of the
        loader's one reading of the file."""
        loader = FromSource("a_recipe", str(file))
        spec = importlib.util.spec_from_loader("a_recipe", loader)
        if spec is None:
            self.fail("no spec")
        module = importlib.util.module_from_spec(spec)
        with mock.patch.object(loader, "get_data", read or loader.get_data):
            loader.exec_module(module)
        return module

    def test_digest(self) -> None:
        # A lineage's key has the recipe and the builder's helper, as they were
        # loaded. An edit to either makes another lineage: one elsewhere doesn't
        files, package = ("recipe", "inputs", "build"), REPO_ROOT / "tools/ramjet"
        ramjet = {name: (package / f"{name}.py").read_text() for name in files}
        self.assertIsInstance(recipe.__loader__, FromSource)
        loaded = recipe.SOURCE.decode(), recipe.HELPER.decode()
        self.assertEqual(loaded, (ramjet["recipe"], ramjet["inputs"]))

        def digest(**texts: str) -> str:
            """Of the recipe as loaded from a copy of ramjet where these files have
            these texts."""
            with tempfile.TemporaryDirectory() as tmp:
                for name in files:
                    Path(tmp, f"{name}.py").write_text(texts.get(name, ramjet[name]))
                return self.loaded(Path(tmp, "recipe.py")).DIGEST

        self.assertEqual(digest(), recipe.DIGEST)
        pin = '".ci/docker/ci_commit_pins/triton.txt"'  # one of the runtime files
        self.assertIn(pin, ramjet["recipe"])
        self.assertIn("sorted(", ramjet["inputs"])
        digests = [digest(recipe=ramjet["recipe"].replace(pin, '"another.txt"'))]
        digests += [digest(inputs=ramjet["inputs"].replace("sorted(", "list("))]
        # A line that moves from the end of one file to the start of the other
        # leaves the two the same when read on end, and is an edit too
        line = "MOVED = 1\n"
        digests += [digest(recipe=ramjet["recipe"] + line)]
        digests += [digest(inputs=line + ramjet["inputs"])]
        keys = {lineage.key("ci:a", {}, made) for made in (*digests, recipe.DIGEST)}
        self.assertEqual(len(keys), 5)
        logged = "builder: saving the build image"
        self.assertIn(logged, ramjet["build"])
        there = digest(build=ramjet["build"].replace(logged, "builder: saving"))
        self.assertEqual(there, recipe.DIGEST)

    def test_runs_what_it_hashes(self) -> None:
        # Python keeps a file's bytecode through an edit that leaves its size and
        # time as they were, and then runs what the file no longer says. The recipe
        # runs from its file as read once, so its digest is of what it does
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp, "recipe.py")
            said = (REPO_ROOT / "tools/ramjet/recipe.py").read_text()
            file.write_text(said)
            shutil.copy(REPO_ROOT / "tools/ramjet/inputs.py", tmp)
            first = self.loaded(file)
            self.assertEqual((first.SUBMODULE_JOBS, first.DIGEST), (8, recipe.DIGEST))
            kept = importlib.util.cache_from_source(str(file))
            by_time = py_compile.PycInvalidationMode.TIMESTAMP
            py_compile.compile(str(file), cfile=kept, invalidation_mode=by_time)
            edited = said.replace("SUBMODULE_JOBS = 8\n", "SUBMODULE_JOBS = 9\n")
            self.assertEqual((len(edited), edited == said), (len(said), False))
            now = edited.encode()
            stat = file.stat()
            file.write_text(edited)
            os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            # Python's own loader runs the bytecode, which is not what the file says
            spec = importlib.util.spec_from_file_location("stale_recipe", file)
            stale = importlib.util.module_from_spec(spec)
            vars(stale)["SOURCE"] = now
            spec.loader.exec_module(stale)
            self.assertEqual((stale.SUBMODULE_JOBS, stale.SOURCE), (8, now))
            # ... and ramjet's the file, under another digest
            second = self.loaded(file)
            self.assertEqual((second.SUBMODULE_JOBS, second.SOURCE), (9, now))
            self.assertIn("--jobs 9", second.SUBMODULES)
            self.assertNotEqual(second.DIGEST, first.DIGEST)
            # An edit made while the recipe loads comes too late for both: what was
            # read is what runs and what the digest is of
            read = FromSource("a_recipe", str(file)).get_data

            def read_before_an_edit(name: str) -> bytes:
                data = read(name)
                file.write_text(said)
                return data

            third = self.loaded(file, read_before_an_edit)
            self.assertEqual(file.read_text(), said)
            self.assertEqual((third.SUBMODULE_JOBS, third.SOURCE), (9, now))
            self.assertEqual(third.DIGEST, second.DIGEST)

    def test_xpu(self) -> None:
        # The Triton installer takes any USE_XPU but an empty one for a yes. A
        # build that says no, as CMake reads it, runs it without the variable ...
        work = Path("/tmp/ramjet/inputs.py"), Path("/tmp/ramjet/build.inputs")
        asked = {"bundle": None, "target": "abc", "ensure_commit": None}
        asked |= {"script": work[0], "inputs": work[1]}
        installer = "bash scripts/install_triton_wheel.sh"
        no = ["0", "OFF", "no", "False", "n", "ignore", "NOTFOUND", "", "XPU-notfound"]
        for value in no:
            with self.subTest(USE_XPU=value):
                config = {"USE_XPU": value, "USE_CUDA": "0"}
                self.assertFalse(recipe.xpu(config))
                made = recipe.plan(config, True, None, **asked)
                said = "\n".join(step.command for step in made.steps)
                self.assertIn(f"retry env -u USE_XPU {installer} &&", said)
                # ... and its other steps keep it
                self.assertEqual(made.env["USE_XPU"], value)
        for config in ({}, {"USE_XPU": "1"}, {"USE_XPU": "on"}, {"USE_XPU": "xpu"}):
            with self.subTest(config=config):
                self.assertEqual(recipe.xpu(config), bool(config))
                made = recipe.plan(config, True, None, **asked)
                said = "\n".join(step.command for step in made.steps)
                self.assertIn(f"retry {installer} &&", said)
        # The pins that a build reads are those of the Triton it installs: a
        # change to the other's leaves the installer out of an incremental build
        pins = (".ci/docker/triton_version.txt", ".ci/docker/ci_commit_pins/triton.txt")
        xpu_pins = [pin.replace("triton", "triton-xpu") for pin in pins]
        xpu_pins[0] = ".ci/docker/triton_xpu_version.txt"
        for config, read, others in [
            ({"USE_XPU": "0"}, pins, xpu_pins),
            ({}, pins, xpu_pins),
            ({"USE_XPU": "1"}, xpu_pins, pins),
        ]:
            runtime = recipe.runtime_files(config)
            self.assertEqual(sorted(runtime & {*pins, *xpu_pins}), sorted(read))
            for pin in (*read, *others):
                made = recipe.plan(config, False, {pin: "M"}, **asked)
                said = "\n".join(step.command for step in made.steps)
                self.assertEqual(installer in said, pin in read, (config, pin))

    def test_plan(self) -> None:
        # What a builder does: each command by bash, with the log getting stderr
        # too, in /pytorch but for the clone that puts it there. Then, once the
        # list of what the build read is fetched, your files go
        work = Path("/tmp/my dir/inputs.py"), Path("/tmp/my dir/build.inputs")
        asked = {"target": "abc", "ensure_commit": None, "script": work[0]}
        asked |= {"bundle": Path("/tmp/my dir/build.bundle"), "inputs": work[1]}
        made = recipe.plan({"DEBUG": "1"}, True, None, **asked)
        self.assertEqual(made.steps[0], (recipe.CLONE, "/"))
        self.assertEqual({step.workdir for step in made.steps[1:]}, {"/pytorch"})
        fetch = "git fetch -q '/tmp/my dir/build.bundle' refs/worktree/ramjet"
        self.assertEqual(made.steps[1].shell(), ["bash", "-c", f"exec 2>&1; {fetch}"])
        listed = "python '/tmp/my dir/inputs.py' /pytorch '/tmp/my dir/build.inputs'"
        self.assertEqual(made.steps[-1].command, listed)
        self.assertEqual(made.cleanup, ("rm -r '/tmp/my dir'", "/pytorch"))
        # The workspace's compiler cache is no part of an image, nor of the plan
        said = "\n".join(step.command for step in made.steps)
        self.assertNotIn(recipe.CACHE_MOUNT, said)
        # Its environment: its own settings, with a job for each core a builder can
        # burst to, and your build variables
        self.assertEqual(made.env, {**recipe.BUILDER_ENV, "DEBUG": "1"})
        self.assertEqual(made.env["MAX_JOBS"], str(recipe.MAX_JOBS))
        # An incremental build doesn't clone
        made = recipe.plan({}, False, {}, **asked)
        self.assertNotIn(recipe.CLONE, [step.command for step in made.steps])


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipUnless(shutil.which("cmake") and shutil.which("ninja"), "needs CMake")
class TestInputs(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_build_inputs(self) -> None:
        sources = {
            "CMakeLists.txt": CMAKE_LISTS,
            "demo.c": '#include "demo.h"\nint demo(void) { return DEMO; }\n',
            "demo.h": "#define DEMO 1\n",
        }
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch).resolve()
            for name, text in sources.items():
                (root / name).write_text(text)
            build = root / "build"
            cmake = ["cmake", "-G", "Ninja", "-S", root, "-B", build]
            subprocess.run(cmake, check=True, capture_output=True)
            subprocess.run(["ninja", "-C", build], check=True, capture_output=True)
            self.assertEqual(inputs.build_inputs(str(root)), sorted(sources))


@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestRun(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_resources(self) -> None:
        self.assertEqual(run.resources(None, None, None), (None, 8, 65536))
        self.assertEqual(run.resources("H100:2", None, None), ("H100:2", 16, 131072))
        self.assertEqual(run.resources("B200:8", None, None), ("B200:8", 64, 344064))
        self.assertEqual(run.resources(None, 32, None), (None, 32, 262144))
        self.assertEqual(run.resources("B200:8", 2, None), ("B200:8", 2, 16384))
        self.assertEqual(run.resources("H100", 64, 8192), ("H100", 64, 8192))

        def sized(gpu: str | None, cpu: int | None = None) -> Any:
            """One of test's containers: by default, the cores that fit 9 in 10 of
            the processes its GPUs have room for, and 4 GiB for each."""
            sizes = test.default_cores_per_gpu(gpu), test.MIB_PER_CORE
            return run.resources(gpu, cpu, None, *sizes)

        small, large = (4, 16384), (8, 32768)
        sizes = {None: large, "T4": small, "L4": small, "A10": small, "L4:2": small}
        sizes |= {"A100-40GB": large, "L40S": large, "H100": (16, 65536)}
        sizes |= {"H100:2": (16, 65536), "B200": (32, 131072)}
        self.assertEqual({gpu: sized(gpu)[1:] for gpu in sizes}, sizes)
        self.assertEqual(sized("L4", 4), ("L4", 4, 16384))
        # What they bill an hour, and for each test process: pinned, so that no
        # change inflates what a run spends unseen
        rates = {"L4": ("1.1172", "0.3724"), "L4:2": ("1.9172", "0.6391")}
        rates |= {"H100": ("5.2188", "0.4744"), "H100:2": ("9.1688", "0.8335")}
        for gpu, (hourly, each) in rates.items():
            rate = run.hourly_rate(sized(gpu), RATES, kind="")
            procs = test.at_once(sized(gpu), quiet=True)
            self.assertAlmostEqual(float(rate), float(hourly), places=3)
            self.assertAlmostEqual(float(rate / procs), float(each), places=3)

    def test_hourly_rate(self) -> None:
        def rate(*request: Any) -> Decimal:  # from --gpu, --cpu and --memory
            return run.hourly_rate(run.resources(*request), RATES)

        core, gib = RATES["cpu_hour_cost_sandbox"], RATES["mem_gib_hour_cost_sandbox"]
        host = 8 * core + 64 * gib  # 8 cores and 64 GiB
        self.assertEqual(rate(None, None, None), host)
        self.assertEqual(rate(None, 32, None), 32 * core + 256 * gib)
        self.assertEqual(rate(None, 8, 8192), 8 * core + 8 * gib)
        gpus = {
            "H100": "h100",
            "H100!": "h100",
            "A10": "a10g",
            "A100": "a100_40gb",
            "A100-80GB": "a100_80gb",
            "RTX-PRO-6000": "rtx6000",
            "B200+": "b200",
        }
        for gpu, name in gpus.items():
            with self.subTest(gpu=gpu):
                gpu_rate = RATES[f"gpu_hour_cost_{name}"]
                self.assertEqual(rate(gpu, None, None), host + gpu_rate)
        no_h100 = {k: v for k, v in RATES.items() if k != "gpu_hour_cost_h100"}
        with exits(self, "no GPU named h100"):
            run.hourly_rate(run.resources("H100", None, None), no_h100)
        # One of test's containers bills its cores and memory as a Function
        small = run.resources("L4", 4, 16384)
        function = 4 * RATES["cpu_hour_cost"] + 16 * RATES["mem_gib_hour_cost"]
        billed = run.hourly_rate(small, RATES, kind="")
        self.assertEqual(billed, function + RATES["gpu_hour_cost_l4"])
        # The builder bills its actual CPU and memory seconds at sandbox rates
        usage = build.Usage(180.0 * build.BUILDER_CORES, 180.0 * build.BUILDER_GIB)
        floor = build.BUILDER_CORES * core + build.BUILDER_GIB * gib
        self.assertEqual(build.cost(usage, RATES), floor / 20)

    def test_start(self) -> None:
        size = run.resources("L4", None, None)
        with mock.patch.object(run, "modal") as modal:
            run.start(lineage.Build("im-1", "commit", 0.0), size, 60)
        # Runners have an app of their own, and each says whose it is
        modal.App.lookup.assert_called_once_with("ramjet-run", create_if_missing=True)
        asked = modal.Sandbox.create.call_args.kwargs
        self.assertEqual((asked["gpu"], asked["idle_timeout"]), ("L4", 60))
        self.assertEqual(asked["tags"], {"user": getpass.getuser()})

    def test_idle_timeout(self) -> None:
        def idle(gpu: str | None) -> int:
            return run.idle_timeout(run.resources(gpu, None, None), RATES)

        self.assertEqual(idle(None), run.IDLE_MAX_SECONDS)
        self.assertEqual(idle("H100"), run.IDLE_MAX_SECONDS)
        # 8 B200s with 64 cores and 336 GiB bill $67.15 an hour: $2.50 is 134 s
        self.assertEqual(idle("B200:8"), 134)

    def test_show(self) -> None:
        h100, cpu = run.resources("H100:8", None, None), run.resources(None, None, None)
        with self.assertLogs(run.log, "INFO") as logs:
            run.show("sb-new", False, h100, Decimal("48.75"))
            run.show("sb-warm", True, cpu, Decimal("2.672"))
        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [
                "sandbox sb-new (new): \033[31m$48.75/h\033[0m • H100 × 8 • 64 cores • 336 GiB",
                "sandbox sb-warm (warm): \033[31m$2.67/h\033[0m • no GPU • 8 cores • 64 GiB",
            ],
        )

    def test_runs_on(self) -> None:
        cuda13 = "7.5;8.0;8.6;9.0;10.0;12.0+PTX"
        cuda12 = "5.0;6.0;7.0;7.5;8.0;8.6;9.0"
        for name, gpu in run.GPUS.items():
            with self.subTest(gpu=name):
                blackwell = gpu.capability >= (10, 0)
                self.assertTrue(run.runs_on(gpu.capability, cuda13))
                self.assertEqual(run.runs_on(gpu.capability, cuda12), not blackwell)
        self.assertFalse(run.runs_on((10, 0), "9.0"))
        self.assertTrue(run.runs_on((10, 0), "9.0+PTX"))  # the driver compiles PTX
        self.assertTrue(run.runs_on((8, 9), "7.5 8.6"))  # CI separates with spaces
        self.assertTrue(run.runs_on((10, 0), "Hopper"))  # not judged
        with exits(self, "can't run on B200:8"):
            run.check_archs("B200:8", cuda12)
        run.check_archs(None, cuda12)
        for name, gpu in run.GPUS.items():
            with self.subTest(build_arch=name):
                self.assertTrue(run.runs_on(gpu.capability, run.build_arch(name)))
        self.assertEqual(run.build_arch("L4:2"), "8.9")
        self.assertEqual(run.build_arch("H100!"), "9.0")
        self.assertEqual(run.build_arch("B300"), "10.0")


@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestBuild(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_ci_image_name(self) -> None:
        names = [
            "pytorch-linux-jammy-cuda12.6-cudnn9-py3.11-gcc11",
            "pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11",
            "pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11-inductor-benchmarks",
            "pytorch-linux-jammy-cuda13.2-cudnn9-py3.12-gcc11",
            "pytorch-linux-jammy-cuda13.4-cudnn9-py3.11-clang20",
        ]
        found = build.CI_IMAGE_NAME.findall(",\n".join(names) + ",")
        self.assertEqual(found, [(names[0], "12.6"), (names[1], "13.2")])

    def test_ci_python(self) -> None:
        script = (
            "  pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11)\n"
            "    CUDA_VERSION=13.2.2\n"
            "    ANACONDA_PYTHON_VERSION=3.11\n"
            "    ;;\n"
            "  pytorch-linux-jammy-cuda13.2-cudnn9-py3.12-gcc11)\n"
            "    ANACONDA_PYTHON_VERSION=3.12\n"
            "    ;;\n"
        )
        name = "pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11"
        self.assertEqual(build.ci_python(script, name), "3.11")
        with exits(self, "no Python"):
            build.ci_python(script, name.replace("13.2", "12.8"))

    def test_facts_of_this_checkout(self) -> None:
        # What CI says at this checkout's own commit, where git can read it
        head = ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]
        commit = subprocess.run(head, capture_output=True, text=True)
        if commit.returncode != 0:
            self.skipTest("needs this checkout's git")
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(REPO_ROOT):
            with unloaded():
                ci = build.facts(commit.stdout.strip(), Path(tmp))
                archs = build.official_archs(ci, ci.stable_cuda)
            extracted = sorted(path.name for path in ci.root.iterdir())
        self.assertEqual(extracted, [".ci", ".github"])
        self.assertEqual(ci.registry, build.TRUSTED)
        self.assertIn(ci.stable_cuda, ci.images)
        self.assertTrue(ci.pythons)
        self.assertRegex(archs, r"^\d+\.\d+(\+PTX)?(;\d+\.\d+(\+PTX)?)*$")

    def test_default_config(self) -> None:
        ci = ci_facts()
        self.assertEqual(build.default_config(ci, "13.2", None), {"USE_CUDA": "0"})
        self.assertEqual(
            build.default_config(ci, "13.2", "H100"),
            {"USE_FBGEMM": "0", "TORCH_CUDA_ARCH_LIST": "9.0"},
        )
        self.assertEqual(
            build.default_config(ci, "12.6", "L4"), {"TORCH_CUDA_ARCH_LIST": "8.9"}
        )
        official = mock.patch.object(build, "official_archs", return_value="8.0;9.0")
        with official as archs:
            self.assertEqual(
                build.default_config(ci, "13.2", None, {"USE_CUDA": "1"}),
                {
                    "USE_CUDA": "1",
                    "TORCH_CUDA_ARCH_LIST": "8.0;9.0",
                    "USE_FBGEMM": "0",
                },
            )
            archs.assert_called_once_with(ci, "13.2")
            self.assertEqual(
                build.default_config(ci, "12.6", None, {"TORCH_CUDA_ARCH_LIST": "9.0"}),
                {"USE_CUDA": "1", "TORCH_CUDA_ARCH_LIST": "8.0;9.0"},
            )

    def test_toolchain(self) -> None:
        # The toolchain is named with the Python that is used, the image's own too:
        # with the registry for a lineage, and without it for the tests' timings
        ci, context = ci_facts("base", root=Path("/ci")), Path("/ci/.ci/docker")
        image, tree = ci.images["13.2"], REF[-40:]
        named = [build.toolchain_id(image, python) for python in ("3.11", "3.14t")]
        self.assertEqual(named, ["a+python3.11", "a+python3.14t"])
        # What CI says at the base commit goes to the recipe as it is: where the
        # image is, its name and Python, the tree hash of .ci/docker and CI's files
        with (
            mock.patch.object(build, "git", return_value=tree) as git,
            mock.patch.object(recipe, "toolchain") as layers,
        ):
            self.assertIs(build.toolchain(ci, image, "3.13"), layers.return_value)
        git.assert_called_once_with("rev-parse", "base:.ci/docker")
        told = build.TRUSTED, "a", "3.11", "3.13", tree, context
        layers.assert_called_once_with(*told)

        def layered(own: str, python: str) -> tuple[Any, str]:
            """How the recipe installs a Python, if it does, and the reference."""
            told = build.TRUSTED, "a", own, python, tree, context
            with mock.patch("modal.Image.from_registry") as registry:
                made, ref = recipe.toolchain(*told)
            registry.assert_called_once_with(ref)
            pulled = registry.return_value
            install = pulled.dockerfile_commands
            based = install.return_value if install.called else pulled
            based.apt_install.assert_called_once_with("lld")
            return install, ref

        # The recipe pulls CI's image under the tag of that tree, and decides what
        # goes on it: the Python to build with, from CI's files, if it isn't its own
        install, ref = layered("3.11", "3.14t")
        self.assertEqual(ref, REF)
        self.assertEqual(install.call_args.kwargs, {"context_dir": context})
        self.assertIn("ENV PYTHON_VERSION=3.14", install.call_args.args)
        self.assertIn("ENV PYTHON_FREETHREADED=1", install.call_args.args)
        self.assertFalse(layered("3.11", "3.11")[0].called)
        # ... so a lineage that pins the Python CI's image had keeps it when CI's
        # image moves on to another
        self.assertTrue(layered("3.12", "3.11")[0].called)
        # A record with that reference is one of the lineage that starts on the image
        made = lineage.Build("im-1", "0" * 40, 0.0, frozenset(), "key", ref)
        self.assertEqual(lineage.decode(lineage.encode(made), "key", IMAGE), made)

    def test_shared(self) -> None:
        # A base build that the workspace shares is its record, under its key
        commit, read = "0123456789abcdef" * 2 + "01234567", frozenset({"a.h"})
        made = lineage.Build("im-1", commit, time.time(), read, "key", REF)
        volume = mock.MagicMock()
        batch = volume.batch_upload.return_value.__enter__.return_value
        with mock.patch.object(build.modal.Volume, "from_name", return_value=volume):
            build.save_shared(made)
            (sent, name), _ = batch.put_file.call_args
            raw = sent.getvalue()
            self.assertEqual((name, raw), ("key.json.gz", lineage.encode(made)))
            volume.read_file.return_value = [raw[:9], raw[9:]]
            now = time.time()
            self.assertEqual(build.load_shared("key", IMAGE, now), build.Shared(made))
            volume.read_file.assert_called_with("key.json.gz")
            # ... while it lasts, and for that key and what its lineage starts on
            late = now + lineage.EXPIRES_AFTER
            nothing = build.Shared(None)
            self.assertEqual(build.load_shared("key", IMAGE, late), nothing)
            self.assertEqual(build.load_shared("other", IMAGE, now), nothing)
            open_to_all = IMAGE.replace("trusted/", "")
            self.assertEqual(build.load_shared("key", open_to_all, now), nothing)
            # What is no record of the lineage is none here either
            for what, payload in not_records(made).items():
                volume.read_file.return_value = [payload]
                self.assertEqual(build.load_shared("key", IMAGE, now), nothing, what)
            volume.read_file.side_effect = FileNotFoundError
            self.assertEqual(build.load_shared("key", IMAGE, now), nothing)
            # One that couldn't be read may be there
            volume.read_file.side_effect = OSError("no connection")
            unread = build.Shared(None, ok=False)
            self.assertEqual(build.load_shared("key", IMAGE, now), unread)

    def test_build(self) -> None:
        def built(seconds: float = 10.0, **how: Any) -> tuple[Any, Any, list[str]]:
            """Build on a stand-in for Modal's builder, which is there for so long.
            Returns what build() does, Modal's stand-in, and the builder's scripts."""
            builder = mock.MagicMock()
            builder.exec.return_value.stdout = []
            builder.exec.return_value.wait.return_value = 0
            builder.snapshot_filesystem.return_value.object_id = "im-1"

            def fetch(remote: str, local: Path) -> None:  # the builder's list
                self.assertEqual(remote, str(local))
                local.write_text("aten/a.cpp\nc10/b.h\n")

            def upload(local: Path, remote: str) -> None:
                sent[Path(remote).name] = local.read_bytes() if local.exists() else None

            sent: dict[str, bytes | None] = {}
            builder.filesystem.copy_to_local.side_effect = fetch
            builder.filesystem.copy_from_local.side_effect = upload
            # The builder bills from when Modal is asked for it until it is gone
            ticks = [10.0, 10.0 + seconds]
            clock = mock.patch.object(build.time, "monotonic", side_effect=ticks)
            with tempfile.TemporaryDirectory() as tmp, clock:
                bundle, inputs = Path(tmp) / "build.bundle", Path(tmp) / "inputs"
                helper = b"as ramjet loaded it"
                loaded = mock.patch.object(recipe, "HELPER", helper)
                with mock.patch.object(build, "modal") as modal, loaded:
                    modal.Sandbox.create.return_value = builder
                    image = build.build(None, bundle, {}, inputs, **how)
            # The helper it runs is the one whose bytes the lineage's key has, not
            # the file as it is by now
            self.assertEqual(sent, {"build.bundle": None, "inputs.py": helper})
            ran = builder.exec.call_args_list
            return image, modal, [c.args[2] for c in ran if c.args[0] == "bash"]

        changes = {"aten/src/ATen/Foo.cpp": "M"}
        image, modal, scripts = built(180.0, clone=False, changes=changes)
        usage = build.Usage(180.0 * build.INCR_CORES, 180.0 * build.INCR_GIB)
        self.assertEqual(image, ("im-1", usage, frozenset({"aten/a.cpp", "c10/b.h"})))
        builder = modal.Sandbox.create.return_value
        builder.terminate.assert_called_once()
        # Builders have an app of their own, and each says whose it is
        modal.App.lookup.assert_called_once_with("ramjet-build", create_if_missing=True)
        asked = modal.Sandbox.create.call_args.kwargs
        self.assertEqual(asked["tags"], {"user": getpass.getuser()})
        self.assertEqual(asked["cpu"], (build.INCR_CORES, recipe.MAX_JOBS))
        self.assertEqual(asked["memory"], (build.INCR_GIB * 1024, run.MAX_GIB * 1024))
        # An incremental build of a C++ edit skips the steps that it can't change.
        # Its checkout cleans third_party and CMake's cache only if .gitmodules changed
        guard = 'git diff --quiet "$prev" HEAD -- .gitmodules'
        cleaned = "git clean -q -ffd third_party && rm -f build/CMakeCache.txt"
        checkout = next(script for script in scripts if "git checkout" in script)
        self.assertTrue(guard in checkout and cleaned in checkout, checkout)
        skipped = ["submodule update", "requirements-build.txt", "install_triton_wheel"]
        skipped += ["build_stage2.py", "compileall"]
        self.assertEqual([step for step in skipped if step in "\n".join(scripts)], [])
        self.assertIn("pip install -e .", "\n".join(scripts))
        # /ccache is flushed once the build is done, by build() and not by the
        # recipe's plan, and again before the builder ends
        self.assertEqual(scripts[-2], f"exec 2>&1; sync {recipe.CACHE_MOUNT} || true")
        flushed = mock.call("sync", recipe.CACHE_MOUNT)
        self.assertIn(flushed, builder.exec.call_args_list)
        # Nothing runs on the builder between its last step, which removes your
        # files, and the image: its counters are read once the image is taken
        kinds = ("exec", "snapshot_filesystem")
        calls = [c for c in builder.mock_calls if c[0] in kinds]
        order = [c.args[2][:17] if c.args[:1] == ("bash",) else c[0] for c in calls]
        self.assertEqual(order[-4:-2], ["exec 2>&1; rm -r ", "snapshot_filesystem"])
        self.assertEqual(calls[-2].args[:2], ("python3", "-c"))
        # A build from the workspace's base, whose changes are unknown, has the
        # same guard, and updates the submodules
        scripts = built(clone=False, changes=None)[2]
        checkout = next(script for script in scripts if "git checkout" in script)
        self.assertIn(guard, checkout)
        self.assertIn("submodule update", "\n".join(scripts))
        # A cold build's clone has nothing to clean
        self.assertNotIn("git clean", "\n".join(built(clone=True)[2]))

    def test_read_vm_stats(self) -> None:
        scripts: list[str] = []
        python = {"capture_output": True, "text": True, "check": True}

        def exec_here(*args: str) -> Any:
            """Stands in for the builder's exec: its Python is this one."""
            scripts.append(args[2])
            ran = subprocess.run([sys.executable, "-c", args[2]], **python)
            return mock.Mock(stdout=[ran.stdout], wait=mock.Mock(return_value=0))

        cpu_seconds, gib = build._read_vm_stats(mock.Mock(exec=exec_here))
        if Path("/proc/stat").exists():
            self.assertGreater(cpu_seconds, 0.0)
        if Path("/proc/meminfo").exists():
            self.assertGreater(gib, 0.0)
        # The memory is the most that the builder's cgroup used, as v2 says it, else
        # v1: without either, all that the VM has
        peak = "/sys/fs/cgroup/memory.peak"
        old = "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"
        vm = {"/proc/stat": "cpu 100 0 50 1000 10 0 0 0 0 0\n"}
        vm["/proc/meminfo"] = "MemTotal:       4194304 kB\nMemFree: 0 kB\n"
        used = {peak: str(12 * 1024**3), old: str(8 * 1024**3)}
        for cgroup, expected in [(used, 12.0), ({old: used[old]}, 8.0), ({}, 4.0)]:
            opened = f"import builtins, io\nfiles = {vm | cgroup!r}\n"
            opened += "builtins.open = lambda path: io.StringIO(files[path])\n"
            ran = subprocess.run([sys.executable, "-c", opened + scripts[0]], **python)
            self.assertEqual(float(ran.stdout.split()[1]), expected)

    def test_build_terminates_on_second_interrupt(self) -> None:
        builder = mock.MagicMock()
        builder.filesystem.copy_from_local.side_effect = KeyboardInterrupt
        builder.exec.return_value.wait.side_effect = KeyboardInterrupt
        with tempfile.TemporaryDirectory() as tmp:
            bundle, inputs = Path(tmp) / "build.bundle", Path(tmp) / "inputs"
            with mock.patch.object(build, "modal") as modal:
                modal.Sandbox.create.return_value = builder
                with self.assertRaises(KeyboardInterrupt):
                    build.build(None, bundle, {}, inputs, clone=False)
        builder.terminate.assert_called_once()

    def test_build_pays_for_no_stray_builder(self) -> None:
        # What can fail without a builder does so before there is one, and from
        # the moment there is one, whatever happens ends it
        builder = mock.MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            bundle, inputs = Path(tmp) / "build.bundle", Path(tmp) / "inputs"
            unplanned = mock.patch.object(recipe, "plan", side_effect=KeyError)
            with mock.patch.object(build, "modal") as modal, unplanned:
                modal.Sandbox.create.return_value = builder
                with self.assertRaises(KeyError):
                    build.build(None, bundle, {}, inputs, clone=False)
            modal.Sandbox.create.assert_not_called()
            stopped = {"side_effect": KeyboardInterrupt}
            at_once = mock.patch.object(build.time, "monotonic", **stopped)
            with mock.patch.object(build, "modal") as modal, at_once:
                modal.Sandbox.create.return_value = builder
                with self.assertRaises(KeyboardInterrupt):
                    build.build(None, bundle, {}, inputs, clone=False)
        builder.filesystem.copy_from_local.assert_not_called()
        builder.terminate.assert_called_once()


@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestCli(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_stress(self) -> None:
        image = lineage.Build("im-1", "base", 0)
        usage = build.Usage()
        built = image, usage, "a+python3.11"
        user = {"DEBUG": "1", "USE_CUDA": "0", "TORCH_CUDA_ARCH_LIST": "7.5"}
        ci = ci_facts()
        self.addCleanup(cli.log.setLevel, cli.log.level)
        with (
            mock.patch.object(sys, "argv", ["ramjet", "--build-force", "stress"]),
            mock.patch.object(cli, "setup_logger"),
            mock.patch.object(cli.modal, "Workspace") as workspace,
            mock.patch.object(cli.stress, "benchmark", return_value=7) as benchmark,
            mock.patch.object(cli, "image_for", return_value=built) as build_image,
            mock.patch.object(cli.sync, "merge_base", return_value=ci.base) as based,
            mock.patch.object(build, "facts", return_value=ci) as facts,
            mock.patch.object(build, "official_archs", return_value="8.6"),
            mock.patch.dict(os.environ, user),
        ):
            self.assertEqual(cli.main(), 7)
            workspace.from_context.assert_not_called()
            facts.assert_not_called()
            # stress gets what checks its machines for a snapshot, against what CI
            # says at the upstream commit the snapshot is based on ...
            options, plan = benchmark.call_args.args
            args = "snapshot", Path("ramjet")
            machines = [run.Resources(None, 8, 32768), run.Resources("L4", 4, 16384)]
            prepare = plan(*args, machines)
            based.assert_called_once_with("snapshot")
            facts.assert_called_once_with(ci.base, Path("ramjet"))
            build_image.assert_not_called()
            # ... and returns what then builds for one of them
            config, timing = cli._build_configs(ci, "13.2", "L4", {})
            timings = lineage.key("a+python3.11", timing)
            self.assertEqual(prepare(machines[1]), (image, usage, timings))
            build_image.assert_called_once_with(*args, ci, "13.2", None, config, True)

    def test_build_options(self) -> None:
        # What --build-cuda and --python-version can be is CI's to say, at the
        # upstream commit the worktree is based on. One that it doesn't have is
        # refused before any build, whatever the command, and so is a GPU that
        # the build can't run on
        ci = ci_facts()
        unknown = "no CI image for --build-cuda 12.6 at 0000000, which has 13.2"
        refused = [("--build-cuda=12.6", unknown)]
        refused += [("--python-version=3.9", "no --python-version 3.9 at 0000000")]
        refused += [("--gpu=L4", "a build for 9.0 can't run on L4")]
        # An option given without a version is not one left out: no default for it
        refused += [("--build-cuda=", "no CI image for --build-cuda  at 0000000")]
        refused += [("--python-version=", "no --python-version  at 0000000")]
        commands = [["run", "ls"], ["test", "test/test_nn.py"], ["stress"]]
        asked = [([how, *command], why) for how, why in refused for command in commands]
        # stress as it is by default: no machine is built for, not the CPU that
        # comes first either, when the L4 after it can't run the build
        asked += [(["stress"], "a build for 9.0 can't run on L4")]
        no_times: dict[bool, dict[str, float]] = {False: {}, True: {}}
        # Whatever the test's own environment has of build variables and test modes
        yours = {*lineage.build_config(os.environ), *test.MODES}
        environ = {name: os.environ[name] for name in os.environ if name not in yours}
        self.addCleanup(cli.log.setLevel, cli.log.level)
        for argv, error in asked:
            with (
                self.subTest(argv=argv),
                tempfile.TemporaryDirectory() as tmp,
                contextlib.chdir(REPO_ROOT),
                mock.patch.object(sys, "argv", ["ramjet", *argv]),
                mock.patch.dict(os.environ, environ, clear=True),
                mock.patch.object(cli, "setup_logger"),
                mock.patch.object(cli.modal, "Workspace") as workspace,
                mock.patch.object(common, "ramjet_dir", return_value=Path(tmp)),
                mock.patch.object(test, "_ci_times", return_value=no_times),
                mock.patch.object(cli.sync, "snapshot_tree", return_value="HEAD"),
                mock.patch.object(cli.sync, "merge_base", return_value=ci.base),
                mock.patch.object(build, "facts", return_value=ci),
                mock.patch.object(build, "official_archs", return_value="9.0"),
                mock.patch.object(cli, "image_for") as build_image,
            ):
                workspace.from_context.return_value.billing.rates.return_value = RATES
                with exits(self, error):
                    cli.main()
                build_image.assert_not_called()

    def test_related_gpu_build_configs(self) -> None:
        ci = ci_facts()
        l4, timing = cli._build_configs(ci, "13.2", "L4", {})
        t4, related = cli._build_configs(ci, "13.2", "T4", {})
        self.assertNotEqual(lineage.key("ci:a", l4), lineage.key("ci:a", t4))
        self.assertEqual(timing, {"USE_FBGEMM": "0"})
        self.assertEqual(timing, related)
        # Even an explicit request for the default arch stays in the timing key.
        arch = {"TORCH_CUDA_ARCH_LIST": "8.9"}
        self.assertEqual(cli._build_configs(ci, "13.2", "L4", arch), (l4, l4))
        _, debug = cli._build_configs(ci, "13.2", "L4", {"DEBUG": "1"})
        self.assertEqual(debug, {**timing, "DEBUG": "1"})
        with mock.patch.object(build, "official_archs", return_value="8.6;9.0"):
            cpu, timings = cli._build_configs(ci, "13.2", None, {"USE_CUDA": "1"})
        self.assertEqual(cpu, timings)

    def test_parse_args(self) -> None:
        def parse(*argv: str) -> tuple[object, ...]:
            options, command = cli.parse_args(list(argv))
            return (*vars(options).values(), command)  # in the order they're added

        defaults = (None, None, None, False, None, "info")  # every option but --gpu
        self.assertEqual(parse("run", "ls"), (None, *defaults, "run", ["ls"]))
        command = ["pytest", "test/test_nn.py", "-k", "linear or conv"]
        argv = ["--gpu", "H100", "run", *command]
        self.assertEqual(parse(*argv), ("H100", *defaults, "run", command))
        # What --build-cuda and --python-version can be is checked later, against CI
        cuda, python = "--build-cuda=13.4", "--python-version=3.14t"
        options = ["--cpu=16", "--memory=131072", cuda, "--build-force", python]
        options += ["--log-level=debug"]
        argv = ["--gpu=b200+:8", *options, "run", "nvidia-smi"]  # in any case
        expected = ("B200+:8", 16, 131072, "13.4", True, "3.14t", "debug", "run")
        self.assertEqual(parse(*argv), (*expected, argv[-1:]))
        # What follows run is the command's, its options and its --s too
        command = ["a", "--gpu", "L4", "-h", "--", "b", "--", "test"]
        self.assertEqual(parse("run", *command), (None, *defaults, "run", command))
        argv = ["run", "--", "a", "--", "b"]  # a -- right after run is not
        self.assertEqual(parse(*argv), (None, *defaults, "run", ["a", "--", "b"]))
        # test: its own options and the paths, then pytest's arguments after --
        paths = ["test/dynamo", "test/test_nn.py::TestNN"]
        listing = ("test", True, None, False, paths)
        argv = ["--gpu", "L4", "test", "--list", *paths]
        self.assertEqual(parse(*argv), ("L4", *defaults, *listing, []))
        argv = ["test", *paths, "--list", "--", "-k", "linear", "--", "-x"]
        pytest_args = ["-k", "linear", "--", "-x"]
        self.assertEqual(parse(*argv), (None, *defaults, *listing, pytest_args))
        running = ("test", False, None, False, paths)  # without --list, test runs them
        self.assertEqual(parse("test", *paths), (None, *defaults, *running, []))
        capped = ("test", False, 10, False, paths)
        self.assertEqual(
            parse("test", "--max-containers", "10", *paths),
            (None, *defaults, *capped, []),
        )
        self.assertEqual(
            parse("test", "--max-containers", "0", *paths),
            (None, *defaults, "test", False, 0, False, paths, []),
        )
        no_periodic = ("test", False, None, True, paths)
        self.assertEqual(
            parse("test", "--no-periodic", *paths),
            (None, *defaults, *no_periodic, []),
        )
        self.assertEqual(parse("stress"), (None, *defaults, "stress", 4, []))
        self.assertEqual(
            parse("stress", "--round", "1"), (None, *defaults, "stress", 1, [])
        )
        tail = (*defaults[2:], "stress", 4, [])
        self.assertEqual(parse("--cpu", "32", "stress"), (None, 32, None, *tail))
        self.assertEqual(parse("--memory=65536", "stress"), (None, None, 65536, *tail))
        self.assertEqual(parse("--gpu=L4", "stress"), ("L4", None, None, *tail))
        argv = ["--gpu=a10", "--cpu=16", "--memory=32768", "stress"]
        self.assertEqual(parse(*argv), ("A10", 16, 32768, *tail))
        bad = [
            ["run"],  # no command
            ["--gpu", "L4", "run", "--"],
            ["ls"],  # the command follows run
            ["run", "--gpu", "L4", "ls"],  # --gpu goes before run
            ["--gpu", "run", "ls"],
            ["--gpu", "Z100", "run", "ls"],
            ["--gpu", "A10:5", "run", "ls"],  # A10s go up to 4
            ["--cpu=3", "run", "ls"],
            ["--memory=1000", "run", "ls"],
            ["--log-level=dev", "run", "ls"],
            ["test", "--list"],  # no paths
            ["test"],
            ["test", "--gpu", "L4", "--list", "test/dynamo"],  # --gpu goes before test
            ["test/dynamo"],
            ["test", "--max-containers", "-1", "test/dynamo"],  # 0 is unbounded
            ["--gpu", "H100", "stress"],
            ["--gpu", "A10:2", "stress"],
            ["stress", "--round", "0"],
            ["stress", "--round", "-1"],
            ["stress", "--round", "1.5"],
            ["stress", "test/test_nn.py"],
            ["stress", "--", "-k", "linear"],
        ]
        for argv in bad:
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as stop:
                parse(*argv)
            self.assertEqual(stop.exception.code, 2)
        # test refuses a variable it can't run tests under before any other work
        argv = ["ramjet", "test", "test/test_nn.py"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.dict(os.environ, {"PYTORCH_OPCHECK_ACCEPT": "1"}, clear=True),
            mock.patch.object(cli, "setup_logger"),
            mock.patch.object(cli.test, "resolve", side_effect=AssertionError),
            exits(self, "ramjet test can't run with PYTORCH_OPCHECK_ACCEPT=1"),
        ):
            cli.main()
        # Without a subcommand, the help on stderr
        for argv in [[], ["--gpu", "L4"], ["--", "ls"]]:
            said = io.StringIO()
            with self.subTest(argv=argv), contextlib.redirect_stderr(said):
                with self.assertRaises(SystemExit) as stop:
                    parse(*argv)
                self.assertEqual(stop.exception.code, 2)
                self.assertIn("subcommands:", said.getvalue())


class TestLogger(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_lines(self) -> None:
        log, level, written = logger.log, logger.log.level, io.StringIO()
        log.addHandler(logger._HANDLER)
        self.addCleanup(log.removeHandler, logger._HANDLER)
        self.addCleanup(log.setLevel, level)
        log.setLevel("INFO")
        previous = logger._HANDLER.stream
        # A terminal shows the log: the line that asks for it rings its bell
        with mock.patch.object(logger.sys, "stderr") as stderr:
            self.assertIs(logger.terminal(), stderr)
            with logger.through(written):
                log.info("5 tests: %s", logger.bold("1 failed"), extra=logger.RING)
                log.info("4 passed", extra=logger.CONTINUED)
                log.info("/tmp/kept", extra={**logger.CONTINUED, "margin": "Logs"})
                log.info("as it is", extra=logger.VERBATIM)
            stderr.isatty.return_value = False
            self.assertIsNone(logger.terminal())
        rung, under, named, verbatim = written.getvalue().splitlines()
        start = r"^\aramjet \d\d:\d\d:\d\d  info "
        self.assertRegex(plain(rung), start + "5 tests: 1 failed$")
        self.assertIn("\033[1m1 failed\033[0m", rung)
        self.assertEqual(logger.MARGIN, len(plain(rung)) - len("\a5 tests: 1 failed"))
        self.assertEqual(under, " " * logger.MARGIN + "4 passed")
        # A row's name ends where the level does
        self.assertEqual(plain(named), " " * (logger.MARGIN - 5) + "Logs /tmp/kept")
        self.assertIn("\033[2mLogs\033[0m", named)
        self.assertEqual(verbatim, "as it is")
        # through() restores the handler's prior stream; no terminal shows a log
        # that is not set up or that stops at warnings
        self.assertIs(logger._HANDLER.stream, previous)
        with mock.patch.object(logger.sys, "stderr"):
            log.setLevel("WARNING")
            self.assertIsNone(logger.terminal())
            log.setLevel("INFO")
            log.removeHandler(logger._HANDLER)
            self.assertIsNone(logger.terminal())


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipIf(IS_SANDCASTLE, "Skipping because doesn't work on sandcastle")
@skipIfTorchDynamo("test runner integration does not need Dynamo coverage")
@unittest.skipIf(
    TEST_WITH_CROSSREF, "test runner integration does not need crossref coverage"
)
class TestPytestIntegration(TestCase):
    """Tests for the small non-ramjet hooks ramjet relies on (runs in CI without modal)."""

    hw_classification = HardwareClassification.GENERIC

    def test_plugin_payload(self) -> None:
        # ramjet's plugin, as pytest loads it where a listing is to be written: it
        # takes that place out of the environment, so that no process started from
        # there writes to it, and says there that pytest has started. Loaded again,
        # for a later session of the process, it has nowhere to write
        with tempfile.NamedTemporaryFile() as place:
            wrote = Path(place.name)
            with mock.patch.dict(os.environ, {serial.PAYLOAD: place.name}):
                serial.pytest_addoption(mock.Mock())
                self.assertNotIn(serial.PAYLOAD, os.environ)
                self.assertEqual(json.loads(wrote.read_text()), {"started": True})
                wrote.write_text("")
                serial.pytest_addoption(mock.Mock())
                self.assertEqual(wrote.read_text(), "")

    def test_run_tests_skips_parallel_pool_when_empty(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "test"))
        try:
            import run_test
        finally:
            sys.path.remove(str(REPO_ROOT / "test"))
        opts = types.SimpleNamespace(
            pytest_xdist_workers=None,
            multigpu_filter=None,
            multigpu_min_gpus=0,
            cpp=False,
            upload_artifacts_while_running=False,
            continue_through_error=True,
            additional_args=[],
        )
        selected = [run_test.ShardedTest("test_dummy", 1, 1)]
        with (
            mock.patch.dict(os.environ, {"PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL": "1"}),
            mock.patch.object(run_test, "run_test_module", return_value=None) as run_m,
            mock.patch.object(run_test, "get_context") as get_ctx,
        ):
            run_test.run_tests(selected, str(REPO_ROOT / "test"), opts, [])
        run_m.assert_called_once()
        get_ctx.assert_not_called()

    def test_torchci_inflight_and_run_record_schema(self) -> None:
        from torch.testing._internal.torchci import plugin, report

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            reports_dir = tmp_path / "reports" / "1"  # those of a shard's launch
            reports_dir.mkdir(parents=True)
            rpt_path = reports_dir / "test_a-11111111.report.jsonl"
            cache_dir = tmp_path / ".pytest_cache/v/cache/stepcurrent/test_a_key"
            cache_dir.mkdir(parents=True)
            inflight_file = cache_dir / plugin._INFLIGHT_FILE

            class _FakeCache:
                def set(self, key: str, value: Any) -> None:
                    inflight_file.write_text(json.dumps(value))

            tid = report.TestId(
                "test/test_a.py", "TestA", "test_hang", "python", "test_hang"
            )
            writer = plugin.ReportWriter(str(rpt_path), "11111111")
            with open(rpt_path, "w", encoding="utf-8", newline="\n") as report_f:
                writer.file = report_f
                report_f.write(json.dumps({"type": "report"}) + "\n")
                report_f.flush()
                writer.cache = _FakeCache()  # type: ignore[assignment]
                writer.inflight_key = "cache/stepcurrent/test_a_key/report_inflight"
                writer.tests["test/test_a.py::TestA::test_hang"] = tid
                writer.pytest_runtest_logstart("test/test_a.py::TestA::test_hang")
                report_f.flush()

            flight = json.loads(inflight_file.read_text())
            fields = {"path", "report_size", "test", "rerun_number", "started_at"}
            self.assertEqual(set(flight), fields)
            self.assertEqual(flight["path"], str(rpt_path))
            self.assertEqual(flight["report_size"], rpt_path.stat().st_size)
            identity = {"file", "suite", "case_name", "language", "declared_case_name"}
            self.assertEqual(set(flight["test"]), identity)
            ref = report.run_record(
                tid, 0, "timed_out", 10.0, 20.0, "timed out after 10s"
            )
            # Guard upstream schema drift even in CI where modal is not installed
            self.assertEqual(report.SCHEMA_VERSION, "1.0")
            keys = "type schema_version id file suite case_name language"
            keys += " declared_case_name rerun_number outcome outcome_summary"
            keys += " started_at ended_at properties"
            self.assertEqual(list(ref), keys.split())
            if HAS_MODAL:
                out_log = tmp_path / "out.log"
                out_log.write_text(
                    "Running test_a 1/1 ... [2026-11-11 17:04:43][1.0]\n"
                )
                names = {("test/test_a.py", "TestA", "test_hang"): "test_a"}
                with mock.patch.object(worker, "ROOT", str(tmp_path)):
                    watch = worker.Watch(reports_dir.parent, out_log, names, ["test_a"])
                    watch.begin(1, 0)
                    watch.look()
                    active = watch.active_inflight()
                # A report that is gone by the time it is read has no news
                self.assertEqual(watch.fresh(reports_dir / "gone.jsonl"), [])
                if active is None:
                    raise AssertionError("expected active inflight")
                self.assertEqual(active[0], inflight_file)
                self.assertEqual(active[2], ("test/test_a.py", "TestA", "test_hang"))
                ok = worker._append_timeout_run(active[0], active[1], "10s")
                self.assertTrue(ok)
                self.assertFalse(inflight_file.exists())
                appended = json.loads(rpt_path.read_text().splitlines()[-1])
                self.assertEqual(list(appended), list(ref))
                self.assertEqual(
                    {k: type(v) for k, v in appended.items()},
                    {k: type(v) for k, v in ref.items()},
                )
                self.assertEqual(appended["outcome"], "timed_out")
                self.assertEqual(appended["outcome_summary"], "timed out after 10s")


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipUnless(HAS_MODAL, "needs modal")
@instantiate_parametrized_tests
class TestTest(TestCase):
    hw_classification = HardwareClassification.GENERIC
    THIS = "tools/ramjet/test_ramjet"  # this file, as run_test.py names it

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(REPO_ROOT)
        common.repo_root.cache_clear()
        self.addCleanup(common.repo_root.cache_clear)

    def test_resolve(self) -> None:
        file_id = f"test/{self.THIS}.py"
        named, covered = test.Origin.FILE, test.Origin.DIRECTORY
        this = test.Asked(self.THIS, named)
        self.assertEqual(test.resolve([file_id]), [this])
        files = {
            self.THIS,
            "tools/ramjet/test_stress",
            "tools/ramjet/test_times",
            "tools/ramjet/test_timing_store",
            "tools/ramjet/test_worker_sample",
        }
        directory = "test/tools/ramjet"
        under = test.resolve([directory])
        self.assertEqual({asked.name for asked in under}, files)
        self.assertEqual({(a.whole, a.nodes) for a in under}, {(covered, ())})
        # A file's node ids, one for each path and in their order, beside the file
        # itself if a path names it too
        node_id, other = (f"{file_id}::TestCli::test_{case}" for case in ("a", "b"))
        both = test.Asked(self.THIS, named, (other, node_id, other))
        self.assertEqual(test.resolve([other, node_id, file_id, other]), [both])
        by_id = test.Asked(self.THIS, None, (node_id,))
        self.assertEqual(test.resolve([node_id]), [by_id])
        os.chdir("test/tools")  # paths are from where you are
        self.assertEqual(test.resolve(["ramjet/test_ramjet.py"]), [this])
        os.chdir(REPO_ROOT)
        everything = {asked.name for asked in test.resolve(["test"])}
        self.assertIn(self.THIS, everything)
        self.assertIn("test_torch", everything)
        # run_test.py also knows names that are not test files, such as doctests
        no_file = [n for n in everything if not Path(f"test/{n}.py").is_file()]
        self.assertEqual(no_file, [])
        # ... and a file that run_test.py passes when it fails, which only a
        # directory can leave out
        inverted = "test/test_ci_sanity_check_fail.py"
        self.assertTrue(test.UNRUNNABLE.isdisjoint(everything))
        bad = [
            "test/fx",  # run by test_fx.py, not on their own
            "test/fx/test_common_passes.py",
            "test/missing.py",
            inverted,
            f"{inverted}::TestCISanityCheck",
            "test/tools/ramjet::TestCli",  # a node id names a file
            "tools/ramjet",  # not under test/
            "test/cpython/v3_13/test_tuple.diff",  # beside test_tuple.py, which runs
        ]
        for path in bad:
            with self.subTest(path=path), exits(self, f"run pytest {path}"):
                test.resolve([path])
        for paths in (["test", inverted], [inverted, "test"]):
            with self.subTest(paths=paths), exits(self, f"cannot run {inverted}"):
                test.resolve(paths)
        # Nothing after "::" is no test: not the file's, nor the directory's
        for path in (f"{file_id}::", f"{directory}::", "test::"):
            with self.subTest(path=path), exits(self, f"{path} names no test"):
                test.resolve([path])
        # What a link leads to is what counts: the test file, or one that is none
        with tempfile.TemporaryDirectory() as links:
            alias, patch = Path(links, "alias"), Path(links, "test_tuple.py")
            alias.symlink_to(Path(file_id).resolve())
            patch.symlink_to(Path("test/cpython/v3_13/test_tuple.diff").resolve())
            self.assertEqual(test.resolve([str(alias)]), [this])
            with exits(self, f"run pytest {patch}"):
                test.resolve([str(patch)])
        # A file name that holds "::" would read as a node id from here on
        with tempfile.TemporaryDirectory() as tree:
            root = Path(tree).resolve()
            odd = root / "test/probe/test_a::test_b.py"
            odd.parent.mkdir(parents=True)
            odd.touch()
            (root / "alias.py").symlink_to(odd)
            there = {"repo_root": lambda: root, "TESTS": ["probe/test_a::test_b"]}
            with mock.patch.multiple(test, **there):
                for path in (root / "test/probe", root / "test", root / "alias.py"):
                    with self.subTest(path=path), exits(self, "its name holds '::'"):
                        test.resolve([str(path)])
        # The files that only a directory names: one that is named too is not its
        # directory's, whichever comes first, whereas a node id in it changes nothing
        asked = [([directory], files), ([directory, node_id], files)]
        asked += [([file_id], set()), ([directory, file_id], files - {self.THIS})]
        asked += [([file_id, directory], files - {self.THIS})]
        for paths, of_directory in asked:
            found = test.resolve(paths)
            its = {asked.name for asked in found if asked.whole is covered}
            self.assertEqual(its, of_directory)
            self.assertLessEqual({a.whole for a in found}, {named, covered})

    def test_collect(self) -> None:
        rules: dict[str, Any] = {}
        real, queues = worker.allows, mock.patch.object(worker.modal, "Queue")

        def allows() -> dict[str, Any]:
            """How run_test.py runs files here, as if it ran one that is not there."""
            rules.update(real())
            return {**rules, "runs": [*rules["runs"], "tools/ramjet/missing"]}

        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        plugin = Path(scratch.name, "plugin")  # where a container has ramjet's
        plugin.mkdir()
        shutil.copyfile(serial.__file__, plugin / f"{worker.PLUGIN}.py")
        file = f"test/{self.THIS}.py"
        with tempfile.NamedTemporaryFile() as nothing, queues as queue:
            # No file changed or deleted
            here = {"ROOT": str(REPO_ROOT), "CHANGES": nothing.name, "allows": allows}
            here["PLUGIN_DIR"] = str(plugin)
            with mock.patch.multiple(worker, DELETED=nothing.name, **here):
                started = worker.Worker()
                started.sync()
                # This file, launched as run_test.py launches it, one not there, and
                # one that run_test.py doesn't run here, which is not launched. And
                # this file again, for a test in it, a test and a class that it
                # lacks, and with a test to look for that your arguments leave out
                three = [self.THIS, "tools/ramjet/missing", "tools/ramjet/unrun"]
                asked = [request(index, name) for index, name in enumerate(three)]
                named = [f"{file}::TestTest::test_{case}" for case in ("resolve", "no")]
                named += [f"{file}::TestNone"]
                check = {"check": [f"{file}::TestCli", f"{file}::TestCli::test_no"]}
                asked.append(request(7, self.THIS, named, **check))
                # Yours can't put ramjet's plugin out of the way, nor name the
                # tests for it
                args = ["-k", "test_resolve", "-v", "-p", f"no:{worker.PLUGIN}"]
                args += ["--ramjet-names=none", "--ramjet-check=none"]
                answers = started.collect(asked, args, "qu-1")
                done = told(queue)
                # More than it lists at once: by forks of one process, and the file
                # that fails there by a process of its own after all
                with mock.patch.object(worker, "AT_ONCE", 1):
                    forked = started.collect(asked, args, "qu-1")
                # A filter of the suite's, as its --nodeid-file is, hides no name:
                # the plugin has looked by then
                kept = Path(scratch.name, "kept")
                kept.write_text(f"{named[0]}\n")
                looks = [request(8, self.THIS, **check)]
                (narrowed,) = started.collect(looks, [f"--nodeid-file={kept}"], "qu-1")
                # With --subprocess, the file lists its tests first, whatever
                # becomes of that listing. A hook of the suite's that fails after
                # the tests were chosen, as the one that writes where it can't,
                # leaves no listing, though the file then ends well
                late = ["--subprocess", "-k", "not_a_test_of_this_file"]
                late.append(f"--serial-report-file={plugin}")
                (unlisted,) = started.collect(looks, late, "qu-1")
                # Your --pytest-single-test can hand pytest another file in this
                # one's place: what it then lists is none of this file's
                elsewhere = ["--pytest-single-test", "tools/ramjet/test_times.py"]
                (replaced,) = started.collect(asked[:1], elsewhere, "qu-1")
                # One that can't say how far it is collects all the same
                queue.from_id.return_value.put.side_effect = ConnectionError("no queue")
                with mock.patch.object(worker, "COLLECT_SECONDS", 0.01):
                    (slow,) = started.collect(asked[:1], [], "qu-1")
        queue.from_id.assert_called_with("qu-1")
        collected, missing, unrun, scoped = answers
        ids = [f"{file}::TestTest::test_resolve"]
        self.assertEqual((collected["ids"], collected["status"]), (ids, "ok"))
        self.assertEqual((collected["error"], collected["reason"]), ("", ""))
        self.assertEqual((collected["serial"], collected["alone"]), ([], False))
        self.assertEqual((collected["missing"], collected["odd"]), ([], []))
        self.assertGreater(collected["seconds"], 0)
        # On the queue: each request's index, as it is done
        self.assertEqual(done[0], 2)
        self.assertCountEqual(done, [0, 1, 2, 7])
        excluded = "excluded", "run_test.py doesn't run it in this container"
        self.assertEqual((unrun["status"], unrun["reason"]), excluded)
        self.assertEqual((unrun["ids"], unrun["error"], unrun["seconds"]), ([], "", 0))
        # The same file, asked again in the same call: what the names ask for of
        # what your arguments leave, and the names that no test has. A name that
        # your arguments leave out is no such name
        self.assertEqual((scoped["ids"], scoped["status"]), (ids, "ok"))
        lacks = [named[1], named[2], check["check"][1]]
        self.assertEqual((scoped["missing"], scoped["unchecked"]), (lacks, []))
        for fork, own in zip(forked, answers):
            took = {"seconds": fork["seconds"], "forked": own["status"] == "ok"}
            self.assertEqual(fork, {**own, **took})
        self.assertEqual((narrowed["ids"], narrowed["status"]), (ids, "ok"))
        self.assertEqual(narrowed["missing"], check["check"][1:])
        ended = "pytest started, and ended before it had listed the tests"
        self.assertEqual((unlisted["status"], unlisted["reason"]), ("failed", ended))
        self.assertEqual(unlisted["unchecked"], check["check"])
        handed = "pytest was handed another file in its place"
        self.assertEqual((replaced["status"], replaced["reason"]), ("failed", handed))
        self.assertEqual(replaced["ids"], [])
        failed = "failed", "python exited with 2"
        self.assertEqual((missing["status"], missing["reason"]), failed)
        self.assertEqual(missing["ids"], [])
        self.assertIn("missing.py", missing["error"])
        gave_up = [], "failed", "still collecting after 0.01 s"
        self.assertEqual((slow["ids"], slow["status"], slow["reason"]), gave_up)
        # run_test.py says which files have each test run in a process of its own,
        # which run once for each backend, and which it runs in a way of their own
        sub = "distributed/test_c10d_common"
        self.assertLessEqual({sub, "test_cuda_primary_ctx"}, set(rules["subproc"]))
        answers = [started.answer(request(0, name), []) for name in (sub, self.THIS)]
        self.assertEqual([answer["subproc"] for answer in answers], [True, False])
        spawn = "distributed/test_distributed_spawn"
        quantization = "distributed/algorithms/quantization/test_quantization"
        self.assertLessEqual({spawn, quantization}, rules["distributed"].keys())
        handler = rules["unknown"]["test_ci_sanity_check_fail"]
        self.assertEqual(handler, "run_ci_sanity_check")
        self.assertTrue(rules["unknown"].keys().isdisjoint(rules["subproc"]))

    def test_answer(self) -> None:
        started, two = worker.Worker(), ["distributed/a", "distributed/b"]
        backends = [{"BACKEND": name, "WORLD_SIZE": "2"} for name in ("nccl", "gloo")]
        rules = {"alone": [], "runs": ["test_ml", "test_odd", *two], "subproc": []}
        rules["unknown"] = {"test_odd": "run_inverted"}
        started.allows = {**rules, "distributed": dict.fromkeys(two, backends)}
        # What the plugin writes keeps the newlines of an id
        test_id, marked = (f"test/test_ml.py::T::test_{case}\nb" for case in "as")
        names = [f"test/test_ml.py::T::test_{case}" for case in ("gone", "there")]
        asked = request(3, "test_ml", names[:1], check=names[1:])
        wrote = {"ids": [test_id], "serial": [marked], "missing": names[:1], "odd": []}
        found = worker.judge(asked, 0, packed(wrote), "")
        fine = {"backend": "", "status": "ok", "reason": "", "error": ""}
        self.assertEqual(found, {**fine, **wrote})
        # A listing is launched with your arguments, then each of ramjet's own:
        # none of yours can take the place of one, nor make the listing a process
        # that keeps the tests of a shard and leaves a note
        with tempfile.TemporaryDirectory() as scratch:
            yours = ["--ramjet-check=mine", "--ramjet-ids=mine", "-p"]
            yours += [f"no:{worker.PLUGIN}", "-v"]
            launch = worker.listing(request(0, "test_ml"), yours, scratch)
            places = [Path(scratch, kind) for kind in ("names", "check")]
            own = [f"--ramjet-{place.name}={place}" for place in places]
            self.assertEqual(launch[0], "test_ml.py")
            own += ["--ramjet-ids=", "--ramjet-notes="]
            ours = ["-p", worker.PLUGIN, *own, "--verbosity=-1"]
            self.assertEqual(launch[4:], [*yours, *ours])
            self.assertEqual([place.read_text() for place in places], ["[]"] * 2)
            worker.listing(asked, [], scratch)
            sent = [json.loads(place.read_text()) for place in places]
            self.assertEqual(sent, [names[:1], names[1:]])
        answer = started.answer(asked, [found], 1.5)
        there = {"index": 3, "name": "test_ml", "status": "ok", "unchecked": []}
        there |= {"seconds": 1.5, "alone": False, "forked": False, "subproc": False}
        there |= {"container": os.environ.get("MODAL_TASK_ID", ""), "backends": []}
        self.assertEqual(answer, {**wrote, **there, "reason": "", "error": ""})
        # Whether it worked is the exit code's and the plugin's to say, never what
        # the file printed. What can't be the plugin's is no listing: the tests of
        # another file, a name that was not asked for, anything that is not as the
        # plugin writes it, and what it writes before pytest collects
        unreadable = "what ramjet's plugin wrote is unreadable"
        another = "its listing has tests of another file"
        unasked = "its listing lacks names that it was not asked for"
        early = "pytest started, and ended before it had listed the tests"
        bad: list[tuple[Any, str]] = [
            ({**wrote, "ids": [7]}, unreadable),
            ({**wrote, "ids": "test/test_ml.py::T"}, unreadable),
            ([], unreadable),
            ({**wrote, "odd": ["test/test_m.py::T::test_a"]}, another),
            ({**wrote, "serial": ["test/test_ml.py"]}, another),
            ({**wrote, "missing": [test_id]}, unasked),
            ({"started": True}, early),
        ]
        wrong = [(packed(data), why) for data, why in bad]
        # ... nor are bytes that are no JSON in UTF-8, though a lenient reader would
        # make an empty listing of the first: a byte that is no character, in the
        # name of a serial test; another encoding; more nesting than Python reads
        stray = packed({**wrote, "ids": []}).replace(b"test_s", b"test_\xff")
        deep = b"[" * 100_000 + b"]" * 100_000
        raw = [b"{truncated", stray, json.dumps(wrote).encode("utf-16"), deep]
        wrong += [(data, unreadable) for data in raw]
        # ... nor is one with text that UTF-8 can't hold, which JSON can spell: half
        # a surrogate pair, in an id or in a name
        half = f"{names[0]}\ud800"
        for field in ("ids", "serial", "odd", "missing"):
            wrong.append((packed({**wrote, field: [half]}), unreadable))
        # ... and a file that can't be read has no listing
        wrong.append((None, "what ramjet's plugin wrote can't be read"))
        # Nor is it one of this file where pytest made tests and none was the
        # file's: your arguments handed pytest another file in its place
        elsewhere = "pytest was handed another file in its place"
        wrong.append((packed({**wrote, "ids": []}, foreign=True), elsewhere))
        # ... which every listing says, with a true or a false
        wrong.append((packed(wrote, foreign=1), unreadable))
        wrong.append((json.dumps(wrote).encode(), early))
        nothing = {"ids": [], "serial": [], "missing": None, "odd": []}
        failed = {"backend": "", "status": "failed", "error": "FAILED\n", **nothing}
        for data, why in wrong:
            with self.subTest(wrote=data and data[:40]):
                listed = worker.judge(asked, 0, data, "FAILED\n")
                self.assertEqual(listed, {**failed, "reason": why})
        # ... whereas a pair that JSON spells so is the character it stands for
        paired = "test/test_ml.py::T::test_\U0001f600"
        spelt = packed({**wrote, "ids": [paired]})
        self.assertIn(b"\\ud83d\\ude00", spelt)
        self.assertEqual(worker.judge(asked, 0, spelt, "")["ids"], [paired])
        # ... nor is anything a listing that a process leaves as it fails: with only
        # a line break to say, or ended for taking too long
        exited = {**failed, "error": "\n", "reason": "python exited with 1"}
        self.assertEqual(worker.judge(asked, 1, packed(wrote), "\n"), exited)
        slow = f"still collecting after {worker.COLLECT_SECONDS} s"
        timed_out = {**failed, "error": "\n", "reason": slow}
        for left in (b"", None, packed(wrote)):
            self.assertEqual(worker.judge(asked, None, left, "\n"), timed_out)
        # Where the file's one process failed, nobody has looked for the names:
        # each is unchecked, beside the file's own failure
        gone = started.answer(asked, [exited])
        self.assertEqual((gone["status"], gone["ids"]), ("failed", []))
        self.assertEqual((gone["error"], gone["reason"]), ("\n", exited["reason"]))
        self.assertEqual((gone["missing"], gone["unchecked"]), ([], names))
        # A file that starts no pytest writes nothing: it has no tests, which is
        # fine for the file, but it can't say whether a name exists. Nor can
        # pytest where it was not handed the file as ramjet names it
        quiet = worker.judge(asked, 0, b"", "")
        started_none = {"backend": "", "status": "ok", "reason": "it started no pytest"}
        self.assertEqual(quiet, {**started_none, "error": "", **nothing})
        whole = started.answer(request(0, "test_ml"), [quiet])
        self.assertEqual((whole["status"], whole["ids"]), ("ok", []))
        self.assertEqual((whole["missing"], whole["unchecked"]), ([], []))
        unsure = started.answer(asked, [quiet])
        self.assertEqual((unsure["status"], unsure["missing"]), ("ok", []))
        self.assertEqual(unsure["unchecked"], names)
        self.assertEqual(unsure["reason"], "it started no pytest")
        handed = worker.judge(asked, 0, packed({**wrote, "missing": None}), "")
        unsure = started.answer(asked, [handed])
        self.assertEqual((unsure["ids"], unsure["unchecked"]), ([test_id], names))
        not_whole = "pytest was not handed the file as ramjet names it"
        self.assertEqual(unsure["reason"], not_whole)
        # A file that run_test.py runs with a handler of its own, that ramjet does
        # not know, is not listed: nor is one it doesn't run here
        unlisted = [("test_odd", "runs it with run_inverted, which ramjet can't")]
        unlisted += [("test_no", "doesn't run it in this container")]
        for name, why in unlisted:
            (out,) = started.files([request(1, name, names)], [])
            self.assertEqual((out["status"], out["ids"]), ("excluded", []))
            self.assertEqual(out["reason"], f"run_test.py {why}")
            self.assertEqual((out["missing"], out["unchecked"]), ([], []))
        # A file that runs once for each backend is collected for each, by a process
        # of its own with the backend's variables: its tests are those of them all.
        # More such files than are collected at once are not for forks either
        seen: list[str] = []

        def collected(asked: Any, args: Any, how: Any) -> Any:
            """Stands in for the process: a test of both backends, and one of its
            own, which gloo's marks serial."""
            made = sorted(p.name for p in Path(how["TEMP_DIR"]).iterdir() if p.is_dir())
            self.assertEqual(made, ["barrier", "test_dir"])
            backend = how["BACKEND"]
            seen.append(backend)
            case = f"test/{asked['name']}.py::T::test_"
            own = f"{case}{backend}"
            wrote = {"ids": [f"{case}both", own], "serial": [own] * (backend == "gloo")}
            return 0, packed({**wrote, "missing": [], "odd": [own]}), ""

        patched = mock.patch.object(started, "_run_collect", side_effect=collected)
        with patched, mock.patch.object(started, "fork") as fork:
            with mock.patch.object(worker, "AT_ONCE", 1):
                asked_two = [request(index, name) for index, name in enumerate(two)]
                found_two = list(started.files(asked_two, []))
        fork.assert_not_called()
        self.assertEqual(seen, ["nccl", "gloo"] * 2)
        cases = ("both", "nccl", "gloo")
        for name, file in zip(two, found_two):
            ids = [f"test/{name}.py::T::test_{case}" for case in cases]
            tests = file["ids"], file["serial"], file["error"], file["status"]
            self.assertEqual(tests, (ids, ids[2:], "", "ok"))
            self.assertEqual(file["odd"], ids[1:])  # those of each backend
            listed = [(part["backend"], part["ids"]) for part in file["backends"]]
            self.assertEqual(listed, [("nccl", ids[:2]), ("gloo", [ids[0], ids[2]])])

    def test_backends(self) -> None:
        # What the listings of a file's backends come to, each a process of its own
        started = worker.Worker()
        started.allows = {"alone": [], "runs": [], "subproc": [], "unknown": {}}
        cases = ("all", "gloo", "no", "cut")
        names = [f"test/distributed/a.py::T::test_{case}" for case in cases]
        on_all, on_gloo, nowhere, pruned = names
        asked = request(0, "distributed/a", [on_all, on_gloo, nowhere], check=[pruned])

        def listed(backend: str, ids: Sequence[str], lacks: Sequence[str]) -> Any:
            wrote = {"ids": list(ids), "serial": [], "missing": list(lacks), "odd": []}
            return worker.judge(asked, 0, packed(wrote), "", backend)

        def summed(*parts: Any) -> tuple[Any, ...]:
            answer = started.answer(asked, list(parts))
            names = answer["ids"], answer["missing"], answer["unchecked"]
            return answer["status"], *names, answer["reason"], answer["error"]

        test_be = listed("test", [on_all], [on_gloo, nowhere])
        gloo = listed("gloo", [on_all, on_gloo], [nowhere])
        # A name is missing if every backend has listed its tests and lacks it: a
        # class that only gloo has is not, and nothing fails for it
        both = [on_all, on_gloo]
        self.assertEqual(summed(test_be, gloo), ("ok", both, [nowhere], [], "", ""))
        # A backend that fails to list makes the listing partial. The tests of the
        # others stay, and so does what it said. A name that the others lack could
        # be the failed one's: it is unchecked, not missing
        broke = worker.judge(asked, 1, b"", "Traceback\n", "gloo")
        why = "[gloo] python exited with 1"
        partial = "partial", [on_all], [], [on_gloo, nowhere], why, "[gloo] Traceback\n"
        self.assertEqual(summed(test_be, broke), partial)
        # An unreadable listing is a failed one, whatever makes it so: the tests of
        # the backend beside it stay
        for wrote in (b"{", b'{"ids": ["\xff"]}', None):
            torn = worker.judge(asked, 0, wrote, "", "gloo")
            self.assertEqual(summed(test_be, torn)[:2], ("partial", [on_all]))
        # ... as is one with an id that UTF-8 can't hold, which JSON can spell:
        # past here such an id would end the planning of every file
        half = {"ids": [on_all, f"{on_gloo}\ud800"], "serial": [], "missing": []}
        torn = worker.judge(asked, 0, packed({**half, "odd": []}), "", "gloo")
        unreadable = "[gloo] what ramjet's plugin wrote is unreadable"
        kept = "partial", [on_all], [], [on_gloo, nowhere], unreadable, ""
        self.assertEqual(summed(test_be, torn), kept)
        # If every backend fails, so does the listing: there is nothing to keep, and
        # nobody has looked for a name
        failed = summed(worker.judge(asked, 1, b"", "no\n", "test"), broke)
        self.assertEqual(failed[:4], ("failed", [], [], names))
        self.assertEqual(failed[4], f"[test] python exited with 1\n{why}")
        # A backend that starts no pytest has no tests, and fails nothing: but it
        # can't say whether a name exists either
        quiet = worker.judge(asked, 0, b"", "", "gloo")
        unsure = [on_gloo, nowhere], "[gloo] it started no pytest", ""
        self.assertEqual(summed(test_be, quiet), ("ok", [on_all], [], *unsure))
        quiet_too = worker.judge(asked, 0, b"", "", "test")
        nothing = "ok", [], [], [on_all, on_gloo, nowhere, pruned]
        self.assertEqual(summed(quiet_too, quiet)[:4], nothing)
        # Where run_test.py runs the file on no backend, there is nothing to list,
        # and no name can be looked for
        none = *nothing, "run_test.py runs it on no backend here", ""
        self.assertEqual(summed(), none)
        whole = started.answer(request(0, "distributed/a"), [])
        self.assertEqual((whole["status"], whole["ids"]), ("ok", []))
        self.assertEqual((whole["reason"], whole["backends"]), ("", []))
        # The answer has each backend's own listing too
        each = started.answer(asked, [test_be, gloo])["backends"]
        self.assertEqual(each, [test_be, gloo])

    def test_files_env(self) -> None:
        # Stand-ins for test files in a container's /pytorch, and for collect.py
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root, names = Path(scratch.name), [f"test_{n}" for n in "abcd"]
        (root / "test").mkdir()
        for name in names:
            (root / f"test/{name}.py").write_text(VARIABLES)
        (root / "forks.py").write_text(FORKS)
        (root / "dies.py").write_text("raise SystemExit(1)\n")
        wrote = 'json.dump({**found, "odd": [], "foreign": False}, out)'
        (root / "torn.py").write_text(FORKS.replace(wrote, 'out.write("{")'))
        ended = 'json.dumps([job["index"], 0, 0.0])'
        fails = FORKS.replace(ended, 'json.dumps([job["index"], 1, 0.0])')
        (root / "fails.py").write_text(fails)
        started = worker.Worker()
        started.allows = {"alone": [], "runs": names, "subproc": [], "distributed": {}}
        started.allows["unknown"] = {}
        here = {"ROOT": str(root), "FORKS": str(root / "forks.py"), "AT_ONCE": 1}

        def listed(
            env: dict[str, Any], union: dict[str, str], forks: str = "forks.py"
        ) -> dict[str, Any]:
            """Each file's test, or why it has no listing, and whether a fork
            listed it."""
            asked = [
                request(index, name, env=env.get(name, {}))
                for index, name in enumerate(names)
            ]
            with mock.patch.multiple(worker, **{**here, "FORKS": str(root / forks)}):
                files = list(started.files(asked, [], union))
            said = [f["ids"][0][-3:] if f["ids"] else f["reason"] for f in files]
            return {f["name"]: (test, f["forked"]) for f, test in zip(files, said)}

        # More files than are listed at once go to forks of one process, which has
        # ramjet's variables for the run: those of the files that have just these.
        # Each of the others is listed by a process of its own, with its own
        one, both = {"RAMJET_ONE": "1"}, {"RAMJET_ONE": "1", "RAMJET_TWO": "2"}
        env = {"test_a": both, "test_c": both, "test_d": one}
        forked, alone = ("1 2", True), ("1 2", False)
        found = listed(env, both)
        others = {"test_b": ("- -", False), "test_d": ("1 -", False)}
        self.assertEqual(found, {"test_a": forked, "test_c": forked, **others})
        self.assertEqual(list(found), ["test_a", "test_c", "test_b", "test_d"])
        # A file that its fork fails, as where collect.py dies, gets a process too
        for broken in ("dies.py", "fails.py"):
            found = listed(env, both, forks=broken)
            self.assertEqual(found, {"test_a": alone, "test_c": alone, **others})
        # ... but not one whose fork ends well: what that leaves is the file's
        # answer, also where it is no listing
        torn = "what ramjet's plugin wrote is unreadable", True
        found = listed(env, both, forks="torn.py")
        self.assertEqual(found, {"test_a": torn, "test_c": torn, **others})
        # collect.py itself, for files that lead with no module of torch: its forks
        # have the run's variables, and each writes where its own request is read
        found = listed(env, both, forks=worker.FORKS)
        self.assertEqual(found, {"test_a": forked, "test_c": forked, **others})
        # Without a variable of ramjet's, every file is for the forks
        self.assertEqual(listed({}, {}), dict.fromkeys(names, ("- -", True)))
        self.assertEqual(listed({"test_b": one}, {})["test_b"], ("1 -", False))
        # A file that leaves bytes that are no listing, and one that takes away
        # where the plugin writes: each fails for itself, by a process of its own as
        # in a fork of collect.py's, and the file beside them is listed
        place = 'import os\nplace = os.environ["RAMJET_PAYLOAD"]\n'
        stray = place + 'open(place, "wb").write(b\'{"ids": ["\\xff"]}\')\n'
        (root / "test/test_stray.py").write_text(stray)
        (root / "test/test_gone.py").write_text(place + "os.unlink(place)\n")
        started.allows["runs"] = [*names, "test_stray", "test_gone"]
        three = ["test_stray", "test_gone", "test_a"]
        asked = [request(index, name) for index, name in enumerate(three)]
        unread = "what ramjet's plugin wrote can't be read"
        for forks in (False, True):
            how = {**here, "AT_ONCE": 1 if forks else 8, "FORKS": worker.FORKS}
            with mock.patch.multiple(worker, **how):
                files = {f["name"]: f for f in started.files(asked, [])}
            ended = {name: (f["status"], f["reason"]) for name, f in files.items()}
            whys = {"test_stray": torn[0], "test_gone": unread}
            damaged = {name: ("failed", why) for name, why in whys.items()}
            self.assertEqual(ended, {**damaged, "test_a": ("ok", "")})
            self.assertEqual({f["forked"] for f in files.values()}, {forks})
        # A file that is ended for taking too long leaves what it had printed
        late = 'print("so far", flush=True)\nimport time\ntime.sleep(600)\n'
        (root / "test/test_late.py").write_text(late)
        started.allows["runs"].append("test_late")
        with mock.patch.multiple(worker, **here, COLLECT_SECONDS=1):
            (slow,) = started.files([request(0, "test_late")], [])
        self.assertEqual(slow["reason"], "still collecting after 1 s")
        self.assertEqual((slow["status"], slow["error"]), ("failed", "so far\n"))
        # A file is asked for the names it has, under its variables, and the one
        # that it lacks ends nothing: two selections of a file have an answer each
        targets = ["test/test_d.py::1 -", "test/test_d.py::T::test_missing"]
        again = [request(4, "test_d", targets, env=one), request(9, "test_d", env=both)]
        queues = mock.patch.object(worker.modal, "Queue")
        with mock.patch.multiple(worker, **here), queues as queue:
            scoped, whole = started.collect(again, [], "qu-1", both)
        # ... in the order of the requests, each said on the queue by its index
        self.assertEqual((scoped["index"], whole["index"]), (4, 9))
        self.assertCountEqual(told(queue), [4, 9])
        self.assertEqual((scoped["ids"], scoped["missing"]), (targets[:1], targets[1:]))
        self.assertEqual(whole["ids"], ["test/test_d.py::1 2"])
        self.assertEqual((scoped["status"], whole["status"]), ("ok", "ok"))
        # A file that runs once for each backend: the process of each has the
        # backend's variables beside the file's own, and no fork lists it
        each = [{"BACKEND": name, "RAMJET_TWO": name} for name in ("gloo", "nccl")]
        started.allows["distributed"] = {"test_d": each}
        with mock.patch.multiple(worker, **here):
            (dist,) = started.files([request(2, "test_d", env=one)], [], one)
        ids = [f"test/test_d.py::1 {name}" for name in ("gloo", "nccl")]
        self.assertEqual((dist["ids"], dist["forked"]), (ids, False))
        parts = [(part["backend"], part["ids"]) for part in dist["backends"]]
        self.assertEqual(parts, [("gloo", ids[:1]), ("nccl", ids[1:])])

    def test_fork(self) -> None:
        # Stand-ins for test files in a container's /pytorch: most lead with
        # common_utils, which collect.py then imports before it forks them
        leading = "import torch.testing._internal.common_utils\n"
        files = {
            "test_env": ENV,
            "test_how": HOW,
            "test_quiet": leading,
            "test_same": leading,
            "test_signal": "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n",
            "test_slow": f"{HOW}import time\ntime.sleep(600)\n",
            "test_help": "import json, os\n"
            'json.dump({"started": True}, open(os.environ["RAMJET_PAYLOAD"], "w"))\n',
            "test_vars": VARIABLES,
        }
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        (root / "test").mkdir()
        (root / "nothing").touch()  # changed or deleted
        (root / "dies.py").write_text("raise SystemExit(1)\n")
        for name, text in files.items():
            (root / f"test/{name}.py").write_text(text)
        here = {"ROOT": str(root), "CHANGES": str(root / "nothing")}
        allows = {"alone": ["test_quiet"], "runs": list(files)}
        allows |= {"subproc": [], "distributed": {}, "unknown": {}}
        for patcher in [
            mock.patch.multiple(worker, DELETED=str(root / "nothing"), **here),
            mock.patch.object(worker, "allows", return_value=allows),
            mock.patch.object(worker, "AT_ONCE", 2),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)
        queue = mock.patch.object(worker.modal, "Queue").start()
        self.addCleanup(mock.patch.stopall)
        started = worker.Worker()
        started.sync()
        worker.allows.assert_not_called()  # which only collecting has a use for
        asked = {name: request(index, name) for index, name in enumerate(files)}
        two = ["test_env", "test_how"]  # each by a process of its own
        usual = started.collect([asked[name] for name in two], [], "qu-1")
        told(queue)
        first = [asked[name] for name in list(files)[:5]]
        env, how, quiet, _, killed = started.collect(first, [], "qu-1")
        done = told(queue)
        # Done first: the files whose forks end, as they do, then the one that
        # fails in its fork, which a signal ends: it says nothing
        self.assertEqual(sorted(done[:4]), [0, 1, 2, 3])
        self.assertEqual(done[4], 4)
        self.assertEqual((killed["status"], killed["error"]), ("failed", ""))
        self.assertEqual(killed["reason"], "python exited with -9")
        # A file is forked once collect.py has imported what the file leads with,
        # and no more: one that sets the environment first finds it read as it set it
        self.assertEqual(env["ids"], ["test/test_env.py::slow tests True"])
        said = "__main__ test_how.py --use-pytest test_how.py . True True"
        self.assertEqual(how["ids"], [f"test/test_how.py::{said}"])
        both = [{**file, "seconds": 0, "forked": False} for file in (env, how)]
        self.assertEqual(both, [{**file, "seconds": 0} for file in usual])
        self.assertTrue(env["forked"] and how["forked"])
        # A file that starts no pytest has no tests
        nothing = {"index": 2, "name": "test_quiet", "ids": [], "alone": True}
        nothing["reason"] = "it started no pytest"
        self.assertEqual(quiet, {**how, **nothing, "seconds": quiet["seconds"]})
        # A second for each file: enough in a fork that has common_utils already.
        # The file that takes longer is ended, and then fails on its own too. One
        # whose pytest starts and lists nothing exits 0: it fails where it is, in
        # its fork, and no process of its own asks again
        four = ["test_how", "test_slow", "test_quiet", "test_help"]
        again_asked = [asked[name] for name in four]
        with mock.patch.object(worker, "COLLECT_SECONDS", 1):
            again, slow, _, helped = started.collect(again_asked, [], "qu-1")
            done = told(queue)
            # If collect.py dies, each file is listed by a process of its own
            with mock.patch.object(worker, "FORKS", str(root / "dies.py")):
                alone = started.collect(again_asked, [], "qu-1")
        self.assertCountEqual(done[:3], [1, 2, 6])
        self.assertEqual(done[3], 5)
        self.assertEqual(again["ids"], how["ids"])
        self.assertEqual((slow["status"], slow["forked"]), ("failed", False))
        self.assertEqual(slow["reason"], "still collecting after 1 s")
        ended = "pytest started, and ended before it had listed the tests"
        self.assertEqual((helped["status"], helped["forked"]), ("failed", True))
        self.assertEqual(helped["reason"], ended)
        self.assertEqual([found["name"] for found in alone], four)
        self.assertEqual(alone[1]["reason"], slow["reason"])
        # ... which says the same of it
        self.assertEqual((alone[3]["reason"], alone[3]["forked"]), (ended, False))
        # collect.py starts under ramjet's variables for the run, which its forks
        # then have: a file with others is still listed by a process of its own
        one, both = {"RAMJET_ONE": "1"}, {"RAMJET_ONE": "1", "RAMJET_TWO": "2"}
        shared = [request(n, "test_vars", env=one) for n in range(3)]
        apart = request(3, "test_vars", env=both)
        under = started.collect([*shared, apart], [], "qu-1", one)
        had = [(file["ids"][0][-3:], file["forked"]) for file in under]
        self.assertEqual(had, [("1 -", True)] * 3 + [("1 2", False)])
        self.assertNotIn("RAMJET_ONE", os.environ)

    def test_leads(self) -> None:
        # What a file imports of torch before it does anything else, with the
        # packages: what it imports after a statement, or after a module beside it,
        # is not what it leads with
        texts = {
            "a.py": '"""Its docstring."""\nimport os, torch.nn as nn\nfrom torch import fx\n',
            "b.py": "# -*- coding: utf-8 -*-\nfrom torch.fx import (\n    Graph,\n)\nX = 1\nimport torch.nn\n",
            "c.py": "import numpy\nimport typing\nfrom a import nn\nimport torch\n",
            "d.py": "import os\nif os.name:\n    import torch\n",
            "e.py": "from . import a\nimport torch\n",
            "f.py": "not python\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "typing").mkdir()  # as test/typing, which is no package
            for name, text in texts.items():
                Path(tmp, name).write_text(text)
            paths = [f"{tmp}/{name}" for name in [*texts, "none.py"]]
            led = [sorted(collect.leads(path)) for path in paths]
            torch_nn, torch_fx = ["torch", "torch.nn"], ["torch", "torch.fx"]
            self.assertEqual(led, [torch_nn, torch_fx, [], [], [], [], []])
            # A module that needs CUDA to import is left to each file, as is one that
            # fails to import
            Path(tmp, "needs_cuda.py").write_text("import torch\ntorch.cuda.init()\n")
            with mock.patch.object(sys, "path", [tmp, *sys.path]):
                for name in ("needs_cuda", "no_such_module", "json"):
                    collect.bring(name)
        self.assertNotIn("needs_cuda", sys.modules)
        self.assertNotIn(collect.NVML_CHECK, os.environ)

    def test_serial(self) -> None:
        import pytest

        # ramjet's plugin under pytest, as a container loads it to collect a file:
        # from a directory that holds nothing else, in a test file's process
        none, usage = pytest.ExitCode.NO_TESTS_COLLECTED, pytest.ExitCode.USAGE_ERROR
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        tmp = Path(scratch.name).resolve()
        (tmp / "plugin").mkdir()
        shutil.copyfile(serial.__file__, tmp / "plugin/ramjet_plugin.py")
        (tmp / "conftest.py").write_text(MAIN_MODULE)
        (tmp / "test_marked.py").write_text(MARKED)
        (tmp / "test_other.py").write_text("def test_elsewhere(): ...\n")
        wrote = tmp / "wrote"
        ours = ("PYTEST_", "PYTORCH_TEST_", "PYTHONPATH", "CI")
        env = {k: v for k, v in os.environ.items() if not k.startswith(ours)}
        env |= {"PYTHONPATH": str(tmp / "plugin"), serial.PAYLOAD: str(wrote)}

        def listed(
            *args: str, script: Sequence[str] = ("test_marked.py",), **names: Any
        ) -> tuple[Any, int, list[int]]:
            """What the plugin writes as the file lists its tests, pytest's exit
            code, and how many tests it kept, made and left out. names has the node
            ids of --ramjet-names and of --ramjet-check, each without its file."""
            wrote.write_text("")
            given = []
            for option, asked in names.items():
                ids = [f"test_marked.py::{name}" for name in asked]
                (tmp / option).write_text(json.dumps(ids))
                given.append(f"--ramjet-{option}={tmp / option}")
            launch = [sys.executable, *script, "--collect-only", "-q", *args]
            launch += ["-p", "ramjet_plugin", *given]
            output = {"capture_output": True, "text": True}
            done = subprocess.run(launch, cwd=tmp, env=env, **output)
            summary = r"(\d+)/(\d+) tests collected \((\d+) deselected\)"
            counted = re.search(summary, done.stdout)
            counts = [int(count) for count in counted.groups()] if counted else []
            return json.loads(wrote.read_text() or "null"), done.returncode, counts

        def ids(*names: str) -> list[str]:
            return [f"test_marked.py::{name}" for name in names]

        # The file's tests: the ids that are left after your filters, with the
        # newlines of an id, and the tests marked @serialTest, also those that the
        # filters leave out. Yours can't put the plugin out of the way
        data, code, counts = listed("-k", "plain", "-p", "no:ramjet_plugin")
        plain_ids = ids("test_plain", "test_plain_a\nb", "TestClass::test_plain")
        self.assertEqual((code, counts), (0, [3, 129, 126]))
        self.assertCountEqual(data["ids"], plain_ids)
        marked = ids("test_alone", "TestClass::test_alone")
        self.assertCountEqual(data["serial"], marked)
        self.assertEqual((data["missing"], data["odd"]), ([], []))
        self.assertEqual(list(data), ["ids", "serial", "missing", "odd", "foreign"])
        # Node ids to keep: a test, a test with "::" in its name, a test's
        # parametrizations by what they are of, and names that no test has. A
        # top-level class or function that none of them starts with is not
        # collected at all: but for those that are no plain identifier, five tests
        # of the class and one function are made here, and no more
        each = ["TestClass::test_each[1]", "TestClass::test_each[2]"]
        gone = ["TestClass::test_typo", "TestGone", "test_plain[1]"]
        names = ["test_plain", "TestClass::test_at::kCPU", "TestClass::test_each"]
        names += gone
        data, code, counts = listed(names=names)
        self.assertEqual((code, counts), (0, [4, 8, 4]))
        self.assertCountEqual(data["ids"], ids(*names[:2], *each))
        self.assertEqual((data["missing"], data["odd"]), (ids(*gone), []))
        self.assertEqual(data["serial"], ids("TestClass::test_alone"))
        # One test of a class, a class, and more tests than pytest takes targets
        # for, in three classes of four
        self.assertEqual(listed(names=["TestClass::test_plain"])[2], [1, 7, 6])
        data, _, counts = listed(names=["TestClass"])
        self.assertEqual((len(data["ids"]), data["missing"]), (5, []))
        self.assertEqual(counts, [5, 7, 2])
        many = [f"TestMany{n}::test_{i}" for n in range(3) for i in range(22)]
        data, _, counts = listed(names=many)
        self.assertCountEqual(data["ids"], ids(*many))
        self.assertEqual(counts, [66, 92, 26])
        # A class that no test is in: nothing is kept, which is no error of pytest's
        data, code, _ = listed(names=["TestGone"])
        self.assertEqual((data["ids"], data["missing"]), ([], ids("TestGone")))
        self.assertEqual(code, none)
        # A name that starts with no plain identifier leaves every class to be
        # collected. torchci names the test of such a class otherwise than ramjet
        # reads its id
        data, _, counts = listed(names=["Test-A::test_x"])
        self.assertEqual((data["ids"], counts), (ids("Test-A::test_x"), [1, 129, 128]))
        self.assertEqual((data["odd"], data["missing"]), (data["ids"], []))
        # ... and what is no test function, as a doctest, torchci does not name
        data, _, counts = listed("--doctest-modules", names=["test_marked"])
        self.assertEqual((data["ids"], counts), (ids("test_marked"), [1, 3, 2]))
        self.assertEqual((data["odd"], data["missing"]), (data["ids"], []))
        # Node ids to look for only: every test stays, and one that your filters
        # leave out is there all the same, as is a class
        check = ["TestClass::test_each[1]", "TestMany0", "test_typo", "TestClass::test"]
        data, code, counts = listed("-k", "plain", check=check)
        self.assertEqual((code, counts), (0, [3, 129, 126]))
        self.assertCountEqual(data["ids"], plain_ids)
        self.assertEqual(data["missing"], ids("test_typo", "TestClass::test"))
        # ... and so is one that a filter of the suite's leaves out, though that
        # filter is tried first: the plugin has looked by then
        left = ids("test_plain")[0]
        check = ["test_plain", "test_typo"]
        data, code, counts = listed(f"--leave-out={left}", check=check)
        self.assertEqual((code, counts), (0, [128, 129, 1]))
        self.assertEqual(data["missing"], ids("test_typo"))
        self.assertNotIn(left, data["ids"])
        # ... and beside node ids to keep, they are collected to be looked for
        check = ["TestMany0::test_7", "TestNo"]
        data, _, counts = listed(names=["test_plain"], check=check)
        self.assertEqual((data["ids"], counts), (ids("test_plain"), [1, 33, 32]))
        self.assertEqual(data["missing"], ids("TestNo"))
        # The session is the launched script's. Another path that pytest is handed
        # gets the script's code under its own name, with PyTorch's conftest: none
        # of that is listed
        data, code, counts = listed("test_other.py", "-k", "plain")
        self.assertEqual((code, counts), (0, [3, 258, 255]))
        self.assertCountEqual(data["ids"], plain_ids)
        # ... and with tests of its own the script was not left out for another
        # file, also where your filters keep none of them
        data, code, _ = listed("test_other.py", "-k", "nothing")
        self.assertEqual((code, data["ids"], data["foreign"]), (none, [], False))
        # ... whereas python launched with a module, as pytest's own is, has no
        # such script: the session keeps the tests of every path, and has none
        # whose tests it could say are all there. No name is missing
        both = ["-m", "pytest", "test_marked.py", "test_other.py"]
        data, code, _ = listed(script=both, check=["TestClass", "TestNo"])
        self.assertEqual((code, len(data["ids"])), (0, 130))
        self.assertIn("test_other.py::test_elsewhere", data["ids"])
        self.assertIsNone(data["missing"])
        # Handed a test of the script in the script's place, as one of a file whose
        # tests each run in a process is, pytest can't say which names exist
        data, code, _ = listed("--no-file", "test_marked.py::TestClass", names=names)
        self.assertEqual((code, data["missing"]), (0, None))
        self.assertCountEqual(data["ids"], ids("TestClass::test_at::kCPU", *each))
        data, _, _ = listed("--no-file", "test_marked.py::TestClass")
        self.assertEqual((len(data["ids"]), data["missing"]), (5, None))
        # What addopts puts ahead of the script is not handed in the script's
        # place: pytest was called with the script first, so the listing has the
        # script's tests, and says which names no test has
        ahead = ["-o", "addopts=test_marked.py::TestClass"]
        data, code, _ = listed(*ahead, names=["TestClass"], check=["TestNo"])
        self.assertEqual((code, data["missing"]), (0, ids("TestNo")))
        of_class = ["TestClass::test_alone", "TestClass::test_plain", *each]
        of_class.append("TestClass::test_at::kCPU")
        self.assertEqual(set(data["ids"]), set(ids(*of_class)))
        # ... and such a test may be of a class that no name starts with: then
        # every class is made, so that pytest finds what it was handed
        yours = "test_marked.py::TestMany0::test_1"
        data, code, _ = listed("--no-file", yours, names=["TestClass"])
        self.assertEqual((code, data["ids"], data["missing"]), (none, [], None))
        # Nor can it say so where pytest was handed another file in the script's
        # place, which then has the script's code under its own name: none of that
        # is the script's, to keep or to look in. The plugin says that there were
        # tests, and none of the script's: this is no file without tests
        other = ["--no-file", "test_other.py"]
        for asked in ({}, {"names": ["TestClass"]}, {"check": ["TestClass", "TestNo"]}):
            data, code, _ = listed(*other, **asked)
            self.assertEqual((code, data["ids"], data["missing"]), (none, [], None))
            self.assertIs(data["foreign"], True)
        # ... nor where your --rootdir gives the script's tests other names
        moved = ["--rootdir", str(tmp.parent)]
        data, code, _ = listed(*moved, names=["TestClass"])
        self.assertEqual((code, data["ids"], data["missing"]), (none, [], None))
        data, code, _ = listed(*moved, check=["TestNo"])
        self.assertEqual((code, len(data["ids"]), data["missing"]), (0, 129, None))
        renamed = {nodeid.partition("::")[0] for nodeid in data["ids"]}
        self.assertEqual(renamed, {f"{tmp.name}/test_marked.py"})
        # Until the tests are collected, what the plugin wrote says that pytest
        # started, and no more: as where an argument ends pytest first, or a target
        # that names nothing
        nowhere = ["--no-file", "test_marked.py::TestGone"]
        ends = [(["--help"], 0), (["--no-such-option"], usage), (nowhere, usage)]
        # ... or a hook of the suite's that fails once the tests are chosen, or a
        # session that leaves collecting to other processes
        ends.append((["--fail-late"], pytest.ExitCode.INTERNAL_ERROR))
        ends.append((["--elsewhere"], none))
        for early, code in ends:
            self.assertEqual(listed(*early)[:2], ({"started": True}, code), early)

        def ran(
            *args: str, kept: Any = (), **more: str
        ) -> tuple[list[Any], int, list[int]]:
            """What the file's processes noted as it ran the tests that it was to
            keep, its exit code, and how many tests passed and were left out. kept
            has the node ids of --ramjet-ids without their file: a list, or lists by
            backend. more has variables."""
            shutil.rmtree(tmp / "notes", ignore_errors=True)
            (tmp / "notes").mkdir()
            lists = kept if isinstance(kept, dict) else {"": kept}
            table = {backend: ids(*names) for backend, names in lists.items()}
            (tmp / "kept").write_text(json.dumps({"test_marked.py": table}))
            launch = [sys.executable, "test_marked.py", "-q", *args]
            launch += ["-p", "ramjet_plugin", f"--ramjet-ids={tmp / 'kept'}"]
            launch += [f"--ramjet-notes={tmp / 'notes'}"]
            output = {"capture_output": True, "text": True}
            done = subprocess.run(launch, cwd=tmp, env={**env, **more}, **output)
            found = [re.search(rf"(\d+) {what}", done.stdout) for what in COUNTED]
            counts = [int(count[1]) if count else 0 for count in found]
            return worker.notes(tmp / "notes", 1), done.returncode, counts

        def of(note: Any, *keys: str) -> tuple[Any, ...]:
            return tuple(note.get(key) for key in keys)

        # Where tests run, the plugin keeps the tests with the node ids it is given
        # for the file, and no other: of a parametrized test, the one that is
        # named. As in a listing, a top-level class or function that no id starts
        # with is not made. An id that no test has ends nothing: the others run,
        # and the process notes it as missing
        some = ["test_plain", "TestClass::test_plain", "TestClass::test_each[1]"]
        some += ["TestClass::test_at::kCPU"]
        gone = ["TestClass::test_typo", "TestGone::test_x"]
        notes, code, counts = ran(kept=[*some, *gone])
        self.assertEqual((code, counts), (0, [4, 4]))
        (note,) = notes
        said = {"file": "test_marked.py", "backend": "", "target": None}
        said |= {"retry": False, "report": None, "missing": ids(*gone)}
        said |= {"first": ids("test_plain")[0], "count": 4, "status": 0}
        said |= {"raised": [], "launch": 1, "repeats": False}
        self.assertEqual({key: note[key] for key in said}, said)
        self.assertEqual(set(note) - set(said), {"pid"})
        # ... and so is what only a listing takes for a name: a class, and a test by
        # what its parametrizations are of. With no test to run, pytest ends as it
        # does where there is none
        notes, code, counts = ran(kept=["TestClass", "TestClass::test_each"])
        (note,) = notes
        self.assertEqual((code, counts), (none, [0, 7]))
        asked = ids("TestClass", "TestClass::test_each")
        self.assertEqual(of(note, "missing", "count", "status"), (asked, 0, none))
        # An id that starts with no plain identifier leaves every class to be made:
        # ids with a line break and with "::" in a test's name are kept as they are
        odd = ["test_plain_a\nb", "TestClass::test_at::kCPU", "Test-A::test_x"]
        notes, code, counts = ran(kept=odd)
        self.assertEqual((code, counts, notes[0]["missing"]), (0, [3, 126], []))
        # No id for the file is no error: no test is made but those whose name is no
        # plain identifier, and none runs
        notes, code, counts = ran()
        self.assertEqual((code, counts, notes[0]["missing"]), (none, [0, 2], []))
        # The ids are those for run_test.py's BACKEND, where the file's entry names
        # it: else those under ""
        lists = {"gloo": ["test_plain"], "": ["TestClass::test_plain"]}
        for backend, first in (("gloo", lists["gloo"]), ("mpi", lists[""])):
            (note,) = ran(kept=lists, BACKEND=backend)[0]
            self.assertEqual(of(note, "backend", "first"), (backend, ids(*first)[0]))
        self.assertEqual(ran(kept=lists)[0][0]["first"], ids(*lists[""])[0])
        # The plugin looks before the suite's filters, also one that is tried
        # first: a test that they leave out is not missing, and does not run
        two = ["test_plain", "TestClass::test_plain", "test_typo"]
        notes, code, counts = ran(f"--leave-out={left}", "-k", "plain", kept=two)
        self.assertEqual((code, counts), (0, [1, 7]))
        found = (ids("test_typo"), ids("TestClass::test_plain")[0])
        self.assertEqual(of(notes[0], "missing", "first"), found)
        # Yours can't put the plugin out of the way, nor name its tests or its notes
        yours = ["-p", "no:ramjet_plugin", "-p", "no:ramjet_session", "-p"]
        yours += ["no:ramjet_notes", "--ramjet-ids=mine", "--ramjet-notes=mine"]
        yours += [f"--ramjet-names={tmp / 'names'}"]
        notes, code, counts = ran(*yours, kept=["test_plain"])
        self.assertEqual((code, counts, len(notes)), (0, [1, 2], 1))
        # Your --nodeid-file is one more filter: it can leave out a test of the
        # shard's, and brings in none that the shard was not sent. Where it leaves
        # no test, pytest ends on that filter's usage error
        (tmp / "yours").write_text("\n".join(ids("test_plain", "test_alone")))
        yours = [f"--nodeid-file={tmp / 'yours'}"]
        sent = ["test_plain", "TestClass::test_plain"]
        notes, code, counts = ran(*yours, kept=sent)
        self.assertEqual((code, counts, notes[0]["missing"]), (0, [1, 7], []))
        (note,), code, _ = ran(*yours, kept=sent[1:])
        self.assertEqual((code, *of(note, "status", "count")), (usage, usage, 1))
        # Handed a test of the script in the script's place, a process keeps it if
        # it is to, and can't say which names exist. Where pytest finds no test for
        # what it was handed, it ends on a usage error before any is collected
        plain_test = "test_marked.py::TestClass::test_plain"
        both = ["TestClass::test_plain", "TestClass::test_typo"]
        (note,), code, counts = ran("--no-file", plain_test, kept=both)
        self.assertEqual((code, counts), (0, [1, 0]))
        self.assertEqual(of(note, "target", "missing", "count"), (plain_test, None, 1))
        (note,), code, _ = ran("--no-file", plain_test, kept=["TestClass::test_alone"])
        self.assertEqual((code, *of(note, "missing", "count")), (none, None, 0))
        # ... nor one of a class that no id starts with: every class is made then,
        # so that pytest finds what it was handed
        of_many = "test_marked.py::TestMany0::test_1"
        (note,), code, _ = ran("--no-file", of_many, kept=both)
        self.assertEqual((code, *of(note, "missing", "count")), (none, None, 0))
        (note,), code, _ = ran("--no-file", "test_marked.py::TestGone", kept=both)
        self.assertEqual((code, *of(note, "status", "count")), (usage, usage, None))
        self.assertEqual(note["target"], "test_marked.py::TestGone")
        # Handed another file in the script's place, or a test of one, it keeps
        # nothing and can't say either: its note has the script that was launched
        # and what pytest was handed
        for elsewhere in ("test_other.py", "test_other.py::test_plain"):
            (note,), code, _ = ran("--no-file", elsewhere, kept=both)
            self.assertEqual((code, *of(note, "missing", "count")), (none, None, 0))
            self.assertEqual(of(note, "file", "target"), ("test_marked.py", elsewhere))
        # ... unless pytest has the script too, as your addopts may hand it: the
        # other file comes first and narrows nothing, so the process has every
        # test of the script, keeps its own, and says which names exist. In a
        # file with backends, a backend that lacks a test says so this way
        after = ["--other", "-o", "addopts=test_marked.py"]
        (note,), code, counts = ran(*after, kept=both)
        self.assertEqual((code, counts[0]), (0, 1))
        said = "test_other.py", ids("TestClass::test_typo"), 1
        self.assertEqual(of(note, "target", "missing", "count"), said)
        # A file that runs each test in a process of its own: the process that
        # lists them keeps to the ids, and says which are missing. Each test's
        # process is handed it, and so says nothing of names. Each has its own note
        each_of = ["TestClass::test_plain", "TestMany0::test_3"]
        notes, code, _ = ran("--each", kept=[*each_of, "TestClass::test_typo"])
        self.assertEqual((code, len({note["pid"] for note in notes})), (0, 3))
        said = [of(note, "target", "missing", "count", "status") for note in notes]
        lister = (None, ids("TestClass::test_typo"), 2, 0)
        handed = [(nodeid, None, 1, 0) for nodeid in ids(*each_of)]
        self.assertEqual(said, [lister, *handed])
        # ... and each keeps to its test, which the file hands it first, though
        # you hand every process another test of the shard's: pytest makes both
        # there. The listing has that test once more, for your word, and the file
        # starts a process for each
        sibling = ids(each_of[1])[0]
        notes, code, counts = ran("--each", sibling, kept=each_of)
        said = [of(note, "target", "count") for note in notes]
        apart = [(None, 3), (ids(each_of[0])[0], 1), (sibling, 1), (sibling, 1)]
        self.assertEqual((code, said), (0, apart))
        # ... and where you hand every process the script too, each test's process
        # is handed its test first and the script after it. It has looked for its
        # test alone, and can't say which names exist: the process that lists them
        # does, and so the shard has the name that no test has
        typo = "TestClass::test_typo"
        notes, code, _ = ran("--each", "test_marked.py", kept=[*each_of, typo])
        lister, *handed = [of(note, "target", "missing") for note in notes]
        self.assertEqual((code, lister), (0, (None, ids(typo))))
        self.assertEqual({target for target, _ in handed}, set(ids(*each_of)))
        self.assertEqual([missing for _, missing in handed], [None] * len(handed))
        sent = [{"test_marked.py": {"": ids(*each_of, typo)}}]
        self.assertEqual(worker.absent(notes, sent, {}), ids(typo))
        # ... and where addopts puts a class ahead of every process's arguments,
        # one with two of the shard's tests: each test's process is still called
        # with its test first, and keeps that test alone. pytest makes it twice
        # there, and the listing has each test twice
        pair = ["TestClass::test_alone", "TestClass::test_plain"]
        notes, code, _ = ran("--each", *ahead, kept=pair)
        lister, *handed = [of(note, "target", "missing", "count") for note in notes]
        self.assertEqual((code, lister), (0, (None, [], 4)))
        targets = sorted(target for target, _, _ in handed)
        self.assertEqual(targets, sorted(ids(*pair) * 2))
        kept_by = {(missing, count) for _, missing, count in handed}
        self.assertEqual(kept_by, {(None, 2)})
        # A TestCase nested in a class, whose name reads as a test's, with a test
        # that has "::" in its name: named in full beside a name that reads as
        # torchci names that test, with pytest handed the class in the script's
        # place. torchci's own plugin writes the report. The process has the real
        # test alone, as its note says, so the run is that test's, and the other
        # name has none: no process could say that no test has it
        (tmp / "test_nested.py").write_text(NESTED)
        real = "test_nested.py::TestA::testOdd::test_at::kCPU"
        wrong = "test_nested.py::testOdd::test_at::kCPU"
        alike = "torchci's records cannot tell it from "

        def nested(*first: str) -> tuple[Any, list[str], list[Any]]:
            """How the two names ended, which of them the worker calls absent, and
            what the processes noted, where pytest is handed these first."""
            for kind in ("notes", "reports"):
                shutil.rmtree(tmp / kind, ignore_errors=True)
            (tmp / "notes").mkdir()
            sent = [{"test_nested.py": {"": [real, wrong]}}]
            (tmp / "kept").write_text(json.dumps(sent[0]))
            launch = [sys.executable, "test_nested.py", *first, "-q"]
            launch += ["-p", "torch.testing._internal.torchci.plugin"]
            launch += [f"--torchci-report-prefix={tmp / 'reports/nested'}"]
            launch += ["-p", "ramjet_plugin", f"--ramjet-ids={tmp / 'kept'}"]
            launch += [f"--ramjet-notes={tmp / 'notes'}"]
            subprocess.run(launch, cwd=tmp, env=env, capture_output=True, check=True)
            notes = worker.notes(tmp / "notes", 1)
            wrote = sorted((tmp / "reports").iterdir())
            reports = {f"1/{path.name}": path.read_text() for path in wrote}
            more = {"notes": notes, "collected": False}
            found = test.outcomes(reports, [real, wrong], **more)
            return found, worker.absent(notes, sent, {}), notes

        found, gone, notes = nested("test_nested.py::TestA")
        (note,) = notes
        had = "test_nested.py::TestA", real, 1
        self.assertEqual(of(note, "target", "first", "count"), had)
        ended = {real: ("passed", ""), wrong: ("not_run", alike + json.dumps(real))}
        self.assertEqual((found, gone), (ended, []))
        # ... and with the script after the class, pytest makes the real test
        # twice: the process had two, so the runs are nobody's
        found, gone, notes = nested("test_nested.py::TestA", "test_nested.py")
        (note,) = notes
        self.assertEqual(of(note, "first", "count", "repeats"), (real, 2, True))
        ended[real] = "not_run", alike + json.dumps(wrong)
        self.assertEqual((found, gone), (ended, []))
        # What else a process notes: that run_test.py started it to run one test
        # again, where torchci's report of it goes, and the exception that ends it
        # once pytest is done
        again = ["--rs=key", "--report=/reports/r.jsonl"]
        (note,), code, _ = ran(*again, kept=["test_plain"])
        self.assertEqual((code, *of(note, "retry", "report")), (0, True, again[1][9:]))
        (note,), code, _ = ran("--raise", kept=["test_plain"])
        self.assertEqual((code, *of(note, "status")), (1, 0))
        self.assertEqual(note["raised"], ["RuntimeError"])
        # A class that pytest fails to collect has none of its tests: a process
        # can't say then that no test has a name. Told to go on, pytest runs the
        # tests that were made. A test that fails takes nothing from what the
        # process said of the names
        (tmp / "test_marked.py").write_text(BROKEN)
        some = ["TestFine::test_ok", "TestBroken::test_each[1]", "TestFine::test_typo"]
        (note,), code, counts = ran(kept=some)
        self.assertEqual((code, counts[0]), (pytest.ExitCode.INTERRUPTED, 0))
        partial = None, ids("TestFine::test_ok")[0], 1, pytest.ExitCode.INTERRUPTED
        self.assertEqual(of(note, "missing", "first", "count", "status"), partial)
        (note,), code, counts = ran("--continue-on-collection-errors", kept=some)
        self.assertEqual((code, counts[0]), (1, 1))
        self.assertEqual(of(note, "missing", "count", "status"), (None, 1, 1))
        fails = ["TestFine::test_fail", "TestFine::test_typo"]
        (note,), code, _ = ran(kept=fails)
        lacks = ids("TestFine::test_typo")
        self.assertEqual((code, *of(note, "missing", "status")), (1, lacks, 1))
        # A test file of PyTorch's that is told to run each test in a process of
        # its own lists its tests, whatever becomes of that listing, and hands
        # each to a process that gets the same arguments. What the plugin writes
        # is the listing's: the tests, and the name that none has. No process that
        # the file starts writes there
        (tmp / "test_marked.py").write_text(EACH)
        apart = ["--use-pytest", "--subprocess"]
        two, lacks = ids("T::test_a", "T::test_b"), ids("T::test_gone")
        three = {"names": ["T::test_a", "T::test_b", "T::test_gone"]}
        data, code, _ = listed(*apart, **three)
        self.assertEqual((code, data["ids"], data["missing"]), (0, two, lacks))
        # ... with no test to hand on, that is what it says
        data, code, _ = listed(*apart, "-k", "nothing", **three)
        self.assertEqual((code, data["ids"], data["missing"]), (0, [], lacks))
        # ... and a listing that fails after the tests were chosen leaves none,
        # though the file hands no test on then, and ends well
        late = listed(*apart, "--fail-late", **three)
        self.assertEqual(late[:2], ({"started": True}, 0))
        # The test that each process was handed: none, but for the first listing's
        self.assertEqual((tmp / "ran").read_text().splitlines(), ["", *two, "", ""])
        # A name asks for the tests that pytest made under it, and a test's name
        # for its parametrizations: never for the tests whose ids start as it does
        (tmp / "test_marked.py").write_text(OVERLAP)
        pair = ["TestP::test_p[x]", "TestP::test_p[x][y]"]
        asks = {"TestP::test_p": pair, pair[0]: pair[:1], pair[1]: pair[1:]}
        for name, kept in asks.items():
            self.assertEqual(listed(names=[name])[0]["ids"], ids(*kept), name)
        data, _, _ = listed(check=[pair[1], "TestP::test_p[x][z]", "TestP::test_p["])
        self.assertEqual(data["missing"], ids("TestP::test_p[x][z]", "TestP::test_p["))
        # A name that leaves pytest no test to make: none, which is not the same as
        # tests of another file alone
        data, code, _ = listed(names=["TestGone"])
        self.assertEqual((code, data["ids"], data["foreign"]), (none, [], False))
        # ... and a file that starts no pytest writes nothing
        (tmp / "test_marked.py").write_text("")
        self.assertEqual(listed()[:2], (None, 0))

    def test_session(self) -> None:
        # ramjet's plugin in a process that runs tests, without pytest: its session
        # is handed what pytest hands it. The script that was launched is
        # test/test_a.py, from the directory test/ of the repository
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        tmp = Path(scratch.name).resolve()
        (tmp / "test").mkdir()
        (tmp / "notes").mkdir()
        script, a = tmp / "test/test_a.py", "test/test_a.py::"
        typo = f"{a}A::test_typo"
        ids = [f"{a}A::test_1", typo, f"{a}B::test_2[x]", f"{a}test_fn"]
        table = {"test/test_a.py": {"": ids}, "test/test_b.py": {"": ["b::T::test"]}}

        def session(
            args: Sequence[str] = ("test_a.py",), kept: Any = table, **more: Any
        ) -> tuple[Any, Any]:
            """The plugin's session where pytest has args, and its config. kept
            is what --ramjet-ids has, and more has other options, BACKEND, the
            spec of the module that python was launched with, or the words that
            pytest was called with (raw), where those are not its arguments."""
            (tmp / "ids").write_text(json.dumps(kept))
            env = {name: more.pop(name) for name in ("BACKEND",) if name in more}
            how = {"__file__": str(script), "__spec__": more.pop("spec", None)}
            called = tuple(more.pop("raw", args))
            options = {"ramjet_ids": str(tmp / "ids"), **more}
            config = types.SimpleNamespace(args=list(args), rootpath=tmp)
            where = {"dir": tmp / "test", "args": called}
            config.invocation_params = types.SimpleNamespace(**where)
            config.getoption = lambda name, default=None: options.get(name, default)
            config.hook = mock.Mock()
            launched = mock.patch.multiple(sys.modules["__main__"], create=True, **how)
            with launched, mock.patch.dict(os.environ, env):
                if not env:
                    os.environ.pop("BACKEND", None)
                return serial._Session(config, None, None), config

        def item(nodeid: str, path: Path = script) -> Any:
            return types.SimpleNamespace(nodeid=nodeid, path=path)

        def collected(chosen: Any, name: str, of: str = "test/test_a.py") -> bool:
            """Whether pytest gets to collect what a name is bound to in a module,
            or in a class."""
            module = types.SimpleNamespace(nodeid=of)
            return chosen.pytest_pycollect_makeitem(module, name) is None

        # It keeps the tests of the launched script with the node ids it is given,
        # and no other: not one that an id starts, nor another parametrization, nor
        # a test of another path. The ids that no test has are missing
        made = [*ids[:1], f"{a}A::test_10", f"{a}B::test_2[x]", f"{a}B::test_2[y]"]
        made += [ids[3], f"{a}B::test_2", "test/test_b.py::b::T::test"]
        items = [item(nodeid) for nodeid in made[:-1]]
        items.append(item(made[-1], tmp / "test/test_b.py"))
        chosen, config = session()
        chosen.pytest_collection_modifyitems(config, items)
        self.assertEqual([left.nodeid for left in items], [ids[0], ids[2], ids[3]])
        self.assertEqual((chosen.missing, chosen.script), ([typo], "test/test_a.py"))
        dropped = config.hook.pytest_deselected.call_args.kwargs["items"]
        self.assertEqual(len(dropped), 4)
        # A top-level class or function that no id starts with is not collected.
        # One whose name is no plain identifier is, and so is what a class holds
        names = ["A", "B", "test_fn", "C", "test_other", "Test-A"]
        made_of = [name for name in names if collected(chosen, name)]
        self.assertEqual(made_of, ["A", "B", "test_fn", "Test-A"])
        self.assertTrue(collected(chosen, "anything", of="test/test_a.py::A"))
        # ... but one id that starts with no plain identifier leaves all to collect
        odd = {"test/test_a.py": {"": [*ids, f"{a}Test-A::test_x"]}}
        self.assertTrue(collected(session(kept=odd)[0], "C"))
        # No id for the script is no error: nothing is kept, nor collected, and
        # no name is missing
        other = {"test/test_b.py": table["test/test_b.py"]}
        for none in (other, {"test/test_a.py": {"": []}}):
            chosen, config = session(kept=none)
            items = [item(nodeid) for nodeid in made[:-1]]
            chosen.pytest_collection_modifyitems(config, items)
            self.assertEqual((items, chosen.missing), ([], []))
            self.assertFalse(collected(chosen, "A"))
        # The ids are those of run_test.py's BACKEND. Those under "" are every
        # backend's that the script's entry does not name, and a script's that runs
        # once
        by_backend = {"test/test_a.py": {"gloo": ids[:1], "": ids[2:]}}
        for backend, names in (("gloo", ids[:1]), ("mpi", ids[2:]), (None, ids[2:])):
            more = {} if backend is None else {"BACKEND": backend}
            chosen, _ = session(kept=by_backend, **more)
            self.assertEqual(chosen.names, frozenset(names))
        # A listing's names are not a test process's: with ids to keep, they say
        # nothing
        (tmp / "names").write_text(json.dumps([f"{a}C"]))
        chosen, _ = session(ramjet_names=str(tmp / "names"))
        self.assertEqual(chosen.names, frozenset(ids))
        # Handed a test of the script in the script's place, as a process is that
        # runs one test, the session keeps it and can't say which names exist
        chosen, config = session(["test_a.py::A::test_1"])
        items = [item(ids[0])]
        chosen.pytest_collection_modifyitems(config, items)
        self.assertEqual((len(items), chosen.missing), (1, None))
        self.assertEqual((chosen.script, chosen.target), ("test/test_a.py", ids[0]))
        # ... and every class is left to collect, so that pytest finds the test
        # whatever class it is of
        self.assertTrue(collected(chosen, "C"))
        # ... and it alone, whatever pytest is handed after it. A file that runs
        # each test in a process of its own hands each its test first, ahead of
        # what you hand every process: one more of the shard's tests, here
        chosen, config = session(["test_a.py::A::test_1", "test_a.py::B::test_2[x]"])
        items = [item(ids[0]), item(ids[2])]
        chosen.pytest_collection_modifyitems(config, items)
        self.assertEqual([left.nodeid for left in items], ids[:1])
        self.assertEqual((chosen.target, chosen.missing), (ids[0], None))
        # Handed first what it was not to keep, a class as it may be, it keeps
        # its ids among the tests that pytest makes
        chosen, config = session(["test_a.py::A", "test_a.py::B::test_2[x]"])
        items = [item(ids[0]), item(f"{a}A::test_10"), item(ids[2])]
        chosen.pytest_collection_modifyitems(config, items)
        self.assertEqual([left.nodeid for left in items], [ids[0], ids[2]])
        self.assertEqual((chosen.target, chosen.missing), (f"{a}A", None))
        # After the script itself, a test is one more of the script's tests:
        # nothing was handed in the script's place
        chosen, config = session(["test_a.py", "test_a.py::A::test_1"])
        items = [item(ids[0]), item(ids[2])]
        chosen.pytest_collection_modifyitems(config, items)
        self.assertEqual((len(items), chosen.target), (2, None))
        self.assertEqual(chosen.missing, [typo, ids[3]])
        # Before the script, a test stands in the script's place. The process has
        # looked for that test alone: it can't say which names exist, though the
        # script follows
        chosen, config = session(["test_a.py::A::test_1", "test_a.py"])
        items = [item(ids[0]), item(ids[2])]
        chosen.pytest_collection_modifyitems(config, items)
        self.assertEqual([left.nodeid for left in items], ids[:1])
        self.assertEqual((chosen.target, chosen.missing), (ids[0], None))
        # What addopts puts ahead of the script is not handed in the script's
        # place: pytest was called with the script first, and so the session has
        # the script's tests and says which names exist
        ahead = ["test_a.py::A", "test_a.py"]
        chosen, config = session(ahead, raw=["test_a.py", "-q"])
        items = [item(ids[0]), item(ids[2])]
        chosen.pytest_collection_modifyitems(config, items)
        self.assertEqual((chosen.target, chosen.missing), (None, [typo, ids[3]]))
        # ... and a process that is called with its test first keeps that test
        # alone, though addopts puts a class ahead that has one more of the
        # shard's tests
        both = {"test/test_a.py": {"": [ids[0], f"{a}A::test_10"]}}
        one = "test_a.py::A::test_1"
        chosen, config = session(["test_a.py::A", one], kept=both, raw=[one])
        items = [item(ids[0]), item(f"{a}A::test_10"), item(ids[0])]
        chosen.pytest_collection_modifyitems(config, items)
        self.assertEqual([left.nodeid for left in items], [ids[0]] * 2)
        self.assertEqual((chosen.target, chosen.missing), (ids[0], None))
        # A call that starts with an option is not the launcher's: there the
        # first of pytest's arguments stands for what it was handed
        chosen, config = session(ahead, raw=["-q", "test_a.py"])
        chosen.pytest_collection_modifyitems(config, [item(ids[0])])
        self.assertEqual((chosen.target, chosen.missing), (f"{a}A", None))
        # Handed another file first, with the script after it, as addopts may
        # put it there: the session has every test of the script and says which
        # names exist, for that file narrowed nothing of what it was to keep
        chosen, config = session(["test_a.py", "test_b.py"], raw=["test_b.py", "-q"])
        items = [item(ids[0]), item(ids[2]), item(made[-1], tmp / "test/test_b.py")]
        chosen.pytest_collection_modifyitems(config, items)
        self.assertEqual([left.nodeid for left in items], [ids[0], ids[2]])
        said = chosen.script, chosen.target, chosen.missing
        self.assertEqual(said, ("test/test_a.py", "test/test_b.py", [typo, ids[3]]))
        # ... not where it was handed a test of that file first, or of its own
        for first in ("test_b.py::b::T::test", "test_a.py::A::test_1"):
            chosen, config = session(["test_a.py", first], raw=[first, "-q"])
            chosen.pytest_collection_modifyitems(config, [item(ids[0])])
            self.assertEqual((chosen.target, chosen.missing), (f"test/{first}", None))
        # Handed another path alone, or a test of one, it is no session of the
        # script's: no id is its. It still has the script that was launched, and
        # what pytest was handed in its place
        elsewhere = [item(ids[0]), item(made[-1], tmp / "test/test_b.py")]
        for handed in ("test_b.py", "test_b.py::b::T::test"):
            chosen, config = session([handed])
            items = list(elsewhere)
            chosen.pytest_collection_modifyitems(config, items)
            self.assertEqual((items, chosen.script, chosen.missing), ([], None, None))
            launched = chosen.file, chosen.target
            self.assertEqual(launched, ("test/test_a.py", f"test/{handed}"))
        # ... nor is any where python was launched with a module, as pytest's own
        # is: that is no script whose tests a session could keep
        chosen, config = session(spec=object())
        items = list(elsewhere)
        chosen.pytest_collection_modifyitems(config, items)
        self.assertEqual((items, chosen.script, chosen.missing), ([], None, None))
        self.assertEqual((chosen.file, chosen.target), (None, None))

        # What a process notes of itself: as its session starts, once its tests are
        # collected, and as the session ends. Each in a file of its own
        report = "/reports/test_a-1.report.jsonl"

        def noting(
            chosen: Any, config: Any, items: Any, failed: int = 0, **options: Any
        ) -> Any:
            """A session's notes, and the session as pytest hands it to them: with
            the collectors and tests that pytest counts as failed so far."""
            notes = serial._Notes(str(tmp / "notes"), chosen)
            writer = types.SimpleNamespace(path=report)
            plugins = {"torchci_report_writer": writer}
            config.pluginmanager = types.SimpleNamespace(get_plugin=plugins.get)
            config.getoption = lambda name, default=None: options.get(name, default)
            counted = {"items": items, "testsfailed": failed}
            return notes, types.SimpleNamespace(config=config, **counted)

        chosen, config = session(BACKEND="gloo")
        items = [item(nodeid) for nodeid in made[:-1]]
        chosen.pytest_collection_modifyitems(config, items)
        notes, run = noting(chosen, config, items, run_single="its key")
        backend = mock.patch.dict(os.environ, BACKEND="gloo")
        with mock.patch.object(serial, "watch") as watched, backend:
            notes.pytest_sessionstart(run)
            notes.pytest_collection_finish(run)
            notes.pytest_sessionfinish(run, 1)
        watched.assert_called_once_with(notes)
        said = {"file": "test/test_a.py", "backend": "gloo", "pid": os.getpid()}
        said |= {"target": None, "retry": True, "report": report}
        said |= {"missing": [typo], "first": ids[0], "count": 3, "status": 1}
        said |= {"raised": [], "launch": 2, "repeats": False}
        self.assertEqual(worker.notes(tmp / "notes", 2), [said])
        # ... and whether it is about to run a test more than once: as it is with
        # pytest-flakefinder's copies, and with a test that is named twice
        (tmp / "twice").mkdir()
        twice = types.SimpleNamespace(items=[*items, items[0]], testsfailed=0)
        serial._Notes(str(tmp / "twice"), chosen).pytest_collection_finish(twice)
        (note,) = worker.notes(tmp / "twice", 1)
        self.assertEqual((note["count"], note["repeats"]), (4, True))
        # A session that ended before its tests were chosen says nothing of them,
        # and one handed a test can't say which names exist
        chosen, config = session(["test_a.py::A::test_1"])
        notes, run = noting(chosen, config, [])
        notes.pytest_sessionstart(run)
        notes.pytest_collection_finish(run)
        early = worker.notes(tmp / "notes", 1)[-1]
        self.assertEqual((early["target"], early["retry"]), (ids[0], False))
        self.assertEqual(early.keys() & {"missing", "count", "status"}, set())
        chosen.pytest_collection_modifyitems(config, [])
        notes.pytest_collection_finish(run)
        self.assertEqual(worker.notes(tmp / "notes", 1)[-1]["missing"], None)
        # Nor can one where a collector failed: the tests that it would have made
        # are not there, whatever the session chose among the rest
        chosen, config = session()
        items = [item(ids[0])]
        chosen.pytest_collection_modifyitems(config, items)
        notes, run = noting(chosen, config, items, failed=1)
        notes.pytest_collection_finish(run)
        partial = worker.notes(tmp / "notes", 1)[-1]
        self.assertEqual(chosen.missing, ids[1:])
        said = partial["missing"], partial["first"], partial["count"]
        self.assertEqual(said, (None, ids[0], 1))
        # A session that runs tests has no listing to write: it reads no test for
        # one as it ends
        chosen.pytest_sessionfinish(types.SimpleNamespace(), 0)
        # One that was handed another path in the script's place notes the script
        # that was launched, and that path
        chosen, config = session(["test_b.py"])
        notes, run = noting(chosen, config, [])
        notes.pytest_sessionstart(run)
        placed = worker.notes(tmp / "notes", 1)[-1]
        said = placed["file"], placed["target"]
        self.assertEqual(said, ("test/test_a.py", "test/test_b.py"))
        # No two processes write one note: a process forked from the one that made
        # it leaves it alone, and none writes into a file that is there
        before = [path.read_text() for path in sorted((tmp / "notes").iterdir())]
        notes.pid += 1
        notes.add(status=0)
        other = serial._Notes(str(tmp / "notes"), chosen)
        Path(other.path).touch()
        other.add(status=0)
        after = [path.read_text() for path in sorted((tmp / "notes").iterdir())]
        self.assertEqual(after, [*before, ""])
        # ... and a note that can't be written changes nothing
        serial._Notes(str(tmp / "nowhere"), chosen).add(status=0)
        # A note that was cut short says what its whole lines say
        torn = '{"file": "test/test_a.py"}\n{"raised": "KeyError"}\n{"stat'
        whole = {"file": "test/test_a.py", "raised": ["KeyError"]}
        self.assertEqual(serial.noted(torn), whole)
        twice = '{"raised": "KeyError"}\n{"raised": "OSError"}\n'
        self.assertEqual(serial.noted(twice), {"raised": ["KeyError", "OSError"]})

    def test_exit_watch(self) -> None:
        # Once its session has ended, a process notes the exception that ends it:
        # one that escapes after the session, also from a finally while sys.exit
        # is on its way. Not a sys.exit, nor what other code only reports through
        # sys.excepthook: weakref's exit handler for a finalizer that raises,
        # whenever it was made, an exit handler registered before the session
        # ended, a thread, or a process forked from this one. An exit handler
        # registered later that reports an error is noted: a limit that errs
        # towards an error of the shard
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        tmp = Path(scratch.name)
        shutil.copyfile(serial.__file__, tmp / "ramjet_plugin.py")
        (tmp / "ends.py").write_text(ENDS)
        quiet = ["exit", "finalizer_before", "finalizer_after", "thread"]
        quiet += ["thread_hook_fails", "handler_before", "fork"]
        ways: dict[str, str | None] = dict.fromkeys(quiet)
        ways |= dict.fromkeys(["raise", "raise_finalizer_before"], "RuntimeError")
        ways |= {"finally": "ValueError", "handler_after": "LookupError"}
        for way, raised in ways.items():
            (tmp / way).mkdir()
            ends = [sys.executable, str(tmp / "ends.py"), str(tmp / way), way]
            done = subprocess.run(ends, capture_output=True, text=True)
            (note,) = worker.notes(tmp / way, 1)
            noted = [raised] if raised else []
            self.assertEqual((done.returncode, note["raised"]), (1, noted), way)
            self.assertEqual(note["status"], 1)
            if raised:  # which the hook that was there before still reports
                self.assertIn(f"{raised}: ", done.stderr, way)

    def test_ci_file_times(self) -> None:
        stats = {
            "default": {"default": {"a": 100, "b": 20, "c": -1, "outside": 600}},
            "linux-cuda-gcc": {"default": {"a": 40, "b": 60}},
            "linux-cuda-gcc-debug": {"default": {"a": 900}},
            "linux-cpu-gcc": {"default": {"a": 500, "b": 10}},
        }
        with mock.patch.object(test, "urlopen") as read:
            body = read.return_value.__enter__.return_value.read
            body.return_value = json.dumps(stats).encode()
            totals = test._ci_times(["a", "b", "c"])
            read.assert_called_once()
            self.assertEqual(totals[True], {"a": 100, "b": 60})
            self.assertEqual(totals[False], {"a": 500, "b": 20})
            read.side_effect = TimeoutError()
            self.assertEqual(test._ci_times(["a"]), {False: {}, True: {}})

    def test_prefetch_deadline(self) -> None:
        timings = test.RunTimes("cpu", {})
        with mock.patch.object(test.threading, "Thread") as thread:
            finish = test._prefetch(timings)
            with self.assertLogs(test.log, "DEBUG") as logs:
                finish()
        thread.return_value.join.assert_called_once_with(5)
        self.assertIn("without shared test timings", logs.output[-1])

    @parametrize("limit", [None, 0, 1])
    @parametrize("online", [True, False])
    def test_cold_compiler_file(self, limit: int | None, online: bool) -> None:
        name = "inductor/test_aot_inductor"
        ids = [f"test/{name}.py::T::test_{i}" for i in range(1146)]
        totals = {name: 2744} if online else {}
        found = listings({name: ids}, ci_seconds=totals)
        resources = run.resources("L4", 4, 16384)
        auto, empty = limit is None, test.RunTimes("empty", {})
        shards, _ = test.plan(
            found, resources, 3, limit or None, empty, auto=auto, rate=Decimal(1)
        )
        self.assertCountEqual([nid for s in shards for nid in s.nodeids()], ids)
        # The 8,172 seconds in an L4 CI run would exceed one worker's limit.
        longest = max(s.size for s in shards) * 8172 / len(ids)
        self.assertLess(longest, worker.GIVE_UP_SECONDS)

    def test_timed(self) -> None:
        ids = [f"test/test_a.py::T::test_{n}" for n in range(7)]
        found = listings({"test_a": ids}, serial={"test_a": {ids[-1]}})
        timings = test.RunTimes("cpu", {"test_a": times.digest("content")})
        pool = timings.group("test_a", "pool")
        exact = {times.digest(n): (i + 1) * 1000 for i, n in enumerate(ids[:4])}
        related = {times.digest(ids[0]): 6000, times.digest(ids[4]): 5000}
        for history, values in [(timings.history, exact), (timings.related, related)]:
            raw = times.encode(timings.profile, {pool: values})
            history.merge(json.loads(gzip.decompress(raw)))
        with self.assertLogs(test.log, "DEBUG") as logs:
            estimates = test.timed(found, timings)
        # The file median is specific to this pool. Serial work remains cold.
        self.assertEqual(estimates, {0: list(zip(ids, [1, 2, 3, 4, 5, 3, 1.0]))})
        self.assertIn("4 exact, 1 related GPU, 1 file median, 1 cold", logs.output[-1])
        timings.sources["test_a"] = times.digest("modified")
        again = list(zip(ids, [1, 2, 3, 4] + [1.0] * 3))
        self.assertEqual(test.timed(found, timings), {0: again})
        # A test that runs as named has a shard of its own: its time is what it
        # took in one, not among the file's others
        solo = timings.group("test_a", "solo")
        raw = times.encode(timings.profile, {solo: {times.digest(ids[0]): 9000}})
        timings.history.merge(json.loads(gzip.decompress(raw)))
        named = listings({}, direct={"test_a": ids[:1]})
        self.assertEqual(test.timed(named, timings), {0: [(ids[0], 9)]})

    def test_timed_subprocess(self) -> None:
        # One of the two is on CI's slow list, which does not change what it takes
        slow_list = json.loads(Path(REPO_ROOT, "test/slow_tests.json").read_text())
        case, listed = next(iter(slow_list)).split()
        suite = f"test/test_s.py::{listed.strip('()').rpartition('.')[2]}::"
        huge, fast = f"{suite}{case}", f"{suite}test_fast"
        tests = {"test_s": [huge, fast]}
        found = listings(tests, starts={"test_s": 12.0})
        timings = measurements({huge: 600.0, fast: 2.0})
        timings.subproc.add("test_s")
        ran = test.timed(found, timings)
        self.assertEqual(ran, {0: [(huge, 612.0), (fast, 14.0)]})

    @parametrize("hits", [0, 5])
    def test_cold_plan(self, hits: int) -> None:
        ids = [f"test/test_a.py::test_op[{i}]" for i in range(25399)]
        found = listings({"test_a": ids}, ci_seconds={"test_a": 360})
        resources = run.resources("T4", 4, 16384)
        timings = measurements(dict.fromkeys(ids[:hits], 8.38))
        shards, cap = test.plan(
            found, resources, 2, None, timings, auto=True, rate=Decimal(1)
        )
        self.assertCountEqual([nid for s in shards for nid in s.nodeids()], ids)
        workers = test.containers_needed(shards, cap, 2)
        self.assertGreater(workers, 1)
        self.assertLess(workers, 10)

    @parametrize("startup,expected", [(8, 3), (25, 1)])
    def test_cold_file_uses_idle_slots(self, startup: int, expected: int) -> None:
        ids = [f"test/x.py::T::test_{i}" for i in range(1200)]
        found = listings({"x": ids}, starts={"x": startup}, ci_seconds={"x": 120})
        resources, rate = run.resources("L4", 4, 16384), Decimal(1)
        empty = test.RunTimes("empty", {})
        shards, cap = test.plan(found, resources, 3, None, empty, auto=True, rate=rate)
        self.assertEqual(len(shards), expected)
        self.assertEqual(test.containers_needed(shards, cap, 3), 1)
        self.assertCountEqual([nid for s in shards for nid in s.nodeids()], ids)
        # The slots go to the selection that the longest shard is of: not to another
        # of its file, here a few tests that run under other defaults
        few = [f"test/x.py::U::test_{i}" for i in range(3)]
        cuda = (("PYTORCH_TESTING_DEVICE_ONLY_FOR", "cuda"),)
        whole = [("x", test.Origin.FILE, (), cuda), ("x", test.Origin.FILE, (), ())]
        chosen = [test.Selection(number, *file) for number, file in enumerate(whole)]
        found = listings({"x": ids}, chosen=chosen)
        found[0].ids, found[1].start, found[1].ci_seconds = few, startup, 120
        shards, _ = test.plan(found, resources, 3, None, empty, auto=True, rate=rate)
        sizes = [600, 600, 3] if expected == 3 else [1200, 3]
        self.assertEqual([shard.size for shard in shards], sizes)
        self.assertEqual([shard.selections for shard in shards][-2:], [(1,), (0,)])

    @parametrize("mode", ["slow", "fast", "outlier", "mixed", "partial", "lost"])
    def test_sample_plan(self, mode: str) -> None:
        ids = [f"test/x.py::Suite{i % 4}::test_{i}" for i in range(6200)]
        solo = "test/x.py::Serial::test_alone"
        env = (("PYTORCH_TESTING_DEVICE_ONLY_FOR", "cuda"),)
        found = listings({"x": ids + [solo]}, serial={"x": {solo}}, envs={"x": env})
        resources = run.resources("L4", 4, 16384)
        sampling = test.Sampling(3, Decimal(1))
        old, cap = test.plan(
            found,
            resources,
            3,
            None,
            measurements({ids[0]: 4}),
            auto=True,
            rate=sampling.rate,
            sampling=sampling,
        )
        pilots = sampling.samples[0]
        selected = [nid for n in pilots for nid in sampling.shards[n - 1].nodeids()]
        self.assertLessEqual(len(selected), test.SAMPLE_SIZE)
        self.assertNotIn(ids[0], selected)
        self.assertNotIn(solo, selected)
        self.assertEqual(len({worker.identity(nid)[1] for nid in selected}), 4)
        if mode == "partial":
            # One straggler, one missing process and several partial reports.
            sampling.seconds = {n: [4.0, 8.0] for n in pilots[:-1]}
            sampling.seconds[pilots[0]] = [120.0]
            self.assertTrue(sampling.ready(test.SAMPLE_DEADLINE, 0))
        elif mode != "lost":
            sampling.finished.update(pilots)
            sampling.seconds = {
                n: [0.5 if mode == "slow" else 0.01] * 10 for n in pilots
            }
            if mode == "outlier":
                for row in sampling.seconds.values():
                    row[0] = 8.0
            elif mode == "mixed":
                for row in sampling.seconds.values():
                    row[:3] = [3.0] * 3
            self.assertTrue(sampling.ready(4, 0))
        else:
            self.assertFalse(sampling.ready(4, 0))
            self.assertTrue(sampling.ready(test.SAMPLE_DEADLINE, 0))
        first = sampling.sent
        with self.assertLogs("ramjet", "DEBUG") as logs:
            sampling.advance(test.SAMPLE_DEADLINE, 0)
        self.assertFalse(sampling.pending)
        shards = sampling.shards
        self.assertEqual(sampling.sent, len(shards))
        tail = shards[first:]
        self.assertEqual(len(tail) > len(old), mode in ("slow", "mixed", "partial"))
        if mode == "partial":
            reported = f"{len(pilots) - 1}/{len(pilots)} processes reported"
            self.assertIn(reported, logs.output[0])
            work = sum(s.seconds - test.START_SECONDS for s in tail)
            self.assertEqual(work, 4.0 + 6.0 * (len(ids) - len(selected) - 1))
        self.assertCountEqual(
            [nid for s in shards for nid in s.nodeids()], ids + [solo]
        )
        self.assertTrue(all(s.env == env for s in shards))
        self.assertEqual({s.selections for s in shards}, {(0,)})
        self.assertEqual([s.nodeids() for s in shards if s.pool == "solo"], [[solo]])

    def test_sample_two_selections(self) -> None:
        # A file's own tests, under ramjet's defaults, and tests named in it that
        # run without them: the sample is of the file's own tests, and only they
        # wait for it. Whose a shard's tests are is what counts: the same holds
        # where both run under the same defaults
        ids = [f"test/x.py::Suite{i % 4}::test_{i}" for i in range(6200)]
        named = [f"test/x.py::Named::test_{i}" for i in range(2)]
        env = (("PYTORCH_TESTING_DEVICE_ONLY_FOR", "cuda"),)
        for other in ((), env):
            how: dict[str, Any] = {"env": other, "selections": (1,)}
            extra = [test.Shard(20.0, {"x": [nid]}, **how) for nid in named]
            sampling = test.Sampling(3, Decimal(1))
            test.plan(
                listings({"x": ids}, envs={"x": env}),
                run.resources("L4", 4, 16384),
                3,
                None,
                measurements({ids[0]: 4}),
                auto=True,
                rate=sampling.rate,
                extra_shards=extra,
                sampling=sampling,
            )
            pilots = sampling.samples[0]
            sent = sampling.shards[: sampling.sent]
            samples = [(s.env, s.selections) for s in sent[: len(pilots)]]
            self.assertEqual(samples, [(env, (0,))] * len(pilots))
            self.assertEqual([s for s in sent if s.selections == (1,)], extra)
            sampling.finished.update(pilots)
            sampling.seconds = {n: [0.5] * 10 for n in pilots}
            sampling.advance(4, 0)
            shards = sampling.shards
            self.assertEqual([s for s in shards if s.selections == (1,)], extra)
            self.assertEqual({s.env for s in shards}, {env, other})
            sent = [nid for s in shards for nid in s.nodeids()]
            self.assertCountEqual(sent, ids + named)

    def test_sample_in_stages(self) -> None:
        # Two selections of a file that have its tests in common, both sampled.
        # A first batch goes before the last sample is back: what it sends of one
        # selection still waits to be sent of the other
        ids = [f"test/x.py::Suite{i % 4}::test_{i}" for i in range(6200)]
        env = (("PYTORCH_TESTING_DEVICE_ONLY_FOR", "cuda"),)
        whole = [("x", test.Origin.FILE, (), env), ("x", test.Origin.FILE, (), ())]
        chosen = [test.Selection(number, *file) for number, file in enumerate(whole)]
        sampling = test.Sampling(3, Decimal(1))
        test.plan(
            listings({"x": ids}, chosen=chosen),
            run.resources("L4", 4, 16384),
            3,
            None,
            test.RunTimes("empty", {}),
            auto=True,
            rate=sampling.rate,
            sampling=sampling,
        )
        self.assertEqual(set(sampling.pending), {0, 1})
        pilots = [n for numbers in sampling.samples.values() for n in numbers]
        sampling.seconds = {n: [0.5] * 10 for n in pilots[:-1]}
        sampling.finished.update(pilots[:-1])
        sampling.advance(4, 0)
        self.assertTrue(sampling.staged)
        unsent: dict[int, list[str]] = {}
        for shard in sampling.shards[sampling.sent :]:
            unsent.setdefault(*shard.selections, []).extend(shard.nodeids())
        pending = sampling.pending.items()
        waiting = {key: sorted(nid for nid, _ in file.tests) for key, file in pending}
        self.assertTrue(unsent)
        self.assertEqual(waiting, {key: sorted(ids) for key, ids in unsent.items()})
        sampling.advance(20, 0)
        self.assertEqual((sampling.pending, sampling.sent), ({}, len(sampling.shards)))
        ran = [(s.env, nid) for s in sampling.shards for nid in s.nodeids()]
        self.assertCountEqual(ran, [(how, nid) for how in (env, ()) for nid in ids])

    def test_share_sample_budget(self) -> None:
        cases = {
            name: [f"test/{name}.py::T::test_{i}" for i in range(25400)]
            for name in ("a", "b")
        }
        direct = {"direct": ["test/direct.py::test_x"]}
        found = listings(cases, direct, starts={"b": 32})
        sampling = test.Sampling(3, Decimal(1))
        test.plan(
            found,
            run.resources("L4", 4, 16384),
            3,
            None,
            test.RunTimes("empty", {}),
            auto=True,
            rate=sampling.rate,
            sampling=sampling,
        )
        self.assertEqual(set(sampling.samples), {0, 1})  # by selection id
        self.assertEqual(sampling.timeout, 52)
        chosen = [n for group in sampling.samples.values() for n in group]
        self.assertEqual(
            sum(sampling.shards[n - 1].size for n in chosen), test.SAMPLE_SIZE
        )
        for n in sampling.samples[0]:
            sampling.seconds[n] = [0.4] * 9
        self.assertFalse(sampling.ready(1, 0))
        self.assertIsNone(sampling.deadline)
        for n in sampling.samples[1]:
            sampling.seconds[n] = [0.01] * 9
        self.assertFalse(sampling.ready(15, 0))
        self.assertTrue(sampling.ready(25, 0))
        sampling.finished.update(chosen)
        first = sampling.sent
        sampling.advance(25, 0)
        expected = [nid for values in cases.values() for nid in values] + [
            "test/direct.py::test_x"
        ]
        self.assertCountEqual(
            [nid for s in sampling.shards for nid in s.nodeids()], expected
        )
        rest = sampling.shards[first:]
        self.assertGreater(
            sum("a" in s.tests for s in rest), sum("b" in s.tests for s in rest)
        )

    def test_sample_respects_dispatched_work(self) -> None:
        ids = [f"test/x.py::T::test_{i}" for i in range(6200)]
        sampling = test.Sampling(3, Decimal(1))
        test.plan(
            listings({"x": ids}),
            run.resources("L4", 4, 16384),
            3,
            None,
            test.RunTimes("empty", {}),
            auto=True,
            rate=sampling.rate,
            sampling=sampling,
        )
        for n in sampling.samples[0]:
            sampling.seconds[n] = [0.4] * 11
            sampling.finished.add(n)
        first = sampling.sent
        sampling.advance(10, 0, concurrent=250)
        tail = sampling.shards[first:]
        self.assertLessEqual(test.wall_seconds(tail, None, 3), 250)
        self.assertLess(test.containers_needed(tail, None, 3), 7)

    def test_sample_dispatch(self) -> None:
        ids = [f"test/x.py::T::test_{i}" for i in range(9000)]
        sampling = test.Sampling(3, Decimal(1))
        env = (("PYTORCH_TESTING_DEVICE_ONLY_FOR", "cuda"),)
        test.plan(
            listings({"x": ids}, envs={"x": env}),
            run.resources("L4", 4, 16384),
            3,
            None,
            measurements({}),
            auto=True,
            rate=sampling.rate,
            sampling=sampling,
        )
        pilots = sampling.sent
        late = threading.Event()
        waves = []
        phases = []
        workers = mock.MagicMock()
        method = workers.return_value.run
        method.get_current_stats.return_value.num_total_runners = 3
        state = progress.Running(
            progress.Meter("L4", sampling.rate), sampling.shards, procs=3
        )
        # The first worker started just before the dispatch timeout. Give it
        # time to report before releasing the entire tail at the cold guess.
        state.began -= test.SAMPLE_DEADLINE
        state.report(pilots, "ta-1", 1, {}, {})

        def dispatch(calls: Any, **options: Any) -> Any:
            waves.append([n for n, *_ in calls])
            self.assertEqual(options["kwargs"]["env"], dict(env))
            phases.append(progress.line(state, time.monotonic()).split()[0])
            if options["kwargs"].get("sample"):
                # The last pilot keeps running until some more work goes out.
                for n, *_ in calls[:-1]:
                    yield result(n, sample_seconds=[0.4] * 10)
                if not late.wait(5):
                    raise AssertionError("tail blocked behind a sample")
                yield result(calls[-1][0], sample_seconds=[0.01] * 10)
            else:
                late.set()
                yield from (result(n) for n, *_ in calls)

        method.starmap.side_effect = dispatch
        fleet = test.Fleet(workers, workers, "")
        with (
            mock.patch.object(test.modal, "Queue") as queue,
            mock.patch.object(progress, "POLL_SECONDS", 0.01),
        ):
            messages = queue.ephemeral.return_value.__enter__.return_value
            messages.get_many.return_value = [(pilots, "ta-1", 1, {}, {}, [10.0])]
            results = list(test.run(fleet, {}, state, sampling))
        self.assertEqual(phases, ["testing"] * 3)
        self.assertEqual(
            [n for wave in waves for n in wave], list(range(1, len(results) + 1))
        )
        self.assertCountEqual(
            [r["shard"] for r in results], list(range(1, len(results) + 1))
        )
        self.assertEqual(state.tests(), (len(ids), len(ids)))
        self.assertCountEqual(
            [nid for s in sampling.shards for nid in s.nodeids()], ids
        )
        self.assertEqual({s.env for s in sampling.shards}, {env})

    def test_sample_failed_pilot(self) -> None:
        # A pilot's sample counts only if each launch of its shard went well: one
        # that came back with a launch that failed changes nothing of what is
        # released after it, however long its tests took
        def released(seconds: list[float], launches: list[Any]) -> list[int]:
            """How many tests each shard has in the end, where each pilot comes
            back with these seconds of its tests and these launches."""
            ids = [f"test/x.py::T::test_{i}" for i in range(9000)]
            sampling = test.Sampling(3, Decimal(1))
            test.plan(
                listings({"x": ids}),
                run.resources("L4", 4, 16384),
                3,
                None,
                measurements({}),
                auto=True,
                rate=sampling.rate,
                sampling=sampling,
            )
            workers = mock.MagicMock()
            method = workers.return_value.run
            method.get_current_stats.return_value.num_total_runners = 3
            meter = progress.Meter("L4", sampling.rate)
            state = progress.Running(meter, sampling.shards, procs=3)

            def dispatch(calls: Any, **options: Any) -> Any:
                more = {"sample_seconds": seconds, "launches": launches}
                pilot = options["kwargs"].get("sample")
                yield from (result(n, **(more if pilot else {})) for n, *_ in calls)

            method.starmap.side_effect = dispatch
            fleet = test.Fleet(workers, workers, "")
            with (
                mock.patch.object(test.modal, "Queue") as queue,
                mock.patch.object(progress, "POLL_SECONDS", 0.01),
            ):
                messages = queue.ephemeral.return_value.__enter__.return_value
                messages.get_many.return_value = []
                results = list(test.run(fleet, {}, state, sampling))
            self.assertEqual(len(results), len(sampling.shards))
            return [shard.size for shard in sampling.shards]

        slow, well = [40.0] * 10, [how_ended()]
        unsampled = released([], well)
        self.assertNotEqual(released(slow, well), unsampled)
        for wrong in (how_ended(code=1), how_ended("stalled", None)):
            self.assertEqual(released(slow, [wrong]), unsampled, wrong)
            self.assertEqual(released(slow, [wrong, how_ended()]), unsampled, wrong)
        # ... but for a launch that only missed its target: the one after it
        # stands in its place
        missed = [how_ended("missed", 1), how_ended()]
        self.assertEqual(released(slow, missed), released(slow, well))

    def test_at_once(self) -> None:
        cores = "running 6 test processes at once: 8 cores fit no more"
        memory = "running 3 test processes at once: 16 GiB fit no more"
        one = "running 1 test process at once: 1 core fits no more"
        vram = "running 3 test processes at once: L4's 23 GiB fits no more"
        half = "running 12 test processes at once: 16 cores fit no more"
        both = "H100 fits 11 with --cpu 16 --memory 65536"
        # By default, a GPU has the cores that fit its processes: fewer each where
        # a container has several
        each = {None: 8, "T4": 4, "L4": 4, "L4:2": 2, "L40S": 8, "H100": 16}
        each |= {"H100:2": 8, "B200": 32, "B300": 64}
        self.assertEqual({gpu: test.default_cores_per_gpu(gpu) for gpu in each}, each)
        # --gpu, --cpu and --memory, the test processes a container runs at once,
        # and what ramjet says when its GPU has room for more than its cores and
        # memory fit
        cases = [
            ((None, None, None), 6, []),
            ((None, 64, None), 48, []),
            ((None, 2, None), 1, []),
            ((None, 1, None), 1, []),  # one at least
            ((None, 16, 16384), 3, []),  # 16 GiB / 5 GiB fits 3 procs
            (("L4", None, None), 3, []),  # 4 cores / 16 GiB fits 3 procs
            (("T4", None, None), 2, []),  # 4 cores / 16 GiB fits 2 procs
            (("L4", 16, None), 3, [vram, "4 cores fit as many (--cpu 4)"]),
            (("L4:2", None, None), 3, []),
            (("A100-40GB", None, None), 5, []),
            (("L40S", None, None), 6, []),
            (("H100", None, None), 11, []),  # 16 cores / 64 GiB fits all 11 procs
            (("H100", 8, None), 6, [cores, "H100 fits 11 with --cpu 16"]),
            (("H100", 8, 16384), 3, [memory, both]),
            (("H100", 16, 16384), 3, [memory, "H100 fits 11 with --memory 65536"]),
            (("B200", 16, None), 12, [half, "B200 fits 24 with --cpu 32"]),
            # 32 cores fit only 24 procs, so --cpu 64 on B200 (25) / B300 (35)
            # must not falsely claim 32 cores fit as many
            (("B200", 64, None), 25, []),
            (("B300", None, None), 35, []),
            (("B300", 64, None), 35, []),
            (("A10", 1, None), 1, [one, "A10 fits 3 with --cpu 4"]),
        ]
        for asked, procs, says in cases:
            sizes = (test.default_cores_per_gpu(asked[0]), test.MIB_PER_CORE)
            with self.subTest(asked=asked), self.assertLogs(test.log, "DEBUG") as logs:
                resources = run.resources(*asked, *sizes)
                self.assertEqual(test.at_once(resources), procs)
            said = [r for r in logs.records if r.levelname == "INFO"]
            self.assertEqual([r.getMessage() for r in said], says)
            # What to ask for goes on under the line
            under = [getattr(r, "continued", False) for r in said]
            self.assertEqual(under, [False, True][: len(said)])
        fit = "test processes that fit: 0 in 1 core, 0 in 4 GiB, 3 in a GPU's 23 GiB"
        self.assertEqual(logs.records[-1].getMessage(), fit)

    def test_meter(self) -> None:
        spans = {0.2: "1 s", 40: "40 s", 59.6: "1 min", 359: "6 min", 3600: "1 h"}
        spans[4350] = "1 h 12 min"
        self.assertEqual({s: progress.span(s) for s in spans}, spans)
        self.assertEqual(progress.clock(149.9), "2:29")
        # What Modal says counts for FRESH_SECONDS: 4 of the minute it then said
        # nothing bill, and the other 56 s are uncovered. A dollar is 1000 s here
        told = [(10.0, 2, "collecting"), (12.0, 2, "collecting")]
        told += [(72.0, 1, "collecting"), (74.0, 0, "running")]
        meter = progress.Meter("L4", Decimal("3.60"), began=0.0, asked=0.0)
        with mock.patch.object(progress.time, "monotonic") as clock:
            for clock.return_value, containers, doing in told:
                meter.told(containers, doing)
        self.assertEqual((meter.billed, meter.uncovered), (14.0, 56.0))
        spent = {"waiting": 10.0, "collecting": 62.0, "running": 2.0}
        self.assertEqual(meter.spent, spent)
        self.assertEqual(meter.read(74.0), (Decimal("0.014"), 14.0, 56.0, True, False))
        self.assertEqual(meter.read(74.0).words(), "partial ~$0.01")
        meter.containers = 2  # a count nobody samples, which bills until it changes
        self.assertEqual(meter.read(124.0).words(), "partial ~$0.11")
        meter.built = Decimal("0.65")  # the run's build, which its price starts at
        self.assertEqual(meter.read(124.0).words(), "partial ~$0.76")
        self.assertEqual(meter.dollars(124.0), Decimal("0.764"))
        self.assertEqual([meter.named(n) for n in range(3)], ["no L4", "1 L4", "2 L4"])
        cpu = progress.Meter(None, Decimal("0.25"))
        named = ["no container", "1 container", "2 containers"]
        self.assertEqual([cpu.named(n) for n in range(3)], named)
        # Of those the run can use now, which the two there are may be more than
        of = [
            plain(progress.paint(progress.fleet(meter.containers, n, meter.gpu)))
            for n in (0, 1, 7)
        ]
        self.assertEqual(of, ["2 L4", "1/1 L4", "2/7 L4"])
        of = [
            plain(progress.paint(progress.fleet(cpu.containers, n)))
            for n in (0, 1, 1500)
        ]
        self.assertEqual(of, ["no container", "0/1 container", "0/1,500 containers"])
        self.assertEqual(
            progress.paint(progress.fleet(2, 7, "L4")), "2/7\033[2m L4\033[0m"
        )
        where = "10 s with no L4 • 1 min collecting • 2 s running • of them 56 s"
        self.assertEqual(meter.where(), f"{where} without word from Modal")

    def test_meter_classes(self) -> None:
        clock = mock.patch.object(progress.time, "monotonic").start()
        self.addCleanup(mock.patch.stopall)

        def meter(*events: Any, built: str = "0") -> Any:
            """A meter that began at 0 s, after these: when, what, and what with."""
            made = progress.Meter("L4", Decimal("3.60"), Decimal(built), 0.0, 0.0)
            for clock.return_value, call, *given in events:
                getattr(made, call)(*given)
            return made

        # What Modal says of a class counts for 4 s from its answer, whoever asks
        # next. Two answers 6 s apart leave 2 s uncovered, which bill nothing
        went = (0.0, "sent", "running")
        one = meter(went, (2.0, "told", 1, "running"), (8.0, "told", 1, "running"))
        self.assertEqual((one.billed, one.uncovered), (4.0, 2.0))
        self.assertEqual(one.read(8.0).words(), "partial ~$0.00")
        # The seconds since Modal last said count whenever the meter is read, as far
        # as its word does, and reading leaves the meter as it was
        one = meter(went, (2.0, "told", 1, "running"))
        read = [one.read(now)[1:3] for now in (4.0, 6.0, 9.0)]
        self.assertEqual(read, [(2.0, 0), (4.0, 0), (4.0, 3.0)])
        self.assertEqual((one.billed, one.uncovered, one.asked), (0, 0, 2.0))
        # Each class's answer is its own. The pool has 3, none, 1 container at 0, 2
        # and 4 s. The class that collected has 1, gives no answer, has none: its 1
        # counts for its 4 s, and the pool's none is kept
        events = [(0.0, "sent", "collecting", "solo"), (0.0, "sent", "running", "pool")]
        events += [(0.0, "told", 3, "running", "pool")]
        events += [(0.0, "told", 1, "running", "solo", False)]
        events += [(2.0, "told", 0, "running", "pool")]
        events += [(4.0, "told", 1, "running", "pool")]
        events += [(4.0, "told", 0, "running", "solo", False)]
        both = meter(*events)
        self.assertEqual((both.billed, both.uncovered), (10.0, 0))
        # Its containers are no capacity for shards, and none of them needs no
        # further answer: nothing is sent to it. The pool's last word goes stale
        self.assertEqual((both.at("running"), both.at("collecting")), (1, 0))
        self.assertEqual(both.said["solo"], (0, math.inf, True))
        self.assertEqual(both.read(100.0)[1:3], (14.0, 92.0))
        # An answer counts from when it came: the pool's at 2 s is worth no more
        # because the other class's came at 8 s. From 4 s to 10 s one of the two has
        # no word that counts
        events = [(0.0, "sent", "running", "pool"), (0.0, "sent", "running", "solo")]
        events += [(2.0, "told", 2, "running", "pool")]
        events += [(8.0, "told", 1, "running", "solo")]
        events += [(10.0, "told", 2, "running", "pool")]
        apart = meter(*events)
        self.assertEqual((apart.billed, apart.uncovered), (10.0, 6.0))
        # The bill is known once each class that got work was seen with containers
        # at it. A class is due from when its work goes out, not before: a word of
        # none, or of containers without its work, shows nothing
        pool = (0.0, "sent", "running", "pool")
        first = meter(pool, (2.0, "told", 2, "running", "pool"))
        self.assertEqual(first.read(3.0).words(), "~$0.00")
        first.sent("running", "solo")
        for total, seen in ((1, False), (0, True)):
            first.told(total, "running", "solo", seen)
            self.assertEqual(first.read(3.0).words(), "cost unknown")
        first.told(1, "running", "solo")
        self.assertEqual((first.read(3.0).known, first.due), (True, first.observed))
        # A class that was not seen at earlier work leaves the bill unknown for good
        missed = meter((0.0, "sent", "collecting"), (2.0, "told", 0, "collecting"))
        missed.sent("running")
        missed.told(2, "running")
        self.assertEqual(missed.observed, {("running", "")})
        words = missed.read(3.0).words(), missed.end().words()
        self.assertEqual(words, ("cost unknown", "cost unknown"))
        # None of a class that has no such work stays none. Once work goes to it,
        # that it has none counts for 4 s, as an answer does
        idle = (0.0, "told", 2, "running", "solo", False)
        rests = meter(idle, (2.0, "told", 0, "running", "solo", False))
        self.assertEqual(rests.read(100.0)[1:3], (4.0, 0))
        clock.return_value = 100.0
        rests.sent("running", "solo")
        self.assertEqual(rests.read(106.0)[1:3], (4.0, 2.0))
        # So does that a class has none when its first work goes out. But only
        # Modal's own word, unbroken, makes a run free so far
        waits = meter((0.0, "sent", "collecting"))
        read = [waits.read(now)[2:] for now in (3.0, 5.0)]
        self.assertEqual(read, [(0, False, False), (1.0, False, False)])
        waits = meter((0.0, "sent", "collecting"), (2.0, "told", 0, "collecting"))
        free = [waits.read(now).free for now in (3.0, 5.9, 6.0)]
        self.assertEqual(free, [True, True, False])
        busy = meter((0.0, "sent", "collecting"), (2.0, "told", 1, "collecting"))
        self.assertFalse(busy.read(2.0).free)  # a container, before it bills a second
        clock.return_value = 10.0
        waits.told(0, "collecting")  # after 4 s without a word that counted
        self.assertEqual(waits.read(11.0)[2:], (4.0, False, False))
        # Nothing asks Modal while ramjet plans, lists or ends a run. What Modal said
        # last counts for what is left of its 4 s, and no longer
        told = [(8.0, "sent", "collecting", "pool")]
        told += [(10.0, "told", 1, "collecting", "pool")]
        for after, billed, uncovered in ((3.0, 3.0, 0), (6.0, 4.0, 2.0)):
            ended = meter(*told, (10.0 + after, "end"))
            self.assertEqual(ended.end()[1:3], (billed, uncovered))
        # ... nor does more work for the class renew it: its next answer does
        again = (11.0, "sent", "collecting", "pool"), (11.5, "sent", "running", "pool")
        for after, uncovered in ((3.6, 0), (6.1, 2.1)):
            later = meter(*told, *again, (10.0 + after, "told", 1, "running", "pool"))
            self.assertAlmostEqual(later.uncovered, uncovered)
            self.assertAlmostEqual(later.billed, min(after, 4.0))
        # An answer is of the moment Modal gave it, which may not be now: one of 5 s
        # that the meter hears at 6 s counts to 9 s, so a run that ends at 10 s has
        # billed 7 s of its container and has 1 s uncovered
        heard = (6.0, "told", 1, "running", "", True, 5.0)
        late = meter(went, (2.0, "told", 1, "running"), heard, (10.0, "end"))
        self.assertEqual((late.said[""], late.end()[1:3]), ((1, 9.0, True), (7.0, 1.0)))
        # ... also one of 0 s, on a clock that starts there
        zero = meter(went, (1.0, "told", 1, "running", "", True, 0.0))
        self.assertEqual(zero.said[""], (1, 4.0, True))
        # A class says at 2 s that it has no container. Its first work goes out at
        # 8 s, before the meter hears that: the none of 8 s stands, to 12 s, and is
        # not Modal's word. Containers that the class had then are taken, as before
        # the work they would have been. Its next none, of 9 s, is Modal's word
        crossed = meter((8.0, "sent", "running", "pool"))
        for at, total, now in ((2.0, 0, (0, 12.0, False)), (2.0, 2, (2, 6.0, True))):
            clock.return_value = 9.0
            crossed.told(total, "running", "pool", False, at)
            self.assertEqual(crossed.said["pool"], now)
        crossed = meter((8.0, "sent", "running", "pool"))
        crossed.told(0, "running", "pool", False, 2.0)
        self.assertEqual(crossed.read(11.0)[2:], (0, False, False))
        crossed.told(0, "running", "pool", False, 9.0)
        self.assertEqual(crossed.read(11.0)[2:], (0, False, True))
        # So it is for a class that had a container at earlier work: its none of 7 s
        # comes to the same whether the meter hears it before its shards go out, at
        # 8 s, or after. More shards for it, at 20 s, are no new kind of work
        had = [(0.0, "sent", "collecting", "pool")]
        had += [(1.0, "told", 1, "collecting", "pool")]
        none, out = ("told", 0, "running", "pool", False, 7.0), (8.0, *pool[1:])
        for order in (((7.5, *none), out), (out, (9.0, *none))):
            handed = meter(*had, *order)
            came = handed.said["pool"], handed.billed
            self.assertEqual(came, ((0, 12.0, False), 4.0))
        handed = meter(*had, out, (20.0, *pool[1:]))
        clock.return_value = 21.0
        handed.told(0, "running", "pool", False, 19.0)
        self.assertEqual(handed.said["pool"], (0, 23.0, True))
        # ... unless the class rested by then, with no container: then it is new
        # work, as its first was, and a none of 2 s gives way to that of 8 s
        rested = (1.0, "told", 0, "running", "solo", False)
        again = meter((0.0, "sent", "collecting", "solo"), rested)
        self.assertEqual(again.said["solo"], (0, math.inf, True))
        clock.return_value = 8.0
        again.sent("collecting", "solo")
        again.told(0, "collecting", "solo", True, 2.0)
        self.assertEqual(again.said["solo"], (0, 12.0, False))
        # The pool collects with 1 container, and both classes get shards at 0 s.
        # The pool has 3 at 3 s, the other class 1 at 4 s, and the run ends at 5 s:
        # 3 + 3 + 4 container-seconds, with each class's count from its own answer
        events = [(0.0, "sent", "collecting", "pool")]
        events += [(0.0, "told", 1, "collecting", "pool")]
        events += [(0.0, "sent", "running", "pool"), (0.0, "sent", "running", "solo")]
        events += [(3.0, "told", 3, "running", "pool")]
        events += [(4.0, "told", 1, "running", "solo"), (5.0, "end")]
        self.assertEqual(meter(*events).end()[1:4], (10.0, 0, True))
        # Three containers at 2 and 4 s, and shards for the class at 25 s: at 28 s
        # they have billed to second 8, and the 20 s since are uncovered
        thrice = [(t, "told", 3, "collecting", "pool") for t in (2.0, 4.0)]
        gone = meter((0.0, "sent", "collecting", "pool"), *thrice, (25.0, *pool[1:]))
        self.assertEqual(gone.read(28.0)[1:3], (18.0, 20.0))
        # The run's last reading counts the seconds since Modal last said, and
        # nothing changes the meter after it: not what Modal says late
        done = meter(went, (2.0, "told", 3, "running"), (9.0, "end"))
        bill = (Decimal("0.012"), 12.0, 3.0, True, False)
        clock.return_value = 20.0
        done.told(5, "running")
        self.assertEqual((done.end(), done.read(20.0), done.asked), (bill, bill, 9.0))
        self.assertEqual((done.said[""], done.dollars(99.0)), ((3, 6.0, True), bill[0]))
        # ... nor does work go out: the meter says so, and the class is not due
        self.assertEqual(one.sent("running", "solo"), True)
        declined = done.sent("running", "solo"), done.due
        self.assertEqual(declined, (False, {("running", "")}))
        spent = {"waiting": 2.0, "collecting": 0.0, "running": 7.0}
        self.assertEqual(done.spent, spent)
        # The words for a bill: partial where seconds are uncovered, however little
        # it comes to, and unknown where a class was not seen, whatever was counted
        bills = [("1.9", 0, True), ("1.9", 5.0, True), ("1.9", 5.0, False)]
        bills += [("0.004", 5.0, True)]
        made = (progress.Bill(Decimal(c), 0, gap, k, False) for c, gap, k in bills)
        words = ["~$1.90", "partial ~$1.90", "cost unknown", "partial ~$0.00"]
        self.assertEqual([bill.words() for bill in made], words)
        # The run's document, from one reading: no dollars where a class was not
        # seen, whether seconds are uncovered, and what the build billed either way
        for seen, ends in ((1, 4.0), (1, 10.0), (0, 4.0), (0, 10.0)):
            ended = meter(pool, (1.0, "told", seen, "running", "pool"), built="0.65")
            clock.return_value = ends
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                test.print_result(ended, 0, 2, {"logs": None})
            document = json.loads(stdout.getvalue())
            cost = {"cost_usd": 0.65 if seen else None, "cost_incomplete": ends > 5}
            head = {"exit_code": 0, "tests": 2, "seconds": round(ends), **cost}
            self.assertEqual(document, {**head, "build_cost_usd": 0.65, "logs": None})
            self.assertEqual(list(document)[3:6], [*cost, "build_cost_usd"])
            self.assertEqual((ended.asked, ended.end()), (ends, ended.read(99.0)))

    def test_asks(self) -> None:
        queues = mock.patch.object(test.modal, "Queue").start()
        mock.patch.object(progress, "POLL_SECONDS", 0.01).start()
        self.addCleanup(mock.patch.stopall)
        queue = queues.ephemeral.return_value.__enter__.return_value
        queue.get_many.return_value = []
        once = mock.patch.object(progress, "POLL_SECONDS", 60)  # as a block ends only
        waits = polling(self)

        def polled() -> None:
            """Wait until Modal was asked twice more: the second poll from here
            follows one that began after this."""
            due, deadline = queue.get_many.call_count + 2, time.monotonic() + 60
            while queue.get_many.call_count < due:
                self.assertLess(time.monotonic(), deadline, "no poll")
                time.sleep(0.001)

        def cls(containers: int) -> tuple[Any, Any, Any]:
            """Stands in for a worker class on Modal, with what says how many
            containers it has: to a poll of shards, and to one of collecting."""
            workers = mock.MagicMock()
            methods = workers.return_value.run, workers.return_value.collect
            for method in methods:
                method.get_current_stats.return_value.num_total_runners = containers
            return workers, *(method.get_current_stats for method in methods)

        def run(fleet: Any, shards: list[Any], cap: int | None = None) -> Any:
            """Run the shards on a meter that a class of two containers collected."""
            nonlocal meter
            meter = progress.Meter("L4", Decimal("1.00"))
            if fleet.collected is not None:
                meter.sent("collecting", fleet.collected)
                meter.told(2, "collecting", fleet.collected)
            state = progress.Running(meter, shards, max_containers=cap, procs=2)
            back = list(test.run(fleet, {"threads": 4}, state))
            self.assertEqual(len(back), len(shards))
            return meter

        said: list[Any] = []
        first, second = (1, "ta-1", 1, {}, {}), (2, "ta-2", 1, {}, {})
        shards = [test.Shard(10.0, {"a": ["a::1"]}, "pool")]
        shards += [test.Shard(5.0, {"b": ["b::1"]}, "solo")]
        # Collecting. The work is due as it goes out, to a class without a container.
        # Modal doesn't say how many there are: the queue is read all the same, and
        # the cost is unknown. Then the queue fails: Modal's word is taken all the same
        workers, _, stats = cls(0)
        meter = progress.Meter("L4", Decimal("1.12"))

        def collect(calls: Any, **options: Any) -> Any:
            said.append((set(meter.due), meter.said[workers][0::2]))
            queue.get_many.return_value = ["test_b"]
            unknown = r"0/1 L4 • 0:\d\d • cost unknown"
            wait_for(self, logs, r"  collecting 50% • 1/2 files • " + unknown)
            stats.side_effect = None
            stats.return_value.num_total_runners = 2
            queue.get_many.side_effect = ConnectionError("no queue")
            polled()
            said.append((set(meter.observed), meter.said[workers][0::2]))
            known = r"1/1 L4 • 0:\d\d • ~\$0\.00"  # the class is seen at its work
            wait_for(self, logs, r"  collecting 50% • 1/2 files • " + known)
            queue.get_many.side_effect, queue.get_many.return_value = None, []
            yield []

        workers.return_value.collect.starmap = collect
        stats.side_effect = ConnectionError("no answer")  # before a poll can ask
        often = {"APART_SECONDS": 0, "QUIET_SECONDS": 0, "COLUMNS": 100}  # with room
        with mock.patch.multiple(progress, **often):
            with self.assertLogs(test.log, "INFO") as logs:
                test.collect(workers, ["test_a", "test_b"], ["-v"], meter)
        seen = {("collecting", workers)}
        self.assertEqual(said, [(seen, (0, False)), (seen, (2, True))])
        self.assertEqual((meter.at("collecting"), meter.at("running")), (2, 0))
        # Shards, one class after the other. A class is due when its shards go out,
        # and its containers are seen at them only while one of its own is out: not
        # before it has any, not the other class's, not once the shard is back
        (pool, pooled, _), (solo, alone, _) = cls(0), cls(3)

        def counts() -> tuple[int, int]:
            return meter.said[pool][0], meter.said.get(solo, [0])[0]

        def of_pool(calls: Any, **options: Any) -> Any:
            polled()
            said.append((set(meter.due), set(meter.observed), counts()))
            queue.get_many.return_value = [first]
            pooled.return_value.num_total_runners = 2
            polled()
            said.append((set(meter.due), set(meter.observed), counts()))
            yield result(1)

        def of_solo(calls: Any, **options: Any) -> Any:
            polled()
            said.append((set(meter.due), set(meter.observed), counts()))
            queue.get_many.return_value = [first, second]
            polled()
            said.append((set(meter.due), set(meter.observed), counts()))
            queue.get_many.return_value = []
            yield result(2)

        pool.return_value.run.starmap = of_pool
        solo.return_value.run.starmap = of_solo
        del said[:]
        meter = progress.Meter("L4", Decimal("1.00"))
        state = progress.Running(meter, shards, max_containers=1, procs=2)
        list(test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state))
        one, two = ("running", pool), ("running", solo)
        steps = [({one}, set(), (0, 3)), ({one}, {one}, (2, 3))]
        steps += [({one, two}, {one}, (2, 3)), ({one, two}, {one, two}, (2, 3))]
        self.assertEqual(said, steps)
        self.assertTrue(meter.end().known)

        # Stopped before the second class has its shard: the first was seen at its
        # own, so the cost is known. The second is not due
        def stopped(calls: Any, **options: Any) -> Any:
            queue.get_many.return_value = [first]
            polled()
            raise KeyboardInterrupt
            yield

        pool.return_value.run.starmap = stopped
        meter = progress.Meter("L4", Decimal("1.00"))
        state = progress.Running(meter, shards, max_containers=1, procs=2)
        with self.assertRaises(KeyboardInterrupt):
            list(test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state))
        queue.get_many.return_value = []
        self.assertEqual((meter.due, meter.end().known), ({one}, True))
        # Without a class of their own, solo shards are the pool's
        both, stats, _ = cls(1)

        def out(calls: Any, **options: Any) -> Any:
            queue.get_many.return_value = [first]
            polled()
            queue.get_many.return_value = []
            yield result(1)

        both.return_value.run.starmap = out
        meter = run(test.Fleet(both, both, ""), shards[1:])
        self.assertEqual((meter.due, meter.observed), ({("running", both)},) * 2)
        # The class that collected gets no shard. Its two containers are no capacity
        # from the handover on, before Modal is asked. The shard is back before
        # Modal is asked, too, and before its word that it started is read: the
        # pool's container shows nothing, and the cost is unknown
        (pool, pooled, _), (solo, alone, left) = cls(1), cls(2)
        fleet = test.Fleet(solo, pool, "", collected=solo)

        def fast(calls: Any, **options: Any) -> Any:
            said.append((state.news()[0], state.meter.at("collecting")))
            said.append((pooled.call_count, left.call_count))
            self.assertTrue(waits.wait(60))
            yield result(1)

        pool.return_value.run.starmap = fast
        del said[:]
        state = progress.Running(progress.Meter("L4", Decimal("1.00")), shards[:1])
        state.meter.sent("collecting", solo)
        state.meter.told(2, "collecting", solo)
        queue.get_many.return_value = [first]
        waits.clear()
        with once:
            list(test.run(fleet, {"threads": 4}, state))
        queue.get_many.return_value = []
        self.assertEqual((list(state.started), said), ([1], [(0, 2), (0, 0)]))
        self.assertEqual((pooled.call_count, left.call_count), (1, 1))
        seen = {("collecting", solo)}
        self.assertEqual((state.meter.observed, state.meter.end().known), (seen, False))
        self.assertEqual(state.meter.end().words(), "cost unknown")

        # It is asked until it has no container. While it gives no answer, the
        # pool's is taken, and what it said last stands
        def scaling(calls: Any, **options: Any) -> Any:
            polled()  # it has its two containers still
            left.side_effect = ConnectionError("no answer")
            pooled.return_value.num_total_runners = 4
            polled()
            said.append((counts(), meter.at("running")))
            left.side_effect = None
            left.return_value.num_total_runners = 0
            polled()
            asked = left.call_count
            polled()
            said.append((meter.said[solo], left.call_count - asked))
            yield result(1)

        pool.return_value.run.starmap = scaling
        del said[:]
        meter = run(fleet, shards[:1])
        self.assertEqual(said, [((4, 2), 4), ((0, math.inf, True), 0)])
        alone.assert_not_called()  # it is no class of the run's
        # A class that collected and has shards is asked once, as the run's
        pool.return_value.run.starmap = out
        left.reset_mock()
        pooled.reset_mock()
        collecting = pool.return_value.collect.get_current_stats
        run(test.Fleet(solo, pool, "", collected=pool), shards[:1])
        self.assertEqual((collecting.call_count, left.call_count), (0, 0))
        self.assertGreater(pooled.call_count, 0)

        # Modal doesn't say how many containers there are: the queue is read all the
        # same, so the shard shows. Then the queue fails: Modal's word is taken
        def silent(calls: Any, **options: Any) -> Any:
            polled()
            flying = [flight.shard for flight in state.flying()]
            said.append((flying, state.meter.said[pool][0::2]))
            pooled.side_effect = None
            queue.get_many.side_effect = ConnectionError("no queue")
            polled()
            said.append(state.meter.said[pool][0::2])
            queue.get_many.side_effect, queue.get_many.return_value = None, []
            yield result(1)

        pool.return_value.run.starmap = silent
        pooled.side_effect = ConnectionError("no answer")  # before a poll can ask
        queue.get_many.return_value = [first]
        del said[:]
        state = progress.Running(progress.Meter("L4", Decimal("1.00")), shards[:1])
        list(test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state))
        self.assertEqual(said, [([1], (0, False)), (4, True)])
        # Two shards say that they started, and then Modal loses the lot, which is
        # one loss as far as it says. They are still out, as far as the queue says:
        # a container shows nothing of them
        lost = ConnectionError("containers lost")

        def gone(calls: Any, **options: Any) -> Any:
            self.assertTrue(waits.wait(60))
            raise lost

        pool.return_value.run.starmap = gone
        queue.get_many.return_value = [first, second]
        twice = [shards[0], test.Shard(5.0, {"c": ["c::1"]}, "pool")]
        state = progress.Running(progress.Meter("L4", Decimal("1.00")), twice)
        waits.clear()
        with once:
            (error,) = test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state)
        flying = [flight.shard for flight in state.flying()]
        self.assertEqual((flying, error), ([1, 2], lost))
        self.assertEqual((state.meter.said[pool][0], state.meter.observed), (4, set()))
        # Ctrl-C leaves the stream before Modal was asked, or as a shard comes back
        # that the run has yet to take. The shard said that it started, and the class
        # has its containers, but the stream is gone: nothing shows the class at
        # shards, and the cost is unknown
        back = mock.MagicMock()
        back.__getitem__.side_effect = KeyboardInterrupt

        def cut(item: Any) -> Any:
            def stream(calls: Any, **options: Any) -> Any:
                self.assertTrue(waits.wait(60))
                if item is None:
                    raise KeyboardInterrupt
                yield item

            return stream

        for item in (None, back):
            pool.return_value.run.starmap = cut(item)
            queue.get_many.return_value = [first]
            state = progress.Running(progress.Meter("L4", Decimal("1.00")), shards[:1])
            waits.clear()
            with once, self.assertRaises(KeyboardInterrupt):
                list(test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state))
            self.assertEqual((list(state.started), state.meter.said[pool][0]), ([1], 4))
            bill = state.meter.end()
            self.assertEqual((state.meter.observed, bill.known), (set(), False))

    def test_seen(self) -> None:
        queues = mock.patch.object(test.modal, "Queue").start()
        clock = mock.patch.object(progress.time, "monotonic", return_value=0.0).start()
        self.addCleanup(mock.patch.stopall)
        queue = queues.ephemeral.return_value.__enter__.return_value
        queue.get_many.return_value = []
        asks: list[Any] = []

        @contextlib.contextmanager
        def shown(state: Any, *given: Any) -> Any:
            """A block without its polling thread: the test asks Modal, when it wants."""
            asks[:] = given
            yield

        mock.patch.object(progress, "shown", shown).start()

        def poll(tell: Any) -> None:
            for ask in asks:
                ask(tell)

        def late(*answer: Any) -> None:
            clock.return_value += 1.0  # ramjet takes a second over Modal's answer
            meter.told(*answer)

        def cls(containers: int) -> Any:
            """Stands in for a worker class on Modal that has so many containers."""
            workers = mock.MagicMock()
            for method in (workers.return_value.run, workers.return_value.collect):
                method.get_current_stats.return_value.num_total_runners = containers
            return workers

        first, second = (1, "ta-1", 1, {}, {}), (2, "ta-2", 1, {}, {})
        shards = [test.Shard(10.0, {"a": ["a::1"]}, "pool")]
        shards += [test.Shard(5.0, {"b": ["b::1"]}, "solo")]
        said: list[Any] = []
        # Collecting. The files are due as their calls go out, with all they take: not
        # while ramjet still makes that. Until then Modal is not asked about the class
        workers = cls(2)
        work = ("collecting", workers)
        stats = workers.return_value.collect.get_current_stats

        def making() -> str:
            poll(meter.told)
            said.append((set(meter.due), dict(meter.said), stats.call_count))
            return "queue"

        def collect(calls: Any, **options: Any) -> Any:
            said.append((set(meter.due), set(meter.observed)))
            # An answer is of the moment Modal gave it, however long ramjet takes
            # over it: this one counts to 9 s, not to 10 s
            clock.return_value = 5.0
            poll(late)
            said.append((set(meter.observed), meter.said[workers], meter.asked))
            yield []

        workers.return_value.collect.starmap = collect
        type(queue).object_id = mock.PropertyMock(side_effect=making)
        meter = progress.Meter("L4", Decimal(3600), began=0.0, asked=0.0)
        test.collect(workers, ["test_a"], ["-v"], meter)
        steps = [(set(), {}, 0), ({work}, set()), ({work}, (2, 9.0, True), 5.0)]
        self.assertEqual(said, steps)
        # After the run's last reading no call goes out: Modal is not asked to run
        # none, the class is not due, and what comes back is what a run gets whose
        # calls collect nothing
        calls = workers.return_value.collect.starmap = mock.Mock(return_value=[])
        type(queue).object_id = mock.PropertyMock(return_value="queue")
        meter = progress.Meter("L4", Decimal(3600), began=0.0, asked=0.0)
        nothing = test.collect(workers, ["test_a"], ["-v"], meter)
        calls.assert_called_once()
        calls.reset_mock()
        meter = progress.Meter("L4", Decimal(3600), began=0.0, asked=0.0)
        meter.end()
        self.assertEqual(test.collect(workers, ["test_a"], ["-v"], meter), nothing)
        calls.assert_not_called()
        self.assertEqual(meter.due, set())
        # Ctrl-C while ramjet makes what the calls take: nothing went out, nothing is
        # due, and the run's cost is known
        type(queue).object_id = mock.PropertyMock(side_effect=KeyboardInterrupt)
        meter = progress.Meter("L4", Decimal(3600), began=0.0, asked=0.0)
        with self.assertRaises(KeyboardInterrupt):
            test.collect(workers, ["test_a"], ["-v"], meter)
        self.assertEqual((meter.due, meter.end().known), (set(), True))
        del type(queue).object_id
        # Shards. One container, as Modal says at 2 s and at 5 s. Ramjet takes until
        # 6 s over the second answer, and the run ends at 10 s: the answer counted to
        # 9 s, so the container bills for 7 s, and 1 s is uncovered
        pool, solo = cls(1), cls(1)

        def out(calls: Any, **options: Any) -> Any:
            queue.get_many.return_value = [first]
            for clock.return_value, tell in ((2.0, meter.told), (5.0, late)):
                poll(tell)
            clock.return_value = 10.0
            yield result(1)

        pool.return_value.run.starmap = out
        clock.return_value = 0.0
        meter = progress.Meter("L4", Decimal(3600), began=0.0, asked=0.0)
        state = progress.Running(meter, shards[:1])
        list(test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state))
        ends = meter.said[pool], *meter.end()[1:4]
        self.assertEqual(ends, ((1, 9.0, True), 7.0, 1.0, True))

        def both(items: list[Any]) -> Any:
            """A run of a shard on each class, with a container each, that have both
            said they started: the pool's stream gives items, and the other class's
            shard is back when the test lets it. Both streams stay open until the
            test lets them end. With what the test waits for that on."""
            nonlocal meter
            sent, go, back, rest = (threading.Event() for _ in range(4))

            def of_pool(calls: Any, **options: Any) -> Any:
                yield from items
                rest.wait(60)

            def of_solo(calls: Any, **options: Any) -> Any:
                sent.set()
                go.wait(60)
                yield result(2)
                back.set()
                rest.wait(60)

            pool.return_value.run.starmap = of_pool
            solo.return_value.run.starmap = of_solo
            queue.get_many.return_value = [first, second]
            meter = progress.Meter("L4", Decimal(3600), began=0.0, asked=0.0)
            state = progress.Running(meter, shards, procs=2)
            results = test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state)
            return state, results, sent, go, back, rest

        # A shard that is back shows nothing, also while the run has yet to take it:
        # the pool's is with the run, and the other class's waits its turn. Their
        # streams are still open, for all Modal says
        state, results, sent, go, back, rest = both([result(1)])
        self.assertEqual(next(results)["shard"], 1)
        go.set()
        self.assertTrue(back.wait(60))
        poll(meter.told)
        waits = [flight.shard for flight in state.flying()]
        self.assertEqual((waits, meter.observed), ([2], set()))
        rest.set()
        self.assertEqual([ran["shard"] for ran in results], [2])
        # Modal loses the pool's shard, without saying which. That says nothing of the
        # other class's, which is seen at its own: the pool's containers show nothing
        lost = ConnectionError("container lost")
        state, results, sent, go, back, rest = both([lost])
        self.assertIs(next(results), lost)
        self.assertTrue(sent.wait(60))
        poll(meter.told)
        self.assertEqual(meter.observed, {("running", solo)})
        go.set()
        rest.set()
        self.assertEqual([ran["shard"] for ran in results], [2])
        # ... nor of the class's own shards that went out apart, with other
        # variables. The loss is of a shard that had not started: the one that has
        # is surely out, and the class is seen at it
        apart = [shards[0], test.Shard(5.0, {"c": ["c::1"]}, "pool", (("K", "1"),))]
        sent, go = threading.Event(), threading.Event()

        def of_group(calls: Any, **options: Any) -> Any:
            if calls[0][0] == 1:
                yield lost
                return
            sent.set()
            go.wait(60)
            yield result(2)

        pool.return_value.run.starmap = of_group
        queue.get_many.return_value = [second]
        meter = progress.Meter("L4", Decimal(3600), began=0.0, asked=0.0)
        state = progress.Running(meter, apart)
        results = test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state)
        self.assertIs(next(results), lost)
        self.assertTrue(sent.wait(60))
        poll(meter.told)
        self.assertEqual(meter.observed, {("running", pool)})
        go.set()
        self.assertEqual([ran["shard"] for ran in results], [2])
        # A stream that fails has lost its shards as soon as the run hears of it:
        # both had started, and the class's containers show nothing meanwhile
        pool.return_value.run.starmap = mock.Mock(side_effect=lost)
        queue.get_many.return_value = [first, second]
        meter = progress.Meter("L4", Decimal(3600), began=0.0, asked=0.0)
        twice = [shards[0], test.Shard(5.0, {"c": ["c::1"]}, "pool")]
        state = progress.Running(meter, twice)
        results = test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state)
        self.assertIs(next(results), lost)
        poll(meter.told)
        self.assertEqual((meter.observed, list(results)), (set(), []))
        # A class's shards are late to go out. Ctrl-C ends the run, and its last
        # reading is taken, before they would: they do not go, and the class is not
        # due. What the run comes to stays what it was
        go, before = threading.Event(), set(threading.enumerate())
        late_run = solo.return_value.run

        def held() -> Any:
            if threading.current_thread() is not threading.main_thread():
                go.wait(60)
            return late_run

        def stopped(calls: Any, **options: Any) -> Any:
            raise KeyboardInterrupt
            yield

        type(solo.return_value).run = mock.PropertyMock(side_effect=held)
        pool.return_value.run.starmap = stopped
        late_run.starmap = mock.Mock(return_value=[])
        queue.get_many.return_value = []
        meter = progress.Meter("L4", Decimal(3600), began=0.0, asked=0.0)
        state = progress.Running(meter, shards, procs=2)
        with self.assertRaises(KeyboardInterrupt):
            list(test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state))
        bill = meter.end()
        go.set()
        for thread in set(threading.enumerate()) - before:
            thread.join(60)
        del type(solo.return_value).run
        late_run.starmap.assert_not_called()
        self.assertEqual((meter.due, meter.end()), ({("running", pool)}, bill))

    def test_collecting(self) -> None:
        def rows(state: Any, now: float, width: int = 60) -> list[str]:
            columns = width + logger.MARGIN + 1
            drawn = progress.drawn([state], now, 0, 0, columns)
            return [plain(row)[logger.MARGIN :] for row in drawn]

        def answered(gpu: str) -> Any:
            """What collects on a meter that Modal told, at 560 s, of no container."""
            meter = progress.Meter(gpu, Decimal("1.12"), began=0.0, asked=0.0)
            times = [558.0, 560.0]
            with mock.patch.object(progress.time, "monotonic", side_effect=times):
                meter.sent("collecting")
                meter.told(0, "collecting")
            return progress.Collecting(meter, 152)

        meter = progress.Meter("L4", Decimal("1.12"), began=0.0, asked=0.0)
        state = progress.Collecting(meter, 152)
        waited = "no L4 yet • %s • nothing billed"
        self.assertEqual(rows(state, 120.0), [waited % "2:00"])
        # Once the files are out, the row names no cost until a container is seen at
        # them, while Modal says in time that there is none. After TIP_SECONDS of
        # that, by Modal's own word: the other GPUs CI tests on, if it tests on this
        # one. Once Modal's word no longer counts, the cost is unknown
        quiet, unseen = "no L4 yet • %s", "no L4 yet • %s • cost unknown"
        free = "Ctrl-C is free while nothing runs"
        tip = [quiet % "9:22", f"try --gpu A10 or T4: {free}"]
        self.assertEqual(rows(state, 562.0), [waited % "9:22"])
        self.assertEqual(rows(answered("L4"), 562.0), tip)
        # ... and partial, where seconds are uncovered that no unseen class explains
        gap = progress.Meter("L4", Decimal("1.12"), began=0.0, asked=0.0, uncovered=3.0)
        short = rows(progress.Collecting(gap, 152), 120.0)
        self.assertEqual(short, ["no L4 yet • 2:00 • partial ~$0.00"])
        self.assertEqual(rows(answered("H100"), 562.0)[1], free)
        self.assertEqual(progress.line(state, 562.0), waited % "9:22")
        # A run that built has billed its build by then
        built = progress.Meter("L4", Decimal("1.12"), Decimal("0.65"), 0.0, 0.0)
        after = progress.Collecting(built, 152)
        self.assertEqual(rows(after, 120.0), ["no L4 yet • 2:00 • ~$0.65"])
        self.assertEqual(state.title(), "ramjet: no L4 yet")
        self.assertFalse(state.working())
        self.assertEqual(state.news(), (0, 0))
        # The container has 52 files back, and how long collecting has taken goes on
        # from the wait for it
        meter.containers, meter.asked, meter.billed = 1, 900.0, 120.0
        state.back.update(map(str, range(52)))
        facts = "collecting 34% • 52/152 files • 1/1 L4 • 15:01 • ~$0.04"
        self.assertEqual(rows(state, 901.0), [facts])
        self.assertEqual(progress.line(state, 901.0), facts)
        # Keep the percentage until only the file count fits.
        narrow = {
            54: "collecting 34% • 52/152 files • 1/1 L4 • 15:01",
            45: "collecting 34% • 52/152 files • 1/1 L4",
            37: "collecting 34% • 52/152 files",
            28: "collecting 52/152 files",
        }
        self.assertEqual({w: rows(state, 901.0, w)[0] for w in narrow}, narrow)
        self.assertEqual(rows(state, 901.0, 5), ["collecting 52/152 files"])
        self.assertEqual(state.title(), "ramjet: collecting")
        self.assertTrue(state.working())
        self.assertEqual(state.news(), (1, 3))
        # On a terminal: after the start of a line of the log, with a mark that
        # turns, and to a space short of the terminal's end at most
        (first,) = progress.drawn([state], 901.0, 13, progress.ROWS, 120)
        start = r"^ramjet \d\d:\d\d:\d\d     ⠸ "
        self.assertRegex(plain(first), start + re.escape(facts) + "$")
        self.assertIn("collecting \033[1m34%\033[0m", first)
        self.assertIn("52\033[2m/152 files\033[0m", first)
        self.assertTrue(first.endswith("\033[35m~$0.04\033[0m"))
        (first,) = progress.drawn([state], 901.0, 13, progress.ROWS, 71)
        self.assertTrue(plain(first).endswith(f" ⠸ {narrow[54]}"))
        meter.containers = 0  # the mark turns only while containers work
        (first,) = progress.drawn([state], 901.0, 13, 8, 80)
        self.assertRegex(plain(first), r"   · collecting 34% • 52/152 files")
        self.assertIn(" • 0/1 L4 • 15:01 • ~$0.04", rows(state, 901.0)[0])
        # Of three calls that aren't back, two have a container
        state.calls, meter.containers = 3, 2
        self.assertIn(" • 2/3 L4 • 15:01 • ~$0.04", rows(state, 901.0)[0])
        # A bill with uncovered seconds is partial, alone or with another's. With
        # one whose class was not seen at its work, the cost is unknown
        meter.uncovered = 3.0
        self.assertIn(" • 2/3 L4 • 15:01 • partial ~$0.04", rows(state, 901.0, 70)[0])
        self.assertTrue(rows(state, 901.0)[0].endswith("15:01"))  # too wide by 3
        both = progress.facts([state, progress.Collecting(built, 8)], 901.0)
        self.assertEqual(both["cost"], [("partial ~$0.69", logger.magenta)])
        both = progress.facts([state, answered("L4")], 901.0)
        self.assertEqual(both["cost"], [("cost unknown", logger.magenta)])
        # Modal's word of no container counts for 4 s: after it Ctrl-C is not known
        # to be free
        self.assertEqual(rows(answered("L4"), 565.0), [unseen % "9:25"])
        # A wait that begins late, after a long build. That there is no container
        # when the work goes out counts for 4 s as well, but is not Modal's word:
        # the tip waits for that. A word after 2 s without one comes too late
        late = progress.Meter("L4", Decimal("1.12"), began=0.0, asked=0.0)
        state = progress.Collecting(late, 152)
        with mock.patch.object(progress.time, "monotonic", side_effect=[200.0, 206.0]):
            late.sent("collecting")
            self.assertEqual(rows(state, 201.0), [quiet % "3:21"])
            self.assertEqual(rows(state, 205.0), [unseen % "3:25"])
            late.told(0, "collecting")
        self.assertEqual(rows(state, 207.0), [unseen % "3:27"])
        # A run that built has its build by name, beside no cost or an unknown one.
        # The build is the first to go where the row is too wide
        built.sent("collecting")
        built.told(0, "collecting")
        wait = progress.facts([after], built.asked + 1)
        self.assertEqual(list(wait), ["state", "waited", "build"])
        self.assertEqual(wait["build"], [("build ~$0.65", logger.magenta)])
        lapsed = rows(after, built.asked + 5)[0]
        self.assertTrue(lapsed.endswith(" • cost unknown • build ~$0.65"), lapsed)
        narrow = rows(after, built.asked + 5, 40)[0]
        self.assertTrue(narrow.endswith(" • cost unknown"), narrow)
        # Modal says of a first container between the row's two looks at the
        # meter: the wait is drawn once more, with what is billed so far. It is
        # not nothing, by name, once work is out
        seen = progress.Meter("L4", Decimal("1.12"), began=0.0, asked=0.0)
        with mock.patch.object(progress.time, "monotonic", return_value=120.0):
            seen.sent("collecting")
            seen.told(1, "collecting")
        with mock.patch.object(progress.Collecting, "waiting", return_value=True):
            first = rows(progress.Collecting(seen, 152), 120.0)
        self.assertEqual(first, ["no L4 yet • 2:00 • ~$0.00"])

    def test_running(self) -> None:
        def rows(now: float, width: int = 66, *, run: Any = None) -> list[str]:
            columns = width + logger.MARGIN + 1
            drawn = progress.drawn([run or state], now, 0, 0, columns)
            return [plain(row)[logger.MARGIN :] for row in drawn]

        def wide(now: float, most: int = progress.ROWS, width: int = 60) -> list[str]:
            return [
                plain(progress.paint(r))
                for r in progress.process_rows([state], now, most, width)
            ]

        def shard(*files: tuple[str, int]) -> test.Shard:
            """A shard of 100 s whose test files each run so many tests."""
            tests = {
                name: [f"{name}::{n}" for n in range(size)] for name, size in files
            }
            return test.Shard(100.0, tests)

        wrapped = "dynamo/test_nested_graph_breaks_wrapped_once_more"
        a, c = "dynamo/test_a", "nn/test_c"
        b1, b2 = "test_b1", "test_b2"
        d, e = "dynamo/test_d", "test_e"
        shards = [
            shard((a, 10)),
            shard((b1, 12), (b2, 7), (c, 1)),
            shard((d, 30)),
            shard((wrapped, 38), (e, 2)),
        ]
        meter = progress.Meter("L4", Decimal("3.60"), began=0.0, asked=180.0)
        meter.containers, meter.billed = 2, 100.0
        state = progress.Running(meter, shards, began=60.0)
        self.assertEqual(state.sizes, [10, 20, 30, 40])
        self.assertEqual(state.shares[1], {b1: 12, b2: 7, c: 1})
        state.back.append({"shard": 1, "seconds": 160.0})
        # A container is on a shard since it first said so, in the slot it names:
        # ta-1 takes the third shard beside its first, in its second slot. Then it
        # says how far the shard's test files are: how many tests of each have
        # ended, and which run. One runs since it was first heard of
        case = ("test/test_b2.py", "TestB", "test_case")
        on_d = {d: ("test/dynamo/test_d.py", "TestD", "test_case")}
        # test_b1 has ended its tests. An extra file is not of the shard
        done, extra = {b1: 12, b2: 3}, "test_extra"
        running = {b1: None, b2: case, c: None, extra: None}
        times = [0.0, 100.0, 150.0, 160.0, 170.0, 175.0]
        with mock.patch.object(progress.time, "monotonic", side_effect=times):
            state.report(1, "ta-1", 1, {}, {})
            state.report(2, "ta-2", 1, {}, {})
            state.report(3, "ta-1", 2, {}, {})
            state.report(2, "ta-2", 1, {}, {b1: None, b2: None})
            state.report(2, "ta-2", 1, done, running)
            state.report(3, "ta-1", 2, {d: 5}, on_d)
        # The shards that aren't back, the longest on its shard first
        on = progress.Flight
        heard = {b1: 160.0, b2: 160.0, c: 170.0, extra: 170.0}
        on_b = on(2, "ta-2", 100.0, 1, done, running, heard)
        beside = on(3, "ta-1", 150.0, 2, {d: 5}, on_d, {d: 175.0})
        self.assertEqual(state.flying(), [on_b, beside])
        state.failed = 2
        # The tests that have ended: a shard's 10, and 20 of the shards that run.
        # The two containers are of the three that the shards not back could each
        # have. The shards went out two minutes ago
        facts = "testing 30% • 30/100 tests • 2 FAILED • 2/3 L4 • 2:00 • ~$0.10"
        self.assertEqual(rows(180.0), [facts])
        # The price is the run's, not the tests': it starts at what collecting cost
        collected = progress.Collecting(meter, 152, back={"test_a"})
        self.assertEqual(
            progress.facts([state], 180.0)["cost"],
            progress.facts([collected], 180.0)["cost"],
        )
        painted = progress.fitted(progress.facts([state], 180.0), 66)
        styled = "\033[1m30%\033[0m", "30\033[2m/100 tests\033[0m"
        styled += "\033[31m2 FAILED\033[0m", "\033[35m~$0.10\033[0m"
        self.assertEqual([s for s in styled if s in progress.paint(painted)], [*styled])
        self.assertEqual(state.title(), "ramjet 30% • 2 failed")
        self.assertEqual(state.news(), (2, 3))
        # Unbounded (max_containers=None) accounts for concurrent procs per container
        # and counts solo shards at 1 container each instead of 1/procs
        concurrent = progress.Running(
            meter,
            [*shards, shard(("extra", 10))],
            max_containers=None,
            procs=3,
            began=60.0,
        )
        self.assertIn("2/2 L4", rows(180.0, run=concurrent)[0])
        mixed_pools = progress.Running(
            meter,
            [
                test.Shard(100.0, {"p1": ["p1::0"]}, "pool"),
                test.Shard(100.0, {"p2": ["p2::0"]}, "pool"),
                test.Shard(100.0, {"p3": ["p3::0"]}, "pool"),
                test.Shard(100.0, {"s1": ["s1::0"]}, "solo"),
                test.Shard(100.0, {"s2": ["s2::0"]}, "solo"),
            ],
            max_containers=None,
            procs=3,
            began=60.0,
        )
        # 3 pool shards / 3 procs = 1 container + 2 solo shards = 3 containers wanted
        self.assertIn("2/3 L4", rows(180.0, run=mixed_pools)[0])
        # Total max_containers caps combined pool + solo containers wanted
        capped_pools = progress.Running(
            meter,
            mixed_pools.shards,
            max_containers=2,
            procs=3,
            began=60.0,
        )
        self.assertIn("2/2 L4", rows(180.0, run=capped_pools)[0])
        narrow = {
            61: "testing 30% • 30/100 tests • 2 FAILED • 2/3 L4 • 2:00",
            52: "testing 30% • 30/100 tests • 2 FAILED • 2/3 L4",
            45: "testing 30% • 30/100 tests • 2 FAILED",
            36: "testing 30/100 tests • 2 FAILED",
        }
        self.assertEqual(progress.line(state, 180.0), narrow[61])
        self.assertEqual({w: rows(180.0, w)[0] for w in narrow}, narrow)
        self.assertEqual(rows(180.0, 5), ["testing 30/100 tests • 2 FAILED"])
        self.assertIn("2/3 L4 • 4:00 • ", rows(300.0)[0])
        # A row for each test process that runs and has tests left, the longest on
        # its file first: where it runs, how long it has been on its file, how many
        # of its tests have ended, and the test it runs, or before its first, its
        # file. Where it runs is its runner's name, then its container's number, in
        # the order the containers came (ta-2 is the second), and its shard's slot
        processes = [
            " L4 (2.1)  0:20 [ 3/ 7] test_b2.py::TestB::test_case",
            " L4 (2.1)  0:10 [ 0/ 1] test_c.py",
            " L4 (1.2)  0:05 [ 5/30] test_d.py::TestD::test_case",
        ]
        self.assertEqual(wide(180.0), processes)
        # Where it runs is dim, as the count of tests is
        dimmed = "\033[2m L4 (2.1) \033[0m 0:20 \033[2m[ 3/ 7] \033[0mtest_b2.py"
        self.assertIn(
            dimmed,
            progress.paint(progress.process_rows([state], 180.0, progress.ROWS, 60)[0]),
        )
        # As wide as the terminal at most, less a space: a name is cut at its end
        self.assertEqual(wide(180.0, width=30)[0], " L4 (2.1)  0:20 [ 3/ 7] test…")
        drawn = progress.drawn([state], 180.0, 0, progress.ROWS, 89)
        self.assertEqual([plain(row) for row in drawn[1:]], processes)
        self.assertTrue(plain(drawn[0]).endswith(f" ⠋ {facts}"))
        # No more rows than fit: the other processes are counted, from the column
        # the containers start in
        more = " … and 2 more running"
        short = [" L4 (2.1)  0:20 [3/7] test_b2.py::TestB::test_case", more]
        self.assertEqual(wide(180.0, most=1), short)
        self.assertEqual(wide(180.0, most=0), [])
        # Modal moves a shard to another container: the first one's rows go, and
        # the next shard there has the slot it left. A process has ended no more
        # tests than it has
        long = (f"test/{wrapped}.py", "TestW", "test_case")
        with mock.patch.object(progress.time, "monotonic", return_value=190.0):
            state.report(2, "ta-3", 1, {}, {})
            state.report(4, "ta-2", 1, {wrapped: 9, e: 99}, {wrapped: long, e: None})
        moved = [
            " L4 (1.2)  0:25 [ 5/30] test_d.py::TestD::test_case",
            " L4 (2.1)  0:10 [ 9/38] test_nested_graph_breaks_wrapped_o…",
        ]
        self.assertEqual(wide(200.0), moved)
        self.assertEqual(state.tests(), (26, 100))
        # A file that has ended has no row, whatever tests it has left
        with mock.patch.object(progress.time, "monotonic", return_value=210.0):
            state.report(3, "ta-1", 2, {d: 20}, {})
            self.assertEqual(wide(220.0), [moved[1].replace("0:10", "0:30")])
            state.report(3, "ta-1", 2, {d: 21}, {d: on_d[d]})
        last = "0:10 [21/30] test_d.py::TestD::test_case"
        self.assertEqual(wide(220.0)[1], f" L4 (1.2)  {last}")
        # The shard moves on until the tenth container has it: in every row, where
        # the process runs is then as wide as in that one. Without a GPU, a runner
        # is a CPU
        with mock.patch.object(progress.time, "monotonic", return_value=210.0):
            for n in range(4, 11):
                state.report(3, f"ta-{n}", 1, {d: 21}, {d: on_d[d]})
        tenth = [
            " L4 (2.1)   0:30 [ 9/38] test_nested_graph_breaks_wrapped_…",
            f" L4 (10.1)  {last}",
        ]
        self.assertEqual(wide(220.0), tenth)
        with mock.patch.object(meter, "gpu", None):
            self.assertEqual(wide(220.0)[1], f" CPU (10.1)  {last}")
        # A container more than the shards not back isn't counted. With every shard
        # back, the run can use none: those there are
        state.back.append({"shard": 4, "seconds": 20.0})
        meter.containers = 3
        self.assertIn(" • 2/2 L4 • 15:40 • ~$", rows(1000.0)[0])
        state.back.extend({"shard": shard, "seconds": 20.0} for shard in (2, 3))
        self.assertIn(" • 3 L4 • 15:40 • ~$", rows(1000.0)[0])
        self.assertEqual(progress.Running(meter, shards).working(), False)

    def test_block(self) -> None:
        terminal = io.StringIO()
        with progress.Block(terminal) as block:
            self.assertEqual(terminal.getvalue(), "\033[?25l\033[22;2t")  # no cursor
            block.draw(["one", "two"], "ramjet 1%")
            drawn = terminal.getvalue()
            self.assertEqual(shows(drawn), ["one", "two", ""])
            self.assertIn("\033]2;ramjet 1%\a\033[?7l", drawn)  # named; rows are cut
            block.draw(["one", "two"], "ramjet 1%")
            self.assertEqual(terminal.getvalue(), drawn)  # the same: nothing to draw
            block.write("a long line of the log\nand its second\n")
            block.draw(["three"], "ramjet 1%")
            rows = ["a long line of the log", "and its second", "three", ""]
            self.assertEqual(shows(terminal.getvalue()), rows)
            self.assertEqual(terminal.getvalue().count("\033]2;"), 1)
            size = (progress.ROWS, progress.COLUMNS)  # as in 24 rows of 80
            self.assertEqual(block.room(), size)
        self.assertEqual(shows(terminal.getvalue()), rows[:2] + [""])
        self.assertTrue(terminal.getvalue().endswith("\033[23;2t\033[?25h"))

    def test_combined_progress(self) -> None:
        def rows(states: Sequence[Any], most: int = 4, width: int = 120) -> list[str]:
            with mock.patch.object(progress.time, "strftime", return_value="01:02:03"):
                return list(map(plain, progress.drawn(states, 120, 0, most, width)))

        rate = Decimal("3.60")
        cpu = progress.Meter(None, rate, began=15, asked=110, containers=4)
        a10 = progress.Meter("A10", rate, began=0, asked=100, containers=1)
        l4 = progress.Meter("L4", rate, began=70, asked=90, containers=1)
        first = progress.Collecting(cpu, 5, calls=1, back={"a", "b"})
        second = progress.Collecting(a10, 2, calls=2, back={"a"})
        prefix = "ramjet 01:02:03     ⠋ "
        # The CPU's spare containers cannot do the A10's remaining work.
        self.assertEqual(
            rows([first, second]),
            [prefix + "collecting 42% • 3/7 files • 2/3 containers • 2:00 • ~$0.06"],
        )

        short = test.Shard(tests={"test_short": ["a", "b"]})
        long = test.Shard(tests={"test_long": list("abcdefghij")})
        shards = [short, long]
        host = progress.Running(cpu, shards, procs=2, began=50, failed=1)
        gpu = progress.Running(a10, shards, began=20, failed=2)
        collecting = progress.Collecting(l4, 3, calls=2, back={"a"})
        starts = [21, 45, 60, 115]
        with mock.patch.object(progress.time, "monotonic", side_effect=starts):
            gpu.report(1, "ta-1", 1, {"test_short": 1}, {"test_short": None})
            gpu.report(2, "ta-2", 1, {"test_long": 4}, {"test_long": None})
            host.report(2, "ta-3", 1, {"test_long": 3}, {"test_long": None})
            host.report(1, "ta-3", 2, {"test_short": 1}, {"test_short": None})
        collecting_row, testing_row, *workers = rows([host, gpu, collecting])
        self.assertEqual(
            collecting_row,
            prefix + "collecting 33% • 1/3 files • 1/2 L4 • 0:50 • ~$0.03",
        )
        self.assertEqual(
            testing_row,
            prefix
            + "testing 37% • 9/24 tests • 3 FAILED • 2/3 containers • 1:40 • ~$0.06",
        )
        self.assertIn("testing 37% • 9/24 tests", rows([host, gpu], width=80)[0])
        self.assertEqual(
            workers,
            [
                " A10 (1.1)  1:39 [ 1/ 2] test_short.py",
                " A10 (2.1)  1:15 [ 4/10] test_long.py",
                " CPU (1.1)  1:00 [ 3/10] test_long.py",
                " CPU (1.2)  0:05 [ 1/ 2] test_short.py",
            ],
        )
        self.assertEqual(
            rows([host, gpu], most=2, width=32)[1:],
            [
                " A10 (1.1)  1:39 [ 1/ 2] test_…",
                " A10 (2.1)  1:15 [ 4/10] test_…",
                " … and 2 more running",
            ],
        )

    def test_parallel_progress(self) -> None:
        terminal = io.StringIO()
        logger.log.addHandler(logger._HANDLER)
        self.addCleanup(logger.log.removeHandler, logger._HANDLER)
        stream = logger._HANDLER.stream
        cpu = progress.Collecting(progress.Meter(None, Decimal(1), containers=1), 2)
        shard = test.Shard(tests={"test_a": ["test/test_a.py::test_x"]})
        gpu = progress.Running(progress.Meter("A10", Decimal(1)), [shard])
        gpu.report(1, "ta-1", 1, {}, {"test_a": None})
        done = threading.Event()

        def run_gpu() -> None:
            with progress.shown(gpu, mock.Mock()):
                done.wait()

        def visible(*parts: str) -> list[str]:
            deadline = time.monotonic() + 10
            while True:
                rows = shows(plain(terminal.getvalue()))[:-1]
                if len(rows) == len(parts) and all(
                    part in row for part, row in zip(parts, rows)
                ):
                    return rows
                self.assertLess(time.monotonic(), deadline, rows)
                time.sleep(0.01)

        with (
            mock.patch.object(progress, "terminal", return_value=terminal),
            mock.patch.object(progress, "FRAME_SECONDS", 0.01),
            progress.display(["CPU", "L4", "A10"]),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            task = pool.submit(copy_context().run, run_gpu)
            try:
                visible("testing 0% • 0/1 test", "A10 (1.1)")
                with progress.shown(cpu, mock.Mock()):
                    visible(
                        "collecting 0% • 0/2 files",
                        "testing 0% • 0/1 test",
                        "A10 (1.1)",
                    )
                    logger.log.error("a line")
                    visible("error a line", "collecting", "testing", "A10 (1.1)")
                line, _, _ = visible(
                    "error a line", "testing 0% • 0/1 test", "A10 (1.1)"
                )
            finally:
                done.set()
            task.result()
        self.assertTrue(line.endswith("error a line"))
        self.assertEqual(shows(plain(terminal.getvalue())), [line, ""])
        self.assertEqual(terminal.getvalue().count(progress.CURSOR.format("l")), 1)
        self.assertIs(logger._HANDLER.stream, stream)

    def test_shown(self) -> None:
        meter = progress.Meter("L4", Decimal("1.12"))
        state = progress.Collecting(meter, 10)
        asked: list[int] = []

        def ask(tell: Any) -> None:
            asked.append(len(asked))
            if len(asked) == 2:  # as when Modal can't be asked
                raise ConnectionError("no answer")
            meter.containers = min(len(asked), 3)

        # No terminal: a line when there is news, and never two within APART_SECONDS
        often = mock.patch.multiple(progress, POLL_SECONDS=0.01, APART_SECONDS=0)
        with often, self.assertLogs(progress.log, "DEBUG") as logs:
            with progress.display(["CPU", "L4"]), progress.shown(state, ask):
                deadline = time.monotonic() + 60
                while len(logs.records) < 3:  # the third poll's containers are news
                    self.assertLess(time.monotonic(), deadline, "no third line")
                    time.sleep(0.01)
                time.sleep(0.05)  # no line without news
            first, second, third = (record.getMessage() for record in logs.records)
            self.assertEqual(second, "no word from Modal: ConnectionError('no answer')")
            line = r"^  collecting 0% • 0/10 files • 1/1 L4 • 0:\d\d • ~\$0\.0\d$"
            self.assertRegex(first, line)
            self.assertRegex(third, line)
            polls = len(asked)
            time.sleep(0.05)
            self.assertEqual(len(asked), polls)  # it stopped with the block
        # ... but one after QUIET_SECONDS without any
        quiet = {"POLL_SECONDS": 0.01, "APART_SECONDS": 0, "QUIET_SECONDS": 0.03}
        heard = self.assertLogs(progress.log, "INFO")
        with mock.patch.multiple(progress, **quiet):
            with heard as logs, progress.shown(state, ask):
                deadline = time.monotonic() + 60
                while len(logs.records) < 2:
                    self.assertLess(time.monotonic(), deadline, "no second line")
                    time.sleep(0.01)
        for record in logs.records[:2]:  # the same, but for how long it has taken
            self.assertRegex(record.getMessage(), line)
        # Modal is asked once more as the block ends
        del asked[:]
        waits = polling(self)
        with progress.shown(state, ask):
            self.assertTrue(waits.wait(60))
        self.assertEqual(asked, [0])
        # On a terminal: the block under the log's lines, gone when it ends
        terminal = io.StringIO()
        logger.log.addHandler(logger._HANDLER)
        self.addCleanup(logger.log.removeHandler, logger._HANDLER)
        fast = mock.patch.object(progress, "FRAME_SECONDS", 0.01)
        with fast, mock.patch.object(progress, "terminal", return_value=terminal):
            with progress.shown(state, ask):
                deadline = time.monotonic() + 60
                while "0/10 files" not in plain(terminal.getvalue()):
                    self.assertLess(time.monotonic(), deadline, "no block")
                    time.sleep(0.01)
                logger.log.error("a line")
                line, facts, _ = shows(plain(terminal.getvalue()))
        self.assertRegex(line, r"^ramjet \d\d:\d\d:\d\d error a line$")
        start = r"^ramjet \d\d:\d\d:\d\d     . "
        row = r"collecting 0% • 0/10 files • 1/1 L4 • \d:\d\d • ~\$0\.0\d$"
        self.assertRegex(facts, start + row)
        self.assertEqual(shows(plain(terminal.getvalue())), [line, ""])
        self.assertIs(logger._HANDLER.stream, sys.stderr)

    def test_shown_asks(self) -> None:
        meter = progress.Meter("L4", Decimal("1.12"))
        state = progress.Collecting(meter, 10)
        waits = polling(self)
        # Each question is asked whatever becomes of the others
        said: list[int] = []
        silent = mock.Mock(side_effect=ConnectionError("no answer"))

        def heard(tell: Any) -> None:
            said.append(len(said))

        with mock.patch.object(progress, "POLL_SECONDS", 60):  # as the block ends only
            with self.assertLogs(progress.log, "DEBUG") as logs:
                with progress.shown(state, silent, heard, silent, heard):
                    self.assertTrue(waits.wait(60))
        self.assertEqual((said, silent.call_count), ([0, 1], 2))
        lines = [record.getMessage() for record in logs.records]
        quiet = "no word from Modal: ConnectionError('no answer')"
        self.assertEqual(lines, [quiet, quiet])
        # The block ends while Modal is being asked, and Ctrl-C comes as ramjet waits
        # for the answer. The answer comes before the run's last reading and changes
        # nothing: the block has left
        meter.sent("collecting")
        began, answer = threading.Event(), threading.Event()

        def slow(tell: Any) -> None:
            began.set()
            answer.wait(60)
            tell(3, "collecting")

        def ended() -> None:
            """The answer comes, and the polling thread that waited for it ends."""
            waited = [t for t in threading.enumerate() if t.name == "ramjet-progress"]
            answer.set()
            for thread in waited:
                thread.join(60)

        join = threading.Thread.join

        def stopped(thread: Any, timeout: Any = None) -> None:
            if thread.name == "ramjet-progress" and not answer.is_set():
                raise KeyboardInterrupt
            join(thread, timeout)

        often = mock.patch.object(progress, "POLL_SECONDS", 0.01)
        with often, mock.patch.object(threading.Thread, "join", stopped):
            with self.assertRaises(KeyboardInterrupt):
                with progress.shown(state, slow):
                    self.assertTrue(began.wait(60))
            ended()
            bill = meter.end()
        self.assertEqual((meter.end(), meter.read(time.monotonic())), (bill, bill))
        self.assertEqual((meter.said[""][0], meter.observed), (0, set()))
        self.assertEqual(bill.words(), "cost unknown")
        # Ctrl-C comes a step earlier, as the block is told that it ends, which it
        # then never is. It leaves all the same: the answer that comes after is not
        # taken, and its questions end
        meter = progress.Meter("L4", Decimal("1.12"))
        state = progress.Collecting(meter, 10)
        meter.sent("collecting")
        began.clear()
        answer.clear()

        class Cut(threading.Event):
            def set(self) -> None:
                raise KeyboardInterrupt

        events, made = [Cut()], mock.Mock(wraps=threading)
        made.Event.side_effect = lambda: events.pop() if events else threading.Event()
        with often, mock.patch.object(progress, "threading", made):
            with self.assertRaises(KeyboardInterrupt):
                with progress.shown(state, slow):
                    self.assertTrue(began.wait(60))
        waited = [t for t in threading.enumerate() if t.name == "ramjet-progress"]
        answer.set()
        for thread in waited:
            thread.join(5)
        alive = [thread.is_alive() for thread in waited]
        self.assertEqual((alive, meter.observed), ([False], set()))
        # A question that never comes back holds the block LAST_SECONDS at most. Its
        # answer comes while the next block has the meter, which is not ended: the
        # meter hears the next block's answers, and not that one. The questions
        # after it in the block that left are not asked
        meter = progress.Meter("L4", Decimal("1.12"))
        first, later = progress.Collecting(meter, 10), progress.Collecting(meter, 10)
        began.clear()
        answer.clear()
        rest, told = mock.Mock(), threading.Event()

        def none(tell: Any) -> None:
            tell(0, "collecting")
            told.set()

        with often, mock.patch.object(progress, "LAST_SECONDS", 0.05):
            with progress.shown(first, slow, rest):
                self.assertTrue(began.wait(60))
            self.assertFalse(answer.is_set())
            left = [t for t in threading.enumerate() if t.name == "ramjet-progress"]
            with progress.shown(later, none):
                answer.set()
                for thread in left:
                    thread.join(60)
                self.assertTrue(told.wait(60))
        rest.assert_not_called()
        self.assertEqual((meter.said[""], meter.ended), ((0, math.inf, True), None))
        self.assertEqual(meter.observed, set())  # which its three containers would show

    def test_calls(self) -> None:
        workers = mock.MagicMock()  # stands in for the class on Modal
        lost = ConnectionError("container lost")
        names = ["test_a", "test_b", "test_c", "test_d", "test_e"]
        files = [
            {"index": index, "name": name, "ids": [f"{name}::test"]}
            for index, name in enumerate(names, 10)
        ]
        collector = workers.return_value.collect
        collector.get_current_stats.return_value.num_total_runners = 0
        queues = mock.patch.object(test.modal, "Queue").start()
        self.addCleanup(mock.patch.stopall)
        queue = queues.ephemeral.return_value.__enter__.return_value
        queue.get_many.return_value = []
        default = {"A": "1"}
        # What each asks: its index stays with it, and comes back with its answer
        asked = [request(index, name) for index, name in enumerate(names, 10)]
        asked[1]["targets"], asked[2]["env"] = ["test_b::T"], default

        def collect(calls: Any, **options: Any) -> Any:
            # Two requests a call at most: three calls at once, each with requests
            # that follow each other, and with the queue to say on how far it is,
            # beside ramjet's variables of the run
            shares = [asked[:1], asked[1:3], asked[3:]]
            given = [(share, ["-v"], queue.object_id, default) for share in shares]
            unordered = {"order_outputs": False, "return_exceptions": True}
            self.assertEqual((calls, options), (given, unordered))
            wait_for(self, logs, r"  no L4 yet • 0:\d\d")
            collector.get_current_stats.return_value.num_total_runners = 2
            took = r" L4 • 0:\d\d • ~\$0\.00"
            wait_for(self, logs, r"  collecting 0% • 0/5 files • 2/3" + took)
            # Each request as it is done, which is in no order: read again at the
            # next poll, as when Modal starts a call anew and its container says it
            # again
            queue.get_many.return_value = [14, 11]
            wait_for(self, logs, r"  collecting 40% • 2/5 files • 2/3" + took)
            yield files[3:]  # the calls come back in no order either
            wait_for(self, logs, r"  collecting 60% • 3/5 files • 2/2" + took)
            yield lost
            yield files[:1]

        collector.starmap = collect
        meter = progress.Meter("L4", Decimal("1.12"))
        # A line at every poll, as if each had news
        often = {"POLL_SECONDS": 0.01, "APART_SECONDS": 0, "QUIET_SECONDS": 0}
        often = mock.patch.multiple(progress, **often)
        few = mock.patch.object(test, "CALL_FILES", 2)
        with few, often, self.assertLogs(test.log, "INFO") as logs:
            found = test.collect(workers, asked, ["-v"], meter, default)
        # By index, without the requests of the call that Modal lost, and how
        # Modal failed that call
        back = {10: files[0], 13: files[3], 14: files[4]}
        self.assertEqual(found, (back, repr(lost)))
        failed = f"collecting failed:\n{lost!r}"
        self.assertIn(failed, [record.getMessage() for record in logs.records])
        queue.get_many.assert_called_with(test.QUEUE_ITEMS, block=False)
        queue.get_many.return_value = []
        # If Modal takes no call, no file's tests are back
        collector.starmap = mock.Mock(side_effect=lost)
        with self.assertLogs(test.log, "ERROR") as logs:
            found = test.collect(workers, asked, ["-v"], meter)
        self.assertEqual(found, ({}, repr(lost)))
        self.assertEqual(logs.records[0].getMessage(), failed)
        # The calls come back in no order. Of two that fail in two ways, neither
        # failure is known to be a given call's: no request gets another's. Two
        # that fail the same way have that one to say
        other = TimeoutError("no answer")
        for second, known in ((other, ""), (ConnectionError("container lost"), failed)):
            collector.starmap = mock.Mock(return_value=[lost, files[:1], second])
            with few, self.assertLogs(test.log, "ERROR"):
                found = test.collect(workers, asked, ["-v"], meter)
            self.assertEqual(found, ({10: files[0]}, known.partition("\n")[2]))
        # Shards: one call each, to the same containers, first done first. Each
        # container says on a queue how far its shard's test files are
        long, short = {"test_a": ["a1", "a2"]}, {"test_b": ["b1"]}
        shards = [test.Shard(9.0, long), test.Shard(5.0, short)]
        state = progress.Running(meter, shards)
        runner = workers.return_value.run
        stats = runner.get_current_stats.return_value
        stats.num_total_runners = 0

        def ran(calls: Any, **options: Any) -> Any:
            asked = {"kwargs": told_all, "return_exceptions": True}
            started = queue.object_id
            none = {"test_a": {}}, {"test_b": {}}  # as of files that a listing found
            sent = [(1, long, started, none[0]), (2, short, started, none[1])]
            self.assertEqual(calls, sent)
            self.assertEqual(options, {**asked, "order_outputs": False})
            took = r" L4 • 0:\d\d • ~\$0\.00"
            # No container is seen at the shards yet: what they bill is unknown
            unseen = r" L4 • 0:\d\d • cost unknown"
            wait_for(self, logs, r"  testing 0% • 0/3 tests • 0/2" + unseen)
            stats.num_total_runners = 1
            queue.get_many.return_value = [(2, "ta-1", 1, {}, {})]
            wait_for(self, logs, r"  testing 0% • 0/3 tests • 1/2" + took)
            self.assertEqual(state.flying()[0].shard, 2)
            yield {"shard": 2, "seconds": 4.0}
            # The tests that have ended: the shard's, and one of the next shard
            a2 = ("test/test_a.py", "A", "a2")
            word = (1, "ta-1", 1, {"test_a": 1}, {"test_a": a2})
            queue.get_many.return_value = [word]
            wait_for(self, logs, r"  testing 66% • 2/3 tests • 1/1" + took)
            yield lost

        runner.starmap = ran
        told_all = {"args": ["-v"], "threads": 4}
        fleet = test.Fleet(workers, workers, "")
        with often, self.assertLogs(test.log, "INFO") as logs:
            results = list(test.run(fleet, told_all, state))
        self.assertEqual(results, [{"shard": 2, "seconds": 4.0}, lost])
        queue.get_many.assert_called_with(test.QUEUE_ITEMS, block=False)
        self.assertEqual(meter.spent.keys(), {"waiting", "collecting", "running"})

    def test_skip_timings(self) -> None:
        ids = [f"test/test_a.py::test_{i}" for i in range(5)]
        found = listings({"test_a": ids})
        timings = test.RunTimes("test", {"test_a": times.digest("source")})
        lines = [
            json.loads(run_line(nid, state, at=10))
            for nid, state in zip(
                ids, ["passed", "skipped", "passed", "passed", "skipped"]
            )
        ]
        lines[0]["ended_at"] = lines[1]["ended_at"] = 10
        lines[2]["ended_at"] = 9
        lines[3]["rerun_number"] = 1
        lines.append(lines[4])
        durations: dict[str, int] = {}
        reports = {"1/one.jsonl": "\n".join(map(json.dumps, lines))}
        # A time is that of a test that ran once, in a process that left a note
        self.assertEqual((test.outcomes(reports, ids, durations), durations)[1], {})
        verdicts = test.outcomes(reports, ids, durations, notes=notes_of(reports))
        self.assertEqual(durations, {ids[0]: 1, ids[1]: 1})
        timings.record(test.Shard(1.0, {"test_a": ids}), durations, verdicts)
        data = times.encode(timings.profile, timings.observed)
        timings.history.merge(json.loads(gzip.decompress(data)))
        local = test.timed(found, timings)[0]
        self.assertEqual(local[:2], [(ids[0], 0.001), (ids[1], 0.001)])
        timings.related, timings.history = timings.history, times.History()
        other = test.timed(found, timings)[0]
        self.assertEqual(other[:2], [(ids[0], 0.001), (ids[1], 1.0)])
        # A file that ran a test's command again, without saying whose test: its
        # times are set aside for the run, those of earlier shards too
        shard = test.Shard(1.0, {"test_a": ids})
        timings.record(shard, durations, verdicts)
        self.assertEqual(len(timings.observed), 2)
        timings.record(test.Shard(1.0, {"test_b": []}), {}, {}, ["test_a"])
        self.assertEqual((timings.observed, timings.unsure), ({}, {"test_a"}))
        timings.record(shard, durations, verdicts)
        self.assertEqual(timings.observed, {})

    def test_timing_modes(self) -> None:
        resources = run.resources(None, 8, 32768)
        release = lineage.key("ci:a", {})
        debug = lineage.key("ci:a", {"DEBUG": "1"})
        env = {"PYTORCH_TEST_WITH_SLOW": "1", "PYTORCH_TEST_SKIP_FAST": "1"}
        sources = {"test_a": times.digest("source")}
        timings = test._timings(resources, 6, 4, env, sources, release)
        node = "test/test_a.py::test_fast"
        kept = {"test_a": [node]}
        timings.record(test.Shard(1.0, kept), {node: 1}, {node: ("skipped", "")})
        raw = times.encode(timings.profile, timings.observed)
        record = times.decode(raw, timings.profile)
        self.assertIsNotNone(record)
        self.assertNotIn(b"PYTORCH_TEST_", gzip.decompress(raw))
        history = times.History()
        history.merge(record)

        def skipped(settings: dict[str, str], key: str = release) -> float | None:
            current = test._timings(resources, 6, 4, settings, sources, key)
            group = test._skip_group(current.group("test_a", "pool"))
            return history.seconds(group, times.digest(node))

        same = dict(reversed(env.items()))
        self.assertEqual(skipped({**same, "TORCH_LOGS": "+dynamo"}), 0.001)
        self.assertIsNone(skipped({"PYTORCH_TEST_WITH_SLOW": "1"}))
        self.assertIsNone(skipped({**env, "PYTORCH_TEST_SKIP_FAST": "0"}))
        self.assertIsNone(skipped(env, debug))
        self.assertIsNone(skipped({**env, "PYTORCH_TEST_NEW_SETTING": "some value"}))

    def test_timing_overrides(self) -> None:
        # A file's times are kept under your PYTORCH_TEST_* variables and ramjet's
        # for its tests, as when the containers had ramjet's and a shard dropped
        # those that its tests ran without: the keys are the same
        resources = run.resources("L4", 4, 16384)
        exclude = "PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"
        sources = {"test_a": times.digest("source")}
        covered, on_its_own, by_id = test.Origin

        def kept_under(yours: dict[str, str], origin: test.Origin) -> tuple[str, ...]:
            timings = test._timings(resources, 3, 4, yours, sources, "build")
            env = test.default_env(yours, "L4", [])[origin]
            return timings.group("test_a", "pool", env).modes

        def key(settings: dict[str, str]) -> tuple[str, ...]:
            return (lineage.key("build", settings),)

        generic, slow = {exclude: "GENERIC"}, {"PYTORCH_TEST_WITH_SLOW": "1"}
        self.assertEqual(kept_under({}, covered), key(generic))
        self.assertEqual(kept_under({}, on_its_own), key({}))
        self.assertEqual(kept_under({}, by_id), key({}))
        self.assertEqual(kept_under(slow, covered), key(slow | generic))
        self.assertEqual(kept_under(slow, by_id), key(slow))
        yours = {exclude: "GPU", "TORCH_LOGS": "+dynamo"}  # yours takes its place
        for origin in test.Origin:
            self.assertEqual(kept_under(yours, origin), key({exclude: "GPU"}))
        # A shard's times are recorded where an estimate looks for them
        node = "test/test_a.py::test_named"
        env = test.default_env({}, "L4", [])[covered]
        timings = test._timings(resources, 3, 4, {}, sources, "build")
        shard = test.Shard(1.0, {"test_a": [node]}, env=env)
        timings.record(shard, {node: 3000}, {node: ("passed", "")})
        file = times.digest("test/test_a.py"), sources["test_a"]
        group = times.Group(*file, "pool", False, False, key(generic))
        self.assertEqual(timings.observed, {group: {times.digest(node): 3000}})
        raw = times.encode(timings.profile, timings.observed)
        timings.history.merge(times.decode(raw, timings.profile))
        found = listings({"test_a": [node]}, envs={"test_a": env})
        estimates = test.timed(found, timings)
        self.assertEqual(estimates, {0: [(node, 3.0)]})
        # ... and not where the test named by its id looks
        by_node = listings({"test_a": [node]})
        self.assertNotEqual(test.timed(by_node, timings), estimates)

    def test_outcomes(self) -> None:
        a = "test/test_a.py::A::"
        boom = "AssertionError: boom\n\nmore"
        first = [
            json.dumps({"type": "report", "schema_version": "1.0"}),
            run_line(f"{a}test_pass", "passed"),
            run_line(f"{a}test_fail", "failed", "AssertionError: first", at=10),
            run_line(f"{a}test_flaky", "passed", at=21, rerun=1),  # after the next
            run_line(f"{a}test_flaky", "error", "RuntimeError: once", at=20),
            run_line(f"{a}test_skip", "skipped", "no CUDA"),
            run_line(f"{a}test_other", "failed", "not sent"),
            run_line("test/test_a.py::test_function", "xfailed", "known"),
            run_line("test/test_a.py::Outer::Inner::test_nested", "passed"),
            run_line(f"{a}test_param[a::b]", "passed"),
        ]
        # A later process ran the failure again, and died on the test after it
        second = [
            run_line(f"{a}test_fail", "failed", boom, at=50),
            run_line(f"{a}test_crash", "crashed", "exit code -6 (SIGIOT)", at=60),
            run_line(f"{a}test_missing", "passed")[:40],
        ]
        reports = {"1/1.jsonl": "\n".join(first), "1/2.jsonl": "\n".join(second)}
        sent = {
            f"{a}test_pass": ("passed", ""),
            f"{a}test_fail": ("failed", boom),
            f"{a}test_flaky": ("flaky", "RuntimeError: once"),
            f"{a}test_skip": ("skipped", "no CUDA"),
            "test/test_a.py::test_function": ("xfailed", "known"),
            "test/test_a.py::Outer::Inner::test_nested": ("passed", ""),
            f"{a}test_param[a::b]": ("passed", ""),
            f"{a}test_crash": ("crashed", "exit code -6 (SIGIOT)"),
            f"{a}test_missing": ("not_run", ""),  # the line of its run is torn
        }
        durations: dict[str, int] = {}
        found = test.outcomes(reports, list(sent), durations, notes=notes_of(reports))
        self.assertEqual(found, sent)
        expected = {
            nid: 15
            for nid, (state, _) in sent.items()
            if state in ("passed", "skipped")
        }
        self.assertEqual(durations, expected)
        # Two processes, of which the later is no retry of the earlier: a skip in
        # it must not mask an earlier pass, failure, or flaky outcome
        multi = {
            "1/nccl.jsonl": "\n".join(
                [
                    run_line(f"{a}test_pass", "passed", at=10),
                    run_line(f"{a}test_fail", "failed", "nccl boom", at=11),
                    run_line(f"{a}test_flaky", "failed", "once", at=12),
                    run_line(f"{a}test_flaky", "passed", at=13, rerun=1),
                    run_line(f"{a}test_skip", "skipped", "nccl skip", at=14),
                ]
            ),
            "1/gloo.jsonl": "\n".join(
                [
                    run_line(f"{a}test_pass", "skipped", "nccl only", at=20),
                    run_line(f"{a}test_fail", "skipped", "nccl only", at=21),
                    run_line(f"{a}test_flaky", "skipped", "nccl only", at=22),
                    run_line(f"{a}test_skip", "skipped", "gloo skip", at=23),
                ]
            ),
        }
        four = [f"{a}test_pass", f"{a}test_fail", f"{a}test_flaky", f"{a}test_skip"]
        ended = {
            f"{a}test_pass": ("passed", ""),
            f"{a}test_fail": ("failed", "nccl boom"),
            f"{a}test_flaky": ("flaky", "once"),
            f"{a}test_skip": ("skipped", "gloo skip"),
        }
        self.assertEqual(test.outcomes(multi, four, notes=notes_of(multi)), ended)
        # A process that left no note does not say that it ran no test twice:
        # the run numbered 1 is not shown to retry the one that failed
        ended[f"{a}test_flaky"] = "failed", "once"
        self.assertEqual(test.outcomes(multi, four), ended)
        # Only the last piece of a report, which no newline ends, may be torn as
        # its process died: that is passed over, and so is an empty line. A line
        # that a newline ends is read, whatever it holds, and so is a last piece
        # that is no torn one
        x, whole = f"{a}test_pass", run_line(f"{a}test_pass", "passed")
        for text in (f"{whole}\n{whole[:-9]}", f"\n{whole}\n\n", f"{whole}\n"):
            found = test.outcomes({"1/0.jsonl": text}, [x])
            self.assertEqual(found[x][0], "passed", text)
        huge = json.dumps({**json.loads(whole), "outcome_summary": "@"})
        huge = huge.replace('"@"', "1" * 5000)
        unread = [f"{whole[:-9]}\n{whole}", f"{whole}\n \n", f"{whole}\n{huge}"]
        for text in (*unread, f"{huge}\n{whole}", f"{whole}\n7"):
            with self.assertRaises((ValueError, TypeError), msg=text[-40:]):
                test.outcomes({"1/0.jsonl": text}, [x])

    def test_multi_backend_timings(self) -> None:
        # In a file that run_test.py runs once on each backend, a test has a time
        # if it ran once on each backend that was to run it, and nowhere else
        name = "distributed/test_example"
        file = f"test/{name}.py"
        cases = ["pass", "skip", "fail", "retry", "overlap", "same", "extra", "large"]
        ids = {case: f"{file}::A::test_{case}" for case in cases}
        first = [
            run_line(nid, "skipped" if case == "skip" else "passed")
            for case, nid in ids.items()
        ]
        first.append(run_line(ids["same"], "passed", at=20))
        large = json.loads(run_line(ids["large"], "passed", at=20))
        large["ended_at"] = 20 + times.MAX_MS
        second = [
            run_line(ids["pass"], "skipped", at=20),
            run_line(ids["skip"], "skipped", at=20),
            run_line(ids["fail"], "failed", "boom", at=20),
            run_line(ids["retry"], "passed", at=20, rerun=1),
            run_line(ids["overlap"], "passed", at=10),
            run_line(ids["extra"], "passed", at=20),
            json.dumps(large),
        ]
        reports = {"1/nccl.jsonl": "\n".join(first), "1/gloo.jsonl": "\n".join(second)}
        notes = [
            {**note, "file": file, "backend": backend}
            for note, backend in zip(notes_of(reports), ("nccl", "gloo"))
        ]
        # A run in a report that no process noted is no backend's
        reports["1/other.jsonl"] = run_line(ids["extra"], "passed", at=40)
        sent, durations = list(ids.values()), {}
        test.outcomes(reports, sent, durations)
        self.assertEqual(durations, {})
        found = test.outcomes(reports, sent, durations, notes=notes)
        self.assertEqual(durations, {ids["pass"]: 30, ids["skip"]: 30})
        # The worst of a test's outcomes on its backends counts: a failure, and
        # that it did not run on one. The backends are those that the file's
        # processes noted, where each launch went well
        nowhere = "it did not run on the backend "
        ended = {case: found[nid] for case, nid in ids.items()}
        self.assertEqual(ended["fail"], ("failed", "boom"))
        self.assertEqual(ended["same"], ("not_run", f"{nowhere}gloo"))
        fine = ["pass", "retry", "overlap", "extra", "large"]
        self.assertEqual({ended[case][0] for case in fine}, {"passed"})
        self.assertEqual(ended["skip"][0], "skipped")
        # ... or those that run_test.py has for the file, as the container read
        # them where a launch went wrong: a backend whose turn never came has no
        # run of a test, which says what is known of its file, if anything is
        more = {"notes": notes, "backends": {name: ["nccl", "gloo", "mpi"]}}
        found = test.outcomes(reports, sent, durations, **more)
        self.assertEqual({state for state, _ in found.values()}, {"failed", "not_run"})
        self.assertEqual(found[ids["pass"]], ("not_run", f"{nowhere}mpi"))
        self.assertEqual(durations, {ids["pass"]: 30, ids["skip"]: 30})  # as before
        found = test.outcomes(reports, sent, why={file: "stopped"}, **more)
        self.assertEqual(found[ids["pass"]], ("not_run", "stopped"))
        # ... but for a backend whose process says that it has no such test
        lacking = [notes[0], {**notes[1], "missing": [ids["same"]]}]
        found = test.outcomes(reports, sent, notes=lacking)
        self.assertEqual(found[ids["same"]][0], "not_run")  # the notes alone: no
        lacks = {file: {"gloo": [ids["same"]]}}
        found = test.outcomes(reports, sent, notes=notes, lacks=lacks)
        self.assertEqual(found[ids["same"]][0], "passed")
        # run_test.py says once for each turn of a file that it executes its
        # command. Three times here, and two backends left a note: a turn never
        # got to pytest. Each test of the file did not run on one of its
        # backends then, however the launch ended, and none has a time
        said = "it did not run on one of the file's backends"
        silent, timed = ("not_run", f"{test.SILENT}: {said}"), {}
        given = {"notes": notes, "launches": [how_ended(turns={name: 3})]}
        found = test.outcomes(reports, sent, timed, **given)
        self.assertEqual((found[ids["pass"]], timed), (silent, {}))
        self.assertEqual(found[ids["fail"]], ("failed", "boom"))
        found = test.outcomes(reports, sent, why={file: "stopped"}, **given)
        self.assertEqual(found[ids["pass"]], ("not_run", "stopped"))
        # ... not where as many backends left a note: the ranks of mpi are one turn
        ranks = [*notes, {**notes[1], "report": "/reports/1/rank.jsonl"}]
        given = {"notes": ranks, "launches": [how_ended(turns={name: 2})]}
        found = test.outcomes(reports, sent, timed, **given)
        self.assertEqual(found[ids["pass"]][0], "passed")
        self.assertEqual(timed, {ids["pass"]: 30, ids["skip"]: 30})
        # A file that has no backends and whose one turn left no note says so
        gone = test.outcomes({}, [ids["pass"]], launches=[how_ended(turns={name: 1})])
        self.assertEqual(gone[ids["pass"]], ("not_run", test.SILENT))
        # What was read of the file's backends counts together with what its
        # processes noted: a backend that the word on the file leaves out, and
        # that ran the test, is a turn. One whose process says that no test has
        # the name is none: unless a process of it ran the test, or has it
        only, lacks = ids["pass"], {**notes[1], "missing": [ids["pass"]]}
        one = {"1/nccl.jsonl": run_line(only, "passed")}
        given = {"notes": [notes[0], lacks], "backends": {name: ["gloo"]}}
        given["lacks"] = {file: {"gloo": [only]}}
        self.assertEqual(test.outcomes(one, [only], **given)[only][0], "passed")
        both = {**one, "1/gloo.jsonl": run_line(only, "passed", at=20)}
        timed = {}
        found = test.outcomes(both, [only], timed, **given)
        self.assertEqual((found[only][0], timed), ("passed", {only: 30}))
        later = {**notes[1], "report": "/reports/1/later.jsonl", "missing": []}
        given |= {"notes": [notes[0], lacks, later], "lacks": {}}
        found = test.outcomes(one, [only], **given)
        self.assertEqual(found[only], ("not_run", f"{nowhere}gloo"))
        # More than one command is a turn for each backend, by run_test.py's own
        # word. Where fewer left a note, and none names a backend, the report
        # that was left does not show that the test ran on the others: so it is
        # without any note. A failure there stays one, and one command without
        # a note is as it was
        bare = [{**notes[0], "backend": ""}]
        thrice = [how_ended(turns={name: 3})]
        for left in (bare, []):
            timed = {}
            found = test.outcomes(one, [only], timed, notes=left, launches=thrice)
            self.assertEqual((found[only], timed), (silent, {}), left)
        boom = {"1/nccl.jsonl": run_line(only, "failed", "boom")}
        found = test.outcomes(boom, [only], notes=bare, launches=thrice)
        self.assertEqual(found[only], ("failed", "boom"))
        found = test.outcomes(one, [only], launches=[how_ended(turns={name: 1})])
        self.assertEqual(found[only][0], "passed")
        # Where the container could not read the file's backends, no test of it
        # keeps a time: a launch that failed may have stopped before a turn
        for read, times_kept in (({}, 2), ({name: None}, 0), ({"other": None}, 2)):
            timed = {}
            found = test.outcomes(reports, sent, timed, notes=notes, backends=read)
            state = found[ids["pass"]][0]
            self.assertEqual((state, len(timed)), ("passed", times_kept), read)
        # A file that hands each test to a process of its own, on each backend:
        # one process on each that passes is one run on each, and their times
        # add up. A second process of a backend that was handed it is not
        handed = [{**note, "target": only} for note in notes]
        timed = {}
        found = test.outcomes(both, [only], timed, notes=handed)
        self.assertEqual((found[only][0], timed), ("passed", {only: 30}))
        again = {**handed[1], "report": "/reports/1/again.jsonl"}
        timed = {}
        test.outcomes(both, [only], timed, notes=[*handed, again])
        self.assertEqual(timed, {})
        # A test that a listing found is to run on the backends whose listing has
        # it: a listing that has it where it did not run fails the run
        lists = {name: {"nccl": sent, "gloo": [ids["pass"]], "mpi": [ids["skip"]]}}
        found = test.outcomes(reports, sent, durations := {}, notes=notes, lists=lists)
        self.assertEqual(found[ids["skip"]], ("not_run", f"{nowhere}mpi"))
        # ... and a run on a backend whose listing lacks the test is no failure,
        # but the test did not run once where it was to, and no more
        self.assertEqual(found[ids["overlap"]][0], "passed")
        self.assertEqual(durations, {ids["pass"]: 30})
        # A run that is none of its backends' counts if it failed, and only then
        stray = {"1/other.jsonl": run_line(ids["pass"], "failed", "elsewhere", at=40)}
        found = test.outcomes({**reports, **stray}, sent, notes=notes)
        self.assertEqual(found[ids["pass"]], ("failed", "elsewhere"))
        found = test.outcomes({"1/other.jsonl": first[0]}, sent, notes=notes)
        self.assertEqual(found[ids["pass"]], ("not_run", f"{nowhere}nccl"))
        # Flaky on one backend and passed on another is flaky
        twice = [run_line(ids["pass"], "failed", "once", at=40)]
        twice.append(run_line(ids["pass"], "passed", at=60, rerun=1))
        both = {"1/nccl.jsonl": first[0], "1/gloo.jsonl": "\n".join(twice)}
        found = test.outcomes(both, [ids["pass"]], notes=notes)
        self.assertEqual(found, {ids["pass"]: ("flaky", "once")})
        # ... and it did not run, where a third backend was to run it too
        found = test.outcomes(both, [ids["pass"]], **more)
        self.assertEqual(found, {ids["pass"]: ("not_run", f"{nowhere}mpi")})

    def test_retries(self) -> None:
        # Only a retry that is shown to be one undoes a failure
        x, y = "test/test_a.py::A::test_x", "test/test_a.py::A::test_y"
        beside: list[str] = []  # how y ended, where x last did

        def ended(*processes: Any, **more: Any) -> tuple[str, bool]:
            """How x ended, and whether it has a time: from the runs that each
            process wrote, with what its note says beyond the usual."""
            wrote = enumerate(lines for _, lines in processes)
            reports = {f"1/{n}.jsonl": "\n".join(lines) for n, lines in wrote}
            usual = notes_of(reports, file="test/test_a.py")
            noted = [(note, said) for note, (said, _) in zip(usual, processes)]
            notes = [{**note, **said} for note, said in noted if said is not None]
            notes = [{k: v for k, v in note.items() if v is not None} for note in notes]
            durations: dict[str, int] = {}
            found = test.outcomes(reports, [x, y], durations, notes=notes, **more)
            beside[:] = [found[y][0]]
            return found[x][0], x in durations

        failed, passed = run_line(x, "failed", "boom"), run_line(x, "passed", at=20)
        numbered = run_line(x, "passed", at=20, rerun=1)
        # A run numbered above 0, in a process that runs no test twice: not one
        # numbered 0, not one in a process that repeats tests, and not a skip.
        # The note says of the process that it repeats a test, not of which: a
        # test that such a process has once, beside the copies of another, and
        # that fails and passes its rerun, reads as one that failed
        self.assertEqual(ended(({}, [failed, numbered])), ("flaky", False))
        self.assertEqual(ended(({}, [failed, passed])), ("failed", False))
        twice = {"repeats": True}
        self.assertEqual(ended((twice, [failed, numbered])), ("failed", False))
        skipped = run_line(x, "skipped", at=20, rerun=1)
        self.assertEqual(ended(({}, [failed, skipped])), ("failed", False))
        # The copies that pytest-flakefinder makes of a test are runs of their
        # own: where all pass it passed, and it did not run once
        copies = [run_line(x, "passed", at=20 * n, rerun=n) for n in range(3)]
        self.assertEqual(ended((twice, copies)), ("passed", False))
        # ... nor has one run in such a process a time: a copy may have been in
        # flight as the shard was cut. Nor one in a process whose session did
        # not end, or whose note does not say whether it ran a test twice
        self.assertEqual(ended((twice, copies[:1])), ("passed", False))
        self.assertEqual(ended(({}, copies[:1])), ("passed", True))
        for unsaid in ("status", "repeats"):
            self.assertEqual(ended(({unsaid: None}, copies[:1])), ("passed", False))
        # A later process undoes a failure only where it is shown to retry that
        # very attempt. Where the launch does not run each test of the file in a
        # process of its own, run_test.py may run a test again: the note says
        # that it started the process for one test, the process had that test
        # alone, and the failure is the last run in the report of an earlier
        # process of the file. So it is where ramjet hands each process the test
        again, handed = {"retry": True, "count": 1, "first": x}, {"target": x}
        first, for_y = ({}, [failed]), {**again, "first": y}
        later = run_line(x, "passed", at=60)
        self.assertEqual(ended(first, (again, [passed])), ("flaky", False))
        shortcut = (handed, [failed]), ({**handed, **again}, [passed])
        self.assertEqual(ended(*shortcut), ("flaky", False))
        thrice = first, (again, [failed]), (again, [later])
        self.assertEqual(ended(*thrice), ("flaky", False))
        # Not a process that says so of another test, or of more than one, nor
        # one that was only handed the test: those are runs of their own
        for other in ({}, for_y, {**again, "count": 2}, {"target": y}, handed):
            found = ended(first, (other, [passed]))
            self.assertEqual(found, ("failed", False), other)
        self.assertEqual(ended(first, (again, [skipped])), ("failed", False))
        # ... nor where the earlier process went on after the failure: its last
        # run is what run_test.py runs again
        went_on = {}, [failed, run_line(y, "passed", at=10)]
        self.assertEqual(ended(went_on, (again, [passed])), ("failed", False))
        # ... nor where the earlier process says the same of itself and retries
        # nothing: with a --rs of your own each process says so, as each rank of
        # an MPI turn does then, and run_test.py starts none again
        ranks = (again, [failed]), (again, [passed])
        self.assertEqual(ended(*ranks), ("failed", False))
        # ... nor a process of another launch
        apart = {"1/0.jsonl": failed, "2/1.jsonl": passed}
        noted = notes_of(apart, file="test/test_a.py")
        noted[1] |= again
        self.assertEqual(test.outcomes(apart, [x], notes=noted)[x][0], "failed")
        # Where the launch runs each test of the file in a process of its own, as
        # its command says, only common_utils runs a command again: once, as
        # soon as it failed. A process retries the one that started just before
        # it if both were handed the test, the earlier one did not end well, or
        # did not say how it ended, and the file's log says that a command ran
        # again
        each = {"launches": [how_ended(subproc=["test_a"])]}
        logged = {**each, "retried": ["test_a"]}
        bad, died = {**handed, "status": 1}, {**handed, "status": None}
        # ... after the session that lists the file's tests, which is handed
        # none and has no report: here it found one test, and none twice
        lister = {"report": None, "count": 1, "first": x}, []
        for failing in (bad, died):
            found = ended(lister, (failing, [failed]), (handed, [passed]), **logged)
            self.assertEqual(found, ("flaky", False), failing)
        # Not without that word of the log, which a log that could not be read
        # does not have. And a file that starts such processes in a way of its
        # own has run_test.py's rule: a second handoff is a run of its own
        unread = {**each, "unread_logs": ["test_a"]}
        other_log = {**each, "retried": ["test_b"]}
        for more in (each, other_log, unread, {"retried": ["test_a"]}):
            found = ended(lister, (bad, [failed]), (handed, [passed]), **more)
            self.assertEqual(found, ("failed", False), more)
        # Two commands for one test, as a target of your own beside the file's
        # makes them, are runs of their own. A test that is expected to fail
        # and passes fails no session: the first ended well, and whatever the
        # log says, or can't say, the second undoes nothing
        xpassed, xfailed = run_line(x, "xpassed"), run_line(x, "xfailed", at=20)
        two = lister, (handed, [xpassed]), (handed, [xfailed])
        for more in (logged, unread, each):
            self.assertEqual(ended(*two, **more), ("xpassed", False), more)
        # ... with another test's command beside them that did run again, as
        # the log says: that one is flaky
        y_bad = {"target": y, "status": 1}, [run_line(y, "failed", at=40)]
        y_good = {"target": y}, [run_line(y, "passed", at=60)]
        self.assertEqual(ended(*two, y_bad, y_good, **logged), ("xpassed", False))
        self.assertEqual(beside, ["flaky"])
        # A command that failed, and failed again as it ran again, before a
        # second command that passes: the third process retries no retry
        spent = lister, (bad, [failed]), (bad, [failed]), (handed, [later])
        self.assertEqual(ended(*spent, **logged), ("failed", False))
        # ... and with another test's process between two, the second did not
        # start just after the first
        split = lister, (bad, [failed]), ({"target": y}, []), (handed, [later])
        self.assertEqual(ended(*split, **logged), ("failed", False))
        # ... nor does a process retry one that was handed another test, though
        # that one failed this test
        stray = lister, ({"target": y, "status": 1}, [failed]), (handed, [later])
        self.assertEqual(ended(*stray, **logged), ("failed", False))
        # That run_test.py started a process to run a test again counts for
        # nothing there: with a --rs of your own each process says so
        rs = {**handed, **again}
        for more in (logged, each):
            found = ended(lister, (rs, [xpassed]), (rs, [xfailed]), **more)
            self.assertEqual(found, ("xpassed", False), more)
        found = ended(lister, (bad, [failed]), (rs, [passed]), **each)
        self.assertEqual(found, ("failed", False))
        # Which of them retry is told only with the count of the one session
        # that lists the file's tests. With no such session among the notes,
        # with two, as the ranks of an MPI turn or the pieces of a file leave
        # them, or with one that does not say how many tests it found, or
        # that it found none twice, no process retries another
        pair = (bad, [failed]), (handed, [passed])
        self.assertEqual(ended(*pair, **logged), ("failed", False))
        self.assertEqual(ended(lister, lister, *pair, **logged), ("failed", False))
        unsaid: list[dict[str, Any]] = [{"count": c} for c in (None, True, "1", 1.0)]
        for less in (*unsaid, {"repeats": None}, {"repeats": True}):
            found = ended(({**lister[0], **less}, []), *pair, **logged)
            self.assertEqual(found, ("failed", False), less)
        # ... nor where the pairs leave fewer processes than it counted tests.
        # Codex's case: it found y, and x twice. The first x fails, and the
        # process that common_utils starts for it again leaves no note: it is
        # skipped, or ends before pytest starts. The second command for x
        # passes. That pass retries nothing: by the count alone, by the word
        # that a test was found twice, and whatever a report has that no note
        # names. With two tests found the same notes are x's command and its
        # retry
        y_ok = {"target": y}, [run_line(y, "passed", at=5)]
        orphan = None, [run_line(x, "skipped", at=30)]
        for count, repeats, state in ((3, False, "failed"), (3, True, "failed")):
            found3 = {"report": None, "count": count, "first": y, "repeats": repeats}
            for left in ((), (orphan,)):
                found = ended((found3, []), y_ok, pair[0], *left, pair[1], **logged)
                self.assertEqual(found, (state, False), (count, repeats, left))
        found2 = {"report": None, "count": 2, "first": y}
        self.assertEqual(ended((found2, []), y_ok, *pair, **logged), ("flaky", False))
        named_twice = {**found2, "repeats": True}, []
        self.assertEqual(ended(named_twice, y_ok, *pair, **logged), ("failed", False))
        # ... and so beside a command of y that did run again: where a test
        # was found twice, a flaky test of the file reads as one that failed
        found4 = {"report": None, "count": 3, "first": y, "repeats": True}, []
        found = ended(found4, y_bad, y_good, *pair, **logged)
        self.assertEqual((found, beside), (("failed", False), ["failed"]))
        # Where ramjet hands the launch its one test, the session that lists is
        # handed none all the same: common_utils keeps that word to itself. So
        # a process that was handed the test is no such session, though it is
        # the first, names no report and says that it found one test
        listing = {**handed, "report": None, "count": 1, "first": x}, []
        self.assertEqual(ended(listing, *pair, **logged), ("failed", False))
        # A failure in a process that ran a test twice is no later run's to
        # undo. The copies of pytest-flakefinder: the first fails and passes
        # pytest's rerun, the second fails each of its runs, and the processes
        # that run_test.py then starts to run the test again, and to go on, pass
        later = run_line(x, "passed", at=60)
        copied = [failed, numbered, run_line(x, "failed", "copy", at=40, rerun=2)]
        on = {}, [run_line(y, "passed")]
        for runs in (copied, copied[:2]):
            found = ended((twice, runs), (again, [later]), on)
            self.assertEqual(found, ("failed", False), runs)
        # ... nor a later command's, in a file that runs each test in a process
        # of its own and has two commands for the test: the first has a copy
        # that failed and passed pytest's rerun, and exits 0
        child = {**handed, **twice}
        for more in ({}, logged):
            for status in (0, 1):  # ... nor its own retry's, where it ended badly
                copies_of = {**child, "status": status}, copied[:2]
                found = ended(lister, copies_of, (child, [later]), **more)
                self.assertEqual(found, ("failed", False), more)
        # ... nor where the process did not get to say whether it ran a test
        # twice, or left no note at all: torchci numbers the runs of copies too
        unsaid = {"repeats": None}, [failed, numbered]
        self.assertEqual(ended(unsaid, (again, [later])), ("failed", False))
        runs = {"1/0.jsonl": "\n".join([failed, numbered]), "1/1.jsonl": later}
        retry = notes_of(["1/1.jsonl"], file="test/test_a.py", **again)
        self.assertEqual(test.outcomes(runs, [x], notes=retry)[x][0], "failed")
        # A last failure stands, and of runs that retry nothing the worst counts
        once, late = [run_line(x, "passed")], run_line(x, "failed", "late", at=20)
        self.assertEqual(ended(first, (again, [late])), ("failed", False))
        self.assertEqual(ended(({}, once), ({}, [late])), ("failed", False))
        third = run_line(x, "passed", at=40)
        healed = ended(({}, once), ({}, [late]), (again, [third]))
        self.assertEqual(healed, ("flaky", False))
        # A test ran once if it has one run, numbered 0, in a process that left a
        # note and that was not started to run a test again: and if no such
        # process was started for it, or for a test of its file that is not named
        self.assertEqual(ended(({}, once)), ("passed", True))
        self.assertEqual(ended(({}, once), ({}, [third])), ("passed", False))
        self.assertEqual(ended((again, once)), ("passed", False))
        self.assertEqual(ended(({}, once), (again, [])), ("passed", False))
        self.assertEqual(ended(({}, once), ({"retry": True}, [])), ("passed", False))
        elsewhere = {"retry": True, "file": "test/test_b.py"}
        self.assertEqual(ended(({}, once), (elsewhere, [])), ("passed", True))
        self.assertEqual(ended(({}, once), (for_y, [])), ("passed", True))
        durations: dict[str, int] = {}
        test.outcomes({"1/0.jsonl": once[0]}, [x], durations)
        self.assertEqual(durations, {})
        # A test that passed beside one that was interrupted, and that passed in
        # the process that ran it again: the first ran once, the other did not
        lines = [run_line(y, "passed"), run_line(x, "crashed", "exit code -9", at=20)]
        reports = {"1/0.jsonl": "\n".join(lines), "1/1.jsonl": third}
        notes = [{**note, **more} for note, more in zip(notes_of(reports), ({}, again))]
        found = test.outcomes(reports, [x, y], durations, notes=notes)
        ended_as = found[x][0], found[y][0], durations
        self.assertEqual(ended_as, ("flaky", "passed", {y: 15}))
        # In a file that runs each test in a process of its own: if one process
        # was handed it, and the file's log has no command that ran again
        self.assertEqual(ended((handed, once)), ("passed", True))
        self.assertEqual(ended((handed, once), (handed, [])), ("passed", False))
        self.assertEqual(ended((handed, once), retried=["test_a"]), ("passed", False))
        self.assertEqual(ended((handed, once), retried=["test_b"]), ("passed", True))
        # ... nor a log that could not be read, which can't say that none did
        found = ended((handed, once), unread_logs=["test_a"])
        self.assertEqual(found, ("passed", False))
        # What is known of a file whose tests have no run says so
        found = test.outcomes({}, [x], why={"test/test_a.py": "out of time"})
        self.assertEqual(found, {x: ("not_run", "out of time")})

    def test_shard_errors(self) -> None:
        # A launch of run_test.py that did not exit 0 fails the run: through a
        # test that failed, or through a shard error
        a, good = "test/test_a.py::A::test_", "test/test_a.py::A::test_good"
        fail, other = f"{a}fail", "test/test_b.py::B::test_b"
        both = [run_line(fail, "failed", "boom"), run_line(good, "passed", at=20)]
        tests = {"test_a": [fail, good], "test_b": [other]}
        kept: list[Any] = []  # of each call: the outcomes, and the times

        def errors(
            how: Any,
            lines: Any = both,
            per: Any = (),
            again: Any = (),
            b: str = "passed",
            **said: Any,
        ) -> Any:
            """The errors of a shard with these launches: of test_a's process, the
            lines of its report and what its note says beyond the usual. Or of
            each of its processes: with what the note of each says, in per. again
            has the files whose log says that the command of a test ran again,
            and b how the test of test_b ended."""
            wrote = lines if isinstance(lines[0], list) else [lines]
            reports = {f"1/a{n}.jsonl": "\n".join(one) for n, one in enumerate(wrote)}
            reports["1/b.jsonl"] = run_line(other, b)
            in_a = {"file": "test/test_a.py", "status": 1, **said}
            *plain_notes, in_b = notes_of(reports)
            each = zip(plain_notes, [*per, *[{}] * len(plain_notes)])
            notes = [{**note, **in_a, **more} for note, more in each]
            notes = [{k: v for k, v in note.items() if v is not None} for note in notes]
            notes.append({**in_b, "file": "test/test_b.py"})
            launches = [how] if isinstance(how, dict) else how
            ran = result(1, reports, launches=launches, notes=notes)
            shard = test.Shard(60.0, tests)
            seen: set[str] = set()
            more = {"notes": notes, "seen": seen, "launches": launches}
            more["retried"] = again
            kept.append(({}, {}))
            found = test.outcomes(reports, shard.nodeids(), kept[-1][1], **more)
            kept[-1][0].update({nodeid: state for nodeid, (state, _) in found.items()})
            wrong = test.shard_errors(ran, shard, found, seen, "its log")
            self.assertEqual({error["log"] for error in wrong} - {"its log"}, set())
            return [(e["reason"], e["file"], e["message"]) for e in wrong]

        self.assertEqual(errors(how_ended()), [])
        # A file that run_test.py said failed is explained in full by its tests:
        # one of them failed, each has a run, and the exit code that run_test.py
        # logged is the 1 of a pytest session that ended 1 with a failed run
        explained = how_ended(code=1, failed={"test_a": ""}, exits={"test_a": ["1"]})
        self.assertEqual(errors(explained), [])
        # ... not where run_test.py said more: a signal, or its own exception,
        # which may have no text
        for more, text in (
            (" Received signal: SIGSEGV", "Received signal: SIGSEGV"),
            (" [Errno 2] No such file", "[Errno 2] No such file"),
            (" ", "an exception without text"),
        ):
            said = errors({**explained, "failed": {"test_a": more}})
            word = f"test_a failed, and run_test.py said more: {text}"
            self.assertEqual(said, [("failed_file", "test_a", word)])
        # ... nor in a file that runs each test in a process of its own, whatever
        # its tests say: one whose processes were handed a test each, beside the
        # one that lists them. A file whose every process was handed the same
        # test is not that: so it is with the one test that ramjet hands pytest
        alone = "it runs each test in a process of its own, which can't be told apart"
        apart = [f"test_a failed, and {alone}"]
        lister, child = {"status": 0, "count": 2}, {"target": fail}
        why = [m for _, _, m in errors(explained, [[], both], [lister, child])]
        self.assertEqual(why, apart)
        self.assertEqual(errors(explained, target=fail), [])
        # In such a file: a test that fails and then passes, beside one whose
        # two processes end before pytest starts, is flaky, and the other did
        # not run. One that fails in each of its processes failed. One that
        # fails and passes in a second process, which then dies, is flaky, and
        # neither has a time: the file is an error in each of these
        early = {"target": good, "status": None}
        again = [run_line(fail, "failed", at=20)], [run_line(fail, "passed", at=20)]
        of_good = [run_line(good, "failed", at=40)], [run_line(good, "passed", at=60)]
        twice = [{"target": good}] * 2
        cases = [
            ([[], both[:1], again[1], [], []], [early] * 2, "flaky", "not_run"),
            ([[], both[:1], again[0], [], []], [early] * 2, "failed", "not_run"),
            ([[], both[:1], again[0], *of_good], twice, "failed", "flaky"),
        ]
        singly = {**explained, "subproc": ["test_a"]}  # as its command says
        for lines, others, first, second in cases:
            per = [lister, child, child, *others]
            found = errors(singly, lines, per, again=["test_a"])
            why = [message for _, _, message in found]
            states, timed = kept[-1]
            self.assertEqual((why, timed.keys() & {fail, good}), (apart, set()), lines)
            self.assertEqual((states[fail], states[good]), (first, second), lines)
        # ... nor has a test of it a time where no command ran again: one test
        # fails in its process, and the other passes in its own. In a launch
        # that says nothing of the file, the one that passed has its time
        per = [lister, child, {"target": good, "status": 0}]
        found = errors(explained, [[], both[:1], both[1:]], per)
        self.assertEqual([message for _, _, message in found], apart)
        self.assertEqual(kept[-1][1].keys() & {fail, good}, set())
        self.assertEqual(errors(how_ended(), [[], both[1:]], per[::2], status=0), [])
        self.assertEqual(kept[-1][1].keys() & {fail, good}, {good})
        # A file is known to run each test so where the launch says that its
        # command does: though the process that lists its tests left no note
        why = [m for _, _, m in errors(singly)]
        self.assertEqual(why, apart)
        self.assertEqual(errors({**explained, "subproc": ["test_b"]}), [])
        # ... nor where no test of it failed, or one has no run
        passing = [run_line(fail, "passed"), both[1]]
        why = [message for _, _, message in errors(explained, passing)]
        self.assertEqual(why, ["test_a failed, and no test of it failed"])
        why = [message for _, _, message in errors(explained, both[:1])]
        self.assertEqual(why, ["test_a failed, and 1 of its tests have no run"])
        # ... nor where a process of it did not end its session, or raised after
        why = [message for _, _, message in errors(explained, status=None)]
        early = "a process of it ended before its pytest session did"
        self.assertEqual(why, [f"test_a failed, and {early}"])
        why = [message for _, _, message in errors(explained, raised=["KeyError"])]
        late = "a process of it raised KeyError after its pytest session"
        self.assertEqual(why, [f"test_a failed, and {late}"])
        # ... nor where an exit code that run_test.py logged is not the 1 of a
        # session of its own: a signal, another code, a 1 more than the sessions
        # that failed a test, or what common_utils logs of a command. The 0 of a
        # retry that passed is none
        nobody = "exited with 1, and no session of its own failed a test"
        rerun = "1, retrying (retries left=1)"
        unread = "an exit code that was logged for it can't be read: "
        for codes, word in (
            (["-9 (SIGKILL)"], "a process of it exited with -9 (SIGKILL)"),
            (["1", "2"], "a process of it exited with 2"),
            (["1", "1"], f"a process of it {nobody}"),
            (["1", "0"], None),
            # What follows the words is not always a code: a test may print
            # them, with a digit that int() can't take, or with more. None of
            # this raises, and none is read as a code
            ([rerun], unread + repr(rerun)),
            (["1", "\u00b2"], unread + repr("\u00b2")),
            (["1", "7 of 9"], unread + repr("7 of 9")),
            (["1", "-9 SIGKILL"], unread + repr("-9 SIGKILL")),
            (["1", ""], unread + "''"),
            # A code is a number and no more, or that with a blank and a
            # signal's name in brackets: not with a blank that nothing follows
            (["1", "0 "], unread + repr("0 ")),
            (["1", " 0"], unread + repr(" 0")),
            (["1", "+1"], unread + repr("+1")),
            (["1", "1 ("], unread + repr("1 (")),
            (["1", "-9 ()"], unread + repr("-9 ()")),
            (["1", "-9 (sigkill)"], unread + repr("-9 (sigkill)")),
            (["1", "-9 (SIGKILL) x"], unread + repr("-9 (SIGKILL) x")),
            (["1", "-0"], "a process of it exited with -0"),
            (["1", "9" * 5000], "a process of it exited with " + "9" * 5000),
            # A test that prints the words with a code: a 7 leaves the file
            # unexplained beside its failure, a 0 changes nothing, and a 1 is
            # one more than the sessions that failed a test
            (["1", "7"], "a process of it exited with 7"),
            (["0", "1", "0"], None),
            (["1", "1"], f"a process of it {nobody}"),
        ):
            why = [m for _, _, m in errors({**explained, "exits": {"test_a": codes}})]
            expected = [f"test_a failed, and {word}"] if word else []
            self.assertEqual(why, expected, codes)
        # A test that fails in each process that run_test.py starts for it has a
        # session for each exit
        thrice = [both, *([run_line(fail, "failed", at=at)] for at in (40, 60))]
        three = {**explained, "exits": {"test_a": ["1", "1", "1"]}}
        self.assertEqual(errors(three, thrice), [])
        four = {**explained, "exits": {"test_a": ["1"] * 4}}
        self.assertEqual(len(errors(four, thrice)), 1)
        # ... and a session that did not end 1 answers for none, nor does one
        # that has no failed run
        self.assertEqual(len(errors(three, thrice, [{}, {}, {"status": 2}])), 1)
        two_exits = {**explained, "exits": {"test_a": ["1", "1"]}}
        self.assertEqual(len(errors(two_exits, [both[:1], both[1:]])), 1)
        # A launch that was ended, or that exited with a code of its own, or with
        # 1 and no file that failed, is an error whatever its tests say. One
        # that ramjet ended as nothing moved is none if the test that was in
        # flight is named, and failed or timed out in the shard: that test is
        # the failure
        idle = "nothing moved for 10min in "
        stalled = how_ended("stalled", None, file="test_a")
        had = {**stalled, "test": good}
        wrong = [
            (how_ended("gave_up", None), None, "ended at the shard's limit of 30min"),
            (stalled, "test_a", f"{idle}test_a"),
            ({**stalled, "file": None}, None, f"{idle}run_test.py, before a file ran"),
            (had, "test_a", f"{idle}{good}"),
            (how_ended(code=124), None, "run_test.py exited with 124"),
            (how_ended(code=-9), None, "run_test.py exited with -9"),
            (how_ended(code=1), None, "run_test.py exited with 1, and named no file"),
        ]
        passed = {**had, "recorded": "passed"}
        wrong.append((passed, "test_a", f"{idle}{good}, which is recorded as passed"))
        # ... whatever the report has of that run: the record may be another's
        ghost = {**had, "recorded": "failed"}
        wrong.append((ghost, "test_a", f"{idle}{good}, which is recorded as failed"))
        for how, file, word in wrong:
            self.assertEqual(errors(how), [(how["end"], file, word)])
        named = {**stalled, "test": fail}
        for recorded in ("timed_out", "failed", "crashed"):
            self.assertEqual(errors({**named, "recorded": recorded}), [])
        # ... and the record that was read back for that very run says so too.
        # One that passed while ramjet ended its process, or none: the failure
        # is another run's, as one on another backend is, and excuses nothing
        for recorded, has in ((None, ""), ("passed", ", which is recorded as passed")):
            said = errors({**named, "recorded": recorded})
            self.assertEqual(said, [("stalled", "test_a", f"{idle}{fail}{has}")])
        # A record that a later run undid excuses nothing: the test failed, and
        # passed pytest's rerun while ramjet ended its process. It is flaky,
        # and the launch stays an error
        quick = [both[0], run_line(fail, "passed", at=20, rerun=1), both[1]]
        late = {**stalled, "test": fail, "recorded": "failed"}
        word = f"{idle}{fail}, which is recorded as failed"
        self.assertEqual(errors(late, quick), [("stalled", "test_a", word)])
        self.assertEqual(kept[-1][0][fail], "flaky")
        # A launch that only missed its target is none: the one after it stands
        # in its place. A failure in one file explains nothing of another, and
        # a file that failed is judged however its launch ended
        missed = how_ended("missed", 1, failed={"test_a": ""})
        self.assertEqual(errors([missed, how_ended()], passing), [])
        two = {**explained, "failed": {"test_a": "", "test_b": ""}}
        unexplained = "test_b failed, and no test of it failed"
        self.assertEqual(errors(two), [("failed_file", "test_b", unexplained)])
        # A file is judged by its processes of the launch that it failed in: not
        # by one of an earlier launch, which ramjet ended with a test that hung
        hung = run_line(good, "timed_out", "timed out after 10min")
        told = {"1/a.jsonl": hung, "2/a.jsonl": both[0]}
        notes = notes_of(told, file="test/test_a.py", status=1)
        del notes[0]["status"]
        more = {"file": "test_a", "test": good, "recorded": "timed_out"}
        launches = [how_ended("stalled", None, **more), explained]
        ran = result(1, told, launches=launches, notes=notes)
        shard = test.Shard(60.0, {"test_a": [fail, good]})
        found = test.outcomes(told, shard.nodeids(), notes=notes)
        self.assertEqual(test.shard_errors(ran, shard, found, set(found), ""), [])
        # One file fails, and run_test.py is ended during the next: the launch
        # is the error. One fails, and the handler of the next raises: that one
        # is. One whose handler raises though its tests pass, before a file
        # that stalls in a test that is recorded as timed out: the first is
        killed = {**explained, "code": -9}
        said = "run_test.py exited with -9"
        self.assertEqual(errors(killed), [("exited", None, said)])
        raised = {**explained, "failed": {"test_a": "", "test_b": " boom"}}
        said = "test_b failed, and run_test.py said more: boom"
        self.assertEqual(errors(raised), [("failed_file", "test_b", said)])
        timed_out = {"file": "test_b", "test": other, "recorded": "timed_out"}
        late = how_ended("stalled", None, failed={"test_a": " boom"}, **timed_out)
        said = "test_a failed, and run_test.py said more: boom"
        found = errors(late, passing, b="timed_out")
        self.assertEqual(found, [("failed_file", "test_a", said)])
        # A test that fails twice and passes in the third process, before a
        # process that ends as it starts: flaky, and the file is an error
        retry = {"retry": True, "count": 1, "first": fail}
        healed = [both[::-1], *again, []]
        why = errors(explained, healed, [{}, retry, retry, {**retry, "status": None}])
        self.assertEqual(kept[-1][0][fail], "flaky")
        none_failed = "test_a failed, and no test of it failed"
        self.assertEqual([message for _, _, message in why], [none_failed])
        # One that fails and passes in the process that run_test.py starts to
        # run it again, in a file that passes: flaky, and nothing is wrong
        fine = how_ended(exits={"test_a": ["1", "0"]})
        per = [{}, {**retry, "status": 0}, {"status": 0}]
        self.assertEqual(errors(fine, [both[:1], again[1], both[1:]], per), [])
        states, timed = kept[-1]
        self.assertEqual((states[fail], states[good]), ("flaky", "passed"))
        self.assertEqual(timed.keys(), {good, other})
        ended = {**stalled, "file": "test_b", "failed": {"test_b": ""}}
        reasons = [(reason, file) for reason, file, _ in errors(ended)]
        self.assertEqual(reasons, [("stalled", "test_b"), ("failed_file", "test_b")])
        # What is known of a file whose tests have no run: that it was ended as
        # nothing moved, that the shard was out of time, or that a process of
        # it ended early. The limit of a test and that of a shard are two
        unsaid = [{"launch": 1, "file": "test/test_c.py"}]
        ran = result(1, launches=[stalled, how_ended("gave_up", None)], notes=unsaid)
        why = test.unrun(ran, ["test_a", "test_b"])
        still = "its file was ended after 10min in which nothing moved"
        out = "its shard was ended at its limit of 30min"
        self.assertEqual(why, {"test/test_a.py": still, "test/test_b.py": out})
        why = test.unrun(result(1, notes=unsaid), ["test_b", "test_c"])
        early = "a process of its file ended before its tests were done"
        self.assertEqual(why, {"test/test_c.py": early})

    def test_ambiguous_timings(self) -> None:
        a = "test/test_a.py::Outer::Inner::test_something"
        b = a.replace("Outer", "Other")
        c = "test/test_a.py::test_unique"
        # The report of the process that ran one of the two, and that of another
        reports = {"1/a.jsonl": run_line(a, "passed")}
        reports["1/c.jsonl"] = run_line(c, "passed")
        durations: dict[str, int] = {}
        verdicts = test.outcomes(reports, [a, b, c], durations, notes=notes_of(reports))
        self.assertEqual(durations, {c: 15})
        # Two tests that torchci gives one name, sent together as tests that are
        # named in full are: a run is neither's, and each says which test it
        # can't be told from
        alike = "torchci's records cannot tell it from "
        neither = {a: ("not_run", alike + json.dumps(b))}
        neither |= {b: ("not_run", alike + json.dumps(a)), c: ("passed", "")}
        self.assertEqual(verdicts, neither)
        # ... unless the process that wrote the report had one of them alone, as
        # its note says: the run is that one's then
        note = {"launch": 1, "report": "/reports/a.jsonl", "count": 1, "first": a}
        elsewhere = {"launch": 1, "report": "/reports/b.jsonl", "count": 1}
        for said in (note, elsewhere):
            said |= {"repeats": False, "status": 0}
        for owner in (a, b):
            said = [elsewhere, {**note, "first": owner}]
            verdicts = test.outcomes(reports, [a, b, c], durations, notes=said)
            self.assertEqual(verdicts, {**neither, owner: ("passed", "")}, owner)
        self.assertEqual(durations, {c: 15})
        # Not a process that had more tests, or another, or that wrote another
        # report: nor one of two that say they wrote the same
        unsure = [{**note, "count": 2}, {**note, "first": c}, {"count": 1, "first": a}]
        unsure.append({**elsewhere, "first": a})
        for said in ([note, {**note, "first": b}], *([one] for one in unsure)):
            verdicts = test.outcomes(reports, [a, b, c], notes=said)
            self.assertEqual(verdicts, neither, said)
        # A test of a nested class, which torchci names by that class and not as
        # the name reads: named in full beside a name that reads so, a run under
        # it may be either's. It is the one's that its process had alone, and
        # else none's. The class may end at any "::" of the name: what follows
        # is the test's, with every "::" of its own
        for case in ("test_o", "test_at::kCPU", "test_at::kCPU[x::y]"):
            real = f"test/test_a.py::TestA::testOdd::{case}"
            typo = f"test/test_a.py::testOdd::{case}"
            # The report of the process that ran it, and that of another
            reports = {"1/a.jsonl": run_line(typo, "passed")}
            reports["1/b.jsonl"] = run_line(c, "passed")
            open_to = {real: ("not_run", alike + json.dumps(typo))}
            open_to |= {typo: ("not_run", alike + json.dumps(real))}
            open_to[c] = ("passed", "")
            sent, direct = [real, typo, c], {"collected": False}
            self.assertEqual(test.outcomes(reports, sent, **direct), open_to, case)
            both = [{**note, "count": 2}, {**elsewhere, "first": c}]
            durations = {}
            verdicts = test.outcomes(reports, sent, durations, notes=both, **direct)
            self.assertEqual((verdicts, durations), (open_to, {c: 15}), case)
            handed = [{**note, "first": real}, {**elsewhere, "first": c}]
            verdicts = test.outcomes(reports, sent, durations, notes=handed, **direct)
            self.assertEqual(verdicts, {**open_to, real: ("passed", "")}, case)
            self.assertEqual(durations, {c: 15})
            # ... and its own alone: sent without such a name, nothing changes
            verdicts = test.outcomes(reports, [real, c], notes=handed, **direct)
            self.assertEqual(verdicts, {real: ("not_run", ""), c: ("passed", "")})
        # A name that a listing found has the key that the listing saw, and is
        # read in no other way: a test with a "::" in its name keeps its run, and
        # so does the test whose name it ends in. Named in full, the second is
        # open to both
        made = "test/test_a.py::TestA::test_x::TestB::test_y"
        plain_one = "test/test_a.py::TestB::test_y"
        lines = [run_line(made, "passed"), run_line(plain_one, "passed", at=20)]
        reports = {"1/a.jsonl": "\n".join(lines)}
        listed = test.outcomes(reports, [made, plain_one], notes=notes_of(reports))
        self.assertEqual(listed, {made: ("passed", ""), plain_one: ("passed", "")})
        named = test.outcomes(reports, [made, plain_one], collected=False)
        withheld = "not_run", alike + json.dumps(made)
        self.assertEqual(named, {made: ("passed", ""), plain_one: withheld})

    @parametrize("problem", ["case", "shard", "retry", "restart", "clean"])
    def test_stress_execution(self, problem: str) -> None:
        meter = progress.Meter(None, Decimal(1))
        trial = stress.Trial(meter, times.History(), {})
        shards = []
        results = []
        for number, name in enumerate(stress.FILES, 1):
            node = f"test/{name}.py::test_case"
            trial.collected[name] = [node]
            shards.append(test.Shard(tests={name: [node]}))
            results.append(
                result(number, {f"1/{number}.jsonl": run_line(node, "passed")})
            )
        if problem == "case":
            results[0]["reports"].update(results[1]["reports"])
        elif problem == "shard":
            results.append(results[0])
        elif problem == "retry":
            retry = json.loads(run_line(shards[0].nodeids()[0], "xfailed"))
            results[0]["reports"] = {
                "1/1.jsonl": json.dumps({**retry, "rerun_number": 1})
            }

        def dispatch(workers, told, state, sampling, backends):
            if problem == "restart":
                state.report(1, "ta-lost", 1, {}, {})
                state.report(2, "ta-lost", 2, {}, {})
            state.report(1, "ta-1", 1, {}, {})
            state.report(1, "ta-1", 1, {}, {})
            state.back.extend(results)
            return results

        resources = run.Resources(None, 8, 32768)
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(test, "run", dispatch),
            self.assertLogs(test.log, "DEBUG") as logs,
        ):
            gaps: dict[str, Any] = {"not_collected": [], "excluded": []}
            test.execute(
                mock.Mock(), shards, {}, Path(tmp), meter, resources, gaps, trial=trial
            )
        # A trial's bill is made as the trial ends: its summary has no price
        lines = [plain(record.getMessage()) for record in logs.records]
        ends = [line for line in lines if " in 1 s" in line]
        self.assertEqual(ends, ["8 tests in 1 s:"])
        self.assertFalse([line for line in lines if "$" in line or "cost" in line])
        if problem in ("case", "shard", "retry"):
            message = (
                "retried tests" if problem == "retry" else "expected 8 test runs, got 9"
            )
            self.assertIn(message, " ".join(logs.output))
            self.assertFalse(trial.result)
        else:
            restart = problem == "restart"
            self.assertEqual(
                trial.result["restarted_shards"], [1, 2] if restart else []
            )
            self.assertEqual(trial.result["containers"], 2 if restart else 1)
            self.assertEqual(len(trial.result["shard_stats"]), len(shards))

    def test_execute(self) -> None:
        a, flaky = "test/test_a.py::A::", "test/test_b.py::B::test_flaky"
        ok, bad, gone = f"{a}test_pass", f"{a}test_fail", f"{a}test_gone"
        lost = "test/test_c.py::C::test_lost"
        gaps: dict[str, Any] = {"not_collected": [], "excluded": []}  # of the listings
        shards = [
            test.Shard(120.0, {"test_a": [ok, bad, gone]}),
            test.Shard(60.0, {"test_b": [flaky]}),
            test.Shard(30.0, {"test_c": [lost]}),
        ]
        boom = "AssertionError: boom\n\nand more"
        one = [run_line(ok, "passed"), run_line(bad, "failed", boom)]
        two = [run_line(flaky, "failed", "once", at=1)]
        two.append(run_line(flaky, "passed", at=2, rerun=1))
        told = {"1/a.jsonl": "\n".join(one), "1/b.jsonl": "\n".join(two)}
        reports = {number: {name: told[name]} for number, name in enumerate(told, 1)}
        # The run_test.py of shard 1 said that test_a failed, and no more. The
        # test that failed there does not explain it in full: another has no run
        failed = how_ended(code=1, failed={"test_a": ""}, exits={"test_a": ["1"]})
        launches = {1: [failed], 2: [how_ended()]}
        unexplained = "test_a failed, and 1 of its tests have no run"
        # What the pytest processes noted, which the container returns
        notes = {1: notes_of(reports[1], file="test/test_a.py", status=1)}
        notes[2] = notes_of(reports[2], file="test/test_b.py", missing=[])
        error = ConnectionError("container lost")

        def ran(number: int, seconds: float) -> Any:
            done = {"shard": number, "launches": launches[number], "seconds": seconds}
            done |= {"limit": 1800, "test_limit": 600}
            output = gzip.compress(f"output {number}\n".encode())
            told = {"reports": reports[number], "output": output}
            told |= {"notes": notes[number], "missing": []}
            # Shard 2 used more cores and memory than a container asks for
            used = {"cores": 2.5 * number, "memory": 9000 * number, "gpu_memory": 512}
            return {**done, **told, **used, "container": f"ta-{number}"}

        workers = mock.MagicMock()
        results = [ran(2, 50.0), error, ran(1, 130.0)]
        runner = workers.return_value.run
        runner.starmap.return_value = results
        runner.get_current_stats.return_value.num_total_runners = 0
        queues = mock.patch.object(test.modal, "Queue").start()
        self.addCleanup(mock.patch.stopall)
        queues.ephemeral.return_value.__enter__.return_value.get_many.return_value = []
        fleet = test.Fleet(workers, workers, APP)
        meter = progress.Meter("L4", Decimal("3.60"))
        asked = run.resources("L4", 4, 16384, test.DEFAULT_CPU_CORES, test.MIB_PER_CORE)
        told_all = {"args": ["-v"], "threads": 4}
        with tempfile.TemporaryDirectory() as tmp:
            kept = Path(tmp, "test-1")
            work = (fleet, shards, told_all, kept, meter, asked, gaps)
            with self.assertLogs(test.log, "DEBUG") as logs:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(test.execute(*work), 1)
            saved = {str(p.relative_to(kept)): p.read_text() for p in kept.rglob("*.*")}
        logged = [f"{r.levelname} {plain(r.getMessage())}" for r in logs.records]
        expected = [
            "DEBUG shard 2 took 50 s on container ta-2: exited 0",
            "DEBUG shard 2 used 5.0 cores, 18000 MiB, and 512 MiB of a GPU",
            f"WARNING flaky: {flaky}",
            "ERROR Modal lost a shard: ConnectionError('container lost')",
            "DEBUG shard 1 took 130 s on container ta-1: exited 1",
            "DEBUG shard 1 used 2.5 cores, 9000 MiB, and 512 MiB of a GPU",
            f"ERROR failed: {bad}",
            "ERROR   AssertionError: boom",
            f"ERROR shard 1: 1 test didn't run, see {kept}/shard-1.log",
            f"ERROR shard 1: {unexplained}, see {kept}/shard-1.log",
            "WARNING 1 shard used more than a container's 4 cores",
            "WARNING shard 2 the most, 5.0 cores: see --cpu",
            "WARNING 1 shard used more than a container's 16 GiB of memory",
            "WARNING shard 2 the most, 17.6 GiB: see --memory",
            "DEBUG on 2 L4: 1 s with no L4",  # where the time went: no container came
            # The summary, which nothing follows: the states that need no look, those
            # that fail the run, the directory and the app's address. No container
            # was seen at a shard, so what the shards billed is unknown
            "INFO cost unknown for 5 tests in 1 s:",
            "INFO 1 passed • 1 flaky",
            "INFO 1 FAILED • 2 NOT RUN • 1 SHARD ERROR",
            f"INFO {kept}",
            f"INFO {APP}",
        ]
        self.assertEqual(logged, expected)
        # Of the states, only those that fail the run have a color
        fine, failed = (r.getMessage() for r in logs.records[16:18])
        dot = logger.dim(" • ")
        self.assertEqual(fine, dot.join(["1 passed", "1 flaky"]))
        in_red = ["1 FAILED", "2 NOT RUN", "1 SHARD ERROR"]
        self.assertEqual(failed, dot.join(map(logger.red, in_red)))
        # The first failure and the summary ring the bell. The rows that go on under
        # a line have no start of their own: the last two have a name there
        records = list(enumerate(logs.records))
        ringing = [i for i, r in records if getattr(r, "ring", False)]
        self.assertEqual(ringing, [6, 15])
        under = [i for i, r in records if getattr(r, "continued", False)]
        self.assertEqual(under, [11, 13, 16, 17, 18, 19])
        names = [getattr(r, "margin", None) for r in logs.records[16:]]
        self.assertEqual(names, [None, None, "Logs", "Modal"])
        # The document, on stdout: each test that fails the run, in the shards' order,
        # with the first line of what it said and its shard's output, which a shard
        # that Modal lost has none of. And what went wrong in a shard beside its
        # tests: no test of that name is among those that failed
        document = json.loads(stdout.getvalue())
        self.assertLessEqual(document.pop("seconds"), 1)
        states = dict.fromkeys((*test.FINE, *test.FAILED, "not_run"), 0)
        states.update(passed=1, flaky=1, failed=1, not_run=2)
        failing = [
            {"nodeid": bad, "outcome": "failed", "message": "AssertionError: boom"},
            {"nodeid": gone, "outcome": "not_run", "message": ""},
            {"nodeid": lost, "outcome": "not_run", "message": test.LOST},
        ]
        outputs = [f"{kept}/shard-1.log"] * 2 + [None]
        failing = [{**row, "log": log} for row, log in zip(failing, outputs)]
        wrong = {"shard": 1, "reason": "failed_file", "exit_code": 1, "file": "test_a"}
        wrong |= {"message": unexplained, "log": f"{kept}/shard-1.log"}
        ended = {
            "exit_code": 1,
            "tests": 5,
            "cost_usd": None,
            "cost_incomplete": False,
            "build_cost_usd": 0.0,
            "outcomes": states,
            "failures": failing,
            "flaky": [flaky],
            "shard_errors": [wrong],
            "not_collected": [],
            "excluded": [],
            "logs": str(kept),
            "modal": APP,
        }
        self.assertEqual(document, ended)
        self.assertEqual(list(document), list(ended))  # in this order
        files = {"shard-1.log": "output 1\n", "shard-2.log": "output 2\n"}
        # ... with the notes of a shard whose processes left some, one on each line
        for number in (1, 2):
            noted_by = json.dumps(notes[number][0]) + "\n"
            files[f"shard-{number}.notes.jsonl"] = noted_by
        kept_reports = {f"reports/{name[2:]}": report for name, report in told.items()}
        self.assertEqual(saved, {**files, **kept_reports})

        # Ctrl-C, before a shard is back, while one is awaited or while one that is
        # back is handled: the summary of the shards handled before, without states
        # if there are none, and the Ctrl-C goes on
        def awaited(calls: Any, **options: Any) -> Any:
            yield ran(2, 50.0)
            raise KeyboardInterrupt

        def handled(calls: Any, **options: Any) -> Any:
            yield ran(2, 50.0)
            with mock.patch.object(test, "outcomes", side_effect=KeyboardInterrupt):
                yield ran(1, 130.0)

        none = mock.Mock(side_effect=KeyboardInterrupt)
        one = ["INFO cost unknown for 1 test in 1 s:", "INFO 1 flaky"]
        cases = [
            (none, "no", 5, ["INFO cost unknown for 0 tests in 1 s"]),
            (awaited, 1, 4, one),
            (handled, 2, 4, one),
        ]
        for starmap, used, left, counted in cases:
            meter = progress.Meter("L4", Decimal("3.60"))  # each run its own
            runner.starmap = starmap
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp, "out")
                work = (fleet, shards, told_all, out, meter, asked, gaps)
                with self.assertLogs(test.log, "DEBUG") as logs:
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        with self.assertRaises(KeyboardInterrupt):
                            test.execute(*work)
            logged = [f"{r.levelname} {plain(r.getMessage())}" for r in logs.records]
            warned = f"WARNING stopped by Ctrl-C: {left} of 5 tests did not run"
            self.assertIn(warned, logged)
            where = f"DEBUG on {used} L4: 1 s with no L4"
            stopped = [where, *counted, f"INFO {tmp}/out", f"INFO {APP}"]
            self.assertEqual(logged[-len(stopped) :], stopped)
            # The document of those: none failed, and the exit code is Ctrl-C's
            document = json.loads(stdout.getvalue())
            ended = document["exit_code"], document["tests"], document["failures"]
            self.assertEqual(ended, (common.INTERRUPTED, 5 - left, []))
            self.assertEqual(document["flaky"], [flaky] * (5 - left))
            self.assertFalse(any(getattr(r, "ring", False) for r in logs.records))
        # Every state a test can end in, in the summary's order
        d, again = "test/test_d.py::D::test_", "test/test_d.py::D::test_flaky"
        ended = ["passed", "xfailed", "skipped", *test.FAILED]
        lines = [run_line(d + state, state) for state in ended]
        lines += [run_line(again, "failed"), run_line(again, "passed", at=1, rerun=1)]
        reports[1] = {"1/d.jsonl": "\n".join(lines)}
        launches[1], notes[1] = [how_ended()], notes_of(reports[1])
        back = ran(1, 9.0)
        runner.starmap = mock.Mock(return_value=[back])
        sent = [d + state for state in (*ended, "flaky", "not_run")]
        shards = [test.Shard(60.0, {"test_d": sent})]
        timings = test.RunTimes("test", {"test_d": times.digest("d")})
        meter = progress.Meter("L4", Decimal("3.60"))
        with tempfile.TemporaryDirectory() as tmp:
            # What the listings left out is in the document as well: a file that
            # couldn't be collected, and one that run_test.py doesn't run there
            broken = [{"target": "test/test_e.py", "status": "failed"}]
            unrun = [{"file": "test/test_f.py", "reason": "run_test.py doesn't run it"}]
            left = {"not_collected": broken, "excluded": unrun}
            work = (fleet, shards, told_all, Path(tmp, "out"), meter, asked)
            with self.assertLogs(test.log, "INFO") as logs:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(test.execute(*work, left, timings=timings), 1)
        group = timings.group("test_d", "pool")
        self.assertEqual(
            timings.observed,
            {
                group: {times.digest(d + "passed"): 15},
                test._skip_group(group): {times.digest(d + "skipped"): 15},
            },
        )
        document = json.loads(stdout.getvalue())
        self.assertEqual(document["outcomes"], dict.fromkeys(states, 1))
        self.assertEqual(document["shard_errors"], [])
        failed = [failure["outcome"] for failure in document["failures"]]
        self.assertEqual(failed, [*test.FAILED, "not_run"])
        self.assertEqual(document["not_collected"], broken)
        self.assertEqual(document["excluded"], unrun)
        summary = [
            "cost unknown for 10 tests in 1 s:",
            "1 passed • 1 flaky • 1 xfailed • 1 skipped",
            "1 FAILED • 1 ERROR • 1 CRASHED • 1 TIMED OUT • 1 XPASSED • 1 NOT RUN",
        ]
        self.assertEqual([plain(r.getMessage()) for r in logs.records[-5:-2]], summary)
        # A launch that went wrong where each test has its run fails the run on its
        # own, as a shard error and as no test: one whose run_test.py exited with
        # a code of its own, or with 1 and no file that failed, and one that was
        # ended. The tests keep their outcomes, and their times
        passed = "test/test_e.py::E::test_pass"
        shards = [test.Shard(60.0, {"test_e": [passed]})]
        idle = how_ended("stalled", None, file="test_e")
        wrong_launches = [
            (how_ended(code=124), "run_test.py exited with 124"),
            (how_ended(code=1), "run_test.py exited with 1, and named no file"),
            (idle, "nothing moved for 10min in test_e"),
            (how_ended("gave_up", None), "ended at the shard's limit of 30min"),
        ]
        for how, message in wrong_launches:
            meter = progress.Meter("L4", Decimal("3.60"))
            once = {"1/e.jsonl": run_line(passed, "passed")}
            back = result(1, once, launches=[how])
            runner.starmap = mock.Mock(return_value=[back])
            with tempfile.TemporaryDirectory() as tmp:
                work = (fleet, shards, told_all, Path(tmp, "out"), meter, asked, gaps)
                with self.assertLogs(test.log, "INFO") as logs:
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        timings = test.RunTimes("test", {"test_e": times.digest("e")})
                        self.assertEqual(test.execute(*work, timings=timings), 1)
            group = timings.group("test_e", "pool")
            self.assertEqual(timings.observed, {group: {times.digest(passed): 15}})
            document = json.loads(stdout.getvalue())
            error = {"shard": 1, "reason": how["end"], "exit_code": how["code"]}
            error |= {"file": how["file"], "message": message}
            error["log"] = f"{tmp}/out/shard-1.log"
            self.assertEqual(document["outcomes"]["passed"], 1)
            self.assertEqual(document["failures"], [])
            self.assertEqual(document["shard_errors"], [error])
            logged = [plain(record.getMessage()) for record in logs.records]
            self.assertIn("1 SHARD ERROR", logged)
            self.assertIn(f"shard 1: {message}, see {tmp}/out/shard-1.log", logged)
        # What a shard left may be such that reading it raises: here a record
        # of a run without what torchci writes of one. That is the shard's
        # error, its tests did not run, and the document follows all the same
        torn = json.loads(run_line(passed, "passed"))
        del torn["started_at"]
        back = result(1, {"1/e.jsonl": json.dumps(torn)})
        runner.starmap = mock.Mock(return_value=[back])
        with tempfile.TemporaryDirectory() as tmp:
            meter = progress.Meter("L4", Decimal("3.60"))
            work = (fleet, shards, told_all, Path(tmp, "out"), meter, asked, gaps)
            with self.assertLogs(test.log, "INFO") as logs:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(test.execute(*work), 1)
        document = json.loads(stdout.getvalue())
        (error,), (failure,) = document["shard_errors"], document["failures"]
        unread = "what the shard left could not be read: KeyError("
        self.assertEqual((error["shard"], error["reason"]), (1, "unread"))
        self.assertTrue(error["message"].startswith(unread), error)
        self.assertEqual((failure["nodeid"], failure["outcome"]), (passed, "not_run"))
        self.assertEqual(failure["message"], error["message"])
        # So it is with a run whose fields are not as torchci writes them: an
        # outcome that no run has, or one that is no text; what the run said, as
        # a number; a number that is none; a line that is no record. The shard
        # is unread, and the one beside it keeps its results. No test of the
        # unread shard's files keeps a time for the run, whichever of the two
        # came back first, and whatever else the container says of it
        beside = "test/test_e.py::E::test_beside"
        pair = [shards[0], test.Shard(60.0, {"test_e": [beside]})]
        fine = result(2, {"1/f.jsonl": run_line(beside, "passed")})

        heard: list[str] = []  # what the last such run logged

        def executed(back: Any, first: bool) -> tuple[Any, Any]:
            """The document and the times of a run of the pair: shard 1 came
            back like this, before or after the healthy shard 2."""
            runner.starmap = mock.Mock(return_value=[back, fine][:: 1 if first else -1])
            timings = test.RunTimes("test", {"test_e": times.digest("e")})
            meter = progress.Meter("L4", Decimal("3.60"))
            with tempfile.TemporaryDirectory() as tmp:
                work = (fleet, pair, told_all, Path(tmp, "out"), meter, asked, gaps)
                with self.assertLogs(test.log, "INFO") as logs:
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        self.assertEqual(test.execute(*work, timings=timings), 1)
            heard[:] = [plain(record.getMessage()) for record in logs.records]
            return json.loads(stdout.getvalue()), timings

        good = json.loads(run_line(passed, "passed"))
        odd = [{"outcome": o} for o in ("weird", "flaky", "not_run", ["failed"], None)]
        odd += [{"outcome": "failed", "outcome_summary": 42}, {"outcome_summary": None}]
        odd += [{"rerun_number": "0"}, {"rerun_number": True}, {"started_at": 1.5}]
        odd += [{"suite": ["E"]}, {"case_name": 7}, {"file": None}]
        cases = [(json.dumps({**good, **more}), {}) for more in odd]
        cases += [("[]", {}), ("7", {}), ('{"no": "type"}', {})]
        cases.append((cases[0][0], {"retried": ["test_e"]}))
        # A line that a newline ends is read, whatever it holds: one that json
        # refuses for a number of 5,000 digits, beside a run of the same test
        # that passed, and one that was torn, before a whole one. Only the last
        # piece, which no newline ends, may be torn: not a number that is too long
        whole = json.dumps(good)
        huge = json.dumps({**good, "outcome": "xpassed", "outcome_summary": "@"})
        huge = huge.replace('"@"', "1" * 5000)
        cases += [(f"{huge}\n{whole}\n", {}), (f"{whole[:-9]}\n{whole}\n", {})]
        cases.append((f"{whole}\n{huge}", {}))
        # So it is with what else the shard left, before any of it is kept: its
        # output, and the names that it says no test has
        cases += [(whole, {"output": b"no gzip"}), (whole, {"missing": [["x"]]})]
        for line, more in cases:
            for first in (True, False):
                back = result(1, {"1/e.jsonl": line}, **more)
                document, timings = executed(back, first)
                (error,), (failure,) = document["shard_errors"], document["failures"]
                self.assertEqual((error["shard"], error["reason"]), (1, "unread"), line)
                unrun = failure["nodeid"], failure["outcome"]
                self.assertEqual(unrun, (passed, "not_run"), line)
                counted = document["outcomes"]
                self.assertEqual((counted["passed"], counted["not_run"]), (1, 1), line)
                self.assertEqual((timings.observed, timings.unsure), ({}, {"test_e"}))
        # What a shard left is kept as UTF-8, whatever this machine writes text
        # in: here that has no letter for what a test said. The shard is read all
        # the same, and the failure is the test's own
        write_text = Path.write_text

        def narrow(path: Path, data: str, encoding: str | None = None) -> int:
            return write_text(path, data, encoding or "iso-8859-1")

        greek = "λ is no letter of that"  # the letter itself, as torchci writes it
        line = run_line(passed, "failed", "@").replace("@", greek)
        back = result(1, {"1/e.jsonl": line})
        for first in (True, False):
            with mock.patch.object(Path, "write_text", narrow):
                document, _ = executed(back, first)
            (failure,) = document["failures"]
            self.assertEqual((failure["nodeid"], failure["message"]), (passed, greek))
            counted = document["shard_errors"], document["outcomes"]["passed"]
            self.assertEqual(counted, ([], 1))

        # ... and where keeping it raises, that is the shard's error like one
        # in reading it: the output, which then has no place, or a report

        def full(method: str, name: str) -> Any:
            write = getattr(Path, method)

            def refuse(path: Path, *data: Any, **how: Any) -> Any:
                if path.name == name:
                    raise OSError(28, "No space left on device")
                return write(path, *data, **how)

            return mock.patch.object(Path, method, refuse)

        back = result(1, {"1/e.jsonl": run_line(passed, "passed")})
        for method, name in (("write_bytes", "shard-1.log"), ("write_text", "e.jsonl")):
            for first in (True, False):
                with full(method, name):
                    document, _ = executed(back, first)
                (error,), (failure,) = document["shard_errors"], document["failures"]
                self.assertEqual((error["shard"], error["reason"]), (1, "unread"))
                unrun = failure["nodeid"], failure["outcome"]
                self.assertEqual(unrun, (passed, "not_run"), name)
                counted = document["outcomes"]
                self.assertEqual((counted["passed"], counted["not_run"]), (1, 1), name)
                self.assertEqual(error["log"] is None, name == "shard-1.log")
                self.assertEqual(failure["log"], error["log"])
                named = any("shard-1.log" in line for line in heard)
                self.assertEqual(named, name != "shard-1.log")
        # An output that the write left cut short is not the shard's output, and
        # a disk that fails so may not answer what it holds either: it is not
        # asked. Neither the document nor what is logged names such an output
        write_bytes, exists = Path.write_bytes, Path.exists

        def cut(path: Path, data: bytes) -> int:
            if path.name != "shard-1.log":
                return write_bytes(path, data)
            write_bytes(path, data[:1])
            raise OSError(28, "No space left on device")

        def blind(path: Path, *how: Any, **more: Any) -> bool:
            if path.name == "shard-1.log":
                raise OSError(5, "Input/output error")
            return exists(path, *how, **more)

        for first in (True, False):
            with mock.patch.object(Path, "write_bytes", cut):
                with mock.patch.object(Path, "exists", blind):
                    document, _ = executed(back, first)
            (error,), (failure,) = document["shard_errors"], document["failures"]
            self.assertEqual((error["reason"], error["log"]), ("unread", None))
            self.assertEqual((failure["nodeid"], failure["log"]), (passed, None))
            counted = document["outcomes"]
            self.assertEqual((counted["passed"], counted["not_run"]), (1, 1))
            self.assertFalse([line for line in heard if "shard-1.log" in line])
        # A file that the launch says runs each test in a process of its own, and
        # that failed in one shard before a process of it left a note: no
        # shard's tests of it keep a time for the run, whichever came back
        # first. Without that word of the launch, the other shard's do
        early = how_ended(code=1, failed={"test_e": ""})
        for subproc in (["test_e"], []):
            for first in (True, False):
                launches = [{**early, "subproc": subproc}]
                back = result(1, {}, launches=launches, notes=[])
                _, timings = executed(back, first)
                group = timings.group("test_e", "pool")
                kept_times = {} if subproc else {group: {times.digest(beside): 15}}
                self.assertEqual(timings.observed, kept_times, (subproc, first))
        # A file that run_test.py said failed, with a test that failed: where
        # the launch says that the file's command runs each test in a process
        # of its own, that is not explained, whatever the notes show, and the
        # file keeps no time for the run. The launch's word is the one source:
        # not your arguments, nor what a listing found
        wrong = how_ended(code=1, failed={"test_e": ""}, exits={"test_e": ["1"]})
        once = {"1/e.jsonl": run_line(passed, "failed")}
        each = notes_of(once, file="test/test_e.py", status=1)
        alone = "test_e failed, and it runs each test in a process of its own"
        for args, known, subproc, said in (
            (["-v"], [], [], []),
            (["--subprocess"], ["test_e"], [], []),
            (["-v"], [], ["test_e"], [f"{alone}, which can't be told apart"]),
            (["-v"], [], ["test_d"], []),
        ):
            launches = [{**wrong, "subproc": subproc}]
            back = result(1, once, launches=launches, notes=each)
            runner.starmap = mock.Mock(return_value=[back])
            timings = test.RunTimes("test", {"test_e": times.digest("e")})
            timings.subproc.update(known)
            told = {"args": args, "threads": 4}
            with tempfile.TemporaryDirectory() as tmp:
                meter = progress.Meter("L4", Decimal("3.60"))
                work = (fleet, shards, told, Path(tmp, "out"), meter, asked, gaps)
                with self.assertLogs(test.log, "INFO"):
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        self.assertEqual(test.execute(*work, timings=timings), 1)
            errors = json.loads(stdout.getvalue())["shard_errors"]
            self.assertEqual([error["message"] for error in errors], said, args)
            self.assertEqual(timings.unsure, {"test_e"} if said else set(), args)
        # A test that is in no shard did not run, with why and without output: it
        # fails the run, though each shard's tests passed
        back = result(1, {"1/e.jsonl": run_line(passed, "passed")})
        runner.starmap = mock.Mock(return_value=[back])
        held, why = "test/test_e.py::E::test_held", "torchci's records can't tell"
        with tempfile.TemporaryDirectory() as tmp:
            meter = progress.Meter("L4", Decimal("3.60"))
            work = (fleet, shards, told_all, Path(tmp, "out"), meter, asked, gaps)
            with self.assertLogs(test.log, "INFO") as logs:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(test.execute(*work, unsent={held: why}), 1)
        document = json.loads(stdout.getvalue())
        failure = {"nodeid": held, "outcome": "not_run", "message": why, "log": None}
        self.assertEqual((document["tests"], document["failures"]), (2, [failure]))
        counted = [document["outcomes"][state] for state in ("passed", "not_run")]
        self.assertEqual(counted, [1, 1])
        logged = [plain(record.getMessage()) for record in logs.records]
        self.assertIn("1 passed", logged)
        self.assertIn("1 NOT RUN", logged)
        # A name that the processes of its shard say no test has is no test. It
        # fails the run, and is with what the listings could not collect. Another
        # test that torchci gives the same name keeps its own record
        there = "test/test_e.py::Outer::Inner::test_x"
        typo = there.replace("Outer", "Other")
        back = result(1, {"1/e.jsonl": run_line(there, "passed")}, missing=[typo])
        runner.starmap = mock.Mock(return_value=[back])
        for listed, before in ((False, gaps), (True, left)):
            lacking = [test.Shard(60.0, {"test_e": [there, typo]}, collected=listed)]
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp, "out")
                meter = progress.Meter("L4", Decimal("3.60"))
                work = (fleet, lacking, told_all, out, meter, asked, before)
                with self.assertLogs(test.log, "INFO") as logs:
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        self.assertEqual(test.execute(*work), 1)
            document = json.loads(stdout.getvalue())
            gap = {"target": typo, "status": "missing", "reason": test.MISSING[listed]}
            gap["diagnostic"] = ""
            self.assertEqual(document["not_collected"], [*before["not_collected"], gap])
            self.assertEqual((document["tests"], document["failures"]), (1, []))
            self.assertEqual(document["outcomes"]["passed"], 1)
            logged = [plain(record.getMessage()) for record in logs.records]
            self.assertIn(f"missing: {typo}", logged)
            self.assertIn(f"  {test.MISSING[listed]}", logged)
        self.assertEqual(test.MISSING[False], "no test has this name")
        self.assertEqual(left["not_collected"], broken)

        # ... nor is it one of the tests that Ctrl-C stopped: its shard is back
        def stopped_after(calls: Any, **options: Any) -> Any:
            yield back
            raise KeyboardInterrupt

        runner.starmap = stopped_after
        waiting = [*lacking, test.Shard(60.0, {"test_e": [passed]})]
        with tempfile.TemporaryDirectory() as tmp:
            meter = progress.Meter("L4", Decimal("3.60"))
            work = (fleet, waiting, told_all, Path(tmp, "out"), meter, asked, gaps)
            with self.assertLogs(test.log, "INFO") as logs:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    with self.assertRaises(KeyboardInterrupt):
                        test.execute(*work)
        logged = [plain(record.getMessage()) for record in logs.records]
        self.assertIn("stopped by Ctrl-C: 1 of 3 tests did not run", logged)
        # ... as the run's document has it: the exit code of a run that Ctrl-C
        # stopped, the test that is back, and the name that no test has
        document = json.loads(stdout.getvalue())
        self.assertEqual((document["exit_code"], document["tests"]), (130, 1))
        self.assertEqual((document["not_collected"], document["failures"]), ([gap], []))
        self.assertEqual(document["outcomes"]["passed"], 1)
        # ... and is not among the tests that Ctrl-C stopped
        runner.starmap = none
        with tempfile.TemporaryDirectory() as tmp:
            meter = progress.Meter("L4", Decimal("3.60"))
            work = (fleet, shards, told_all, Path(tmp, "out"), meter, asked, gaps)
            with self.assertLogs(test.log, "INFO") as logs:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    with self.assertRaises(KeyboardInterrupt):
                        test.execute(*work, unsent={held: why})
        logged = [plain(record.getMessage()) for record in logs.records]
        self.assertIn("stopped by Ctrl-C: 1 of 1 test did not run", logged)
        self.assertEqual(json.loads(stdout.getvalue())["failures"], [failure])
        # Two names that torchci gives one name, where no process could say which
        # of them is a test: the run is the one's that the process which wrote
        # the report had alone, as its note says. The other did not run, and says
        # which test it can't be told from. And a name that no process had a test
        # for, in a file whose backends the container could not read, says that
        unsure = "test/test_e.py::E::test_unsure"
        alone = {"launch": 1, "report": "/reports/e.jsonl", "count": 1, "first": there}
        alike = f"torchci's records cannot tell it from {json.dumps(there)}"
        noted = result(1, {"1/e.jsonl": run_line(there, "passed")}, notes=[alone])
        unread = result(1, {"1/e.jsonl": run_line(passed, "passed")})
        unread["unconfirmed"] = [unsure]
        cases = [([there, typo], noted, alike)]
        cases.append(([passed, unsure], unread, test.UNCONFIRMED))
        # ... and so it is with a test of a nested class, named in full beside a
        # name that reads as torchci names that test: in a shard that no listing
        # found, a name is read in that way too
        inner = "test/test_e.py::TestA::testOdd::test_o"
        reads_so = "test/test_e.py::testOdd::test_o"
        wrote = {"1/e.jsonl": run_line(reads_so, "passed")}
        nested = result(1, wrote, notes=[{**alone, "first": inner}])
        cannot = f"torchci's records cannot tell it from {json.dumps(inner)}"
        cases.append(([inner, reads_so], nested, cannot))
        for sent, back, why in cases:
            runner.starmap = mock.Mock(return_value=[back])
            named = [test.Shard(60.0, {"test_e": sent}, collected=False)]
            with tempfile.TemporaryDirectory() as tmp:
                meter = progress.Meter("L4", Decimal("3.60"))
                work = (fleet, named, told_all, Path(tmp, "out"), meter, asked, gaps)
                with self.assertLogs(test.log, "INFO"):
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        self.assertEqual(test.execute(*work), 1)
            document = json.loads(stdout.getvalue())
            failure = {"nodeid": sent[1], "outcome": "not_run", "message": why}
            failure["log"] = f"{tmp}/out/shard-1.log"
            self.assertEqual(document["failures"], [failure])
            self.assertEqual(document["outcomes"]["passed"], 1)

    def test_execute_ends(self) -> None:
        queues = mock.patch.object(test.modal, "Queue").start()
        mock.patch.multiple(progress, POLL_SECONDS=0.01, LAST_SECONDS=0.05).start()
        clock = mock.patch.object(progress.time, "monotonic", return_value=0.0).start()
        self.addCleanup(mock.patch.stopall)
        queue = queues.ephemeral.return_value.__enter__.return_value
        workers = mock.MagicMock()  # stands in for the class on Modal
        stats = workers.return_value.run.get_current_stats
        node = "test/test_a.py::A::test_one"
        shards = [test.Shard(60.0, {"test_a": [node]})]
        asked = run.resources("L4", 4, 16384, test.DEFAULT_CPU_CORES, test.MIB_PER_CORE)
        hung, answer = threading.Event(), threading.Event()
        self.addCleanup(answer.set)

        def polled() -> None:
            """Wait until Modal was asked twice more: the second poll from here
            follows one that began after this."""
            due, deadline = queue.get_many.call_count + 2, time.perf_counter() + 60
            while queue.get_many.call_count < due:
                self.assertLess(time.perf_counter(), deadline, "no poll")
                time.sleep(0.001)

        def never() -> Any:
            """Modal's answer to a question that is out as the run ends: it comes
            when the test lets it, at 60 s, and is of 7 containers."""
            hung.set()
            answer.wait(20)
            clock.return_value = 60.0
            return mock.Mock(num_total_runners=7)

        def executed(started: bool, stopped: bool) -> tuple[Any, ...]:
            """Run a shard on a fresh meter: a dollar is 8 container-seconds, after a
            build of 65 cents. The shard goes out at 0 s, to a class that has 2
            containers at 1 s, and then Modal gives no answer. Ctrl-C comes at 8 s
            or, with a question out that never comes back, the shard is back at 3 s.
            What the run's document says of the cost, and the end of its log."""

            def starmap(calls: Any, **options: Any) -> Any:
                queue.get_many.return_value = [(1, "ta-1", 1, {}, {})] * started
                clock.return_value = 1.0  # first: no container before that
                stats.return_value.num_total_runners = 2
                polled()
                stats.side_effect = ConnectionError("no answer") if stopped else never
                if stopped:
                    polled()
                    clock.return_value = 8.0
                    raise KeyboardInterrupt
                self.assertTrue(hung.wait(60))
                clock.return_value = 3.0
                yield result(1, {"1/a.jsonl": run_line(node, "passed")})

            workers.return_value.run.starmap = starmap
            stats.side_effect, stats.return_value.num_total_runners = None, 0
            queue.get_many.return_value = []  # the last run's is no word of this one
            clock.return_value = 0.0
            meter = progress.Meter("L4", Decimal(450), Decimal("0.65"), 0.0, 0.0)
            stops = self.assertRaises(KeyboardInterrupt)
            gaps = {"not_collected": [], "excluded": []}
            with tempfile.TemporaryDirectory() as tmp:
                work = (test.Fleet(workers, workers, APP), shards, {}, Path(tmp, "out"))
                with self.assertLogs(test.log, "DEBUG") as logs:
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        with stops if stopped else contextlib.nullcontext():
                            test.execute(*work, meter, asked, gaps)
            document = json.loads(stdout.getvalue())
            self.assertEqual(document["outcomes"]["passed"], int(not stopped))
            keys = ("seconds", "cost_usd", "cost_incomplete", "build_cost_usd")
            logged = [f"{r.levelname} {plain(r.getMessage())}" for r in logs.records]
            at = next(i for i, line in enumerate(logged) if line[:9] == "DEBUG on ")
            return [document[key] for key in keys], logged[at : at + 2], meter

        # Ctrl-C, long after Modal last said. The document, the summary and where the
        # seconds went are of one reading: 4 s of 2 containers, and 3 s uncovered
        gap = "7 s running • of them 3 s without word from Modal"
        cost, tail, meter = executed(True, True)
        self.assertEqual(cost, [8, 1.65, True, 0.65])
        where = f"DEBUG on 1 L4: 1 s with no L4 • {gap}"
        self.assertEqual(tail, [where, "INFO partial ~$1.65 for 0 tests in 8 s"])
        self.assertEqual(meter.end()[1:4], (8.0, 3.0, True))
        # ... and unknown as well, where no container was seen at the shard
        cost, tail, meter = executed(False, True)
        self.assertEqual(cost, [8, None, True, 0.65])
        where = f"DEBUG on no L4: 1 s with no L4 • {gap}"
        self.assertEqual(tail, [where, "INFO cost unknown for 0 tests in 8 s"])
        # A question that never comes back holds the run LAST_SECONDS, not for good.
        # The run ends at 3 s with what Modal said before, and the answer changes
        # nothing when it comes
        began = time.perf_counter()
        cost, tail, meter = executed(True, False)
        self.assertLess(time.perf_counter() - began, 10)
        self.assertEqual(cost, [3, 1.15, False, 0.65])
        where = "DEBUG on 1 L4: 1 s with no L4 • 2 s running"
        self.assertEqual(tail, [where, "INFO ~$1.15 for 1 test in 3 s:"])
        bill = meter.end()
        waited = [t for t in threading.enumerate() if t.name == "ramjet-progress"]
        answer.set()
        for thread in waited:
            thread.join(60)
        self.assertEqual((stats.side_effect, clock.return_value), (never, 60.0))
        self.assertEqual((meter.said[workers], meter.end()), ((2, 5.0, True), bill))

    def test_run_shard(self) -> None:
        one, two = "test/test_a.py::A::test_one", "test/test_a.py::A::test_two"
        three = "test/nn/test_b.py::B::test_three"
        tests = {"test_a": [one, two], "nn/test_b": [three]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "test").mkdir()
            (root / "test/run_test.py").write_text(RUN_TEST)
            fetch = f"open(sys.argv[1] + '/{worker.DISABLED_FILE}', 'w').write('{{}}')"
            fetch = f"import sys; {fetch}; print('fetched', flush=True)"
            there = {"ROOT": str(root), "DISABLED": fetch}
            modal_sets = {"PYTHONPATH": "/pkg/:/root/", "MODAL_TASK_ID": "ta-9"}
            # As many threads as the container has cores, for each library
            modal_sets |= {"OMP_NUM_THREADS": "64", "OPENBLAS_NUM_THREADS": "64"}
            there["TELL_SECONDS"] = 0.1
            there["GPU_MEMORY"] = "echo 512 4096"  # stands in for nvidia-smi
            queues = mock.patch.object(worker.modal, "Queue")
            with mock.patch.multiple(worker, **there), queues as queue:
                with mock.patch.dict(os.environ, modal_sets):
                    started = worker.Worker()
                    os.environ.pop("PYTORCH_TESTING_DEVICE_ONLY_FOR", None)
                    # Single-process shard with 5 threads and 3 concurrent slots,
                    # and with a variable of ramjet's for its tests
                    cuda = {"PYTORCH_TESTING_DEVICE_ONLY_FOR": "cuda"}
                    how = {"slots": 3, "env": cuda}
                    ran = started.run(3, tests, "qu-1", {}, 5, ["-k", "x"], **how)
                    # The container says on the queue that it starts the shard, in
                    # which of its slots, and then how far its test files are: one
                    # test of test_a has ended, test_a is still running with test_two
                    # in flight, and nn/test_b finished
                    queue.from_id.assert_called_once_with("qu-1")
                    put = queue.from_id.return_value.put
                    said = [call.args[0] for call in put.call_args_list]
                    self.assertEqual(said[0], (3, "ta-9", 1, {}, {}))
                    running = {"test_a": worker.identity(two)}
                    self.assertEqual(said[-1], (3, "ta-9", 1, {"test_a": 1}, running))
                    put.assert_called_with(said[-1], block=False)
                    # A shard has the lowest slot that no shard beside it has: the
                    # one this shard had, and again the one that a shard leaves
                    with contextlib.ExitStack() as beside:
                        with worker.slot() as left:
                            taken = left, beside.enter_context(worker.slot())
                            self.assertEqual(taken, (1, 2))
                        with worker.slot() as freed:
                            self.assertEqual(freed, 1)
                    # One that hangs is given up on, with every process it started,
                    # and one that can't say how far it is runs all the same
                    put.side_effect = ConnectionError("no queue")
                    with mock.patch.object(worker, "GIVE_UP_SECONDS", 2):
                        hung = started.run(4, tests, "qu-1", {}, 5, ["--hang"])
        self.assertEqual((ran["shard"], ran["container"]), (3, "ta-9"))
        (how,) = ran["launches"]
        self.assertEqual((how["end"], how["code"]), ("exited", 3))
        printed = gzip.decompress(ran["output"]).decode().splitlines()
        self.assertEqual((printed[0], printed[-1], len(printed)), ("fetched", "ran", 6))
        self.assertGreater(ran["seconds"], 0)
        # What the shard used: memory is the machine's, as a container reads its own
        self.assertGreater(ran["memory"], 0)
        self.assertGreaterEqual(ran["cores"], 0)
        self.assertEqual(ran["gpu_memory"], 4096)
        launched = json.loads(ran["reports"]["1/test_a-1.report.jsonl"])
        ours, theirs = launched["argv"][:6], launched["argv"][6:]
        reports = ours.pop(2).removeprefix("--save-torchci-reports=")
        self.assertEqual(Path(reports).parts[-2:], ("reports", "1"))  # the launch's
        named = ["--keep-going", "--pipe-logs", "-i", "test_a", "nn/test_b"]
        self.assertEqual(ours, named)
        # After your arguments, ramjet's plugin and its own for it: what the test
        # processes are to keep, each file's tests for every backend, and where
        # they leave their notes
        *theirs, ids, noted = theirs
        lists = ["--", "-p", "no:prune_skips_plugin", worker.SLOW_LIST]
        yours = [worker.DISABLED_LIST, "-k", "x"]
        self.assertEqual(theirs, [*lists, *yours, "-p", worker.PLUGIN])
        scratch = Path(reports).parent.parent
        given = f"--ramjet-ids={scratch}/ids", f"--ramjet-notes={scratch}/notes/1"
        self.assertEqual((ids, noted), given)
        kept = {"test/test_a.py": {"": [one, two]}, "test/nn/test_b.py": {"": [three]}}
        self.assertEqual(json.loads(launched["ids"]), kept)
        # No process left a note, so none has said that a test is missing
        noted = launched["notes"], ran["notes"], ran["missing"]
        self.assertEqual(noted, ([], [], []))
        where = str(root), worker.PLUGIN_DIR
        self.assertEqual((launched["cwd"], launched["PYTHONPATH"]), where)
        self.assertEqual(launched["only"], "cuda")
        # run_test.py runs serially with NUM_PARALLEL_PROCS=slots, and every
        # library gets the requested thread count
        sized = launched["sized"]
        self.assertEqual(sized.pop("PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL"), "1")
        self.assertEqual(sized.pop("NUM_PARALLEL_PROCS"), "3")
        libraries = {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"}
        self.assertLessEqual(libraries, sized.keys())
        self.assertEqual(set(sized.values()), {"5"})
        hung_launched = json.loads(hung["reports"]["1/test_a-1.report.jsonl"])
        self.assertNotIn("NUM_PARALLEL_PROCS", hung_launched["sized"])
        self.assertIsNone(hung_launched["only"])
        gave_up = [(how["end"], how["code"]) for how in hung["launches"]]
        self.assertEqual((hung["shard"], gave_up), (4, [("gave_up", None)]))
        # A container fetches CI's list of disabled tests once
        self.assertNotIn(b"fetched", gzip.decompress(hung["output"]))
        gone(self, hung_launched["child"])

    def test_allows(self) -> None:
        # What ALLOWS reads of run_test.py: the backends that test_distributed runs
        # a file on here, the files whose handler runs each test in a process
        mpiexec = "/usr/bin/mpiexec"
        cases = [
            ("linux", None, ["test", "gloo", "nccl"]),
            ("linux", mpiexec, ["test", "mpi", "gloo", "nccl"]),
            ("win32", mpiexec, ["gloo"]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "run_test.py").write_text(RULES)
            for platform, found, backends in cases:
                here = f"import shutil, sys; sys.platform = {platform!r}; "
                here += f"shutil.which = lambda name: {found!r}; "
                command = [sys.executable, "-c", here + worker.ALLOWS]
                output = {"capture_output": True, "text": True, "check": True}
                allows = json.loads(subprocess.run(command, cwd=tmp, **output).stdout)
                (envs,) = allows["distributed"].values()
                self.assertEqual([env["BACKEND"] for env in envs], backends)
                self.assertEqual(allows["subproc"], ["test_sub", "test_sup"])
                # ... and the files with any other handler, each with its name
                self.assertEqual(allows["unknown"], {"test_inverted": "run_inverted"})

    def test_sharded(self) -> None:
        slow = [("big::slow1", 90.0), ("big::slow2", 90.0)]
        timed = {
            "big": [*slow, *((f"big::s{n}", 30.0) for n in range(1, 5))],
            "small_a": [("small_a::0", 20.0)],
            "small_b": [("small_b::0", 25.0)],
            "solo": [("solo::0", 15.0), ("solo::1", 15.0)],
            "huge": [("huge::0", 400.0)],
        }
        serial, starts = {"big": {"big::s4"}}, {"big": 20.0}
        shards = sharded(timed, ["solo"], serial, 10, starts=starts, solo_slots=4)
        # Each test is in one shard: a solo one if its file runs alone, or if it is
        # marked @serialTest
        sent = sorted(nodeid for shard in shards for nodeid in shard.nodeids())
        self.assertEqual(sent, sorted(n for tests in timed.values() for n, _ in tests))
        solo = [n for shard in shards if shard.pool == "solo" for n in shard.nodeids()]
        self.assertEqual(sorted(solo), ["big::s4", "solo::0", "solo::1"])
        # ... and names the selections of its files, here by their place in timed
        places = {name: number for number, name in enumerate(timed)}
        for shard in shards:
            self.assertEqual(shard.selections, tuple(places[n] for n in shard.tests))
        self.assertIn(2, {len(shard.selections) for shard in shards})
        # The longest shard first, with its file's start
        first = shards[0].tests, shards[0].seconds
        self.assertEqual(first, ({"huge": ["huge::0"]}, 400.0 + test.START_SECONDS))
        # A file is cut by its work: big's 270 s for the pool, which take 20 s to
        # start, in two, each with one of its slow tests
        pool = [shard.tests for shard in shards if shard.pool == "pool"]
        halves = [tests["big"] for tests in pool if "big" in tests]
        self.assertEqual([sum("slow" in n for n in half) for half in halves], [1, 1])
        # A cut keeps the tests in the order they were collected in
        ordered = [("A::t1", 10.0), ("A::t2", 50.0), ("B::t1", 40.0), ("B::t2", 20.0)]
        cut = [ids for _, _, ids in test._pack_file(0, ordered, 5.0, 2)]
        self.assertEqual(cut, [["A::t1", "A::t2"], ["B::t1", "B::t2"]])
        # Tests that take no time, as those that skip, are spread over the cuts
        idle = [(f"zero_{i}", 0.0) for i in range(30)]
        skewed = [("a", 10.02), ("b", 10.01), ("c", 10.00), *idle]
        cut = test._pack_file(0, skewed, 5.0, 3)
        self.assertEqual([len(ids) for _, _, ids in cut], [11, 11, 11])
        # A test longer than a shard is one of its own, and makes no more of the
        # rest: 600 s beside 790 s of short tests are 1 + 7 shards
        short = [(f"x::{i}", 10.0) for i in range(79)]
        shards = sharded({"x": [("x::big", 600.0), *short]}, [], {}, None)
        self.assertEqual((len(shards), shards[0].tests), (8, {"x": ["x::big"]}))
        rest = [shard.seconds - test.START_SECONDS for shard in shards[1:]]
        self.assertTrue(110.0 <= min(rest) <= max(rest) <= 120.0, rest)
        # ... nor where the slots are few
        short = [(f"x::{i}", 20.0) for i in range(4)]
        shards = sharded({"x": [("x::big", 600.0), *short]}, [], {}, 1)
        self.assertEqual(len(shards), 2)
        x = [("x::big", 600.0), *((f"x::{i}", 10.0) for i in range(24))]
        y = [(f"y::{i}", 10.0) for i in range(36)]
        shards = sharded({"x": x, "y": y}, [], {}, 3)
        self.assertEqual(sorted(file for s in shards for file in s.tests), list("xxyy"))
        # Two selections of one file, its own tests and tests named in it, are cut
        # apart where they run under different defaults. Under the same, a shard
        # can hold both. A shard says whose tests it holds
        cuda = (("PYTORCH_TESTING_DEVICE_ONLY_FOR", "cuda"),)
        own, named = ["x::A::0", "x::A::1"], ["x::B::0"]
        seconds = {0: [(nid, 30.0) for nid in own], 1: [(nid, 20.0) for nid in named]}
        for env in (cuda, ()):
            parts = [("x", test.Origin.FILE, (), env)]
            parts += [("x", test.Origin.NODE, ("x::B",), (), 0)]
            chosen = [test.Selection(n, *part) for n, part in enumerate(parts)]
            found = listings({"x": own}, chosen=chosen)
            found[1].ids = named
            shards = test.sharded(found, seconds, 1)
            cut = [(s.tests, s.env, s.selections) for s in shards]
            apart = [({"x": own}, cuda, (0,)), ({"x": named}, (), (1,))]
            self.assertEqual(cut, apart if env else [({"x": own + named}, (), (0, 1))])

    def test_capped(self) -> None:
        # Slots that bind a little make shards longer, MAX_BOUND_SHARD_SECONDS at
        # most, before they come in waves: 800 s on 4 slots are 4 shards
        heavy = {"f": [(f"f::t{i}", 10.0) for i in range(80)]}
        bound = sharded(heavy, [], {}, slots=4, starts={"f": 20.0})
        self.assertEqual(len(bound), 4)
        longest = round(bound[0].seconds)
        self.assertEqual(test.wall_seconds(bound, cap=2, procs=2), longest)
        # 2000 s on 2 slots come in waves, which a run's estimate counts
        heavier, starts = {"f": [(f"f::t{i}", 20.0) for i in range(100)]}, {"f": 10.0}
        waves = sharded(heavier, [], {}, slots=2, starts=starts)
        self.assertEqual(len(waves), 10)
        longest = round(waves[0].seconds)
        self.assertGreater(test.wall_seconds(waves, cap=1, procs=2), longest)
        # Without a cap, the work alone sizes the shards: MIN_SHARD_SECONDS each,
        # and SOLO_MIN_SHARD_SECONDS for those that have a container to themselves
        free = {"slots": None, "starts": starts, "solo_slots": None}
        shards = sharded(heavier, [], {}, **free)
        self.assertEqual(len(shards), round(2000.0 / test.MIN_SHARD_SECONDS))
        longest = round(shards[0].seconds)
        self.assertEqual(test.wall_seconds(shards, cap=None, procs=3), longest)
        solo = sharded(heavier, ["f"], {}, **free)
        self.assertEqual(len(solo), round(2000.0 / test.SOLO_MIN_SHARD_SECONDS))
        # What they cost: their seconds, and each container's handover
        rate, seconds = Decimal("3.60"), sum(shard.seconds for shard in solo)
        for cap, containers in ((None, len(solo)), (2, 2)):
            billed = seconds + containers * test.HANDOVER_SECONDS
            price = float(test.priced(solo, rate, procs=3, cap=cap))
            self.assertAlmostEqual(price, float(rate) * billed / 3600, places=6)
        # A big file among small ones: where the slots bind, neither starves the
        # other of them
        mixed = {f"small_{i}": [(f"small_{i}::t0", 90.0)] for i in range(50)}
        mixed["big"] = [(f"big::t{i}", 10.0) for i in range(500)]
        shards = sharded(mixed, [], {}, slots=50, starts={"big": 20.0})
        self.assertLessEqual(len(shards), 50)
        longest = max(shard.seconds for shard in shards)
        self.assertLessEqual(longest, test.MAX_BOUND_SHARD_SECONDS + 20.0)
        # However small its files, a shard has MAX_FILES_PER_SHARD at most
        tiny = {f"t{i}": [(f"t{i}::0", 2.0)] for i in range(500)}
        shards = sharded(tiny, [], {}, slots=20)
        self.assertEqual(len(shards), math.ceil(500 / test.MAX_FILES_PER_SHARD))
        varied = {f"med_{i}": [(f"med_{i}::0", 120.0)] for i in range(8)}
        varied |= {f"tiny_{i}": [(f"tiny_{i}::0", 1.0)] for i in range(56)}
        for packed in (shards, sharded(varied, [], {}, slots=4)):
            most = max(len(shard.tests) for shard in packed)
            self.assertLessEqual(most, test.MAX_FILES_PER_SHARD)
        # A packing that caps what a bucket holds counts what takes no time too
        sizes = [10.0, 10.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        buckets = [bucket for _, bucket in test._lpt_pack(sizes, float, 2, max_items=3)]
        packed = [size for bucket in buckets for size in bucket]
        self.assertEqual(sorted(packed), sorted(sizes))
        self.assertEqual((len(buckets), max(map(len, buckets))), (3, 3))
        # It caps the containers of both pools: with one, the pools take turns
        pool = test.Shard(100.0, {"p": ["p::0"]}, "pool")
        both = [pool, test.Shard(100.0, {"s": ["s::0"]}, "solo")]
        turns = [(1, 1, 1, 200), (1, 3, 1, 200), (2, 3, 2, 100)]
        for cap, procs, containers, seconds in turns:
            self.assertEqual(test.containers_needed(both, cap, procs), containers)
            self.assertEqual(test.wall_seconds(both, cap, procs), seconds)
            took = test.estimated(both, cap, procs)
            self.assertEqual((took.seconds, took.containers), (seconds, containers))
        # A final plan is priced as run dispatches it. With one container, each
        # class hands over once, and shards with other variables take a turn too
        handover = test.HANDOVER_SECONDS
        self.assertEqual(test.estimated(both, 1, 3).billed, 200 + 2 * handover)
        self.assertEqual(test.estimated(both, 1, 1).billed, 200 + handover)
        turn = test.Shard(100.0, {"q": ["q::0"]}, "pool", ("A",))
        taken = test.estimated([*both, turn], 1, 3)
        self.assertEqual(taken, (300, 300 + 2 * handover, 1))
        # Shards that come in waves share a container with those of the slot beside
        # theirs: 330 and 200 s on one, 190 and 180 + 170 s on the other
        waves = [test.Shard(s, {}, "pool") for s in (330, 200, 190, 180, 170)]
        billed = 330 + 350 + 2 * handover
        self.assertEqual(test.estimated(waves, 2, 2), (350, billed, 2))
        # The pools share it by their work, as for all of test/: 960 pool shards
        # and 139 solo ones under 160. A pool on its own has all of it
        split = test.split_cap(960, 139, 203_128.0, 32_591.0, 160, 3)
        self.assertEqual(split, (108, 52))
        self.assertEqual(test.split_cap(600, 0, 100_000.0, 0.0, 160, 3), (160, 0))
        self.assertEqual(test.split_cap(0, 200, 0.0, 50_000.0, 160, 3), (0, 160))
        # A cap that doesn't bind changes nothing of the plan
        names = [f"f{i}" for i in range(10)]
        files = {n: [f"test/{n}.py::T::t{j}" for j in range(18)] for n in names}
        history = measurements({nid: 10.0 for ids in files.values() for nid in ids})
        found = listings(files)
        size = run.resources("L4", 4, 16384)
        plans = [
            test.plan(found, size, 3, cap, history, auto=False, rate=rate)[0]
            for cap in (160, None)
        ]
        capped, free = ([shard.seconds for shard in plan] for plan in plans)
        self.assertEqual(capped, free)

    @parametrize(
        "gpu,number,seconds,expected",
        [
            (None, 80, 155, 1),
            ("L4", 80, 155, 2),
            ("L4", 200, 155, 5),
            ("L4", 80, 140, None),
        ],
    )
    def test_auto_containers(
        self, gpu: str | None, number: int, seconds: int, expected: int | None
    ) -> None:
        names = {"a": [f"a::{i}" for i in range(number)], "b": ["b::0"]}
        found = listings(names)
        timings = measurements({**dict.fromkeys(names["a"], 10), "b::0": seconds})
        size = run.resources(gpu, 8, 32768)
        procs = test.at_once(size, quiet=True)
        rate = Decimal(1)

        def plan(cap: int | None, auto: bool) -> tuple[list[test.Shard], int | None]:
            return test.plan(found, size, procs, cap, timings, auto=auto, rate=rate)

        free, limit = plan(None, False)
        self.assertIsNone(limit)
        shards, cap = plan(None, True)
        self.assertEqual(cap, expected)
        self.assertCountEqual(
            [nid for shard in shards for nid in shard.nodeids()], [*names["a"], "b::0"]
        )
        if cap is None:
            self.assertEqual(shards, free)
        else:
            self.assertLessEqual(test.containers_needed(shards, None, procs), cap)
            self.assertLess(
                test.priced(shards, rate, procs), test.priced(free, rate, procs)
            )
            self.assertLessEqual(
                test.wall_seconds(shards, cap, procs),
                1.05 * test.wall_seconds(free, None, procs),
            )
        self.assertEqual(plan(1, False)[1], 1)

    @parametrize("isolated", [1, 2])
    def test_auto_containers_direct(self, isolated: int) -> None:
        batch = [f"a::{i}" for i in range(80)]
        direct = {f"c{i}": [f"c{i}::named"] for i in range(isolated)}
        found = listings({"a": batch, "b": ["b::slow"]}, direct)
        ids = [*batch, *(tests[0] for tests in direct.values())]
        timings = measurements({**dict.fromkeys(ids, 10), "b::slow": 155})
        size, rate = run.resources("L4", 8, 32768), Decimal(1)
        shards, cap = test.plan(found, size, 3, None, timings, auto=True, rate=rate)
        # Each named test needs its own container, however little work it adds.
        self.assertEqual(cap, 2 + isolated)
        self.assertEqual(test.shard_caps(shards, cap, 3), (2, isolated))
        self.assertEqual(test.containers_needed(shards, None, 3), cap)
        self.assertEqual(test.wall_seconds(shards, cap, 3), 168)

    def test_auto_containers_partial_occupancy(self) -> None:
        durations = [10, 10, 10, 70, 120, 120, 190, 240, 240]
        ids = [f"test/f{i}.py::test_x" for i in range(len(durations))]
        found = listings({f"f{i}": [nid] for i, nid in enumerate(ids)})
        size = run.resources("L4", 4, 16384)
        timings = measurements(dict(zip(ids, durations)))
        rate = Decimal(3600)
        shards, cap = test.plan(found, size, 3, None, timings, auto=True, rate=rate)
        # The last container only runs one short file. Packing it into the others
        # would extend their lifetime by more than the cost of that container.
        self.assertIsNone(cap)
        self.assertEqual(test.priced(shards, rate, 3), 248 + 128 + 18 + 3 * 15)
        self.assertEqual(test.priced(shards[:1], rate, 3), 248 + 15)

    @parametrize("limit,parts", [(None, 6), (0, 4), (2, 4)])
    def test_auto_containers_fill_slots(self, limit: int | None, parts: int) -> None:
        ids = [f"test/a.py::test_{i}" for i in range(48)]
        found = listings({"a": ids})
        timings = measurements(dict.fromkeys(ids, 10))
        resources = run.resources("L4", 4, 16384)
        rate = Decimal(3600)
        auto = limit is None
        shards, cap = test.plan(
            found, resources, 3, limit or None, timings, auto=auto, rate=rate
        )
        self.assertCountEqual([nid for s in shards for nid in s.nodeids()], ids)
        self.assertEqual(len(shards), parts)
        self.assertEqual(test.containers_needed(shards, cap, 3), 2)
        wall = 88 if limit is None else 128
        self.assertEqual(test.wall_seconds(shards, cap, 3), wall)
        self.assertEqual(test.priced(shards, rate, 3), 2 * (wall + 15))

    def test_auto_containers_mixed(self) -> None:
        shared = [f"a::{i}" for i in range(80)]
        timings = measurements(
            {**dict.fromkeys(shared, 10), "a::serial": 500, "b::named": 10}
        )
        a, b = (("A", "1"),), (("B", "1"),)  # variables of ramjet's
        kept, named = {"a": [*shared, "a::serial"]}, {"b": ["b::named"]}
        found = listings(kept, named, serial={"a": {"a::serial"}}, envs={"b": b})
        extra = test.Shard(10, {"a": ["a::extra"]}, "solo", a)
        shards, cap = test.plan(
            found,
            run.resources("L4", 4, 16384),
            3,
            None,
            timings,
            auto=True,
            rate=Decimal(1),
            extra_shards=[extra],
        )
        # A long serial test leaves room for a second wave in the time budget.
        # Automatic sizing still leaves room to start every shard at once.
        self.assertEqual(cap, 5)
        self.assertEqual(test.shard_caps(shards, cap, 3), (2, 3))
        pool, solo = test.by_pool(shards)
        self.assertEqual(len(pool), 6)
        self.assertCountEqual([nid for s in pool for nid in s.nodeids()], shared)
        self.assertCountEqual(
            [(s.nodeids(), s.env) for s in solo],
            [(["a::serial"], ()), (["a::extra"], a), (["b::named"], b)],
        )
        # Only the tests that run as named have no listing behind them
        unlisted = [s.nodeids() for s in shards if not s.collected]
        self.assertEqual(unlisted, [["b::named"]])

    def test_run_pools(self) -> None:
        queues = mock.patch.object(test.modal, "Queue").start()
        mock.patch.object(progress, "POLL_SECONDS", 0.01).start()
        self.addCleanup(mock.patch.stopall)
        queues.ephemeral.return_value.__enter__.return_value.get_many.return_value = []
        order: list[str] = []  # the pools, as each starts on its shards and ends

        def pool_of(name: str) -> Any:
            """Stands in for a pool's class on Modal: its shards come back at once."""
            workers = mock.MagicMock()
            method = workers.return_value.run
            method.get_current_stats.return_value.num_total_runners = 2

            def starmap(calls: Any, **options: Any) -> Any:
                order.append(name)
                yield from (result(number, container=name) for number, *_ in calls)
                order.append(name)

            method.starmap.side_effect = starmap
            return workers

        def ran(shards: list[Any], cap: int, procs: int, same: bool = False) -> Any:
            """The state of a run of the shards, and its pools' methods."""
            pool = pool_of("pool")
            solo = pool if same else pool_of("solo")
            meter = progress.Meter("L4", Decimal("1.00"))
            state = progress.Running(meter, shards, max_containers=cap, procs=procs)
            back = test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state)
            numbers = list(range(1, len(shards) + 1))
            self.assertEqual(sorted(shard["shard"] for shard in back), numbers)
            return state, pool.return_value.run, solo.return_value.run

        # The pools run at once, each on its own shards. Those of the concurrent
        # pool are told how many share a container
        shards = [test.Shard(10.0, {"a": ["a::1"]}, "pool")]
        shards += [test.Shard(5.0, {"b": ["b::1"]}, "solo")]
        _, *methods = ran(shards, cap=4, procs=2)
        told = [method.starmap.call_args.kwargs["kwargs"] for method in methods]
        self.assertEqual(told, [{"threads": 4, "slots": 2}, {"threads": 4}])
        self.assertEqual([method.starmap.call_count for method in methods], [1, 1])
        # A cap that binds is split between them
        many = [test.Shard(100.0, {f"p{i}": [f"p{i}::0"]}, "pool") for i in range(12)]
        many += [test.Shard(100.0, {f"s{i}": [f"s{i}::0"]}, "solo") for i in range(6)]
        for method in ran(many, cap=4, procs=3)[1:]:
            method.autoscaler.update.assert_called_once_with(max_containers=2)
        legacy = mock.Mock(spec=["run", "update_autoscaler"])
        legacy.run = mock.Mock(spec=["update_autoscaler"])
        test._set_max_containers(legacy, 7)
        legacy.update_autoscaler.assert_called_once_with(max_containers=7)
        legacy.run.update_autoscaler.assert_not_called()
        # The selected cap also reaches a fleet booted with no limit for collection.
        _, pool, _ = ran(many[:12], cap=3, procs=3)
        pool.autoscaler.update.assert_called_once_with(max_containers=3)
        _, _, solo = ran(many[12:], cap=2, procs=3)
        solo.autoscaler.update.assert_called_once_with(max_containers=2)
        # With one container, the pools take turns
        del order[:]
        ran(shards, cap=1, procs=3)
        self.assertEqual(order, ["pool", "pool", "solo", "solo"])
        # A pool whose results stop coming loses its shards, and the other's still run
        pool, solo = pool_of("pool"), pool_of("solo")
        pool.return_value.run.starmap.side_effect = OSError("gone")
        meter = progress.Meter("L4", Decimal("1.00"))
        state = progress.Running(meter, shards, max_containers=1, procs=3)
        lost, back = test.run(test.Fleet(solo, pool, ""), {"threads": 4}, state)
        self.assertIsInstance(lost, OSError)
        self.assertEqual((back["shard"], state.back), (2, [lost, back]))
        # Without a concurrent pool, the shards are one pool's: its containers
        # are counted once, if Modal was asked for them before the shards were back
        state, method, _ = ran(shards, cap=4, procs=1, same=True)
        self.assertEqual(method.starmap.call_count, 1)
        self.assertEqual(method.starmap.call_args.kwargs["kwargs"], {"threads": 4})
        self.assertLessEqual(state.meter.at("running"), 2)

    def test_targets(self) -> None:
        a = "test/a.py"
        # The node ids named in a file are its selection's, each once: none goes
        # for how another reads, as a test's would for its class, or one
        # parametrization's for another that starts as it does
        named = [f"{a}::Cls::test_1[x]", f"{a}::Cls", f"{a}::Cls::test_1"]
        named += [f"{a}::Cls::test_1[x][y]", f"{a}::Cls"]
        table = dict.fromkeys(test.Origin, ())
        (by_id,) = test.selections([test.Asked("a", None, tuple(named))], table)
        self.assertEqual(by_id.targets, tuple(named[:4]))
        # A node id names one test, a :: in its name or not, or a class or a file
        cuspy = "test/profiler/test_cuspy.py::TestCuspyRecordsCUDA::test_cuspy_external_correlation_not_started"
        tests = [
            cuspy,
            "test/test_nn.py::TestNN::testBroadcast",
            "test/test_nn.py::Outer::Inner::test_nested",
            "test/test_foo.py::test_standalone[1]",
            "test/test_nn.py::TestNN::test_param[a::b]",
            "test/a.py::TestA::testFoo_at::kCPU",
            "test/test_a.py::test_fn_at::kCPU",
        ]
        ser, ops = "test/test_serialization.py::TestSerialization", "test/test_ops.py"
        others = [ops, ser, "test/test_nn.py::Outer::Inner"]
        self.assertEqual([t for t in tests if not test.is_qualified_test(t)], [])
        self.assertEqual([t for t in others if test.is_qualified_test(t)], [])
        # pytest's arguments that can leave tests out, and those that can't
        filters = [["-k", "linear"], ["-klinear"], ["-m", "not slow"], ["--lf"]]
        filters += [["-p", "my_plugin"], ["--deselect=test/a.py::test_x"]]
        filters += [["--hw-classification", "CUDA"]]
        shows = [[], ["-s", "-vv"], ["--tb=short", "-x"], ["-rfEX"], ["-rp"], ["--pdb"]]
        self.assertEqual([args for args in filters if not test.filters_tests(args)], [])
        self.assertEqual([args for args in shows if test.filters_tests(args)], [])
        # Your variables under which tests don't run as ramjet reads them stop it,
        # unless they are 0
        whys = {"PYTORCH_TEST_RERUN_DISABLED_TESTS": "in that mode"}
        whys["PYTORCH_TEST_DO_NOT_USE_PYTEST"] = "in that mode"
        whys["PYTORCH_COLLECT_EXPECT"] = "a failing test would pass"
        whys["PYTORCH_OPCHECK_ACCEPT"] = "a failing test would pass"
        whys["PYTORCH_COMPARE_XLA"] = whys["PYTORCH_COMPARE_TEXT"] = "run no test"
        whys["PYTORCH_MULTIGPU_SELECTION_COUNT_FILE"] = "its file gets"
        for name, why in whys.items():
            for value in ("1", ""):
                with self.subTest(name=name, value=value), exits(self, why):
                    test.check_env({name: value})
        test.check_env(dict.fromkeys(whys, "0") | {"PYTORCH_TEST_WITH_SLOW": "1"})
        # Tests named in full run without collecting their file. Unless something
        # could leave one out, or make several of one: pytest's arguments, your
        # variables, or pytest's own parametrization, which a test without its
        # brackets may have
        transforms = "test/distributions/test_transforms.py::test_inv_shape_cache"
        named = {"profiler/test_cuspy": [cuspy]}
        asked = {"test_serialization": [ser], "test_ops": [ops]}
        asked["distributions/test_transforms"] = [transforms]
        bare = dict.fromkeys(test.Origin, ())  # no defaults of ramjet's

        def chosen(names: dict[str, list[str]]) -> list[test.Selection]:
            """A selection for each file: of its node ids, or of the file."""
            files = [
                test.Asked(name, None, tuple(ids))
                if "::" in ids[0]
                else test.Asked(name, test.Origin.FILE)
                for name, ids in names.items()
            ]
            return test.selections(files, bare)

        direct, collected = test.partition(chosen(named | asked), False)
        split = [s.name for s in direct], [s.name for s in collected]
        self.assertEqual(split, (list(named), list(asked)))
        bracketed = {"distributions/test_transforms": [f"{transforms}[ExpTransform]"]}
        in_full = chosen(bracketed)
        self.assertEqual(test.partition(in_full, False), (in_full, []))
        self.assertEqual(test.partition(chosen(named), True), ([], chosen(named)))
        # --no-periodic's marker joins the one among pytest's arguments
        marker = test.EXCLUDE_PERIODIC_MARKER
        self.assertEqual(test.with_marker(["-v"], marker), ["-v", "-m", marker])
        for args in (["-m", "cuda", "-v"], ["-mcuda", "-v"]):
            joined = ["-v", "-m", f"(cuda) and ({marker})"]
            self.assertEqual(test.with_marker(args, marker), joined)
        # The node ids of a file that also runs whole are a selection of their own,
        # without the defaults that the file's has, and name the file's
        node = "test/test_torch.py::TestCPU::test_x"
        alone = "test/test_a.py::TestA::test_y"
        covered, on_its_own, by_id = test.Origin
        cuda = (("PYTORCH_TESTING_DEVICE_ONLY_FOR", "cuda"),)
        generic = ("PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION", "GENERIC")
        table = {covered: (*cuda, generic), on_its_own: cuda, by_id: ()}
        files = [test.Asked("test_torch", covered, (node, f"{node}[a]"))]
        files += [test.Asked("test_a", None, (alone, alone))]  # named twice
        files += [test.Asked("test_nn", on_its_own)]
        files += [test.Asked("test_b", on_its_own, (alone,))]
        expected = [test.Selection(0, "test_torch", covered, (), table[covered])]
        both = node, f"{node}[a]"  # no name goes for how another reads
        expected += [test.Selection(1, "test_torch", by_id, both, (), whole=0)]
        expected += [test.Selection(2, "test_a", by_id, (alone,), ())]
        expected += [test.Selection(3, "test_nn", on_its_own, (), cuda)]
        expected += [test.Selection(4, "test_b", on_its_own, (), cuda)]
        expected += [test.Selection(5, "test_b", by_id, (alone,), (), whole=4)]
        self.assertEqual(test.selections(files, table), expected)
        paths = [selection.file for selection in expected[2:4]]
        self.assertEqual(paths, ["test/test_a.py", "test/test_nn.py"])
        self.assertEqual([s.named for s in expected], [False, *[True] * 5])
        # The paths are resolved once for machines of both kinds: each has the
        # selections of its own defaults
        for gpu, envs in ((None, [(), ()]), ("L4", [table[covered], ()])):
            chosen_there = test.selections(files[:1], test.default_env({}, gpu, []))
            self.assertEqual([selection.env for selection in chosen_there], envs)

    def test_identity(self) -> None:
        # How torchci identifies a test: by its file, innermost class and name,
        # which a :: may be part of
        identities = {
            "test/a.py::Outer::Inner::test_fn[x::y]": ("Inner", "test_fn[x::y]"),
            "test/a.py::test_fn_at::kCPU": ("", "test_fn_at::kCPU"),
            "test/a.py::TestA::testFoo_at::kCPU": ("TestA", "testFoo_at::kCPU"),
        }
        for nodeid, named in identities.items():
            self.assertEqual(worker.identity(nodeid), ("test/a.py", *named))
        # What pytest's command line can name: no test with a :: in its own name,
        # or with a line break
        named = [nid for nid in identities if worker.expressible(nid)]
        self.assertEqual(named, ["test/a.py::Outer::Inner::test_fn[x::y]"])
        self.assertFalse(worker.expressible("test/a.py::TestA::test_fn[1\n2]"))
        self.assertFalse(worker.expressible("test/a.py::TestA::test_fn[\0]"))  # no argv

    def test_absent(self) -> None:
        # Which names of a shard no test has, from what its pytest processes noted.
        # A process says so of ids that it was to keep, once its tests are collected
        file = "test/test_a.py"
        a, b, c = (f"{file}::A::test_{n}" for n in "abc")

        def note(lacks: Any, launch: int = 1, backend: str = "", of: Any = file) -> Any:
            return {"launch": launch, "file": of, "backend": backend, "missing": lacks}

        once = [{file: {"": [a, b, c]}}]
        cases = [
            ([note([b])], [b]),
            ([note([c, b])], [b, c]),
            # ... unless another process that was to keep the name has a test for it
            ([note([b, c]), note([b])], [b]),
            # A process that could not say says nothing, as one that was handed a
            # test in its file's place. Nor does a note of no file of the shard's,
            # nor one that names what its process was not to keep
            ([], []),
            ([note(None)], []),
            ([note([b]), note(None)], [b]),
            ([note([b], of=None)], []),
            ([note([b], of="test/test_b.py")], []),
            ([note([b, f"{file}::A::test_other"])], []),
            ([note([[b]])], []),
            ([note(b)], []),
            ([{"launch": 1}], []),
        ]
        for notes, gone in cases:
            self.assertEqual(worker.absent(notes, once, {}), gone, notes)
        # The launch after one that was cut short keeps less. A process that was
        # not to keep a name says nothing of it, and one that was can still have it
        twice = [*once, {file: {"": [c]}}]
        later = [([b], []), ([b, c], []), ([b, c], [c])]
        notes = [[note(one), note(two, 2)] for one, two in later]
        gone = [worker.absent(pair, twice, {}) for pair in notes]
        self.assertEqual(gone, [[b], [b], [b, c]])
        # In a file that run_test.py runs once on each backend, a name is absent
        # only if the processes of each backend say so: three of them under mpi
        on = {file: ["nccl", "gloo"]}
        both = [note([b], backend="nccl"), note([b, c], backend="gloo")]
        self.assertEqual(worker.absent(both, once, on), [b])
        unsure = [*both[:1], note(None, backend="gloo")]
        gone = [worker.absent(notes, once, on) for notes in (both[:1], unsure)]
        self.assertEqual(gone, [[], []])
        ranks, mpi = [note([b], backend="mpi")] * 3, {file: ["mpi"]}
        self.assertEqual(worker.absent(ranks, once, mpi), [b])
        fourth = [*ranks, note([], backend="mpi")]
        self.assertEqual(worker.absent(fourth, once, mpi), [])
        # ... also where a later launch had another backend keep nothing
        cut = [*once, {file: {"nccl": [], "gloo": [b, c]}}]
        neither = [note([b, c], backend="nccl"), note([b, c], backend="gloo")]
        again = [*neither, note([], 2, "nccl"), note([b], 2, "gloo")]
        self.assertEqual(worker.absent(again, cut, on), [b])
        # A file that has no backends has one set of processes, whatever their
        # BACKEND. And a shard that was never launched has nothing to say
        self.assertEqual(worker.absent(both[:1], once, {}), [b])
        self.assertEqual(worker.absent([], [], {}), [])
        # What the first launch was told by backend stands. A later word on the
        # file's backends that leaves one of them out does not take away the test
        # that this one has, nor find a name absent that it has not spoken of
        told = [{file: {"gloo": [a, b], "nccl": [a, b]}}]
        said = [note([a, b], backend="gloo"), note([b], backend="nccl")]
        for found in ({}, {file: ["gloo"]}, {file: ["gloo", "nccl", "mpi"]}):
            self.assertEqual(worker.absent(said, told, found), [b], found)
            self.assertEqual(worker.absent(said[:1], told, found), [], found)
        # A file that was sent as one is judged on the backends that are read
        # for it and on those that its processes noted. A backend that the word
        # on the file leaves out keeps the test that it has, and one that could
        # not say leaves its names unsaid
        wide = [{file: {"": [a, b]}}]
        for found in ({}, {file: ["gloo"]}, {file: ["gloo", "nccl"]}):
            self.assertEqual(worker.absent(said, wide, found), [b], found)
        unsaid = [said[0], note(None, backend="nccl")]
        for found in ({}, {file: ["gloo"]}, {file: ["gloo", "nccl"]}):
            self.assertEqual(worker.absent(unsaid, wide, found), [], found)
        # ... and a process that has a name outweighs one of its backend that
        # says no test has it: a later process of gloo has a here
        twice = [*said, note([b], backend="gloo")]
        self.assertEqual(worker.absent(twice, wide, {file: ["gloo"]}), [b])
        self.assertEqual(worker.lacked(twice, wide)[file, "gloo"], {b})
        self.assertEqual(worker.lacked(said, wide)[file, "gloo"], {a, b})
        self.assertEqual(worker.observed(twice), {file: ["gloo", "nccl"]})
        # A file whose tests a listing found starts with each backend's own. A
        # name is absent if each backend that was to keep it says so: one that
        # was not has nothing to say of it, and one without a process has not
        # said. A name that no backend was to keep is not absent
        apart = [{file: {"nccl": [a, b], "gloo": [b, c], "mpi": []}}]
        three = {file: ["nccl", "gloo", "mpi"]}
        said = [note([a, b], backend="nccl"), note([b], backend="gloo")]
        gone = [worker.absent(notes, apart, three) for notes in (said, said[:1])]
        self.assertEqual(gone, [[a, b], [a]])
        # ... whatever is then read of the file's backends: one that leaves out
        # the backends that spoke changes nothing, nor does none at all
        self.assertEqual(worker.absent(said, apart, {file: ["mpi"]}), [a, b])
        has_b = [said[0], note([], backend="gloo")]
        gone = [worker.absent(notes, apart, {}) for notes in (said, has_b)]
        self.assertEqual(gone, [[a, b], [a]])
        # Whether pytest found no test for the target it was handed, as the notes
        # of a launch say: each of its processes ended on pytest's usage error
        # before it had chosen its tests. A launch without a note says nothing
        lost = {"status": 4, "target": a, "raised": []}
        began = {"status": 1, "count": 1, "target": a}
        launches = [([lost], True), ([lost, lost], True), ([], False)]
        launches += [([lost, began], False), ([{**lost, "status": 2}], False)]
        launches += [([{**lost, "count": 0}], False)]
        # ... and no more than that: a process that was handed something else, or
        # that raised once its session was over, is not one that only missed
        launches += [([{**lost, "target": b}], False), ([{"status": 4}], False)]
        launches += [([lost, {**lost, "raised": ["KeyError"]}], False)]
        for said, unfound in launches:
            self.assertEqual(worker.unfound(said, a), unfound, said)

    def test_held_back(self) -> None:
        # ramjet reads how a test ended from torchci's records, which name a test
        # by its file, innermost class and name. What it holds back of listings:
        a, b = "test/test_a.py::", "test/test_b.py::"
        first, second, third = (f"{a}{outer}::Inner::test_x" for outer in "ABC")
        misread, unsaid = f"{a}A::testInner::test_y", f"{a}A::test_at::kCPU"
        alike = f"{a}B::A::testInner::test_y"  # which reads as misread does
        torn, elsewhere = f"{a}A::test_p[1\n2]", f"{b}A::Inner::test_x"
        nul, wide = f"{a}A::test_z[\0]", f"{a}A::Inner::test_n\nmore"
        wider = wide.replace("::A::", "::B::")  # which reads as wide does
        parts: list[tuple[Any, ...]] = [("test_a", test.Origin.FILE, (), ())]
        parts += [("test_a", test.Origin.NODE, (f"{a}C",), (), 0)]
        parts += [("test_b", test.Origin.FILE, (), ())]
        chosen = [test.Selection(number, *part) for number, part in enumerate(parts)]
        found = listings({}, chosen=chosen)
        found[0].ids = [misread, first, unsaid, second, alike, torn, nul, wide, wider]
        found[0].odd = [misread]
        found[1].ids = [third]
        found[2].ids = [elsewhere, unsaid.replace(a, b), torn.replace(a, b)]
        found[2].ids += [nul.replace(a, b)]
        found[2].subproc = True
        unsent = test.held_back(found)
        alone = "pytest's command line cannot name it, and its file runs each test in a process of its own"
        why = {
            # a test that torchci names otherwise than its id reads
            misread: "torchci names it otherwise than its node id reads",
            # after the first, the tests that torchci gives its name: in the
            # listing, and in the listing of another selection of the file
            second: f"torchci's records cannot tell it from {json.dumps(first)}",
            # ... on one line, though the first's name has a line break
            wider: f"torchci's records cannot tell it from {json.dumps(wide)}",
            third: f"torchci's records cannot tell it from {json.dumps(first)}",
            # in a file that runs each test in a process of its own, a test that
            # pytest's command line cannot name: for a ::, a line break or a NUL
            unsaid.replace(a, b): alone,
            torn.replace(a, b): alone,
            nul.replace(a, b): alone,
        }
        self.assertEqual((unsent, list(unsent)), (why, list(why)))
        # The run's document has each reason whole, as the list does
        ended = test.tallied({wider: ("not_run", why[wider])}, {wider: None})
        self.assertEqual(ended["failures"][0]["message"], why[wider])
        # What stays, in its order. A test held back gives its name to no other:
        # alike is sent. In another file the name is another's
        kept = [[first, unsaid, alike, torn, nul, wide], [], [elsewhere]]
        self.assertEqual([result.ids for result in found], kept)

    def test_check_plan(self) -> None:
        # Before the shards are sent: each test to run is in one of them, once,
        # and no other test is
        a = "test/test_a.py::"
        one, two, same = f"{a}A::test_1", f"{a}A::test_2", f"{a}Outer::A::test_1"
        shards = [test.Shard(tests={"test_a": [nid]}) for nid in (one, two)]
        test.check_plan(shards, [one, two])
        alike = [test.Shard(tests={"test_a": [one, same]})]
        cases = [
            ([*shards, shards[1]], [one, two], f"{two} is in 2 shards, not in 1"),
            (shards[:1], [one, two], f"{two} is in 0 shards, not in 1"),
            (shards, [one], f"{two} is in 1 shard, not in 0"),
            # ... and no shard has two of a listing's tests with one torchci name
            (alike, [one, same], "shard 1 has two tests with one torchci name"),
        ]
        for planned, expected, said in cases:
            with self.assertLogs(test.log, "ERROR") as logs:
                with self.assertRaises(SystemExit) as stop:
                    test.check_plan(planned, expected)
            self.assertEqual(stop.exception.code, 1)
            self.assertIn(f"ramjet's plan is wrong: {said}", logs.output[0])
        # Tests that run as named are sent as given, two with one name too. And
        # each of two such can be in a shard of its own
        alike[0].collected = False
        test.check_plan(alike, [one, same])
        apart = [test.Shard(tests={"test_a": [nid]}) for nid in (one, same)]
        test.check_plan(apart, [same, one])

    def test_gather(self) -> None:
        def listed(index: int, name: str, seconds: float = 1.0, **how: Any) -> Any:
            """A container's answer: unless how says otherwise, a file's one test."""
            said = {"status": "ok", "reason": "", "error": "", "serial": [], "odd": []}
            said |= {"missing": [], "unchecked": [], "ids": [f"test/{name}.py::T::t"]}
            ran = {"alone": False, "forked": False, "subproc": False, "backends": []}
            took = {"seconds": seconds, "container": "ta-1"}
            return {"index": index, "name": name, **said, **took, **ran, **how}

        covered, own, by_id = test.Origin
        none: dict[str, Any] = {"ids": []}
        broke = {**none, "status": "failed", "reason": "python exited with 1"}
        unrun = {**none, "status": "excluded", "reason": "run_test.py doesn't run it"}
        typo, unsure = "test/test_typo.py::T::test_no", "test/test_quiet.py::T::test_no"
        cold = {"seconds": 4.0, "odd": ["test/test_cold.py::T::t"]}
        # Each file: how the paths ask for it, the node ids named in it, and what
        # its listing comes to
        cases: list[tuple[str, Any, tuple[str, ...], Any]] = [
            ("test_forked", own, (), {"seconds": 4.0, "forked": True}),
            ("test_cold", own, (), cold),
            ("test_slow", own, (), {"seconds": 30.0, "subproc": True}),
            ("test_failed", own, (), {**broke, "error": "no\n"}),
            ("test_partial", own, (), {**broke, "status": "partial", "ids": ["p"]}),
            ("test_typo", by_id, (typo,), {**none, "missing": [typo]}),
            ("test_quiet", by_id, (unsure,), {**none, "unchecked": [unsure]}),
            ("test_unrun", covered, (), unrun),
            ("test_named", own, (), unrun),
            ("test_under", covered, (), unrun),
            ("test_lost", own, (), None),  # in a call that Modal lost
        ]
        cases[6][3]["reason"] = "it started no pytest"
        chosen = [
            test.Selection(index, name, origin, targets, ())
            for index, (name, origin, targets, _) in enumerate(cases)
        ]
        answers = {
            index: listed(index, name, **how)
            for index, (name, _, _, how) in enumerate(cases)
            if how is not None
        }
        # pytest plugins can repeat an item. Each shard selects every copy of an ID.
        answers[0]["ids"] *= test.MIN_COLD_TESTS
        # A test named in a file that its directory covers, for the file's listing
        # to look for: and one named in the file whose call Modal lost
        check = {9: ["test/test_under.py::T::test_named"]}
        check[10] = ["test/test_lost.py::T::test_named"]
        meter = progress.Meter("L4", Decimal("1.00"))
        size = run.resources("L4", 8, None)
        gone = repr(ConnectionError("container lost"))
        ends = {"return_value": (answers, gone)}
        with mock.patch.object(test, "collect", **ends) as collect:
            with self.assertLogs(test.log, "INFO") as logs:
                workers = mock.MagicMock()
                found = test.gather(workers, size, chosen, [], meter, {}, check)
        asked = collect.call_args.args[1]
        self.assertEqual([request["index"] for request in asked], list(range(11)))
        self.assertEqual(asked[5], request(5, "test_typo", [typo]))
        self.assertEqual(asked[9], request(9, "test_under", check=check[9]))
        self.assertEqual([result.selection for result in found], chosen)
        # A file's start in a shard, from how long listing its tests took: a fork
        # of collect.py had torch imported, a process of its own did not
        start, share = test.START_SECONDS, test.COLLECT_STARTUP_RATIO
        starts = [start + share * 4.0, start, share * 30.0]
        self.assertEqual([result.start for result in found[:3]], starts)
        self.assertEqual([result.subproc for result in found[:3]], [False, False, True])
        ids = [[f"test/{name}.py::T::t"] for name, *_ in cases[:3]]
        self.assertEqual([result.ids for result in found[:3]], ids)
        # ... and the ids that torchci names otherwise, as the listing has them
        self.assertEqual([result.odd for result in found[:3]], [[], ids[1], []])
        statuses = ["ok"] * 3 + ["failed", "partial", "ok", "ok"] + ["excluded"] * 3
        self.assertEqual([result.status for result in found], [*statuses, "lost"])
        self.assertEqual(found[4].ids, ["p"])  # those of the backends that listed
        # What fails the run, for its document: each target with its status, why,
        # and the end of what a listing said. A directory leaves out a file that
        # run_test.py doesn't run: but not a test named in it, nor a file named
        gaps = [tuple(gap.values()) for result in found for gap in test.trouble(result)]
        exited, unrun_why = broke["reason"], unrun["reason"]
        failing = [
            ("test/test_failed.py", "failed", exited, "no\n"),
            ("test/test_partial.py", "partial", exited, ""),
            (typo, "missing", "no test has this name", ""),
            (unsure, "unchecked", "could not be checked: it started no pytest", ""),
            ("test/test_named.py", "excluded", unrun_why, ""),
            (check[9][0], "excluded", unrun_why, ""),
        ]
        # A file whose call Modal lost keeps its entry, with how Modal failed. Nobody
        # has looked for the names asked of it: each is unchecked
        why = "Modal lost the call that listed it"
        lost = [("test/test_lost.py", "lost", why, gone)]
        lost += [(check[10][0], "unchecked", f"could not be checked: {why}", "")]
        self.assertEqual(gaps, [*failing, *lost])
        keys = ["target", "status", "reason", "diagnostic"]
        self.assertEqual(list(test.trouble(found[3])[0]), keys)
        said = [f"collecting {target} failed: {why}" for target, _, why, _ in failing]
        said[0] += "\nno"
        said += ["left out 1 file that run_test.py doesn't run on L4"]
        self.assertEqual([record.getMessage() for record in logs.records], said)
        # With no test at all, the files that were listed are counted
        with mock.patch.object(test, "collect", return_value=({7: answers[7]}, "")):
            with self.assertLogs(test.log, "INFO") as logs:
                test.gather(mock.MagicMock(), size, chosen[7:8], [], meter)
        self.assertEqual(logs.records[0].getMessage(), "found 0 tests in 1 file")

    def test_container_env(self) -> None:
        only = "PYTORCH_TESTING_DEVICE_ONLY_FOR"
        exclude = "PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"
        cuda, generic = {only: "cuda"}, {exclude: "GENERIC"}
        covered, on_its_own, by_id = test.Origin

        def env(environ: dict[str, str], gpu: str | None = "L4", args: Any = ()) -> Any:
            """ramjet's variables for a file of a directory, and for one named on
            its own. A node id gets none."""
            table = test.default_env(test.container_env(environ), gpu, args)
            self.assertEqual((list(table), table[by_id]), (list(test.Origin), ()))
            return dict(table[covered]), dict(table[on_its_own])

        # Of your variables, those that torch and its tests read, but for secrets
        # and for the modes ramjet runs no tests in, which a 0 could switch on
        yours = {"PYTORCH_TEST_WITH_SLOW": "1", "TORCH_LOGS": "+dynamo"}
        others = {"PATH": "/bin", "TORCH_TCPSTORE_TLS_KEY": "secret"}
        others |= dict.fromkeys(test.MODES, "0")
        self.assertEqual(test.container_env(yours | others), yours)
        self.assertEqual(env(yours | others, gpu=None), ({}, {}))
        # On a GPU, CUDA CI's defaults: a directory's files run without their CPU
        # tests and their GENERIC classes, which a file named on its own keeps
        self.assertEqual(env({}), (cuda | generic, cuda))
        self.assertEqual(list(env({})[0]), [only, exclude])  # by name
        # Your own value takes a default's place, an empty one too
        for value in ("", "cpu"):
            self.assertEqual(env({only: value, exclude: value}), ({}, {}))
        self.assertEqual(env({only: ""}), (generic, {}))
        self.assertEqual(env({exclude: ""}), (cuda, cuda))
        except_for = {"PYTORCH_TESTING_DEVICE_EXCEPT_FOR": "cuda"}
        self.assertEqual(env(except_for), (generic, {}))
        # The GENERIC classes stay where CI keeps them, or pytest is told which run
        keeps = [({}, ["--hw-classification", "GENERIC"])]
        keeps += [({}, ["--hw-classification=GENERIC"])]
        keeps += [({}, ["--rerun-disabled-tests"])]
        keeps += [({"PYTORCH_TEST_WITH_SLOW_GRADCHECK": "1"}, [])]
        for yours, args in keeps:
            self.assertEqual(env(yours, args=args), (cuda, cuda))
        # In a container, a shard runs with the container's variables and ramjet's
        # for its tests. In the place of Modal's PYTHONPATH, it has the directory
        # that holds ramjet's plugin for pytest and nothing else
        there = {"PYTHONPATH": "/root", "PYTORCH_TEST_WITH_SLOW": "1"}
        with mock.patch.dict(os.environ, there, clear=True):
            kept, plain = worker.environ(cuda), worker.environ()
        self.assertEqual({**plain, **cuda}, kept)
        ramjets = {"PYTORCH_TEST_WITH_SLOW": "1", "PYTHONPATH": worker.PLUGIN_DIR}
        self.assertEqual(plain, ramjets)

    def test_kill_tree_kills_nested_session_grandchild(self) -> None:
        if not Path("/proc").is_dir():
            self.skipTest("Linux /proc required")
        for hard_root in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                grandchild_pid_file = Path(tmp) / "grandchild.pid"
                grandchild_code = (
                    "import signal, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "signal.signal(signal.SIGINT, signal.SIG_IGN); "
                    "time.sleep(120)"
                )
                child_code = (
                    "import signal, subprocess, sys, time; "
                    "from pathlib import Path; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    f"p = subprocess.Popen([sys.executable, '-c', {grandchild_code!r}], "
                    "start_new_session=True); "
                    f"Path({str(grandchild_pid_file)!r}).write_text(str(p.pid)); "
                    "time.sleep(120)"
                )
                proc = subprocess.Popen(
                    [sys.executable, "-c", child_code], start_new_session=True
                )
                deadline = time.monotonic() + 10
                while not grandchild_pid_file.exists():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.05)
                grandchild_pid = int(grandchild_pid_file.read_text())
                status, _ = worker.kill_tree(proc, grace=0.2, hard_root=hard_root)
                self.assertNotEqual(os.waitstatus_to_exitcode(status), 0)
                gone(self, grandchild_pid)


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipUnless(HAS_MODAL, "needs modal")
@instantiate_parametrized_tests
class TestShard(TestCase):
    """What a container makes of a shard that goes wrong. SHARD stands in for
    run_test.py, and a test gets 2 s."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve() / "pytorch"
        (self.root / "test/test-reports").mkdir(parents=True)
        (self.root / "test/run_test.py").write_text(SHARD)
        (self.root / "test" / worker.DISABLED_FILE).write_text("{}")
        # ramjet's plugin, where a container's test processes import it from
        plugin = self.root.parent / "plugin"
        plugin.mkdir()
        shutil.copyfile(serial.__file__, plugin / f"{worker.PLUGIN}.py")
        there = {"ROOT": str(self.root), "TELL_SECONDS": 0.1, "GPU_MEMORY": "true"}
        there |= {"TEST_TIMEOUT_SECONDS": 2, "SLOW_TEST_TIMEOUT_SECONDS": 6}
        there["PLUGIN_DIR"] = str(plugin)
        for patcher in [
            mock.patch.multiple(worker, **there),
            mock.patch.object(worker.modal, "Queue"),
            mock.patch.dict(os.environ),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("PYTORCH_TEST_WITH_SLOW", None)

    def run_shard(
        self, tests: Any, given: Any = None, lists: Any = None, **env: str
    ) -> tuple[Any, str, dict[str, str]]:
        """A shard's answer, what it printed, and how each of its tests ended: but
        for the names that no test has, as its processes say. given has ramjet's
        variables for the shard, lists what each backend of a file keeps, where a
        listing found the file's tests, and env the variables of the container."""
        started = worker.Worker()
        started.fetched = True  # CI's list of disabled tests, which setUp put in place
        with mock.patch.dict(os.environ, env):
            ran = started.run(1, tests, "qu-1", lists or {}, 2, [], env=given)
        sent = sorted({n for ids in tests.values() for n in ids} - set(ran["missing"]))
        more = {"notes": ran["notes"], "backends": ran.get("backends")}
        more |= {"launches": ran["launches"], "retried": ran.get("retried", ())}
        more |= {"lacks": ran.get("lacks"), "unread_logs": ran.get("unread_logs", ())}
        more["collected"] = all(file in (lists or {}) for file in tests)
        seen: set[str] = set()
        verdicts = test.outcomes(ran["reports"], sent, lists=lists, seen=seen, **more)
        shard = test.Shard(60.0, tests)
        errors = test.shard_errors(ran, shard, verdicts, seen, "")
        self.wrong = [error["message"] for error in errors]
        ended = {nodeid: outcome for nodeid, (outcome, _) in verdicts.items()}
        return ran, gzip.decompress(ran["output"]).decode(), ended

    WELL = [("exited", 0)]  # one launch, which exits 0

    @staticmethod
    def ends(ran: Any) -> list[tuple[str, int | None]]:
        """How each launch of a shard ended, with its exit code."""
        return [(how["end"], how["code"]) for how in ran["launches"]]

    def launches(self) -> list[list[str]]:
        """The arguments of each launch of run_test.py."""
        lines = (self.root / "launches").read_text().splitlines()
        return [json.loads(line) for line in lines]

    def kept(self) -> list[Any]:
        """What the test processes of each launch were to keep, by file and backend."""
        lines = (self.root / "kept").read_text().splitlines()
        return [json.loads(line) for line in lines]

    def envs(self) -> list[list[Any]]:
        """Each launch's files, then what it has of RAMJET_ONE, RAMJET_TWO and the
        device target, since the last time this was asked."""
        lines = (self.root / "envs").read_text().splitlines()
        (self.root / "envs").unlink()
        return [json.loads(line) for line in lines]

    def test_env(self) -> None:
        # ramjet's variables for a shard are that shard's: of two that a container
        # runs at once, each launch has its own, and neither the other's
        one, two = {"RAMJET_ONE": "1"}, {"RAMJET_TWO": "2"}
        a, b = ({f"test_{n}": [f"test/test_{n}.py::T::test_good"]} for n in "ab")
        started = worker.Worker()
        started.fetched = True
        together = mock.patch.dict(os.environ, STUB_TOGETHER="1")
        with together, ThreadPoolExecutor() as pool:
            shards = [(1, a, one), (2, b, two)]
            runs = [
                pool.submit(started.run, n, tests, "qu-1", {}, 2, [], env=env)
                for n, tests, env in shards
            ]
            self.assertEqual([self.ends(run.result()) for run in runs], [self.WELL] * 2)
        had = [["test_a"], "1", None, None], [["test_b"], None, "2", None]
        self.assertCountEqual(self.envs(), had)
        self.assertNotIn("RAMJET_ONE", os.environ)
        # They stay for the launch that follows another, after a test that hangs
        hang, after = (f"test/test_a.py::T::test_{n}" for n in ("hang", "after"))
        ran, _, ended = self.run_shard({"test_a": [hang, after]}, one)
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        self.assertEqual(ended[after], "passed")
        self.assertEqual(self.envs(), [[["test_a"], "1", None, None]] * 2)
        # Of the container's own, only the device target goes, where the test that
        # it names is not there: the launch after it generates every device's tests
        node = "test/test_a.py::TCPU::test_good_cpu"
        target = node.removeprefix("test/")
        device = {worker.DEVICE_TARGET: target, "STUB_DEVICE_MISS": "1"}
        ran, _, ended = self.run_shard({"test_a": [node]}, one, **device)
        self.assertEqual(self.ends(ran), [("missed", 1), ("exited", 0)])
        self.assertEqual(ended, {node: "passed"})
        first, again = [["test_a"], "1", None, target], [["test_a"], "1", None, None]
        self.assertEqual(self.envs(), [first, again])

    def test_disabled_list(self) -> None:
        # The download of CI's disabled tests gets an empty directory, and only a
        # list of them leaves it for where the test files read it: what was there
        # goes, whatever the download wrote, or if it wrote nothing
        place = self.root / "test" / worker.DISABLED_FILE
        write = f"import sys; open(sys.argv[1] + '/{worker.DISABLED_FILE}', 'w').write"
        lists = ['{"test_a (A)": ["an issue", ["linux"]]}', "{}"]
        others = ['{"test_a (A)": "an issue"}', '{"test_a (A)": ["an issue", [null]]}']
        others += ["[]", "{", None]
        for text in (*lists, *others):
            place.write_text("stale")
            fetch = "pass" if text is None else f"{write}({text!r})"
            with mock.patch.object(worker, "DISABLED", fetch):
                self.assertEqual(worker.fetch_disabled(), text in lists)
            now = place.read_text() if place.exists() else None
            self.assertEqual(now, text if text in lists else None)
        self.assertEqual([path.name for path in self.root.iterdir()], ["test"])
        # ... and a download that can't put it there is one that failed
        place.mkdir()
        with mock.patch.object(worker, "DISABLED", f"{write}('{{}}')"):
            self.assertFalse(worker.fetch_disabled())
        place.rmdir()
        # A shard of a container that has no list runs without it, and says so
        tests = {"test_a": ["test/test_a.py::A::test_good"]}
        with mock.patch.object(worker, "DISABLED", "pass"):
            ran = worker.Worker().run(1, tests, "qu-1", {}, 2, [])
        self.assertIs(ran["disabled_list"], False)
        self.assertIn(b"without CI's list", gzip.decompress(ran["output"]))
        self.assertNotIn(worker.DISABLED_LIST, self.launches()[0])
        # ... also when your own arguments name the list
        with mock.patch.object(worker, "DISABLED", "pass"):
            ran = worker.Worker().run(1, tests, "qu-1", {}, 2, [worker.DISABLED_LIST])
        self.assertIs(ran["disabled_list"], False)

    @parametrize("change", ["drop", "make"])
    def test_disabled_list_at_each_launch(self, change: str) -> None:
        # A few test files fetch the list themselves, so each launch of a shard goes
        # by what is in place as it starts: here the first launch changes that, and
        # ends without the test that pytest was handed, so that a second follows
        place = self.root / "test" / worker.DISABLED_FILE
        if change == "make":
            place.unlink()
        good = "test/test_a.py::ACPU::test_good_cpu"
        stub = {worker.DEVICE_TARGET: good.removeprefix("test/"), "STUB_LIST": change}
        stub["STUB_DEVICE_MISS"] = "1"
        ran, printed, ended = self.run_shard({"test_a": [good]}, **stub)
        self.assertEqual(self.ends(ran), [("missed", 1), ("exited", 0)])
        self.assertEqual(ended, {good: "passed"})
        there = (self.root / "listed").read_text().split()
        listed = [worker.DISABLED_LIST in launch for launch in self.launches()]
        expected = [True, False] if change == "drop" else [False, True]
        self.assertEqual(there, [str(int(had)) for had in expected])
        self.assertEqual(listed, expected)
        # ... and the shard says that one of them went without
        self.assertIs(ran["disabled_list"], False)
        self.assertEqual(printed.count("[ramjet] without CI's list"), 1)

    @parametrize("first,again", [(True, None), (False, True), (False, False)])
    def test_disabled_list_once(self, first: bool, again: bool | None) -> None:
        # Shards that start together wait for the container's one download, which
        # the first of them tries once more if it failed
        place = self.root / "test" / worker.DISABLED_FILE
        place.unlink()
        tries = []

        def fetch(*args: Any) -> bool:
            tries.append(args)
            if again:
                place.write_text("{}")
            return bool(again)

        class Gate:
            """Stands in for the lock, and says when a shard has come to it."""

            def __init__(self) -> None:
                self.lock, self.came = threading.Lock(), threading.Semaphore(0)

            def __enter__(self) -> None:
                self.came.release()
                self.lock.acquire()

            def __exit__(self, *exc: object) -> None:
                self.lock.release()

        gate = Gate()
        started = worker.Worker()
        started.disabled = Future()
        tests = {"test_a": ["test/test_a.py::A::test_good"]}
        patched = mock.patch.multiple(worker, fetch_disabled=fetch, _FETCH_LOCK=gate)
        with patched, ThreadPoolExecutor() as pool:
            sent = [(n, tests, "qu-1", {}, 2, []) for n in (1, 2)]
            shards = [pool.submit(started.run, *call) for call in sent]
            try:
                # Both have come to wait, and neither has launched anything
                came = [gate.came.acquire(timeout=10) for _ in shards]
                launched = (self.root / "launches").exists()
                self.assertEqual((came, launched), ([True, True], False))
                if first:
                    place.write_text("{}")
            finally:
                started.disabled.set_result(first)
            ran = [shard.result() for shard in shards]
        self.assertEqual(len(tries), 0 if first else 1)
        listed = first or bool(again)
        self.assertEqual(["disabled_list" not in shard for shard in ran], [listed] * 2)
        there = (self.root / "listed").read_text().split()
        flagged = [worker.DISABLED_LIST in launch for launch in self.launches()]
        self.assertEqual((there, flagged), ([str(int(listed))] * 2, [listed] * 2))

    def test_missing_name(self) -> None:
        # A shard's tests are no targets of pytest's: ramjet's plugin keeps each test
        # process to them. So a name that no test has ends nothing. The other tests
        # run, and the process says that it has no test of that name
        good, missing = (f"test/test_a.py::A::test_{n}" for n in ("good", "missing"))
        tests = {"test_a": [good, missing]}
        ran, _, ended = self.run_shard(tests)
        self.assertEqual((self.ends(ran), ran["missing"]), (self.WELL, [missing]))
        self.assertEqual(ended, {good: "passed"})
        (launch,) = self.launches()
        ours = [arg for arg in launch if arg.startswith(("--pytest-", "--nodeid-"))]
        self.assertEqual(ours, [])
        self.assertEqual(self.kept(), [{"test/test_a.py": {"": [good, missing]}}])
        # What the process noted, as the container returns it
        (note,) = ran["notes"]
        said = {"launch": 1, "file": "test/test_a.py", "backend": "", "target": None}
        said |= {"retry": False, "missing": [missing], "first": good, "count": 1}
        said |= {"status": 0, "raised": [], "repeats": False}
        self.assertEqual({key: note[key] for key in said}, said)
        self.assertEqual(worker.report_of(note), next(iter(ran["reports"])))
        self.assertEqual(Path(note["report"]).parent.name, "1")
        self.assertEqual(set(note) - set(said), {"pid", "report"})
        # A process that left no note has not said so: the name counts as a test,
        # which did not run
        ran, _, ended = self.run_shard(tests, STUB_NO_NOTES="1")
        self.assertEqual((ran["notes"], ran["missing"]), ([], []))
        self.assertEqual(ended, {good: "passed", missing: "not_run"})
        # A failure is the shard's own, and launches nothing again
        (self.root / "launches").unlink()
        ran, _, _ = self.run_shard(tests, STUB_CRASH="1")
        self.assertEqual((self.ends(ran), len(self.launches())), ([("exited", 1)], 1))

    def test_device_target_retry(self) -> None:
        # The one test of a run is pytest's target, in a process that generates no
        # other device test. Where pytest finds no test for it, it ends before it
        # has collected any: once more then, with neither the target nor the
        # variable, so that ramjet's plugin says whether a test has the name
        node = "test/test_a.py::ACPU::test_good_cpu"
        tests = {"test_a": [node]}
        target = node.removeprefix("test/")
        env = {worker.DEVICE_TARGET: target}
        ran, printed, ended = self.run_shard(tests, STUB_DEVICE_MISS="1", **env)
        self.assertEqual(self.ends(ran), [("missed", 1), ("exited", 0)])
        self.assertEqual((ended, ran["missing"]), ({node: "passed"}, []))
        self.assertIn("[ramjet] retrying full device generation", printed)
        first, again = self.launches()
        at = first.index("--") + 1
        self.assertEqual(first[at : at + 2], ["--pytest-single-test", target])
        self.assertNotIn("--pytest-single-test", again)
        had = [["test_a"], None, None, target], [["test_a"], None, None, None]
        self.assertEqual(self.envs(), list(had))
        # Each launch's process left a note: the first was handed the test, and
        # ended on pytest's usage error with nothing collected
        handed, found = ran["notes"]
        self.assertEqual((handed["launch"], handed["target"]), (1, node))
        self.assertEqual((handed["status"], "count" in handed), (4, False))
        self.assertEqual((found["launch"], found["target"]), (2, None))
        self.assertEqual((found["missing"], found["count"]), ([], 1))
        # ... and a name that no test has is missing, as the second launch says
        gone = "test/test_a.py::ACPU::test_missing"
        device = {worker.DEVICE_TARGET: gone.removeprefix("test/")}
        device["STUB_DEVICE_MISS"] = "1"
        (self.root / "launches").unlink()
        ran, _, ended = self.run_shard({"test_a": [gone]}, **device)
        self.assertEqual(self.ends(ran), [("missed", 1), ("exited", 0)])
        self.assertEqual((ended, ran["missing"]), ({}, [gone]))
        self.assertEqual(len(self.launches()), 2)
        # A test that pytest found is not launched again, however it ends. The
        # process that was handed it can't say which names exist: its record does
        fails = "test/test_a.py::ACPU::test_fail"
        device = {worker.DEVICE_TARGET: fails.removeprefix("test/")}
        (self.root / "launches").unlink()
        ran, _, ended = self.run_shard({"test_a": [fails]}, **device)
        self.assertEqual((self.ends(ran), ended), ([("exited", 1)], {fails: "failed"}))
        self.assertEqual(ran["missing"], [])
        self.assertEqual(len(self.launches()), 1)
        self.assertIsNone(ran["notes"][0]["missing"])
        # ... nor is a launch that ends before a process of it has said anything
        (self.root / "launches").unlink()
        ran, _, _ = self.run_shard(tests, STUB_CRASH="1", **env)
        self.assertEqual((self.ends(ran), len(self.launches())), ([("exited", 1)], 1))
        # ... nor one where more happened than that miss: a signal ended
        # run_test.py, a process raised once its session was over, a process was
        # handed another test, or torchci kept a report, as it does once a test
        # has started. Such a launch keeps its own result
        # ... or run_test.py said more of the file than that it failed
        more = {"killed": -signal.SIGKILL, "raised": 1, "other": 1, "report": 1}
        more["signal"] = 1
        # ... or of another file too, or of none; or the exit code that it
        # logged for the file is not pytest's for finding no test: another, one
        # more beside it, or none at all, with the log printed or without
        more |= dict.fromkeys(("also", "unnamed", "exit", "exits", "unlogged"), 1)
        more["unprinted"] = 1
        # ... or it said more of another piece of the file, before or after: one
        # whose handler raised before pytest started
        more |= {"raised_before": 1, "raised_after": 1}
        # (the other file is one of the shard's: no other name is a file's)
        both = {**tests, "test_z": ["test/test_z.py::Z::test_other"]}
        for what, code in more.items():
            (self.root / "launches").unlink()
            sent = both if what == "also" else tests
            ran, _, _ = self.run_shard(sent, STUB_DEVICE_MISS=what, **env)
            ended_as = self.ends(ran), len(self.launches())
            self.assertEqual(ended_as, ([("exited", code)], 1), what)
        # ... nor one that has all of a miss but a note of its process
        (self.root / "launches").unlink()
        unnoted = {"STUB_DEVICE_MISS": "1", "STUB_NO_NOTES": "1", **env}
        ran, _, _ = self.run_shard(tests, **unnoted)
        self.assertEqual((self.ends(ran), ran["notes"]), ([("exited", 1)], []))
        self.assertEqual(len(self.launches()), 1)

    def test_hung_test(self) -> None:
        # A test that hangs is ended with the processes it started and recorded as
        # timed out. The tests after it still run, in a new process
        first, hang, after = (
            f"test/test_a.py::A::test_{n}" for n in ("first", "hang", "after")
        )
        ran, printed, ended = self.run_shard({"test_a": [first, hang, after]})
        # The launch that was ended says which test a live process had, and what
        # the report has of it, read back. Each launch has a directory of reports
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        stalled = ran["launches"][0]
        had = stalled["file"], stalled["test"], stalled["recorded"]
        self.assertEqual(had, ("test_a", hang, "timed_out"))
        limits = ran["limit"], ran["test_limit"]
        self.assertEqual(limits, (worker.GIVE_UP_SECONDS, 2))
        self.assertEqual(sorted(name[:2] for name in ran["reports"]), ["1/", "2/"])
        self.assertEqual(ended, {first: "passed", hang: "timed_out", after: "passed"})
        said = test.outcomes(ran["reports"], [hang])[hang][1]
        self.assertEqual(said, "timed out after 2s")
        said = [worker._format_timeout(seconds) for seconds in (90, 600)]
        self.assertEqual(said, ["90s", "10min"])
        self.assertIn(f"[ramjet] timed out after 2s: {hang}", printed)
        gone(self, int((self.root / "child").read_text()))
        # With PYTORCH_TEST_WITH_SLOW=1 a test gets SLOW_TEST_TIMEOUT_SECONDS
        slow = {"PYTORCH_TEST_WITH_SLOW": "1", "STUB_HANG_SECONDS": "2.5"}
        ran, _, ended = self.run_shard({"test_a": [hang]}, **slow)
        self.assertEqual((self.ends(ran), ended), (self.WELL, {hang: "passed"}))

    def test_hung_retry(self) -> None:
        # run_test.py runs a failure again: if it hangs then, it times out too
        case = "test/test_r.py::R::test_"
        hang, after = f"{case}fail_then_hang", f"{case}after"
        ran, _, ended = self.run_shard({"test_r": [hang, after]})
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        self.assertEqual(ran["launches"][0]["recorded"], "timed_out")
        self.assertEqual(ended, {hang: "timed_out", after: "passed"})
        # ... as it does in the process that run_test.py starts for that one
        # test. The process before it has the failure as its last run, and the
        # one that ramjet ended has the timeout: the test failed and timed out,
        # which explains the launch
        again = f"{case}again_hang"
        ran, _, ended = self.run_shard({"test_r": [again, after]})
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        stalled = ran["launches"][0]
        self.assertEqual((stalled["test"], stalled["recorded"]), (again, "timed_out"))
        self.assertEqual(ended, {again: "timed_out", after: "passed"})
        self.assertEqual(self.wrong, [])
        keys = ("launch", "retry", "count")
        how = [tuple(map(note.get, keys)) for note in ran["notes"]]
        self.assertEqual(how, [(1, False, 2), (1, True, 1), (2, False, 1)])
        # A second copy of a test that is in flight as ramjet ends the launch, in
        # a process that runs its tests more than once: the first copy passed,
        # the second has the timeout, and no run undoes that
        copy = f"{case}copy_hang"
        says = json.dumps({"test_r": {"repeats": True}})
        ran, _, ended = self.run_shard({"test_r": [copy, after]}, STUB_SAYS=says)
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        stalled = ran["launches"][0]
        self.assertEqual((stalled["test"], stalled["recorded"]), (copy, "timed_out"))
        self.assertEqual(ended, {copy: "timed_out", after: "passed"})
        self.assertEqual(self.wrong, [])
        lines = "".join(ran["reports"].values()).splitlines()
        runs = [json.loads(line) for line in lines if "copy_hang" in line]
        numbered = [(run["rerun_number"], run["outcome"]) for run in runs]
        self.assertEqual(numbered, [(0, "passed"), (1, "timed_out")])
        # A test that fails, and passes in the process that run_test.py starts
        # to run it again, is flaky: what the launch left shows each step. So
        # it is where ramjet handed both processes the test
        flaky = f"{case}again"
        ran, _, ended = self.run_shard({"test_r": [flaky, after]})
        self.assertEqual((self.ends(ran), self.wrong), (self.WELL, []))
        self.assertEqual(ended, {flaky: "flaky", after: "passed"})
        device = {worker.DEVICE_TARGET: flaky.removeprefix("test/")}
        ran, _, ended = self.run_shard({"test_r": [flaky]}, **device)
        self.assertEqual((self.ends(ran), ended), (self.WELL, {flaky: "flaky"}))
        self.assertEqual([note["target"] for note in ran["notes"]], [flaky] * 3)

    def test_hung_file(self) -> None:
        # A file that hangs before its first test is left out, with no test to
        # blame: a test in flight that is another shard's is not its own. The
        # shard's other files still run
        innocent = "test/test_startup_hang.py::H::test_innocent"
        good = "test/test_ok.py::O::test_good"
        tests = {"test_startup_hang": [innocent], "test_ok": [good]}
        ran, printed, ended = self.run_shard(tests)
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        stalled = ran["launches"][0]
        had = stalled["file"], stalled["test"], stalled["recorded"]
        self.assertEqual(had, ("test_startup_hang", None, None))
        self.assertEqual(ended, {innocent: "not_run", good: "passed"})
        self.assertIn("timed out during startup after 2s: test_startup_hang", printed)
        # One that hangs after its last test fails the shard, though its tests passed
        passed = "test/test_exit_hang.py::T::test_pass"
        ran, printed, ended = self.run_shard({"test_exit_hang": [passed]})
        self.assertEqual(self.ends(ran), [("stalled", None)])
        self.assertEqual(ran["launches"][0]["file"], "test_exit_hang")
        self.assertEqual(ended, {passed: "passed"})
        self.assertIn("timed out outside a test after 2s: test_exit_hang", printed)
        # A launch that hangs and leaves as much to run as it was given would be
        # launched again and again: the file that is stuck is left out then. Here
        # the second launch's process has in flight the test that hung in the
        # first, which it was not to keep
        (self.root / "launches").unlink()
        hang, rest = (f"test/test_a.py::A::test_{n}" for n in ("hang", "rest"))
        ran, _, ended = self.run_shard({"test_a": [hang, rest]}, STUB_STRAY=hang)
        self.assertEqual(self.ends(ran), [("stalled", None)] * 2)
        self.assertEqual(len(self.launches()), 2)
        self.assertEqual(ended, {hang: "timed_out", rest: "not_run"})

    def test_resume(self) -> None:
        # After a test that hangs, the files that are done don't run again. What
        # the hung process had buffered for --pipe-logs goes to the shard's output:
        # what another shard has is not this one's to take
        other = self.root / "test/test-reports/other_toprint.log"
        other.write_text("another shard's\n")
        one = "test/test_first.py::F::test_one"
        a, hang, c = (f"test/test_second.py::S::test_{n}" for n in ("a", "b_hang", "c"))
        tests = {"test_first": [one], "test_second": [a, hang, c]}
        ran, printed, ended = self.run_shard(tests)
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        passed = dict.fromkeys([one, a, c], "passed")
        self.assertEqual(ended, {**passed, hang: "timed_out"})
        launches = self.launches()
        files = [args[args.index("-i") + 1 : args.index("--")] for args in launches]
        self.assertEqual(files, [["test_first", "test_second"], ["test_second"]])
        # ... nor do the tests that have ended: the second launch keeps the rest
        self.assertEqual(self.kept()[1], {"test/test_second.py": {"": [c]}})
        self.assertNotIn("another shard's", printed)
        if Path("/proc").is_dir():  # which says the files that a process has open
            self.assertIn("buffered by test_b_hang", printed)
            self.assertEqual(list(other.parent.glob("*_toprint.log")), [other])
            # ... and no line of it is run_test.py's word on a file
            self.assertIn("test_second 1/1 failed! says a test", printed)
        self.assertEqual([how["failed"] for how in ran["launches"]], [{}, {}])

    def test_distributed(self) -> None:
        # test_distributed runs a file once on each backend. A test that hangs on a
        # later backend times out, though it passed on an earlier one. The launch
        # that follows has for each backend the tests that have not ended there,
        # and the test that hung for none: so no test runs twice on a backend
        name = "distributed/test_distributed_spawn"
        file = f"test/{name}.py"
        first, hang, after = (
            f"{file}::TestDist::test_{n}" for n in ("first", "hang_gloo", "after")
        )
        allows = {"distributed": {name: [{"BACKEND": "nccl"}, {"BACKEND": "gloo"}]}}
        backends = {"STUB_BACKENDS": "nccl,gloo"}
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            ran, _, ended = self.run_shard({name: [first, hang, after]}, **backends)
            # Which backends the file has comes back where a launch went wrong
            self.assertEqual(ran["backends"], {name: ["nccl", "gloo"]})
            kept = self.kept()
            complete, _, _ = self.run_shard({name: [first]}, **backends)
            self.assertNotIn("backends", complete)
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        self.assertEqual(ended, {first: "passed", hang: "timed_out", after: "passed"})
        every = {file: {"": [first, hang, after]}}
        self.assertEqual(kept, [every, {file: {"nccl": [], "gloo": [after]}}])
        lines = "".join(ran["reports"].values()).splitlines()
        runs = Counter(json.loads(line).get("case_name") for line in lines)
        times_run = {"test_first": 2, "test_hang_gloo": 2, "test_after": 2, None: 4}
        self.assertEqual(runs, times_run)
        on_each = [note["backend"] for note in ran["notes"]]
        self.assertEqual(on_each, ["nccl", "gloo"] * 2)
        # A test that hangs on the first backend is sent to no backend again. And
        # each launch has for a backend what the one before left it
        early, mid, late = (
            f"{file}::TestDist::test_{n}" for n in ("hang_nccl", "mid", "hang_gloo")
        )
        (self.root / "kept").unlink()
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            five = [first, early, mid, late, after]
            ran, _, ended = self.run_shard({name: five}, **backends)
        second = {"nccl": [mid, late, after], "gloo": [first, mid, late, after]}
        third = {"nccl": [], "gloo": [after]}
        self.assertEqual(self.kept()[1:], [{file: second}, {file: third}])
        passed = dict.fromkeys([first, mid, after], "passed")
        self.assertEqual(ended, {**passed, early: "timed_out", late: "timed_out"})
        # ... but one whose own record turned up as ramjet ended its process did
        # not hang: the other backend still has it to run
        (self.root / "kept").unlink()
        three = {name: [first, early, after]}
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            with self.settled(early, "passed"):
                ran, _, ended = self.run_shard(three, **backends)
        second = {"nccl": [after], "gloo": [first, early, after]}
        self.assertEqual(self.kept()[1], {file: second})
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        self.assertEqual(ended[early], "passed")
        # ... and where it then fails there, that failure is another run's. The
        # record that was read back for the run in flight is a pass: the launch
        # stays an error, beside the test that failed
        slow = f"{file}::TestDist::test_fail_gloo_hang_nccl"
        (self.root / "kept").unlink()
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            with self.settled(slow, "passed"):
                ran, _, ended = self.run_shard({name: [first, slow, after]}, **backends)
        second = {"nccl": [after], "gloo": [first, slow, after]}
        self.assertEqual(self.kept()[1], {file: second})
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 1)])
        stalled = ran["launches"][0]
        self.assertEqual((stalled["test"], stalled["recorded"]), (slow, "passed"))
        self.assertEqual(ended[slow], "failed")
        idle = f"nothing moved for 2s in {slow}, which is recorded as passed"
        self.assertEqual(self.wrong, [idle])
        # A process whose note does not say where its report is has no test in
        # flight that is known to be its own: the launch names none and writes
        # nothing, and the file is not launched again. Its records are no
        # backend's, so no test of it is known to have run where it was to
        (self.root / "kept").unlink()
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            unsaid = {"STUB_NO_REPORT": "1", **backends}
            ran, _, ended = self.run_shard({name: [first, hang, after]}, **unsaid)
        self.assertEqual((self.kept()[1:], self.ends(ran)), ([], [("stalled", None)]))
        (stalled,) = ran["launches"]
        self.assertEqual((stalled["file"], stalled["test"]), (name, None))
        self.assertNotIn("timed_out", "".join(ran["reports"].values()))
        self.assertEqual(ended, dict.fromkeys([first, hang, after], "not_run"))
        # A name that one backend's process lacks is a test where another has it:
        # it is missing only if each backend's process says so
        only, nowhere = (f"{file}::TestDist::test_missing{n}" for n in ("_nccl", ""))
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            ran, _, ended = self.run_shard({name: [only, nowhere]}, **backends)
        self.assertEqual((ran["missing"], ended), ([nowhere], {only: "passed"}))
        # ... and not while a backend has not said: its turn may not have come
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            ran, _, ended = self.run_shard({name: [nowhere]}, STUB_BACKENDS="nccl")
        self.assertEqual((ran["missing"], ended), ([], {nowhere: "not_run"}))
        # What is read of the file's backends takes such names away, and adds none
        twice = mock.patch.object(worker, "absent", side_effect=[[nowhere], [only]])
        with mock.patch.object(worker.Worker, "_allows", return_value=allows), twice:
            ran, _, _ = self.run_shard({name: [only, nowhere]}, **backends)
        self.assertEqual(ran["missing"], [])
        # Which backends a file has is asked only for a name that no process has
        with mock.patch.object(worker.Worker, "_allows") as asked:
            ran, _, _ = self.run_shard({name: [only]}, **backends)
        self.assertEqual((ran["missing"], asked.call_count), ([], 0))
        # ... and only of a file that has such a name
        other, typo = (f"test/test_a.py::A::test_{n}" for n in ("other", "missing"))
        with mock.patch.object(worker.Worker, "_allows") as asked:
            ran, _, _ = self.run_shard({name: [only], "test_a": [typo]}, **backends)
        self.assertEqual((ran["missing"], asked.call_count), ([typo], 0))
        # A shard reads the handlers only where it must: not where each launch
        # went well. Where one did not, and they can't be read, it says so
        with mock.patch.object(worker.Worker, "_allows", side_effect=RuntimeError):
            ran, _, _ = self.run_shard({name: [first], "test_a": [other]}, **backends)
            self.assertEqual((self.ends(ran), "backends" in ran), (self.WELL, False))
            wrong = {"STUB_EXIT": "1", **backends}
            ran, _, _ = self.run_shard({name: [first]}, **wrong)
        self.assertEqual(self.ends(ran), [("exited", 1)])
        self.assertEqual(ran["backends"], {name: None})
        # ... and not for a file whose tests a listing has by backend
        with mock.patch.object(worker.Worker, "_allows") as asked:
            by = {name: {"nccl": [first], "gloo": [first]}}
            ran, _, _ = self.run_shard({name: [first]}, lists=by, **wrong)
        self.assertEqual(("backends" in ran, asked.call_count), (False, 0))
        # ... nor for one that a listing found to have no backends, as its empty
        # entry says: not where a launch went wrong, not for a name that no
        # process has, and not where a test of it hangs
        hung = f"{file}::TestDist::test_hang"
        with mock.patch.object(worker.Worker, "_allows") as asked:
            plain = {name: [first, nowhere, hung]}
            ran, _, ended = self.run_shard(plain, lists={name: {}}, STUB_EXIT="1")
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 1)])
        self.assertEqual(("backends" in ran, asked.call_count), (False, 0))
        self.assertEqual((ran["missing"], ended[hung]), ([nowhere], "timed_out"))
        # ... nor where a test hangs in a file that a listing has by backend:
        # the next launch has what each backend of the listing had left
        (self.root / "kept").unlink()
        with mock.patch.object(worker.Worker, "_allows") as asked:
            by = {name: {"nccl": [first, after], "gloo": [first, hang, after]}}
            three = {name: [first, hang, after]}
            ran, _, ended = self.run_shard(three, lists=by, **backends)
        self.assertEqual((self.ends(ran)[0], asked.call_count), (("stalled", None), 0))
        self.assertEqual(self.kept()[1], {file: {"nccl": [], "gloo": [after]}})
        # ... also of a backend whose turn had not come when the test hung
        (self.root / "kept").unlink()
        with mock.patch.object(worker.Worker, "_allows") as asked:
            three = {name: [first, early, after]}
            by = {name: dict.fromkeys(("nccl", "gloo"), three[name])}
            ran, _, _ = self.run_shard(three, lists=by, **backends)
        left = {"nccl": [after], "gloo": [first, after]}
        self.assertEqual((self.kept()[1], asked.call_count), ({file: left}, 0))
        # Where the backends can't be read, a name that no process has stays
        # unconfirmed in a file that may have backends: it did not run. A name of
        # another file is missing all the same, and the shard's reports and notes
        # are back
        tests = {name: [first, nowhere], "test_a": [other, typo]}
        unread = mock.patch.object(worker.Worker, "_allows", side_effect=RuntimeError)
        with unread as asked:
            ran, _, ended = self.run_shard(tests, **backends)
        self.assertEqual((ran["missing"], ran["unconfirmed"]), ([typo], [nowhere]))
        self.assertEqual(asked.call_count, 1)  # no more is asked, once that failed
        # ... nor of the file's backends, for a shard with a launch that went wrong
        with unread as asked:
            ran, _, _ = self.run_shard(tests, STUB_EXIT="1", **backends)
        self.assertEqual((ran["backends"], asked.call_count), ({name: None}, 1))
        passed = {first: "passed", other: "passed", nowhere: "not_run"}
        self.assertEqual((ended, len(ran["notes"])), (passed, 4))
        # ... and where a test of it hangs then, too: the next launch has what
        # the backends that left a note had left and, for one that may be yet
        # to come, each test that did not hang
        (self.root / "kept").unlink()
        with unread:
            ran, _, ended = self.run_shard({name: [first, hang, after]}, **backends)
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        left = {"nccl": [], "gloo": [after], "": [first, after]}
        self.assertEqual(self.kept()[1], {file: left})
        self.assertEqual(ran["backends"], {name: None})  # it could not say
        self.assertEqual(ended, {first: "passed", hang: "timed_out", after: "passed"})
        # A file whose tests a listing found starts with what each backend's
        # listing has: a backend keeps no test that only another's has. A name
        # is then missing if each backend that was to keep it lacks it
        lone = f"{file}::TestDist::test_missing_gloo"
        lists = {name: {"nccl": [first], "gloo": [first, after, lone]}}
        (self.root / "kept").unlink()
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            sent = {name: [first, after, lone]}
            ran, _, ended = self.run_shard(sent, lists=lists, **backends)
        self.assertEqual(self.kept(), [{file: lists[name]}])
        fine = dict.fromkeys(sent[name][:2], "passed")
        self.assertEqual((ran["missing"], ended), ([lone], fine))
        lines = "".join(ran["reports"].values()).splitlines()
        runs = Counter(json.loads(line).get("case_name") for line in lines)
        self.assertEqual(runs, {"test_first": 2, "test_after": 1, None: 2})
        # ... as the launch was told, with nothing read of the file's backends:
        # where those can't be read, the name is missing all the same
        with mock.patch.object(worker.Worker, "_allows", side_effect=RuntimeError):
            ran, _, _ = self.run_shard(sent, lists=lists, **backends)
        self.assertEqual((ran["missing"], "unconfirmed" in ran), ([lone], False))

    def test_launches(self) -> None:
        # What run_test.py says of a file is read from its own lines. Of a file
        # that failed: each exit code in the log that it prints of it, and what
        # follows "failed!", which it says as the file ends and once more at last
        fail, good = "test/test_a.py::A::test_fail", "test/test_b.py::B::test_good"
        tests = {"test_a": [fail], "test_b": [good]}
        ran, _, ended = self.run_shard(tests)
        (how,) = ran["launches"]
        self.assertEqual((how["end"], how["code"]), ("exited", 1))
        said = how["failed"], how["exits"]
        self.assertEqual(said, ({"test_a": ""}, {"test_a": ["1"]}))
        self.assertEqual(ended, {fail: "failed", good: "passed"})
        self.assertNotIn("retried", ran)
        # ... and how often it said that it executes the command of each file
        self.assertEqual(how["turns"], {"test_a": 1, "test_b": 1})
        # ... a signal's name or an exception's text among them. A line inside
        # that log is a test's, whatever it holds, and so is one that run_test.py
        # copies out of the log of a file that passed. But an exit code, and
        # the word that a command runs again, are read wherever a line of that
        # log has them: run_test.py writes them after what a process left
        # unended, and a test that prints them adds to them
        inside = ["test_b 1/1 failed!", "Finished test_a 1/1 ... [", "Got exit code 7"]
        inside.append("Got exit code 1, retrying (retries left=1)")
        inside.append("the end of a lineGot exit code -9 (SIGKILL)")
        codes = ["1", "-11 (SIGSEGV)"]
        says = {"test_a": {"failed": " Received signal: SIGSEGV", "exits": codes}}
        says["test_a"]["log"] = inside
        copied = "test_b 1/1 failed! Running 2 items in this shard: x"
        says["test_b"] = {"copied": [copied]}
        ran, _, _ = self.run_shard(tests, STUB_SAYS=json.dumps(says))
        (how,) = ran["launches"]
        self.assertEqual(how["failed"], {"test_a": " Received signal: SIGSEGV"})
        logged = [*codes, "7", "1, retrying (retries left=1)", "-9 (SIGKILL)"]
        self.assertEqual(how["exits"], {"test_a": logged})
        self.assertEqual(ran["retried"], ["test_a"])
        says["test_a"]["log"] = ["a command that is retrying (retries left=0) here"]
        ran, _, _ = self.run_shard(tests, STUB_SAYS=json.dumps(says))
        self.assertEqual(ran["retried"], ["test_a"])
        # A line that it copies is set aside before anything is read from it,
        # though it starts as what ramjet adds for a process that it ended:
        # what run_test.py says after it still counts
        fake = "[ramjet] buffered log (x) Running 2 items in this shard: y"
        says = {"test_b": {"copied": [fake, f"Executing ['test_b.py'] {fake}"]}}
        apart = {"test_b": [good], "test_a": [fail]}
        ran, _, _ = self.run_shard(apart, STUB_SAYS=json.dumps(says))
        (how,) = ran["launches"]
        said = how["failed"], how["exits"], how["turns"]
        turns = {"test_a": 1, "test_b": 1}
        self.assertEqual(said, ({"test_a": ""}, {"test_a": ["1"]}, turns))
        # ... and of an exception without text the blank before it
        for more in (" [Errno 2] No such file", " "):
            says = json.dumps({"test_b": {"failed": more}})
            ran, _, _ = self.run_shard({"test_b": [good]}, STUB_SAYS=says)
            (how,) = ran["launches"]
            said = how["failed"], how["exits"]
            self.assertEqual(said, ({"test_b": more}, {"test_b": []}))
        # The log of a file that passed is saved. A file that runs each test in a
        # process of its own, as the targets of its processes show, says there
        # that it ran a test's command again: it does not say which test's
        again = ["Got exit code 1, retrying (retries left=1)"]
        each = {"command": ["--subprocess"]}  # or as the launch's command says
        for more, retried, unread in (
            ({"target": good, "saved": again}, True, False),
            ({"target": good, "saved": ["Got exit code 0"]}, False, False),
            ({"saved": again}, False, False),  # no such file: its log is not read
            ({**each, "saved": again}, True, False),
            # A log that is not there can't say that no command ran again, and
            # does not say that one did
            ({"target": good, "saved": None}, False, True),
            ({**each, "saved": None}, False, True),
            ({"saved": None}, False, False),
            # A file with backends has a log for each turn: each is read
            ({"target": good, "saved": [], "turn_logs": [again, []]}, True, False),
            ({"target": good, "saved": [], "turn_logs": [[], []]}, False, False),
        ):
            says = json.dumps({"test_b": more})
            ran, _, ended = self.run_shard({"test_b": [good]}, STUB_SAYS=says)
            self.assertEqual((self.ends(ran), ended), (self.WELL, {good: "passed"}))
            self.assertEqual(ran.get("retried"), ["test_b"] if retried else None, more)
            logs = ran.get("unread_logs")
            self.assertEqual(logs, ["test_b"] if unread else None, more)
            said = ran["launches"][0]["subproc"]
            self.assertEqual(said, ["test_b"] if "command" in more else [], more)
        # In a file that runs each test in a process of its own, as its command
        # says, a test whose command fails and passes as common_utils runs it
        # again is flaky: the session that lists the tests found two, and three
        # processes were handed one. Nothing went wrong in the shard
        one, two = (f"test/test_a.py::A::test_{n}" for n in ("one", "two"))
        says = json.dumps({"test_a": {"each": [], "retried": [one]}})
        ran, _, ended = self.run_shard({"test_a": [one, two]}, STUB_SAYS=says)
        self.assertEqual((self.ends(ran), self.wrong), (self.WELL, []))
        said = ran["launches"][0]["subproc"], ran["retried"]
        self.assertEqual(said, (["test_a"], ["test_a"]))
        self.assertEqual(ended, {one: "flaky", two: "passed"})
        handed = [(note["target"], note["report"] is None) for note in ran["notes"]]
        children = [(one, False), (one, False), (two, False)]
        self.assertEqual(handed, [(None, True), *children])
        # ... and so where ramjet hands the launch that one test: the session
        # that lists it is handed none all the same, and found one test
        device = {worker.DEVICE_TARGET: one.removeprefix("test/")}
        ran, _, ended = self.run_shard({"test_a": [one]}, STUB_SAYS=says, **device)
        self.assertEqual((self.ends(ran), ended), (self.WELL, {one: "flaky"}))
        handed = [(note["target"], note.get("count")) for note in ran["notes"]]
        self.assertEqual(handed, [(None, 1), (one, 1), (one, 1)])
        # A report whose process died inside a character comes back all the
        # same: what it tore is no run, and the runs before it count
        ran, _, ended = self.run_shard({"test_b": [good]}, STUB_TORN="1")
        (text,) = ran["reports"].values()
        self.assertEqual((text[-1], ended), ("\ufffd", {good: "passed"}))
        # A file whose name has a blank is named as run_test.py was told it, in
        # each thing that is said of it. Here its saved log has a line that
        # reads as the failure of a file of the shard: the copy is set aside,
        # and nothing went wrong. And its command says how it runs its tests
        spaced = "test_local case"
        there = f"test/{spaced}.py::A::test_there"
        both = {spaced: [there], "test_b": [good]}
        says = json.dumps({spaced: {"copied": [copied]}})
        ran, _, ended = self.run_shard(both, STUB_SAYS=says)
        (how,) = ran["launches"]
        self.assertEqual((self.ends(ran), self.wrong), (self.WELL, []))
        self.assertEqual((how["failed"], how["turns"]), ({}, {spaced: 1, "test_b": 1}))
        self.assertEqual(ended, {there: "passed", good: "passed"})
        says = json.dumps({spaced: {"each": []}})
        ran, _, ended = self.run_shard({spaced: [there]}, STUB_SAYS=says)
        self.assertEqual(ran["launches"][0]["subproc"], [spaced])
        self.assertEqual((self.ends(ran), ended), (self.WELL, {there: "passed"}))
        # A launch's exit code is its own: one that names no file that failed, a
        # 124 that is run_test.py's, and a signal
        for code in (1, 124, -signal.SIGKILL):
            ran, _, ended = self.run_shard({"test_b": [good]}, STUB_EXIT=str(code))
            (how,) = ran["launches"]
            self.assertEqual((self.ends(ran), how["failed"]), ([("exited", code)], {}))
            self.assertEqual(ended, {good: "passed"})

    def test_sample(self) -> None:
        # A pilot's sample has the tests that ran once, but for the first: not
        # those of a process that run_test.py started to run a test again, nor
        # those of one that left no note
        names = ("test_a", "test_b")
        tests = {name: [f"test/{name}.py::T::test_{n}" for n in "ab"] for name in names}
        started = worker.Worker()
        started.fetched = True
        # ... nor those of a process that ran a test twice, of which one may
        # have been in flight as the shard was cut, or whose session did not end
        twice, unended = {"test_b": {"repeats": True}}, {"test_b": {"unended": 1}}
        cases = [({}, 3), ({"test_b": {"retry": True}}, 1), (twice, 1), (unended, 1)]
        # ... nor those of a file that was handed a test and whose log, which
        # could say that a command ran again, can't be read
        handed = {"target": tests["test_b"][0], "saved": None}
        cases += [({"test_b": handed}, 1), ({"test_b": {"saved": None}}, 3)]
        for says, sampled in cases:
            with mock.patch.dict(os.environ, STUB_SAYS=json.dumps(says)):
                ran = started.run(1, tests, "qu-1", {}, 2, [], sample=True)
            self.assertEqual(len(ran["sample_seconds"]), sampled, says)
        with mock.patch.dict(os.environ, STUB_NO_NOTES="1"):
            ran = started.run(1, tests, "qu-1", {}, 2, [], sample=True)
        self.assertEqual(ran["sample_seconds"], [])

    def test_give_up(self) -> None:
        # A shard that is out of time before a launch has none, and says so
        hang = "test/test_a.py::A::test_hang"
        with mock.patch.object(worker, "GIVE_UP_SECONDS", 0):
            ran, _, ended = self.run_shard({"test_a": [hang]})
        self.assertEqual((self.ends(ran), ran["notes"]), ([("gave_up", None)], []))
        self.assertEqual((ran["limit"], ended), (0, {hang: "not_run"}))
        self.assertFalse((self.root / "launches").exists())
        # ... and one that runs out during a launch ends it, with its processes
        with mock.patch.object(worker, "GIVE_UP_SECONDS", 1):
            ran, _, ended = self.run_shard({"test_a": [hang]})
        self.assertEqual(self.ends(ran), [("gave_up", None)])
        self.assertEqual(ended, {hang: "not_run"})
        self.assertEqual((len(self.launches()), len(ran["notes"])), (1, 1))
        gone(self, int((self.root / "child").read_text()))
        # ... and says which file it had running: a file whose processes were
        # each handed a test prints no log then, so its tests have no time
        self.assertEqual(ran["launches"][0]["file"], "test_a")
        handed = [{**note, "target": hang} for note in ran["notes"]]
        cut = worker.reran(handed, (), ran["launches"])
        self.assertEqual(cut, (set(), {"test/test_a.py"}))
        unhanded = worker.reran(ran["notes"], (), ran["launches"])
        self.assertEqual(unhanded, (set(), set()))

    @staticmethod
    def settled(nodeid: str, wrote: str | None) -> Any:
        """Stands in for _settle: the report then has this outcome of the test
        that hung, as its own record, or nothing of it."""

        def settle(inflight: Path, flight: Any, limit: str) -> str | None:
            inflight.unlink()
            with open(flight["path"], "a") as report:
                report.write(run_line(nodeid, wrote) + "\n" if wrote else "")
            return wrote

        return mock.patch.object(worker, "_settle", settle)

    def test_raised(self) -> None:
        # A file whose handler raises does not run any more, though run_test.py
        # never says that it finished: it says that the file failed, and goes on
        # to the next. That one hangs before its first test: it is the file that
        # the launch names, and the one that the next launch leaves out
        good = "test/test_ok.py::O::test_good"
        innocent = "test/test_startup_hang.py::H::test_innocent"
        says = json.dumps({"test_ok": {"raised": " boom"}})
        tests = {"test_ok": [good], "test_startup_hang": [innocent]}
        ran, printed, ended = self.run_shard(tests, STUB_SAYS=says)
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 1)])
        named = [(how["file"], how["failed"]) for how in ran["launches"]]
        self.assertEqual(named[0], ("test_startup_hang", {"test_ok": " boom"}))
        self.assertEqual(named[1], (None, {"test_ok": " boom"}))
        launches = self.launches()
        files = [args[args.index("-i") + 1 : args.index("--")] for args in launches]
        self.assertEqual(files, [["test_ok", "test_startup_hang"], ["test_ok"]])
        self.assertIn("timed out during startup after 2s: test_startup_hang", printed)
        why = test.unrun(ran, tests)
        self.assertEqual(why.keys(), {"test/test_startup_hang.py"})

    def test_hung_name(self) -> None:
        # A test of a nested class hangs, which torchci names by that class,
        # beside a name that reads as torchci names it and that no test has.
        # The record is under the other name's: the launch names the test that
        # its process had alone, as the note says, and that one is not sent again
        real = "test/test_a.py::TestA::testOdd::test_hang"
        typo = "test/test_a.py::testOdd::test_hang"
        says = json.dumps({"test_a": {"lacks": [typo]}})
        ran, _, ended = self.run_shard({"test_a": [typo, real]}, STUB_SAYS=says)
        ends = self.ends(ran), ran["missing"]
        self.assertEqual(ends, ([("stalled", None), ("exited", 0)], [typo]))
        stalled = ran["launches"][0]
        self.assertEqual((stalled["test"], stalled["recorded"]), (real, "timed_out"))
        # The record ends that name, and not the other, which the next launch
        # has. For the driver the other is no test, and is left out: then no
        # name that was sent reads as the record does. The test has no run, and
        # the launch stays an error
        self.assertEqual(self.kept()[1], {"test/test_a.py": {"": [typo]}})
        self.assertEqual(ended, {real: "not_run"})
        idle = f"nothing moved for 2s in {real}, which is recorded as timed_out"
        self.assertEqual(self.wrong, [idle])
        # ... and where its process had another test too, the launch names no
        # test, and neither name is sent again: the other test is
        other = "test/test_a.py::TestA::test_other"
        (self.root / "launches").unlink()
        (self.root / "kept").unlink()
        three = {"test_a": [typo, real, other]}
        ran, _, _ = self.run_shard(three, STUB_SAYS=says)
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        stalled = ran["launches"][0]
        self.assertEqual((stalled["test"], stalled["recorded"]), (None, "timed_out"))
        self.assertEqual(self.kept()[1], {"test/test_a.py": {"": [other]}})
        # A shard that a listing found has each test under the name that the
        # listing saw: the one that reads as torchci names it is the test
        (self.root / "kept").unlink()
        listed = {"test_a": [typo, other]}
        ran, _, _ = self.run_shard(listed, lists={"test_a": {}})
        self.assertEqual(ran["launches"][0]["test"], typo)
        self.assertEqual(self.kept()[1], {"test/test_a.py": {"": [other]}})

    def test_ended(self) -> None:
        # Two tests of nested classes that torchci gives one name, in a file that
        # runs each test in a process of its own. The first hangs: the record is
        # that one's, as its process had it alone, and the next launch still has
        # the other, which has not run
        a, b = (f"test/test_a.py::Test{n}::TestInner::test_x" for n in "AB")
        says = json.dumps({"test_a": {"each": [], "hangs": [a]}})
        ran, _, ended = self.run_shard({"test_a": [a, b]}, STUB_SAYS=says)
        self.assertEqual(self.ends(ran), [("stalled", None), ("exited", 0)])
        stalled = ran["launches"][0]
        self.assertEqual((stalled["test"], stalled["recorded"]), (a, "timed_out"))
        self.assertEqual(self.kept()[1], {"test/test_a.py": {"": [b]}})
        self.assertEqual((ended, self.wrong), ({a: "timed_out", b: "passed"}, []))
        # A record that may be more than one name's ends none of them: here one
        # process has both, each passes, and a third test hangs. Both are sent
        # again, and neither has a run that is known to be its own
        (self.root / "kept").unlink()
        hang = "test/test_a.py::TestA::test_hang"
        ran, _, ended = self.run_shard({"test_a": [a, b, hang]})
        self.assertEqual(self.kept()[1], {"test/test_a.py": {"": [a, b]}})
        self.assertEqual(ended, {a: "not_run", b: "not_run", hang: "timed_out"})
        # A process that ended, and whose note does not say where its report is,
        # has ended no test on its backend that the next launch knows of: here
        # nccl's, beside a test that hangs on gloo and is named
        name = "distributed/test_distributed_spawn"
        file = f"test/{name}.py"
        first, hang, after = (
            f"{file}::TestDist::test_{n}" for n in ("first", "hang_gloo", "after")
        )
        allows = {"distributed": {name: [{"BACKEND": "nccl"}, {"BACKEND": "gloo"}]}}
        says = json.dumps({name: {"unreported": ["nccl"]}})
        env = {"STUB_BACKENDS": "nccl,gloo", "STUB_SAYS": says}
        (self.root / "kept").unlink()
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            ran, _, ended = self.run_shard({name: [first, hang, after]}, **env)
        self.assertEqual(ran["launches"][0]["test"], hang)
        again = {file: {"nccl": [first, after], "gloo": [after]}}
        self.assertEqual(self.kept()[1], again)
        # A file that was sent as one and that run_test.py does not name among
        # those with backends, though its processes note two. The launch after
        # one that was cut has for each backend that left a note what has not
        # ended there, and for one that may be yet to come every test that did
        # not hang. dummy lacks a test that gloo has: it is asked again, says so
        # again, and the driver judges by what the container concluded
        cases = ("missing_dummy", "hang_gloo", "after")
        lacked, hang, after = (f"{file}::TestDist::test_{n}" for n in cases)
        (self.root / "kept").unlink()
        env, unnamed = {"STUB_BACKENDS": "dummy,gloo"}, {"distributed": {}}
        with mock.patch.object(worker.Worker, "_allows", return_value=unnamed):
            ran, _, ended = self.run_shard({name: [lacked, hang, after]}, **env)
        left = {"dummy": [lacked], "gloo": [after], "": [lacked, after]}
        self.assertEqual(self.kept()[1], {file: left})
        concluded = ran["missing"], ran["lacks"]
        self.assertEqual(concluded, ([], {file: {"dummy": [lacked]}}))
        self.assertEqual(ended, {lacked: "passed", hang: "timed_out", after: "passed"})
        self.assertNotIn("backends", ran)
        # A name with a run of its own is a test, whatever the notes say: here
        # the process that lists the file's tests on each backend says that no
        # test has it, and the process that was handed it passes on each. A
        # name without a run that they say so of is no test
        ran_it, nowhere = f"{file}::TestDist::test_x", f"{file}::TestDist::test_missing"
        says = json.dumps({name: {"each": [ran_it, nowhere]}})
        env = {"STUB_BACKENDS": "nccl,gloo", "STUB_SAYS": says}
        with mock.patch.object(worker.Worker, "_allows", return_value=allows):
            ran, _, ended = self.run_shard({name: [ran_it, nowhere]}, **env)
        self.assertEqual((ran["missing"], ended), ([nowhere], {ran_it: "passed"}))
        both = {"nccl": [nowhere, ran_it], "gloo": [nowhere, ran_it]}
        self.assertEqual(ran["lacks"], {file: both})
        # What the container read of the file's backends to confirm that comes
        # back, though each launch went well: the driver judges by the same
        self.assertEqual(self.ends(ran), self.WELL)
        self.assertEqual(ran["backends"], {name: ["nccl", "gloo"]})

    def test_hear(self) -> None:
        # What run_test.py says of a file, line by line
        spaced = "test_local case"
        files = ["test_a", spaced, "test_a b"]
        watch = worker.Watch(self.root / "reports", self.root / "output", {}, files)

        def said(*lines: Any) -> worker.Watch:
            watch.begin(1, 0)
            for line in lines:
                watch.hear(line if isinstance(line, bytes) else line.encode())
            return watch

        running, finished = "Running test_a 1/1 ... [1]", "Finished test_a 1/1 ... [2]"
        command = ["python", "-bb", "test_a.py", "-v"]

        def executing(*more: str) -> str:
            return f"Executing {[*command, *more]} ... [2026-11-11 17:04:43.1]"

        # The command that it says it executes is read as the list of strings it
        # is. The file is the running one whose script is one of them
        heard = said(running, executing(), finished)
        self.assertEqual((heard.turns, heard.subproc), ({"test_a": 1}, set()))
        self.assertEqual(said(executing()).turns, {})
        elsewhere = ["python", "test_b.py", "--pytest-single-test", "test_a.py::A::t"]
        self.assertEqual(said(running, f"Executing {elsewhere} ... [now]").turns, {})
        # ... whatever else they hold: quotes, a backslash, what ends the list
        # on the line, or the words of a line that run_test.py copies
        odd = 'it\'s "a" \\ ... ['
        words = "junit_suite_name=Running 1 items in this shard:"
        heard = said(running, executing("-k", odd, "-o", words))
        self.assertEqual(heard.turns, {"test_a": 1})
        # With --subprocess among them the file runs each test in a process of
        # its own: that word itself, which no other stands for
        self.assertEqual(said(running, executing("--subprocess")).subproc, {"test_a"})
        others = ("--subproc", "--subprocess=1", "-k --subprocess", "x--subprocess")
        for other in others:
            self.assertEqual(said(running, executing(other)).subproc, set(), other)
        # A command that can't be read is a turn of each running file, and counts
        # as one with --subprocess: both err to the careful side
        torn = [b"['python', 'test_a.py'", b"[1, 'test_a.py'] ... [now]"]
        torn += [b"[open('test_a.py')] ... [now]", b"['test_a.py']"]
        for listed in (*torn, b"['\xff', 'test_a.py'] ... [now]"):
            heard = said(running, b"Executing " + listed)
            counted = heard.turns, heard.subproc
            self.assertEqual(counted, ({"test_a": 1}, {"test_a"}), listed)
        # A file that run_test.py splits has a stretch for each piece, and one
        # command for each backend in each: the most of a stretch counts
        pieces = [f"Running test_a {n}/2 ... [now]" for n in (1, 2)]
        split = [pieces[0], *[executing()] * 3, finished, pieces[1], *[executing()] * 2]
        self.assertEqual(said(*split).turns, {"test_a": 3})
        self.assertEqual(said(*split[5:], finished, *split[:4]).turns, {"test_a": 3})
        # The lines that it copies out of a passing file's log follow its word of
        # where it saved that log, up to the empty line that ends them. Each is
        # set aside, whatever it reads as: the command of a turn, a file that
        # failed, a log that is printed, the end of the file
        saved = "test_a 1/1 was successful, full logs can be found in artifacts"
        saved += " with path test/test-reports/a.log"
        shard = " Running 1 items in this shard:"
        copies = [executing() + shard, f"test_a 1/1 failed!{shard}", finished + shard]
        printing = f"PRINTING LOG FILE of test_a 1/1 (a.log){shard}"
        copies += [printing, saved + shard, "x"]
        heard = said(running, executing(), "", saved, *copies, "", executing())
        counted = heard.turns, heard.failed, heard.exits
        self.assertEqual(counted, ({"test_a": 2}, {}, {}))
        self.assertEqual(heard.saved, {"test_a": ["test/test-reports/a.log"]})
        self.assertEqual((list(heard.running), heard.printing), (["test_a"], None))
        # No other line is taken for a copy: a file that failed with such words
        # in what its exception said has failed, and the block of one launch
        # does not reach into the next
        raised = f"test_a 1/1 failed!{shard}"
        self.assertEqual(said(running, raised).failed, {"test_a": shard})
        said(running, saved, "a copy")
        self.assertEqual(said(running, executing()).turns, {"test_a": 1})
        # Of what it says after a file failed, the first that says more than
        # that stays: it says so of each piece of a file, and of all once more in
        # the end. A blank is more: an exception without text leaves one
        bare, more = "test_a 1/2 failed!", "test_a 2/2 failed! OSError: no"
        for lines in ([bare, more], [more, bare], [more, bare, more, bare]):
            self.assertEqual(said(running, *lines).failed, {"test_a": " OSError: no"})
        blank = "test_a 1/1 failed! "
        self.assertEqual(said(running, blank, bare, more).failed, {"test_a": " "})
        self.assertEqual(said(running, bare, bare).failed, {"test_a": ""})
        said(running, more)  # ... in its launch: the next starts with none
        self.assertEqual(said(running, bare).failed, {"test_a": ""})
        # A file is named as run_test.py was told it, blanks and all, and then
        # which piece of how many: so in each of the four places. Its script and
        # its saved log go by that name. Here its log has a line that reads as
        # another file's failure, which is set aside as the copy that it is
        began, done = f"Running {spaced} 1/1 ... [1]", f"Finished {spaced} 1/1 ... [2]"
        script = f"Executing {['python', f'{spaced}.py', '--subprocess']} ... [now]"
        heard = said(began, script)
        self.assertEqual((heard.turns, heard.subproc), ({spaced: 1}, {spaced}))
        log = "test/test-reports/test_local_case_1.1_x_.log"
        kept = f"{spaced} 1/1 was successful, full logs can be found in artifacts"
        heard = said(began, script, "", f"{kept} with path {log}", raised, "", done)
        self.assertEqual((heard.failed, heard.saved), ({}, {spaced: [log]}))
        self.assertEqual((heard.turns, list(heard.running)), ({spaced: 1}, []))
        printed = f"PRINTING LOG FILE of {spaced} 1/1 ({log})"
        ending = "Got exit code 4", f"FINISHED {printed}", f"{spaced} 1/1 failed!"
        heard = said(began, printed, *ending)
        self.assertEqual((heard.exits, heard.failed), ({spaced: ["4"]}, {spaced: ""}))
        self.assertEqual(said("test_a b 2/3 failed! x").failed, {"test_a b": " x"})
        # ... and only the name of one of the shard's files is one: not a name
        # that goes on, not one with more before it or with two blanks after
        # it, and not the name of a file that is not the shard's
        for other in ("test_ab", "x test_a", "test_a ", "test_b", "test_local"):
            self.assertEqual(said(running, f"{other} 1/1 failed!").failed, {}, other)
            self.assertEqual(said(f"Running {other} 1/1 ... [1]").running, {}, other)
        # ... and a watch that is told of no file takes nothing for one
        deaf = worker.Watch(self.root / "reports", self.root / "output", {})
        for line in (b" 1/1 failed!", b"test_a 1/1 failed!", b"Running  1/1 ... [1]"):
            deaf.hear(line)
        self.assertEqual((deaf.failed, deaf.running), ({}, {}))
        # Once ramjet has ended the launch, the output has no line of
        # run_test.py's own: what a test had buffered may read as one
        output = self.root / "output"
        output.write_text(f"{running}\n{executing()}\n{saved}\n{raised[:9]}")
        watch.begin(1, 0)
        watch.cut()
        with open(output, "a") as more:
            more.write(f"\n[ramjet] buffered log (x):\n\n{raised}\n{executing()}\n")
        watch.look()
        self.assertEqual((watch.turns, watch.failed), ({"test_a": 1}, {}))

    def test_turns(self) -> None:
        # run_test.py says once for each turn of a file that it executes the
        # file's command, and a turn that gets to pytest leaves a note of its
        # backend. Here mpi ends before pytest starts, and the launch exits 0.
        # The test, which ran as named, passed on the two other backends: what
        # the launch said shows that it did not run on one of the file's, and
        # run_test.py is asked nothing
        name = "distributed/test_distributed_spawn"
        first = f"test/{name}.py::TestDist::test_first"
        other = "test/test_a.py::A::test_a"
        tests = {name: [first], "test_a": [other]}
        says = json.dumps({name: {"silent": ["mpi"]}})
        env = {"STUB_BACKENDS": "nccl,mpi,gloo"}
        with mock.patch.object(worker.Worker, "_allows") as asked:
            ran, _, ended = self.run_shard(tests, STUB_SAYS=says, **env)
            whole, _, fine = self.run_shard(tests, **env)
        self.assertEqual((self.ends(ran), asked.call_count), (self.WELL, 0))
        self.assertEqual(ran["launches"][0]["turns"], {name: 3, "test_a": 3})
        ours = [note for note in ran["notes"] if note["file"] != "test/test_a.py"]
        self.assertEqual([note["backend"] for note in ours], ["nccl", "gloo"])
        self.assertEqual(ended, {first: "not_run", other: "passed"})
        durations: dict[str, int] = {}
        more = {"notes": ran["notes"], "launches": ran["launches"]}
        found = test.outcomes(ran["reports"], [first, other], durations, **more)
        where = "it did not run on one of the file's backends"
        self.assertEqual(found[first], ("not_run", f"{test.SILENT}: {where}"))
        self.assertNotIn(first, durations)
        # ... and where each turn got to pytest, it passed
        self.assertEqual((self.ends(whole), fine[first]), (self.WELL, "passed"))
        self.assertEqual(whole["launches"][0]["turns"], {name: 3, "test_a": 3})
        # Each command counts, whatever your arguments put there: here an
        # option's value has the words of a line that run_test.py copies
        phrase = ["-o", "junit_suite_name=Running 1 items in this shard:"]
        says = json.dumps({name: {"silent": ["mpi"], "command": phrase}})
        ran, _, ended = self.run_shard(tests, STUB_SAYS=says, **env)
        self.assertEqual(ran["launches"][0]["turns"], {name: 3, "test_a": 3})
        self.assertEqual(ended, {first: "not_run", other: "passed"})
        # Where no process left a note, none names a backend. More than one
        # command for a file is run_test.py's own word that it has them: the
        # report that a turn left does not show that the others ran the test
        says = json.dumps({name: {"silent": ["mpi"]}})
        ran, _, ended = self.run_shard(tests, STUB_SAYS=says, STUB_NO_NOTES="1", **env)
        self.assertEqual((ran["notes"], len(ran["reports"])), ([], 5))
        self.assertEqual(ended, {first: "not_run", other: "not_run"})
        # ... and one command without a note stays as it is: its run counts
        ran, _, ended = self.run_shard({"test_a": [other]}, STUB_NO_NOTES="1")
        self.assertEqual((ran["notes"], ended), ([], {other: "passed"}))
        # A turn that never got to pytest is seen in a file whose name has a
        # blank too
        spaced = "distributed/test spawn"
        blank = f"test/{spaced}.py::TestDist::test_first"
        says = json.dumps({spaced: {"silent": ["mpi"]}})
        with mock.patch.object(worker.Worker, "_allows") as asked:
            ran, _, ended = self.run_shard({spaced: [blank]}, STUB_SAYS=says, **env)
        counted = ran["launches"][0]["turns"], asked.call_count
        self.assertEqual((counted, ended), (({spaced: 3}, 0), {blank: "not_run"}))

    def test_stalled(self) -> None:
        # A test in flight is named if a live process has it. Here a process died
        # with one in flight, and the process after it hangs before pytest
        # starts: the launch names the file and no test, and writes nothing
        left = "test/test_a.py::A::test_left"
        says = json.dumps({"test_a": {"dead": left}})
        ran, printed, ended = self.run_shard({"test_a": [left]}, STUB_SAYS=says)
        (how,) = ran["launches"]
        had = how["end"], how["file"], how["test"], how["recorded"]
        self.assertEqual(had, ("stalled", "test_a", None, None))
        self.assertEqual(ended, {left: "not_run"})
        self.assertNotIn("timed_out", "".join(ran["reports"].values()))
        self.assertIn("[ramjet] timed out during startup after 2s: test_a", printed)
        self.assertEqual(list(self.root.glob(worker.IN_FLIGHT)), [])
        # What the report has of a test that hung is read back. Its own record:
        # it had ended in time, and is not held back: it has ended. Nothing
        # whole: nothing is known of it, and it is sent to no launch again
        hang, after = (f"test/test_a.py::A::test_{n}" for n in ("hang", "after"))
        for wrote in ("passed", None):
            with self.settled(hang, wrote):
                ran, printed, _ = self.run_shard({"test_a": [hang, after]})
            first = ran["launches"][0]
            self.assertEqual((first["test"], first["recorded"]), (hang, wrote))
            self.assertEqual(self.kept()[-1], {"test/test_a.py": {"": [after]}})
            word = f"[ramjet] stalled after 2s: {hang} has {wrote or 'no run'}"
            self.assertIn(word, printed)

    def test_settle(self) -> None:
        # What a report has of a test that hung, from where the report ended as
        # the test started
        report, inflight = self.root / "r.jsonl", self.root / "report_inflight"
        hung = {"file": "test/test_a.py", "suite": "A", "case_name": "test_hang"}
        head = json.dumps({"type": "report"}) + "\n"

        def run(outcome: str, case: str = "test_hang", number: int = 0) -> str:
            run = {"type": "run", **hung, "case_name": case, "rerun_number": number}
            return json.dumps({**run, "outcome": outcome}) + "\n"

        def settle(text: str, since: str = "") -> str | None:
            report.write_text(text + since)
            inflight.write_text("{}")
            flight = {"path": str(report), "report_size": len(text), "test": hung}
            flight |= {"rerun_number": 0, "started_at": time.time()}
            return worker._settle(inflight, flight, "2s")

        # Nothing since: the test is written as timed out, and that is read back
        self.assertEqual(settle(head), "timed_out")
        self.assertIn('"outcome":"timed_out"', report.read_text())
        self.assertFalse(inflight.exists())
        # ... though the test has an earlier run, which is not this one
        self.assertEqual(settle(head + run("passed")), "timed_out")
        # The report has grown: the test's own record stands, and no timeout is
        # written. A torn line says nothing, and neither does another test's
        self.assertEqual(settle(head, run("passed")), "passed")
        self.assertIsNone(settle(head, run("passed")[:-9]))
        self.assertIsNone(settle(head, run("passed", "test_other")))
        self.assertNotIn("timed_out", report.read_text())
        # ... nor does a run of the test with another number than the flight's
        self.assertIsNone(settle(head, run("failed", number=1)))
        # A flight that does not say where the report ended as the test started:
        # the test is written as timed out, as one that hung is, and nothing is
        # read back, for the report may have a record of that run already
        report.write_text(head + run("passed"))
        inflight.write_text("{}")
        blind = {"path": str(report), "test": hung, "rerun_number": 0}
        self.assertIsNone(worker._settle(inflight, {**blind, "started_at": 1.0}, "2s"))
        self.assertIn('"outcome":"timed_out"', report.read_text())
        # ... but not after a line that the test's process tore: no record of
        # ramjet's follows one, so a torn line is the last of its report
        report.write_text(head + run("passed")[:-9])
        self.assertIsNone(worker._settle(inflight, {**blind, "started_at": 1.0}, "2s"))
        self.assertEqual(report.read_text(), head + run("passed")[:-9])
        # A timeout that can't be written is not recorded: nor is one of a test
        # whose word that it is in flight can't be removed, or whose report is gone
        with mock.patch.object(worker, "_append_timeout_run", side_effect=OSError):
            self.assertIsNone(settle(head))
        with mock.patch.object(Path, "unlink", side_effect=PermissionError):
            self.assertIsNone(settle(head))
        self.assertEqual(report.read_text(), head)
        flight = {"path": str(self.root / "none"), "report_size": 3, "test": hung}
        self.assertIsNone(worker._settle(inflight, flight, "2s"))

    def test_in_flight(self) -> None:
        # The test in flight is one of the launch that runs: what an earlier
        # launch left in flight is none of this one's
        hung = ("test/test_a.py", "A", "test_hang")
        reports = self.root / "reports"
        watch = worker.Watch(reports, self.root / "output", {hung: "test_a"})
        watch.running["test_a"] = None
        (reports / "1").mkdir(parents=True)
        (reports / "1/r.jsonl").write_text("")
        test_id = dict(zip(("file", "suite", "case_name"), hung))
        flight = {"path": str(reports / "1/r.jsonl"), "report_size": 0, "test": test_id}
        left = self.root / ".pytest_cache/v/cache/stepcurrent/key/report_inflight"
        left.parent.mkdir(parents=True)
        left.write_text(json.dumps(flight))
        watch.launch = 1
        self.assertEqual(watch.active_inflight(), (left, flight, hung))
        watch.launch = 2
        self.assertIsNone(watch.active_inflight())

    def test_owned(self) -> None:
        # A test in flight is a live process's if the report that it is to go to
        # is that of a process which runs, and whose pytest session has not ended
        flight = {"path": "/reports/1/r.jsonl"}
        note = {"report": flight["path"], "pid": os.getpid()}
        self.assertTrue(worker.owned(flight, [note]))
        self.assertFalse(worker.owned(flight, [{**note, "status": 0}]))
        self.assertFalse(worker.owned(flight, [{**note, "report": "/reports/1/x"}]))
        self.assertFalse(worker.owned(flight, [{**note, "pid": None}]))
        # One that has ended does not run, reaped or not: where there is no
        # /proc to tell that from, one that waits to be reaped counts as running
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        try:
            gone(self, child.pid)
            if Path("/proc").is_dir():
                self.assertFalse(worker.owned(flight, [{**note, "pid": child.pid}]))
        finally:
            child.wait()
        self.assertFalse(worker.owned(flight, [{**note, "pid": child.pid}]))

    def test_error(self) -> None:
        # Whatever ends a container's watch of a shard, the shard's processes end
        child = self.root / "child"

        def fails(watch: Any) -> Any:
            while not (child.exists() and child.read_text()):  # its pid, once written
                time.sleep(0.01)
            raise RuntimeError("no look")

        with mock.patch.object(worker.Watch, "look", fails):
            with self.assertRaisesRegex(RuntimeError, "no look"):
                self.run_shard({"test_a": ["test/test_a.py::A::test_hang"]})
        gone(self, int(child.read_text()))


if __name__ == "__main__":
    run_tests()
