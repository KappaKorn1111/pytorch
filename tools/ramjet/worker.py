"""The class ramjet test runs on Modal. Each container boots from the build image,
brings its /pytorch to your working tree once, and then serves calls. It is imported
in the containers, so it uses only the standard library and modal."""

import ast
import contextlib
import gzip
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Collection, Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast, TypedDict

import modal

from tools.ramjet.serial import identity, noted, PAYLOAD


ROOT = "/pytorch"
# Your changes since the build image's commit, where test.py mounts them
CHANGES = "/tmp/ramjet/changes.tar"
DELETED = "/tmp/ramjet/deleted"  # paths, NUL-separated
TAIL = 2000  # characters of a failed collect's output to return
# ramjet's plugin for pytest, serial.py, as test.py mounts it and as pytest loads it:
# alone in a directory that test processes import from, where it shadows nothing
PLUGIN = "ramjet_plugin"
PLUGIN_DIR = "/tmp/ramjet/plugin"
# Consumed by common_device_type in the selected test process: the one test of a
# run, which that process is then handed as pytest's target. See test._device_target
DEVICE_TARGET = "_PYTORCH_TEST_DEVICE_TARGET"
# The files a container lists the tests of at once: the fastest tried, in one that
# may use 16 CPUs more than its cores. More files are listed by forks of FORKS
AT_ONCE = 16
FORKS = str(Path(__file__).with_name("collect.py"))
# A container gives up on a file's tests, which it lists in seconds, after
# COLLECT_SECONDS, on a single hung test after TEST_TIMEOUT_SECONDS (or
# SLOW_TEST_TIMEOUT_SECONDS under PYTORCH_TEST_WITH_SLOW=1, killing the shard's
# process tree, recording timed_out, and resuming the remaining tests), and on a
# whole shard after GIVE_UP_SECONDS (or SLOW_GIVE_UP_SECONDS so a hung slow test
# still leaves room for the rest of the shard); Modal ends any call at CALL_SECONDS
COLLECT_SECONDS = 5 * 60
TEST_TIMEOUT_SECONDS = 10 * 60
SLOW_TEST_TIMEOUT_SECONDS = 25 * 60
GIVE_UP_SECONDS = 30 * 60
SLOW_GIVE_UP_SECONDS = 45 * 60
CALL_SECONDS = SLOW_GIVE_UP_SECONDS + 5 * 60
TELL_SECONDS = 2  # between two words of how far a shard is, for test.py's progress
# How run_test.py names a file in what it prints, its label: the name that it
# was told, which may hold blanks, and which piece of how many it is. Only the
# name of one of the shard's own files is taken for one: Watch.forms has each of
# what follows with those names filled in
LABEL = rb"(%s) \d+/\d+"
# What run_test.py prints as it starts a test file and as it ends
PROCESS = rb"(Running|Finished) " + LABEL + rb" \.\.\. \["
# What else run_test.py says of a file: that it failed, with what follows; where it
# saved the log of one that passed, after which it copies lines of that log, up to
# an empty line; and the log of one that failed or ran again, between two lines of
# its own. Such a log has each exit code it got from a process of the file, and
# common_utils' word that the command of a test runs again: a test's process writes
# to the same log, so either may follow what it left unended on a line. EXECUTING
# starts what run_test.py says once for each turn of a file, as it starts the
# turn's command, which follows as the list of strings it is: a file that it runs
# once on each backend has a turn for each. With SUBPROCESS among them, the file
# runs each test in a process of its own
FAILED = LABEL + rb" failed!(.*)"
SAVED = LABEL + rb" was successful, full logs .* with path (.+)"
PRINTED = rb"PRINTING LOG FILE of " + LABEL + rb" \("
EXIT = b"Got exit code "
RETRIED = b"retrying (retries left="
EXECUTING = b"Executing ["
SUBPROCESS = "--subprocess"
# Half of a surrogate pair: JSON can spell one alone, and UTF-8 can't hold it
LONE = re.compile("[\ud800-\udfff]")
# Where torchci's plugin names the test a process runs, for run_test.py: its
# report_inflight in pytest's cache, under conftest's STEPCURRENT_CACHE_DIR and the
# test file's name, which may have a directory
IN_FLIGHT = ".pytest_cache/v/cache/stepcurrent/**/report_inflight"
# CI's list of disabled tests, fetched as run_test.py fetches it in CI, into the
# directory it is given: see fetch_disabled
DISABLED = "import sys; from tools.stats import import_test_stats as stats; "
DISABLED += "stats.get_disabled_tests(sys.argv[1])"
DISABLED_FILE = ".pytorch-disabled-tests.json"  # as the download names it
# CI's lists, as a test file is told to read them. With the file each has by
# default: bare, the flag takes the word after it, your first argument, for its file
SLOW_LIST = "--import-slow-tests=slow_tests.json"
DISABLED_LIST = f"--import-disabled-tests={DISABLED_FILE}"
# How run_test.py runs test files, as this prints it in /pytorch/test: the files it
# runs with nothing beside them, the files it runs in this container at all, the
# files whose custom handler spawns per-test --subprocess runs, those it runs once
# per backend, and those with any other handler, which ramjet can't run as it does:
# each with the handler's name.
ALLOWS = "import json, shutil, sys, run_test as rules; "
ALLOWS += "alone = [name for name in rules.TESTS if rules.must_serial(name)]; "
ALLOWS += "runs = rules.get_selected_tests(rules.parse_args()); "
ALLOWS += (
    "subproc = [name for name, fn in rules.CUSTOM_HANDLERS.items() "
    "if fn is rules.run_test_with_subprocess "
    "or 'run_test_with_class_supervisors' "
    "in getattr(getattr(fn, '__code__', None), 'co_names', ())]; "
    "dist_envs = [{'BACKEND': b, **env} "
    "for b, env in rules.DISTRIBUTED_TESTS_CONFIG.items() "
    "if (sys.platform != 'win32' or b == 'gloo') "
    "and (b != 'mpi' or shutil.which('mpiexec'))]; "
    "dist = {name: dist_envs "
    "for name, fn in rules.CUSTOM_HANDLERS.items() "
    "if fn is rules.test_distributed}; "
    "unknown = {name: getattr(fn, '__name__', str(fn)) "
    "for name, fn in rules.CUSTOM_HANDLERS.items() "
    "if name not in subproc and name not in dist}; "
)
ALLOWS += (
    "print(json.dumps({"
    "'alone': alone, "
    "'runs': runs, "
    "'subproc': subproc, "
    "'distributed': dist, "
    "'unknown': unknown"
    "}))"
)


# What prints the MiB in use on each GPU, every so many milliseconds
GPU_MEMORY = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
GPU_MEMORY += " --loop-ms={}"


class Request(TypedDict):
    """What a container is asked to list: tests of a file, under ramjet's defaults."""

    index: int  # which of the run's requests it is: its answer has the same
    name: str  # the test file, as run_test.py names it: nn/test_init
    targets: list[str]  # the node ids to list, with what is under each; none: all
    check: list[str]  # node ids to look for only
    env: dict[str, str]  # ramjet's defaults for the tests


class Listed(TypedDict):
    """What one process made of a request."""

    backend: str  # run_test.py's BACKEND for it, of a file that has backends
    status: str  # "ok" or "failed"
    reason: str  # why it failed or could not say which names exist, in a line
    error: str  # the end of the output if it failed, else empty
    ids: list[str]  # as pytest names them: test/test_nn.py::TestNN::test_linear
    serial: list[str]  # the file's tests marked @serialTest, whatever leaves them out
    # The request's node ids that no test has: None if the process could not say
    missing: list[str] | None
    odd: list[str]  # the ids that torchci names otherwise than identity() reads them


class Collected(TypedDict):
    index: int  # the request's
    name: str  # the test file, as run_test.py names it: nn/test_init
    # "ok"; "partial" if some of the file's backends failed; "failed"; or "excluded"
    # if run_test.py doesn't run the file here as ramjet reads it: then no ids
    status: str
    reason: str  # why, in a line, where the status or unchecked has something to say
    ids: list[str]  # as pytest names them: test/test_nn.py::TestNN::test_linear
    serial: list[str]  # the file's tests marked @serialTest, whatever leaves them out
    missing: list[str]  # the request's node ids that no test has
    unchecked: list[str]  # those that no listing has, where one could not say
    odd: list[str]  # the ids that torchci names otherwise than identity() reads them
    error: str  # the end of the output if collecting failed, else empty
    seconds: float  # how long collecting took
    container: str  # Modal's id for the container that did it
    alone: bool  # whether run_test.py runs the file with nothing beside it
    forked: bool  # whether collected via a pre-imported fork (collect.py)
    subproc: bool  # whether run_test.py runs each test via --subprocess
    backends: list[Listed]  # each backend's listing, of a file that has backends


class Note(TypedDict, total=False):
    """What ramjet's plugin noted of one pytest process of a shard: see
    serial._Notes. A process that ended early has left less."""

    launch: int  # which of the shard's launches of run_test.py it is of, from 1
    file: str | None  # the test file it launched, as node ids name it: test/test_nn.py
    backend: str  # run_test.py's BACKEND for it, or ""
    pid: int
    # What pytest was handed first in the file's place: a test of it, or another path
    target: str | None
    retry: bool  # whether run_test.py started it to run one test again
    report: str | None  # the path of torchci's report of it
    # The node ids it was to keep that no test has: None if it could not say
    missing: list[str] | None
    first: str | None  # the test it was about to run first
    count: int  # how many it was about to run
    repeats: bool  # whether one of them more than once
    status: int  # pytest's exit status
    raised: list[str]  # the types of the exceptions that ended it after its session


class Launch(TypedDict):
    """How a launch of run_test.py ended, of those that a shard takes, and what
    run_test.py said of its files before that."""

    # "exited"; "stalled": nothing moved for as long as a test gets, and ramjet
    # ended it; "gave_up": the shard's limit ended it; "missed": it exited once
    # pytest had found no test for the one it was handed, and the launch after it
    # stands in its place
    end: str
    code: int | None  # its exit code, if it exited: negative for a signal
    failed: dict[str, str]  # each file that it said failed, with what followed
    # Of each file whose log it printed, what followed each "Got exit code "
    exits: dict[str, list[str]]
    # How often it said that it executes the command of each file, from its word
    # that the file runs to the next such word: once for each turn of the file,
    # which leaves a note of its backend once it gets to pytest. The most that it
    # said so in one such stretch: a file that it splits has a stretch for each piece
    turns: dict[str, int]
    # The files that it runs each test of in a process of its own: a command that
    # it said it executes for them has --subprocess, or could not be read
    subproc: list[str]
    file: str | None  # stalled, or gave_up: the file that it had running
    # stalled: the test in flight, by node id, if a live process had it and one
    # name of the shard's is known to be it
    test: str | None
    # stalled: the outcome that the report has of that test's run, read back
    recorded: str | None


class _OptionalResult(TypedDict, total=False):
    sample_seconds: list[float]
    # The files whose log says that the command of a test ran again
    retried: list[str]
    # The files that passed with a log that the container could not read, which
    # can't say that no command of theirs ran again: their times are set aside
    unread_logs: list[str]
    # The backends that run_test.py runs a file under distributed/ on, of those
    # whose tests no listing had by backend, as the container read them: to
    # confirm that a name is no test, and of each such file in a shard where a
    # launch went wrong. There, None where it could not read them
    backends: dict[str, list[str] | None]
    # By file, as node ids name it, and by backend: the names that the backend's
    # processes say no test has, as the container concluded: see lacked
    lacks: dict[str, dict[str, list[str]]]
    disabled_list: bool  # False where the shard ran the tests that CI has disabled
    # The node ids that no process has a test for, in a file under distributed/
    # where the container could not read which backends such a file runs on
    unconfirmed: list[str]


class Ran(_OptionalResult):
    shard: int  # the number test.py gave it
    launches: list[Launch]  # in order: a note's launch counts them from 1
    limit: int  # the seconds a shard gets
    test_limit: int  # the seconds a launch gets without anything moving
    # torchci's reports, a JSON line per test run: by launch and file name, 1/<name>
    reports: dict[str, str]
    output: bytes  # what run_test.py printed, gzipped
    seconds: float  # how long the shard took
    container: str  # Modal's id for the container that ran it
    cores: float  # how many its processes kept busy, on average
    memory: int  # the most MiB in use in the container while it ran
    gpu_memory: int  # the most MiB in use on a GPU
    notes: list[Note]  # of each pytest process it started, in the order they started
    missing: list[str]  # the shard's node ids that its processes say no test has


Test = tuple[str, str, str]  # as torchci identifies it: file, suite and case name
# The node ids that test processes are to keep: by test file, and then by
# run_test.py's BACKEND, see serial.wanted
Kept = dict[str, dict[str, list[str]]]
# How far a shard is: how many tests of each of its files have ended, and the files
# currently running, each with the test it runs or ran last, if it has had one
Said = tuple[dict[str, int], dict[str, Test | None]]
Active = tuple[Path, dict[str, Any], Test]


@dataclass
class Sample:
    """First-attempt test body time, excluding the first case's device warmup."""

    sent: Counter[Test]
    first: tuple[int, Test] | None = None
    elapsed: dict[Test, int | None] = field(default_factory=dict)
    by: dict[Test, str] = field(default_factory=dict)  # the report of each's run

    def record(self, test: Test, run: dict[str, Any], report: str) -> None:
        if not self.sent[test]:
            return
        self.by.setdefault(test, report)
        start, end = run.get("started_at"), run.get("ended_at")
        if type(start) is int and (self.first is None or start < self.first[0]):
            self.first = start, test
        if (
            self.sent[test] == 1
            and test not in self.elapsed
            and run.get("rerun_number") == 0
            and run.get("outcome") in ("passed", "skipped", "xfailed")
            and type(start) is int
            and type(end) is int
            and 0 <= end - start <= SLOW_TEST_TIMEOUT_SECONDS * 1000
        ):
            self.elapsed[test] = end - start
        else:
            self.elapsed[test] = None

    def seconds(
        self, active: Active | None = None, only: Collection[Test] | None = None
    ) -> list[float]:
        """only has the tests that ran once, as a shard knows in the end."""
        if self.first is None:
            return []
        start, first = self.first
        seconds = [
            ms / 1000
            for test, ms in self.elapsed.items()
            if ms is not None and test != first and (only is None or test in only)
        ]
        if active:
            _, flight, test = active
            since = flight.get("started_at")
            now = time.time()
            if (
                self.sent[test] == 1
                and test not in self.elapsed
                and flight.get("rerun_number") == 0
                and (type(since) is int or type(since) is float)
                and start / 1000 <= since <= now
            ):
                seconds.append(now - since)
        return seconds


@dataclass
class Watch:
    """How far a shard is, read from what run_test.py and its test processes write
    as they run."""

    reports: Path  # torchci's, for the shard: each gets a line as a test's run ends
    output: Path  # what run_test.py prints: see PROCESS
    where: dict[Test, str]  # the test file that runs each of the shard's tests
    # The shard's test files, as run_test.py is told them and names them: see LABEL
    files: Collection[str] = ()
    read: dict[Path, int] = field(default_factory=dict)  # bytes of each, so far
    ended: set[Test] = field(default_factory=set)
    # The tests that have ended in each report, by the report's file name
    wrote: dict[str, set[Test]] = field(default_factory=dict)
    running: dict[str, Test | None] = field(default_factory=dict)
    # The test in flight at the last look: see active_inflight
    active: Active | None = None
    sample: Sample | None = None
    launch: int = 0  # the launch that runs: its reports have the tests in flight
    # What that launch's run_test.py has said: see Launch, and of each file that
    # passed, where its logs are saved, one for each turn
    failed: dict[str, str] = field(default_factory=dict)
    exits: dict[str, list[str]] = field(default_factory=dict)
    saved: dict[str, list[str]] = field(default_factory=dict)
    turns: dict[str, int] = field(default_factory=dict)
    subproc: set[str] = field(default_factory=set)
    stretch: dict[str, int] = field(default_factory=dict)  # of turns: see Launch
    # The shard's: see Ran.retried and Ran.unread_logs
    retried: set[str] = field(default_factory=set)
    unread: set[str] = field(default_factory=set)
    # The file whose log run_test.py is printing, with the line that ends it
    printing: tuple[str, bytes] | None = None
    copying: bool = False  # whether it copies lines of a log that it saved
    own: bool = True  # whether the output still has run_test.py's own lines
    forms: dict[bytes, re.Pattern[bytes]] = field(init=False)  # see LABEL

    def __post_init__(self) -> None:
        names = b"|".join(re.escape(name.encode()) for name in self.files)
        every = PROCESS, FAILED, SAVED, PRINTED
        self.forms = {form: re.compile(form % (names or rb"(?!)")) for form in every}

    def begin(self, launch: int, offset: int) -> None:
        """A launch starts, which prints from offset on, and has no file running."""
        self.launch, self.read[self.output] = launch, offset
        self.running.clear()
        self.failed, self.exits, self.saved, self.turns = {}, {}, {}, {}
        self.subproc, self.stretch = set(), {}
        self.printing, self.copying, self.own = None, False, True

    def cut(self) -> None:
        """ramjet has ended the launch. What run_test.py printed until then is
        heard: what the output gains from here on is ramjet's, with what the test
        processes had buffered, and none of it is run_test.py's own."""
        for line in self.fresh(self.output):
            self.hear(line)
        self.own = False

    def fresh(self, path: Path) -> list[bytes]:
        """The lines a file has gained since the last look."""
        try:
            with open(path, "rb") as file:
                file.seek(self.read.get(path, 0))
                *lines, rest = file.read().split(b"\n")  # the last: being written
                self.read[path] = file.tell() - len(rest)
        except OSError:
            return []
        return lines

    def active_inflight(self) -> Active | None:
        """The live report_inflight entry for a test currently running in this shard."""
        best: tuple[float, Path, dict[str, Any], Test] | None = None
        for path in Path(ROOT).glob(IN_FLIGHT):
            # Gone, being written, or of a test that is not this shard's
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                flight = json.loads(path.read_text())
                if not isinstance(flight, dict):
                    continue
                report_path = flight["path"]
                if not report_path.startswith(f"{self.reports}/{self.launch}/"):
                    continue
                expected = flight.get("report_size")
                if expected is not None and os.path.getsize(report_path) != expected:
                    continue
                named = flight["test"]
                test: Test = (named["file"], named["suite"], named["case_name"])
                if self.where.get(test) not in self.running:
                    continue
                started = float(flight.get("started_at", 0.0))
                if best is None or started >= best[0]:
                    best = (started, path, flight, test)
        return None if best is None else best[1:]

    def look(self) -> Said:
        """What the shard's test files have done, and do now: see Said."""
        for path in self.reports.glob("*/*.jsonl"):
            name = f"{path.parent.name}/{path.name}"
            for line in self.fresh(path):
                # Torn, or no run of torchci's
                with contextlib.suppress(ValueError, KeyError, TypeError):
                    run = json.loads(line)
                    if run["type"] == "run":
                        test = run["file"], run["suite"], run["case_name"]
                        self.ended.add(test)
                        self.wrote.setdefault(name, set()).add(test)
                        if self.sample is not None:
                            self.sample.record(test, run, name)
        for line in self.fresh(self.output):
            self.hear(line)
        self.active = self.active_inflight()
        if self.active:
            test = self.active[2]
            self.running[self.where[test]] = test
        done = Counter(self.where[test] for test in self.ended & self.where.keys())
        return dict(done), dict(self.running)

    def hear(self, line: bytes) -> None:
        """Take in a line of run_test.py's own. A log that it prints has what the
        file's processes wrote, and what run_test.py wrote there itself: each
        exit code it got, and common_utils' word that a command runs again.
        Either is read wherever a line has it, as it may follow what a process
        left unended. So what a test prints can add one, and can take none
        away: the line that ends the log holds the log's path, which
        run_test.py draws once the file's processes have ended. The lines that
        it copies out of a passing file's log are a test process's too: they
        follow its word of where it saved that log, up to the empty line that
        it ends them with, and each is set aside whatever it holds. No other
        line is taken for a copy. The command that it says it executes is read
        as the list of strings that it is: the file is the running one whose
        script is among them, and with --subprocess among them the file runs
        each test in a process of its own. A command that can't be read counts
        as a turn of each running file, and as one with --subprocess. Of what
        it says after a file failed, the first that says more than that stays:
        it says it of each piece of the file, and of all once more in the end."""
        if not self.own:
            return
        if self.printing:
            file, last = self.printing
            at = line.rfind(EXIT)
            if line == last:
                self.printing = None
            elif at >= 0:
                logged = line[at + len(EXIT) :].decode(errors="replace")
                self.exits[file].append(logged)
            if RETRIED in line:
                self.retried.add(file)
        elif self.copying:
            self.copying = bool(line)
        elif line.startswith(EXECUTING):
            command = None  # where it can't be read
            with contextlib.suppress(Exception):  # as literal_eval raises one
                listed = line[len(EXECUTING) - 1 :].decode().rpartition(" ... [")[0]
                parsed = ast.literal_eval(listed)
                if type(parsed) is list and all(type(arg) is str for arg in parsed):
                    command = parsed
            for name in self.running:
                if command is not None and f"{name}.py" not in command:
                    continue
                self.stretch[name] = self.stretch.get(name, 0) + 1
                self.turns[name] = max(self.turns.get(name, 0), self.stretch[name])
                if command is None or SUBPROCESS in command:
                    self.subproc.add(name)
        elif said := self.forms[PRINTED].match(line):
            self.printing = said[1].decode(errors="replace"), b"FINISHED " + line
            self.exits.setdefault(self.printing[0], [])
        elif said := self.forms[PROCESS].match(line):
            name = said[2].decode(errors="replace")
            if said[1] == b"Running":
                self.running[name], self.stretch[name] = None, 0
            else:
                self.running.pop(name, None)
        elif said := self.forms[FAILED].match(line):
            name = said[1].decode(errors="replace")
            if not self.failed.get(name):  # " " is not nothing
                self.failed[name] = said[2].decode(errors="replace")
            # Where its handler raised, no word that it finished follows
            self.running.pop(name, None)
        elif said := self.forms[SAVED].match(line):
            name, log = (part.decode(errors="replace") for part in said.groups())
            self.saved.setdefault(name, []).append(log)
            self.copying = True


def _format_timeout(seconds: float) -> str:
    whole = int(seconds)
    if whole == seconds and whole >= 60 and whole % 60 == 0:
        return f"{whole // 60}min"
    return f"{whole}s" if whole == seconds else f"{seconds:g}s"


def _append_timeout_run(
    inflight_path: Path, flight: Mapping[str, Any], limit: str
) -> bool:
    """Record a hung test as timed_out in its torchci report and clear report_inflight."""
    inflight_path.unlink(missing_ok=True)
    report_path = Path(flight["path"])
    try:
        with open(report_path, "rb") as report:
            size = report.seek(0, os.SEEK_END)
            report.seek(max(size - 1, 0))
            whole = report.read(1) in (b"", b"\n")  # no line that its process tore
    except OSError:
        return False
    expected = flight.get("report_size")
    if not whole or (expected is not None and size != expected):
        return False
    test = flight["test"]
    record = {
        "type": "run",
        "schema_version": "1.0",
        "id": str(uuid.uuid4()),
        "file": test["file"],
        "suite": test["suite"],
        "case_name": test["case_name"],
        "language": test.get("language", "python"),
        "declared_case_name": test.get("declared_case_name", test["case_name"]),
        "rerun_number": flight.get("rerun_number", 0),
        "outcome": "timed_out",
        "outcome_summary": f"timed out after {limit}",
        "started_at": int(flight.get("started_at", time.time()) * 1000),
        "ended_at": int(time.time() * 1000),
        "properties": {},
    }
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    with open(report_path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line.encode("utf-8", "replace").decode() + "\n")
    return True


def _settle(inflight: Path, flight: Mapping[str, Any], limit: str) -> str | None:
    """End the record of a test that hung: clear report_inflight, write the test as
    timed out unless its report has grown since it started, and return the
    outcome that the report then has of that run, read back from where the report
    ended as the test started. None if any of this failed, if the flight does
    not say where that is, or if no whole run of the test with the flight's
    number is there: an earlier run of it is not this one."""
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        size, number = flight.get("report_size"), flight.get("rerun_number", 0)
        _append_timeout_run(inflight, flight, limit)
        if type(size) is not int:
            return None
        with open(flight["path"], "rb") as report:
            report.seek(size)
            line = report.read().partition(b"\n")[0]
        run, test = json.loads(line), flight["test"]
        same = all(run[key] == test[key] for key in ("file", "suite", "case_name"))
        if same and run["type"] == "run" and run["rerun_number"] == number:
            return str(run["outcome"])
    return None


def owned(flight: Mapping[str, Any], said: Sequence[Note]) -> bool:
    """Whether the test in flight is a live process's: the report it is to go to
    is that of a process which runs now, and whose pytest session has not ended,
    as its note says. One that has ended and waits to be reaped does not run."""
    for note in said:
        if note.get("report") == flight.get("path") and "status" not in note:
            pid = note.get("pid")
            if not isinstance(pid, int):
                return False
            if not Path("/proc").is_dir():  # where a process that waits counts
                with contextlib.suppress(OSError):
                    os.kill(pid, 0)
                    return True
                return False
            with contextlib.suppress(OSError, IndexError):
                stat = Path(f"/proc/{pid}/stat").read_text()
                return stat.rpartition(")")[2].split()[0] not in "ZX"
    return False


def report_of(note: Note) -> str | None:
    """The name that a shard's answer has for the report of a process: see Ran."""
    report = note.get("report")
    launch = note.get("launch")
    return f"{launch}/{Path(report).name}" if isinstance(report, str) else None


def reran(
    notes: Sequence[Note], retried: Collection[str], launches: Sequence[Launch] = ()
) -> tuple[set[str], set[str]]:
    """The tests, by node id, and the test files, as node ids name them, that may
    have run more than once in a shard, whatever torchci's reports have of them:
    their times are not kept. Which run undoes which is another matter, see
    test.outcomes. A test that run_test.py started a process for to run it
    again, and one that more than one process of a backend was handed as its
    target: one process on each backend is one run on each. Every test of a
    file where a process that run_test.py started to run a test again does not
    say which it had, and of a file in retried: one whose log says that the
    command of a test ran again, without saying whose, or whose log could not
    be read. And every test of a file that runs each test in a process of its
    own, in a launch that was cut while the file ran, which prints no log of
    it, or in one where run_test.py said that the file failed: a file that the
    launch says so of, see Launch, and one with a process that was handed a
    test."""
    tests: set[str] = set()
    files = {f"test/{name}.py" for name in retried}
    handed: Counter[tuple[Any, str]] = Counter()
    alone = set()  # by launch, the files with a process that was handed a test
    for note in notes:
        first, target = note.get("first"), note.get("target")
        if isinstance(target, str):
            handed[note.get("backend"), target] += 1
            alone.add((note.get("launch"), note.get("file")))
        if note.get("retry") and isinstance(first, str) and note.get("count") == 1:
            tests.add(first)
        elif note.get("retry"):
            files.add(str(note.get("file")))
    for number, how in enumerate(launches, 1):
        cut = [how["file"]] if how["end"] in ("stalled", "gave_up") else []
        said = how["failed"] if how["end"] != "missed" else ()
        named = {f"test/{name}.py" for name in (*cut, *said)}
        each = {f"test/{name}.py" for name in how["subproc"]}
        files |= {file for file in named if file in each or (number, file) in alone}
    again = {target for (_, target), times in handed.items() if times > 1}
    return tests | again, files


def owners(sent: Iterable[str], collected: bool) -> dict[Test, list[str]]:
    """The names of a shard that a run may be of, by what torchci names the run:
    see identity. A name with a "::" in what identity() reads as its case may be
    a test of a nested class, which torchci names by that class: where another
    name that was sent reads so, a run may be either's. The class may end at
    any "::" of it, and what follows is the test's name, with every "::" of its
    own. A name that a listing found needs none of this, as collected says: its
    key is the one that the listing saw."""
    keys: dict[Test, list[str]] = {}
    nested = []  # the names with a "::" in what identity() reads as their case
    for nodeid in sent:
        key = identity(nodeid)
        keys.setdefault(key, []).append(nodeid)
        if "::" in key[2].partition("[")[0]:
            nested.append((nodeid, key))
    for nodeid, (file, _, case) in nested if not collected else ():
        base, bracket, rest = case.partition("[")
        parts = base.split("::")
        for cut in range(1, len(parts)):
            name = "::".join(parts[cut:])
            other = file, parts[cut - 1], f"{name}{bracket}{rest}"
            if other in keys and nodeid not in keys[other]:
                keys[other].append(nodeid)
    return keys


def whose(may: Mapping[Test, list[str]], test: Test, note: Note | None) -> list[str]:
    """The names of a shard that a run may be of, by what torchci names it: see
    owners, which may has. Where more than one may own it, it is the one test's
    that the process which wrote it had alone, as its note says, if that is one
    of them: else it stays any of theirs."""
    names = may.get(test, [])
    one = note.get("first") if note and note.get("count") == 1 else None
    return [str(one)] if len(names) > 1 and one in names else names


def ended(
    wrote: Mapping[str, Collection[Test]],
    notes: Sequence[Note],
    may: Mapping[Test, list[str]],
) -> dict[str | None, set[str]]:
    """The names of a shard that have a run of their own: by the backend of the
    process that wrote it, and under None on whichever. wrote has the runs of
    each report, as torchci names them: see Watch. A run is one name's where
    whose says so, with the note of the process that wrote the report: one that
    stays more than one name's is none's. A report that no note names, or more
    than one, has no backend."""
    claims = Counter(report_of(note) for note in notes)
    by = {key: note for note in notes if claims[key := report_of(note)] == 1}
    found: dict[str | None, set[str]] = {None: set()}
    for report, tests in wrote.items():
        note = by.get(report)
        backend = note.get("backend") if note else None
        for test in tests:
            names = whose(may, test, note)
            if len(names) == 1:
                found[None].add(names[0])
                if isinstance(backend, str):
                    found.setdefault(backend, set()).add(names[0])
    return found


def environ(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of what a container runs in /pytorch: the container's, with
    the variables in env, ramjet's defaults for the tests it runs, and with ramjet's
    plugin for pytest to import."""
    # Modal's PYTHONPATH holds its own packages and the tools/ it mounts to import
    # this module, which would shadow /pytorch/tools; the image sets none
    kept = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    return {**kept, "PYTHONPATH": PLUGIN_DIR, **(env or {})}


def expressible(nodeid: str) -> bool:
    """Whether pytest's command line can name the test. Its target parser cannot
    read back a node id with a newline in it, or with "::" inside the method name,
    and no argument of a process can hold a NUL."""
    if "\n" in nodeid or "\0" in nodeid:
        return False
    return "::" not in identity(nodeid)[2].partition("[")[0]


def observed(notes: Sequence[Note]) -> dict[str, list[str]]:
    """Of each file of a shard, as node ids name it, the backends that left a
    note, in the order they first did."""
    backends: dict[str, list[str]] = {}
    for note in notes:
        file, backend = note.get("file"), note.get("backend")
        if isinstance(file, str) and isinstance(backend, str):
            if backend not in backends.setdefault(file, []):
                backends[file].append(backend)
    return backends


def lacked(
    notes: Sequence[Note], sent: Sequence[Kept]
) -> dict[tuple[str, str], set[str]]:
    """By file and backend, the names that a backend of a shard lacks, as its
    processes say: a process of it says that no test has the name, and none
    of its processes has a test for it. One that has it outweighs one that says
    so. A process says which of the names it was to keep no test has, once it
    has collected its file's tests, unless pytest was handed a test in the
    file's place: one that could not say says nothing. sent has what the
    processes of each launch were to keep, by file as node ids name it and by
    backend, as --ramjet-ids had it: a process that says so of a name it was
    not to keep says nothing, and it has only what it was to keep. Only the
    container has sent: test.py reads what this comes to, see Ran.lacks."""
    said: dict[tuple[str, str], list[tuple[set[str], set[str]]]] = {}
    for note in notes:
        file, backend, lacks = (note.get(key) for key in ("file", "backend", "missing"))
        if not (isinstance(file, str) and isinstance(backend, str)):
            continue
        if not isinstance(lacks, list) or not all(isinstance(n, str) for n in lacks):
            continue  # it could not say
        table = sent[note["launch"] - 1].get(file, {})
        kept = set(table.get(backend, table.get("", ())))
        if kept.issuperset(lacks):
            said.setdefault((file, backend), []).append((kept, set(lacks)))
    lacking = {}
    for group, each in said.items():
        names = set().union(*(lacks for _, lacks in each))
        for kept, lacks in each:
            names -= kept - lacks
        lacking[group] = names
    return lacking


def turns_of(
    lists: Mapping[str, Collection[str]],
    backends: Collection[str] | None,
    noted: Collection[str],
) -> list[str]:
    """The turns of a file in a shard, as the worker and the driver both read
    them: the backends that were to run its tests, "" for a file that has none.
    Those that a listing assigned, where lists has by backend what the shard's
    first launch was told: that stands. Else the file was sent as one, and has
    the backends that run_test.py runs it on, where they were read, together
    with those that left a note: one that could not say which names it has is
    a turn too."""
    named = [name for name in lists if name]
    return named or list(dict.fromkeys([*(backends or ()), *noted]))


def absent(
    notes: Sequence[Note], sent: Sequence[Kept], backends: Mapping[str, list[str]]
) -> list[str]:
    """The node ids of a shard that its processes say no test has. sent has what
    the processes of each launch were to keep, by file as node ids name it and by
    backend, as --ramjet-ids had it, and backends the backends of each file that
    run_test.py runs once on each, where they were read. An id is absent if each
    turn of its file that was to keep it as the shard started lacks it: see
    turns_of and lacked. A turn without a process says nothing, nor does one
    whose processes could not say: an id that it was to keep stays."""
    seen, lacking = observed(notes), lacked(notes, sent)
    gone: list[str] = []
    for file, lists in sent[0].items() if sent else ():
        every = lists.get("", ())
        on = {
            turn: set(lists.get(turn, every))
            for turn in turns_of(lists, backends.get(file), seen.get(file, ()))
        }
        for nid in dict.fromkeys(nid for kept in lists.values() for nid in kept):
            had = [turn for turn, kept in on.items() if nid in kept]
            if had and all(nid in lacking.get((file, turn), ()) for turn in had):
                gone.append(nid)
    return gone


def unfound(notes: Sequence[Note], target: str) -> bool:
    """Whether the notes of a launch say that pytest found no test for the target
    it was handed, and no more than that: each process was handed that target,
    ended on a usage error before it had chosen its tests, and raised nothing
    after. A launch whose processes left no note says nothing."""
    plain = [
        note.get("target") == target
        and note.get("status") == 4
        and "count" not in note
        and not note.get("raised")
        for note in notes
    ]
    return bool(plain) and all(plain)


def notes(directory: Path, launch: int) -> list[Note]:
    """What the pytest processes of a shard's launch noted, each in a file of the
    directory, in the order they started."""
    texts = [path.read_text(errors="replace") for path in sorted(directory.iterdir())]
    return [cast(Note, {**noted(text), "launch": launch}) for text in texts]


def listing(request: Request, pytest_args: list[str], scratch: str) -> list[str]:
    """What python gets, in /pytorch/test, to list the tests of a request's file.
    ramjet's plugin reads the request's node ids from files in scratch, and writes
    what it finds where PAYLOAD says: see decode. pytest gets no target: a node id
    that names nothing would end it."""
    # Launched as run_test.py launches it, so the file's __main__ guard decides
    # here too: pytest alone collects files that guard never lets run. And with
    # CI's slow list, as a shard's launch has it: the tests on it run only where
    # PYTORCH_TEST_WITH_SLOW is set, and one listed that doesn't run counts as
    # not run
    launch = [f"{request['name']}.py", "--use-pytest", "--collect-only", SLOW_LIST]
    plugin = ["-p", PLUGIN]
    for option, names in (("names", request["targets"]), ("check", request["check"])):
        Path(scratch, option).write_text(json.dumps(names))
        plugin.append(f"--ramjet-{option}={scratch}/{option}")
    plugin += ["--ramjet-ids=", "--ramjet-notes="]  # a listing has neither
    # ramjet's own after yours, each of them, so that yours can't take their place.
    # With the verbosity last, a -v among yours can't make pytest print a tree of
    # the tests
    return [*launch, *pytest_args, *plugin, "--verbosity=-1"]


def payload(path: Path) -> bytes | None:
    """What ramjet's plugin wrote where a listing has it, byte for byte: None if
    that can't be read."""
    try:
        return path.read_bytes()
    except OSError:
        return None


def decode(wrote: bytes, name: str, names: Collection[str]) -> dict[str, Any] | str:
    """What ramjet's plugin wrote of a listing of a test file that was asked for
    names, or why that is no listing. A listing is a JSON object in UTF-8. Its ids,
    serial and odd are lists of the file's node ids, its missing is a list of the
    names asked for, or null, and its foreign says whether pytest made tests and
    none of them was the file's: that is no listing of the file. Each id and name
    is text that UTF-8 can hold, as what reads a listing takes it to be."""
    unreadable = "what ramjet's plugin wrote is unreadable"
    try:
        data = json.loads(wrote.decode())
    except (ValueError, RecursionError):  # no UTF-8, no JSON, or nested too deep
        return unreadable
    fields = ("ids", "serial", "odd", "missing", "foreign")
    if not isinstance(data, dict):
        return unreadable
    if any(field not in data for field in fields):
        return "pytest started, and ended before it had listed the tests"
    lacks = data["missing"]
    lists = [data[field] for field in fields[:3]] + ([] if lacks is None else [lacks])
    for ids in lists:
        if not isinstance(ids, list) or not all(isinstance(nid, str) for nid in ids):
            return unreadable
        if any(map(LONE.search, ids)):
            return unreadable
    if not isinstance(data["foreign"], bool):
        return unreadable
    if data["foreign"]:
        return "pytest was handed another file in its place"
    under = f"test/{name}.py::"
    if not all(nid.startswith(under) for ids in lists[:3] for nid in ids):
        return "its listing has tests of another file"
    if lacks is not None and not set(lacks) <= set(names):
        return "its listing lacks names that it was not asked for"
    return data


def judge(
    request: Request,
    code: int | None,
    wrote: bytes | None,
    said: str,
    backend: str = "",
) -> Listed:
    """What a process made of a request, from its exit code, None if it was ended
    for taking too long, and from what ramjet's plugin wrote, see payload: never
    from what it printed, said, which is only there to read. A file that starts no
    pytest writes nothing: it has no tests, and can't say which names exist."""
    listed: Listed = {
        "backend": backend,
        "status": "ok",
        "reason": "",
        "error": "",
        "ids": [],
        "serial": [],
        "missing": None,
        "odd": [],
    }
    if code is None:
        failed = f"still collecting after {COLLECT_SECONDS} s"
    elif code:
        failed = f"python exited with {code}"
    elif wrote is None:
        failed = "what ramjet's plugin wrote can't be read"
    elif not wrote:
        listed["reason"] = "it started no pytest"
        return listed
    else:
        names = [*request["targets"], *request["check"]]
        found = decode(wrote, request["name"], names)
        if isinstance(found, dict):
            listed["ids"], listed["serial"] = found["ids"], found["serial"]
            listed["missing"], listed["odd"] = found["missing"], found["odd"]
            if found["missing"] is None:
                listed["reason"] = "pytest was not handed the file as ramjet names it"
            return listed
        failed = found
    listed["status"], listed["reason"], listed["error"] = "failed", failed, said
    return listed


def allows() -> dict[str, Any]:
    """How run_test.py runs test files in this container: see ALLOWS."""
    output = {"capture_output": True, "text": True}
    command = [sys.executable, "-c", ALLOWS]
    done = subprocess.run(command, cwd=f"{ROOT}/test", env=environ(), **output)
    if done.returncode != 0:
        raise RuntimeError(f"can't read the container:\n{done.stderr[-TAIL:]}")
    return json.loads(done.stdout.splitlines()[-1])


def _proc_table() -> dict[int, tuple[int, int, int]]:
    """Linux /proc snapshot: pid -> (ppid, pgrp, starttime)."""
    table: dict[int, tuple[int, int, int]] = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return table
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text()
        except OSError:
            continue
        _, sep, after = text.rpartition(")")
        if not sep:
            continue
        fields = after.split()
        if len(fields) > 19:
            table[int(entry.name)] = (int(fields[1]), int(fields[2]), int(fields[19]))
    return table


def _descendants(
    roots: Iterable[int], table: Mapping[int, tuple[int, int, int]]
) -> tuple[set[int], set[int]]:
    """All descendant pids of roots and their process groups."""
    children: dict[int, list[int]] = {}
    for pid, (ppid, _, _) in table.items():
        children.setdefault(ppid, []).append(pid)
    pids: set[int] = set()
    pgids: set[int] = set()
    stack: list[int] = []
    for root in roots:
        stack.extend(children.get(root, ()))
    while stack:
        pid = stack.pop()
        if pid in pids:
            continue
        pids.add(pid)
        if pid in table:
            pgids.add(table[pid][1])
        stack.extend(children.get(pid, ()))
    return pids, pgids


def _pipe_logs(root_pid: int) -> list[Path]:
    """Open run_test.py --pipe-logs temp files held by root_pid or its descendants."""
    table = _proc_table()
    if not table:
        return []
    descendants, _ = _descendants([root_pid], table)
    found: list[Path] = []
    seen: set[Path] = set()
    for pid in (root_pid, *descendants):
        try:
            entries = list(Path(f"/proc/{pid}/fd").iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                target = os.readlink(entry)
            except OSError:
                continue
            if target.endswith("_toprint.log"):
                path = Path(target)
                if path not in seen:
                    seen.add(path)
                    found.append(path)
    return found


def _dump_pipe_logs(paths: Iterable[Path], printed: Any) -> None:
    """Append buffered --pipe-logs files from a killed run to shard output."""
    for path in paths:
        try:
            data = path.read_bytes()
        except OSError:
            continue
        with contextlib.suppress(OSError):
            path.unlink()
        if data:
            printed.seek(0, os.SEEK_END)
            printed.write(f"\n[ramjet] buffered log ({path.name}):\n".encode())
            printed.write(data)
            if not data.endswith(b"\n"):
                printed.write(b"\n")
            printed.flush()


def _note(printed: Any, text: str) -> None:
    """Add a line of ramjet's own to a shard's output."""
    printed.seek(0, os.SEEK_END)
    printed.write(f"\n[ramjet] {text}\n".encode())
    printed.flush()


def kill_tree(
    process: subprocess.Popen[Any], grace: float = 5.0, hard_root: bool = False
) -> tuple[int, Any]:
    """Terminate process and every descendant, including children that started
    their own sessions. When hard_root is True, SIGKILL process first so a
    parent runner (run_test.py) cannot race to record a killed child as crashed."""
    my_pgrp = os.getpgrp()
    before = _proc_table()
    root_start = before[process.pid][2] if process.pid in before else 0
    seen_pids, seen_pgids = _descendants([process.pid], before)
    seen_pgids.add(process.pid)
    reaped: tuple[int, Any] | None = None
    if hard_root:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGKILL)
        _, status, rusage = os.wait4(process.pid, 0)
        reaped = (status, rusage)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            pid, status, rusage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                reaped = (status, rusage)
                break
            time.sleep(0.05)
    after = _proc_table()
    if after:
        more_pids, more_pgids = _descendants([process.pid, *seen_pids], after)
        seen_pids |= more_pids
        seen_pgids |= more_pgids
        seen_pgids.discard(my_pgrp)
        killed_pgids: set[int] = set()
        for pid, (_, pgrp, start) in after.items():
            if pid == os.getpid() or start < root_start:
                continue
            if pgrp in seen_pgids and pgrp not in killed_pgids:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pgrp, signal.SIGKILL)
                killed_pgids.add(pgrp)
            if pid in seen_pids or pgrp in seen_pgids:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    if reaped is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        _, status, rusage = os.wait4(process.pid, 0)
        reaped = (status, rusage)
    process.returncode = os.waitstatus_to_exitcode(reaped[0])
    return reaped


def _end(
    process: subprocess.Popen[Any], printed: Any, watch: Watch, hard_root: bool
) -> float:
    """Kill a shard's run_test.py with every process it started, add what they had
    buffered for --pipe-logs to the shard's output, and return its CPU seconds.
    The watch hears what run_test.py printed, and nothing of what is added."""
    pipe_logs = _pipe_logs(process.pid)
    _, rusage = kill_tree(process, hard_root=hard_root)
    watch.cut()
    _dump_pipe_logs(pipe_logs, printed)
    return rusage.ru_utime + rusage.ru_stime


def in_use() -> int:
    """The MiB of memory in use in this container, each page once, as its cgroup
    counts them. Its processes' own counts add up to several times that: each
    names the pages it shares with others."""
    kib = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, _, rest = line.partition(":")
        kib[name] = int(rest.split()[0])
    return (kib["MemTotal"] - kib["MemAvailable"]) // 1024


@contextlib.contextmanager
def gauged() -> Iterator[list[int]]:
    """For the block, the MiB in use on each GPU are read every TELL_SECONDS: after
    it, the list holds them. None without nvidia-smi, as where there is no GPU."""
    read: list[int] = []
    every = GPU_MEMORY.format(int(1000 * TELL_SECONDS)).split()
    pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL, "text": True}
    try:
        gauge = subprocess.Popen(every, **pipes)
    except OSError:
        yield read
        return
    try:
        yield read
    finally:
        gauge.kill()
        said, _ = gauge.communicate()
        read += [int(mib) for mib in said.split() if mib.isdigit()]


def disabled_list(path: Path) -> bool:
    """Whether the file is a list of CI's disabled tests: each with its issue's link
    and the platforms it is disabled on."""
    try:
        listed = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(listed, dict) and all(
        isinstance(entry, list)
        and len(entry) == 2
        and isinstance(entry[0], str)
        and isinstance(entry[1], list)
        and all(isinstance(platform, str) for platform in entry[1])
        for entry in listed.values()
    )


def fetch_disabled(output: Any = None, env: dict[str, str] | None = None) -> bool:
    """Download CI's disabled-tests list to where --import-disabled-tests reads it,
    and say whether that put a list there. The download takes a file it finds for
    the list, up to three hours old, and exits 0 without one. So it gets an empty
    directory, and only a list leaves it."""
    place = Path(ROOT, "test", DISABLED_FILE)
    try:
        with tempfile.TemporaryDirectory(dir=ROOT) as fresh:
            subprocess.run(
                [sys.executable, "-c", DISABLED, fresh],
                cwd=ROOT,
                env=environ() if env is None else env,
                stdout=subprocess.DEVNULL if output is None else output,
                stderr=subprocess.DEVNULL if output is None else subprocess.STDOUT,
            )
            if valid := disabled_list(Path(fresh, DISABLED_FILE)):
                os.replace(Path(fresh, DISABLED_FILE), place)
            else:
                place.unlink(missing_ok=True)
    except OSError:
        return False
    return valid


_FETCH_LOCK = threading.Lock()
_ALLOWS_LOCK = threading.Lock()
# The slots of this container that a shard has: Modal runs several shards in it at
# once, and each says which it has, for test.py's progress
_SLOTS: set[int] = set()
_SLOTS_LOCK = threading.Lock()


@contextlib.contextmanager
def slot() -> Iterator[int]:
    """For the block, the lowest of this container's slots that no shard has, from 1."""
    with _SLOTS_LOCK:
        mine = min(set(range(1, len(_SLOTS) + 2)) - _SLOTS)
        _SLOTS.add(mine)
    try:
        yield mine
    finally:
        _SLOTS.discard(mine)


class Worker:
    allows: dict[str, Any] | None = None
    disabled: Future[bool] | None = None
    fetched = False  # whether the container is done fetching CI's disabled tests

    def _allows(self) -> dict[str, Any]:
        """Read allows lazily on first collect() so containers that only run
        shards skip an extra torch-importing subprocess."""
        if self.allows is None:
            with _ALLOWS_LOCK:
                if self.allows is None:
                    self.allows = allows()
        return self.allows

    def _distributed(self, files: Iterable[str]) -> set[str]:
        """Those of the files that test_distributed runs once per backend. They are
        under distributed/, so a shard without such a file never reads allows."""
        named = {file for file in files if file.startswith("distributed/")}
        return named & self._allows()["distributed"].keys() if named else named

    @modal.enter()
    def sync(self) -> None:
        """Once per container, what run.sync_files does to a runner: rm for the files
        deleted, then a tar of those changed."""
        for path in filter(None, Path(DELETED).read_text().split("\0")):
            Path(ROOT, path).unlink(missing_ok=True)
        if Path(CHANGES).stat().st_size:  # empty when no file changed
            subprocess.run(["tar", "-xf", CHANGES], cwd=ROOT, check=True)
        # Download CI's disabled-tests list once so concurrent run() calls never race
        pool = ThreadPoolExecutor(1)
        self.disabled = pool.submit(fetch_disabled)
        pool.shutdown(wait=False)

    @modal.method()
    def collect(
        self,
        requests: list[Request],
        pytest_args: list[str],
        queue: str,
        union: Mapping[str, str] | None = None,
    ) -> list[Collected]:
        """Each request's answer, in the order of requests. As a request's tests are
        listed, say its index on the queue with that id, for test.py's progress.
        union has ramjet's variables across the run."""
        told = modal.Queue.from_id(queue)
        found = {}
        for answer in self.files(requests, pytest_args, union):
            found[answer["index"]] = answer
            # Without waiting: the files are listed whether or not the queue takes it
            with contextlib.suppress(Exception):
                told.put(answer["index"], block=False)
        return [found[request["index"]] for request in requests]

    def files(
        self,
        requests: list[Request],
        pytest_args: list[str],
        union: Mapping[str, str] | None = None,
    ) -> Iterator[Collected]:
        """Each request's answer, as it comes. A file that run_test.py doesn't run in
        this container, or runs with a handler that ramjet doesn't know, has no tests
        to list. Of the others, AT_ONCE are listed at a time. Up to as many, each by
        a process of its own. More, by forks of one process, and those that fail
        there by a process of their own after all: a file's failure is always that
        of its own process."""
        allows_data = self._allows()
        runs, unknown = set(allows_data["runs"]), allows_data["unknown"]
        dist = allows_data["distributed"]
        forkable: list[Request] = []
        standalone: list[Request] = []
        for request in requests:
            name = request["name"]
            # collect.py's pre-imported parent starts under the run's variables. A
            # file asked for under others, or that needs per-backend variables
            # (test_distributed), cannot share it: such files run in fresh per-file
            # subprocesses.
            apart = name in dist or request["env"] != (union or {})
            if name not in runs:
                unrun = "run_test.py doesn't run it in this container"
                yield self.answer(request, [], excluded=unrun)
            elif name in unknown:
                how = f"run_test.py runs it with {unknown[name]}, which ramjet can't"
                yield self.answer(request, [], excluded=how)
            else:
                (standalone if apart else forkable).append(request)
        if len(forkable) > AT_ONCE:
            forkable = yield from self.fork(forkable, pytest_args, union)
        with ThreadPoolExecutor(AT_ONCE) as pool:

            def one(request: Request) -> Collected:
                return self.collect_file(request, pytest_args)

            yield from pool.map(one, [*forkable, *standalone])

    def fork(
        self,
        requests: list[Request],
        pytest_args: list[str],
        env: Mapping[str, str] | None = None,
    ) -> Generator[Collected, None, list[Request]]:
        """The answer of each request whose fork exits 0, under env, as it ends:
        whatever it left, that is what the file makes of the request. Return the
        other requests, for a process of their own to say why: those whose fork
        failed or was ended, and those that FORKS had left when it died."""
        with tempfile.TemporaryDirectory() as scratch:
            waiting, jobs = {}, []
            for request in requests:
                index = request["index"]
                # What the request's listing reads, and what ramjet's plugin writes:
                # nothing, for a file that starts no pytest
                place = Path(scratch, str(index))
                place.mkdir()
                (place / "payload").touch()
                job: dict[str, Any] = {"index": index, "file": request["name"]}
                job["argv"] = listing(request, pytest_args, str(place))
                job["env"] = {PAYLOAD: str(place / "payload")}
                jobs.append(job)
                waiting[index] = request
            work = {"jobs": jobs, "at_once": AT_ONCE, "seconds": COLLECT_SECONDS}
            Path(scratch, "work.json").write_text(json.dumps(work))
            command = [sys.executable, "-bb", FORKS, f"{scratch}/work.json"]
            # A session of its own, so that its forks can be ended with it
            where: dict[str, Any] = {"cwd": f"{ROOT}/test", "env": environ(env)}
            where["start_new_session"] = True
            read, write = os.pipe()
            forks = subprocess.Popen(command, stdout=write, **where)
            os.close(write)
            with forks, open(read) as said:
                try:
                    for line in said:
                        index, code, seconds = json.loads(line)
                        if code == 0:
                            request = waiting.pop(index)
                            wrote = payload(Path(scratch, str(index), "payload"))
                            listed = judge(request, code, wrote, "")
                            yield self.answer(request, [listed], seconds, forked=True)
                finally:  # also when the caller wants no more
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(forks.pid, signal.SIGKILL)
        return list(waiting.values())

    def _run_collect(
        self,
        request: Request,
        pytest_args: list[str],
        backend: Mapping[str, str] | None = None,
    ) -> tuple[int | None, bytes | None, str]:
        """List a request's tests in a process of its own, with a backend's
        variables if its file has backends. Return its exit code, None if it took
        too long, what ramjet's plugin wrote, see payload, and the end of what it
        printed."""
        with tempfile.TemporaryDirectory() as scratch:
            wrote = Path(scratch, "payload")
            wrote.touch()  # empty, for a file that starts no pytest
            env = {**environ(request["env"]), **(backend or {}), PAYLOAD: str(wrote)}
            where = {"cwd": f"{ROOT}/test", "env": env, "timeout": COLLECT_SECONDS}
            command = [sys.executable, "-bb", *listing(request, pytest_args, scratch)]
            code: int | None = None
            try:
                done = subprocess.run(command, capture_output=True, **where)
                code, printed = done.returncode, done.stderr + done.stdout
            except subprocess.TimeoutExpired as late:  # with what it had printed
                printed = (late.stderr or b"") + (late.stdout or b"")
            said = printed.decode(errors="replace")[-TAIL:]
            return code, payload(wrote), said

    def collect_file(self, request: Request, pytest_args: list[str]) -> Collected:
        """The tests run_test.py would run here of those a request asks for, listed
        by a process of its own, under the request's variables."""
        start = time.monotonic()
        dist_envs = self._allows()["distributed"].get(request["name"])
        if dist_envs is None:
            listed = judge(request, *self._run_collect(request, pytest_args))
            return self.answer(request, [listed], time.monotonic() - start)
        # test_distributed() runs the file once per active backend with BACKEND,
        # WORLD_SIZE, and TEMP_DIR set: list each backend's tests. With no target
        # for pytest, a class that only some backends have ends none of them
        backends: list[Listed] = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            Path(tmp_dir, "barrier").mkdir()
            Path(tmp_dir, "test_dir").mkdir()
            for dist_env in dist_envs:
                how = {**dist_env, "TEMP_DIR": tmp_dir}
                ended = self._run_collect(request, pytest_args, how)
                backends.append(judge(request, *ended, dist_env["BACKEND"]))
        return self.answer(request, backends, time.monotonic() - start)

    def answer(
        self,
        request: Request,
        parts: Sequence[Listed],
        seconds: float = 0.0,
        forked: bool = False,
        excluded: str = "",
    ) -> Collected:
        """A request's answer, from the process that listed its file, or from one
        for each backend that run_test.py runs the file on: the tests of them all.
        It is "partial" if some of the processes failed, and "failed" if all did.
        Of the request's names, one is missing if every process says that no test
        has it. One that no process has is unchecked if a process could not say: it
        failed, started no pytest, was not handed the file as ramjet names it, or
        there is no backend here. excluded is why the file has no listing at all."""
        ok = [part for part in parts if part["status"] == "ok"]
        status = "ok" if len(ok) == len(parts) else "partial" if ok else "failed"
        says = [set(part["missing"]) for part in parts if part["missing"] is not None]
        names = dict.fromkeys([*request["targets"], *request["check"]])
        absent = [name for name in names if all(name in lacks for lacks in says)]
        sure = bool(excluded) or bool(parts) and len(says) == len(parts)
        reasons, errors = [], []
        for part in parts:
            tag = f"[{part['backend']}] " if part["backend"] else ""
            reasons += [f"{tag}{part['reason']}"] if part["reason"] else []
            errors += [f"{tag}{part['error']}"] if part["error"] else []
        if not parts and absent:
            reasons.append("run_test.py runs it on no backend here")
        dist, allows_data = bool(parts) and bool(parts[0]["backend"]), self._allows()
        name = request["name"]
        return {
            "index": request["index"],
            "name": name,
            "status": "excluded" if excluded else status,
            "reason": excluded or "\n".join(reasons),
            "ids": list(dict.fromkeys(nid for part in parts for nid in part["ids"])),
            "serial": list(dict.fromkeys(n for part in parts for n in part["serial"])),
            "missing": absent if sure and not excluded else [],
            "unchecked": [] if sure else absent,
            "odd": list(dict.fromkeys(nid for part in parts for nid in part["odd"])),
            "error": "\n".join(errors),
            "seconds": seconds,
            "container": os.environ.get("MODAL_TASK_ID", ""),
            "alone": name in allows_data["alone"],
            "forked": forked,
            "subproc": name in allows_data["subproc"],
            "backends": list(parts) if dist else [],
        }

    @modal.method()
    def run(
        self,
        shard: int,
        tests: dict[str, list[str]],
        queue: str,
        by_backend: Mapping[str, Mapping[str, list[str]]],
        threads: int,
        args: list[str],
        slots: int = 1,
        env: Mapping[str, str] | None = None,
        sample: bool = False,
    ) -> Ran:
        """Run a single-process shard: some tests, by node id, of some of
        run_test.py's test files, with so many threads, a failure retried in a new
        process, and without the tests on CI's slow and disabled lists. ramjet's
        plugin keeps each test process to the shard's tests of its file, and leaves
        a note of it: the notes say which of the tests no process has. by_backend
        has, for a file that run_test.py runs once on each backend and whose tests
        a listing found, the shard's tests that each backend's listing has: a
        backend's processes keep those, and no other. It has an empty entry for
        each other file that a listing found, which has no backends. When Modal
        runs `slots` > 1 shards concurrently in one container, sets
        NUM_PARALLEL_PROCS so PyTorch's common_utils caps per-process CUDA memory as
        CI does. As the shard starts, and then every TELL_SECONDS in which progress
        changed, report which slot it has and how far its files are on the queue.
        Sample shards also report elapsed test time during long-running cases.
        Each launch of run_test.py has its reports and its notes in a directory of
        its own, and the answer says how each launch ended: see Launch."""
        python, env, start = sys.executable, environ(env), time.monotonic()
        env["PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL"] = "1"
        if slots > 1:
            env["NUM_PARALLEL_PROCS"] = str(slots)
        else:
            env.pop("NUM_PARALLEL_PROCS", None)
        # Modal sets every library's threads to the container's cores, which suits
        # one process: so many of them wait on each other more than they work
        libraries = {name for name in env if name.endswith("_NUM_THREADS")}
        libraries |= {"OMP_NUM_THREADS", "MKL_NUM_THREADS"}  # which torch reads
        env |= dict.fromkeys(libraries, str(threads))
        container = os.environ.get("MODAL_TASK_ID", "")
        told = modal.Queue.from_id(queue)
        last: Said = ({}, {})
        with slot() as mine, tempfile.TemporaryDirectory() as scratch:
            # Without waiting: the shard runs whether or not the queue takes it
            with contextlib.suppress(Exception):
                told.put((shard, container, mine, *last), block=False)
            ids, reports = Path(scratch, "ids"), Path(scratch, "reports")
            slow_mode = env.get("PYTORCH_TEST_WITH_SLOW") == "1"
            timeout = SLOW_TEST_TIMEOUT_SECONDS if slow_mode else TEST_TIMEOUT_SECONDS
            give_up = SLOW_GIVE_UP_SECONDS if slow_mode else GIVE_UP_SECONDS
            # What run_test.py hands each of its test files. Disable PruneSkipsPlugin
            # so skipped tests still write a torchci run line instead of
            # disappearing and counting as not_run
            tail = ["-p", "no:prune_skips_plugin", SLOW_LIST]
            unlisted = False  # whether a launch went without CI's disabled tests
            # What each launch's test processes were to keep, as ramjet's plugin
            # reads it, by file as node ids name it. And what those processes
            # noted, each launch's in a directory of its own
            sent: list[Kept] = []
            all_notes: list[Note] = []

            def build_cmd(left: Kept) -> tuple[list[str], Path, bool]:
                sent.append({f"test/{name}.py": kept for name, kept in left.items()})
                ids.write_text(json.dumps(sent[-1]))
                noted_in = Path(scratch, "notes", str(len(sent)))
                noted_in.mkdir(parents=True)
                base = [python, "test/run_test.py", "--keep-going", "--pipe-logs"]
                into = reports / str(len(sent))
                base += [f"--save-torchci-reports={into}", "-i", *left, "--"]
                # The run's one test is pytest's target: see DEVICE_TARGET
                target = env.get(DEVICE_TARGET)
                scoped = ["--pytest-single-test", target] if target else []
                # A few test files fetch CI's list of disabled tests themselves, to
                # the same place: what is there as a launch starts decides for it
                listed = disabled_list(Path(ROOT, "test", DISABLED_FILE))
                lists = [DISABLED_LIST] if listed else []
                # ramjet's own after yours, so that yours can't take their place
                plugin = ["-p", PLUGIN, f"--ramjet-ids={ids}"]
                plugin.append(f"--ramjet-notes={noted_in}")
                return [*base, *scoped, *tail, *lists, *args, *plugin], noted_in, listed

            with open(Path(scratch, "output"), "w+b") as printed, gauged() as on_gpus:
                with _FETCH_LOCK:
                    if not self.fetched:  # the container's first shard tries once more
                        if self.disabled is None or not self.disabled.result():
                            fetch_disabled(printed, env)
                        self.fetched = True
                names = {
                    identity(nodeid): file
                    for file, nodeids in tests.items()
                    for nodeid in nodeids
                }
                watch = Watch(reports, Path(printed.name), names, tuple(tests))
                if sample:
                    watch.sample = Sample(
                        Counter(identity(nid) for ids in tests.values() for nid in ids)
                    )
                began = time.monotonic()
                memory, busy = 0, 0.0
                launches: list[Launch] = []
                # A file's tests are every backend's, unless a listing has them by
                # backend, until a launch is cut short
                remaining: Kept = {
                    file: dict(by_backend.get(file) or {"": list(ids)})
                    for file, ids in tests.items()
                }
                # The names of the shard that a run may be of: see owners
                every_id = [nodeid for nodeids in tests.values() for nodeid in nodeids]
                may = owners(every_id, all(file in by_backend for file in tests))
                held: set[str] = set()  # the tests that hung: sent to no launch again
                hung_files: set[str] = set()
                check_every = min(TELL_SECONDS, max(0.05, timeout / 4))
                while remaining:
                    how: Launch = {
                        "end": "gave_up",
                        "code": None,
                        "failed": {},
                        "exits": {},
                        "turns": {},
                        "subproc": [],
                        "file": None,
                        "test": None,
                        "recorded": None,
                    }
                    if time.monotonic() - start >= give_up:
                        launches.append(how)
                        break
                    cmd, noted_in, listed = build_cmd(remaining)
                    if not listed:  # whatever your own arguments name
                        unlisted = True
                        printed.write(b"[ramjet] without CI's list of disabled tests\n")
                    printed.flush()
                    # Of the output, the watch reads what this process prints, which
                    # has no file running yet
                    watch.begin(len(sent), printed.seek(0, os.SEEK_END))
                    # A session of its own; kill_tree also reaps children that start
                    # nested sessions
                    process = subprocess.Popen(
                        cmd,
                        cwd=ROOT,
                        env=env,
                        stdout=printed,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    last_progress = last_tell = last_check = time.monotonic()
                    last_token: Any = (len(watch.ended), None, [])
                    code, gave_up, stalled, active = None, False, False, None
                    live = False  # whether a live process has the test in flight
                    try:
                        while True:
                            now = time.monotonic()
                            if now - start >= give_up:
                                gave_up = True
                                busy += _end(process, printed, watch, False)
                                break
                            pid, status, rusage = os.wait4(process.pid, os.WNOHANG)
                            if pid:
                                code = os.waitstatus_to_exitcode(status)
                                process.returncode = code
                                busy += rusage.ru_utime + rusage.ru_stime
                                break
                            due = (
                                now - last_check >= check_every
                                or now - last_progress >= timeout
                            )
                            if due:
                                last_check = now
                                seen, active = watch.look(), watch.active
                                token = len(watch.ended), active, sorted(watch.running)
                                if token != last_token:
                                    last_token, last_progress = token, now
                                if now - last_tell >= TELL_SECONDS:
                                    last_tell = now
                                    memory = max(memory, in_use())
                                    with contextlib.suppress(Exception):  # as above
                                        if watch.sample and (active or seen[0]):
                                            seconds = watch.sample.seconds(active)
                                            word = (
                                                shard,
                                                container,
                                                mine,
                                                *seen,
                                                seconds,
                                            )
                                            told.put(word, block=False)
                                            last = seen
                                        elif seen != last:
                                            told.put(
                                                (shard, container, mine, *seen),
                                                block=False,
                                            )
                                            last = seen
                                if now - last_progress >= timeout:
                                    stalled = True
                                    if active:  # asked while its process may live
                                        said = notes(noted_in, len(sent))
                                        live = owned(active[1], said)
                                    busy += _end(process, printed, watch, True)
                                    break
                            time.sleep(min(0.05, check_every / 2))
                    finally:
                        if process.returncode is None:
                            kill_tree(process, hard_root=True)
                    fresh = notes(noted_in, len(sent))
                    all_notes += fresh
                    watch.look()
                    how["end"] = "gave_up" if gave_up else "exited"
                    how["code"], how["failed"] = code, watch.failed
                    how["exits"], how["turns"] = watch.exits, watch.turns
                    how["subproc"] = sorted(watch.subproc)
                    if gave_up or stalled:
                        how["file"] = next(iter(watch.running), None)
                    launches.append(how)
                    # A file that runs each test in a process of its own says in
                    # its log when it ran a test's command again: run_test.py
                    # prints that of one that failed, and saves that of the rest:
                    # one for each turn of the file. One that can't be read
                    # can't say that none did, and does not say that one did
                    alone = {n.get("file") for n in fresh if n.get("target")}
                    alone |= {f"test/{name}.py" for name in watch.subproc}
                    for name, logs in watch.saved.items():
                        for log in logs if f"test/{name}.py" in alone else ():
                            try:
                                if RETRIED in Path(ROOT, log).read_bytes():
                                    watch.retried.add(name)
                            except OSError:
                                watch.unread.add(name)
                    if gave_up:
                        break
                    if stalled:
                        limit = _format_timeout(timeout)
                        how["end"] = "stalled"
                        if active is None or not live:
                            # No test to name: one in flight that no live process
                            # has is a process's that ended, and stays unwritten
                            if active:
                                with contextlib.suppress(OSError):
                                    active[0].unlink(missing_ok=True)
                            stuck = next(
                                (f for f in watch.running if f in remaining),
                                next(iter(remaining)),
                            )
                            hung_files.add(stuck)
                            ran_any = any(
                                watch.where.get(t) == stuck for t in watch.ended
                            )
                            phase = "outside a test" if ran_any else "during startup"
                            _note(printed, f"timed out {phase} after {limit}: {stuck}")
                        else:
                            inflight_path, flight, hung_test = active
                            how["recorded"] = _settle(inflight_path, flight, limit)
                            watch.look()
                            hung = "::".join(hung_test)
                            # Which of the shard's names it is: see whose, with
                            # the note of the process that has it in flight
                            into = flight.get("path")
                            its = (n for n in fresh if n.get("report") == into)
                            could = whose(may, hung_test, next(its, None))
                            how["test"] = could[0] if len(could) == 1 else None
                            # One that has ramjet's record, or whose record could
                            # not be read back, is sent to no launch again, under
                            # each name that may be its. One whose own record
                            # turned up did not hang: its other backends follow
                            if how["recorded"] in (None, "timed_out"):
                                held.update(could)
                            if how["recorded"] == "timed_out":
                                _note(printed, f"timed out after {limit}: {hung}")
                            else:
                                wrote = how["recorded"] or "no run"
                                word = f"stalled after {limit}: {hung} has {wrote}"
                                _note(printed, word)
                        # run_test.py is asked only of a file that no listing found
                        asked = (file for file in remaining if file not in by_backend)
                        try:
                            distributed = self._distributed(asked)
                        except Exception:  # as allows() raises one
                            distributed = set()  # the shard's results stand
                        # The names that have ended, on each backend and on any:
                        # see ended. And the backends of each file that left a note
                        done = ended(watch.wrote, all_notes, may)
                        shown = observed(all_notes)
                        next_remaining: Kept = {}
                        cut = False  # whether the next launch has less to run
                        for file, lists in remaining.items():
                            if file in hung_files:
                                cut = True
                                continue
                            # What each of its processes had left: a backend's own,
                            # in a file that run_test.py runs once on each. Its
                            # backends are those that a listing or an earlier
                            # launch had, those that run_test.py says, and those
                            # that left a note, together: see turns_of. Where
                            # neither a listing nor run_test.py says which it
                            # has, one may be yet to come: it has each test
                            # that did not hang
                            turns = [name for name in lists if name]
                            says = file in distributed
                            if says:
                                handlers = self._allows()["distributed"][file]
                                turns += [handler["BACKEND"] for handler in handlers]
                            noted_on = shown.get(f"test/{file}.py", ())
                            turns = [t for t in turns_of({}, turns, noted_on) if t]
                            every = lists.get("", [])
                            had = {turn: lists.get(turn, every) for turn in turns}
                            if "" in lists and not (turns and says):
                                had[""] = every
                            left: dict[str, list[str]] = {}
                            for turn, was in had.items():
                                # A test that hung is sent to no backend again.
                                # Of the rest, a backend has what has not ended on
                                # it, and a file without them what has not at all
                                over = done.get(turn, set()) if turn else set()
                                skip = held | (over if turns else done[None])
                                left[turn] = [n for n in was if n not in skip]
                            cut |= left != had
                            if any(left.values()):
                                next_remaining[file] = left
                        if not cut:
                            stuck = next(
                                (f for f in watch.running if f in next_remaining),
                                next(iter(next_remaining)),
                            )
                            next_remaining.pop(stuck, None)
                        remaining = next_remaining
                        continue
                    # Where pytest found no test for the target it was handed, no
                    # test has started. Once more then, without the target and
                    # with every device's tests generated: there the plugin says
                    # whether a test has the name. Only where no more than that
                    # happened. run_test.py ended as it does when a file of its
                    # fails. It said that the target's file failed, with no
                    # signal and no exception of its own, and said so of no
                    # other. It logged an exit code for that file, and each is
                    # pytest's for finding no test. The notes say so. And torchci
                    # left no report, which it keeps once a test has started
                    target = env.get(DEVICE_TARGET)
                    script = (target or "").partition("::")[0].removesuffix(".py")
                    quiet = code == 1 and not any(reports.glob("*/*.jsonl"))
                    quiet = quiet and watch.failed == {script: ""}
                    quiet = quiet and set(watch.exits.get(script, ())) == {"4"}
                    if target and quiet and unfound(fresh, f"test/{target}"):
                        del env[DEVICE_TARGET]
                        how["end"] = "missed"
                        _note(printed, "retrying full device generation")
                        continue
                    break
                took = max(time.monotonic() - began, 1e-6)
                printed.seek(0)
                said = gzip.compress(printed.read())
            # torchci writes UTF-8. What is no such text is replaced: a tail that
            # was torn inside a character is torn all the same
            wrote_text = {
                str(path.relative_to(reports)): path.read_text("utf-8", "replace")
                for path in sorted(reports.glob("*/*.jsonl"))
            }
            # The names that no process has a test for: but one with a run of
            # its own is a test, whatever the notes say. In a file that runs once
            # on each backend, such a name may be a test of a backend that had no
            # turn: which backends the file has is run_test.py's to say, of the
            # files that have such a name. Where that can't be read, the names of
            # the files under distributed/ stay unconfirmed, and the rest stand
            ran = ended(watch.wrote, all_notes, may)[None]
            gone = [nid for nid in absent(all_notes, sent, {}) if nid not in ran]
            unconfirmed: list[str] = []
            held = set(gone)
            lacking = [file for file, ids in tests.items() if not held.isdisjoint(ids)]
            # What a listing found stands, and that a file has no backends too:
            # run_test.py is asked only of a file that no listing found
            lacking = [file for file in lacking if file not in by_backend]
            unread = False  # whether run_test.py could not say
            on_each: dict[str, list[str]] = {}  # by file, as run_test.py names it
            try:
                for file in self._distributed(lacking):
                    handlers = self._allows()["distributed"][file]
                    on_each[file] = [handler["BACKEND"] for handler in handlers]
            except Exception:  # as allows() raises one: the shard's results stand
                unread, on_each = True, {}
                apart = [file for file in lacking if file.startswith("distributed/")]
                under = {nid for file in apart for nid in tests[file]}
                unconfirmed = [nid for nid in gone if nid in under]
                gone = [nid for nid in gone if nid not in under]
            else:  # which takes names away, and adds none
                read = {f"test/{file}.py": on for file, on in on_each.items()}
                confirmed = set(absent(all_notes, sent, read)) if read else held
                gone = [nid for nid in gone if nid in confirmed]
            result: Ran = {
                "shard": shard,
                "launches": launches,
                "limit": give_up,
                "test_limit": timeout,
                "reports": wrote_text,
                "output": said,
                "seconds": time.monotonic() - start,
                "container": container,
                "cores": busy / took,
                "memory": memory,
                "gpu_memory": max(on_gpus, default=0),
                "notes": all_notes,
                "missing": gone,
            }
            if unlisted:
                result["disabled_list"] = False
            if unconfirmed:
                result["unconfirmed"] = unconfirmed
            if watch.retried:
                result["retried"] = sorted(watch.retried)
            if watch.unread:
                result["unread_logs"] = sorted(watch.unread)
            lacks: dict[str, dict[str, list[str]]] = {}
            for (file, backend), names in lacked(all_notes, sent).items():
                if names:
                    lacks.setdefault(file, {})[backend] = sorted(names)
            if lacks:
                result["lacks"] = lacks
            if watch.sample:
                # Of the tests that ran once: in a process whose note says that
                # it ran no test twice and that its session ended, and not those
                # that reran has
                signs = watch.retried | watch.unread
                again, files = reran(all_notes, signs, launches)
                noted = {
                    report_of(note)
                    for note in all_notes
                    if note.get("repeats") is False and "status" in note
                }
                once = {
                    test
                    for test, report in watch.sample.by.items()
                    if report in noted and test[0] not in files
                }
                once -= {identity(nodeid) for nodeid in again}
                result["sample_seconds"] = watch.sample.seconds(only=once)
            # What it read to confirm a name goes with the answer: test.py judges
            # by the same. Where every launch went well, the processes of a file
            # that has backends have noted each of them. Elsewhere run_test.py
            # may have stopped before a backend's turn: which it has is
            # run_test.py's to say, of each such file
            backends: dict[str, list[str] | None] = dict(on_each)
            well = all(how["end"] == "missed" or how["code"] == 0 for how in launches)
            under = [file for file in tests if file.startswith("distributed/")]
            apart = [file for file in under if file not in by_backend]
            if apart and not well:
                backends = dict.fromkeys(apart)  # None: it can't say
                with contextlib.suppress(Exception):  # as allows() raises one
                    if not unread:  # where it could not say, it is not asked again
                        handlers = self._allows()["distributed"]
                        backends = {
                            file: [handler["BACKEND"] for handler in handlers[file]]
                            for file in apart
                            if file in handlers
                        }
            if backends:
                result["backends"] = backends
            return result


# Separate Modal classes sharing Worker's implementation so test.py can run
# concurrent workers and isolated solo workers on one App without colliding on
# class name
class PoolWorker(Worker):
    pass


class SoloWorker(Worker):
    pass
