"""ramjet test: run the tests under the paths you name on Modal containers, or list
the shards. Containers use Modal's native input concurrency (@modal.concurrent) so
each call runs one pytest process and idle slots immediately pull the next shard,
while @serialTest and alone files run isolated on single-input containers."""

import ast
import contextlib
import enum
import functools
import gzip
import heapq
import itertools
import json
import logging
import math
import queue as stdlib_queue
import random
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple, TYPE_CHECKING, TypeVar
from urllib.request import urlopen

import modal

from tools.ramjet import lineage, progress, serial, sync, times, timing_store, worker
from tools.ramjet.common import count, INTERRUPTED, repo_root
from tools.ramjet.logger import (
    bold,
    CONTINUED,
    detail_level,
    dim,
    log,
    magenta,
    red,
    RING,
)
from tools.ramjet.run import (
    CPU_CHOICES,
    gpu_count,
    gpu_name,
    GPUS,
    MEMORY_CHOICES,
    Resources,
    resources as size_container,
)
from tools.stats.import_test_stats import GENERATED_STATS_URL, TEST_TIMES_FILE
from tools.testing.discover_tests import TESTS


if TYPE_CHECKING:
    from tools.ramjet.stress import Trial


T = TypeVar("T")


# Default container resources unless --cpu and --memory say otherwise:
# DEFAULT_CPU_CORES without a GPU, or sized to fit the GPU's concurrent test
# processes without over-provisioning multi-GPU containers, with MIB_PER_CORE MiB
# of memory per core
DEFAULT_CPU_CORES = 8
MIB_PER_CORE = 4096
# What a container gives each concurrent test process: 3/4 procs per core and 5 GiB
# host RAM fit 6 procs in 8 cores / 32 GiB. On GPUs, common_utils.py caps each
# process's PyTorch allocator via set_per_process_memory_fraction(
# round((gb - n * 0.85) / gb / n, 2)) where 0.85 GiB is CUDA/library overhead;
# CI's T4 (2 procs) and L4/A10G (3 procs) give ~6.4 GiB/proc, so we size any GPU
# to the most processes that still grant at least PROCESS_GPU_GIB each.
# A process has THREADS threads at least, as in CI: with fewer, some tests' sums
# round differently
PROCESSES_PER_CORE = Fraction(3, 4)
PROCESS_MIB = 5 * 1024
CUDA_CONTEXT_GIB = 0.85
PROCESS_GPU_GIB = 6
THREADS = 4
# Pytest marker expression used by --no-periodic (matches @periodic and @periodic(hours=24))
EXCLUDE_PERIODIC_MARKER = "not periodic and not periodic_daily"
# The variables of yours that go to the containers, by how their names start:
# those that torch and its tests read, such as PYTORCH_TEST_WITH_SLOW and TORCH_LOGS
PASSED = ("PYTORCH_", "TORCH")
# ... but ramjet runs no tests under one of these, unless it is 0, and passes none
# on: each is off when unset, and three would take 0 for a file's name
MODES = {
    "PYTORCH_TEST_RERUN_DISABLED_TESTS": "ramjet does not run tests in that mode",
    "PYTORCH_TEST_DO_NOT_USE_PYTEST": "ramjet does not run tests in that mode",
    "PYTORCH_COLLECT_EXPECT": "a failing test would pass, as the new expectation",
    "PYTORCH_OPCHECK_ACCEPT": "a failing test would pass, as the new expectation",
    "PYTORCH_COMPARE_XLA": "test_meta.py would compare with its file and run no test",
    "PYTORCH_COMPARE_TEXT": "test_meta.py would compare with its file and run no test",
    "PYTORCH_MULTIGPU_SELECTION_COUNT_FILE": "its file gets --multigpu-min-gpus counts",
}
# Defaults applied on GPU runs to match CUDA CI (.ci/pytorch/test.sh):
# - PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda skips CPU-only device-type tests on
#   file and directory runs.
# - PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC skips hardware-agnostic
#   GENERIC classes on directory runs (matching CI's -z "$TESTS_TO_INCLUDE").
# Explicit :: node ids get neither default, and setting either variable in the
# caller's environment (including "") overrides the default.
DEFAULT_GPU_DEVICE_ONLY_FOR = "cuda"
DEFAULT_GPU_EXCLUDE_HW = "GENERIC"
# The test files a call names at most, which one container collects
CALL_FILES = 32
# Wait for the warm collector to receive the first shards before scaling down
SCALEDOWN_SECONDS = 2
HANDOVER_SECONDS = 15
# Single-process shard sizing: size shards from the work (1 wave) keeping test body
# at least max(MIN_SHARD_SECONDS, START_OVERHEAD_RATIO * startup), or
# SOLO_MIN_SHARD_SECONDS for single-process solo GPU containers so they amortize
# container boot and handover across more test work. When the container cap binds,
# let shards grow up to MAX_BOUND_SHARD_SECONDS before adding waves so Modal's
# dynamic queue work-steals cleanly without a long tail
MIN_SHARD_SECONDS = 120.0
SOLO_MIN_SHARD_SECONDS = 240.0
MAX_BOUND_SHARD_SECONDS = 240.0
# The default may trade this much estimated execution time for cheaper shards.
MAX_SLOWDOWN_PERCENT = 5
# Cap files packed into one multi-file shard so one slow/retrying/hanging file
# cannot stall or abort a large bundle of unrelated small files
MAX_FILES_PER_SHARD = 8
START_OVERHEAD_RATIO = 3.0
# Per-process startup inside run_test.py is ~half of --collect-only (which also
# prints every nodeid)
COLLECT_STARTUP_RATIO = 0.5
GPU_MEMORY_WARN_RATIO = 0.9
QUEUE_ITEMS = 5000  # what a Modal Queue holds at most: all there is, in one call
# Python, torch and pytest startup per file inside run_test.py.
START_SECONDS = 8.0
# Rounded mean of per-case medians from CPU, T4, L4 and A10G Modal runs.
GUESS_SECONDS = 0.1
MIN_FILE_SAMPLES = 5
# Pytest flags that can filter or deselect tests, requiring collection
_FILTER_SHORT = ("-k", "-m", "-p")
_FILTER_LONG = (
    "--deselect",
    "--lf",
    "--last-failed",
    "--ff",
    "--failed-first",
    "--nf",
    "--new-first",
    "--sw",
    "--stepwise",
    "--stepwise-skip",
    "--sc",
    "--scs",
    "--rs",
    "--hw-classification",
    "--multigpu-min-gpus",
    "--shard-id",
    "--num-shards",
    "--nodeid-file",
    "--rerun-disabled-tests",
)
_PYTEST_PARAMETRIZE_MARKERS = (
    "mark.parametrize",
    "pytest_generate_tests",
    "pytest.fixture",
)
# A test's outcomes, as torchci's reports name them, with ramjet's own flaky: those
# that need no look, and those that fail a run, as does a test that did not run. The
# summary counts each, in this order
FINE = ("passed", "flaky", "xfailed", "skipped")
FAILED = ("failed", "error", "crashed", "timed_out", "xpassed")
# Why a name that was sent to a shard is no test, as the processes that were to run
# it say: by whether a listing had found a test of that name
MISSING = {
    False: "no test has this name",
    True: "a listing found it, but no test has this name where it was to run",
}
# Why a name that no process had a test for is not called missing: see worker.Ran
UNCONFIRMED = "no process had this test, and its file's backends could not be read"
LOST = "its shard did not come back"  # why a test did not run, where Modal lost it
# Why a test that ran as named did not, where a turn of its file left no note
SILENT = "a turn of its file never got to pytest"
BEST = ("passed", "xfailed", "skipped")  # the outcomes that are fine: first counts
# The outcomes that a run has in a report: torchci's, run_test.py's and ramjet's
RECORDED = (*BEST, *FAILED)
# What follows "Got exit code " in a file's log: the code, and a signal's name
EXITED = re.compile(r"(-?[0-9]+)(?: \(([A-Z0-9_]+)\))?")

Tests = list[tuple[str, float]]  # node ids, each with the seconds it should take
FileRun = tuple[int, float, list[str]]  # (selection id, wall seconds, node ids)
Shards = Sequence[progress.Planned]
Env = tuple[tuple[str, str], ...]  # variables and their values, by name
# What each backend's listing found of a file that run_test.py runs once on each
# backend, by the file's name and ramjet's defaults for its tests
Backends = dict[tuple[str, Env], dict[str, set[str]]]


class Fleet(NamedTuple):
    collector: modal.Cls  # max_inputs=1: multi-batch collect and solo shards
    pool: modal.Cls  # max_inputs=procs: concurrent worker pool
    address: str
    cap: int | None = None
    app: modal.App | None = None
    collected: modal.Cls | None = None  # the class that collected, if one did


@dataclass
class Shard:
    """One single-process test shard assigned to a Modal pool."""

    seconds: float = 0.0  # estimated wall seconds (startup + test body)
    tests: dict[str, list[str]] = field(default_factory=dict)  # node ids, by file
    pool: str = "pool"  # "pool" or "solo"
    env: Env = ()  # ramjet's defaults that its tests run under
    collected: bool = True  # whether a listing has its tests: if not, they run as named
    selections: tuple[int, ...] = ()  # the ids of the selections that its tests are of

    def nodeids(self) -> list[str]:
        return [nid for ids in self.tests.values() for nid in ids]

    @property
    def size(self) -> int:
        return sum(map(len, self.tests.values()))


# Files whose run_test.py handler ramjet cannot run: this one passes when its
# tests fail, and deletes their reports
UNRUNNABLE = frozenset({"test_ci_sanity_check_fail"})


class Origin(enum.Enum):
    """How the paths ask for a test file."""

    DIRECTORY = "directory"  # a directory path covered the file
    FILE = "file"  # a path named the file
    NODE = "node"  # node ids in it were named


@dataclass(frozen=True)
class Asked:
    """What the paths ask of one test file."""

    name: str  # run_test.py's name: nn/test_init
    whole: Origin | None  # FILE, DIRECTORY, or None when only node ids
    nodes: tuple[str, ...] = ()  # the node ids named, in order: one for each path


def resolve(paths: Sequence[str]) -> list[Asked]:
    """What the paths ask of each test file that run_test.py runs, in the order they
    first name it. A path is a test file, a directory of them or a node id, from
    the directory you are in. A file that is named is not its directory's."""
    test_dir = repo_root() / "test"
    whole: dict[str, Origin | None] = {}
    nodes: dict[str, list[str]] = {}
    for path in paths:
        file, colons, node = path.partition("::")
        if colons and not node:  # not the whole of what stands before them
            log.error("%s names no test after '::'", path)
            sys.exit(1)
        target = Path(file).resolve()
        found: list[str] = []
        inside = target.is_relative_to(test_dir)
        if inside and target.is_dir() and not node:
            under = "" if target == test_dir else f"{target.relative_to(test_dir)}/"
            # TESTS also names C++ binaries and tests that have no file of their own
            found = [
                name
                for name in TESTS
                if name.startswith(under)
                and name not in UNRUNNABLE
                and (test_dir / f"{name}.py").is_file()
            ]
        elif inside and target.is_file() and target.suffix == ".py":
            name = target.relative_to(test_dir).with_suffix("").as_posix()
            found = [name] if name in TESTS else []
        if not found:
            log.error("%s is not a test file or directory that run_test.py runs", path)
            log.error("with pytest instead: python -m tools.ramjet run pytest %s", path)
            sys.exit(1)
        if UNRUNNABLE.intersection(found):  # a directory leaves these out
            log.error("ramjet cannot run %s as run_test.py does", path)
            log.error("with pytest instead: python -m tools.ramjet run pytest %s", path)
            sys.exit(1)
        for name in found:
            if "::" in name:  # it would read as a node id from here on
                log.error("ramjet cannot run test/%s.py: its name holds '::'", name)
                sys.exit(1)
            if node:
                whole.setdefault(name, None)
                nodes.setdefault(name, []).append(f"test/{name}.py::{node}")
            elif target.is_dir():
                whole[name] = whole.get(name) or Origin.DIRECTORY
            else:
                whole[name] = Origin.FILE
    return [Asked(name, how, tuple(nodes.get(name, ()))) for name, how in whole.items()]


@dataclass(frozen=True)
class Selection:
    """Tests of one file that run under one set of ramjet's defaults."""

    id: int  # its place in the run's list
    name: str
    origin: Origin  # whose defaults apply
    targets: tuple[str, ...]  # the node ids named, each once; () is the whole file
    env: Env  # ramjet's defaults for the origin
    whole: int | None = None  # the id of the file's whole-file selection, if any

    @property
    def file(self) -> str:  # test/nn/test_init.py
        return f"test/{self.name}.py"

    @property
    def named(self) -> bool:  # a path named the file or a node in it
        return self.origin is not Origin.DIRECTORY


def selections(asked: Sequence[Asked], table: Mapping[Origin, Env]) -> list[Selection]:
    """The run's selections, in the order of asked: a file's own, under the defaults
    of how the paths ask for it whole, and one for the node ids named in it, under a
    node id's. Node ids alone leave a directory's defaults on its file."""
    chosen: list[Selection] = []
    for file in asked:
        whole = None
        if origin := file.whole:
            whole = len(chosen)
            chosen.append(Selection(whole, file.name, origin, (), table[origin]))
        if file.nodes:
            # Each once. What one name has of another's tests is for pytest to say,
            # from the tests there are: not for how the names read
            targets, env = tuple(dict.fromkeys(file.nodes)), table[Origin.NODE]
            by_id = Selection(len(chosen), file.name, Origin.NODE, targets, env, whole)
            chosen.append(by_id)
    return chosen


@dataclass
class CollectionResult:
    """What the containers made of a selection: its listing, or why it has none."""

    selection: Selection
    # "ok"; "partial" if the listing failed on some of the file's backends, "failed"
    # if it failed; "excluded" if run_test.py doesn't run the file there as ramjet
    # reads it; "lost" if Modal lost its call; "direct" if its tests run as named
    status: str
    reason: str = ""  # why, in a line
    # The tests asked for that run_test.py runs there: those named, if "direct"
    ids: list[str] = field(default_factory=list)
    serial: set[str] = field(default_factory=set)  # the file's @serialTest tests
    # Measured collection time, used as real per-process startup cost
    start: float = START_SECONDS
    # Whether run_test.py runs the file alone, and each of its tests via
    # --subprocess: None where no container has said, which keeps its tests apart
    alone: bool | None = None
    subproc: bool | None = None
    ci_seconds: float | None = None  # what the whole file takes in CI
    error: str = ""  # the end of the listing's output, if it failed
    missing: list[str] = field(default_factory=list)  # names that no test has
    # Names that no listing has, where one could not say whether they exist
    unchecked: list[str] = field(default_factory=list)
    # The ids that torchci names otherwise than identity() reads them
    odd: list[str] = field(default_factory=list)
    backends: list[worker.Listed] = field(default_factory=list)
    # Node ids that the listing looked for beside the selection's own, to say
    # which do not exist: those named in a file that is asked for whole too
    check: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.selection.name


def trouble(result: CollectionResult) -> list[dict[str, str]]:
    """What of a selection's listing fails the run, for the document's
    not_collected: each with its target, a file or a node id, its status, why, and
    the end of the listing's output if that failed."""
    file, why = result.selection.file, result.reason
    gaps: list[tuple[str, str, str, str]] = []
    if result.status in ("failed", "partial", "lost"):
        gaps.append((file, result.status, why, result.error))
    elif result.status == "excluded":
        # A directory can leave such a file out, but not the tests named in it
        named = [file] if result.selection.named else result.check
        gaps += [(target, "excluded", why, "") for target in named]
    gaps += [(name, "missing", "no test has this name", "") for name in result.missing]
    unsure = f"could not be checked: {why}"
    gaps += [(name, "unchecked", unsure, "") for name in result.unchecked]
    keys = ("target", "status", "reason", "diagnostic")
    return [dict(zip(keys, gap)) for gap in gaps]


def is_qualified_test(nodeid: str) -> bool:
    """Whether nodeid names a single concrete test rather than a file or class:
    a parametrized id (contains '['), file::Class::test..., or a top-level
    file::test_... function."""
    base, bracket, _ = nodeid.partition("[")
    if bracket:
        return "::" in base
    _, suite, case = serial.identity(nodeid)
    if suite:
        return case.startswith("test")
    return case.startswith("test_")


def with_marker(pytest_args: list[str], expr: str) -> list[str]:
    """Add marker expression `expr` to pytest_args, ANDing with any existing -m
    so a second -m never clobbers the first."""
    out: list[str] = []
    existing: str | None = None
    i = 0
    while i < len(pytest_args):
        arg = pytest_args[i]
        if arg == "-m" and i + 1 < len(pytest_args):
            existing = pytest_args[i + 1]
            i += 2
        elif arg.startswith("-m") and not arg.startswith("--") and len(arg) > 2:
            existing = arg[2:]
            i += 1
        else:
            out.append(arg)
            i += 1
    combined = f"({existing}) and ({expr})" if existing else expr
    return [*out, "-m", combined]


def _has_flag(pytest_args: Sequence[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in pytest_args)


def filters_tests(pytest_args: list[str]) -> bool:
    """Whether pytest_args contains flags that can filter or deselect tests."""
    for arg in pytest_args:
        if arg.startswith(_FILTER_SHORT) and not arg.startswith("--"):
            return True
    return any(_has_flag(pytest_args, flag) for flag in _FILTER_LONG)


def check_env(environ: Mapping[str, str]) -> None:
    """Exit if one of your variables puts the tests in a mode ramjet can't report on."""
    for name, why in MODES.items():
        if environ.get(name, "0") != "0":
            log.error("ramjet test can't run with %s=%s: %s", name, environ[name], why)
            sys.exit(1)


def has_pytest_parametrize(name: str) -> bool:
    """Whether test/<name>.py or a conftest.py in its subdirectory uses pytest
    parametrization, which can expand an unbracketed test id into multiple items."""
    test_dir = repo_root() / "test"
    paths = [test_dir / f"{name}.py"]
    parent = paths[0].parent
    while parent != test_dir and parent.is_relative_to(test_dir):
        paths.append(parent / "conftest.py")
        parent = parent.parent
    for path in paths:
        with contextlib.suppress(OSError):
            text = path.read_text(errors="ignore")
            if any(marker in text for marker in _PYTEST_PARAMETRIZE_MARKERS):
                return True
    return False


def _device_target(nodeid: str, fingerprint: str | None) -> str | None:
    """Opt in only for modules that finish generating device classes and run
    them directly. Other modules can use generated methods to build more tests."""
    file, suite, case = serial.identity(nodeid)
    if (
        nodeid.count("::") != 2
        or not suite.isidentifier()
        or not case.isidentifier()
        or file.startswith("test/distributed/")
    ):
        return None
    try:
        source = (repo_root() / file).read_bytes()
        if (
            times.digest(source) != fingerprint
            or b"instantiate_device_type_tests" not in source
        ):
            return None
        tree = ast.parse(source)
        body = tree.body
    except (OSError, SyntaxError, ValueError):
        return None

    main = body[-1] if body else None
    if (
        not isinstance(main, ast.If)
        or ast.unparse(main.test) != "__name__ == '__main__'"
    ):
        return None
    if ast.unparse(main.body[-1]) != "run_tests()":
        return None
    for stmt in main.body[:-1]:
        if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Constant):
            return None

    classes = {s.name: s for s in body if isinstance(s, ast.ClassDef)}
    if suite in classes or any(
        isinstance(s, ast.FunctionDef) and s.name == "load_tests" for s in body
    ):
        return None
    # Every generator must be in the final block. Earlier or conditional
    # generation can feed other tests, including those built from a class's dir().
    generators: set[ast.expr] = set()
    receivers = {"self", "cls", suite}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "instantiate_device_type_tests":
            generators.add(node)
        elif isinstance(node, ast.Attribute):
            if node.attr == "instantiate_device_type_tests":
                return None
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in receivers
                and (node.attr.startswith("test") or node.attr == "__dict__")
            ):
                return None
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"dir", "vars"}:
                return None
            if (
                node.func.id in {"getattr", "hasattr"}
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in receivers
            ):
                return None
    matched = False
    for stmt in body[-len(generators) - 1 : -1]:
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(call := stmt.value, ast.Call)
            and call.func in generators
            and len(call.args) >= 2
            and ast.unparse(call.args[1]) == "globals()"
        ):
            return None
        generators.remove(call.func)
        name = ast.unparse(call.args[0])
        cls = classes.get(name)
        if cls is None or [ast.unparse(b) for b in cls.bases] != ["TestCase"]:
            return None
        if suite.startswith(name) and suite[len(name) :].isupper():
            matched |= any(
                isinstance(s, ast.FunctionDef)
                and s.name.startswith("test")
                and case.startswith(s.name + "_")
                for s in cls.body
            )
    return nodeid.removeprefix("test/") if matched and not generators else None


def partition(
    chosen: Sequence[Selection], must_collect: bool
) -> tuple[list[Selection], list[Selection]]:
    """Split the selections into those whose tests run directly (each named in
    full, so collection is skipped) and those that need collection: whole files,
    classes, unbracketed tests in pytest-parametrized files, and every selection
    where something could leave a test out or make several of one."""
    direct: list[Selection] = []
    collected: list[Selection] = []
    for selection in chosen:
        ids = selection.targets
        if (
            not must_collect
            and ids
            and all(is_qualified_test(nid) for nid in ids)
            and (
                all("[" in nid for nid in ids)
                or not has_pytest_parametrize(selection.name)
            )
        ):
            direct.append(selection)
        else:
            collected.append(selection)
    return direct, collected


def container_env(environ: Mapping[str, str]) -> dict[str, str]:
    """Your variables that go to the containers: the non-secret PYTORCH_* and TORCH*
    ones, without MODES."""
    return {
        name: environ[name]
        for name in sorted(environ)
        if name.startswith(PASSED)
        and name not in MODES
        and not lineage.is_secret_env(name)
    }


def default_env(
    caller: Mapping[str, str], gpu: str | None, pytest_args: Sequence[str]
) -> dict[Origin, Env]:
    """ramjet's variables for a file, by how the paths ask for it: CUDA CI's on a
    GPU run (see DEFAULT_GPU_DEVICE_ONLY_FOR), each unless you set one in its place,
    even to nothing. A file named on its own keeps its GENERIC classes, as with
    CI's TESTS_TO_INCLUDE, and a node id gets neither default."""
    named: dict[str, str] = {}
    if (
        gpu is not None
        and "PYTORCH_TESTING_DEVICE_ONLY_FOR" not in caller
        and not caller.get("PYTORCH_TESTING_DEVICE_EXCEPT_FOR")
    ):
        named["PYTORCH_TESTING_DEVICE_ONLY_FOR"] = DEFAULT_GPU_DEVICE_ONLY_FOR
    covered = dict(named)
    if (
        gpu is not None
        and "PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION" not in caller
        and not _has_flag(pytest_args, "--hw-classification")
        and not _has_flag(pytest_args, "--rerun-disabled-tests")
        and caller.get("PYTORCH_TEST_WITH_SLOW_GRADCHECK") != "1"
    ):
        covered["PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION"] = DEFAULT_GPU_EXCLUDE_HW
    return {
        Origin.DIRECTORY: tuple(sorted(covered.items())),
        Origin.FILE: tuple(sorted(named.items())),
        Origin.NODE: (),
    }


@contextlib.contextmanager
def fleet(
    image: lineage.Build,
    commit: str,
    resources: Resources,
    ramjet_dir: Path,
    idle: int,
    env: dict[str, str],
    procs: int,
    cap: int | None,
) -> Iterator[Fleet]:
    """For the block, the Modal worker classes booting from the build image with
    a single-input collector/solo pool and a concurrent primary pool
    (@modal.concurrent(max_inputs=procs)), each of cap containers at most."""
    changes = sync.diff(image.commit, commit)
    changed = [path for path, status in changes.items() if status != "D"]
    deleted = [path for path, status in changes.items() if status == "D"]
    with (
        tempfile.NamedTemporaryFile(dir=ramjet_dir, suffix=".tar") as tar,
        tempfile.NamedTemporaryFile("w", dir=ramjet_dir) as gone,
    ):
        if changed:  # given no paths, git archives the whole tree
            sync.archive(commit, changed, Path(tar.name))
        gone.write("\0".join(deleted))
        gone.flush()
        files = (
            modal.Image.from_id(image.image_id)
            # The layer Modal's builder adds: on the build image alone, which is a
            # sandbox's snapshot, a Function's container can't start
            .run_commands("true")
            # Mount only tools/ramjet's Python files, not all of tools/;
            # tools/__init__.py makes /root/tools a regular package so it beats
            # /pytorch/tools on sys.path (test processes get neither: worker.environ
            # sets their PYTHONPATH to the plugin's directory)
            .add_local_python_source("tools.ramjet")
            .add_local_file(
                str(repo_root() / "tools/__init__.py"), "/root/tools/__init__.py"
            )
            # ramjet's plugin for pytest, alone in the directory that test processes
            # import from: see worker.environ
            .add_local_file(serial.__file__, f"{worker.PLUGIN_DIR}/{worker.PLUGIN}.py")
            # Mounted as each container starts, so runs share the image
            .add_local_file(tar.name, worker.CHANGES)
            .add_local_file(gone.name, worker.DELETED)
        )
        app = modal.App("ramjet-test", include_source=False)
        options = {
            "image": files,
            "scaledown_window": idle,
            "timeout": worker.CALL_SECONDS,
            "env": env,
            "max_containers": cap,
            **resources._asdict(),
        }
        collector = pool = app.cls(**options)(worker.SoloWorker)
        if procs > 1:
            pool_cls = modal.concurrent(max_inputs=procs)(worker.PoolWorker)
            pool = app.cls(**options)(pool_cls)
        stopped: KeyboardInterrupt | None = None
        with app.run():  # its containers stop when ramjet does, Ctrl-C included
            try:
                yield Fleet(collector, pool, app.get_dashboard_url(), cap, app)
            except KeyboardInterrupt as stop:
                stopped = stop
                raise
        if stopped:  # Modal ends its app on Ctrl-C, and then swallows it
            raise stopped


def collect(
    workers: modal.Cls,
    requests: list[worker.Request],
    pytest_args: list[str],
    meter: progress.Meter,
    union: Mapping[str, str] | None = None,
) -> tuple[dict[int, worker.Collected], str]:
    """Each request's answer, by its index, but for the requests of a call that
    Modal loses, and how Modal failed, where every call that it lost failed the
    same way: the calls come back in no order, so of several failures none is
    known to be a given call's. A call has CALL_FILES requests at most, for one
    container to collect, and the calls go out at once. Each gets requests that
    follow each other: the files of a directory import much the same, which their
    container then imports once. Meanwhile, show how far the requests are: each
    container says on a queue which it has an answer for. union has ramjet's
    defaults across the run."""
    method = workers().collect
    calls = math.ceil(len(requests) / CALL_FILES)
    cuts = [len(requests) * call // calls for call in range(calls + 1)]
    shares = [requests[start:end] for start, end in itertools.pairwise(cuts)]
    found: dict[int, worker.Collected] = {}
    failures: set[str] = set()
    state = progress.Collecting(meter, len(requests), calls)
    with modal.Queue.ephemeral() as said:
        work = "collecting", workers  # due once its calls go out, not before

        def ask(tell: progress.Tell) -> None:
            try:  # the queue, then Modal: each even when the other fails
                state.back.update(said.get_many(QUEUE_ITEMS, block=False))
            finally:
                if work in meter.due:  # before its calls are out, nothing is asked
                    total = method.get_current_stats().num_total_runners
                    at = time.monotonic()  # the answer is of this moment
                    tell(total, *work, True, at)

        with progress.shown(state, ask):
            told = said.object_id, dict(union or {})
            given = [(share, pytest_args, *told) for share in shares]
            options = {"order_outputs": False, "return_exceptions": True}
            if not meter.sent(*work):  # after the run's last reading no call goes out
                return {}, ""
            try:
                for answers in method.starmap(given, **options):
                    state.calls -= 1
                    if isinstance(answers, Exception):
                        log.error("collecting failed:\n%r", answers)
                        failures.add(repr(answers))
                        continue
                    for answer in answers:  # which the queue may not have said
                        found[answer["index"]] = answer
                        state.back.add(answer["index"])
            except Exception as lost:
                log.error("collecting failed:\n%r", lost)
                failures.add(repr(lost))
    return found, failures.pop() if len(failures) == 1 else ""


@dataclass
class RunTimes:
    """Read the shared history once and collect this run's observations separately."""

    profile: str
    sources: dict[str, str]
    slow: bool = False
    build_key: str = ""
    test_env: dict[str, str] = field(default_factory=dict)  # your PYTORCH_TEST_*
    subproc: set[str] = field(default_factory=set)
    history: times.History = field(default_factory=times.History)
    related: times.History = field(default_factory=times.History)
    observed: times.Timings = field(default_factory=dict)
    hits: int = 0
    unsure: set[str] = field(default_factory=set)  # files whose times are set aside

    def group(self, name: str, pool: str, env: Env = ()) -> times.Group:
        """Where the times of a file's tests are kept: by pool, and by your
        PYTORCH_TEST_* variables with those of env, ramjet's for the tests."""
        own = {k: v for k, v in env if k.startswith("PYTORCH_TEST_")}
        return times.Group(
            times.digest(f"test/{name}.py"),
            self.sources.get(name, ""),
            pool,
            name in self.subproc,
            self.slow,
            (lineage.key(self.build_key, {**self.test_env, **own}),),
        )

    def record(
        self,
        shard: Shard,
        durations: dict[str, int],
        verdicts: dict[str, tuple[str, str]],
        retried: Collection[str] = (),
    ) -> None:
        """Keep the times of a shard's tests that ran once. retried has the files
        whose tests may have run more than once, see worker.reran: the times of
        such a file are set aside for the run, those that earlier shards had too."""
        for name in set(retried) - self.unsure:
            self.unsure.add(name)
            file = times.digest(f"test/{name}.py")
            for group in [group for group in self.observed if group.file == file]:
                del self.observed[group]
        for name, ids in shard.tests.items():
            if name not in self.sources or name in self.unsure:
                continue
            group = self.group(name, shard.pool, shard.env)
            skipped = _skip_group(group)
            for nid in ids:
                if nid in durations:
                    key = skipped if verdicts[nid][0] == "skipped" else group
                    self.observed.setdefault(key, {})[times.digest(nid)] = durations[
                        nid
                    ]

    def save(self) -> None:
        if not self.observed:
            return

        def upload() -> None:
            try:
                timing_store.save(
                    self.profile, times.encode(self.profile, self.observed)
                )
            except Exception as error:
                log.debug("could not share test timings: %s", error)

        # A storage outage must not block a completed test run.
        thread = threading.Thread(target=upload, name="ramjet-times", daemon=True)
        thread.start()
        thread.join(timeout=10)


def _skip_group(group: times.Group) -> times.Group:
    # A skip on one device tells us nothing about a pass on a different device.
    return replace(group, modes=tuple(sorted((*group.modes, "skipped"))))


def _sources(commit: str, names: Collection[str]) -> dict[str, str]:
    """Hash the exact files the workers receive, even if edited during a build."""
    sources = {}
    try:
        with subprocess.Popen(
            ["git", "cat-file", "--batch"],
            cwd=repo_root(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as git:
            if not git.stdin or not git.stdout:
                return {}
            for name in names:
                if "\n" in name:
                    continue
                git.stdin.write(f"{commit}:test/{name}.py\n".encode())
                git.stdin.flush()
                header = git.stdout.readline().split()
                if len(header) == 3 and header[1] == b"blob":
                    data = git.stdout.read(int(header[2]))
                    if git.stdout.read(1) != b"\n":
                        break
                    sources[name] = times.digest(data)
    except (OSError, ValueError) as error:
        log.debug("could not fingerprint test files: %s", error)
    return sources


def _timings(
    resources: Resources,
    procs: int,
    threads: int,
    env: Mapping[str, str],
    sources: dict[str, str],
    build_key: str,
) -> RunTimes:
    gpu = resources.gpu
    device = f"{GPUS[gpu_name(gpu)].rate_name}x{gpu_count(gpu)}" if gpu else "cpu"
    profile = f"{device}-c{resources.cpu}-m{resources.memory}-p{procs}-t{threads}"
    settings = {k: v for k, v in env.items() if k.startswith("PYTORCH_TEST_")}
    slow = env.get("PYTORCH_TEST_WITH_SLOW") == "1"
    return RunTimes(profile, sources, slow, build_key, settings)


def _ci_times(files: Collection[str]) -> dict[bool, dict[str, float]]:
    # Use the public artifact from run_test.py without its stdout or cache writes.
    try:
        with urlopen(f"{GENERATED_STATS_URL}/{TEST_TIMES_FILE}", timeout=5) as response:
            stats = json.loads(response.read(8 << 20))
        totals: dict[bool, dict[str, float]] = {False: {}, True: {}}
        for job, configs in stats.items():
            # The all-machine average alone underestimates some compiler suites.
            if job != "default" and not (
                job.startswith("linux-")
                and "-gcc" in job
                and "-debug" not in job
                and "-slow-gradcheck" not in job
            ):
                continue
            targets = totals.values() if job == "default" else (totals["-cuda" in job],)
            durations = configs.get("default", {})
            for name in files:
                seconds = durations.get(name)
                if isinstance(seconds, (float, int)) and 0 < seconds < 86400:
                    for target in targets:
                        target[name] = max(target.get(name, 0), seconds)
        return totals
    except Exception as error:
        log.debug("could not read CI file times: %s", error)
        return {False: {}, True: {}}


def _prefetch(
    timings: RunTimes, files: Collection[str] = (), *, gpu: bool = False
) -> Callable[[], dict[str, float]]:
    """Overlap shared storage with collection. Never change estimates mid-plan."""
    result = None
    ci: dict[str, float] = {}

    def fetch_ci() -> None:
        nonlocal ci
        ci = _ci_times(files)[gpu]

    def fetch() -> None:
        nonlocal result
        try:
            result = timing_store.fetch(timings.profile)
        except Exception as error:
            log.debug("could not read shared test timings: %s", error)

    thread = threading.Thread(target=fetch, name="ramjet-prefetch", daemon=True)
    thread.start()
    if files:
        threading.Thread(target=fetch_ci, name="ramjet-prefetch", daemon=True).start()

    def finish() -> dict[str, float]:
        thread.join(5)
        if result is not None:
            timings.history, timings.related = result
        else:
            log.debug("planning without shared test timings")
        return ci

    return finish


def timed(
    results: Sequence[CollectionResult],
    timings: RunTimes,
    cold_pool: dict[int, list[str]] | None = None,
    narrowed: bool = False,
) -> dict[int, Tests]:
    """Use observed Modal seconds, separating solo and pooled work even within a
    file: the tests of each result, by the id of its selection. narrowed says
    whether your arguments can leave tests out."""
    same = other = previous = inferred = cold = skips = 0
    estimates = {}
    for result in results:
        chosen, name, ids = result.selection, result.name, result.ids
        if not ids:
            continue
        pool = timings.group(name, "pool", chosen.env)
        solo = timings.group(name, "solo", chosen.env)
        marked = result.serial
        isolated = result.alone is not False
        groups = [solo if isolated or nid in marked else pool for nid in ids]
        skipped = {g: _skip_group(g) for g in (pool, solo)}
        seconds: list[float | None] = []
        known: dict[times.Group, list[float]] = {pool: [], solo: []}
        missing: Counter[times.Group] = Counter()
        for nid, group in zip(ids, groups):
            key = times.digest(nid)
            value = timings.history.seconds(group, key)
            if value is not None:
                same += 1
            else:
                skip = timings.history.seconds(skipped[group], key)
                if skip is not None:
                    seconds.append(skip)
                    skips += 1
                    continue
                value = timings.related.seconds(group, key)
                other += value is not None
            if value is not None:
                known[group].append(value)
            else:
                missing[group] += 1
                # An older revision can predict this case, but shouldn't
                # supply the file median for newly introduced cases.
                value = timings.history.previous_seconds(group, key)
                previous += value is not None
            seconds.append(value)
        # A focused run of a handful of slow cases can badly overprice a whole file.
        medians = {
            group: statistics.median(samples)
            for group, samples in known.items()
            if len(samples) >= max(MIN_FILE_SAMPLES, missing[group])
        }
        # A cold compiler file can take hours. For a partial selection, bound
        # the whole-file estimate by the work expected for the selected count.
        scale = math.sqrt(max(1, len(ids)))
        fallback = 4.0 if name.startswith("inductor/") else min(1.0, 32 / scale)
        guess = fallback
        if total := result.ci_seconds:
            baseline = min(GUESS_SECONDS, START_SECONDS / scale)
            guess = max(baseline, total / len(ids))
            if narrowed or chosen.targets:
                guess = min(guess, fallback)
        extra = max(START_SECONDS, result.start) if name in timings.subproc else 0.0
        tests = []
        for nid, group, value in zip(ids, groups, seconds):
            if value is None:
                if group in medians:
                    value = medians[group]
                    inferred += 1
                else:
                    value = guess
                    cold += 1
                    if cold_pool is not None and group == pool and not extra:
                        cold_pool.setdefault(chosen.id, []).append(nid)
            tests.append((nid, value + extra))
        estimates[chosen.id] = tests
    timings.hits += same
    log.debug(
        "Modal timings for %s: %d exact, %d related GPU, %d file median, %d cold, %d prior skips, %d older revision",
        timings.profile,
        same,
        other,
        inferred,
        cold,
        skips,
        previous,
    )
    return estimates


def _lpt_pack(
    items: Sequence[T],
    weight: Callable[[T], float],
    bins: int,
    *,
    max_items: int | None = None,
) -> list[tuple[float, list[T]]]:
    """Longest-Processing-Time-First bin packing into `bins` buckets."""
    n = max(bins, 1)
    if max_items is not None:
        max_items = max(max_items, 1)
        n = max(n, math.ceil(len(items) / max_items))
    buckets: list[list[T]] = [[] for _ in range(n)]
    loads = [0.0] * n
    weighted = sorted(((weight(item), item) for item in items), key=lambda x: -x[0])
    # Place weighted items on the least-loaded bucket; spread zero-weight items
    # round-robin across buckets so skipped/unmeasured tests never pile into one shard
    heap = [(0.0, 0, i) for i in range(n)]
    heapq.heapify(heap)
    tail: list[T] = []
    for w, item in weighted:
        if w == 0:
            tail.append(item)
            continue
        load, item_count, idx = heapq.heappop(heap)
        buckets[idx].append(item)
        loads[idx] = load + w
        if max_items is None or item_count + 1 < max_items:
            heapq.heappush(heap, (load + w, item_count + 1, idx))
    if tail:
        open_bins = [idx for _, _, idx in sorted(heap)]
        pos = 0
        for item in tail:
            idx = open_bins[pos]
            buckets[idx].append(item)
            if max_items is not None and len(buckets[idx]) >= max_items:
                open_bins.pop(pos)
                if open_bins:
                    pos %= len(open_bins)
            else:
                pos = (pos + 1) % len(open_bins)
    return [(loads[i], buckets[i]) for i in range(n) if buckets[i]]


def _pack_file(key: int, tests: Tests, start: float, n: int) -> list[FileRun]:
    """Split the tests of the selection with the id key into `n` single-process
    runs using Longest-Processing-Time-First bin packing so slow tests spread
    across separate shards, while preserving collected order within each shard."""
    if not tests:
        return []
    n = max(1, min(n, len(tests)))
    if n == 1:
        return [(key, start + sum(s for _, s in tests), [nid for nid, _ in tests])]
    packed = _lpt_pack(list(enumerate(tests)), lambda item: item[1][1], n)
    return [
        (key, start + load, [nid for _, (nid, _) in sorted(bucket)])
        for load, bucket in packed
    ]


class _File:
    """Tests of one selection in one pool. Nearby limits usually give it the same
    split."""

    def __init__(
        self,
        selection: Selection,
        tests: Tests,
        start: float,
        min_shard: float,
        collected: bool = True,
    ) -> None:
        self.selection = selection  # with its file, and ramjet's defaults for them
        self.tests = tests
        self.collected = collected  # whether a listing has its tests
        self.start = max(START_SECONDS, start)
        self.body = sum(s for _, s in tests)
        self.longest = max((s for _, s in tests), default=0.0)
        target = max(min_shard, START_OVERHEAD_RATIO * self.start)
        self.natural = max(1, min(len(tests), round(self.work_shards(target))))
        self.runs: list[FileRun] = []

    def work_shards(self, target: float) -> float:
        """A test longer than the target already fills one indivisible shard."""
        if self.longest < target:
            return self.body / target
        oversized = sum(1 for _, s in self.tests if s >= target)
        rest = sum(s for _, s in self.tests if s < target)
        return oversized + rest / target

    def split(self, n: int) -> list[FileRun]:
        if len(self.runs) != n:
            self.runs = _pack_file(self.selection.id, self.tests, self.start, n)
        return self.runs


class _Split(NamedTuple):
    """A file's cost and shard count are known before packing its tests."""

    file: _File
    parts: int
    pool: str

    @property
    def seconds(self) -> float:
        return self.file.body + self.parts * self.file.start


def _expand(plan: Sequence[Shard | _Split]) -> list[Shard]:
    shards = []
    for item in plan:
        if isinstance(item, _Split):
            chosen = item.file.selection
            how = item.pool, chosen.env, item.file.collected, (chosen.id,)
            for _, seconds, ids in item.file.split(item.parts):
                shards.append(Shard(seconds, {chosen.name: ids}, *how))
        else:
            shards.append(item)
    return sorted(shards, key=lambda s: -s.seconds)


def _pack_pool(
    pool: str,
    items: dict[int, _File],
    slots: int | None,
    *,
    min_shard: float = MIN_SHARD_SECONDS,
) -> list[Shard | _Split]:
    """Grow shards up to MAX_BOUND_SHARD_SECONDS before adding waves. The files, by
    the ids of their selections, run under one environment."""
    if not items:
        return []
    env = next(iter(items.values())).selection.env
    if slots is not None:
        slots = max(slots, 1)
    natural = {key: file.natural for key, file in items.items()}
    big_files = [key for key in items if natural[key] > 1]
    small_files = [key for key in items if natural[key] == 1]
    small_wall = sum(items[n].start + items[n].body for n in small_files)
    small_min_bins = math.ceil(len(small_files) / MAX_FILES_PER_SHARD)
    small_est = max(
        math.ceil(small_wall / (min_shard + START_SECONDS)),
        small_min_bins,
    )
    bound = max(MAX_BOUND_SHARD_SECONDS, min_shard)
    if slots is None or sum(natural[n] for n in big_files) + small_est <= slots:
        # Unbounded or under ceiling: run every natural shard in 1 wave
        counts = dict(natural)
        budget = slots
        pack_cap = min_shard + START_SECONDS
    else:
        # Ceiling binds: stay in 1 wave up to bound before adding waves, sizing
        # every file directly from the target so small files never starve big
        # files and no splittable file exceeds bound
        counts = dict.fromkeys(items, 1)
        total_work = sum(items[n].body for n in big_files) + small_wall
        waves = max(1, math.ceil(total_work / (slots * bound)))
        budget = waves * slots
        target = min(max(total_work / budget, min_shard), bound)
        pack_cap = target + START_SECONDS
        # Each unsplit file can occupy at most one slot, even if it exceeds the target.
        small_bound = min(len(small_files), math.ceil(small_wall / pack_cap))
        min_n = {
            key: max(
                1,
                min(len(items[key].tests), math.ceil(items[key].work_shards(bound))),
            )
            for key in big_files
        }
        raw = {key: items[key].work_shards(target) for key in big_files}
        for key in big_files:
            counts[key] = max(min_n[key], min(natural[key], round(raw[key])))
        # Trim rounding excess past the wave boundary without exceeding max bound
        excess = sum(counts[n] for n in big_files) + small_bound - budget
        if excess > 0:
            trimmable = sorted(
                (n for n in big_files if counts[n] > min_n[n]),
                key=lambda n: raw[n] - int(raw[n]),
            )
            for key in trimmable[:excess]:
                counts[key] -= 1
    plan: list[Shard | _Split] = [_Split(items[n], counts[n], pool) for n in big_files]
    small_runs = [run for n in small_files for run in items[n].split(1)]
    small_groups: list[list[FileRun]] = []
    if small_runs:
        # Pack small files first-fit under pack_cap and MAX_FILES_PER_SHARD; if
        # fragmentation overshoots the remaining wave budget, pack them with LPT
        # into that many bins (still respecting MAX_FILES_PER_SHARD and
        # MAX_BOUND_SHARD_SECONDS + START_SECONDS)
        ordered = sorted(small_runs, key=lambda r: -r[1])
        shortest = ordered[-1][1]
        # Preserve first-fit order, dropping bins that cannot fit even the last file.
        loads: dict[int, float] = {}
        for run in ordered:
            for i, load in loads.items():
                if load + run[1] <= pack_cap:
                    break
            else:
                i, load = len(small_groups), 0.0
                small_groups.append([])
            group = small_groups[i]
            group.append(run)
            load += run[1]
            if len(group) < MAX_FILES_PER_SHARD and load + shortest <= pack_cap:
                loads[i] = load
            else:
                loads.pop(i, None)
        if budget is not None:
            small_budget = max(
                1,
                budget - sum(counts[n] for n in big_files),
                math.ceil(small_wall / (bound + START_SECONDS)),
                math.ceil(len(small_runs) / MAX_FILES_PER_SHARD),
            )
            if len(small_groups) > small_budget:
                small_groups = [
                    b
                    for _, b in _lpt_pack(
                        small_runs,
                        lambda r: r[1],
                        small_budget,
                        max_items=MAX_FILES_PER_SHARD,
                    )
                ]
    for group in small_groups:
        if len(group) == 1:
            plan.append(_Split(items[group[0][0]], 1, pool))
            continue
        tests: dict[str, list[str]] = {}
        for key, _, ids in group:
            tests.setdefault(items[key].selection.name, []).extend(ids)
        seconds, keys = sum(s for _, s, _ in group), tuple(key for key, _, _ in group)
        plan.append(Shard(seconds, tests, pool, env, selections=keys))
    return plan


def _split_files(
    results: Sequence[CollectionResult], timed: Mapping[int, Tests]
) -> tuple[dict[int, _File], dict[int, _File]]:
    """Keep alone files and @serialTest tests on single-input containers: the tests
    of each listing, which timed has with their seconds, by selection id."""
    pool, solo = {}, {}
    for result in results:
        chosen, start, marked = result.selection, result.start, result.serial
        tests = timed[chosen.id]
        if result.alone:
            shared, isolated = [], tests
        elif marked:
            shared = [t for t in tests if t[0] not in marked]
            isolated = [t for t in tests if t[0] in marked]
        else:
            shared, isolated = tests, []
        if shared:
            pool[chosen.id] = _File(chosen, shared, start, MIN_SHARD_SECONDS)
        if isolated:
            solo[chosen.id] = _File(chosen, isolated, start, SOLO_MIN_SHARD_SECONDS)
    return pool, solo


def _pack_by_env(
    pool: str, items: dict[int, _File], slots: int | None
) -> list[Shard | _Split]:
    """Each shard runs under one subprocess environment."""
    by_env: dict[Env, dict[int, _File]] = {}
    for key, file in items.items():
        by_env.setdefault(file.selection.env, {})[key] = file
    minimum = SOLO_MIN_SHARD_SECONDS if pool == "solo" else MIN_SHARD_SECONDS
    return [
        shard
        for group in by_env.values()
        for shard in _pack_pool(pool, group, slots, min_shard=minimum)
    ]


def sharded(
    results: Sequence[CollectionResult],
    timed: Mapping[int, Tests],
    slots: int | None,
    *,
    solo_slots: int | None = 1,
) -> list[Shard]:
    """Cut the tests of listings into single-process shards across concurrent and
    solo pools. timed has them with their seconds, by selection id."""
    pool, solo = _split_files(results, timed)
    planned: list[Shard | _Split] = [
        *_pack_by_env("pool", pool, slots),
        *_pack_by_env("solo", solo, solo_slots),
    ]
    return _expand(planned)


def _pack_direct(
    results: Sequence[CollectionResult], timed: Mapping[int, Tests], slots: int | None
) -> list[Shard]:
    """Pack each direct (uncollected) file independently into solo shard(s) so
    separate files run in parallel, while staying isolated on SoloWorker in case
    of @serialTest or alone files. timed has their tests with their seconds, by
    selection id."""
    least = SOLO_MIN_SHARD_SECONDS
    shards: list[Shard | _Split] = []
    for result in results:
        chosen = result.selection
        file = _File(chosen, timed[chosen.id], START_SECONDS, least, collected=False)
        shards.extend(_pack_pool("solo", {chosen.id: file}, slots, min_shard=least))
    return _expand(shards)


def gather(
    workers: modal.Cls,
    resources: Resources,
    chosen: Sequence[Selection],
    pytest_args: list[str],
    meter: progress.Meter,
    union: Mapping[str, str] | None = None,
    check: Mapping[int | None, list[str]] | None = None,
) -> list[CollectionResult]:
    """What these containers make of the selections, each of a file of its own: the
    file's tests and how run_test.py runs it there. check has, by selection, node
    ids for its listing to look for beside its own."""
    on = resources.gpu or "a CPU container"
    log.debug("collecting %s on %s", count(len(chosen), "file"), on)
    requests: list[worker.Request] = [
        {
            "index": selection.id,
            "name": selection.name,
            "targets": list(selection.targets),
            "check": list((check or {}).get(selection.id, ())),
            "env": dict(selection.env),
        }
        for selection in chosen
    ]
    answers, failure = collect(workers, requests, pytest_args, meter, union)
    results = []
    skipped = 0  # files that run_test.py doesn't run in these containers
    for selection, request in zip(chosen, requests):
        answer = answers.get(selection.id)
        if answer is None:  # of a call that Modal lost: nobody looked for its names
            why = "Modal lost the call that listed it"
            lost = CollectionResult(selection, "lost", why, error=failure)
            lost.unchecked = [*request["targets"], *request["check"]]
            results.append(lost)
            continue
        # Forked collection (collect.py) pre-imports torch in the parent, so its
        # elapsed time excludes cold Python/torch startup; add START_SECONDS to it.
        elapsed = float(answer["seconds"])
        start = (
            START_SECONDS + COLLECT_STARTUP_RATIO * elapsed
            if answer["forked"]
            else max(START_SECONDS, COLLECT_STARTUP_RATIO * elapsed)
        )
        result = CollectionResult(
            selection,
            answer["status"],
            answer["reason"],
            # One selector runs every copy made by a pytest plugin on that shard.
            list(dict.fromkeys(answer["ids"])),
            set(answer["serial"]),
            start,
            answer["alone"],
            answer["subproc"],
            error=answer["error"],
            missing=answer["missing"],
            unchecked=answer["unchecked"],
            odd=answer["odd"],
            backends=answer["backends"],
            check=request["check"],
        )
        results.append(result)
        gaps = trouble(result)
        if result.status == "excluded":
            log.debug("left out %s: %s", selection.file, result.reason)
            skipped += 0 if gaps else 1
        else:
            took = selection.file, answer["seconds"], answer["container"]
            log.debug("%s took %.1f s on container %s", *took)
        for gap in gaps:
            said = "\n".join(filter(None, (gap["reason"], gap["diagnostic"].rstrip())))
            log.error("collecting %s failed: %s", gap["target"], said)
    if not any(result.ids for result in results):
        # Otherwise plan says how many, with what it makes of them
        listed = sum(result.status in ("ok", "excluded") for result in results)
        log.info("found 0 tests in %s", count(listed, "file"))
    if skipped:
        some = count(skipped, "file")
        log.info("left out %s that run_test.py doesn't run on %s", some, on)
    return results


def held_back(results: Sequence[CollectionResult]) -> dict[str, str]:
    """Take out of the listings, in their order, the tests that ramjet sends to no
    shard, and say why for each, by node id: it reads how a test ended from
    torchci's records, by the test's file, innermost class and name. So it holds
    back a test that torchci names otherwise than identity() reads its id, and a
    test with the name of one before it, whose records it could not tell apart.
    And, in a file that runs each test in a process of its own, a test that
    pytest's command line cannot name: there each is handed to pytest by name. A
    test that runs as named is in no listing: it is sent as given."""
    sent: dict[worker.Test, str] = {}  # the test to send, by torchci's name for it
    unsent = {}
    for result in results:
        odd, kept = set(result.odd), []
        for nodeid in result.ids:
            if nodeid in odd:
                why = "torchci names it otherwise than its node id reads"
            elif result.subproc and not worker.expressible(nodeid):
                why = "pytest's command line cannot name it, and its file runs each test in a process of its own"
            elif (first := sent.setdefault(serial.identity(nodeid), nodeid)) != nodeid:
                # On one line, whatever its name holds: a message is cut at a break
                why = f"torchci's records cannot tell it from {json.dumps(first)}"
            else:
                kept.append(nodeid)
                continue
            unsent[nodeid] = why
        result.ids = kept
    return unsent


def listed_on(results: Sequence[CollectionResult]) -> Backends:
    """What each backend's listing found, of the selections that were listed on
    the backends of their file: of the tests that the selection still has, which
    may have lost some to another selection of the file."""
    backends: Backends = {}
    for result in results:
        left = set(result.ids)
        for part in result.backends:
            on = backends.setdefault((result.name, result.selection.env), {})
            on.setdefault(part["backend"], set()).update(left.intersection(part["ids"]))
    return backends


def check_plan(shards: Sequence[Shard], expected: Collection[str]) -> None:
    """End the run unless the shards have each of the tests expected once, and no
    other, and no shard has two of a listing's tests that torchci's records could
    not tell apart. Tests that run as named are sent as given, even two that
    torchci gives one name."""
    held = Counter(nid for shard in shards for nid in shard.nodeids())
    due = Counter(set(expected))
    wrong = "ramjet's plan is wrong:"
    if held != due:
        nodeid = min((held - due) + (due - held))
        places = nodeid, count(held[nodeid], "shard"), due[nodeid]
        log.error("%s %s is in %s, not in %d", wrong, *places)
        sys.exit(1)
    for number, shard in enumerate(shards, 1):
        names = set(map(serial.identity, shard.nodeids()))
        if shard.collected and len(names) != shard.size:
            log.error("%s shard %d has two tests with one torchci name", wrong, number)
            sys.exit(1)


def gpu_procs(memory_gib: int) -> int:
    """Most concurrent test processes that fit in memory_gib VRAM while still
    giving each at least PROCESS_GPU_GIB under common_utils.py's
    NUM_PARALLEL_PROCS memory fraction."""
    # Driver/CUDA reserves ~1 GiB below nominal VRAM (e.g. 22.1 GiB on a 23 GiB L4)
    usable = max(memory_gib - 1, 1)
    best = 1
    for n in range(2, memory_gib + 1):
        fraction = round((usable - n * CUDA_CONTEXT_GIB) / usable / n, 2)
        if fraction * usable < PROCESS_GPU_GIB:
            break
        best = n
    return best


def _cores_for_procs(room: int) -> int:
    """Smallest CPU_CHOICES core count fitting at least 90% of `room` concurrent
    processes (avoids doubling cores for 1 extra proc on e.g. B200: 24/25 at 32
    cores, while giving B300 64 cores for all 35/35 procs)."""
    want = math.ceil(room * 9 / 10)
    return next(
        (cpu for cpu in CPU_CHOICES if int(cpu * PROCESSES_PER_CORE) >= want),
        CPU_CHOICES[-1],
    )


def default_cores_per_gpu(gpu: str | None) -> int:
    """Default physical cores per GPU for a test container: sized to fit the
    GPU's concurrent processes without over-provisioning multi-GPU containers,
    or DEFAULT_CPU_CORES without a GPU."""
    if gpu is None:
        return DEFAULT_CPU_CORES
    room = gpu_procs(GPUS[gpu_name(gpu)].memory_gib)
    return math.ceil(_cores_for_procs(room) / gpu_count(gpu))


def resources(gpu: str | None, cpu: int | None, memory: int | None) -> Resources:
    return size_container(gpu, cpu, memory, default_cores_per_gpu(gpu), MIB_PER_CORE)


def roomier(resources: Resources, room: int) -> tuple[str, int]:
    """The --cpu and --memory to ask for, so that a container runs more of the test
    processes its GPU has room for, and how many it then runs: the cores sized by
    _cores_for_procs(room) and, if the memory is short of them, the least that fits
    them. Memory that came with the cores, as it does by default, follows them."""
    cpu = max(_cores_for_procs(room), resources.cpu)
    procs = min(int(cpu * PROCESSES_PER_CORE), room)
    flags = [f"--cpu {cpu}"] if cpu > resources.cpu else []
    memory = resources.memory
    if memory == MIB_PER_CORE * resources.cpu:
        memory = MIB_PER_CORE * cpu
    if memory // PROCESS_MIB < procs:
        memory = next(m for m in MEMORY_CHOICES if m // PROCESS_MIB >= procs)
        flags.append(f"--memory {memory}")
    return " ".join(flags), procs


def at_once(resources: Resources, *, quiet: bool = False) -> int:
    """How many test processes a container runs at once: those that fit in its
    cores, in its memory and, with GPUs, in the memory of the first, which they all
    use. When that GPU has room for more of them, or needs fewer cores, say so."""
    fit = {
        count(resources.cpu, "core"): int(resources.cpu * PROCESSES_PER_CORE),
        f"{resources.memory // 1024} GiB": resources.memory // PROCESS_MIB,
    }
    least = min(fit, key=fit.__getitem__)
    procs = max(fit[least], 1)
    said = [f"{n} in {what}" for what, n in fit.items()]
    if resources.gpu is not None:
        gpu = gpu_name(resources.gpu)
        gpu_memory = GPUS[gpu].memory_gib
        room = gpu_procs(gpu_memory)
        said.append(f"{room} in a GPU's {gpu_memory} GiB")
        flags, more = roomier(resources, room)
        level = detail_level.get()
        if more > procs and not quiet:
            processes = f"{procs} test process{'' if procs == 1 else 'es'}"
            verb = "fits" if least == "1 core" else "fit"
            log.log(level, "running %s at once: %s %s no more", processes, least, verb)
            log.log(level, "%s fits %d with %s", gpu, more, flags, extra=CONTINUED)
        elif procs > room and gpu_count(resources.gpu) == 1 and not quiet:
            smaller = next(
                (cpu for cpu in CPU_CHOICES if int(cpu * PROCESSES_PER_CORE) >= room),
                resources.cpu,
            )
            if smaller < resources.cpu:
                processes = f"{room} test process{'' if room == 1 else 'es'}"
                log.log(
                    level,
                    "running %s at once: %s's %d GiB fits no more",
                    processes,
                    gpu,
                    gpu_memory,
                )
                log.log(
                    level,
                    "%s fit as many (--cpu %d)",
                    count(smaller, "core"),
                    smaller,
                    extra=CONTINUED,
                )
        procs = max(min(procs, room), 1)
    if not quiet:
        log.debug("test processes that fit: %s", ", ".join(said))
    return procs


def split_cap(
    pool_n: int,
    solo_n: int,
    pool_work: float,
    solo_work: float,
    cap: int | None,
    procs: int,
) -> tuple[int | None, int | None]:
    """Split a total container cap across (pool, solo) in proportion to each
    pool's GPU-time (pool_work / procs vs solo_work) so combined concurrent
    containers stay within cap. Gives 100% of cap to the active pool when the
    other has no shards."""
    if cap is None or procs <= 1:
        return cap, cap
    pool_need = math.ceil(pool_n / procs)
    if not pool_n:
        return 0, min(cap, solo_n)
    if not solo_n:
        return min(cap, pool_need), 0
    if pool_need + solo_n <= cap:
        return pool_need, solo_n
    if cap == 1:
        # Both pools need containers under cap=1; run() executes them serially
        return 1, 1
    pool_gpu = pool_work / procs
    total_gpu = pool_gpu + solo_work
    solo_cap = round(cap * solo_work / total_gpu) if total_gpu > 0 else cap // 2
    solo_cap = max(1, min(solo_n, cap - 1, solo_cap))
    pool_cap = min(pool_need, cap - solo_cap)
    solo_cap = min(solo_n, cap - pool_cap)
    return pool_cap, solo_cap


Planned = TypeVar("Planned", bound=progress.Planned | _Split)


def by_pool(shards: Sequence[Planned]) -> tuple[list[Planned], list[Planned]]:
    """The shards of the concurrent pool, and the solo ones."""
    solo = [shard for shard in shards if shard.pool == "solo"]
    return [shard for shard in shards if shard.pool != "solo"], solo


def shard_caps(
    shards: Shards, cap: int | None, procs: int
) -> tuple[int | None, int | None]:
    """Resolve (pool_cap, solo_cap) for planned shards under total cap."""
    pool, solo = by_pool(shards)
    pool_work = sum(shard.seconds for shard in pool)
    solo_work = sum(shard.seconds for shard in solo)
    return split_cap(len(pool), len(solo), pool_work, solo_work, cap, procs)


def containers_needed(
    shards: Sequence[Shard | _Split], cap: int | None, procs: int
) -> int:
    """One container per procs shared shards and one per solo shard, within cap."""
    pool, solo = by_pool(shards)
    pool_n = sum(s.parts if isinstance(s, _Split) else 1 for s in pool)
    solo_n = sum(s.parts if isinstance(s, _Split) else 1 for s in solo)
    need = math.ceil(pool_n / max(procs, 1)) + solo_n
    return need if cap is None else min(need, cap)


def priced(
    shards: Sequence[Shard | _Split],
    rate: Decimal,
    procs: int = 1,
    cap: int | None = None,
) -> Decimal:
    """About what the shards cost in dollars, accounting for concurrent slots per
    container and each container's HANDOVER_SECONDS scaledown."""
    pool, solo = by_pool(shards)
    solo_s = sum(shard.seconds for shard in solo)
    need = containers_needed(shards, None, procs)
    containers = need if cap is None else min(need, cap)
    # In one wave, a container stays up for its longest shard, even if it
    # has empty slots. Assume Modal fills containers in dispatch order.
    if containers < need or any(isinstance(s, _Split) for s in pool):
        # Lower bound for unexpanded splits and multi-wave plans.
        pool_s = sum(s.seconds for s in pool) / procs
    else:
        pool_s = sum(sorted((s.seconds for s in pool), reverse=True)[::procs])
    billed = pool_s + solo_s + containers * HANDOVER_SECONDS
    return rate * Decimal(billed) / 3600


def wall_seconds(shards: list[Shard], cap: int | None, procs: int) -> int:
    """Estimated wall seconds across concurrent pool and solo slots (accounts for
    multiple waves when shards exceed cap * procs; cap=None is unbounded)."""
    if not shards:
        return 0
    if cap is None:
        return round(max(s.seconds for s in shards))

    def makespan(items: Shards, slots: int) -> float:
        return max(
            (load for load, _ in _lpt_pack(items, lambda s: s.seconds, slots)),
            default=0.0,
        )

    if procs <= 1:
        return round(makespan(shards, cap))
    pool, solo = by_pool(shards)
    pool_cap, solo_cap = shard_caps(shards, cap, procs)
    pool_t = makespan(pool, (pool_cap or 1) * procs)
    solo_t = makespan(solo, solo_cap or 1)
    if cap == 1 and pool and solo:
        return round(pool_t + solo_t)
    return round(max(pool_t, solo_t))


def dispatch_groups(
    shards: Sequence[progress.Planned], solo_class: bool
) -> dict[tuple[str, Env], list[int]]:
    """The places, from 0, of the shards run sends to each worker class with each
    set of ramjet's defaults. Solo shards go to the pool's class when they have
    none of their own."""
    groups: dict[tuple[str, Env], list[int]] = {}
    for place, shard in enumerate(shards):
        kind = "solo" if solo_class and shard.pool == "solo" else "pool"
        groups.setdefault((kind, shard.env), []).append(place)
    return groups


class Estimate(NamedTuple):
    seconds: int  # of wall time
    billed: float  # container seconds, with each container's handover
    containers: int  # at once


def estimated(shards: list[Shard], cap: int | None, procs: int) -> Estimate:
    """What a final plan takes as run dispatches it."""
    containers = containers_needed(shards, cap, procs)

    def loads(items: Sequence[Shard], slots: int | None) -> list[float]:
        """The seconds of each slot in use, in the order the slots fill."""
        if slots is None:
            return sorted((shard.seconds for shard in items), reverse=True)
        packed = _lpt_pack(items, lambda shard: shard.seconds, slots)
        return [load for load, held in packed if held]

    groups = dispatch_groups(shards, procs > 1)
    if cap == 1 and len({kind for kind, _ in groups}) == 2:
        # One group after another, each on its class's only container
        spans = [
            max(loads([shards[n] for n in places], procs if kind == "pool" else 1))
            for (kind, _), places in groups.items()
        ]
        billed = sum(spans) + 2 * HANDOVER_SECONDS
        return Estimate(round(sum(spans)), billed, containers)
    pool, solo = by_pool(shards) if procs > 1 else (shards, [])
    pool_cap, solo_cap = shard_caps(shards, cap, procs)
    pool_slots = None if pool_cap is None else max(pool_cap, 1) * max(procs, 1)
    pool_loads = loads(pool, pool_slots)
    solo_loads = loads(solo, None if solo_cap is None else max(solo_cap, 1))
    seconds = max(pool_loads + solo_loads, default=0.0)
    # A shared container stays up for the longest of its slots, filled in this order
    step = max(procs, 1)
    starts = range(0, len(pool_loads), step)
    shared = sum(max(pool_loads[at : at + step]) for at in starts)
    billed = shared + sum(solo_loads) + containers * HANDOVER_SECONDS
    return Estimate(round(seconds), billed, containers)


def _log_plan(
    shards: list[Shard], cap: int | None, procs: int, rate: Decimal
) -> dict[str, Any]:
    pool, solo = by_pool(shards)
    limit = "unbounded containers" if cap is None else f"up to {cap} containers"
    planned = count(len(shards), "shard"), len(pool), len(solo), limit, procs
    log.debug("planned %s (pool=%d, solo=%d) with %s x %d slots", *planned)
    for number, shard in enumerate(shards, 1):
        sizes = count(shard.size, "test"), count(len(shard.tests), "file"), shard.pool
        log.debug(
            "shard %d, about %.0f s: %s of %s [%s]", number, shard.seconds, *sizes
        )
    total = count(sum(shard.size for shard in shards), "test")
    seconds, billed, containers = estimated(shards, cap, procs)
    cost = rate * Decimal(billed) / 3600
    ctrs = count(containers, "container")
    took = progress.span(seconds)
    price = magenta(f"~${cost:.2f}")
    parts = total, count(len(shards), "shard"), f"up to {ctrs}", f"~{took}", price
    log.debug("plan: %s", dim(" • ").join(parts))
    return {"seconds": seconds, "cost_usd": cost, "containers": containers}


# A short prefix of real tests is useful only when the file can repay the
# extra process startup. Leave direct, isolated and per-test subprocesses alone.
MIN_COLD_TESTS = 2048
SAMPLE_SIZE = 128
SAMPLE_SECONDS = 10.0
SAMPLE_DEADLINE = 45.0  # minimum fallback when progress is missing


def _sample(ids: list[str], size: int, slots: int) -> list[list[str]]:
    """Stratify by test class, then mix classes across processes."""
    classes: dict[str, list[str]] = {}
    for nid in ids:
        classes.setdefault(serial.identity(nid)[1], []).append(nid)
    rng = random.Random(0)
    chosen = []
    seen = 0
    for cases in classes.values():
        seen += len(cases)
        quota = round(size * seen / len(ids)) - len(chosen)
        chosen.extend(rng.sample(cases, quota))
    rng.shuffle(chosen)
    return [chosen[i::slots] for i in range(slots)]


@dataclass
class Sampling:
    """Only the unsent suffix can change. A shard keeps its number once sent. What
    is sampled is known by the id of its selection."""

    procs: int
    rate: Decimal
    shards: list[Shard] = field(default_factory=list)
    sent: int = 0
    samples: dict[int, list[int]] = field(default_factory=dict)
    pending: dict[int, _File] = field(default_factory=dict)
    unknown: dict[int, set[str]] = field(default_factory=dict)
    guesses: dict[int, float] = field(default_factory=dict)
    seconds: dict[int, list[float]] = field(default_factory=dict)
    finished: set[int] = field(default_factory=set)
    deadline: float | None = None
    timeout: float = SAMPLE_DEADLINE
    staged: bool = False

    def prepare(
        self,
        shards: list[Shard],
        pool: dict[int, _File],
        cold: dict[int, list[str]],
    ) -> None:
        eligible = {}
        for key in sorted(cold, key=lambda n: -len(cold[n])):
            file = pool.get(key)
            if file is None or len(cold[key]) < max(
                MIN_COLD_TESTS, len(file.tests) / 2
            ):
                continue
            # A second selection of the same file has shards of its own
            parts = [s for s in shards if s.pool == "pool" and key in s.selections]
            if any(len(s.selections) != 1 for s in parts) or sum(
                s.size for s in parts
            ) != len(file.tests):
                continue
            if len(parts) >= 2:
                eligible[key] = len(parts)
        # Reserve at least two independent processes per file. Share extra
        # slots among large files rather than spending the entire sample on one.
        slots = dict.fromkeys(list(eligible)[: SAMPLE_SIZE // 20], 2)
        while sum(slots.values()) < SAMPLE_SIZE // 10:
            more = [n for n in slots if slots[n] < eligible[n]]
            if not more:
                break
            slots[max(more, key=lambda n: eligible[n] / slots[n])] += 1
        budget = SAMPLE_SIZE
        for key, width in slots.items():
            file, ids = pool[key], cold[key]
            self.timeout = max(self.timeout, file.start + 2 * SAMPLE_SECONDS)
            size = min(
                width * 12, budget * width // (sum(slots.values()) - len(self.shards))
            )
            groups = _sample(ids, size, width)
            budget -= size
            chosen = {nid for group in groups for nid in group}
            rest = [(nid, s) for nid, s in file.tests if nid not in chosen]
            asked = file.selection
            self.pending[key] = _File(asked, rest, file.start, MIN_SHARD_SECONDS)
            self.unknown[key] = set(ids) - chosen
            self.guesses[key] = next(s for nid, s in rest if nid in self.unknown[key])
            self.samples[key] = []
            how = "pool", asked.env, file.collected, (key,)
            for group in groups:
                self.shards.append(Shard(file.start, {asked.name: group}, *how))
                self.samples[key].append(len(self.shards))
        if not self.pending:
            return
        log.debug(
            "sampling %s across %d processes before sizing the remaining work",
            count(SAMPLE_SIZE - budget, "test"),
            len(self.shards),
        )
        self.shards.extend(
            s
            for s in shards
            if s.pool != "pool" or self.pending.keys().isdisjoint(s.selections)
        )
        self.sent = len(self.shards)
        self.shards.extend(_expand(_pack_by_env("pool", self.pending, None)))

    def ready(self, now: float, began: float) -> bool:
        """Recheck as workers report. Never wait indefinitely for a straggler."""
        total = sum(map(len, self.samples.values()))
        if len(self.finished) == total or now - began >= self.timeout:
            return True
        if self.deadline is None and all(
            sum(bool(self.seconds.get(n)) for n in numbers) > len(numbers) / 2
            for numbers in self.samples.values()
        ):
            self.deadline = now + SAMPLE_SECONDS
        if self.deadline is not None and now >= self.deadline:
            return True
        return not self.staged and all(
            n in self.finished or sum(self.seconds.get(n, ())) >= SAMPLE_SECONDS
            for numbers in self.samples.values()
            for n in numbers
        )

    def advance(self, now: float, began: float, concurrent: float = 0.0) -> None:
        """Refit the outstanding work and release it, keeping late samples useful."""
        files = {}
        for key, file in self.pending.items():
            numbers = self.samples[key]
            observations = [row for n in numbers if (row := self.seconds.get(n))]
            guess = self.guesses[key]
            # Ignore two startup outliers per process, but still detect a
            # minority of expensive cases spread across the file.
            busy = sum(
                statistics.fmean(sorted(row)[:-2] or row) > GUESS_SECONDS
                for row in observations
            )
            estimate = guess
            if busy > len(numbers) / 2:
                # Count only observed cases. Take the median across processes
                # to limit the influence of a straggler.
                observed = statistics.median(map(statistics.fmean, observations))
                estimate = max(guess, observed)
                cold = self.unknown[key]
                tests = [(nid, estimate if nid in cold else s) for nid, s in file.tests]
                file = _File(file.selection, tests, file.start, MIN_SHARD_SECONDS)
            log.debug(
                "sample %s: %d/%d processes reported, using %.3f s/test (was %.3f s)",
                file.selection.name,
                len(observations),
                len(numbers),
                estimate,
                guess,
            )
            files[key] = file

        def pack(cap: int | None) -> list[Shard | _Split]:
            slots = cap * self.procs if cap else None
            return _pack_by_env("pool", files, slots)

        work = sum(file.body for file in files.values())
        tail, cap = _auto_plan(pack, work, 0.0, self.procs, self.rate, concurrent)
        self.shards[self.sent :] = tail
        batch = tail
        # Let a late sample revise the second half while the first starts up.
        total = sum(map(len, self.samples.values()))
        if (
            not self.staged
            and len(self.finished) < total
            and now - began < self.timeout
            and len(tail) >= 2 * self.procs
            and self.seconds
        ):
            self.staged = True
            self.deadline = now + SAMPLE_SECONDS
            batch = tail[: len(tail) // 2]
            pending = {}
            for key, original in self.pending.items():
                # Less what the batch sends of the selection
                mine = [shard for shard in batch if key in shard.selections]
                sent = {nid for shard in mine for nid in shard.nodeids()}
                left = [(nid, s) for nid, s in original.tests if nid not in sent]
                if left:
                    asked, start = original.selection, original.start
                    pending[key] = _File(asked, left, start, MIN_SHARD_SECONDS)
            self.pending = pending
        else:
            self.pending = {}
        self.sent += len(batch)
        log.debug(
            "after sampling, sending %s in %s on up to %s",
            count(sum(s.size for s in batch), "test"),
            count(len(batch), "shard"),
            count(containers_needed(batch, cap, self.procs), "container"),
        )


def plan(
    results: Sequence[CollectionResult],
    resources: Resources,
    procs: int,
    cap: int | None,
    timings: RunTimes,
    *,
    auto: bool,
    rate: Decimal,
    extra_shards: Sequence[Shard] = (),
    sampling: Sampling | None = None,
    narrowed: bool = False,
) -> tuple[list[Shard], int | None]:
    """Plan single-process shards across the concurrent and solo pools
    using Modal timings and each file's measured collection time. Each result is
    of a selection: its listing's tests, or the tests that run as named. The cap
    is the caller's (None is unbounded) unless auto, which sizes the fleet here."""
    listed = [r for r in results if r.ids and r.status != "direct"]
    direct = [r for r in results if r.status == "direct"]
    if not listed and not direct:
        return sorted(extra_shards, key=lambda s: -s.seconds), cap
    if listed:
        at_once(resources)
    cold: dict[int, list[str]] = {}
    chosen = [*listed, *direct]
    estimates = timed(chosen, timings, cold if sampling else None, narrowed)
    pool, solo = _split_files(listed, estimates)
    pool_work = sum(file.body for file in pool.values())
    solo_work = sum(s for r in direct for _, s in estimates[r.selection.id])
    solo_work += sum(file.body for file in solo.values())
    est_pool_n = max(len(pool), math.ceil(pool_work / MIN_SHARD_SECONDS))
    est_solo_n = max(
        len(solo) + len(direct), math.ceil(solo_work / SOLO_MIN_SHARD_SECONDS)
    )
    pool_need = math.ceil(est_pool_n / procs)

    def pack(cap: int | None) -> list[Shard | _Split]:
        pool_cap = solo_cap = cap
        if cap is not None and procs > 1:
            # Split total cap proportionally across pool and solo using estimated work
            # before sharding so neither pool over-splits for containers it won't get
            if pool_need + est_solo_n <= cap:
                # Cap does not bind: give each pool all spare headroom up to cap so
                # rough pre-sharding estimates never pinch natural 1-wave splits
                pool_cap = max(1, cap - est_solo_n) if est_pool_n else 0
                solo_cap = max(1, cap - pool_need) if est_solo_n else 0
            else:
                pool_cap, solo_cap = split_cap(
                    est_pool_n, est_solo_n, pool_work, solo_work, cap, procs
                )
        pool_slots = None if pool_cap is None else max(pool_cap, 1) * procs
        solo_slots = None if solo_cap is None else max(solo_cap, 1)
        return [
            *_pack_by_env("pool", pool, pool_slots),
            *_pack_by_env("solo", solo, solo_slots),
            *_pack_direct(direct, estimates, solo_slots),
            *extra_shards,
        ]

    if not auto:
        return _expand(pack(cap)), cap
    shards, cap = _auto_plan(pack, pool_work, solo_work, procs, rate)
    if sampling:
        sampling.prepare(shards, pool, cold)
    return shards, cap


def _auto_plan(
    pack: Callable[[int | None], list[Shard | _Split]],
    pool_work: float,
    solo_work: float,
    procs: int,
    rate: Decimal,
    concurrent: float = 0.0,
) -> tuple[list[Shard], int | None]:
    """Choose the cheapest one-wave plan within the estimated time budget."""
    cap = None
    chosen = pack(None)
    best = _expand(chosen)
    width = containers_needed(best, None, procs)
    price = priced(best, rate, procs)
    seconds = wall_seconds(best, None, procs)
    # More parallelism can't help if an already dispatched shard finishes later.
    deadline = max(concurrent, seconds + seconds * MAX_SLOWDOWN_PERCENT / 100)
    # Minimum containers to finish by the deadline even without startup.
    # wall_seconds rounds to the nearest second.
    minimum = math.ceil(pool_work / (procs * (deadline + 0.5)))
    minimum += math.ceil(solo_work / (deadline + 0.5))
    score = price, seconds, width
    for target in range(1, width):
        layout = pack(target)
        # Packing splits the target by work. Short isolated tests can require
        # more containers than their share, so size one wave from the layout.
        need = containers_needed(layout, None, procs)
        if need < minimum or need >= width:
            continue
        # Price the file splits before packing individual tests. Recheck close
        # calls since splitting changes the order of floating-point additions.
        estimate = priced(layout, rate, procs)
        if estimate > score[0] and not math.isclose(estimate, score[0]):
            continue
        candidate = _expand(layout)
        wall = wall_seconds(candidate, None, procs)
        if wall > deadline:
            continue
        cost = priced(candidate, rate, procs)
        if cost < price and (cost, wall, need) < score:
            chosen = layout
            best, cap, score = candidate, need, (cost, wall, need)
    # Give the longest pooled file any spare slots on the last container
    # if each process can still amortize startup.
    idle = -sum(s.pool == "pool" for s in best) % procs
    if idle and best[0].pool == "pool":
        for i, item in enumerate(chosen):
            if (
                not isinstance(item, _Split)
                or item.pool != "pool"
                or item.file.selection.id not in best[0].selections
            ):
                continue
            file = item.file
            limit = int(file.work_shards(START_OVERHEAD_RATIO * file.start))
            if limit <= item.parts:
                break
            chosen[i] = item._replace(parts=min(item.parts + idle, limit))
            candidate = _expand(chosen)
            wall = wall_seconds(candidate, None, procs)
            cost = priced(candidate, rate, procs)
            if wall < score[1] and cost < score[0]:
                best, cap = candidate, score[2]
                score = cost, wall, cap
            break
    if cap is not None:
        log.debug(
            "automatic cap %d (from %d containers, %d to %d s, $%.3f to $%.3f)",
            cap,
            width,
            seconds,
            score[1],
            price,
            score[0],
        )
    elif width > 1:
        log.debug("keeping uncapped plan at %d containers", width)
    return best, cap


def _set_max_containers(instance: Any, limit: int) -> None:
    autoscaler = getattr(instance.run, "autoscaler", None)
    if autoscaler is not None:
        autoscaler.update(max_containers=limit)
    else:
        instance.update_autoscaler(max_containers=limit)


def backend_lists(
    shard: progress.Planned, backends: Backends
) -> dict[str, dict[str, list[str]]]:
    """For each file of a shard that listings found the tests of on each backend
    that run_test.py runs it on: the shard's tests that each backend's listing has,
    which may be none. And an empty entry for each other file that a listing
    found: it has no backends. Tests that run as named are in no listing."""
    lists = {}
    for file, ids in shard.tests.items() if shard.collected else ():
        found = backends.get((file, shard.env), {})
        lists[file] = {
            name: [nid for nid in ids if nid in has] for name, has in found.items()
        }
    return lists


def run(
    fleet: Fleet,
    told: dict[str, Any],
    state: progress.Running,
    sampling: Sampling | None = None,
    backends: Backends | None = None,
) -> Iterator[worker.Ran | Exception]:
    """Dispatch shards across their Modal pools and yield results as they arrive.
    backends has what each backend's listing found, of the files that have them."""
    backends = backends or {}
    with modal.Queue.ephemeral() as said:

        def group_calls(
            first: int, end: int
        ) -> dict[tuple[str, Env], list[tuple[Any, ...]]]:
            sent = state.shards[first:end]
            groups = dispatch_groups(sent, fleet.pool is not fleet.collector)
            rest = [(said.object_id, backend_lists(shard, backends)) for shard in sent]
            return {
                group: [(first + n + 1, sent[n].tests, *rest[n]) for n in places]
                for group, places in groups.items()
            }

        pilots = sum(map(len, sampling.samples.values())) if sampling else 0
        if sampling:
            state.released = sampling.sent
        grouped = group_calls(pilots, sampling.sent if sampling else len(state.shards))
        instances: dict[str, Any] = {}
        if pilots or any(pool == "pool" for pool, _ in grouped):
            instances["pool"] = fleet.pool()
        if any(pool == "solo" for pool, _ in grouped):
            instances["solo"] = fleet.collector()
        cap = state.max_containers
        if cap is not None:
            # An automatic cap is only known after the fleet has collected.
            caps: tuple[int | None, ...] = (cap,)
            if len(instances) == 2:
                caps = shard_caps(state.shards, cap, state.procs)
            for instance, share in zip(instances.values(), caps):
                if share and share != fleet.cap:
                    _set_max_containers(instance, share)

        # Modal is asked of each class with shards and, until it has no container, of
        # the class that collected if it has none: it bills while it scales down
        classes = {"pool": fleet.pool, "solo": fleet.collector}
        asked = {classes[kind]: instance.run for kind, instance in instances.items()}
        spare = fleet.collected if fleet.collected not in asked else None
        if spare is not None:
            asked[spare] = spare().collect
        # Each class's shards, by the group they went out in: those that are not back
        # by name, and those Modal lost without saying which
        out: dict[Any, list[tuple[set[int], list[Exception]]]] = {c: [] for c in asked}

        def heard(tell: progress.Tell) -> None:
            for word in said.get_many(QUEUE_ITEMS, block=False):
                state.report(*word[:5])
                if len(word) == 6:
                    done.put((word[0], word[5]))

        def counted(cls: Any, tell: progress.Tell) -> None:
            """Modal says how many containers a class has, at that moment. They are
            seen at shards while one that has started is surely out: more of a group
            have started and are not back than Modal has lost of it."""
            if cls in asked:
                total = asked[cls].get_current_stats().num_total_runners
                at, started = time.monotonic(), state.started.keys()
                sure = (len(ids & started) - len(lost) for ids, lost in out[cls])
                tell(total, "running", cls, max(sure, default=0) > 0, at)
                if cls is spare and not total:
                    del asked[cls]  # nothing is sent to it again

        def results(
            pool: str,
            env: Env,
            calls: list[tuple[Any, ...]],
            sample: bool = False,
        ) -> Iterator[Any]:
            """A group's shards, as they come back."""
            kwargs = dict(told)
            if pool == "pool" and state.procs > 1:
                kwargs["slots"] = state.procs
            if env:
                kwargs["env"] = dict(env)
            if sample:
                kwargs["sample"] = True
            options = {"kwargs": kwargs, "return_exceptions": True}
            method = instances[pool].run
            ids, lost = {call[0] for call in calls}, list[Exception]()
            if not state.meter.sent("running", classes[pool]):
                return  # after the run's last reading no shard goes out
            out[classes[pool]].append((ids, lost))
            try:
                for item in method.starmap(calls, order_outputs=False, **options):
                    if isinstance(item, Exception):
                        lost.append(item)
                    else:  # back, before the run has it
                        ids.discard(item["shard"])
                    yield item
            except Exception as error:  # the rest of the group is lost
                ids.clear()
                yield error
            finally:  # as it is when Ctrl-C, or the run's end, leaves the stream
                ids.clear()

        done: stdlib_queue.Queue[
            worker.Ran | BaseException | tuple[int, list[float]] | None
        ] = stdlib_queue.Queue()
        asks = [functools.partial(counted, cls) for cls in asked]
        with progress.shown(state, heard, *asks):
            # Under cap == 1 with both pools, one after the other
            serial = cap == 1 and len(instances) == 2
            if not sampling and (len(grouped) == 1 or serial):
                for group, calls in grouped.items():
                    for item in results(*group, calls):
                        state.back.append(item)
                        yield item
                return

            def pump(items: Iterator[Any]) -> None:
                try:
                    for item in items:
                        done.put(item)
                except BaseException as error:
                    done.put(error)
                finally:
                    done.put(None)

            threads = []
            remaining = 0

            def submit(items: Iterator[Any]) -> None:
                nonlocal remaining
                thread = threading.Thread(target=pump, args=(items,), daemon=True)
                threads.append(thread)
                remaining += 1
                thread.start()

            for group, calls in group_calls(0, pilots).items():
                submit(results(*group, calls, sample=True))
            for group, calls in grouped.items():
                submit(results(*group, calls))
            pilot_start = None
            while remaining or (sampling and sampling.pending):
                waiting = sampling and sampling.pending
                now = time.monotonic()
                if waiting and pilot_start is None:
                    # Exclude queueing time when a worker reports starting.
                    pilot_start = next(
                        (f.since for n, f in state.started.items() if n <= pilots),
                        None,
                    )
                began = state.began if pilot_start is None else pilot_start
                if (
                    sampling
                    and waiting
                    and (not remaining or sampling.ready(now, began))
                ):
                    first = sampling.sent
                    back = state.returned()
                    active = state.started
                    concurrent = max(
                        (
                            state.shards[n - 1].seconds
                            - (now - active[n].since if n in active else 0)
                            for n in range(pilots + 1, first + 1)
                            if n not in back
                        ),
                        default=0.0,
                    )
                    sampling.advance(now, began, concurrent)
                    state.resize()
                    state.released = sampling.sent
                    for group, calls in group_calls(first, sampling.sent).items():
                        submit(results(*group, calls))
                    continue
                try:
                    item = done.get(timeout=1 if waiting else None)
                except stdlib_queue.Empty:
                    continue
                if item is None:
                    remaining -= 1
                    continue
                if isinstance(item, tuple):
                    number, elapsed = item
                    if sampling and elapsed and number not in sampling.finished:
                        sampling.seconds[number] = elapsed
                    continue
                if isinstance(item, BaseException) and not isinstance(item, Exception):
                    raise item
                if (
                    sampling
                    and not isinstance(item, Exception)
                    and item["shard"] <= pilots
                ):
                    number = item["shard"]
                    sampling.finished.add(number)
                    # Only of a pilot whose every launch went well, one that
                    # missed its target aside: what it said as it ran was provisional
                    ends = [(how["end"], how["code"]) for how in item["launches"]]
                    well = all(end == "missed" or code == 0 for end, code in ends)
                    samples = item.get("sample_seconds", []) if well else []
                    sampling.seconds[number] = samples
                state.back.append(item)
                yield item
            for thread in threads:
                thread.join()


class _Attempt(NamedTuple):
    start: int
    rerun: int
    outcome: str
    summary: str
    report: str
    elapsed: int  # milliseconds, or 0 without a usable duration


# The runs of a test in one process, in order, with whether its note says that it
# ran no test twice, so that a later run in it retries an earlier one
_Process = tuple[list[_Attempt], bool]


def _rank(outcome: str) -> int:
    """Where an outcome that is fine stands among them: the lower, the more it says."""
    return BEST.index(outcome) if outcome in BEST else len(BEST)


def _settled(commands: Sequence[Sequence[_Process]]) -> tuple[str, str]:
    """What the runs of a test come to, with what its last failing run said: on one
    backend, in a file that has them. The runs are by the process that wrote
    them, each with whether its note says that it ran no test twice, and the
    processes by the command that they are attempts of: a process, and after
    it those that are shown to retry it, see outcomes. Only a retry that is
    shown to be one undoes a failure: a run numbered above 0, in a process
    that says it ran no test twice, and a later process of the same command.
    One that was skipped undoes nothing. A failure in a process that does not
    say so has runs of its own, as copies of a test are, or left no note: no
    later run undoes it, in that process or in another. A failure that a pass
    undid is flaky, a last failure stands, and of the commands the worst
    counts."""
    state, fine, undid = "not_run", "", False
    failed: str | None = None
    kept: str | None = None  # the outcome of a failure that no run undoes
    for processes in commands:
        own, said = "not_run", ""  # what the attempts of this command come to
        for attempts, numbered in processes:
            fails = [place for place, a in enumerate(attempts) if a.outcome in FAILED]
            after = attempts[fails[-1] + 1 :] if fails else attempts
            retried = any(a.rerun > 0 and a.outcome != "skipped" for a in after)
            if fails:
                failed = attempts[fails[-1]].summary
                kept = kept if numbered else attempts[fails[-1]].outcome
            if fails and not retried:
                own = attempts[fails[-1]].outcome
                continue
            last = attempts[-1]
            if own in FAILED and last.outcome == "skipped":
                continue
            undid |= bool(fails) or own in FAILED
            if own in FAILED or _rank(last.outcome) <= _rank(own):
                own, said = last.outcome, last.summary
        if own in FAILED:
            state = own
        elif state not in FAILED and _rank(own) <= _rank(state):
            state, fine = own, said
    if kept is not None:
        return kept, failed or ""
    if undid and state == "passed":
        state = "flaky"
    return state, fine if failed is None else failed


def _worst(each: Sequence[tuple[str, str]]) -> tuple[str, str]:
    """Of the outcomes of a test on the backends that were to run it, the one that
    counts: a failure, else that it did not run on one, else that it was flaky,
    else the last of those that say most."""
    for states in (FAILED, ("not_run",), ("flaky",)):
        for found in each:
            if found[0] in states:
                return found
    ranked = [(_rank(state), -place) for place, (state, _) in enumerate(each)]
    return each[-min(ranked)[1]]


def _counted(group: Sequence[worker.Note]) -> int | None:
    """How many commands a file that runs each test in a process of its own had
    for its tests, by the notes of its processes on one backend in one launch:
    what its discovery session collected, the one process that was handed no
    test, where that says that it collected no test twice. None where the
    notes do not show that much: no such process, or more than one, as the
    ranks of an MPI turn and the pieces of a file leave them, or one that
    does not say how many it collected. Then no process of the group is known
    to retry another: see outcomes."""
    bare = [note for note in group if note.get("target") is None]
    if len(bare) != 1 or bare[0].get("repeats") is not False:
        return None
    count = bare[0].get("count")
    return count if type(count) is int else None


def outcomes(
    reports: Mapping[str, str],
    sent: list[str],
    durations: dict[str, int] | None = None,
    *,
    trial: "Trial | None" = None,
    notes: Sequence[worker.Note] = (),
    lists: Mapping[str, Mapping[str, list[str]]] | None = None,
    backends: Mapping[str, list[str] | None] | None = None,
    retried: Collection[str] = (),
    unread_logs: Collection[str] = (),
    lacks: Mapping[str, Mapping[str, Collection[str]]] | None = None,
    why: Mapping[str, str] | None = None,
    seen: set[str] | None = None,
    collected: bool = True,
    launches: Sequence[worker.Launch] = (),
) -> dict[str, tuple[str, str]]:
    """Each test sent to a shard, with its outcome and what its last failing run
    said, from torchci's reports and the notes of the shard's processes: see
    _settled, and not_run without a run. A report is one process's, and the one
    note that names it says which. A run counts as torchci writes it: one with
    an outcome that no run has, or with a field of another kind, raises
    ValueError, and its shard is unread: see execute. So does a line that a
    newline ends and that can't be read: only the last piece of a report,
    which none ends, may be torn as its process died, and is passed over.

    A process retries another only where that is shown, by how its launch runs
    the file: see worker.Launch. Where the launch runs each test in a process
    of its own, only common_utils runs a command again, once, as soon as it
    failed. There a process retries the one that started just before it, of
    its file, backend and launch, if both were handed the same test, the
    earlier one did not end its session with status 0, and is no such retry
    itself, and the file's log says that a command ran again, as retried has
    the files: and only where the notes show how many commands the file had,
    see _counted, and such pairs leave a process for each. Where they do not,
    as where a test was found twice, each process is a command of its own.
    That run_test.py started a process to run a test again counts
    for nothing there: a process gets that from your arguments too. Elsewhere
    only run_test.py runs a test again, the one that the process before ran
    last. There a process retries an earlier one of its file, backend and
    launch if its note says that run_test.py started it to run one test again,
    it had that test alone, and the last run in the earlier one's report is a
    failure of that test: an earlier one whose note does not say so, the
    first of run_test.py's, or one that is such a retry of the test itself.
    Nothing else is a retry: a process that was only handed a test again has a
    run of its own, whatever a log says or leaves unsaid.

    In a file that run_test.py runs once on each backend, a test has an outcome
    on each backend that was to run it, and the worst counts: not_run where a
    backend has no run of it. Those backends are the ones whose listing has the
    test, as lists says. Of a test that ran as named they are the file's turns,
    see worker.turns_of, with backends for those that were read: but for a
    backend that lacks the test, as the container concluded in lacks, and has
    no run of it. A run that is none of theirs counts if it failed. launches
    has how each launch ended: where run_test.py said more often that it
    executes the command of such a file than backends of it left a note, a
    turn never got to pytest, and the test did not run on one of the file's
    backends. More than one command is a turn for each backend, by
    run_test.py's own word: so that holds where no note names a backend too.

    Of tests that torchci gives one name, see worker.owners with collected, a
    run is the one's that the process which wrote its report had alone, as the
    notes say: else it is none's, and such a test without a run says why. why
    has what is known of a file whose tests have no run, by file. durations
    gets the milliseconds of each test that ran once, summed over its
    backends: one run on each, numbered 0, in a process whose note says that
    it ran no test twice and that its session ended, of a test that
    worker.reran does not have, with unread_logs for the files whose log could
    not be read, in a file whose turns all got to pytest and whose backends
    the container did not fail to read. seen gets the tests that have a run."""
    keys = worker.owners(sent, collected)
    rivals: dict[str, str | None] = {}  # one name that a run of each may be, too
    for owners in keys.values():
        for nodeid in owners if len(owners) > 1 else ():
            rivals.setdefault(nodeid, next((o for o in owners if o != nodeid), None))
    # The one test of each process that had one, by the name of its report
    alone: dict[str, set[str]] = {}
    for note in notes if rivals else ():
        report, first = worker.report_of(note), note.get("first")
        one = isinstance(first, str) and note.get("count") == 1
        if isinstance(report, str) and isinstance(first, str) and one:
            alone.setdefault(report, set()).add(first)
    # The process that wrote each report, by its place among the notes: they are
    # in the order that the processes started in
    claims = Counter(worker.report_of(note) for note in notes)
    reported = ((worker.report_of(note), place) for place, note in enumerate(notes))
    places = {key: place for key, place in reported if claims[key] == 1 and key}
    wrote = {key: notes[place] for key, place in places.items()}
    runs: dict[str, dict[str, list[_Attempt]]] = {}
    lasts: dict[str, tuple[str | None, str]] = {}  # each report's last run: whose, how
    for name, report in reports.items():
        lines = report.split("\n")  # splitlines also breaks inside strings
        for place, line in enumerate(lines):
            if not line:
                continue
            try:
                run = json.loads(line)
            except json.JSONDecodeError:
                # Torn as its process died: only what no newline ends can be
                if place < len(lines) - 1:
                    raise
                continue
            if run["type"] != "run":
                continue
            key = run.get("file"), run.get("suite"), run.get("case_name")
            start, end = run["started_at"], run.get("ended_at")
            outcome, said = run["outcome"], run["outcome_summary"]
            rerun = run["rerun_number"]
            texts = all(type(text) is str for text in (*key, outcome, said))
            whole = type(start) is int and type(rerun) is int
            if not (texts and whole and outcome in RECORDED):
                raise ValueError(f"no run as torchci writes one: {line[:200]}")
            if trial is not None:
                # Count even runs outside the shard's assigned IDs.
                trial.executions += 1
                trial.retried |= rerun != 0
            owners = keys.get(key, [])
            if len(owners) > 1:
                had = alone.get(name, set())
                owners = [nodeid for nodeid in owners if had == {nodeid}]
            lasts[name] = owners[0] if owners else None, outcome
            if owners:
                elapsed = 0
                if type(end) is int and end >= start:
                    elapsed = max(1, end - start)
                attempt = _Attempt(start, rerun, outcome, said, name, elapsed)
                runs.setdefault(owners[0], {}).setdefault(name, []).append(attempt)
    if seen is not None:
        seen.update(runs)
    again, unsure = worker.reran(notes, [*retried, *unread_logs], launches)
    # The process that each one is shown to retry, with the test: by their places
    singly = {
        (number, f"test/{name}.py")
        for number, how in enumerate(launches, 1)
        for name in how["subproc"]
    }
    marked = {f"test/{name}.py" for name in retried}
    retries: dict[int, tuple[int, str]] = {}
    groups: dict[tuple[Any, ...], list[int]] = {}  # by launch, file and backend
    for place, note in enumerate(notes):
        at = note.get("launch"), note.get("file"), note.get("backend")
        groups.setdefault(at, []).append(place)
    for (launch, file, _), group in groups.items():
        if (launch, file) in singly:
            linked: dict[int, tuple[int, str]] = {}
            for earlier, place in itertools.pairwise(group):
                last, target = notes[earlier], notes[place].get("target")
                failed, handed = last.get("status") != 0, last.get("target") == target
                if failed and handed and isinstance(target, str) and file in marked:
                    if earlier not in linked:
                        linked[place] = earlier, target
            # Only with room for them: each command that the discovery session
            # counted has a process, and what is left of the others can be retries
            counted = _counted([notes[place] for place in group])
            if counted is not None and len(linked) <= len(group) - 1 - counted:
                retries.update(linked)
            continue
        for at, place in enumerate(group):
            note = notes[place]
            first = note.get("first")
            rerun = note.get("retry") is True and note.get("count") == 1
            if not rerun or not isinstance(first, str):
                continue
            for other in reversed(group[:at]):
                ended = lasts.get(worker.report_of(notes[other]) or "", (None, ""))
                starts = notes[other].get("retry") is not True
                starts = starts or retries.get(other, (0, None))[1] == first
                if ended[0] == first and ended[1] in FAILED and starts:
                    retries[place] = other, first
                    break
    noted = worker.observed(notes)
    lacking = {
        file: {backend: set(names) for backend, names in by.items()}
        for file, by in (lacks or {}).items()
    }
    # The files with a turn that left no note, by launch and file: and of those,
    # the ones that run_test.py said more than one command for
    left: dict[tuple[Any, Any], set[Any]] = {}
    for note in notes:
        at = note.get("launch"), note.get("file")
        left.setdefault(at, set()).add(note.get("backend"))
    quiet, several = set(), set()
    for number, how in enumerate(launches, 1):
        for name, times_said in how["turns"].items():
            if times_said > len(left.get((number, f"test/{name}.py"), ())):
                quiet.add(f"test/{name}.py")
                several |= {f"test/{name}.py"} if times_said > 1 else set()
    listed = {
        f"test/{name}.py": {backend: set(ids) for backend, ids in by.items()}
        for name, by in (lists or {}).items()
        if by
    }
    known = {f"test/{name}.py": on for name, on in (backends or {}).items() if on}
    # The files whose times are not kept: with those whose backends were not read
    unsure |= {f"test/{name}.py" for name, on in (backends or {}).items() if on is None}
    verdicts = {}
    for nodeid in sent:
        file = nodeid.partition("::")[0]
        mine = runs.get(nodeid, {})
        other = rivals.get(nodeid)
        # The backends that were to run it: None, in a file that has none
        turns: list[str] | None = None
        if file in listed:
            turns = [backend for backend, has in listed[file].items() if nodeid in has]
        elif any(on := worker.turns_of({}, known.get(file), noted.get(file, ()))):
            ran = {(wrote.get(key) or {}).get("backend") for key in mine}
            lacked = {b for b in on if nodeid in lacking.get(file, {}).get(b, ())}
            turns = [b for b in on if b not in lacked - ran]
        firsts = [(min(a.start for a in tried), key) for key, tried in mine.items()]
        order = sorted((places.get(key, len(notes)), at, key) for at, key in firsts)
        # Its processes by turn, and then by command: a process is of the command
        # of the one that it retries for this test
        commands: dict[str | None, dict[Any, list[_Process]]] = {}
        for _, _, key in order:
            note = wrote.get(key) or {}
            head: Any = places.get(key, key)
            while retries.get(head, (0, None))[1] == nodeid:
                head = retries[head][0]
            turn = "" if turns is None else note.get("backend")
            turn = turn if turns is None or turn in turns else None
            process = sorted(mine[key]), note.get("repeats") is False
            commands.setdefault(turn, {}).setdefault(head, []).append(process)
        chains = {turn: list(by.values()) for turn, by in commands.items()}
        absent = (why or {}).get(file, "")
        silent = file in quiet and file not in listed
        unshown = f"{SILENT}: it did not run on one of the file's backends"
        if turns is None:
            state, said = _settled(chains.get("", []))
            said = absent or (SILENT if silent else "") if state == "not_run" else said
            if silent and file in several and state not in FAILED:
                state, said = "not_run", absent or unshown
        else:
            each = []
            for turn in turns:
                found = _settled(chains.get(turn, []))
                where = absent or f"it did not run on the backend {turn}"
                each.append(("not_run", where) if found[0] == "not_run" else found)
            stray = _settled(chains.get(None, []))
            each += [stray] if stray[0] in FAILED else []
            each += [("not_run", absent or unshown)] if silent else []
            state, said = _worst(each) if each else ("not_run", absent)
        if other and not mine:
            # On one line, whatever its name holds: a message is cut at a break
            said = f"torchci's records cannot tell it from {json.dumps(other)}"
        verdicts[nodeid] = state, said
        if durations is None or other or nodeid in again or file in unsure or silent:
            continue
        tried = sorted(a for _, _, key in order for a in mine[key])
        if not tried or len(tried) != (1 if turns is None else len(turns)):
            continue
        said_by = [wrote.get(a.report) for a in tried]
        if not all(n and n.get("repeats") is False and "status" in n for n in said_by):
            continue
        fine = ("passed", "skipped")
        if any(a.rerun or not a.elapsed or a.outcome not in fine for a in tried):
            continue
        if turns is not None:
            ran_on = sorted(str(note and note.get("backend")) for note in said_by)
            pairs = itertools.pairwise(tried)
            overlap = any(a.start + a.elapsed > b.start for a, b in pairs)
            if ran_on != sorted(turns) or overlap:
                continue
        total = sum(a.elapsed for a in tried)
        if total <= times.MAX_MS:
            durations[nodeid] = total
    return verdicts


def unrun(ran: worker.Ran, files: Collection[str]) -> dict[str, str]:
    """What is known of each of a shard's files whose tests have no run, by the
    file as node ids name it: it was ended as nothing moved, the shard was out of
    time, or a process of it ended before its pytest session did. The limit of
    a test and that of a shard are two."""
    stalled = {how["file"] for how in ran["launches"] if how["end"] == "stalled"}
    gave_up = any(how["end"] == "gave_up" for how in ran["launches"])
    early = {note.get("file") for note in ran["notes"] if "status" not in note}
    each, limit = map(worker._format_timeout, (ran["test_limit"], ran["limit"]))
    why = {}
    for name in files:
        file = f"test/{name}.py"
        if name in stalled:
            why[file] = f"its file was ended after {each} in which nothing moved"
        elif gave_up:
            why[file] = f"its shard was ended at its limit of {limit}"
        elif file in early:
            why[file] = "a process of its file ended before its tests were done"
    return why


def unexplained(
    file: str,
    how: worker.Launch,
    of: Sequence[worker.Note],
    reports: Mapping[str, str],
    states: Sequence[str],
    unseen: int,
    alone: bool = False,
) -> str | None:
    """Why the tests of a file do not explain in full that run_test.py said it
    failed in a launch: None if they do. of has the notes of the file's
    processes in that launch, states the outcomes of its tests in the shard,
    and unseen how many of them have no run. It takes all of this. run_test.py
    said no more than that it failed: a signal, or an exception of its own, is
    not a test's. The file does not run each test in a process of its own, as
    one does whose processes were handed a test beside one that was handed
    none, which lists them, and as alone says of one that the launch says so
    of, see worker.Launch: what such a process exits with is not told apart
    from outside. A test of it failed, and each has a run. Each of its
    processes ended its pytest session, and raised nothing after it. And each
    exit code that run_test.py logged for it can be read: a number in ASCII
    digits and no more, or that with a blank and a signal's name in brackets.
    It is 0, or a 1 that a session of its own answers for: one that ended 1
    and has a failed run. What a test prints into its log may read as one
    more: that can only leave more unexplained."""
    if said := how["failed"][file]:  # with no text, where its exception had none
        return f"run_test.py said more: {said.strip() or 'an exception without text'}"
    targets = {note.get("target") for note in of}
    if alone or (None in targets and len(targets) > 1):
        return "it runs each test in a process of its own, which can't be told apart"
    if not any(state in FAILED for state in states):
        return "no test of it failed"
    if unseen:
        return f"{unseen} of its tests have no run"
    if any("status" not in note for note in of):
        return "a process of it ended before its pytest session did"
    if raised := [kind for note in of for kind in note.get("raised", ())]:
        return f"a process of it raised {raised[0]} after its pytest session"
    answers = 0  # the sessions that ended 1, with a failed run
    for note in of:
        lines = reports.get(worker.report_of(note) or "", "").split("\n")
        bad = False
        for line in lines if note.get("status") == 1 else ():
            with contextlib.suppress(ValueError, AttributeError):
                bad |= json.loads(line).get("outcome") in FAILED
        answers += bad
    for logged in how["exits"].get(file, ()):
        read = EXITED.fullmatch(logged)
        if not read:
            return f"an exit code that was logged for it can't be read: {logged[:40]!r}"
        if read[1] not in ("0", "1") or read[2]:
            return f"a process of it exited with {logged}"
        answers -= read[1] == "1"
    if answers < 0:
        return "a process of it exited with 1, and no session of its own failed a test"
    return None


def shard_errors(
    ran: worker.Ran,
    shard: progress.Planned,
    found: Mapping[str, tuple[str, str]],
    seen: Collection[str],
    output: str,
) -> list[dict[str, Any]]:
    """What went wrong in a shard beside what its tests say, for the run's
    document. A launch of run_test.py that did not exit 0 fails the run, through
    a test that failed or through one of these: a launch that the shard's limit
    ended; one that ramjet ended as nothing moved, unless both hold: the record
    read back for the run that was in flight is a failure or ramjet's timeout,
    and the test is named and its outcome in the shard is that it failed or
    timed out. A record of it that a later run undid excuses nothing, nor does
    the failure of another run of a test that is recorded as passed; one that
    exited with anything but 0 or 1, or with 1 and no file that failed; and
    each file that run_test.py said failed, in whatever launch, unless its
    tests explain that in full: see unexplained, with the launch's word on the
    files that run each test in a process of its own. A launch that only
    missed its target is none: the one after it stands in its place. found has
    the shard's outcomes, and seen the tests that have a run."""
    each, limit = map(worker._format_timeout, (ran["test_limit"], ran["limit"]))
    errors = []
    for number, how in enumerate(ran["launches"], 1):
        end, code = how["end"], how["code"]
        about: list[tuple[str, str | None, str]] = []
        failed = found.get(how["test"] or "", ("",))[0] in FAILED
        if end == "gave_up":
            about.append((end, None, f"ended at the shard's limit of {limit}"))
        elif end == "stalled" and not (how["recorded"] in FAILED and failed):
            where = how["test"] or how["file"] or "run_test.py, before a file ran"
            wrote = how["recorded"]
            has = f", which is recorded as {wrote}" if wrote else ""
            word = f"nothing moved for {each} in {where}{has}"
            about.append((end, how["file"], word))
        elif end == "exited" and code not in (0, 1):
            about.append((end, None, f"run_test.py exited with {code}"))
        elif end == "exited" and code == 1 and not how["failed"]:
            about.append((end, None, "run_test.py exited with 1, and named no file"))
        for file in how["failed"] if end != "missed" else ():
            at = number, f"test/{file}.py"
            of = [n for n in ran["notes"] if (n.get("launch"), n.get("file")) == at]
            ids = [nodeid for nodeid in shard.tests.get(file, ()) if nodeid in found]
            states = [found[nodeid][0] for nodeid in ids]
            unseen = sum(nodeid not in seen for nodeid in ids)
            more = states, unseen, file in how["subproc"]
            if why := unexplained(file, how, of, ran["reports"], *more):
                about.append(("failed_file", file, f"{file} failed, and {why}"))
        for reason, file, message in about:
            error = {"shard": ran["shard"], "reason": reason, "exit_code": code}
            errors.append({**error, "file": file, "message": message, "log": output})
    return errors


def beyond(used: dict[int, float], asked: float, unit: str, option: str) -> None:
    """Warn of the shards that used more than a container asks for, which Modal
    bills, and gives only while the machine has it to spare."""
    over = {number: most for number, most in used.items() if most > asked}
    if over:
        shards, worst = count(len(over), "shard"), max(over, key=over.__getitem__)
        log.warning("%s used more than a container's %g %s", shards, asked, unit)
        most = worst, over[worst], unit.partition(" ")[0], option
        log.warning("shard %d the most, %.1f %s: see %s", *most, extra=CONTINUED)


def tallied(
    verdicts: dict[str, tuple[str, str]], logs: dict[str, str | None]
) -> dict[str, Any]:
    """How a run's tests ended, for its document: how many in each state, each that
    fails the run with the first line of what its last failing run said and the
    file that has its shard's output, and those that were flaky. logs has the
    tests that count, in the shards' order, each with that file: None for a shard
    that didn't come back."""
    states = {nodeid: verdicts[nodeid][0] for nodeid in logs}
    counts = Counter(states.values())
    failures = [
        {
            "nodeid": nodeid,
            "outcome": state,
            "message": verdicts[nodeid][1].partition("\n")[0],
            "log": logs[nodeid],
        }
        for nodeid, state in states.items()
        if state in FAILED or state == "not_run"
    ]
    return {
        "outcomes": {state: counts[state] for state in (*FINE, *FAILED, "not_run")},
        "failures": failures,
        "flaky": [nodeid for nodeid, state in states.items() if state == "flaky"],
    }


def print_result(
    meter: progress.Meter, code: int, tests: int, rest: dict[str, Any]
) -> None:
    """Write what a run of test comes to on stdout, as one JSON document: its exit
    code, how many tests it has, the seconds it took and the dollars it has billed
    so far, then the rest. The dollars are null where a worker class was not seen
    at its work, and partial where cost_incomplete says so. This ends the meter."""
    now, bill = time.monotonic(), meter.end()
    head = {"exit_code": code, "tests": tests, "seconds": round(now - meter.began)}
    cost = {
        "cost_usd": float(round(bill.dollars, 2)) if bill.known else None,
        "cost_incomplete": bill.uncovered > 0,
        "build_cost_usd": float(round(meter.built, 2)),
    }
    print(json.dumps({**head, **cost, **rest}, indent=2), flush=True)


def execute(
    workers: Fleet,
    shards: list[Shard],
    told: dict[str, Any],
    directory: Path,
    meter: progress.Meter,
    resources: Resources,
    gaps: Mapping[str, list[dict[str, str]]],
    max_containers: int | None = None,
    procs: int = 1,
    timings: RunTimes | None = None,
    sampling: Sampling | None = None,
    trial: "Trial | None" = None,
    unsent: Mapping[str, str] | None = None,
    backends: Backends | None = None,
) -> int:
    """Run the shards, logging each failure as its shard finishes, with every shard's
    output, reports and notes kept in the directory. Write the run's document to
    stdout, which has each test that failed or didn't run, what went wrong in a
    shard beside its tests, see shard_errors, and what the listings left out,
    gaps, and return the exit code: 1 if there is one of these, or something
    under the gaps' not_collected. What a shard left is kept and read under a
    guard, its reports and notes as UTF-8: where either raises, that is the
    shard's error, each test that the plan has for it did not run, none of its
    files keeps a time for the run, the other shards' results stand, and the
    document follows all the same. A name that the processes of
    its shard say no test has is no test: it is not_collected too. unsent has
    the tests that are in no shard, with why: they did not run. backends is for
    run."""
    (directory / "reports").mkdir(parents=True)
    state = progress.Running(meter, shards, max_containers=max_containers, procs=procs)
    containers: set[str] = set()
    cores: dict[int, float] = {}  # per-shard CPU cores used, by shard number
    memory: dict[int, float] = {}  # peak container RAM in GiB
    gpu_memory: dict[int, float] = {}  # peak container GPU memory in GiB
    verdicts: dict[str, tuple[str, str]] = {}
    absent: dict[int, list[str]] = {}  # by shard, the names sent that no test has
    # By shard, its output where that was kept in full: the disk is not asked
    outputs: dict[int, str] = {}
    errors: list[dict[str, Any]] = []  # see shard_errors
    unlisted = False  # whether a shard ran without CI's list of disabled tests
    lost = False  # whether Modal failed to return a shard, or to say none was left
    stopped: KeyboardInterrupt | None = None
    try:
        for ran in run(workers, told, state, sampling, backends):
            if isinstance(ran, Exception):  # which doesn't say whose shard it was
                log.error("Modal lost a shard: %r", ran)
                lost = True
                continue
            number = ran["shard"]
            if not ran.get("disabled_list", True) and not unlisted:
                unlisted = True
                log.warning("tests that CI has disabled may have run: no list of them")
            ends = ", ".join(f"{how['end']} {how['code']}" for how in ran["launches"])
            ended = number, ran["seconds"], ran["container"], ends
            log.debug("shard %d took %.0f s on container %s: %s", *ended)
            cores[number], memory[number] = ran["cores"], ran["memory"] / 1024
            if ran["gpu_memory"]:
                gpu_memory[number] = ran["gpu_memory"] / 1024
            used = number, ran["cores"], ran["memory"], ran["gpu_memory"]
            log.debug("shard %d used %.1f cores, %d MiB, and %d MiB of a GPU", *used)
            containers.add(ran["container"])
            # Whose answer it is, by the plan alone: the guard needs no more of it
            shard = shards[number - 1]
            output = directory / f"shard-{number}.log"
            durations: dict[str, int] = {}
            seen: set[str] = set()
            try:
                raw_output = gzip.decompress(ran["output"])
                output.write_bytes(raw_output)
                outputs[number] = str(output)
                for name, report in ran["reports"].items():
                    kept = directory / "reports" / name.rpartition("/")[2]
                    kept.write_text(report, encoding="utf-8")
                if ran["notes"]:
                    lines = "".join(json.dumps(note) + "\n" for note in ran["notes"])
                    noted = directory / f"shard-{number}.notes.jsonl"
                    noted.write_text(lines, encoding="utf-8")
                # A record under torchci's name for a name that no test has is
                # another test's: such a name is left out of the tests that records
                # are read for
                gone = set(ran["missing"])
                sent = [nodeid for nodeid in shard.nodeids() if nodeid not in gone]
                retried, unread = ran.get("retried", ()), ran.get("unread_logs", ())
                found = outcomes(
                    ran["reports"],
                    sent,
                    durations,
                    trial=trial,
                    notes=ran["notes"],
                    lists=backend_lists(shard, backends or {}),
                    backends=ran.get("backends"),
                    retried=retried,
                    unread_logs=unread,
                    lacks=ran.get("lacks"),
                    why=unrun(ran, shard.tests),
                    seen=seen,
                    collected=shard.collected,
                    launches=ran["launches"],
                )
                for nodeid in ran.get("unconfirmed", ()):
                    if found[nodeid][0] == "not_run":
                        found[nodeid] = "not_run", UNCONFIRMED
                wrong = shard_errors(ran, shard, found, seen, str(output))
                signs = [*retried, *unread]
                _, unsure = worker.reran(ran["notes"], signs, ran["launches"])
            except Exception as error:  # in what the shard left: its tests did not run
                ring = None if state.failed else RING
                said = f"what the shard left could not be read: {error!r}"
                back = outputs.get(number)
                where = f", see {back}" if back else ""
                log.error("shard %d: %s%s", number, said, where, extra=ring)
                about = {"shard": number, "reason": "unread", "exit_code": None}
                about |= {"file": None, "message": said, "log": back}
                errors.append(about)
                state.failed += 1
                verdicts.update(dict.fromkeys(shard.nodeids(), ("not_run", said)))
                if timings:
                    timings.record(shard, {}, {}, shard.tests)
                continue
            for nodeid in ran["missing"]:
                ring = None if state.failed else RING
                log.error("missing: %s", nodeid, extra=ring)
                log.error("  %s", MISSING[shard.collected])
                state.failed += 1
            for nodeid, (outcome, said) in found.items():
                if outcome in FAILED:
                    # The run's first failure rings the bell: you may be elsewhere
                    ring = None if state.failed else RING
                    log.error("failed: %s", nodeid, extra=ring)
                    log.error("  %s", said.partition("\n")[0])
                    state.failed += 1
                elif outcome == "flaky":
                    log.warning("flaky: %s", nodeid)
            missing = sum(outcome == "not_run" for outcome, _ in found.values())
            if timings:
                aside = [name for name in shard.tests if f"test/{name}.py" in unsure]
                timings.record(shard, durations, found, aside)
            if missing:
                unran = number, count(missing, "test"), output
                log.error("shard %d: %s didn't run, see %s", *unran)
                for line in raw_output.decode(errors="replace").splitlines():
                    if (idx := line.find("ERROR: not found:")) >= 0:
                        log.error("  %s", line[idx:])
                state.failed += missing
            for error in wrong:
                ring = None if state.failed else RING
                said = number, error["message"], output
                log.error("shard %d: %s, see %s", *said, extra=ring)
                state.failed += 1
            absent[number] = ran["missing"]
            errors += wrong
            verdicts.update(found)  # last: a shard counts once all of this is done
    except KeyboardInterrupt as stop:  # the summary of the shards that count follows
        stopped = stop
    logs: dict[str, str | None] = {}  # each test that counts: its shard's output
    lacking: list[dict[str, str]] = []  # what joins the gaps' not_collected
    for number, shard in enumerate(shards, 1):
        back = outputs.get(number)
        gone = set(absent.get(number, ()))
        why = MISSING[shard.collected]
        for nodeid in shard.nodeids():
            if nodeid in gone:
                gap = {"target": nodeid, "status": "missing", "reason": why}
                lacking.append({**gap, "diagnostic": ""})
            elif not stopped or nodeid in verdicts:  # else its shard was still to come
                verdicts.setdefault(nodeid, ("not_run", LOST))
                logs[nodeid] = back
    counted = len(verdicts) + len(lacking)
    for nodeid, why in (unsent or {}).items():  # in no shard, so without output
        verdicts[nodeid], logs[nodeid] = ("not_run", why), None
    result = tallied(verdicts, logs)
    result["shard_errors"] = sorted(errors, key=lambda error: error["shard"])
    not_collected = [*gaps["not_collected"], *lacking]
    failed = result["failures"] or errors or not_collected or lost
    code = INTERRUPTED if stopped else 1 if failed else 0
    places = {**gaps, "not_collected": not_collected}
    places |= {"logs": str(directory), "modal": workers.address}
    used = containers | set(state.containers)
    # Before the summary, which is the last a run writes, wherever stdout goes
    if trial is None:
        print_result(meter, code, len(verdicts), {**result, **places})
    elif not stopped:
        pilots = sum(map(len, sampling.samples.values())) if sampling else 0
        sampled = sum(shard.size for shard in shards[:pilots])
        trial.finish(
            state, verdicts, {**result, **places, "containers": len(used)}, sampled
        )
    if stopped:
        total = sum(shard.size for shard in shards)
        left = f"{total - counted:,}", count(total, "test")
        log.warning("stopped by Ctrl-C: %s of %s did not run", *left)
    beyond(cores, resources.cpu, "cores", "--cpu")
    beyond(memory, resources.memory / 1024, "GiB of memory", "--memory")
    if resources.gpu is not None and gpu_memory:
        gpu_gib = GPUS[gpu_name(resources.gpu)].memory_gib
        beyond(
            gpu_memory,
            round(gpu_gib * GPU_MEMORY_WARN_RATIO, 1),
            "GiB of GPU memory",
            "--cpu",
        )
    now = time.monotonic()
    log.debug("on %s: %s", meter.named(len(used)), meter.where())
    tests, took = count(len(verdicts), "test"), progress.span(now - meter.began)
    # A stress trial's bill is made as the trial ends, not here
    price = (magenta(meter.read(now).words()), dim("for")) if trial is None else ()
    words = *price, bold(tests), dim("in"), took
    level = logging.INFO if code or result["flaky"] else detail_level.get()
    ring = RING if not stopped and level == logging.INFO else None
    log.log(level, "%s%s", " ".join(words), dim(":") if verdicts else "", extra=ring)
    tally = Counter(outcome for outcome, _ in verdicts.values())
    counts = {o: f"{n:,} {o.replace('_', ' ')}" for o, n in tally.items()}
    # Under it the states that need no look, then in red those that fail the run
    fine = [counts[o] for o in FINE if o in counts]
    bad = [red(counts[o].upper()) for o in (*FAILED, "not_run") if o in counts]
    if errors:
        bad.append(red(count(len(errors), "shard error").upper()))
    for states in filter(None, (fine, bad)):
        log.log(level, "%s", dim(" • ").join(states), extra=CONTINUED)
    for name, where in (("Logs", directory), ("Modal", workers.address)):
        log.log(level, "%s", dim(str(where)), extra={**CONTINUED, "margin": name})
    if stopped:
        raise stopped
    return code


def _print_list(
    meter: progress.Meter,
    code: int,
    shards: list[Shard],
    gaps: Mapping[str, list[dict[str, str]]],
    unsent: Mapping[str, str],
    address: str | None,
    estimate: dict[str, Any],
) -> None:
    listed = [
        {
            "seconds": round(shard.seconds),
            "pool": shard.pool,
            "collected": shard.collected,
            "tests": shard.nodeids(),
        }
        for shard in shards
    ]
    estimate["cost_usd"] = float(round(estimate["cost_usd"], 2))
    not_run = [{"nodeid": nodeid, "reason": why} for nodeid, why in unsent.items()]
    places = {**gaps, "not_run": not_run, "modal": address}
    total = sum(shard.size for shard in shards)
    print_result(meter, code, total, {"estimate": estimate, "shards": listed, **places})


def run_tests(
    image: lineage.Build,
    commit: str,
    resources: Resources,
    asked: Sequence[Asked],
    pytest_args: list[str],
    ramjet_dir: Path,
    environ: Mapping[str, str],
    listing: bool,
    rate: Decimal,
    built: Decimal,
    *,
    build_key: str,
    max_containers: int | None = None,
    no_periodic: bool = False,
    trial: "Trial | None" = None,
) -> int:
    """Run the tests asked for on Modal pools, or list the shards."""
    narrowed = filters_tests(pytest_args)  # by your arguments
    if no_periodic:
        pytest_args = with_marker(pytest_args, EXCLUDE_PERIODIC_MARKER)
    idle = SCALEDOWN_SECONDS if listing else HANDOVER_SECONDS
    caller_env = container_env(environ)
    chosen = selections(asked, default_env(caller_env, resources.gpu, pytest_args))
    # ramjet's defaults across the run: those of the selection that has the most
    union = {name: value for selection in chosen for name, value in selection.env}
    # The containers get your variables. A process adds the defaults of its tests
    env = caller_env
    if shown := dict(sorted({**union, **env}.items())):
        pairs = [f"{name}={shlex.quote(value)}" for name, value in shown.items()]
        level = detail_level.get()
        log.log(level, "env: %s", pairs[0])
        for pair in pairs[1:]:
            log.log(level, "     %s", pair, extra=CONTINUED)
    # Whether something could leave a test out of what a path names, or make
    # several of one: your arguments, --no-periodic, or your variables
    must_collect = (
        narrowed
        or no_periodic
        or bool(
            caller_env.get("PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION")
            or caller_env.get("PYTORCH_TESTING_DEVICE_ONLY_FOR")
            or caller_env.get("PYTORCH_TESTING_DEVICE_EXCEPT_FOR")
        )
    )
    # The node ids of a file that is asked for whole too are a second round's,
    # apart from the file's own tests, where ramjet has defaults for them to run
    # without. Elsewhere the file's own tests cover them: its listing looks for
    # them, and says which do not exist
    first = [selection for selection in chosen if selection.whole is None]
    beside = [selection for selection in chosen if selection.whole is not None]
    second = beside if union else []
    check: dict[int | None, list[str]] = {}
    if not union:
        check = {selection.whole: list(selection.targets) for selection in beside}
    named, to_collect = partition(first, must_collect)
    extra_named, extra_collect = partition(second, must_collect)
    # The tests of these run as named, with no listing
    direct, extra_direct = (
        [CollectionResult(s, "direct", ids=list(s.targets)) for s in part]
        for part in (named, extra_named)
    )
    if direct:
        n_direct = sum(len(result.ids) for result in direct)
        log.debug(
            "skipping collection for %s of %s",
            count(n_direct, "test"),
            count(len(direct), "file"),
        )
    procs = at_once(resources, quiet=True) if to_collect else 1
    threads = max(resources.cpu // procs, THREADS)
    sources = _sources(commit, [file.name for file in asked])
    timings = _timings(resources, procs, threads, env, sources, build_key)
    # None sizes the fleet automatically and 0 is unbounded, as on the command line
    auto, cap = max_containers is None, max_containers or None
    with contextlib.ExitStack() as stack:

        def boot(procs: int, cap: int | None) -> Fleet:
            started = fleet(image, commit, resources, ramjet_dir, idle, env, procs, cap)
            return stack.enter_context(started)

        workers: Fleet | None = None
        sampling = None
        unsent: dict[str, str] = {}  # the tests of listings that are sent to no shard
        if not to_collect:
            # Fast path: every target is a fully qualified test, so skip collection
            # completely (and skip booting Modal altogether for --list)
            meter = progress.Meter(resources.gpu, rate, built)
            # Only single-test files cannot benefit from splitting.
            if listing or any(len(result.ids) > 1 for result in direct):
                _prefetch(timings)()
            shards = _pack_direct(direct, timed(direct, timings), cap)
            listed: list[CollectionResult] = []
            planned = direct
        else:
            files = [selection.name for selection in to_collect]
            finish = (
                _prefetch(timings, files, gpu=bool(resources.gpu))
                if trial is None
                else trial.ci_seconds.copy
            )
            workers = boot(procs, cap)
            if trial is not None:
                trial.app = workers.app
                if trial.cancelled.is_set():
                    return INTERRUPTED
                timings.history = trial.history
                trial.timings = timings
                meter = trial.meter
            else:
                meter = progress.Meter(resources.gpu, rate, built)
            # Single-batch collection runs on the main pool so the warm container
            # immediately serves the first shards with zero extra cold-start wait
            few = len(to_collect) <= CALL_FILES
            collectors = workers.pool if few else workers.collector
            workers = workers._replace(collected=collectors)
            found = gather(
                collectors, resources, to_collect, pytest_args, meter, union, check
            )
            ci_seconds = finish()
            for result in found:
                result.ci_seconds = ci_seconds.get(result.name)
            if trial is not None:
                if trial.cancelled.is_set():
                    return INTERRUPTED
                trial.collected = {r.name: r.ids for r in found if r.ids}
            # A file that run_test.py doesn't run there has no tests to time
            runs = [result for result in found if result.status != "excluded"]
            timings.subproc.update(result.name for result in runs if result.subproc)
            listed = list(found)
            extra_shards: list[Shard] = []
            again: list[CollectionResult] = []  # the second round's: listed, as named
            as_named: list[CollectionResult] = []
            if second:
                # The node ids run under their own defaults, less the tests that
                # their file's own collection has
                # ... but those of a file that run_test.py doesn't run there, as
                # its own listing says: they are neither listed nor run, and fail
                # with that reason
                parents: dict[int | None, CollectionResult] = {}
                parents.update((result.selection.id, result) for result in found)
                out = set()
                for selection in second:
                    parent = parents[selection.whole]
                    if parent.status != "excluded":
                        continue
                    out.add(selection)
                    barred = CollectionResult(selection, "excluded", parent.reason)
                    listed.append(barred)
                    for gap in trouble(barred):
                        if gap not in trouble(parent):  # which has not said it
                            said = gap["target"], gap["reason"]
                            log.error("collecting %s failed: %s", *said)
                extra_collect = [s for s in extra_collect if s not in out]
                extra_direct = [r for r in extra_direct if r.selection not in out]
                extra: list[CollectionResult] = []
                if extra_collect:
                    asked_again = collectors, resources, extra_collect, pytest_args
                    extra = gather(*asked_again, meter, union)
                    listed += extra
                has: dict[int | None, set[str]] = {}
                has.update((result.selection.id, set(result.ids)) for result in found)
                left = []
                for result in (*extra, *extra_direct):
                    seen = has.get(result.selection.whole, set())
                    if rest := [nid for nid in result.ids if nid not in seen]:
                        left.append(replace(result, ids=rest))
                if left:
                    timings.subproc.update(r.name for r in extra if r.subproc)
                    again = [r for r in left if r.status != "direct"]
                    as_named = [r for r in left if r.status == "direct"]
            # Of both rounds' listings, the first before the second: these count
            # as tests that did not run
            unsent = held_back([*found, *again])
            for nodeid, why in unsent.items():
                log.error("not run: %s", nodeid)
                log.error("  %s", why)
            again = [result for result in again if result.ids]
            if again or as_named:
                seconds = timed([*again, *as_named], timings)
                slots = None if cap is None else cap * procs
                extra_shards = [
                    *sharded(again, seconds, slots, solo_slots=cap),
                    *_pack_direct(as_named, seconds, cap),
                ]
            planned = [*found, *direct, *again, *as_named]
            if auto and not listing:
                sampling = Sampling(procs, rate)
            shards, cap = plan(
                [*found, *direct],
                resources,
                procs,
                cap,
                timings,
                auto=auto,
                rate=rate,
                extra_shards=extra_shards,
                sampling=sampling,
                narrowed=narrowed,
            )
        # What the listings left out: what fails the run, and the files that
        # run_test.py doesn't run there. A file with two selections says it once
        failures = {tuple(gap.items()): gap for r in listed for gap in trouble(r)}
        excluded = [r for r in listed if r.status == "excluded"]
        left_out = {result.selection.file: result.reason for result in excluded}
        gaps: dict[str, list[dict[str, str]]] = {
            "not_collected": list(failures.values()),
            "excluded": [{"file": f, "reason": why} for f, why in left_out.items()],
        }
        code = 1 if gaps["not_collected"] or unsent else 0
        estimate = _log_plan(shards, cap, procs, rate)
        address = workers.address if workers is not None else None
        if listing:
            _print_list(meter, code, shards, gaps, unsent, address, estimate)
            return code
        if trial is not None and unsent:
            log.error("stress needs each test of a listing to run")
            return 1
        if not shards:  # a run without tests has no directory
            if trial is not None:
                log.error("stress collected no tests")
                return 1
            places = {**gaps, "logs": None, "modal": address}
            held = {nodeid: ("not_run", why) for nodeid, why in unsent.items()}
            ended = {**tallied(held, dict.fromkeys(held)), "shard_errors": []}
            print_result(meter, code, len(held), {**ended, **places})
            return code
        if workers is None:
            if cap is not None:
                cap = min(cap, len(shards))
            # Only a single explicit request qualifies. Collection or packing
            # can also produce one-test shards in much broader runs.
            if len(asked) == 1 and not asked[0].whole and not pytest_args:
                nodes = asked[0].nodes
                source = timings.sources.get(asked[0].name)
                if len(nodes) == 1 and (target := _device_target(nodes[0], source)):
                    env = {**env, worker.DEVICE_TARGET: target}
                    log.debug("generating device tests for %s only", target)
            workers = boot(1, cap)
        if trial is not None:
            trial.initial_plan = {
                **estimate,
                "cost_usd": float(estimate["cost_usd"]),
                "shards": len(shards),
                "max_containers": cap,
                "procs": procs,
            }
        if sampling and sampling.pending:
            # Each release is already sized for one wave. Don't pin Modal's
            # autoscaler to the provisional estimate while that width changes.
            shards, cap = sampling.shards, None
        else:
            sampling = None
        check_plan(shards, [nid for result in planned for nid in result.ids])
        stamp = time.strftime("test-%Y%m%d-%H%M%S-")
        directory = Path(tempfile.mkdtemp(prefix=stamp, dir=ramjet_dir))
        told = {"args": pytest_args, "threads": threads}
        maintenance = None
        if trial is None:
            maintenance = threading.Thread(
                target=timing_store.maintain,
                args=(timings.profile,),
                name="ramjet-maintenance",
                daemon=True,
            )
            maintenance.start()
        result = execute(
            workers,
            shards,
            told,
            directory,
            meter,
            resources,
            gaps,
            max_containers=cap,
            procs=procs,
            timings=timings,
            sampling=sampling,
            trial=trial,
            unsent=unsent,
            backends=listed_on(planned),
        )
    if maintenance is not None:
        timings.save()
        maintenance.join(timeout=0.25)
    return result
