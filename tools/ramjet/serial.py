"""pytest's plugin for the containers of ramjet test, and how ramjet reads a node id.
A container loads it as ramjet_plugin, from a directory that holds nothing else: so
it imports nothing of ramjet's, and pytest only where pytest calls it.

It keeps a session to the tests of the script that python was launched with, the
file of __main__: with --use-main-module, PyTorch's conftest gives every path that
pytest is handed the script's code. Launched as a module, as ``python -m pytest``
is, python has no such script, and the session keeps every test.
``--ramjet-names=FILE`` has the node ids to keep, as a JSON list: each with what is
under it and with its parametrizations. A top-level class or function that none of
them names is not collected at all. ``--ramjet-check=FILE`` has node ids to look
for only.

A process that runs tests gets ``--ramjet-ids=FILE`` in their place: a JSON object
with the node ids of the tests to keep, and no other, by script and by run_test.py's
BACKEND: see wanted. Handed one of them first, in the script's place, it keeps that
one alone. And ``--ramjet-notes=DIR``, where it leaves a note of itself: see _Notes.

Where the variable PAYLOAD names a file, the first pytest session of the process
that loads the plugin takes the variable out of the environment: no process started
from there, and no later session, writes to that file. It writes there that pytest
has started. As the session ends, if pytest says that collection succeeded, it
writes a JSON object in its place: ``ids`` (the node ids left after every filter),
``serial`` (the tests marked @serialTest, including those left out by filters,
since run_test.py counts them too), ``missing`` (the node ids asked for that no
test has, or null where the session can't say: see _Session), ``odd`` (the ids
that torchci names otherwise than identity() reads them) and ``foreign`` (whether
pytest made tests and none of them was the script's: it was handed another file in
the script's place)."""

import atexit
import contextlib
import json
import os
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any


PAYLOAD = "RAMJET_PAYLOAD"  # the variable that names the file a listing writes
_payload: str | None = None  # that file, until the session that it is for takes it


def identity(nodeid: str) -> tuple[str, str, str]:
    """How torchci identifies the test with a node id: by its file, innermost class
    and name."""
    path, bracket, parameters = nodeid.partition("[")  # which may hold a :: too
    file, *rest = path.split("::")
    # Method names built by @parametrize can themselves contain "::" (e.g.
    # "..._expected_at::kCPU"), so stop collecting parent classes at the test method
    # (module-level test_* functions, or class-level test* methods; assumes no
    # top-level class test_* or nested class test* TestCase classes exist).
    for i, part in enumerate(rest):
        is_test = part.startswith("test" if i else "test_")
        if is_test or not part.isidentifier():
            classes, case = rest[:i], "::".join(rest[i:])
            break
    else:
        classes, case = rest[:-1], rest[-1] if rest else ""
    return file, classes[-1] if classes else "", f"{case}{bracket}{parameters}"


def wanted(table: dict[str, Any], script: str | None, backend: str) -> list[str]:
    """The node ids that a process keeps, of those in --ramjet-ids: the launched
    script's, as node ids name it, for its BACKEND. A script that run_test.py runs
    once has them under "", which also stands for each backend that its entry does
    not name."""
    by_backend = table.get(script or "", {})
    return by_backend.get(backend, by_backend.get("", []))


def noted(text: str) -> dict[str, Any]:
    """What the note of a process says: see _Notes. The objects on its lines as
    one, with the exceptions it raised in a list. A line that is torn says nothing."""
    note: dict[str, Any] = {}
    raised = []
    for line in text.split("\n"):
        with contextlib.suppress(ValueError):
            record = json.loads(line)
            if isinstance(record, dict):
                raised += [record.pop("raised")] if "raised" in record else []
                note.update(record)
    return {**note, "raised": raised}


def watch(note: Any) -> None:
    """From now until the process runs its exit handlers, note the type of an
    exception that ends its main thread. Python hands sys.excepthook such an
    exception before any exit handler runs, and no sys.exit. Other code hands it
    the errors that it only reports: weakref's exit handler for a finalizer that
    raises, and a thread whose own hook fails. So only the main thread notes, and
    only until an exit handler of this function's runs: it is registered after
    weakref's, which the first finalizer registers, and so runs before it and
    before every handler registered earlier."""
    hook, on = sys.excepthook, [True]

    def noting(kind: Any, value: Any, trace: Any) -> None:
        if on and threading.current_thread() is threading.main_thread():
            with contextlib.suppress(Exception):
                note.add(raised=kind.__name__)
        hook(kind, value, trace)

    weakref.finalize(noting, int).detach()
    atexit.register(on.clear)
    sys.excepthook = noting


def _write(path: str | None, record: dict[str, Any]) -> None:
    """Put a record where the worker reads this process's, if that is its to write."""
    if path:
        with open(path, "w") as file:
            json.dump(record, file)


class _Session:
    """What a pytest session is asked for, and what it finds of that."""

    def __init__(self, config: Any, pytest: Any, payload: str | None) -> None:
        self.pytest, self.payload = pytest, payload
        main = sys.modules.get("__main__")
        # What python was launched with: a script, whose module has no spec, or a
        # module by -m, as pytest's own is, which is no test file
        by_path = getattr(main, "__spec__", None) is None
        started = getattr(main, "__file__", None) if by_path else None
        self.launched = os.path.realpath(started) if started else None
        self.paths: dict[Any, bool] = {}  # whether each is the launched script
        root = config.invocation_params.dir

        def named(path: str) -> str:  # as node ids name a path
            return os.path.relpath(path, config.rootpath).replace(os.sep, "/")

        # The launched script as node ids name it. And that again, if pytest was
        # handed it or a test of it: only then are its ids this session's to keep
        self.file = named(os.path.abspath(started)) if started else None
        self.script: str | None = None
        # What pytest was handed first in the script's place: a test of the
        # script, or another path. PyTorch's launcher starts its call of pytest
        # with the script, or with what --pytest-single-test puts there: that
        # word says it, and not the first of pytest's arguments, which have what
        # addopts puts ahead of them. A call that starts with an option is not
        # the launcher's: there the first argument stands for it
        self.target: str | None = None
        whole = None  # the script again, if pytest was handed the script itself
        tests = False  # whether pytest was handed a test
        called = [str(arg) for arg in config.invocation_params.args[:1]]
        if not called or called[0].startswith("-"):
            called = config.args[:1]
        for place, arg in enumerate([*called, *config.args]):
            path, _, node = arg.partition("::")
            full = os.path.abspath(os.path.join(root, path))
            own, tests = self.owns(full), tests or bool(node)
            if own:
                self.script = self.file = named(full)
                if not node:
                    whole = self.script
            if not place and self.launched and (node or not own):
                self.target = f"{named(full)}::{node}" if node else named(full)
        table = config.getoption("ramjet_ids")
        # Whether to keep the tests with the node ids to keep, and no other: where
        # tests run. A listing keeps what is under a node id too, and every test
        # if it has none to keep
        self.exact = bool(table)
        if table:
            backend = os.environ.get("BACKEND", "")
            names = wanted(json.loads(Path(table).read_text()), self.script, backend)
            # Handed one of them first, the process runs that test and no other:
            # a file that runs each test in a process of its own hands each its
            # test so, ahead of whatever else you hand every process
            names = [name for name in names if name == self.target] or names
            check: list[str] = []
        else:
            files = (config.getoption(f"ramjet_{kind}") for kind in ("names", "check"))
            read = [Path(file).read_text() if file else "[]" for file in files]
            names, check = map(json.loads, read)
        self.names = frozenset(names)  # the node ids to keep
        self.asked = dict.fromkeys([*names, *check])  # those to look for
        # For each file with names to keep, the top-level classes and functions
        # that what is asked starts with: none at all if one starts with no plain
        # identifier
        self.heads: dict[str, set[str]] = {}
        for name in self.asked if names else ():
            file, _, rest = name.partition("::")
            head = rest.partition("::")[0].partition("[")[0]
            self.heads.setdefault(file, set()).add(head)
        if self.exact and self.script:  # with no test to keep, none is collected
            self.heads.setdefault(self.script, set())
        if not all(head.isidentifier() for of in self.heads.values() for head in of):
            self.heads = {}
        if tests:  # one of which may be of a class that no name starts with
            self.heads = {}
        # It can say which names exist only if it has the script's tests, all of
        # them, under the names that are asked: pytest was handed the script
        # itself, not a test of it or another path in its place, and names its
        # tests as the names asked do, which another --rootdir changes. One that
        # was handed a test first has looked for that test alone, though the
        # script follows it. One that was handed another file first, and the
        # script after it, has every test of the script: a file narrows nothing
        asked_of = {name.partition("::")[0] for name in self.asked}
        bare = self.target is None or "::" not in self.target
        self.sees_all = whole is not None and bare and asked_of <= {whole}
        self.serial: list[str] = []
        self.missing: list[str] | None = None
        self.foreign = False  # whether there are tests, and none of the script's
        self.chosen = False  # whether collection got as far as choosing the tests

    def owns(self, path: Any) -> bool:
        """Whether a path is the script that python was launched with."""
        if path not in self.paths:
            self.paths[path] = os.path.realpath(path) == self.launched
        return self.paths[path]

    def pytest_pycollect_makeitem(self, collector: Any, name: str) -> Any:
        """Leave a top-level class or function that no name starts with uncollected.
        The names bound in the module decide: one that is no plain identifier could
        be part of any name, and stays."""
        heads = self.heads.get(collector.nodeid)  # of a module that names are in
        if heads is not None and name.isidentifier() and name not in heads:
            return []
        return None

    def pytest_collection_modifyitems(self, config: Any, items: list[Any]) -> None:
        """Keep the launched script's tests that the names ask for, and note which
        names no test has. A name asks for the test with that node id, for the
        tests under it, and for the parametrizations of the test it names: by the
        nodes pytest made, never by how an id starts. Where tests run, it asks for
        the test with that node id and no more."""
        kept, dropped, found, own = [], [], set(), 0
        for item in items:
            if self.launched and not self.owns(item.path):
                dropped.append(item)
                continue
            own += 1
            if self.exact:
                (kept if item.nodeid in self.names else dropped).append(item)
                continue
            if item.get_closest_marker("serial"):
                self.serial.append(item.nodeid)
            if self.asked:
                covers = [node.nodeid for node in item.listchain()]
                if base := getattr(item, "originalname", None):
                    covers.append(f"{item.parent.nodeid}::{base}")
                found.update(name for name in covers if name in self.asked)
                if self.names and self.names.isdisjoint(covers):
                    dropped.append(item)
                    continue
            kept.append(item)
        if self.exact:
            found = {item.nodeid for item in kept}
        if self.sees_all:
            self.missing = [name for name in self.asked if name not in found]
        self.foreign = bool(items) and not own
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = kept
        self.chosen = True

    def odd(self, item: Any) -> bool:
        """Whether torchci names a test otherwise than identity() reads its node id.
        torchci takes its module's node id, its innermost class and its own name."""
        if not isinstance(item, self.pytest.Function):
            return True
        cls = item.getparent(self.pytest.Class)
        suite = cls.name if cls is not None else ""
        key = item.getparent(self.pytest.Module).nodeid, suite, item.name
        return key != identity(item.nodeid)

    def pytest_sessionfinish(self, session: Any, exitstatus: Any) -> None:
        # Only a session whose tests were chosen, and that pytest ends as one that
        # collected them, with tests (0) or with none (5), has a listing. Any other
        # leaves what says that pytest has started: a hook that failed after the
        # tests were chosen ends the session with another status
        if not self.payload or not self.chosen or exitstatus not in (0, 5):
            return
        ids = [item.nodeid for item in session.items]
        odd = dict.fromkeys(item.nodeid for item in session.items if self.odd(item))
        found = {"ids": ids, "serial": self.serial, "missing": self.missing}
        _write(self.payload, {**found, "odd": list(odd), "foreign": self.foreign})


class _Notes:
    """What a pytest process says of itself, for the worker: a file of its own in
    a directory, with a JSON object on each line. As its session starts: the
    launched script as node ids name it (file), run_test.py's BACKEND (backend),
    its pid, what pytest was handed first in the script's place, a test of it or
    another path (target), whether run_test.py started it to run one test again
    (retry), and the path of torchci's report of it (report). Once its tests are
    collected: the node ids it was to keep that no test has, or null where it
    can't say (missing), the first test it is about to run (first), how many
    it is (count), and whether one of them more than once (repeats). As its
    session ends: pytest's exit status (status). And after that, the type of an
    exception that ends the process (raised): see watch."""

    def __init__(self, directory: str, selection: _Session) -> None:
        self.selection, self.pid = selection, os.getpid()
        # Named for when it started: a directory lists its processes in that order
        self.path = os.path.join(directory, f"{time.time_ns():020}-{self.pid}")
        self.made = False  # whether this process has made the file

    def add(self, **record: Any) -> None:
        # Only the process that made the file writes there, and not one forked
        # from it. A note that can't be written changes nothing for the tests
        if os.getpid() == self.pid:
            how = "a" if self.made else "x"  # which fails if the file is there
            with contextlib.suppress(OSError), open(self.path, how) as file:
                file.write(json.dumps(record) + "\n")
                self.made = True

    def pytest_sessionstart(self, session: Any) -> None:
        config, selection = session.config, self.selection
        how = {"file": selection.file, "backend": os.environ.get("BACKEND", "")}
        how |= {"pid": os.getpid(), "target": selection.target}
        how["retry"] = bool(config.getoption("run_single", None))
        writer = config.pluginmanager.get_plugin("torchci_report_writer")
        self.add(**how, report=getattr(writer, "path", None))

    def pytest_collection_finish(self, session: Any) -> None:
        if self.selection.chosen:  # not where collection ended early
            ids = [item.nodeid for item in session.items]
            first = ids[0] if ids else None
            # A collector that failed has made none of its tests, which says
            # nothing of their names. pytest counts it as a failure: the only
            # ones so far, with no test run yet
            missing = None if session.testsfailed else self.selection.missing
            # One id more than once: as pytest-flakefinder's copies of a test
            # are, and a test that is named twice on the command line
            repeats = len(set(ids)) < len(ids)
            self.add(missing=missing, first=first, count=len(ids), repeats=repeats)

    def pytest_sessionfinish(self, session: Any, exitstatus: Any) -> None:
        self.add(status=int(exitstatus))
        watch(self)


def pytest_addoption(parser: Any) -> None:
    kept = "keep the tests that the node ids in FILE, a JSON list, ask for"
    parser.addoption("--ramjet-names", metavar="FILE", help=kept)
    checked = "look for the node ids in FILE, a JSON list, and keep every test"
    parser.addoption("--ramjet-check", metavar="FILE", help=checked)
    exact = "keep the tests with the node ids that FILE, a JSON object, has for them"
    parser.addoption("--ramjet-ids", metavar="FILE", help=exact)
    parser.addoption("--ramjet-notes", metavar="DIR", help="leave a note in DIR")
    # The first session of the process that has the variable takes it: a process
    # that this one starts has none, nor has a later session here
    global _payload
    _payload = os.environ.pop(PAYLOAD, None)
    # As pytest loads this: what follows can still end it
    _write(_payload, {"started": True})


def pytest_configure(config: Any) -> None:
    # Here, so that reading identity() takes no pytest: not in the linter image
    # pyrefly: ignore [missing-import]
    import pytest

    # Before the suite's own hooks: its filters then see only this session's tests,
    # and a name they leave out is not one that no test has
    first = pytest.hookimpl(tryfirst=True)
    first(_Session.pytest_pycollect_makeitem)
    first(_Session.pytest_collection_modifyitems)
    # Under no name: one of your -p no: can't keep them from being registered
    selection = _Session(config, pytest, _payload)
    config.pluginmanager.register(selection)
    if directory := config.getoption("ramjet_notes"):
        # After every other plugin has seen the session end
        pytest.hookimpl(trylast=True)(_Notes.pytest_sessionfinish)
        config.pluginmanager.register(_Notes(directory, selection))
