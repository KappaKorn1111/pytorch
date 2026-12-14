"""The builder: a bursting 64-core VM sandbox with no GPU. It checks out a commit,
builds it incrementally and saves the whole machine as the next build image."""

import ast
import contextlib
import fcntl
import functools
import getpass
import hashlib
import importlib.util
import io
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import NamedTuple, TextIO

import modal

from tools.ramjet import lineage, recipe, sync
from tools.ramjet.common import git
from tools.ramjet.logger import detail_level, log, VERBATIM
from tools.ramjet.run import build_arch, hourly_rate, MAX_GIB, Resources


# Builders are the sandboxes of this Modal app, so Modal's dashboard and billing
# report show what builds cost, apart from runs and tests; each sandbox's user tag
# splits that by who built
APP = "ramjet-build"
# Where CI's images are pulled from. Only main's and the releases' builds go to the
# first: a pull request can write the second, which had every build before
TRUSTED = "ghcr.io/pytorch/trusted/ci-image"
REGISTRY = "ghcr.io/pytorch/ci-image"
# docker-builds.yml by its sha256, as each upstream commit had it from the first
# that ramjet can build on (6451e068e1a) until main's builds got TRUSTED
# (9409137ce75): CI sent those commits' images to REGISTRY. History adds no text to
# these 18 and any other text has TRUSTED, so no text is read for where images go.
# To check one: git show COMMIT:.github/workflows/docker-builds.yml | sha256sum
BEFORE_TRUSTED = frozenset(
    {
        "0560f5d341e9d340929abce4ab763730c56910ff76ce20f6dba9570e60114ea7",
        "a62d2ed8717f7f83cf50c166d969ea58c6662521ad6e71574780e7066e138a74",
        "1c07a5e172a28051b744d81b4bf754d8d22296307f5072f4f0bececc9fdb9dcc",
        "c6c2226ff09a3ab350e90329ebfe437adcf73c17c9c1043023020a177684d3d8",
        "552d318f3a0fce88116ebf4e5a6b1d80ddc88a4ca9c849e5416cdefdfa685a18",
        "d76d5c21aea0fb6340eaa70f55149fbc6de856d04eb0af03c101b9d00530555c",
        "9a769d3999ff1fe41a73e089feef838aafb3cab046b4f5945d77c7b0970305fd",
        "c3ff8594c2f651441ae043063e32fa525fdefe05bc09b2e41ec6a023055f6ad1",
        "92a079b146869c5f82055f41cf1503d4dbda6939c680d27182c230874be58cfa",
        "6899fd073dc60a237284e97fdcb78b7c5c1dbe6b964b4472e699d730be8f02fb",
        "aedc4fc285ccbd3b6dfe484bb0ed468ad3ee9409193df2cdbd4dc53acb459fb3",
        "f8ec100efe4942f9d22e565cf572d0de5d9e2ae07550c6c324766da9c7135614",
        "5ee5ecdd2721b7d443a0ef5d1cead85d81671c1437be568bafacbc31c40eb418",
        "a638521fbe8bab7fa116fbce70bb9c3d8d5012206fe4e866188b400251ddfdb0",
        "d0a65846f7e2fc407411206d649b07a53556a68ffa290429da113198fdd23930",
        "b1e48a2ac13d891c802e4fba2edaf37daf4201d0a7fd04c993c269ad26be7234",
        "dcfd084be20b55ec6da45c5e19262cd85b16fecc69760d5fa3fe6679f6a85a58",
        "74838983a966adeb0b6c5f00e22caae312ba4215477045319511355f6838ca5f",
    }
)
# CI's main image for each CUDA version: Ubuntu jammy, cuDNN 9 and gcc11, which
# .ci/docker/build.sh names py3 for some CUDA versions and py3.11 for others
CI_IMAGE_NAME = re.compile(
    r"(pytorch-linux-jammy-cuda(\d+\.\d+)-cudnn9-py3(?:\.11)?-gcc11)(?![\w.-])"
)
# What ramjet reads of CI, as the upstream commit a branch is based on has it
CI_FILES = (
    ".github/workflows/docker-builds.yml",
    ".ci/docker/build.sh",
    ".ci/docker/requirements-ci.txt",
    ".ci/docker/common/install_python.sh",
    ".github/scripts/generate_binary_build_matrix.py",
    ".ci/wheel",
)
# Modal bills max(request, actual) per second. Request modest floors and burst up to
# recipe.MAX_JOBS / MAX_GIB so single-threaded and network-bound phases don't bill
# peak rates
BUILDER_CORES = 8
BUILDER_GIB = 32
INCR_CORES = 4
INCR_GIB = 8
BUILDER_TIMEOUT = 4 * 3600  # caps a stuck cold build
SNAPSHOT_TIMEOUT = 30 * 60
# Shared across every builder in the workspace, at recipe.CACHE_MOUNT
CACHE_VOLUME = "ramjet-ccache"
CACHE_PRUNE_MINUTES = 30 * 24 * 60  # matches lineage.TTL; hot hits refresh mtime
# Shared upstream base build metadata stored as gzipped JSON on a Volume (never
# modal.Dict, which unpickles cloudpickle locally)
SHARED_VOLUME = "ramjet-builds"


class CIImage(NamedTuple):
    name: str  # of its tags, without the .ci/docker hash they end with
    python: str  # the Python CI installs in it


class CI(NamedTuple):
    """What CI says of its images at the upstream commit a branch is based on. An
    edit of yours to the files it comes from changes none of it."""

    base: str  # that commit
    root: Path  # where its CI_FILES are extracted
    registry: str  # where its images are pulled from
    images: dict[str, CIImage]  # by CUDA version, oldest first
    pythons: list[str]  # those PyTorch ships wheels for, free-threaded ones included
    stable_cuda: str  # the CUDA version of PyTorch's default wheel


class Usage(NamedTuple):
    cpu_seconds: float = 0.0
    gib_seconds: float = 0.0

    def __add__(self, other: "Usage") -> "Usage":  # type: ignore[override]
        return Usage(
            self.cpu_seconds + other.cpu_seconds,
            self.gib_seconds + other.gib_seconds,
        )


@contextlib.contextmanager
def locked(root: Path) -> Iterator[None]:
    # One sync and build at a time per worktree.
    with (root / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.info("waiting for another ramjet run in this worktree")
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@functools.cache
def _load(path: Path) -> ModuleType:
    """One of the repository's scripts, imported by its path."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        log.error("cannot load %s", path)
        sys.exit(1)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ci_python(script: str, name: str) -> str:
    """The Python CI puts in one of its images, read from .ci/docker/build.sh's text."""
    pattern = rf"^\s*{re.escape(name)}\)$(.*?)^\s*;;$"  # the image's case
    case = re.search(pattern, script, re.MULTILINE | re.DOTALL)
    version = case and re.search(r"ANACONDA_PYTHON_VERSION=(\S+)", case[1])
    if not version:
        log.error("no Python for %s in .ci/docker/build.sh", name)
        sys.exit(1)
    return version[1]


def facts(base: str, ramjet_dir: Path) -> CI:
    """What CI says at the commit, read from its CI_FILES alone: they are extracted
    to ramjet_dir/ci/<base>, and nothing comes from your worktree's. The images are
    those for a CUDA version with an official arch list."""
    root = ramjet_dir / "ci" / base
    shutil.rmtree(root.parent, ignore_errors=True)  # whole, and of one commit
    if root.exists():
        log.error("cannot remove %s, CI's files as an earlier run had them", root)
        sys.exit(1)
    root.mkdir(parents=True)
    with tempfile.NamedTemporaryFile(dir=ramjet_dir, suffix=".tar") as tar:
        sync.archive(base, list(CI_FILES), Path(tar.name))
        unpack = ["tar", "-xf", tar.name, "-C", str(root)]
        unpacked = subprocess.run(unpack, capture_output=True, text=True)
    if unpacked.returncode != 0:
        log.error("cannot unpack CI's files: %s", unpacked.stderr.strip())
        sys.exit(1)
    mirrored = root / ".github/workflows/docker-builds.yml"
    workflow = mirrored.read_text()
    script = (root / ".ci/docker/build.sh").read_text()
    # It puts its own .ci/wheel first on the import path, for what it imports
    setup = _load(root / ".ci/wheel/linux/build_env_setup.py")
    archs = setup.TORCH_CUDA_ARCH_LIST_TABLE
    found = CI_IMAGE_NAME.findall(workflow)
    names = {cuda: name for name, cuda in found if cuda in archs}
    images: dict[str, CIImage] = {}
    for cuda in sorted(names, key=lambda v: [int(part) for part in v.split(".")]):
        images[cuda] = CIImage(names[cuda], ci_python(script, names[cuda]))
    # A pull from TRUSTED fails if CI sent the commit's image elsewhere; REGISTRY,
    # which a pull request can write, is only for the commits known to have used it
    before = hashlib.sha256(mirrored.read_bytes()).hexdigest() in BEFORE_TRUSTED
    registry = REGISTRY if before else TRUSTED
    # Read, not imported: the matrix script checks much of the tree as it loads
    matrix = root / ".github/scripts/generate_binary_build_matrix.py"
    try:
        assigned = {
            node.targets[0].id: node.value
            for node in ast.parse(matrix.read_text()).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        stable = ast.literal_eval(assigned["CUDA_STABLE"])
        pythons = list(ast.literal_eval(assigned["FULL_PYTHON_VERSIONS"]))
    except (KeyError, SyntaxError, TypeError, ValueError):
        log.error("no CUDA_STABLE and FULL_PYTHON_VERSIONS to read in %s", matrix)
        sys.exit(1)
    return CI(base, root, registry, images, pythons, stable)


def official_archs(ci: CI, cuda: str) -> str:
    """The official wheel arch list for this CUDA version."""
    setup = _load(ci.root / ".ci/wheel/linux/build_env_setup.py")
    return setup.torch_cuda_arch_list(cuda, "x86_64")


def default_config(
    ci: CI,
    cuda: str,
    gpu: str | None = None,
    user_config: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Default build variables: CPU-only without --gpu (unless user_config asks for
    CUDA), single-arch for the requested GPU, and CI's CUDA 13 FBGEMM setting."""
    user = user_config or {}
    if gpu is None:
        if user.get("USE_CUDA") != "1" and "TORCH_CUDA_ARCH_LIST" not in user:
            return {"USE_CUDA": "0"}
        config = {"USE_CUDA": "1", "TORCH_CUDA_ARCH_LIST": official_archs(ci, cuda)}
    else:
        config = {"TORCH_CUDA_ARCH_LIST": build_arch(gpu)}
    if cuda.startswith("13."):
        config["USE_FBGEMM"] = "0"
    return config


def toolchain_id(image: CIImage, python: str) -> str:
    """What sets a toolchain apart, wherever its image is pulled from: CI's image
    and the Python that is used in it, also when that is the image's own."""
    return f"{image.name}+python{python}"


def toolchain(ci: CI, image: CIImage, python: str) -> tuple[modal.Image, str]:
    """What the recipe starts a lineage on to build with this Python, and its
    registry reference, from what CI says at the base commit: the image, its own
    Python, the hash of the .ci/docker tree, and that directory as extracted."""
    tree = git("rev-parse", f"{ci.base}:.ci/docker")
    told = ci.registry, image.name, image.python, python, tree
    return recipe.toolchain(*told, ci.root / ".ci/docker")


class Shared(NamedTuple):
    entry: lineage.Build | None
    ok: bool = True


def load_shared(key: str, image: str, now: float) -> Shared:
    """The workspace's newest upstream base build for this key, which starts on this
    image of CI's, if usable.
    `ok` is False on transient read failures so callers don't overwrite a newer entry."""
    try:
        vol = modal.Volume.from_name(SHARED_VOLUME, create_if_missing=True, version=2)
        raw = b"".join(vol.read_file(f"{key}.json.gz"))
    except FileNotFoundError:
        return Shared(None)
    except (modal.exception.Error, OSError) as error:
        log.debug("could not load shared base build: %s", error)
        return Shared(None, ok=False)
    entry = lineage.decode(raw, key, image)
    if entry is None:
        log.debug("ignoring malformed shared base build %s", key)
    return Shared(lineage.usable(entry, now))


def save_shared(built: lineage.Build) -> None:
    """Share an upstream base build across the workspace: its record, on a Volume."""
    try:
        vol = modal.Volume.from_name(SHARED_VOLUME, create_if_missing=True, version=2)
        with vol.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(lineage.encode(built)), f"{built.key}.json.gz")
    except (modal.exception.Error, OSError) as error:
        log.debug("could not share base build: %s", error)


def run(
    builder: modal.Sandbox,
    step: recipe.Step,
    log_file: TextIO,
    env: dict[str, str] | None = None,
) -> None:
    """Write the step's output to the build log and echo it on stderr at
    the run's detail level. A failure logs an error and exits."""
    log.debug("builder: %s", step.command)
    process = builder.exec(*step.shell(), workdir=step.workdir, env=env, bufsize=1)
    level = detail_level.get()
    for line in process.stdout:  # by line
        log_file.write(line)
        log.log(level, line.removesuffix("\n"), extra=VERBATIM)
    if process.wait() != 0:
        log.error("builder: %s failed; full log in %s", step.command, log_file.name)
        sys.exit(1)


def _read_vm_stats(builder: modal.Sandbox) -> tuple[float, float]:
    """Read cumulative VM CPU seconds and peak/allocated GiB independently."""
    cmd = (
        "import os; cpu = mem = -1.0\n"
        "try:\n"
        " p = list(map(int, open('/proc/stat').readline().split()[1:]))\n"
        " cpu = (p[0] + p[1] + p[2] + p[5] + p[6]) / os.sysconf('SC_CLK_TCK')\n"
        "except Exception: pass\n"
        "for path in ("
        "'/sys/fs/cgroup/memory.peak',"
        "'/sys/fs/cgroup/memory/memory.max_usage_in_bytes'"
        "):\n"
        " try:\n"
        "  mem = int(open(path).read()) / 1024**3; break\n"
        " except Exception: pass\n"
        "if mem < 0:\n"
        " try:\n"
        "  for line in open('/proc/meminfo'):\n"
        "   if line.startswith('MemTotal:'):\n"
        "    mem = int(line.split()[1]) / 1024**2; break\n"
        " except Exception: pass\n"
        "print(f'{cpu} {mem}')"
    )
    try:
        proc = builder.exec("python3", "-c", cmd)
        out = "".join(proc.stdout).strip()
        if proc.wait() == 0 and out:
            cpu_used, peak_gib = map(float, out.split())
            if cpu_used < 0:
                log.debug("builder: /proc/stat unavailable for cost estimate")
                cpu_used = 0.0
            if peak_gib < 0:
                log.debug("builder: memory.peak unavailable for cost estimate")
                peak_gib = 0.0
            return cpu_used, peak_gib
    except Exception as error:
        log.debug("builder: could not read VM stats: %s", error)
    return 0.0, 0.0


def build(
    start: modal.Image,
    bundle: Path | None,
    config: dict[str, str],
    inputs: Path,
    clone: bool,
    *,
    target: str | None = None,
    ensure_commit: str | None = None,
    changes: Mapping[str, str] | None = None,
    prune: bool = False,
) -> tuple[str, Usage, frozenset[str]]:
    """Build a commit on a builder booted from `start`, as the recipe has it. Returns
    the id of the image that holds the result, the builder's estimated resource
    usage, and the files the build read: the builder's list of them comes to
    `inputs`, a scratch file, and counts once the image exists. `clone` starts a new
    lineage: the builder clones pytorch/pytorch first. If `bundle` is None, `target`
    is fetched directly from origin."""
    cores = BUILDER_CORES if clone else INCR_CORES
    gib = BUILDER_GIB if clone else INCR_GIB
    # All that can fail without a builder comes before there is one to pay for
    script = inputs.with_name("inputs.py")
    how = recipe.plan(
        config,
        clone,
        changes,
        bundle=bundle,
        target=target,
        ensure_commit=ensure_commit,
        script=script,
        inputs=inputs,
    )
    script.write_bytes(recipe.HELPER)  # the bytes that the lineage's key has
    ceiling = recipe.MAX_JOBS
    log.debug("builder: vm, %d-%d cores, %d-%d GiB", cores, ceiling, gib, MAX_GIB)
    cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True, version=2)
    builder = modal.Sandbox.create(
        app=modal.App.lookup(APP, create_if_missing=True),
        image=start,
        runtime="vm",
        cpu=(cores, ceiling),
        memory=(gib * 1024, MAX_GIB * 1024),
        timeout=BUILDER_TIMEOUT,
        volumes={recipe.CACHE_MOUNT: cache},
        tags={"user": getpass.getuser()},
    )
    try:  # at once: whatever happens from here on, the builder is terminated
        began = time.monotonic()  # Modal bills it from about now until then
        log.debug("builder: sandbox %s", builder.object_id)
        fs = builder.filesystem
        if bundle is not None:
            fs.copy_from_local(bundle, str(bundle))  # same paths as yours
        fs.copy_from_local(script, str(script))
        if clone or prune:
            # Prune cache entries untouched for 30 days in the background while the
            # build runs; update-mtime keeps hot entries fresh
            builder.exec(
                "find",
                recipe.CACHE_MOUNT,
                "-type",
                "f",
                "-mmin",
                f"+{CACHE_PRUNE_MINUTES}",
                "-delete",
            )
        # Saves the cache's new entries now rather than at shutdown; failing only
        # loses them. Not the recipe's: a Volume is no part of the image
        flush = recipe.Step(f"sync {recipe.CACHE_MOUNT} || true")
        with open(inputs.with_name("build.log"), "w") as log_file:
            for step in (*how.steps, flush):
                run(builder, step, log_file, how.env)
            fs.copy_to_local(str(inputs), inputs)
            run(builder, how.cleanup, log_file)
        log.info("builder: saving the build image")
        image = builder.snapshot_filesystem(timeout=SNAPSHOT_TIMEOUT, ttl=lineage.TTL)
        # After the image is taken: nothing that this runs can end up in it
        cpu_used, peak_gib = _read_vm_stats(builder)
    finally:
        # Flush compiled objects even on failure; nest terminate so a second Ctrl-C
        # during sync still shuts down the builder
        try:
            with contextlib.suppress(Exception):
                builder.exec("sync", recipe.CACHE_MOUNT).wait()
        finally:
            builder.terminate()
    seconds = time.monotonic() - began
    usage = Usage(max(cores * seconds, cpu_used), max(gib, peak_gib * 0.5) * seconds)
    return image.object_id, usage, frozenset(inputs.read_text().splitlines())


def cost(usage: Usage, rates: Mapping[str, Decimal]) -> Decimal:
    """Estimated dollar cost of a builder's CPU and memory usage at sandbox rates."""
    core_rate = hourly_rate(Resources(None, 1, 0), rates)
    gib_rate = hourly_rate(Resources(None, 0, 1024), rates)
    return (
        Decimal(str(usage.cpu_seconds)) * core_rate
        + Decimal(str(usage.gib_seconds)) * gib_rate
    ) / Decimal(3600)
