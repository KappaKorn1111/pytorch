"""Which build image a run starts from.

ramjet's directory keeps one record per lineage, <key>.json.gz: the newest build
image of one toolchain (CI's image and Python), build config and build recipe, the
commit it holds and the files its build read. Each build starts from the previous
build's image, so it only recompiles what changed. A record is written once its
image exists, so it never describes a build that didn't finish.
"""

import gzip
import hashlib
import json
import os
import re
import sys
import zlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from tools.ramjet.logger import log
from tools.ramjet.recipe import runtime_files, STAGE2_DIRS


TTL = 30 * 24 * 3600  # Modal's default snapshot retention: 30 days
RENEW_AFTER = 25 * 24 * 3600  # older images are rebuilt so the lineage outlives the TTL
EXPIRES_AFTER = TTL - 3600  # an hour of margin for the sandbox that boots from it

# Read by pip, by CMake's configure step or by the builder's other steps in
# recipe.py, rather than by ninja: with recipe.runtime_files
CONFIGURE_FILES = {
    ".gitmodules",
    "pyproject.toml",
    "setup.py",
    "version.txt",
    "requirements-build.txt",
    "tools/generate_torch_version.py",
    "tools/strtobool.py",
}
# Read by the build but missing from ninja's list: submodules, each of which git
# lists as one path, the version and dependencies that pip asks for, and native-AOT
# stage 2
BUILD_DIRS = ("third_party/", "tools/metadata/", *STAGE2_DIRS)
# CMake's globs only find a new source here when it reconfigures
SOURCE_DIRS = ("aten/", "c10/", "caffe2/", "functorch/csrc/", "torch/csrc/")
# Conservative extensions and dirs that can affect a build before ninja's inputs exist
MAYBE_BUILD_EXTS = (
    "CMakeLists.txt",
    ".cmake",
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".in",
    ".proto",
    ".yaml",
)
MAYBE_BUILD_DIRS = (
    *BUILD_DIRS,
    *SOURCE_DIRS,
    "cmake/",
    "torchgen/",
    "torch/headeronly/",
)
# The variables PyTorch's build reads that change what it builds; others such as
# CMAKE_PREFIX_PATH or CUDA_PATH hold paths on your machine
CONFIG_PREFIXES = ("BUILD_", "USE_")
CONFIG_VARS = (
    "CMAKE_BUILD_TYPE",
    "DEBUG",
    "REL_WITH_DEB_INFO",
    "TORCH_CUDA_ARCH_LIST",
    "TORCH_NATIVE_AOT",
)


# Env var names that look like credentials/secrets; excluded from prefix forwarding
SECRET_ENV = re.compile(
    r"(?:^|_)(?:TOKENS?|SECRETS?|PASSWORDS?|PASSWD|CREDENTIALS?"
    r"|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|AUTH_?KEY|SIGNING_?KEY|TLS_?KEY)(?:_|$)",
    re.IGNORECASE,
)


def is_secret_env(name: str) -> bool:
    """Whether an environment variable name looks like a credential or secret."""
    return bool(SECRET_ENV.search(name))


@dataclass(frozen=True)
class Build:
    image_id: str
    commit: str
    taken: float  # time.time() when the image was taken
    # What a record adds for the next build
    inputs: frozenset[str] = frozenset()  # the repository files the build read
    key: str = ""  # the lineage it was built for
    base: str = ""  # the registry reference of CI's image that lineage started on


def build_config(environ: Mapping[str, str]) -> dict[str, str]:
    return {
        name: value
        for name, value in environ.items()
        if (name.startswith(CONFIG_PREFIXES) or name in CONFIG_VARS)
        and not is_secret_env(name)
    }


def key(toolchain: str, config: Mapping[str, str], recipe: str = "") -> str:
    """One lineage per toolchain, build config and build recipe, which is
    recipe.DIGEST: an image that another recipe made is under another key. A
    lineage keeps the tag of CI's image it started on, because CI retags its images
    whenever .ci/docker changes. Without a recipe, what the timings of a build's
    tests go by, which a new recipe keeps."""
    identity = json.dumps([toolchain, config, recipe], sort_keys=True)
    return hashlib.sha256(identity.encode()).hexdigest()[:16]


def encode(build: Build) -> bytes:
    """A build's record, as its file in ramjet's directory and the workspace's
    Volume hold it."""
    record = {**asdict(build), "inputs": sorted(build.inputs)}
    return gzip.compress(json.dumps(record).encode(), mtime=0)


def decode(raw: bytes, key: str, image: str) -> Build | None:
    """The build that a record holds, if it is whole and of this lineage: made for
    its key, and started on its image of CI's, a registry and a name, under the tag
    of a .ci/docker tree, today's or an earlier one."""
    try:
        record = json.loads(gzip.decompress(raw))
    except (EOFError, OSError, RecursionError, ValueError, zlib.error):
        return None
    if not isinstance(record, dict) or record.get("key") != key:
        return None
    image_id, commit, taken = (record.get(k) for k in ("image_id", "commit", "taken"))
    inputs, base = record.get("inputs"), record.get("base")
    whole = (
        isinstance(image_id, str)
        and image_id
        and isinstance(commit, str)
        and re.fullmatch("[0-9a-f]{40}", commit)
        and (type(taken) is int or type(taken) is float)  # a bool is neither
        and abs(taken) <= sys.float_info.max  # finite, and no wider than a float
        and isinstance(inputs, list)
        and all(isinstance(path, str) for path in inputs)
        and isinstance(base, str)
        and re.fullmatch(re.escape(image) + "-[0-9a-f]{40}", base)
    )
    if not whole:
        return None
    return Build(image_id, commit, float(taken), frozenset(inputs), key, base)


def read(path: Path, key: str, image: str) -> Build | None:
    """The record at path, if there is one that decode takes. A file that is there
    and can't be read ends the run: it is no reason to build anew."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        log.error("cannot read the build record %s: %s", path, error)
        sys.exit(1)
    return decode(raw, key, image)


def write(path: Path, build: Build) -> None:
    scratch = path.with_suffix(".tmp")
    scratch.write_bytes(encode(build))
    os.replace(scratch, path)


def usable(build: Build | None, now: float) -> Build | None:
    """The build, unless its image is gone or about to expire."""
    return build if build is not None and now - build.taken < EXPIRES_AFTER else None


def due(build: Build, now: float) -> bool:
    """Whether the image is old enough that the next run should rebuild it."""
    return now - build.taken > RENEW_AFTER


def read_by_build(
    changes: Mapping[str, str], inputs: frozenset[str], config: Mapping[str, str]
) -> list[str]:
    """The changed paths that a build with this config reads: a change to one needs
    the builder, while every other change can go straight to a runner."""
    configure = CONFIGURE_FILES | runtime_files(config)
    return [
        path
        for path, status in changes.items()
        if path in inputs
        or path in configure
        or path.endswith(("CMakeLists.txt", ".cmake"))
        or path.startswith(BUILD_DIRS)
        or (status == "A" and path.startswith(SOURCE_DIRS))
    ]


def might_affect_build(changes: Mapping[str, str], config: Mapping[str, str]) -> bool:
    """Conservative check before ninja's build inputs exist, used to decide whether a
    cold build can build the upstream merge-base directly and share it across the
    workspace."""
    configure = CONFIGURE_FILES | runtime_files(config)
    return any(
        path in configure
        or path.endswith(MAYBE_BUILD_EXTS)
        or path.startswith(MAYBE_BUILD_DIRS)
        for path in changes
    )
