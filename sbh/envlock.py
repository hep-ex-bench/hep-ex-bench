"""What a submission's pixi.toml and pixi.lock may name, checked before pixi reads them (sbh.runner.ensure_agent_env).

The contract's runtime is "anything conda-forge or PyPI carries".  A manifest or lock can ask for more than that: a
package from another channel or index, from a git repository, a URL or a local path, or one built from source with
its own build script.  Each of those runs code or fetches bytes nobody pinned while the environment is built, before
any run's sandbox exists.  So every package of the lock must be a conda-forge package or a wheel PyPI hosts, pinned by
its sha256, and the manifest must not name a source pixi would build or look up elsewhere.  Installing those runs
nothing a submission wrote: pixi unpacks them.

A PyPI source distribution is refused: its build script, and build requirements nobody pinned, would run during the
build with the host's network.  A maintainer can allow it for one evaluation (allow_sdist).  The lock is read as plain block YAML of format 6 or 7 only: an older
format keeps its packages under other keys, and anchors, aliases, merge keys, tags and repeated keys are read
differently by pixi's parser than by this one.

    problems(manifest_bytes, lock_bytes) -> [str]      # empty: pixi may install it
"""
from __future__ import annotations

import os
import re
import tomllib
from typing import List

CONDA_HOSTS = ("https://conda.anaconda.org/conda-forge/", "https://prefix.dev/conda-forge/")
PYPI_INDEX = ("https://pypi.org/simple", "https://pypi.org/simple/")
_FILE = r"[A-Za-z0-9_][A-Za-z0-9_.+!-]*"
ALLOW_SDIST_ENV = "SBH_ENV_ALLOW_SDIST"


def allow_sdist() -> bool:
    """A maintainer's override for one evaluation (SBH_ENV_ALLOW_SDIST=1), after looking at which package it is: the
    source distribution's build script then runs in the build's sandbox, with the host's network."""
    return os.environ.get(ALLOW_SDIST_ENV) == "1"


LOCK_VERSIONS = (6, 7)
LOCK_KEYS = {"version", "platforms", "environments", "packages"}
CONDA_URL = re.compile(r"https://(?:conda\.anaconda\.org|prefix\.dev)/conda-forge/[a-z0-9]+(?:-[a-z0-9]+)*/"
                       + _FILE + r"\.(?:conda|tar\.bz2)\Z")
_PYPI = r"https://files\.pythonhosted\.org/packages/[0-9a-z]+(?:/[0-9a-z]+)*/" + _FILE
PYPI_URL = re.compile(_PYPI + r"\.whl\Z")
PYPI_SDIST = re.compile(_PYPI + r"\.(?:tar\.gz|zip)\Z")
RECORD_DENY = {"source", "conda_source", "sources", "input", "index", "editable", "path", "git", "url", "direct_url"}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
DEP_TABLES = ("dependencies", "pypi-dependencies", "host-dependencies", "build-dependencies", "run-dependencies")
SPEC_KEYS = {"version", "build", "build-number", "extras", "markers", "index", "channel"}
PYPI_OPTIONS = {"no-build"}
MAX_SHOWN = 5


class Unavailable(Exception):
    """The lock cannot be parsed here (no PyYAML): the manifest was checked, the lock was not."""


def _manifest(raw: bytes) -> List[str]:
    try:
        m = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        return [f"pixi.toml does not parse: {e}"]
    out = []
    if "package" in m:
        out.append("pixi.toml [package]: not accepted (a source build)")

    def conda_forge(c) -> bool:
        if isinstance(c, dict):
            c = c.get("channel")
        return c == "conda-forge" or (isinstance(c, str) and c.rstrip("/") + "/" in CONDA_HOSTS)

    def options(v, here):
        if not isinstance(v, dict) or set(v) - PYPI_OPTIONS:
            out.append(f"pixi.toml {here}: only {sorted(PYPI_OPTIONS)} is accepted (no other package index)")

    def walk(node, where):
        if not isinstance(node, dict):
            return
        for k, v in node.items():
            here = f"{where}.{k}" if where else k
            if k in ("workspace", "project") and isinstance(v, dict):
                chans = v.get("channels", [])
                bad = [c for c in (chans if isinstance(chans, list) else [chans]) if not conda_forge(c)]
                if bad:
                    out.append(f"pixi.toml {here}.channels: only conda-forge is accepted, not {bad!r}")
                for kk in ("preview", "build-variants"):
                    if kk in v:
                        out.append(f"pixi.toml {here}.{kk}: not accepted")
                if "pypi-options" in v:
                    options(v["pypi-options"], f"{here}.pypi-options")
            elif k == "channels" and where.startswith("feature"):
                bad = [c for c in (v if isinstance(v, list) else [v]) if not conda_forge(c)]
                if bad:
                    out.append(f"pixi.toml {here}: only conda-forge is accepted, not {bad!r}")
            elif k == "pypi-options":
                options(v, here)
            elif k in DEP_TABLES and isinstance(v, dict):
                for name, spec in v.items():
                    if isinstance(spec, dict) and set(spec) - SPEC_KEYS:
                        out.append(f"pixi.toml {here}.{name}: a dependency names {sorted(set(spec) - SPEC_KEYS)}; "
                                   "only a version from conda-forge or PyPI is accepted (no path, git or url)")
                    elif isinstance(spec, dict) and spec.get("index") not in (None, *PYPI_INDEX):
                        out.append(f"pixi.toml {here}.{name}: another package index")
                    elif isinstance(spec, dict) and "channel" in spec and not conda_forge(spec["channel"]):
                        out.append(f"pixi.toml {here}.{name}: another channel")
            elif isinstance(v, dict):
                walk(v, here)
    walk(m, "")
    return out


def _lock(raw: bytes) -> List[str]:
    try:
        import yaml
    except ImportError:
        raise Unavailable("pixi.lock was not checked here (this interpreter has no PyYAML)")
    base = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

    class Strict(base):
        def construct_mapping(self, node, deep=False):
            keys = [k.value for k, _ in node.value if isinstance(k, yaml.ScalarNode)]
            if len(keys) != len(node.value) or len(set(keys)) != len(keys):
                raise yaml.YAMLError("a repeated or non-scalar key")
            return super().construct_mapping(node, deep)

    try:
        flow = False
        for ev in yaml.parse(raw, Loader=base):
            if flow and not isinstance(ev, yaml.CollectionEndEvent):
                raise yaml.YAMLError("a flow collection that is not empty")
            flow = bool(getattr(ev, "flow_style", False)) and isinstance(ev, yaml.CollectionStartEvent)
            if isinstance(ev, yaml.AliasEvent) or getattr(ev, "anchor", None):
                raise yaml.YAMLError("an anchor or alias")
            if getattr(ev, "tag", None):
                raise yaml.YAMLError("a tag")
            if isinstance(ev, yaml.ScalarEvent) and ev.value == "<<":
                raise yaml.YAMLError("a merge key")
        lock = yaml.load(raw, Loader=Strict)
    except Exception as e:  # noqa: BLE001
        return [f"pixi.lock is not plain block YAML: {str(e)[:200]}"]
    if not isinstance(lock, dict) or not isinstance(lock.get("packages"), list) \
            or not isinstance(lock.get("environments"), dict):
        return ["pixi.lock: not a pixi lock (no packages or environments)"]
    if lock.get("version") not in LOCK_VERSIONS or isinstance(lock.get("version"), bool):
        return [f"pixi.lock: format {lock.get('version')!r}; this harness reads formats {LOCK_VERSIONS} "
                "(write the lock with a current pixi)"]
    if set(lock) - LOCK_KEYS:
        return [f"pixi.lock: unknown top-level keys {sorted(map(str, set(lock) - LOCK_KEYS))}"]
    out = []
    sdists: set = set()

    def source(item, where) -> str:
        """The URL an entry names, '' (and a problem recorded) when it is not an accepted one."""
        kinds = [k for k in ("conda", "pypi", "source") if isinstance(item, dict) and k in item]
        if kinds == ["conda"] and isinstance(item["conda"], str) and CONDA_URL.match(item["conda"]):
            return item["conda"]
        if kinds == ["pypi"] and isinstance(item["pypi"], str) and PYPI_URL.match(item["pypi"]):
            return item["pypi"]
        what = str(item.get(kinds[0]) if kinds else item)[:120]
        if kinds == ["pypi"] and isinstance(item["pypi"], str) and PYPI_SDIST.match(item["pypi"]):
            if allow_sdist():
                return item["pypi"]
            sdists.add(what.rsplit("/", 1)[-1])
        else:
            out.append(f"pixi.lock {where}: {what!r} is neither a conda-forge package nor a wheel hosted by PyPI")
        return ""

    for name, env in lock["environments"].items():
        if not isinstance(env, dict):
            out.append(f"pixi.lock environment {name}: malformed")
            continue
        for c in env.get("channels") or []:
            url = c.get("url") if isinstance(c, dict) else c
            if not (isinstance(url, str) and url.rstrip("/") + "/" in CONDA_HOSTS):
                out.append(f"pixi.lock environment {name}: channel {str(url)[:120]!r} is not conda-forge")
        for i in env.get("indexes") or []:
            if i not in PYPI_INDEX:
                out.append(f"pixi.lock environment {name}: index {str(i)[:120]!r} is not PyPI")
        for k in ("find-links", "find_links"):
            if env.get(k):
                out.append(f"pixi.lock environment {name}: {k} is not accepted")
        pk = env.get("packages") or {}
        for plat, items in (pk.items() if isinstance(pk, dict) else []):
            for item in items or []:
                source(item, f"environment {name}")
    for item in lock["packages"]:
        url = source(item, "packages")
        if url and not (isinstance(item.get("sha256"), str) and SHA256.match(item["sha256"])):
            out.append(f"pixi.lock packages: {url.rsplit('/', 1)[-1]} has no sha256")
        if url and set(item) & RECORD_DENY:
            out.append(f"pixi.lock packages: {url.rsplit('/', 1)[-1]} names another source "
                       f"({sorted(set(item) & RECORD_DENY)})")
    if sdists:
        names = sorted(sdists)
        out.insert(0, "pixi.lock: " + ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
                   + (" is a source distribution" if len(names) == 1 else " are source distributions")
                   + " from PyPI, and only wheels are accepted from there (building one would run its build script "
                   "on the evaluator).  Take the package from conda-forge (`pixi add <name>`) or pin a version "
                   "that ships a wheel; if neither exists, ask the maintainers, who can allow it for a submission")
    return out


def problems(manifest: bytes, lock: bytes) -> List[str]:
    out = _manifest(manifest)
    try:
        out += _lock(lock)
    except Unavailable:
        if out:
            return out[:MAX_SHOWN]
        raise
    except Exception as e:  # noqa: BLE001
        out.append(f"pixi.lock: malformed ({type(e).__name__})")
    return out[:MAX_SHOWN] + ([f"... and {len(out) - MAX_SHOWN} more"] if len(out) > MAX_SHOWN else [])
