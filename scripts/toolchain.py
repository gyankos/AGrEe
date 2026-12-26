#!/usr/bin/env python3
"""Pick the C/C++ toolchain, import Intel oneAPI's environment if wanted, and run a command in it.

    toolchain.py info                      what would be used
    toolchain.py configure [cmake args]    cmake -S . -B $BUILD_DIR ...
    toolchain.py run -- COMMAND ...        any command, in the toolchain environment

LOGDS_TOOLCHAIN = auto (default: oneAPI if found) | oneapi (required) | generic (CC / CXX as they are)
ONEAPI_ROOT     = oneAPI install directory, if it is not in a default place
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = os.name == "nt"
SETVARS = "setvars.bat" if WINDOWS else "setvars.sh"


def oneapi_roots():
    """Candidate install directories, the most explicit first."""
    if os.environ.get("ONEAPI_ROOT"):
        yield Path(os.environ["ONEAPI_ROOT"])
        return
    for name in ("icx", "icx-cl"):
        found = shutil.which(name)
        if found:
            yield from Path(found).resolve().parents
    if WINDOWS:
        for var in ("ProgramFiles(x86)", "ProgramFiles"):
            if os.environ.get(var):
                yield Path(os.environ[var]) / "Intel" / "oneAPI"
    else:
        yield Path("/opt/intel/oneapi")
        yield Path.home() / "intel" / "oneapi"


def source_setvars(script):
    """The environment after running setvars in a throw-away shell."""
    if WINDOWS:
        out = subprocess.run(f'cmd /d /s /c ""{script}" >nul 2>&1 && set"',
                             capture_output=True, text=True, errors="replace").stdout
        entries = out.splitlines()
    else:
        out = subprocess.run(["bash", "-c", 'source "$LOGDS_SETVARS" >/dev/null 2>&1; env -0'],
                             env={**os.environ, "LOGDS_SETVARS": str(script)},
                             capture_output=True, text=True, errors="replace").stdout
        entries = out.split("\0")
    env = dict(e.split("=", 1) for e in entries if "=" in e[1:])
    if WINDOWS:   # names are case-insensitive there; os.environ holds them in upper case
        env = {k.upper(): v for k, v in env.items()}
    env.pop("LOGDS_SETVARS", None)
    return env


def intel_compilers(env):
    path = env.get("PATH", "")
    if env.get("CMPLR_ROOT"):   # set by setvars: the compiler it selected comes before any other on PATH
        path = os.path.join(env["CMPLR_ROOT"], "bin") + os.pathsep + path
    if WINDOWS:   # icx-cl is the MSVC-style driver that CMake and Ninja expect on Windows
        c = shutil.which("icx-cl", path=path) or shutil.which("icx", path=path)
        return (c, c) if c else None
    c, cxx = shutil.which("icx", path=path), shutil.which("icpx", path=path)
    return (c, cxx) if c and cxx else None


def oneapi_env():
    if sys.platform == "darwin":
        return None
    env = dict(os.environ)
    if env.get("SETVARS_COMPLETED") != "1":   # not already sourced by the caller
        script = next((r / SETVARS for r in oneapi_roots() if (r / SETVARS).is_file()), None)
        if script is None:
            return None
        env = source_setvars(script)
    compilers = intel_compilers(env)
    if not compilers:
        return None
    env["CC"], env["CXX"] = compilers
    env.pop("LDFLAGS", None)   # the GCC static-runtime flags do not apply to icx
    if env.get("VIRTUAL_ENV"):   # keep the project's python ahead of anything setvars added
        venv_bin = os.path.join(env["VIRTUAL_ENV"], "Scripts" if WINDOWS else "bin")
        env["PATH"] = venv_bin + os.pathsep + env["PATH"]
    return env


def toolchain():
    mode = os.environ.get("LOGDS_TOOLCHAIN", "auto")
    if mode not in ("auto", "oneapi", "generic"):
        sys.exit(f"LOGDS_TOOLCHAIN={mode}: expected auto, oneapi or generic")
    if mode != "generic":
        env = oneapi_env()
        if env:
            return "oneapi", env
        if mode == "oneapi":
            sys.exit("oneAPI compiler not found: set ONEAPI_ROOT, or run `mise run setup:oneapi`")
    env = dict(os.environ)
    wheels = ROOT / "third_party" / "mkl_env"   # scripts/bootstrap_deps.sh --with-mkl (no root)
    if wheels.is_dir() and not WINDOWS:
        env["CMAKE_PREFIX_PATH"] = os.pathsep.join(filter(None, [str(wheels), env.get("CMAKE_PREFIX_PATH")]))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(wheels / "lib"), env.get("LD_LIBRARY_PATH")]))
        env.setdefault("MKL_THREADING_LAYER", "GNU")
    return "generic", env


def cached_compiler_differs(build, env):
    """True if the build directory was configured with another C++ compiler."""
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        return False
    old = re.search(r"^CMAKE_CXX_COMPILER:\w+=(.*)$", cache.read_text(errors="replace"), re.M)
    new = shutil.which(env.get("CXX", ""), path=env.get("PATH"))
    return bool(old and new) and os.path.realpath(old[1]) != os.path.realpath(new)


def execute(command, env):
    exe = shutil.which(command[0], path=env.get("PATH")) or command[0]
    sys.stdout.flush()
    if WINDOWS:
        sys.exit(subprocess.run([exe, *command[1:]], env=env).returncode)
    os.execvpe(exe, command, env)   # replaces this process, so Ctrl-C reaches the command directly


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("info", "configure", "run"):
        sys.exit(__doc__)
    action, args = sys.argv[1], sys.argv[2:]
    name, env = toolchain()
    print(f"[toolchain] {name}: CC={env.get('CC', '(default)')} CXX={env.get('CXX', '(default)')}", file=sys.stderr)
    if action == "configure":
        build = Path(env.get("BUILD_DIR", "BUILD"))
        fresh = ["--fresh"] if cached_compiler_differs(build, env) else []
        execute(["cmake", "-S", str(ROOT), "-B", str(build), *fresh, *args], env)
    elif action == "run":
        if args[:1] == ["--"]:
            args = args[1:]
        if not args:
            sys.exit(__doc__)
        execute(args, env)


if __name__ == "__main__":
    main()
