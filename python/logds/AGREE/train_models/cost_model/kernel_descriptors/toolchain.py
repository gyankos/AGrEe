"""Compiler choice for every probe that is compiled by the Python tooling (C++ calibration probes, the portable machine_sim probes.c): the SAME compiler the measured build uses, so timings of the
library and of the probes stay comparable (e.g. Intel icx / icpx with oneMKL, see scripts/exp3/INTEL_BUILD.md).  Resolution order:
  C++ :  $LOGDS_CXX  >  $CXX  >  CMAKE_CXX_COMPILER of the build directory's CMakeCache.txt ($LOGDS_BUILD / the profiling context's build dir)  >  g++
The oneAPI environment (`source /opt/intel/oneapi/setvars.sh`) is the caller's business.
family(path) is 'intel' (icx / icpx / icc / icpc), 'clang', 'gnu'; describe() records path, family and the first line of --version, to be stored with every result (results of different compilers must not be mixed silently)."""
import os, re, shutil, subprocess


def _cmake_cache(build, key):
    try:
        for l in open(os.path.join(build, 'CMakeCache.txt')):
            if l.startswith(key + ':'): return l.split('=', 1)[1].strip()
    except OSError:
        pass
    return None


def cxx(build=None, override=None):
    return override or os.environ.get('LOGDS_CXX') or os.environ.get('CXX') or _cmake_cache(build or os.environ.get('LOGDS_BUILD') or '/tmp/cfg_new', 'CMAKE_CXX_COMPILER') or 'g++'


def family(path):
    b = os.path.basename(path)
    if re.search(r'^(icx|icpx|icc|icpc)', b): return 'intel'
    try: v = subprocess.run([path, '--version'], capture_output=True, text=True).stdout
    except OSError: return 'gnu'
    return 'intel' if 'Intel' in v else 'clang' if 'clang' in v.lower() else 'gnu'


def describe(path):
    try: first = subprocess.run([path, '--version'], capture_output=True, text=True).stdout.splitlines()[0]
    except (OSError, IndexError): first = '?'
    return dict(path=shutil.which(path) or path, family=family(path), version=first)


def check(path):
    if shutil.which(path) is None: raise SystemExit(f'compiler {path!r} not found (set LOGDS_CXX / LOGDS_CC or pass --cc; for icx/icpx source the oneAPI setvars.sh first)')
    return path


def cxx_flags(std='c++23'):
    return ['-O2', f'-std={std}', '-march=native']          # accepted by g++, clang++ and icpx alike


def check(path):
    if shutil.which(path) is None: raise SystemExit(f'compiler {path!r} not found (set LOGDS_CXX / LOGDS_CC or pass --cc; for icx/icpx source the oneAPI setvars.sh first)')
    return path


def cxx_flags(std='c++23'):
    return ['-O2', f'-std={std}', '-march=native']          # accepted by g++, clang++ and icpx alike


def compile_cxx(src, out, std='c++23', build=None, extra=(), override=None):
    c = check(cxx(build, override)); subprocess.run([c, *cxx_flags(std), *extra, src, '-o', out], check=True); return describe(c)
