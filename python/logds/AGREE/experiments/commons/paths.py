"""Locations of the source tree. The package lives in <repo>/python/logds/AGREE, while data/, build/ and experiments/ belong to the repository, so scripts that need them ask here
instead of counting '..' (which breaks when a file moves)."""
import os

PKG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # .../logds/AGREE


def repo_root(start=None):
    """the repository root (the directory with CMakeLists.txt and python/logds above `start`, default this package); the working directory when the package is installed elsewhere"""
    d = os.path.abspath(start or PKG_DIR)
    while True:
        if os.path.isfile(os.path.join(d, 'CMakeLists.txt')) and os.path.isdir(os.path.join(d, 'python', 'logds')): return d
        p = os.path.dirname(d)
        if p == d: return os.getcwd()
        d = p

