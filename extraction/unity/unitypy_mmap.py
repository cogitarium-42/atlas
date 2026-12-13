"""Open game files for UnityPy as memory maps instead of streams.

UnityPy reads a file opened by path through fsspec, one small read/tell/seek per field; parsing
the object tables of a level's ~2,000 dependency files that way was most of an extraction
process's time. A memory-mapped file goes through UnityPy's memoryview reader instead, which
unpacks fields in place. Same bytes, same parse; the OS shares the mapped pages between the
parallel extractor processes.

`install()` patches `Environment.load_file` once per process. EFT_UNITYPY_MMAP=0 disables it.
"""
import mmap
import os

_installed = False


def _map(path):
    try:
        with open(path, "rb") as f:
            return memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
    except (OSError, ValueError):       # unreadable, or empty (cannot be mapped)
        return None


def install():
    global _installed
    if _installed or os.environ.get("EFT_UNITYPY_MMAP", "1").strip() == "0":
        return
    try:
        from UnityPy.environment import Environment, reSplit
    except ImportError:                 # the caller reports a missing UnityPy where it uses it
        return

    load_file = Environment.load_file

    def mapped_load_file(self, file, parent=None, name=None, is_dependency=False):
        # Only paths load_file itself would open directly: an existing file, or one relative to
        # the environment's folder with no split parts. Everything else takes the original path.
        if isinstance(file, str) and not reSplit.match(file):
            path = None
            if os.path.exists(file):
                path = file
            elif not os.path.isabs(file):
                joined = os.path.join(self.path, file)
                if os.path.exists(joined) and not os.path.exists(f"{joined}.split0"):
                    path = joined
            view = _map(path) if path and os.path.isfile(path) else None
            if view is not None:
                # load_file names a file loaded by path after the path as given.
                return load_file(self, view, parent, file, is_dependency)
        return load_file(self, file, parent, name, is_dependency)

    Environment.load_file = mapped_load_file
    _installed = True
