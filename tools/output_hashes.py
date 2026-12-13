"""Fingerprint build outputs and compare a later build against them, without copying them.

  python tools/output_hashes.py save <manifest.json> <dir>...
  python tools/output_hashes.py compare <manifest.json> [--only GLOB]...

`save` hashes every file under each directory. `compare` rehashes the same directories and lists
files added, removed and changed, by extension; `--only` limits it to paths matching a glob,
relative to their directory, so a check of one stage reads only that stage's files.
Ignored: `*.log` and `*.tmp`, and the (mtime_ns, size) stamp in a `.msh` header, which records
its OBJ's modification time rather than content.
"""

import fnmatch
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

IGNORED = ("*.log", "*.tmp")
MSH_MAGIC = b"EMSH1\x00\x00\x00"
CHUNK = 8 << 20


def file_hash(path):
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as fh:
        first = fh.read(CHUNK)
        if path.endswith(".msh") and first[:8] == MSH_MAGIC:
            first = first[:8] + first[24:]
        h.update(first)
        while block := fh.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def list_files(root, only):
    out = []
    for d, _, names in os.walk(root):
        for n in names:
            rel = os.path.relpath(os.path.join(d, n), root).replace(os.sep, "/")
            if any(fnmatch.fnmatch(n, p) for p in IGNORED):
                continue
            if only and not any(fnmatch.fnmatch(rel, p) for p in only):
                continue
            out.append(rel)
    return out


def hash_dirs(dirs, only):
    jobs = [(root, rel) for root in dirs for rel in list_files(root, only)]
    with ThreadPoolExecutor(min(32, (os.cpu_count() or 4) * 2)) as pool:
        digests = pool.map(lambda j: file_hash(os.path.join(*j)), jobs)
        result = {root: {} for root in dirs}
        for (root, rel), digest in zip(jobs, digests):
            result[root][rel] = digest
    return result


def ext(rel):
    return os.path.splitext(rel)[1].lstrip(".") or "(none)"


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("save", "compare"):
        print(__doc__)
        sys.exit(2)
    cmd, manifest = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    t0 = time.time()
    if cmd == "save":
        dirs = [os.path.abspath(d) for d in rest]
        result = hash_dirs(dirs, None)
        with open(manifest, "w", encoding="utf-8") as fh:
            json.dump({"dirs": result}, fh)
        n = sum(len(v) for v in result.values())
        print(f"saved {n} files from {len(dirs)} dir(s) in {time.time() - t0:.1f} s")
        return
    only = [rest[i + 1] for i, a in enumerate(rest) if a == "--only"]
    with open(manifest, encoding="utf-8") as fh:
        saved = json.load(fh)["dirs"]
    now = hash_dirs(list(saved), only)
    added, removed, changed = Counter(), Counter(), Counter()
    examples = []
    for root, files in saved.items():
        if only:
            files = {r: h for r, h in files.items() if any(fnmatch.fnmatch(r, p) for p in only)}
        cur = now[root]
        for rel in files.keys() - cur.keys():
            removed[ext(rel)] += 1
            examples.append(f"removed {root}/{rel}")
        for rel in cur.keys() - files.keys():
            added[ext(rel)] += 1
            examples.append(f"added   {root}/{rel}")
        for rel in files.keys() & cur.keys():
            if files[rel] != cur[rel]:
                changed[ext(rel)] += 1
                examples.append(f"changed {root}/{rel}")
    n = sum(len(v) for v in now.values())
    print(f"compared {n} files in {time.time() - t0:.1f} s")
    print(f"changed {dict(changed)}  added {dict(added)}  removed {dict(removed)}")
    for line in sorted(examples)[:40]:
        print("  " + line)
    if len(examples) > 40:
        print(f"  ... {len(examples) - 40} more")
    sys.exit(1 if examples else 0)


if __name__ == "__main__":
    main()
