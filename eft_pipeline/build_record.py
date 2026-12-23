"""What a pack was built from: `<pack>/build/record.json`, written by the assembler and checked by
tools/install_pack.py before a pack built elsewhere replaces the shipped one.

It sits in a subdirectory because Periscope hashes the files directly inside a pack: a commit id
among them would make every map stale after a rebuild whose output did not change.
"""
import hashlib
import json
import os
import subprocess
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = ('build', 'record.json')
SCHEMA = 1


def is_decal_product(rel):
    """Files the decal stage writes over on every run (extraction/intel/extract_decals.py)."""
    return rel == 'decals.json' or rel.startswith('meshes/decal_bake_')


def dataset_files(root):
    """{relative path: (size, mtime_ns)} of a dataset, without `.msh` stores: assembly adds those
    beside each OBJ as a cache, stamped with the OBJ they came from."""
    found = {}
    pending = ['']
    while pending:
        rel = pending.pop()
        with os.scandir(os.path.join(root, rel)) as entries:
            for e in entries:
                name = f'{rel}/{e.name}' if rel else e.name
                if e.is_dir():
                    pending.append(name)
                elif not name.endswith(('.msh', '.tmp')):
                    st = e.stat()
                    found[name] = (st.st_size, st.st_mtime_ns)
    return found


def dataset_digest(files):
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(f'{name}|{files[name][0]}|{files[name][1]};'.encode('utf-8'))
    return 'sha256:' + h.hexdigest()


def atlas_state(repo=REPO):
    """(commit, modified tracked files) of a checkout; (None, []) without git."""
    def git(*args):
        return subprocess.run(['git', '-C', repo, *args], capture_output=True, text=True,
                              encoding='utf-8', check=True).stdout
    try:
        return (git('rev-parse', 'HEAD').strip(),
                git('diff', '--name-only', 'HEAD').splitlines())
    except (OSError, subprocess.CalledProcessError):
        return None, []


def collect(map_id, dataset):
    """The record's identity part, taken before assembly reads the dataset."""
    commit, modified = atlas_state()
    files = dataset_files(dataset)
    return {'schemaVersion': SCHEMA, 'map': map_id, 'atlasCommit': commit,
            'atlasModified': modified,
            'dataset': {'path': os.path.abspath(dataset).replace('\\', '/'),
                        'files': len(files), 'digest': dataset_digest(files)},
            'startedAt': time.time()}


def write(pack, record):
    path = os.path.join(pack, *RECORD)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1)


def read(pack):
    try:
        with open(os.path.join(pack, *RECORD), encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None
