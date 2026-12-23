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
SCHEMA = 2
# What decides a pack's content: the stages build_map.py runs, and the exe that projects decals and
# bakes nav and lighting, with its dependencies and build settings.
CODE = ('eft_pipeline/', 'extraction/', 'tools/', 'atlas-core/', 'viewer/', 'third_party/',
        '.cargo/', 'Cargo.toml', 'Cargo.lock')
# Read finished packs only.
NOT_CODE = ('tools/blender/', 'tools/install_pack.py')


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


def is_code(path):
    return path.startswith(CODE) and not (path.startswith(NOT_CODE) or path.endswith('.md'))


def atlas_state(repo=REPO):
    """(commit, {CODE entry: digest of its committed files}, changed or untracked code files) of a
    checkout; (None, {}, []) without git."""
    def git(*args):
        return subprocess.run(['git', '-C', repo, *args], capture_output=True, text=True,
                              encoding='utf-8', check=True).stdout
    try:
        commit = git('rev-parse', 'HEAD').strip()
        tree = git('ls-tree', '-r', '-z', commit).split('\0')
        changed = (git('diff', '--name-only', '--no-renames', '-z', 'HEAD')
                   + git('ls-files', '--others', '--exclude-standard', '-z')).split('\0')
    except (OSError, subprocess.CalledProcessError):
        return None, {}, []
    digests = {top: hashlib.sha256() for top in CODE}
    for line in tree:
        path = line.partition('\t')[2]
        if is_code(path):
            digests[next(top for top in CODE if path.startswith(top))].update(line.encode('utf-8'))
    return (commit, {top: h.hexdigest()[:32] for top, h in digests.items()},
            sorted(filter(is_code, changed)))


def collect(map_id, dataset):
    """The record's identity part, taken before assembly reads the dataset."""
    commit, code, modified = atlas_state()
    files = dataset_files(dataset)
    return {'schemaVersion': SCHEMA, 'map': map_id, 'atlasCommit': commit, 'atlasCode': code,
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
