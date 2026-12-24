"""Install a pack built elsewhere as the shipped pack, instead of building it a second time.

  python tools/install_pack.py <candidate.eftpack> [--packs DIR] [--dataset DIR] [--check]

The candidate is a finished pack (assembled, nav baked) built with `assemble_bevy --out` from
another copy of the map's dataset. The result is what the same steps would have built in place:
its dataset paths point at the shipped dataset, the textures and decals the candidate's decal
stage exported are copied there, and the manifest is reconciled as a build's last stage does.

Refused unless
  - the code that builds a pack (`build_record.CODE`) is the same here as in the candidate's
    build/record.json, whatever the commits, with no uncommitted change to it on either side;
  - the candidate's dataset is unchanged since assembly, and equals the shipped dataset outside
    what the decal stage writes;
  - its nav was baked after assembly if assembly outdated it, and for the game's agent;
  - no path into the candidate's dataset is left in the pack.

--check runs those tests and writes nothing. The replaced pack stays as `<pack>.old`, with the
decal files it was built from under `dataset/`; an existing `.old` is never overwritten. A pack
that is open in another program, such as an Atlas rendering from it, is refused too.
"""
import argparse
import filecmp
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tools')]

import build_map  # noqa: E402
from eft_pipeline import build_record, pack_swap  # noqa: E402

# What a build derives from the dataset and the game after assembly; equal inputs, equal values.
CARRIED = ('seaLevel', 'sourceFingerprint', 'sourceStampedAt')
# nav.json's record of the agent it was baked for, by its name in nav_agents.json.
AGENT = {'agent_radius': 'agentRadius', 'agent_height': 'agentHeight', 'climb': 'agentClimb',
         'walk_slope_deg': 'agentSlope', 'ledge_drop_height': 'ledgeDropHeight',
         'min_region_area': 'minRegionArea'}
GRID = ('nx', 'nz', 'res', 'n_layers', 'min_x', 'min_z')


class Refused(Exception):
    pass


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def same_file(a, b, sa, sb):
    """Equal by size and time, else by content: storage dedup changes a texture's time only."""
    return sa == sb or (sa[0] == sb[0] and filecmp.cmp(a, b, shallow=False))


def check_code(record):
    commit, code, modified = build_record.atlas_state(ROOT)
    if record.get('schemaVersion') != build_record.SCHEMA:
        raise Refused('its record has schema %r, not %d; assemble it again'
                      % (record.get('schemaVersion'), build_record.SCHEMA))
    if record.get('limit'):
        raise Refused('it was assembled with --limit')
    if not commit or not record['atlasCommit']:
        raise Refused('one of the two checkouts has no git commit')
    differs = [top for top in build_record.CODE if record['atlasCode'].get(top) != code[top]]
    if differs:
        raise Refused('it was built at Atlas %s; %s changed by %s'
                      % (record['atlasCommit'][:7], ', '.join(differs), commit[:7]))
    for where, files in (('its checkout', record['atlasModified']), ('this checkout', modified)):
        if files:
            raise Refused('%s has uncommitted code: %s' % (where, ', '.join(files[:5])))


def check_dataset(record, source, target):
    """The files to copy into the shipped dataset, as (added, decal files to replace)."""
    files = build_record.dataset_files(source)
    if build_record.dataset_digest(files) != record['dataset']['digest']:
        raise Refused('its dataset changed after assembly: %s' % source)
    if os.path.samefile(source, target):
        return [], []
    shipped = build_record.dataset_files(target)
    added, decals = [], []
    for name in sorted(set(files) | set(shipped)):
        a, b = os.path.join(source, name), os.path.join(target, name)
        if build_record.is_decal_product(name):
            if name in files and not (name in shipped
                                      and same_file(a, b, files[name], shipped[name])):
                decals.append(name)
        elif name not in files:
            raise Refused('its dataset lacks %s' % name)
        elif name not in shipped:
            if not name.startswith('tex/'):
                raise Refused('the shipped dataset lacks %s' % name)
            added.append(name)
        elif not same_file(a, b, files[name], shipped[name]):
            raise Refused('the datasets differ in %s' % name)
    if 'decals.json' in decals and 'decals.json' in shipped \
            and shipped['decals.json'][1] > files['decals.json'][1]:
        raise Refused('the shipped dataset has newer decals than the candidate')
    return added, decals


def check_nav(record, candidate, packs, pack):
    nav = os.path.join(candidate, 'nav.bin')
    if not os.path.isfile(nav):
        raise Refused('it has no nav.bin')
    if 'nav.bin' in record['staleSidecars'] and os.path.getmtime(nav) < record['startedAt']:
        raise Refused('its nav.bin describes older geometry; run `atlas bake-nav` on it')
    # The baker looks for the agent beside its exe, then in the working directory, and falls back
    # to built-in numbers without failing.
    meta = load(os.path.join(candidate, 'nav.json'))
    agent = next(a for a in load(os.path.join(packs, 'shared', 'nav_agents.json'))['agents']
                 if a['name'] == 'Humanoid')
    wrong = [key for key, name in AGENT.items() if meta.get(key) != agent[name]]
    if wrong or meta.get('agent_source') != 'game':
        raise Refused("its nav was not baked for the game's agent (%s); run `atlas bake-nav` where "
                      'packs/shared/nav_agents.json is found' % (', '.join(wrong) or 'fallback'))
    shipped = os.path.join(pack, 'nav.json')
    if os.path.isfile(shipped):
        old = load(shipped)
        moved = [key for key in GRID if meta.get(key) != old.get(key)]
        if moved:
            print('  WARNING: its nav grid differs from the shipped one in %s' % ', '.join(moved))
    for name in record['staleSidecars']:
        if os.path.getmtime(os.path.join(candidate, name)) < record['startedAt']:
            print('  WARNING: %s was carried from an older build, as an in-place build would'
                  % name)


def path_forms(path):
    """A path as assembly writes it into JSON: forward slashes, or escaped backslashes."""
    path = os.path.abspath(path)
    return (path.replace('\\', '/').encode(), path.replace('\\', '\\\\').encode())


def stage(candidate, staging, source, target):
    """Copy the pack, its JSON pointing at the shipped dataset."""
    swaps = [(re.compile(re.escape(old) + rb'(?=[\\/"])', re.I), new)
             for old, new in zip(path_forms(source), path_forms(target))]
    left = [form.lower() for form in path_forms(source)]
    for folder, _, names in os.walk(candidate):
        out = os.path.join(staging, os.path.relpath(folder, candidate))
        os.makedirs(out, exist_ok=True)
        for name in names:
            path, copy = os.path.join(folder, name), os.path.join(out, name)
            shutil.copy2(path, copy)
            if not name.endswith('.json') or os.path.samefile(source, target):
                continue
            with open(path, 'rb') as f:
                data = text = f.read()
            for pattern, new in swaps:
                text = pattern.sub(lambda _: new, text)
            if any(form in text.lower() for form in left):
                raise Refused('%s still names %s' % (name, source))
            if text != data:
                with open(copy, 'wb') as f:
                    f.write(text)


def finish(staging, old_pack, target):
    path = os.path.join(staging, 'manifest.json')
    manifest = load(path)
    if os.path.isfile(os.path.join(old_pack, 'manifest.json')):
        old = load(os.path.join(old_pack, 'manifest.json'))
        carried = {k: old[k] for k in CARRIED if k in old and k not in manifest}
        if carried:
            manifest.update(carried)
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(manifest, f)
    build_map.finalize_pack_manifest(staging, target)


def check_textures(staging, target):
    """Every dataset file the materials name exists once the added files are in place."""
    prefix = path_forms(target)[0].decode()
    with open(os.path.join(staging, 'materials.json'), encoding='utf-8') as f:
        named = set(re.findall('"(%s/[^"]+)"' % re.escape(prefix), f.read()))
    missing = [path for path in sorted(named) if not os.path.exists(json.loads('"%s"' % path))]
    if missing:
        raise Refused('%d textures are missing, such as %s' % (len(missing), missing[0]))


def copy_in(source, target, names):
    for name in names:
        path = os.path.join(target, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copy2(os.path.join(source, name), path + '.tmp')
        os.replace(path + '.tmp', path)


def install(args):
    candidate = os.path.abspath(args.candidate)
    record = build_record.read(candidate)
    if record is None:
        raise Refused('it has no build/record.json; assemble it with this Atlas')
    packs = os.path.abspath(args.packs)
    pack = os.path.join(packs, record['map'] + '.eftpack')
    old, staging = pack + '.old', pack + '.installing'
    source = record['dataset']['path']
    target = os.path.abspath(args.dataset
                             or os.path.join(build_map.ASSETS, build_map.dataset_name(record['map'])))
    print('%s -> %s, dataset %s -> %s' % (candidate, pack, source, target), flush=True)
    if os.path.exists(pack) and os.path.samefile(candidate, pack):
        raise Refused('it is the shipped pack')
    if os.path.exists(old):
        raise Refused('%s exists; delete it, or rename it back to undo that install' % old)
    held = pack_swap.in_use(pack)
    if held:
        raise Refused(held)
    check_code(record)
    check_nav(record, candidate, packs, pack)
    added, decals = check_dataset(record, source, target)
    print('  checks passed; %d dataset files to add, %d decal files to replace'
          % (len(added), len(decals)), flush=True)
    if args.check:
        return

    if os.path.exists(staging):
        shutil.rmtree(staging)
    try:
        stage(candidate, staging, source, target)
        finish(staging, pack, target)
        copy_in(source, target, added)
        check_textures(staging, target)
        if os.path.exists(pack):
            try:
                os.rename(pack, old)
            except OSError as error:
                raise Refused(pack_swap.in_use(pack) or error)
        try:
            os.rename(staging, pack)
        except OSError:
            if os.path.exists(old):
                os.rename(old, pack)
            raise
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    # Only a later assembly reads these; the pack just installed already holds them.
    replaced = [name for name in decals if os.path.exists(os.path.join(target, name))]
    if os.path.exists(old):
        copy_in(target, os.path.join(old, 'dataset'), replaced)
    copy_in(source, target, decals)
    print('installed %s%s' % (pack, '; the old one is %s' % old if os.path.exists(old) else ''))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('candidate', help='the finished pack directory')
    parser.add_argument('--packs', default=os.path.join(ROOT, 'packs'),
                        help='where shipped packs are (default: this checkout\'s packs/)')
    parser.add_argument('--dataset', help='the shipped dataset (default: EFT_ASSETS_ROOT\'s)')
    parser.add_argument('--check', action='store_true', help='run the checks and write nothing')
    try:
        install(parser.parse_args())
    except Refused as error:
        sys.exit('refused: %s' % error)


if __name__ == '__main__':
    main()
